"""Check code for a KV cache: tensors [batch, heads, tokens, dim] that only grow along the tokens.

The code is linear, so new tokens only add to the sums and old tokens need not be read again. A block is up to 4 KiB of
one head, that is, a fixed number of consecutive tokens. The sums must live on the GPU, where they can be damaged as
well, so there are two copies of them: this tells a damaged code from a damaged cache.
"""

import torch

from .code import BLOCK, locate
from .shield import Event


class KVCode:
    def __init__(self, tensors, names, kernel=None):
        shape, dtype = tensors[0].shape, tensors[0].dtype
        self.token_bytes = shape[3] * tensors[0].element_size()
        if any(t.shape != shape or t.dtype != dtype or not t.is_contiguous() for t in tensors):
            raise ValueError("All cache tensors must be contiguous and have the same shape and type")
        if self.token_bytes % 4 or self.token_bytes > BLOCK:
            raise ValueError("%d bytes per token and head are not supported" % self.token_bytes)
        self.tensors, self.names, self.kernel = tensors, names, kernel
        self.device, self.capacity = tensors[0].device, shape[2]
        self.heads = shape[0] * shape[1]  # per tensor
        self.columns = self.heads * len(tensors)
        self.per_block = BLOCK // self.token_bytes
        self.rows = -(-self.capacity // self.per_block)
        self.used = 0
        self.code = torch.zeros((self.rows, self.columns, 3), dtype=torch.int64, device=self.device)
        self.mirror = self.code.clone()
        if kernel is not None:
            starts = [t.data_ptr() + h * self.capacity * self.token_bytes for t in tensors for h in range(self.heads)]
            self._starts = torch.tensor(starts, dtype=torch.int64).pin_memory()
            self._bounds = min(t.data_ptr() for t in tensors), max(t.data_ptr() + t.nbytes for t in tensors)

    @property
    def nbytes(self):
        return self.code.nbytes + self.mirror.nbytes

    # -------------------------------------------------------------- checksums

    def _sums(self, first, rows, tokens):
        """Sums of ``rows`` runs of ``tokens`` tokens each, from token ``first`` on: (rows, columns, 3)."""
        if self.kernel is None:
            words = torch.cat([t[:, :, first:first + rows * tokens].reshape(self.heads, rows, -1).view(torch.int32)
                               for t in self.tensors]).transpose(0, 1).long()
            index = torch.arange(1, words.shape[2] + 1, device=self.device)
            weighted = words * index
            return torch.stack([words.sum(2), weighted.sum(2), (weighted * index).sum(2)], 2)
        # The addresses are made anew each time, so they do not sit in device memory between checks.
        offsets = (first + tokens * torch.arange(rows, device=self.device)[:, None]) * self.token_bytes
        addresses = (offsets + self._starts.to(self.device, non_blocking=True)).reshape(-1)
        lengths = torch.full((addresses.numel(),), tokens * self.token_bytes, dtype=torch.int32, device=self.device)
        out = torch.empty((addresses.numel(), 3), dtype=torch.int64, device=self.device)
        self.kernel(addresses, lengths, out, *self._bounds)
        return out.view(rows, self.columns, 3)

    def _stored(self):
        """Sums of all blocks in use. Unused room in the last one holds zeros and counts as part of it."""
        whole = min(-(-self.used // self.per_block), self.capacity // self.per_block)
        parts = [self._sums(0, whole, self.per_block)] if whole else []
        if self.used > whole * self.per_block:  # the last block of a cache that does not fill it
            parts.append(self._sums(whole * self.per_block, 1, self.capacity - whole * self.per_block))
        return torch.cat(parts)

    # ----------------------------------------------------------------- growth

    @torch.no_grad()
    def append(self, count):
        """Add ``count`` tokens that were just written after the first ``used`` ones."""
        at, end = self.used, self.used + count
        if end > self.capacity:
            raise ValueError("The cache holds only %d tokens" % self.capacity)
        while at < end:
            row, inside = divmod(at, self.per_block)
            if inside == 0 and end - at >= self.per_block:
                rows = (end - at) // self.per_block
                sums = self._sums(at, rows, self.per_block)
                self.code[row:row + rows] = sums
                self.mirror[row:row + rows] = sums
                at += rows * self.per_block
                continue
            tokens = min(end - at, self.per_block - inside)
            before = inside * self.token_bytes // 4  # words of the block that come before the new ones
            s0, s1, s2 = self._sums(at, 1, tokens)[0].unbind(1)
            sums = torch.stack([s0, s1 + before * s0, s2 + 2 * before * s1 + before * before * s0], 1)
            if inside == 0:  # replace, because an unused row is not checked and may be damaged
                self.code[row] = sums
                self.mirror[row] = sums
            else:
                self.code[row] += sums
                self.mirror[row] += sums
            at += tokens
        self.used = end

    def mark(self):
        """Remember the present state for rollback()."""
        row = min(self.used // self.per_block, self.rows - 1)
        return self.used, row, self.code[row].clone(), self.mirror[row].clone()

    @torch.no_grad()
    def rollback(self, mark):
        """Forget all tokens added after mark()."""
        used, row, code, mirror = mark
        end = min(self.capacity, -(-self.used // self.per_block) * self.per_block)
        for t in self.tensors:
            t[:, :, used:end] = 0
        if used % self.per_block:
            self.code[row] = code
            self.mirror[row] = mirror
        self.used = used

    # ------------------------------------------------------------------ check

    @torch.no_grad()
    def check(self):
        """Compare all stored tokens with the code and repair what differs. Returns a list of events."""
        if not self.used:
            return []
        now = self._stored()
        code, mirror = self.code[:len(now)], self.mirror[:len(now)]
        wrong = ((now != code) | (code != mirror)).any(2)
        if not wrong.any():
            return []
        events = []
        for row, column in wrong.nonzero().tolist():
            found, a, b = now[row, column].tolist(), code[row, column].tolist(), mirror[row, column].tolist()
            which, head = divmod(column, self.heads)
            if found in (a, b):  # the cache is fine, one copy of the code is not
                code[row, column] = mirror[row, column] = now[row, column]
                events.append(Event(self.names[which] + " (check code)", -1, 0, True))
                continue
            events.append(self._repair(which, head, row, [x - y for x, y in zip(found, a)] if a == b else None))
        if not torch.equal(self._stored(), code) or not torch.equal(code, mirror):
            for e in events:
                e.repaired = False
        return events

    def _repair(self, which, head, row, delta):
        words = min(self.per_block, self.capacity - row * self.per_block) * self.token_bytes // 4
        where = locate(delta, words) if delta else None
        if where is not None:
            word, error = where
            word += (head * self.capacity + row * self.per_block) * self.token_bytes // 4
            memory = self.tensors[which].view(-1).view(torch.int32)
            old = int(memory[word])
            new = old - error
            if -2**31 <= new < 2**31:
                memory[word] = new
                return Event(self.names[which], 4 * word, (old ^ new) & 0xFFFFFFFF, True)
        return Event(self.names[which], -1, 0, False)
