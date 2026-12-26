"""Protect the weights of a PyTorch model: check them on the device, repair what changed."""

import fnmatch
from dataclasses import dataclass, field
from typing import List

import torch

from .code import BLOCK, block_count, block_sums, locate


class UnstableMemory(RuntimeError):
    """The weights could not be kept intact. Do not use the last result."""


@dataclass
class Event:
    name: str  # parameter or buffer
    offset: int  # byte offset of the 32-bit word inside its memory, -1 if unknown
    xor: int  # flipped bits, 0 if unknown
    repaired: bool
    transient: bool = False  # seen once, gone on a second read


@dataclass
class Report:
    events: List[Event] = field(default_factory=list)
    repeated: int = 0  # forward passes whose result was thrown away

    @property
    def changed(self):
        return bool(self.events)

    @property
    def ok(self):
        """The weights equal the reference again."""
        return all(e.repaired or e.transient for e in self.events)


def _memory_order(t):
    """Dimensions from the largest stride to the smallest, if the tensor covers its memory without gaps."""
    large = sorted((d for d in range(t.dim()) if t.shape[d] > 1), key=lambda d: -t.stride(d))
    expected = 1
    for d in reversed(large):
        if t.stride(d) != expected:
            return None
        expected *= t.shape[d]
    return large + [d for d in range(t.dim()) if t.shape[d] <= 1]


def _raw(t):
    """The tensor's memory as uint8, without copying."""
    return torch.empty(0, dtype=torch.uint8, device=t.device).set_(
        t.untyped_storage(), t.storage_offset() * t.element_size(), (t.numel() * t.element_size(),))


class _Region:
    def __init__(self, name, data, copy, first):
        self.name, self.data, self.copy, self.first = name, data, copy, first
        self.blocks = block_count(data.numel())


class Shield:
    def __init__(self, model, reference, keep_copy=True, exclude=()):
        self.model = model
        self.keep_copy = keep_copy
        self.unprotected = []
        self._regions = []
        self._owners = []  # (module, attribute, address) to notice replaced tensors
        seen, sums, blocks = set(), [], 0
        for prefix, module in model.named_modules():
            own = list(module._parameters.items()) + list(module._buffers.items())
            for attribute, t in own:
                if t is None or t.numel() == 0:
                    continue
                name = prefix + "." + attribute if prefix else attribute
                if name not in reference or any(fnmatch.fnmatch(name, p) for p in exclude):
                    self.unprotected.append(name)
                    continue
                order = _memory_order(t)
                if order is None:
                    raise ValueError("%s does not cover its memory without gaps; make it contiguous or pass it "
                                     "to exclude=" % name)
                self._owners.append((module, attribute, name, t.data_ptr()))
                key = (t.data_ptr(), t.numel() * t.element_size())
                if key in seen:  # tied weights
                    continue
                seen.add(key)
                source = reference[name]
                if source.device.type != "cpu" or source.shape != t.shape or source.dtype != t.dtype:
                    raise ValueError("%s: the reference must be a CPU tensor of the same shape and type" % name)
                copy = _raw(source.detach().permute(order).contiguous())
                region = _Region(name, _raw(t.detach()), copy if keep_copy else None, blocks)
                self._regions.append(region)
                sums.append(block_sums(copy))
                blocks += region.blocks
        if not self._regions:
            raise ValueError("Nothing to protect")
        self.blocks = blocks
        self.bytes = sum(r.data.numel() for r in self._regions)
        self._reference = torch.cat(sums)
        self.device = self._regions[0].data.device
        self._kernel = None
        if self.device.type == "cuda":
            self._setup_kernel()
        self.initial_report = self.check()

    # -------------------------------------------------------------- checksums

    def _setup_kernel(self):
        from .cuda import Kernel

        self._kernel = Kernel(self.device)
        addresses = torch.empty(self.blocks, dtype=torch.int64)
        lengths = torch.empty(self.blocks, dtype=torch.int32)
        for r in self._regions:
            start, size = r.data.data_ptr(), r.data.numel()
            offsets = torch.arange(r.blocks, dtype=torch.int64) * BLOCK
            addresses[r.first:r.first + r.blocks] = start + offsets
            lengths[r.first:r.first + r.blocks] = (size - offsets).clamp(max=BLOCK).int()
        self._bounds = (int(addresses.min()), int((addresses + lengths.long()).max()))
        self._addresses, self._lengths = addresses.pin_memory(), lengths.pin_memory()

    def _sums(self):
        """Checksums of the device memory, on the CPU."""
        if self._kernel is None:
            return torch.cat([block_sums(r.data) for r in self._regions]).cpu()
        # The table is uploaded each time, so it does not sit in device memory between checks.
        addresses = self._addresses.to(self.device, non_blocking=True)
        lengths = self._lengths.to(self.device, non_blocking=True)
        out = torch.empty((self.blocks, 3), dtype=torch.int64, device=self.device)
        self._kernel(addresses, lengths, out, *self._bounds)
        return out.cpu()

    def _bad(self, sums):
        if torch.equal(sums, self._reference):
            return []
        return (sums != self._reference).any(1).nonzero().flatten().tolist()

    def _region(self, block):
        low, high = 0, len(self._regions) - 1
        while low < high:
            middle = (low + high + 1) // 2
            low, high = (middle, high) if self._regions[middle].first <= block else (low, middle - 1)
        return self._regions[low]

    # ----------------------------------------------------------------- repair

    def _words(self, block, sums):
        """Restore one block; return [(byte offset, flipped bits)] or [] if it cannot be told which."""
        region = self._region(block)
        start = (block - region.first) * BLOCK
        view = region.data[start:start + BLOCK]
        found = view.to("cpu", copy=True)  # a copy even on the CPU, where the next lines change view
        if region.copy is not None:
            good = region.copy[start:start + BLOCK]
            wrong = sorted({int(i) // 4 for i in (found != good).nonzero().flatten()})
            view.copy_(good)
            return [(start + 4 * i, int.from_bytes(bytes(found[4 * i:4 * i + 4].tolist()), "little")
                     ^ int.from_bytes(bytes(good[4 * i:4 * i + 4].tolist()), "little")) for i in wrong]
        where = locate(sums[block] - self._reference[block], (view.numel() + 3) // 4)
        if where is None:
            return []
        word, error = where
        present = view[4 * word:4 * word + 4]
        old = int.from_bytes(bytes(present.tolist()), "little", signed=True)
        new = old - error
        if not -2**31 <= new < 2**31:
            return []
        raw = new.to_bytes(4, "little", signed=True)
        if any(raw[present.numel():]):
            return []
        present.copy_(torch.tensor(list(raw[:present.numel()]), dtype=torch.uint8))
        return [(start + 4 * word, (old ^ new) & 0xFFFFFFFF)]

    def _check_owners(self):
        for module, attribute, name, address in self._owners:
            t = module._parameters.get(attribute) if attribute in module._parameters else module._buffers.get(attribute)
            if t is None or t.data_ptr() != address:
                raise UnstableMemory("%s was replaced after protect(); protect the model again" % name)

    @torch.no_grad()
    def check(self, attempts=3):
        """Compare the weights with the reference, repair what differs, and say what happened."""
        self._check_owners()
        report = Report()
        first = self._bad(self._sums())
        if not first:
            return report
        sums = self._sums()  # read again: was it the memory, or the reading?
        bad = self._bad(sums)
        for block in sorted(set(first) - set(bad)):
            report.events.append(Event(self._region(block).name, -1, 0, False, transient=True))
        repaired = {}
        for _ in range(attempts):
            if not bad:
                break
            for block in bad:
                repaired.setdefault(block, []).extend(self._words(block, sums))
            sums = self._sums()
            bad = self._bad(sums)
        for block, words in repaired.items():
            name, good = self._region(block).name, block not in bad
            report.events += [Event(name, o, x, good) for o, x in words] or [Event(name, -1, 0, good)]
        return report

    def run(self, forward, retries=3):
        """Call forward() and check the weights afterwards; repeat while something had to be repaired."""
        report = Report()
        for _ in range(retries + 1):
            result = forward()
            latest = self.check()
            report.events += latest.events
            if not latest.ok:
                break
            if not latest.changed:
                self.last_report = report
                return result
            report.repeated += 1
        self.last_report = report
        raise UnstableMemory("The weights kept changing: %d events, last in %s"
                             % (len(report.events), report.events[-1].name))

    def generate(self, input_ids, max_new_tokens=128, attention_mask=None, eos_token_id=None, pad_token_id=None,
                 choose=None, every=16, retries=20):
        """Generate text with a transformers causal language model; protects the KV cache as well.

        Every ``every`` tokens the weights and all of the KV cache are checked. After a repair, the tokens since the
        last good check are generated again. If the cache cannot be repaired, generation starts again from the prompt.
        Returns the prompts with the new tokens, on the CPU. ``last_report`` tells what was repaired.

        ``choose(logits)`` picks the next token of each sequence, by default the most likely one. Prompts of different
        length must be padded on the left and need ``attention_mask``. ``eos_token_id`` and ``pad_token_id`` default to
        those of the model; ``eos_token_id=[]`` never stops early. Raises UnstableMemory after ``retries`` failures in
        a row.
        """
        from .generate import generate

        return generate(self, input_ids, max_new_tokens, attention_mask, eos_token_id, pad_token_id, choose, every,
                        retries)


def protect(model, device="cuda", reference=None, keep_copy=True, exclude=()) -> Shield:
    """Move ``model`` to ``device`` and protect its parameters and buffers.

    Without ``reference`` the model must still be on the CPU, so that the check code is made from data that never
    touched device memory. Otherwise pass the CPU ``state_dict`` the model was loaded from; non-persistent buffers
    are then left unprotected. With ``keep_copy=False`` no copy of the weights is kept, and only a single wrong word
    per 4 KiB can be repaired.
    """
    tensors = {n: t for n, t in list(model.named_parameters(remove_duplicate=False))
               + list(model.named_buffers(remove_duplicate=False))}
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if reference is None:
        if any(t.device.type != "cpu" for t in tensors.values()):
            raise ValueError("The model is already on a device; pass reference=<CPU state_dict it was loaded from>")
        # Moving to a GPU leaves the CPU memory as it was, so that can serve as the copy.
        reference = {n: t.detach().clone() if device.type == "cpu" else t.detach() for n, t in tensors.items()}
    model.to(device)
    return Shield(model, reference, keep_copy, exclude)
