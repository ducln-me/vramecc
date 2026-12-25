"""The check code: three sums per block of 1024 words.

With words w_i, i = 1..1024, a block stores S0 = sum w_i, S1 = sum i*w_i and S2 = sum i^2*w_i as exact 64-bit
integers. Any three columns (1, i, i^2) are linearly independent, so up to three wrong words in a block always
change a sum, and one wrong word can be located and restored: the differences are (e, i*e, i^2*e).
"""

import torch
import torch.nn.functional as F

BLOCK = 4096
WORDS = BLOCK // 4
_CHUNK = 2048 * BLOCK  # bytes converted to int64 at once


def block_count(nbytes):
    return (nbytes + BLOCK - 1) // BLOCK


def block_sums(data):
    """Sums of a flat uint8 tensor, shape (blocks, 3), on the tensor's device."""
    index = torch.arange(1, WORDS + 1, device=data.device, dtype=torch.int64)
    out = []
    for start in range(0, data.numel(), _CHUNK):
        part = data[start:start + _CHUNK]
        part = F.pad(part, (0, -part.numel() % BLOCK)) if part.numel() % BLOCK else part.clone()
        words = part.view(torch.int32).view(-1, WORDS).long()
        weighted = words * index
        out.append(torch.stack([words.sum(1), weighted.sum(1), (weighted * index).sum(1)], 1))
    return torch.cat(out) if out else data.new_empty((0, 3), dtype=torch.int64)


def locate(delta, words=WORDS):
    """(word index, error) if the differences of one block fit exactly one wrong word, else None."""
    d0, d1, d2 = (int(x) for x in delta)
    if d0 == 0 or d1 % d0:
        return None
    i = d1 // d0
    if not 1 <= i <= words or d2 != d0 * i * i:
        return None
    return i - 1, d0
