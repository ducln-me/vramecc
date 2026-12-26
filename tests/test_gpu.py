"""Runs only on a machine with an NVIDIA GPU."""

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vramecc import protect  # noqa: E402
from vramecc.code import block_sums  # noqa: E402


@unittest.skipUnless(torch.cuda.is_available(), "no GPU")
class KernelTest(unittest.TestCase):
    def test_kernel_matches_the_reference_implementation(self):
        torch.manual_seed(0)
        m = torch.nn.Sequential(torch.nn.Linear(1000, 3000), torch.nn.Conv2d(3, 64, 7)).eval()
        m.register_buffer("flags", torch.ones(4097, dtype=torch.bool))
        m.register_buffer("fp16", torch.randn(12345).half())
        base = torch.arange(10001, dtype=torch.uint8)
        m.register_buffer("odd_start", base[1:])  # memory that does not start on a 4-byte boundary
        shield = protect(m, "cuda")
        self.assertFalse(shield.initial_report.changed)
        expected = torch.cat([block_sums(r.copy) for r in shield._regions])
        self.assertTrue(torch.equal(shield._sums(), expected))

    def test_every_length_and_alignment(self):
        m = torch.nn.Linear(2, 2).eval()
        raw = torch.randint(0, 256, (20000,), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))
        for start in (0, 1, 2, 4, 8, 16):
            for size in (1, 2, 3, 5, 15, 16, 17, 511, 4095, 4096, 4097, 8192, 8199):
                m.register_buffer("b%d_%d" % (start, size), raw.clone()[start:start + size])
        shield = protect(m, "cuda")
        self.assertFalse(shield.initial_report.changed)
        self.assertTrue(torch.equal(shield._sums(), torch.cat([block_sums(r.copy) for r in shield._regions])))

    def test_repair_on_the_gpu(self):
        for keep_copy in (True, False):
            m = torch.nn.Linear(2000, 2000).eval()
            shield = protect(m, "cuda", keep_copy=keep_copy)
            gold = m.weight.clone()
            with torch.no_grad():
                m.weight.view(-1).view(torch.int32)[123456] ^= 1 << 5
            report = shield.check()
            self.assertEqual([(e.name, e.offset, e.xor, e.repaired) for e in report.events],
                             [("weight", 493824, 32, True)])
            self.assertTrue(torch.equal(m.weight, gold))

    def test_the_copy_in_ram_is_the_original_memory(self):
        m = torch.nn.Linear(300, 300).eval()
        address = m.weight.data_ptr()
        shield = protect(m, "cuda")
        self.assertEqual(shield._regions[0].copy.data_ptr(), address)
        m.weight.data.zero_()
        self.assertTrue(shield.check().ok)
        self.assertGreater(float(m.weight.abs().sum()), 0)


if __name__ == "__main__":
    unittest.main()
