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

    def test_the_first_damaged_block_is_named(self):
        m = torch.nn.Sequential(torch.nn.Linear(100, 100), torch.nn.Linear(2000, 1000), torch.nn.Linear(3, 3)).eval()
        shield = protect(m, "cuda")
        self.assertIsNone(shield._first_difference())
        for region in shield._regions:
            for byte in (0, region.data.numel() // 2, region.data.numel() - 1):
                region.data[byte] ^= 64
                self.assertEqual(shield._first_difference(), region.first + byte // 4096)
                region.data[byte] ^= 64
        shield._regions[-1].data[0] ^= 1
        shield._regions[2].data[5000] ^= 1
        self.assertEqual(shield._first_difference(), shield._regions[2].first + 1)

    def test_damaged_inputs_of_the_check_are_seen_and_harmless(self):
        torch.manual_seed(0)
        m = torch.nn.Sequential(*[torch.nn.Linear(n, 700) for n in (1, 5, 300, 2000)]).eval()
        shield = protect(m, "cuda")
        kernel, table, reference = shield._kernel, shield._table.numpy(), shield._reference.numpy()
        for entry in range(len(table)):
            for column in range(4):
                for bit in range(63):
                    table[entry, column] ^= 1 << bit
                    self.assertIsNotNone(shield._first_difference())
                    self.assertTrue(shield._bad(shield._sums()))
                    table[entry, column] ^= 1 << bit
        for block in (0, 7, len(reference) - 1):
            for bit in range(63):
                reference[block, bit % 3] ^= 1 << bit
                self.assertEqual(shield._first_difference(), block)
                reference[block, bit % 3] ^= 1 << bit
        self.assertFalse(shield.check().changed)

        # the other way of cutting regions, used for the KV cache
        whole = shield._sums()
        size = shield._regions[-2].data.numel() // 4096 * 4096
        part = shield._table[-2:-1].pin_memory()
        rows = kernel.sums(part, size // 4096, size // 4096, 4096).cpu()
        first = shield._regions[-2].first
        self.assertTrue(torch.equal(rows, whole[first:first + len(rows)]))
        beyond = kernel.sums(part, len(rows) + 2, len(rows) + 2, 4096).cpu()  # does not read past the region
        self.assertTrue(torch.equal(beyond[-1], torch.full((3,), 2**63 - 1)))

    def test_a_fault_that_is_gone_on_the_second_read(self):
        shield = protect(torch.nn.Linear(2000, 2000).eval(), "cuda")
        shield._first_difference = lambda: 5
        report = shield.check()
        self.assertEqual([(e.name, e.transient) for e in report.events], [("weight", True)])
        shield._first_difference = lambda: -1
        self.assertTrue(shield.check().ok)


if __name__ == "__main__":
    unittest.main()
