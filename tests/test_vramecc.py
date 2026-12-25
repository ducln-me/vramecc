"""CPU tests: they need PyTorch but no GPU."""

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vramecc import UnstableMemory, protect  # noqa: E402
from vramecc.code import WORDS, block_sums, locate  # noqa: E402


def flip(t, index, bit):
    """Flip one bit of one 32-bit word of a tensor's memory."""
    with torch.no_grad():
        t.reshape(-1).view(torch.uint8)[4 * index + bit // 8] ^= 1 << (bit % 8)


def model():
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(700, 3), torch.nn.Conv2d(3, 8, 3), torch.nn.BatchNorm2d(8)).eval()
    m.register_buffer("flags", torch.ones(4097, dtype=torch.bool))
    m.register_buffer("fp16", torch.arange(3001, dtype=torch.float16))
    m.register_buffer("scalar", torch.tensor(7))
    m.register_buffer("nothing", torch.empty(0))
    return m


def state(m):
    return {k: v.clone() for k, v in m.state_dict().items()}


class CodeTest(unittest.TestCase):
    def test_every_single_bit_in_every_position_is_located(self):
        torch.manual_seed(1)
        clean = torch.randint(-2**31, 2**31 - 1, (WORDS, WORDS), dtype=torch.int64).to(torch.int32)
        reference = block_sums(clean.view(torch.uint8).reshape(-1))
        rows = torch.arange(WORDS)
        for bit in range(32):
            broken = clean.clone()
            broken[rows, rows] ^= torch.tensor(1 << bit if bit < 31 else -2**31, dtype=torch.int32)
            delta = block_sums(broken.view(torch.uint8).reshape(-1)) - reference
            for block in range(WORDS):
                index, error = locate(delta[block])
                self.assertEqual(index, block)
                self.assertEqual(int(broken[block, index]) - error, int(clean[block, index]))

    def test_two_or_three_wrong_words_are_seen_and_two_are_never_miscorrected(self):
        torch.manual_seed(2)
        generator = torch.Generator().manual_seed(3)
        clean = torch.randint(-2**31, 2**31 - 1, (2000, WORDS), dtype=torch.int64).to(torch.int32)
        reference = block_sums(clean.view(torch.uint8).reshape(-1))
        for wrong in (2, 3):
            broken = clean.clone()
            for block in range(2000):
                at = torch.randperm(WORDS, generator=generator)[:wrong]
                broken[block, at] ^= (1 << torch.randint(0, 31, (wrong,), generator=generator)).to(torch.int32)
            delta = block_sums(broken.view(torch.uint8).reshape(-1)) - reference
            self.assertTrue(bool((delta != 0).any(1).all()))
            if wrong == 2:
                self.assertTrue(all(locate(d) is None for d in delta))

    def test_worst_case_values_do_not_overflow(self):
        data = torch.full((WORDS,), -2**31, dtype=torch.int32).view(torch.uint8)
        total = sum(i * i for i in range(1, WORDS + 1))
        self.assertEqual(block_sums(data)[0].tolist()[2], -2**31 * total)


class ShieldTest(unittest.TestCase):
    def broken(self, keep_copy):
        m = model()
        shield = protect(m, "cpu", keep_copy=keep_copy)
        gold = state(m)
        flip(m[0].weight, 300, 5)
        flip(m.flags, 1024, 0)  # the single byte after the first 4 KiB
        flip(m.fp16, 1500, 14)
        flip(m[2].running_var, 2, 31)
        report = shield.check()
        return m, shield, gold, report

    def test_repair_with_and_without_a_copy(self):
        for keep_copy in (True, False):
            m, shield, gold, report = self.broken(keep_copy)
            self.assertEqual({(e.name, e.offset, e.xor) for e in report.events},
                             {("0.weight", 1200, 1 << 5), ("flags", 4096, 1), ("fp16", 6000, 1 << 14),
                              ("2.running_var", 8, 1 << 31)})
            self.assertTrue(report.ok and report.changed)
            self.assertFalse(shield.check().changed)
            for name, value in m.state_dict().items():
                self.assertTrue(torch.equal(value, gold[name]), name)

    def test_two_wrong_words_need_the_copy(self):
        for keep_copy, expected in ((True, True), (False, False)):
            m = model()
            shield = protect(m, "cpu", keep_copy=keep_copy)
            flip(m[0].weight, 1, 3)
            flip(m[0].weight, 2, 3)
            report = shield.check()
            self.assertEqual(report.ok, expected)
            self.assertEqual({e.name for e in report.events}, {"0.weight"})

    def test_channels_last_and_tied_weights(self):
        torch.manual_seed(0)
        m = torch.nn.Sequential(torch.nn.Conv2d(3, 16, 3), torch.nn.Linear(9, 9, bias=False),
                                torch.nn.Linear(9, 9, bias=False)).to(memory_format=torch.channels_last).eval()
        m[2].weight = m[1].weight
        shield = protect(m, "cpu")
        gold = state(m)
        flip(m[1].weight, 4, 7)
        with torch.no_grad():
            m[0].weight[1, 2, 0, 1] += 1
        self.assertEqual(len(shield.check().events), 2)
        self.assertTrue(all(torch.equal(v, gold[k]) for k, v in m.state_dict().items()))

    def test_views_with_gaps_are_refused_unless_excluded(self):
        m = torch.nn.Linear(4, 4).eval()
        m.register_buffer("strided", torch.arange(64.0)[::2])
        with self.assertRaisesRegex(ValueError, "exclude"):
            protect(m, "cpu")
        self.assertEqual(protect(m, "cpu", exclude=["strided"]).unprotected, ["strided"])

    def test_reference_from_a_state_dict(self):
        m = model()
        reference = state(m)
        flip(m[0].weight, 0, 0)  # damaged while loading
        shield = protect(m, "cpu", reference=reference)
        self.assertEqual([e.name for e in shield.initial_report.events], ["0.weight"])
        self.assertTrue(torch.equal(m[0].weight, reference["0.weight"]))
        with self.assertRaisesRegex(ValueError, "same shape"):
            protect(m, "cpu", reference=dict(reference, **{"0.weight": torch.zeros(1)}))

    def test_replaced_parameter_is_noticed(self):
        m = model()
        shield = protect(m, "cpu")
        m[0].weight = torch.nn.Parameter(m[0].weight.detach().clone())
        with self.assertRaisesRegex(UnstableMemory, "protect the model again"):
            shield.check()


class RunTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = torch.nn.Linear(16, 16).eval()
        self.shield = protect(self.model, "cpu")
        self.x = torch.ones(16)
        with torch.no_grad():
            self.clean = self.model(self.x)

    def test_result_is_recomputed_after_a_repair(self):
        calls = []

        def forward():
            if not calls:
                flip(self.model.weight, 3, 30)
            calls.append(1)
            with torch.no_grad():
                return self.model(self.x)

        self.assertTrue(torch.equal(self.shield.run(forward), self.clean))
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(self.shield.last_report.events), 1)

    def test_gives_up_instead_of_returning_a_doubtful_result(self):
        def forward():
            flip(self.model.weight, 3, 30)

        with self.assertRaises(UnstableMemory):
            self.shield.run(forward, retries=2)
        self.assertEqual(len(self.shield.last_report.events), 3)


if __name__ == "__main__":
    unittest.main()
