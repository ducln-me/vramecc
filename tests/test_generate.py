"""KV cache protection. Runs on the CPU, and on the GPU too if there is one."""

import os
import random
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vramecc import UnstableMemory, protect  # noqa: E402
from vramecc.kv import KVCode  # noqa: E402

try:
    import transformers
except ImportError:
    transformers = None

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def flip(t, index, bit):
    """Flip one bit of one 32-bit word of a tensor's memory."""
    with torch.no_grad():
        t.view(-1).view(torch.int32)[index] ^= (1 << bit) if bit < 31 else -2**31


def cache(device, tokens, dim, dtype=torch.bfloat16):
    kernel = None
    tensors = [torch.zeros(2, 3, tokens, dim, dtype=dtype, device=device) for _ in range(4)]
    if device == "cuda":
        from vramecc.cuda import Kernel
        kernel = Kernel(torch.device("cuda", torch.cuda.current_device()))
    return KVCode(tensors, ["t%d" % i for i in range(4)], kernel)


def write(code, count):
    for t in code.tensors:
        t[:, :, code.used:code.used + count] = torch.randn(2, 3, count, t.shape[3]).to(t)
    code.append(count)


class KVCodeTest(unittest.TestCase):
    # (tokens, dim): blocks that divide 4 KiB, blocks that do not, and a last block that is cut short
    SHAPES = [(256, 64), (200, 48), (101, 64), (30, 64)]

    def setUp(self):
        torch.manual_seed(0)
        random.seed(0)

    def each(self):
        for device in DEVICES:
            for tokens, dim in self.SHAPES:
                with self.subTest(device=device, tokens=tokens, dim=dim):
                    yield device, tokens, dim

    def test_growing_in_any_steps_gives_the_code_of_the_whole(self):
        for device, tokens, dim in self.each():
            steps, whole = cache(device, tokens, dim), cache(device, tokens, dim)
            while steps.used < tokens:
                write(steps, min(random.choice([1, 1, 3, 37, 80]), tokens - steps.used))
                self.assertEqual(steps.check(), [])
            for a, b in zip(steps.tensors, whole.tensors):
                b.copy_(a)
            whole.append(tokens)
            self.assertTrue(torch.equal(steps.code, whole.code) and torch.equal(steps.mirror, whole.code))
            self.assertRaises(ValueError, steps.append, 1)

    def test_every_single_wrong_word_is_repaired(self):
        for device, tokens, dim in self.each():
            code = cache(device, tokens, dim)
            write(code, tokens - 3)
            gold = [t.clone() for t in code.tensors]
            for _ in range(60):
                which, bit = random.randrange(4), random.randrange(32)
                word = random.randrange(6) * tokens * dim // 2 + random.randrange(code.used * dim // 2)
                flip(code.tensors[which], word, bit)
                events = code.check()
                self.assertEqual([(e.name, e.offset, e.xor, e.repaired) for e in events],
                                 [("t%d" % which, 4 * word, 1 << bit, True)])
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(code.tensors, gold)))

    def test_damaged_code_does_not_touch_the_cache(self):
        for device, tokens, dim in self.each():
            code = cache(device, tokens, dim)
            write(code, tokens - 3)
            gold = [t.clone() for t in code.tensors]
            for part in (code.code, code.mirror):
                part.view(-1)[random.randrange(part.numel())] ^= 1 << 40
                events = code.check()
                self.assertEqual([(e.offset, e.repaired) for e in events], [(-1, True)])
                self.assertEqual(code.check(), [])
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(code.tensors, gold)))

    def test_two_wrong_words_in_a_block_are_reported_not_repaired(self):
        for device, tokens, dim in self.each():
            code = cache(device, tokens, dim)
            write(code, tokens)
            flip(code.tensors[1], 0, 3)
            flip(code.tensors[1], 40, 9)
            self.assertEqual([(e.name, e.repaired) for e in code.check()], [("t1", False)])

    def test_rollback(self):
        for device, tokens, dim in self.each():
            for start in (5, code_block(dim) if code_block(dim) < tokens else 7):
                code = cache(device, tokens, dim)
                write(code, start)
                before = [t.clone() for t in code.tensors]
                mark = code.mark()
                write(code, min(70, tokens - start))
                code.rollback(mark)
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(code.tensors, before)))
                self.assertEqual(code.check(), [])
                write(code, tokens - start)
                self.assertEqual(code.check(), [])


def code_block(dim):
    return 4096 // (2 * dim)


@unittest.skipIf(transformers is None, "transformers is not installed")
class GenerateTest(unittest.TestCase):
    NEW = 60

    def build(self, device, **changes):
        torch.manual_seed(0)
        config = dict(vocab_size=300, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=256, eos_token_id=None, bos_token_id=None,
                      pad_token_id=0)
        config = transformers.Qwen2Config(**dict(config, **changes))
        model = transformers.Qwen2ForCausalLM(config).eval()
        shield = protect(model, device)
        return model, shield, torch.randint(1, 300, (3, 21), generator=torch.Generator().manual_seed(1))

    def faults(self, model, at, damage):
        """Call damage(cache) once, just before forward pass number ``at``."""
        calls = []

        def hook(module, args, kwargs):
            calls.append(1)
            if len(calls) == at or at == 0:
                damage(kwargs["past_key_values"])
        handle = model.register_forward_pre_hook(hook, with_kwargs=True)
        self.addCleanup(handle.remove)
        return calls

    def test_same_tokens_as_transformers(self):
        for device in DEVICES:
            model, shield, x = self.build(device)
            expected = model.generate(x.to(device), attention_mask=torch.ones_like(x).to(device), do_sample=False,
                                      max_new_tokens=self.NEW).cpu()
            for every in (1, 7, 16, 100):
                self.assertTrue(torch.equal(shield.generate(x, self.NEW, every=every), expected))
                self.assertFalse(shield.last_report.changed)

    def test_padded_prompts(self):
        for device in DEVICES:
            model, shield, x = self.build(device)
            mask = torch.ones_like(x)
            mask[1, :8] = 0
            together = shield.generate(x, self.NEW, attention_mask=mask)
            alone = shield.generate(x[1:2, 8:], self.NEW)
            self.assertTrue(torch.equal(together[1, 21:], alone[0, 13:]))
            with self.assertRaisesRegex(ValueError, "left"):
                shield.generate(x, 4, attention_mask=mask.flip(1))

    def test_stops_at_the_end_token(self):
        model, shield, x = self.build("cpu")
        full = shield.generate(x, self.NEW)[:, 21:]
        end = int(full[0, 9])
        first = [row.tolist().index(end) if end in row.tolist() else self.NEW for row in full]
        got = shield.generate(x, self.NEW, eos_token_id=end, pad_token_id=299)[:, 21:]
        self.assertEqual(got.shape[1], min(self.NEW, max(first) + 1))
        for row, clean, n in zip(got, full, first):
            self.assertTrue(torch.equal(row[:n + 1], clean[:n + 1]))
            self.assertTrue(bool((row[n + 1:] == 299).all()))

    def test_flipped_bits_do_not_change_the_text(self):
        def in_cache(cache):
            flip(cache.layers[1].values, 5, 30)

        def twice_in_a_block(cache):
            flip(cache.layers[0].keys, 5, 30)
            flip(cache.layers[0].keys, 9, 30)

        for device in DEVICES:
            model, shield, x = self.build(device)
            clean = shield.generate(x, self.NEW)

            def in_weight(cache, model=model):
                flip(model.model.layers[0].mlp.up_proj.weight, 11, 30)

            for damage, name, restart in ((in_cache, "kv.1.values", False), (twice_in_a_block, "kv.0.keys", True),
                                          (in_weight, "model.layers.0.mlp.up_proj.weight", False)):
                with self.subTest(device=device, damage=name):
                    calls = self.faults(model, 40, damage)
                    self.assertTrue(torch.equal(shield.generate(x, self.NEW), clean))
                    self.assertEqual([(e.name, e.repaired) for e in shield.last_report.events], [(name, not restart)])
                    self.assertEqual(shield.last_report.repeated, 49 if restart else 16)
                    self.assertEqual(len(calls), self.NEW + shield.last_report.repeated)
                    self.doCleanups()

    def test_weight_damaged_during_the_prompt(self):
        model, shield, x = self.build("cpu")
        clean = shield.generate(x, self.NEW)
        self.faults(model, 1, lambda cache: flip(model.lm_head.weight, 3, 30))
        self.assertTrue(torch.equal(shield.generate(x, self.NEW), clean))
        self.assertEqual(shield.last_report.repeated, 1)

    def test_sampling_is_repeated_with_the_same_random_numbers(self):
        for device in DEVICES:
            model, shield, x = self.build(device)

            def choose(logits):
                return torch.multinomial(logits.float().softmax(-1), 1)

            torch.manual_seed(5)
            clean = shield.generate(x, self.NEW, choose=choose)
            self.assertFalse(torch.equal(clean, shield.generate(x, self.NEW)))
            self.faults(model, 30, lambda cache: flip(cache.layers[0].keys, 5, 30))
            torch.manual_seed(5)
            self.assertTrue(torch.equal(shield.generate(x, self.NEW, choose=choose), clean))
            self.assertTrue(shield.last_report.changed)

    def test_gives_up_when_faults_never_stop(self):
        model, shield, x = self.build("cpu")
        self.faults(model, 0, lambda cache: flip(model.lm_head.weight, 3, 30))
        with self.assertRaises(UnstableMemory):
            shield.generate(x, self.NEW, retries=3)

    def test_other_kinds_of_cache_are_refused(self):
        model, shield, x = self.build("cpu", use_sliding_window=True, sliding_window=8, max_window_layers=0)
        with self.assertRaisesRegex(ValueError, "full attention"):
            shield.generate(x, 4)


if __name__ == "__main__":
    unittest.main()
