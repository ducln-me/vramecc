"""Text generation with Hugging Face transformers that checks the weights and the KV cache along the way."""

import inspect

import torch

from .kv import KVCode
from .shield import Report, UnstableMemory


def _new_cache(model, length):
    from transformers import StaticCache

    cache = StaticCache(config=model.config, max_cache_len=length)
    kinds = {type(layer).__name__ for layer in getattr(cache, "layers", [])}
    if kinds != {"StaticLayer"}:
        raise ValueError("Only models with plain full attention in every layer are supported, not %s"
                         % (", ".join(sorted(kinds)) or "this version of transformers"))
    return cache


def _protect_cache(shield, cache):
    tensors = [t for layer in cache.layers for t in (layer.keys, layer.values)]
    names = ["kv.%d.%s" % (i, kind) for i in range(len(cache.layers)) for kind in ("keys", "values")]
    return KVCode(tensors, names, shield._kernel)


def _random_state(device):
    return torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == "cuda" else None


def _set_random_state(state, device):
    torch.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state(state[1], device)


def _greedy(logits):
    return logits.argmax(-1)


def _ids(value):
    return [] if value is None else [int(v) for v in (value if isinstance(value, (list, tuple)) else [value])]


@torch.no_grad()
def generate(shield, input_ids, max_new_tokens, attention_mask=None, eos_token_id=None, pad_token_id=None,
             choose=None, every=16, retries=20):
    """See Shield.generate()."""
    model, device = shield.model, shield.device
    if max_new_tokens < 1 or every < 1:
        raise ValueError("max_new_tokens and every must be at least 1")
    config = getattr(model, "generation_config", None)
    eos = _ids(eos_token_id if eos_token_id is not None else getattr(config, "eos_token_id", None))
    pad = pad_token_id if pad_token_id is not None else getattr(config, "pad_token_id", None)
    pad = pad if pad is not None else eos[0] if eos else 0
    accepted = inspect.signature(model.forward).parameters
    prompt = input_ids.to("cpu")
    batch, width = prompt.shape
    mask = None
    if attention_mask is not None and not bool(attention_mask.all()):
        if not bool(attention_mask[:, -1].all()):
            raise ValueError("Pad the prompts on the left")
        mask = torch.cat([attention_mask.to("cpu").long(), torch.ones(batch, max_new_tokens, dtype=torch.long)], 1)

    def step(cache, tokens, used, mask_here):
        """Feed tokens that come after the first ``used`` ones; return the next token of each sequence."""
        end = used + tokens.shape[1]
        extra = {}
        if "logits_to_keep" in accepted:
            extra["logits_to_keep"] = 1
        if "cache_position" in accepted:
            extra["cache_position"] = torch.arange(used, end, device=device)
        if mask_here is not None:
            extra["attention_mask"] = mask_here[:, :end]
            extra["position_ids"] = (mask_here[:, :end].cumsum(1) - 1).clamp(min=0)[:, used:]
        logits = model(input_ids=tokens, past_key_values=cache, use_cache=True, **extra).logits[:, -1]
        return (choose or _greedy)(logits).reshape(batch, 1)

    # Tokens leave the GPU as soon as they are verified, and each window starts from the copy on the CPU.
    done = torch.zeros((batch, max_new_tokens), dtype=prompt.dtype)
    count = failures = restarts = 0
    cache = code = None
    report = shield.last_report = Report()
    first_state = _random_state(device) if choose else None
    while count < max_new_tokens:
        state = _random_state(device) if choose else None
        mask_here = None if mask is None else mask.to(device)
        if code is None:
            cache = None  # free the old one first
            cache = _new_cache(model, width + max_new_tokens)
            new = [step(cache, prompt.to(device), 0, mask_here)]
            latest = shield.check()
        else:
            mark = code.mark()
            new = [done[:, count - 1:count].to(device)]
            for _ in range(min(every, max_new_tokens - count)):
                new.append(step(cache, new[-1], code.used, mask_here))
                code.append(1)
            new = new[1:]
            latest = shield.check()
        if not latest.ok:
            report.events += latest.events
            raise UnstableMemory("The weights could not be repaired, last in %s" % latest.events[-1].name)
        cache_events = code.check() if code is not None else []
        if latest.changed or cache_events:
            report.events += latest.events + cache_events
            report.repeated += len(new)
            failures += 1
            lost = not all(e.repaired for e in cache_events)
            restarts += lost
            if max(failures, restarts) > retries:
                raise UnstableMemory("The memory kept changing: %d events, last in %s"
                                     % (len(report.events), report.events[-1].name))
            if lost:  # start again from the prompt
                report.repeated += count
                code, count, state = None, 0, first_state
            elif code is not None:
                code.rollback(mark)
                for layer in cache.layers:
                    if hasattr(layer, "cumulative_length"):
                        layer.cumulative_length.fill_(code.used)
            if choose:
                _set_random_state(state, device)
            continue
        if code is None:
            code = _protect_cache(shield, cache)
            code.append(width)
        failures = 0
        done[:, count:count + len(new)] = torch.cat(new, 1).to("cpu")
        count += len(new)
        if eos and bool(torch.isin(done[:, :count], torch.tensor(eos)).any(1).all()):
            break
    done = done[:, :count]
    if eos:
        ended = torch.isin(done, torch.tensor(eos)).long().cumsum(1)
        after = ended - torch.isin(done, torch.tensor(eos)).long() > 0
        done = done.masked_fill(after, pad)[:, :int((~after).sum(1).max())]
    return torch.cat([prompt, done], 1)
