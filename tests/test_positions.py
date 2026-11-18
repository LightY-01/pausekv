"""Correctness test A: pruning the cache must equal *masking* the same tokens.

Reference: keep the full cache, feed new tokens with a 2D attention mask that hides the dropped slots.
Ours:      physically remove the dropped slots, feed new tokens with logical position_ids and
           physical cache_position.
Both must give the same logits (fp32: ~1e-4). A negative control uses wrong (physical) RoPE positions
and must FAIL, which shows the test is sensitive.

    uv run python tests/test_positions.py --model models/Qwen3-0.6B --dtype float32
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pausekv.kv import AgentKV, cache_layers, compress, make_cache  # noqa: E402
from pausekv.lm import LM  # noqa: E402

TEXT = ("The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is named after "
        "the engineer Gustave Eiffel, whose company designed and built the tower from 1887 to 1889. ") * 40


def clone_kv(cache):
    return [(k.clone(), v.clone()) for k, v in cache_layers(cache)]


@torch.no_grad()
def ref_forward(lm, kv, ids, start, mask_keep):
    """Full cache + mask. kv is consumed (cache grows)."""
    cache = make_cache(kv, lm.config)
    outs = []
    n0 = mask_keep.numel()
    for j, t in enumerate(ids):
        mask = torch.cat([mask_keep, torch.ones(j + 1, dtype=torch.long, device=lm.device)])[None]
        out = lm.model(input_ids=torch.tensor([[t]], device=lm.device),
                       position_ids=torch.tensor([[start + j]], device=lm.device),
                       cache_position=torch.tensor([n0 + j], device=lm.device),
                       attention_mask=mask, past_key_values=cache, use_cache=True, logits_to_keep=1)
        outs.append(out.logits[0, -1].float())
    return outs


@torch.no_grad()
def our_forward(lm, st, ids, wrong_positions=False):
    outs = []
    for t in ids:
        if wrong_positions:  # negative control: RoPE position = physical slot
            n = st.phys_len
            out = lm.model(input_ids=torch.tensor([[t]], device=lm.device),
                           position_ids=torch.tensor([[n]], device=lm.device),
                           cache_position=torch.tensor([n], device=lm.device),
                           past_key_values=st.cache, use_cache=True, logits_to_keep=1)
            st.tokens.append(t); st.spans[-1].end += 1
            st.slot_span = np.append(st.slot_span, st.spans[-1].id)
            st.slot_done = np.append(st.slot_done, False)
            outs.append(out.logits[0, -1].float())
        else:
            outs.append(lm.feed(st, [t]))
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--prefix", type=int, default=800)
    ap.add_argument("--drop_frac", type=float, default=0.5)
    ap.add_argument("--new", type=int, default=12)
    ap.add_argument("--tol", type=float, default=None)
    a = ap.parse_args()
    tol = a.tol or (2e-3 if a.dtype == "float32" else 0.25)
    lm = LM(a.model, dtype=a.dtype)
    ids = lm.tok(TEXT, add_special_tokens=False)["input_ids"]
    prefix, new = ids[: a.prefix], ids[a.prefix: a.prefix + a.new]
    rng = np.random.default_rng(0)

    st = AgentKV()
    st.add_span("system", 0, 0)
    lm.feed(st, prefix)
    full_kv = clone_kv(st.cache)
    T = st.phys_len

    # dropped slots: random drop_frac of [4, T-32)
    cand = np.arange(4, T - 32)
    dropped = np.sort(rng.choice(cand, int(a.drop_frac * len(cand)), replace=False))
    keep = np.setdiff1d(np.arange(T), dropped)
    mask_keep = torch.ones(T, dtype=torch.long, device=lm.device)
    mask_keep[torch.as_tensor(dropped, device=lm.device)] = 0

    results = {}
    # 1) r = 1.0 path: prune nothing via the real code path == plain continuation
    st1 = copy.copy(st); st1.cache = make_cache(clone_kv(st.cache), lm.config); st1.tokens = list(st.tokens)
    st1.spans = copy.deepcopy(st.spans)
    compress(st1, lm.config, "uniform", 1.0, 1, shared_idx=np.arange(T))
    a1 = our_forward(lm, st1, new)
    b1 = ref_forward(lm, clone_kv(make_cache(full_kv, lm.config)), new, T, torch.ones(T, dtype=torch.long, device=lm.device))
    results["keep_all (r=1.0 path) vs full"] = a1, b1

    # 2) real pruning vs masking
    st2 = copy.copy(st); st2.cache = make_cache(clone_kv(make_cache(full_kv, lm.config)), lm.config)
    st2.tokens = list(st.tokens); st2.spans = copy.deepcopy(st.spans)
    compress(st2, lm.config, "uniform", 0.5, 1, shared_idx=keep)
    assert st2.phys_len == len(keep) and st2.logical_len == T
    a2 = our_forward(lm, st2, new)
    b2 = ref_forward(lm, clone_kv(make_cache(full_kv, lm.config)), new, T, mask_keep)
    results[f"prune {len(dropped)}/{T} vs mask"] = a2, b2

    # 3) negative control: wrong RoPE positions must disagree
    st3 = copy.copy(st); st3.cache = make_cache(clone_kv(make_cache(full_kv, lm.config)), lm.config)
    st3.tokens = list(st.tokens); st3.spans = copy.deepcopy(st.spans)
    compress(st3, lm.config, "uniform", 0.5, 1, shared_idx=keep)
    a3 = our_forward(lm, st3, new, wrong_positions=True)
    results["NEGATIVE CONTROL wrong positions vs mask"] = a3, b2

    ok = True
    for name, (x, y) in results.items():
        diff = max(float((u - v).abs().max()) for u, v in zip(x, y))
        same_top = sum(int(u.argmax() == v.argmax()) for u, v in zip(x, y))
        neg = name.startswith("NEGATIVE")
        passed = (diff > tol * 10) if neg else (diff <= tol)
        ok &= passed
        print(f"{'PASS' if passed else 'FAIL'}  {name}: max|dlogit|={diff:.2e} (tol {tol:g}) top1 same {same_top}/{len(x)}")
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
