"""Pinned pool: offload->reload through the pool is bit-identical, blocks are freed and merged, it is
faster than pinning fresh memory, and a full pool falls back to a fresh allocation (counted).

    .venv/bin/python tests/test_pinned_pool.py
"""
import sys
import time
from pathlib import Path

import torch
from transformers import Qwen3Config

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pausekv.kv import AgentKV, PinnedPool, cache_layers, drop, make_cache, offload, reload  # noqa: E402

cfg = Qwen3Config(num_hidden_layers=8, num_key_value_heads=4, head_dim=64, hidden_size=256, num_attention_heads=8)


def agent(T):
    st = AgentKV()
    kv = [(torch.randn(1, 4, T, 64, device="cuda", dtype=torch.bfloat16),
           torch.randn(1, 4, T, 64, device="cuda", dtype=torch.bfloat16)) for _ in range(8)]
    st.cache, st.where = make_cache(kv, cfg), "gpu"
    return st, [(k.clone(), v.clone()) for k, v in kv]


def timed(f):
    torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize()
    return time.perf_counter() - t


ok = True
pool = PinnedPool(int(0.5e9))
# 1. round trip, several agents in the pool at once, mixed sizes
sts = [agent(T) for T in (1000, 3001, 517, 4096)]
for st, _ in sts:
    offload(st, pool=pool)
assert all(st.pin_handle is not None for st, _ in sts)
for st, ref in sts:
    reload(st, cfg)
    same = all(torch.equal(a, b) for (a, b), (c, d) in zip(cache_layers(st.cache), ref) for a, b in [(a, c), (b, d)])
    ok &= same
print("round trip bit-identical:", ok)
# 2. everything released and merged into one free range
merged = pool.free == [(0, pool.n)]
print("free list merged back:", merged, pool.free[:3])
ok &= merged
# 3. drop releases too
st, _ = agent(2000); offload(st, pool=pool); drop(st)
ok &= pool.free == [(0, pool.n)]
# 4. speed: fresh pinning (new size every time) vs pool
fresh = sum(timed(lambda: offload(agent(T)[0])) for T in (1111, 2222, 3333, 4444))
pooled = 0
for T in (1112, 2223, 3334, 4445):
    st, _ = agent(T); pooled += timed(lambda: offload(st, pool=pool)); reload(st, cfg)
print(f"4 offloads: fresh pinning {1000 * fresh:.1f} ms, pool {1000 * pooled:.1f} ms")
ok &= pooled < fresh
# 5. full pool -> fallback, counted, still correct
big = [agent(30000) for _ in range(3)]  # 3 x 8*2*4*30000*64*2 B = 3 x 0.25 GB > 0.5 GB pool
for st, _ in big:
    offload(st, pool=pool)
miss = pool.misses
for st, ref in big:
    reload(st, cfg)
    ok &= all(torch.equal(a, c) and torch.equal(b, d) for (a, b), (c, d) in zip(cache_layers(st.cache), ref))
print("misses when full:", miss, "| pool free again:", pool.free == [(0, pool.n)])
ok &= miss >= 1 and pool.free == [(0, pool.n)]
print("ALL PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
