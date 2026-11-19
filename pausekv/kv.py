"""KV state of one agent and the four pause actions: keep, offload, recompute (drop), compress.

Position rule (the main trap):
  * position_ids  = LOGICAL position (number of tokens the agent has ever seen) -> RoPE stays right.
  * cache_position = PHYSICAL slot index (current cache length)            -> cache writes + causal mask.
After pruning, logical > physical. Cached keys already carry their original RoPE rotation.
"""
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from transformers import DynamicCache

# span types
SYSTEM, USER, ASSISTANT, TOOL = "system", "user", "assistant", "tool"
UNIFORM_BLOCK = -1  # span id for slots produced by uniform compression (mixed origin)


def cache_layers(cache):
    """List of (k, v) tensors, one per layer. Works with the transformers 5.x DynamicCache."""
    if hasattr(cache, "layers"):
        return [(l.keys, l.values) for l in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


def make_cache(kv, config):
    cache = DynamicCache(config=config)
    for i, (k, v) in enumerate(kv):
        cache.update(k, v, i)
    return cache


def kv_bytes(n_slots, config, bytes_per=2):
    hd = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    return 2 * config.num_hidden_layers * config.num_key_value_heads * hd * bytes_per * n_slots


@dataclass
class Span:
    id: int
    type: str
    turn: int
    start: int  # logical start
    end: int    # logical end (exclusive)


@dataclass
class AgentKV:
    """Everything needed to pause / resume one agent."""
    tokens: list = field(default_factory=list)       # every token id fed to the model, in order
    spans: list = field(default_factory=list)
    slot_span: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    slot_done: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))  # compressed or protected
    cache: object = None            # DynamicCache on GPU, or None
    cpu_kv: list = None             # offloaded (k, v) pinned CPU tensors
    where: str = "none"             # gpu | cpu | dropped | none
    pin_handle: tuple = None        # (PinnedPool, block range) while cpu_kv lives in a pool
    qwin: dict = field(default_factory=dict)  # layer -> rotated query rows of last W tokens [1,Hq,W,d]

    @property
    def logical_len(self):
        return len(self.tokens)

    @property
    def phys_len(self):
        return len(self.slot_span)

    def add_span(self, type_, turn, n):
        s = Span(len(self.spans), type_, turn, self.logical_len, self.logical_len + n)
        self.spans.append(s)
        return s

    def slots_by_type(self):
        out = {}
        for sid in self.slot_span:
            t = "uniform" if sid == UNIFORM_BLOCK else self.spans[sid].type
            out[t] = out.get(t, 0) + 1
        return out


# ---------------------------------------------------------------- actions

class PinnedPool:
    """One pinned host buffer, pinned ONCE at start-up; each offload takes a piece of it.

    Why: pinning fresh host pages runs at ~0.8 GB/s, copying into already-pinned pages at ~55 GB/s
    (bench_costs: first offload of each size 0.8 GB/s, repeats 55 GB/s). Allocating new pinned tensors per
    offload made Exp2 offloads ~20x slower than the cost model assumed. First-fit over 2 MiB blocks.
    """
    ALIGN = 512

    def __init__(self, nbytes, block=2 << 20):
        self.block = block
        self.n = max(1, math.ceil(nbytes / block))
        t = time.perf_counter()
        self.buf = torch.empty(self.n * block, dtype=torch.uint8, pin_memory=True)
        self.pin_s = time.perf_counter() - t
        self.free = [(0, self.n)]  # sorted (start_block, n_blocks)
        self.misses = 0            # offloads that did not fit (fell back to a fresh pinned allocation)
        self.used_peak = 0

    def alloc(self, nbytes):
        need = max(1, math.ceil(nbytes / self.block))
        for i, (s, n) in enumerate(self.free):
            if n >= need:
                self.free[i:i + 1] = [(s + need, n - need)] if n > need else []
                used = self.n - sum(n for _, n in self.free)
                self.used_peak = max(self.used_peak, used * self.block)
                return (s, need)
        self.misses += 1
        return None

    def release(self, h):
        s, n = h
        fr = sorted(self.free + [(s, n)])
        merged = []
        for a, m in fr:
            if merged and merged[-1][0] + merged[-1][1] == a:
                merged[-1] = (merged[-1][0], merged[-1][1] + m)
            else:
                merged.append((a, m))
        self.free = merged

    def tensors(self, h, like):
        """Views into the block range h, one per tensor in `like` (same shape/dtype)."""
        off = h[0] * self.block
        out = []
        for x in like:
            nb = x.numel() * x.element_size()
            out.append(self.buf[off:off + nb].view(x.dtype).view(x.shape))
            off += -(-nb // self.ALIGN) * self.ALIGN
        return out


def offload(st: AgentKV, non_blocking=True, pool: PinnedPool = None):
    assert st.where == "gpu"
    layers = cache_layers(st.cache)
    flat = [x for kv in layers for x in kv]
    h = None
    if pool is not None:
        total = sum(-(-x.numel() * x.element_size() // PinnedPool.ALIGN) * PinnedPool.ALIGN for x in flat)
        h = pool.alloc(total)
    if h is not None:
        dst = pool.tensors(h, flat)
        st.pin_handle = (pool, h)
    else:
        dst = [torch.empty(x.shape, dtype=x.dtype, pin_memory=True) for x in flat]
        st.pin_handle = None
    for d, x in zip(dst, flat):
        d.copy_(x, non_blocking=non_blocking)
    st.cpu_kv = [(dst[2 * i], dst[2 * i + 1]) for i in range(len(layers))]
    torch.cuda.synchronize()
    st.cache = None
    st.where = "cpu"


def _release_pinned(st: AgentKV):
    h = getattr(st, "pin_handle", None)
    if h is not None:
        h[0].release(h[1])
    st.pin_handle = None


def reload(st: AgentKV, config, device="cuda"):
    assert st.where == "cpu"
    kv = [(k.to(device, non_blocking=True), v.to(device, non_blocking=True)) for k, v in st.cpu_kv]
    torch.cuda.synchronize()  # copies finished -> the pinned piece can be reused
    st.cache = make_cache(kv, config)
    st.cpu_kv = None
    _release_pinned(st)
    st.where = "gpu"


def drop(st: AgentKV):
    """Recompute action, part 1: free the cache, keep token ids. Re-prefill happens on resume."""
    st.cache = None
    st.cpu_kv = None
    _release_pinned(st)
    st.where = "dropped"


# ---------------------------------------------------------------- compression

def _rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class QueryCapture:
    """Forward pre-hooks on every attention layer. Keeps the RoPE-rotated queries of the
    last W tokens fed to the model, written into `self.target` (the active agent's qwin)."""

    def __init__(self, model, window=32):
        self.window = window
        self.target = None
        self.enabled = True
        self.handles = []
        for i, layer in enumerate(model.model.layers):
            self.handles.append(layer.self_attn.register_forward_pre_hook(self._hook(i), with_kwargs=True))

    def _hook(self, i):
        def fn(mod, args, kwargs):
            if not self.enabled or self.target is None:
                return
            h = kwargs.get("hidden_states", args[0] if args else None)
            cos, sin = kwargs["position_embeddings"]
            W = self.window
            h, cos, sin = h[:, -W:], cos[:, -W:], sin[:, -W:]
            with torch.no_grad():
                q = mod.q_proj(h).view(h.shape[0], h.shape[1], -1, mod.head_dim)
                q = mod.q_norm(q).transpose(1, 2)  # [b, Hq, w, d]
                c, s = cos.unsqueeze(1), sin.unsqueeze(1)
                q = q * c + _rotate_half(q) * s
            prev = self.target.get(i)
            self.target[i] = q if prev is None else torch.cat([prev, q], dim=2)[:, :, -W:]
        return fn


def layer_scores(q, k, pool=7):
    """SnapKV-style score per cached slot for one layer.
    q: [1, Hq, w, d] rotated queries of the last w tokens (which are the last w cache slots).
    k: [1, Hkv, T, d]. Returns [T] float32 (mean over heads; same indices kept for all heads)."""
    _, Hq, w, d = q.shape
    Hkv, T = k.shape[1], k.shape[2]
    g = Hq // Hkv
    qf = q[0].float().view(Hkv, g, w, d)
    kf = k[0].float()
    logits = torch.einsum("hgwd,htd->hgwt", qf, kf) / math.sqrt(d)
    qpos = torch.arange(T - w, T, device=k.device)
    mask = torch.arange(T, device=k.device)[None, :] > qpos[:, None]  # [w, T] causal
    logits.masked_fill_(mask, float("-inf"))
    att = logits.softmax(-1).sum(2).mean(1)  # [Hkv, T]
    s = att.mean(0)
    if pool > 1:
        s = torch.nn.functional.avg_pool1d(s[None, None], pool, stride=1, padding=pool // 2)[0, 0][:T]
    return s


def eligible_groups(st: AgentKV, mode, cur_turn, sink=4, window=32):
    """Groups of slot indices to compress (each group keeps ceil(r*n) slots).
    part-aware delayed  : assistant/tool spans of turns <= cur_turn-2, not yet compressed
    part-aware immediate: assistant/tool spans of turns <= cur_turn-1
    uniform             : one group = all not-yet-compressed slots in [sink, T-window)."""
    T = st.phys_len
    free = ~st.slot_done
    if mode == "uniform":
        idx = np.nonzero(free[:max(T - window, 0)])[0]
        idx = idx[idx >= sink]
        return [idx] if len(idx) else []
    cutoff = cur_turn - (2 if mode == "delayed" else 1)
    groups = []
    for s in st.spans:
        if s.type in (ASSISTANT, TOOL) and s.turn <= cutoff:
            idx = np.nonzero((st.slot_span == s.id) & free)[0]
            if len(idx):
                groups.append(idx)
    return groups


def slots_after_compress(st: AgentKV, mode, r, cur_turn, window=32):
    """Cache length compress() would leave, without doing it (for the controller)."""
    removed = sum(len(g) - max(1, math.ceil(r * len(g))) for g in eligible_groups(st, mode, cur_turn, window=window))
    return st.phys_len - removed


@torch.no_grad()
def compress(st: AgentKV, config, mode, r, cur_turn, window=32, shared_idx=None):
    """Prune slots in place. mode: delayed | immediate | uniform. r = fraction kept.
    shared_idx: (test only) explicit slots to keep, identical for every layer."""
    assert st.where == "gpu"
    T = st.phys_len
    groups = eligible_groups(st, mode, cur_turn, window=window)
    if shared_idx is None and not groups:
        return 0
    kv = cache_layers(st.cache)
    new_kv, keep0 = [], None
    for li, (k, v) in enumerate(kv):
        if shared_idx is not None:
            keep = torch.as_tensor(shared_idx, device=k.device)
        else:
            scores = layer_scores(st.qwin[li], k)
            keep_mask = torch.ones(T, dtype=torch.bool, device=k.device)
            for g in groups:
                gi = torch.as_tensor(g, device=k.device)
                n_keep = max(1, math.ceil(r * len(g)))
                top = scores[gi].topk(n_keep).indices
                keep_mask[gi] = False
                keep_mask[gi[top]] = True
            keep = keep_mask.nonzero().squeeze(1)  # sorted -> order (and span blocks) preserved
        new_kv.append((k.index_select(2, keep).contiguous(), v.index_select(2, keep).contiguous()))
        if li == 0:
            keep0 = keep.cpu().numpy()
    st.cache = None
    del kv
    st.cache = make_cache(new_kv, config)
    del new_kv
    newly = np.zeros(T, bool)
    for g in groups:
        newly[g] = True
    st.slot_span = st.slot_span[keep0].copy()
    st.slot_done = (st.slot_done | newly)[keep0].copy()
    if mode == "uniform" and groups:
        st.slot_span[newly[keep0]] = UNIFORM_BLOCK
    return T - len(keep0)


def timed(fn, *a, **kw):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn(*a, **kw)
    torch.cuda.synchronize()
    return out, time.perf_counter() - t
