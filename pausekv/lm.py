"""Model wrapper: our own forward loop (no generate()) so we control cache and positions."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from .kv import AgentKV, QueryCapture, kv_bytes, make_cache

PREFILL_CHUNK = 4096


class LM:
    def __init__(self, model_path, device="cuda", dtype="bfloat16", window=32, mem_fraction=None):
        if mem_fraction and torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(mem_fraction)
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=getattr(torch, dtype), attn_implementation="sdpa").to(device).eval()
        self.config = self.model.config
        self.capture = QueryCapture(self.model, window=window)
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.eos_ids = {self.im_end, self.tok.eos_token_id}
        self.kv_bytes_per_token = kv_bytes(1, self.config, self.model.dtype.itemsize)

    @torch.no_grad()
    def _forward(self, st: AgentKV, ids):
        n = len(ids)
        if st.cache is None:
            st.cache = DynamicCache(config=self.config)
            st.where = "gpu"
        inp = torch.tensor([ids], device=self.device)
        pos = torch.arange(st.logical_len, st.logical_len + n, device=self.device)[None]   # RoPE: logical
        cp = torch.arange(st.phys_len, st.phys_len + n, device=self.device)                # cache/mask: physical
        self.capture.target = st.qwin
        out = self.model(input_ids=inp, position_ids=pos, cache_position=cp,
                         past_key_values=st.cache, use_cache=True, logits_to_keep=1)
        self.capture.target = None
        sid = st.spans[-1].id
        st.tokens.extend(ids)
        st.spans[-1].end += n
        st.slot_span = _append(st.slot_span, sid, n)
        st.slot_done = _append(st.slot_done, False, n)
        return out.logits[0, -1].float()

    def feed(self, st: AgentKV, ids, chunk=PREFILL_CHUNK):
        """Append ids to the last open span, prefilling in chunks. Returns logits of the last token."""
        logits = None
        for i in range(0, len(ids), chunk):
            logits = self._forward(st, ids[i:i + chunk])
        return logits

    @torch.no_grad()
    def rebuild(self, st: AgentKV, chunk=PREFILL_CHUNK):
        """Recompute action, part 2: re-prefill every token from scratch (full, uncompressed cache)."""
        tokens, spans = st.tokens, st.spans
        st.tokens, st.cache, st.qwin = [], DynamicCache(config=self.config), {}
        st.slot_span = st.slot_span[:0]
        st.slot_done = st.slot_done[:0]
        st.where = "gpu"
        # re-feed span by span so slot -> span bookkeeping is rebuilt exactly
        saved_spans = spans
        st.spans = []
        logits = None
        for s in saved_spans:
            st.spans.append(type(s)(s.id, s.type, s.turn, s.start, s.start))
            seg = tokens[s.start:s.end]
            for i in range(0, len(seg), chunk):
                logits = self._forward(st, seg[i:i + chunk])
        return logits

    def greedy(self, st: AgentKV, logits, max_new):
        """Greedy decode. Generated tokens are fed one by one EXCEPT the final stop token,
        which is returned in `pending` and fed together with the next chunk."""
        out = []
        for _ in range(max_new):
            t = int(logits.argmax())
            if t in self.eos_ids:
                return out, [t]
            out.append(t)
            logits = self.feed(st, [t])
        return out, [self.im_end]  # hit max_new: close the message ourselves


def _append(arr, val, n):
    import numpy as np
    return np.concatenate([arr, np.full(n, val, dtype=arr.dtype)])
