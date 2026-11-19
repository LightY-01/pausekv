"""Cost model (from bench_costs.py) and the PauseKV controller rule.

Rule: among actions whose accuracy drop <= eps and that free enough memory for the current
deficit, pick the one with the smallest expected GPU-worker time (pause action + resume; with a single
GPU worker both block other agents). Tie: least memory held.
Re-decided under memory pressure (handle_pressure in the runner), longest expected wait first.
"""
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

# Rough defaults, used only until real bench numbers exist (smoke tests).
DEFAULT_PREFILL_TOK_S = 8000.0
DEFAULT_H2D_GBPS = 20.0


class CostModel:
    def __init__(self, costs_jsonl=None, link_gbps=None):
        self.prefill = None
        self.h2d = DEFAULT_H2D_GBPS
        self.compress = None
        if costs_jsonl and Path(costs_jsonl).exists():
            by = defaultdict(lambda: defaultdict(list))
            for l in open(costs_jsonl, encoding="utf-8"):
                r = json.loads(l)
                by[r["kind"]][r["x"]].append(r)
            if "prefill" in by:
                xs = sorted(by["prefill"])
                self.prefill = (np.array(xs, float), np.array([np.median([r["s"] for r in by["prefill"][x]]) for x in xs]))
            if "reload" in by:
                self.h2d = float(np.median([r["gbps"] for x in by["reload"] for r in by["reload"][x]]))
            ck = "compress_delayed_0.25"
            if ck in by:
                xs = sorted(by[ck])
                self.compress = (np.array(xs, float), np.array([np.median([r["s"] for r in by[ck][x]]) for x in xs]))
        if link_gbps:  # emulated slower CPU<->GPU link (the runner sleeps to match)
            self.h2d = float(link_gbps)

    @staticmethod
    def _interp(table, x):
        xs, ys = table
        if x <= xs[-1]:
            return float(np.interp(x, xs, ys))
        slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2]) if len(xs) > 1 else ys[-1] / xs[-1]
        return float(ys[-1] + slope * (x - xs[-1]))

    def prefill_s(self, tokens):
        return self._interp(self.prefill, tokens) if self.prefill else tokens / DEFAULT_PREFILL_TOK_S

    def reload_s(self, nbytes):
        return nbytes / (self.h2d * 1e9)

    def compress_s(self, tokens):
        return self._interp(self.compress, tokens) if self.compress else 0.01


class Controller:
    def __init__(self, cost: CostModel, dq: dict, eps=0.02, ratios=(0.5, 0.25), mode="delayed"):
        self.cost, self.dq, self.eps, self.ratios, self.mode = cost, dq, eps, ratios, mode

    def options(self, S_bytes, T_tokens, compressed_bytes: dict):
        """Candidate actions: (name, bytes held during pause, expected GPU-worker seconds, accuracy drop)."""
        opts = [("keep", S_bytes, 0.0, 0.0),
                ("offload", 0, 2 * self.cost.reload_s(S_bytes), 0.0),   # copy out + copy back
                ("recompute", 0, self.cost.prefill_s(T_tokens), 0.0)]
        for r in self.ratios:
            key = f"{self.mode}:{r}"
            if key in self.dq and r in compressed_bytes and compressed_bytes[r] < S_bytes:
                opts.append((key, compressed_bytes[r], self.cost.compress_s(T_tokens), self.dq[key]))
        return opts

    def decide(self, S_bytes, T_tokens, compressed_bytes, deficit_bytes):
        opts = [o for o in self.options(S_bytes, T_tokens, compressed_bytes) if o[3] <= self.eps]
        if deficit_bytes > 0:
            # Memory is needed: cheapest GPU time per byte freed. The runner calls this agent by agent
            # (longest expected wait first), so several partial frees (e.g. compressions) can add up.
            freeing = [o for o in opts if S_bytes - o[1] > 0]
            if freeing:
                return min(freeing, key=lambda o: (o[2] / (S_bytes - o[1]), o[1]))
        return min(opts, key=lambda o: (o[2], o[1]))
