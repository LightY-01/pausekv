"""Run one question end to end with a fixed pause action (used by Experiment 1 and the correctness ladder)."""
import re
import string
import time
from collections import Counter

import torch

from .agent import Agent
from .kv import compress, drop, offload, reload, timed


def parse_action(s):
    """keep | offload | recompute | delayed:0.25 | immediate:0.25 | uniform:0.5"""
    if ":" in s:
        mode, r = s.split(":")
        return mode, float(r)
    return s, None


def run_episode(lm, search, q, action, max_searches=6, max_new=256, top_k=8, save_tokens=False, min_searches=0):
    mode, r = parse_action(action)
    a = Agent(lm, q["question"], max_searches=max_searches, max_new=max_new, min_searches=min_searches)
    t0 = time.perf_counter()
    a.start()
    retrieved_titles, pauses = set(), []
    while True:
        kind, payload = a.run_until_pause()
        if kind == "done":
            pred = payload
            break
        if kind == "limit":
            a.force_answer()
            continue
        if kind == "nudge":
            a.nudge()
            continue
        p = {"turn": a.turn, "logical": a.kv.logical_len, "phys_before": a.kv.phys_len}
        # ---- pause action
        if mode == "offload":
            _, p["action_s"] = timed(offload, a.kv)
        elif mode == "recompute":
            drop(a.kv)
            p["action_s"] = 0.0
        elif mode in ("delayed", "immediate", "uniform"):
            p["removed"], p["action_s"] = timed(compress, a.kv, lm.config, mode, r, a.turn)
        p["phys_paused"] = a.kv.phys_len if a.kv.where == "gpu" else 0
        p["slots_by_type"] = a.kv.slots_by_type()
        # ---- tool
        hits = search.search(payload, top_k) if payload else []
        retrieved_titles.update(h["title"] for h in hits)
        text = search.format(hits) if hits else "No results. Write a search query."
        # ---- resume action
        if mode == "offload":
            _, p["resume_s"] = timed(reload, a.kv, lm.config)
        elif mode == "recompute":
            _, p["resume_s"] = timed(lm.rebuild, a.kv)
        else:
            p["resume_s"] = 0.0
        a.resume(text)
        pauses.append(p)
    rec = {
        "id": q["id"], "action": action, "pred": pred, "gold": q["answer"],
        "em": exact_match(pred, q["answer"]), "f1": f1_score(pred, q["answer"]),
        "n_searches": a.n_searches, "turns": a.turn, "gen_tokens": a.gen_tokens, "tool_tokens": a.tool_tokens,
        "logical_len": a.kv.logical_len, "phys_len": a.kv.phys_len, "malformed_calls": a.malformed, "nudges": a.nudges,
        "gold_retrieved": sum(t in retrieved_titles for t in q["gold_titles"]), "n_gold": len(q["gold_titles"]),
        "queries": a.queries, "steps": a.steps, "pauses": pauses,
        "final_slots_by_type": a.kv.slots_by_type(), "wall_s": round(time.perf_counter() - t0, 3),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None,
    }
    if save_tokens:
        rec["tokens"] = a.kv.tokens
        rec["spans"] = [(s.type, s.turn, s.start, s.end) for s in a.kv.spans]
        rec["messages"] = a.messages
    return rec


# ---- HotpotQA official-style answer metrics

def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred, gold):
    return float(normalize_answer(pred) == normalize_answer(gold))


def f1_score(pred, gold):
    p, g = normalize_answer(pred), normalize_answer(gold)
    if p in ("yes", "no", "noanswer") or g in ("yes", "no", "noanswer"):
        return float(p == g)
    pt, gt = p.split(), g.split()
    common = Counter(pt) & Counter(gt)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(pt), same / len(gt)
    return 2 * prec * rec / (prec + rec)
