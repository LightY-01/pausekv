"""LLM judge: is each prediction correct, regardless of format (short phrase vs full sentence)?

Exact match punishes answers written as a sentence (uniform compression removes the format instruction);
"gold contained in prediction" rewards long answers. The judge reads question, gold and prediction and
scores P(yes) from one forward pass (no generation). Same model and prompt for every run.

    .venv/bin/python analysis/judge.py --model models/Qwen3-8B runs/<exp1_dir> runs/<exp1_dir> ...
Output (new run dir): judge.jsonl, one line per (run, question): {key, run, id, p_yes, judge}
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pausekv.runlog import JsonlWriter, Run  # noqa: E402

PROMPTS = {
    # day 2a: lenient. Found to say yes when the gold merely APPEARS in a long answer (uniform compression).
    "lenient": ("You grade answers to a quiz question.\n"
                "Question: {q}\nReference answer: {gold}\nStudent answer: {pred}\n\n"
                "Does the student answer give the same answer as the reference (extra words are fine; "
                "a different or missing answer is not)? Reply with only yes or no."),
    "strict": ("You grade answers to a quiz question.\n"
               "Question: {q}\nReference answer: {gold}\nStudent answer: {pred}\n\n"
               "First find the student's FINAL answer to the question. Ignore other names, places or facts the "
               "student mentions along the way, even if one of them matches the reference. Is the student's "
               "final answer the same as the reference answer (a shorter or longer wording of the same thing "
               "is fine)? Reply with only yes or no."),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--questions", default="questions_1000.jsonl")
    ap.add_argument("--mem_fraction", type=float, default=None)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--prompt", default="lenient", choices=sorted(PROMPTS))
    ap.add_argument("--limit", type=int, default=None, help="judge only the first N per run (testing)")
    ap.add_argument("--control", action="store_true",
                    help="also judge the FIRST run with predictions shuffled across questions (should be ~all 'no')")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    qfile = Path(a.data) / a.questions
    run = Run(f"judge_{a.prompt}_{Path(a.model).name}", vars(a),
              data_files=[qfile] + [Path(d) / "results.jsonl" for d in a.runs], debug=a.debug)
    log = run.log
    if a.mem_fraction:
        torch.cuda.set_per_process_memory_fraction(a.mem_fraction)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes")]
    no = [tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No")]
    questions = {json.loads(l)["id"]: json.loads(l)["question"] for l in open(qfile, encoding="utf-8")}
    out = JsonlWriter(run.path("judge.jsonl"), key="key")
    jobs = [(Path(d).name, [json.loads(l) for l in open(Path(d) / "results.jsonl", encoding="utf-8")])
            for d in a.runs]
    if a.control:
        import random
        name0, recs0 = jobs[0]
        preds = [r["pred"] for r in recs0]
        random.Random(0).shuffle(preds)
        jobs.append(("SHUFFLED_" + name0, [{**r, "pred": p, "em": 0.0} for r, p in zip(recs0, preds)]))
    for name, recs in jobs:
        n = agree = 0
        for k, r in enumerate(recs):
            if a.limit and k >= a.limit:
                break
            key = f"{name}|{r['id']}"
            if key in out.done or "error" in r:
                continue
            msg = PROMPTS[a.prompt].format(q=questions[r["id"]], gold=r["gold"], pred=r["pred"] or "(empty)")
            ids = tok.apply_chat_template([{"role": "user", "content": msg}], add_generation_prompt=True,
                                          enable_thinking=False, tokenize=True)
            ids = ids["input_ids"] if hasattr(ids, "keys") else ids
            with torch.no_grad():
                lg = model(input_ids=torch.tensor([ids], device="cuda"), logits_to_keep=1).logits[0, -1].float()
            p = torch.softmax(lg[yes + no], 0)[: len(yes)].sum().item()
            j = float(p > 0.5)
            out.write({"key": key, "run": name, "id": r["id"], "action": r["action"], "p_yes": round(p, 4),
                       "judge": j, "em": r["em"]})
            n += 1
            agree += j == r["em"]
        log.info("%s: judged %d, judge agrees with EM on %d", name, n, agree)
    out.close()
    log.info("DONE %s", run.dir)


if __name__ == "__main__":
    main()
