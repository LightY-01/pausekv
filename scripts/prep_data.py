"""Build the HotpotQA paragraph pool, the fixed eval question list and the BM25 index.

CPU only. Run once on the laptop, then copy data/ to the server.
    uv run python scripts/prep_data.py
Outputs (data/):
    hotpot_dev_distractor.parquet   raw download
    pool.jsonl        one paragraph per line: {pid, title, text}
    questions.jsonl   fixed eval questions: {id, question, answer, type, level, gold_titles}
    bm25/             bm25s index over "title. text"
    prep_meta.json    counts, seed, sha256 of every output
"""
import argparse
import json
import random
import sys
from pathlib import Path

import bm25s
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pausekv.runlog import sha256_file  # noqa: E402

REPO = "hotpotqa/hotpot_qa"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool_questions", type=int, default=2000, help="questions whose paragraphs form the pool")
    ap.add_argument("--n_eval", type=int, default=300)
    ap.add_argument("--seed", type=int, default=624)
    ap.add_argument("--out", default=str(ROOT / "data"))
    ap.add_argument("--tag", default="", help="questions-only mode: write questions_<tag>.jsonl, keep pool/index as is")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    info = api.dataset_info(REPO)
    files = [f for f in api.list_repo_files(REPO, repo_type="dataset", revision=info.sha)
             if f.startswith("distractor/validation") and f.endswith(".parquet")]
    assert len(files) == 1, files
    local = hf_hub_download(REPO, files[0], repo_type="dataset", revision=info.sha, local_dir=out / "hf")
    df = pd.read_parquet(local)
    print(f"downloaded {files[0]} rev {info.sha}: {len(df)} questions")

    rng = random.Random(a.seed)
    idx = list(range(len(df)))
    rng.shuffle(idx)
    pool_idx = idx[: a.pool_questions]
    eval_idx = pool_idx[: a.n_eval]  # eval questions are inside the pool, so their gold paragraphs are searchable

    # Paragraph pool, deduplicated by title (same Wikipedia article appears for many questions).
    pool, seen, dup = [], set(), 0
    for i in pool_idx:
        ctx = df.iloc[i]["context"]
        for title, sents in zip(ctx["title"], ctx["sentences"]):
            if title in seen:
                dup += 1
                continue
            seen.add(title)
            pool.append({"pid": len(pool), "title": title, "text": "".join(sents).strip()})
    print(f"pool: {len(pool)} paragraphs ({dup} duplicate titles skipped)")

    qname = f"questions_{a.tag}.jsonl" if a.tag else "questions.jsonl"
    if a.tag:  # never rewrite the pool/index earlier runs used; only check it is the same pool
        old = [json.loads(l) for l in open(out / "pool.jsonl", encoding="utf-8")]
        assert old == pool, "pool differs from data/pool.jsonl (different seed / pool_questions?)"
    else:
        with open(out / "pool.jsonl", "w", encoding="utf-8") as f:
            for p in pool:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

    with open(out / qname, "w", encoding="utf-8") as f:
        for i in eval_idx:
            r = df.iloc[i]
            gold = sorted(set(r["supporting_facts"]["title"]))
            missing = [t for t in gold if t not in seen]
            assert not missing, (r["id"], missing)
            f.write(json.dumps({"id": r["id"], "question": r["question"], "answer": r["answer"],
                                "type": r["type"], "level": r["level"], "gold_titles": gold},
                               ensure_ascii=False) + "\n")
    print(f"questions: {len(eval_idx)}")

    if not a.tag:
        corpus = [f"{p['title']}. {p['text']}" for p in pool]
        retriever = bm25s.BM25()
        retriever.index(bm25s.tokenize(corpus, stopwords="en"))
        retriever.save(str(out / "bm25"))

    # Quick retrieval sanity check: how often is a gold paragraph in the top 8 for the raw question?
    from pausekv.tools import Search
    s = Search(out)
    qs = [json.loads(l) for l in open(out / qname, encoding="utf-8")]
    hit = sum(any(t in {h["title"] for h in s.search(q["question"], 8)} for t in q["gold_titles"]) for q in qs)
    print(f"sanity: >=1 gold paragraph in top-8 for the raw question: {hit}/{len(qs)}")

    meta = {"repo": REPO, "revision": info.sha, "file": files[0], "seed": a.seed,
            "pool_questions": a.pool_questions, "n_eval": a.n_eval, "pool_paragraphs": len(pool),
            "duplicate_titles_skipped": dup, "gold_in_top8_raw_question": hit,
            "sha256": {n: sha256_file(out / n) for n in ("pool.jsonl", qname)}}
    (out / (f"prep_meta_{a.tag}.json" if a.tag else "prep_meta.json")).write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
