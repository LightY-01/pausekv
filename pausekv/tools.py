"""The agent's one tool: BM25 search over the pooled HotpotQA paragraphs."""
import json
from pathlib import Path

import bm25s


class Search:
    def __init__(self, data_dir):
        data_dir = Path(data_dir)
        self.pool = [json.loads(l) for l in open(data_dir / "pool.jsonl", encoding="utf-8")]
        self.retriever = bm25s.BM25.load(str(data_dir / "bm25"))

    def search(self, query, k=8):
        res, scores = self.retriever.retrieve(bm25s.tokenize([query], stopwords="en", show_progress=False),
                                              k=k, show_progress=False)
        return [self.pool[int(i)] for i in res[0]]

    def format(self, hits):
        return "\n\n".join(f"[{n + 1}] {h['title']}: {h['text']}" for n, h in enumerate(hits))
