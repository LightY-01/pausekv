"""Download model weights into models/<name> and record the exact HF revision.

    uv run python scripts/download_models.py Qwen/Qwen3-0.6B            # laptop
    uv run python scripts/download_models.py Qwen/Qwen3-8B Qwen/Qwen3-4B # server
"""
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parent.parent

for repo in sys.argv[1:]:
    sha = HfApi().model_info(repo).sha
    dest = ROOT / "models" / repo.split("/")[-1]
    snapshot_download(repo, revision=sha, local_dir=dest,
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*", "merges.txt"])
    (dest / "REVISION.json").write_text(json.dumps({"repo": repo, "revision": sha}, indent=2))
    print(f"{repo} @ {sha} -> {dest}")
