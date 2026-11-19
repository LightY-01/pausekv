"""Run directories: every run records its commit, command, config, env, GPU and data hashes.

Layout: runs/<YYYYmmdd-HHMMSS>_<name>/ (debug runs go under runs/debug/).
Results are appended to JSONL as they happen, so a crash keeps everything done so far.
"""
import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception as e:  # git missing or not a repo
        return f"<git error: {e}>"


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def data_entry(path, split=None):
    p = Path(path)
    n = None
    if p.suffix == ".jsonl":
        with open(p, "rb") as f:
            n = sum(1 for _ in f)
    st = p.stat()
    return {"path": str(path), "abs": str(p.resolve()), "sha256": sha256_file(p),
            "bytes": st.st_size, "mtime": st.st_mtime, "records": n, "split": split}


def gpu_text():
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout
    except Exception as e:
        out = f"<nvidia-smi failed: {e}>"
    lines = [out, f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}"]
    try:
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                lines.append(f"torch device {i}: {p.name} {p.total_memory / 2**30:.1f} GiB cc={p.major}.{p.minor}")
    except Exception as e:
        lines.append(f"<torch query failed: {e}>")
    return "\n".join(lines)


def _redact(key, value):
    """Never write tokens / keys / passwords into run dirs."""
    return "<redacted>" if any(w in key.upper() for w in ("TOKEN", "KEY", "SECRET", "PASS")) else value


def env_text():
    import torch, transformers
    return "\n".join([
        f"python {sys.version}", f"platform {platform.platform()}",
        f"torch {torch.__version__} cuda {torch.version.cuda} cudnn {torch.backends.cudnn.version()}",
        f"transformers {transformers.__version__}",
    ])


class Run:
    """Creates (or resumes) a run dir and sets up logging to run.log + console."""

    def __init__(self, name, config, data_files=(), debug=False, resume_dir=None):
        if resume_dir:
            self.dir = Path(resume_dir)
            assert self.dir.exists(), f"resume dir {self.dir} not found"
        else:
            if debug and not name.startswith("debug_"):
                name = "debug_" + name
            base = ROOT / "runs" / ("debug" if debug else "")
            self.dir = base / f"{time.strftime('%Y%m%d-%H%M%S')}_{name}"
            self.dir.mkdir(parents=True, exist_ok=False)
        self.commit = _git("rev-parse", "HEAD")
        status = _git("status", "--porcelain")
        dirty = bool(status) and not status.startswith("<git error")
        if dirty and not debug and not resume_dir:
            raise SystemExit("Uncommitted changes. Commit first (or use --debug for a short debug run).\n" + status)

        self.log = logging.getLogger("pausekv")
        self.log.setLevel(logging.INFO)
        self.log.handlers.clear()
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        for h in (logging.FileHandler(self.dir / "run.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
            h.setFormatter(fmt)
            self.log.addHandler(h)

        data = {str(p): data_entry(p) for p in data_files}
        if resume_dir:
            old = json.loads((self.dir / "data.json").read_text())
            for k, v in data.items():
                if old.get(k, {}).get("sha256") != v["sha256"]:
                    raise SystemExit(f"Data changed since this run started: {k}. Refusing to resume.")
            self.log.info("RESUME run_dir=%s commit=%s", self.dir, self.commit)
            return

        (self.dir / "git.txt").write_text(
            f"commit {self.commit}\nbranch {_git('rev-parse', '--abbrev-ref', 'HEAD')}\nstatus:\n{status}\n")
        if dirty:
            (self.dir / "git.diff").write_text(_git("diff"))
        (self.dir / "command.txt").write_text(
            f"cwd {os.getcwd()}\nargv {' '.join(sys.argv)}\n"
            + "".join(f"{k}={_redact(k, v)}\n" for k, v in os.environ.items()
                      if k.startswith(("CUDA_", "HF_", "PYTORCH_", "TRANSFORMERS_"))))
        (self.dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
        (self.dir / "data.json").write_text(json.dumps(data, indent=2))
        (self.dir / "env.txt").write_text(env_text())
        (self.dir / "gpu.txt").write_text(gpu_text())
        deps = self.dir / "deps"
        deps.mkdir()
        for f in ("pyproject.toml", "uv.lock"):
            if (ROOT / f).exists():
                shutil.copy(ROOT / f, deps / f)
        try:
            frz = subprocess.run(["uv", "pip", "freeze"], cwd=ROOT, capture_output=True, text=True).stdout
            (deps / "freeze.txt").write_text(frz)
        except Exception as e:
            (deps / "freeze.txt").write_text(f"<uv pip freeze failed: {e}>")
        launch = self.dir / "launch"
        launch.mkdir()
        if sys.argv and Path(sys.argv[0]).exists():
            shutil.copy(sys.argv[0], launch / Path(sys.argv[0]).name)
        self.log.info("START run_dir=%s commit=%s dirty=%s seed=%s", self.dir, self.commit, dirty, config.get("seed"))
        for k, v in data.items():
            self.log.info("DATA %s sha256=%s records=%s", k, v["sha256"][:12], v["records"])

    def path(self, name):
        return self.dir / name


class JsonlWriter:
    """Append-and-flush JSONL; knows which ids are already written (for resume)."""

    def __init__(self, path, key="id"):
        self.path = Path(path)
        self.key = key
        self.done = set()
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self.done.add(json.loads(line).get(key))
        self.f = open(self.path, "a", encoding="utf-8")

    def write(self, rec):
        self.f.write(json.dumps(rec, default=str) + "\n")
        self.f.flush()
        os.fsync(self.f.fileno())
        self.done.add(rec.get(self.key))

    def close(self):
        self.f.close()
