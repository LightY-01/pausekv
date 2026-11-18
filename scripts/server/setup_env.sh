#!/usr/bin/env bash
# One-time server setup, fully offline. Run from ~/Harsha/project:   bash scripts/server/setup_env.sh
#  * creates OUR OWN venv in .venv (the shared venv_mjlab is never modified)
#  * torch 2.11.0+cu128 is reused read-only from venv_mjlab (same version as our uv.lock)
#  * everything else comes from server_env/wheels (pinned in server_env/requirements-server.txt)
set -euo pipefail
cd "$(dirname "$0")/../.."
MJ="$HOME/venv_mjlab"
MJ_SITE="$("$MJ/bin/python" -c 'import site; print(site.getsitepackages()[0])')"
# Where venv_mjlab really loads torch from (may differ from its site-packages, e.g. via its own .pth files).
TORCH_DIR="$("$MJ/bin/python" -c 'import torch, os; print(os.path.dirname(os.path.dirname(torch.__file__)))')"
echo "venv_mjlab site-packages: $MJ_SITE"
echo "venv_mjlab torch dir:     $TORCH_DIR"
PYBIN="$(readlink -f "$MJ/bin/python")"   # same base interpreter as venv_mjlab

if [ ! -x .venv/bin/python ]; then
  "$PYBIN" -m venv .venv || { echo "venv module failed; trying --without-pip"; "$PYBIN" -m venv --without-pip .venv; }
fi
OUR_SITE="$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')"
# Mirror of the torch env made of symlinks to every entry EXCEPT torchvision/torchaudio: that env's torchvision
# is built for CUDA 13.0 (torch is 12.8) and transformers crashes when it imports it. We don't need it.
# venv_mjlab's own site-packages is NOT added (its .pth would re-expose the whole torch env).
MIRROR="$PWD/.venv/torch_mirror"
mkdir -p "$MIRROR"
for e in "$TORCH_DIR"/*; do
  n="$(basename "$e")"
  case "$n" in torchvision*|torchaudio*) continue ;; esac
  ln -sfn "$e" "$MIRROR/$n"
done
# Searched after our own site-packages, so our pinned packages win; torch/triton/nvidia-* come from the mirror.
printf 'import site; site.addsitedir("%s")\n' "$MIRROR" > "$OUR_SITE/zz_venv_mjlab_torch.pth"

if .venv/bin/python -m pip --version >/dev/null 2>&1; then
  .venv/bin/python -m pip install --no-index --find-links server_env/wheels -r server_env/requirements-server.txt
else
  "$MJ/bin/python" -m pip --python .venv/bin/python install --no-index --find-links server_env/wheels \
    -r server_env/requirements-server.txt
fi

export CUDA_MPS_PIPE_DIRECTORY="${CUDA_MPS_PIPE_DIRECTORY:-$HOME/mps/pipe}"
export CUDA_MPS_LOG_DIRECTORY="${CUDA_MPS_LOG_DIRECTORY:-$HOME/mps/log}"
.venv/bin/python - <<'EOF'
import time, torch, transformers, bm25s, numpy
print("torch", torch.__version__, "from", torch.__file__)
print("transformers", transformers.__version__, "| bm25s", bm25s.__version__, "| numpy", numpy.__version__)
assert torch.__version__ == "2.11.0+cu128", "torch version differs from uv.lock"
assert transformers.__version__ == "5.23.0"
import importlib.util
assert importlib.util.find_spec("torchvision") is None, "torchvision is visible (CUDA mismatch breaks transformers)"
from transformers import AutoModelForCausalLM, Qwen3ForCausalLM  # the import that failed before
print("model classes import OK")
print("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
# pinned memory check (ulimit -l is small on this server): 1 GiB pinned buffer + copy speed
g = torch.empty(2**29, dtype=torch.bfloat16, device="cuda")
try:
    c = torch.empty(2**29, dtype=torch.bfloat16, pin_memory=True)
    print("pinned alloc OK, is_pinned =", c.is_pinned())
except RuntimeError as e:
    print("PINNED ALLOC FAILED:", e); c = torch.empty(2**29, dtype=torch.bfloat16)
for name, f in [("GPU->CPU", lambda: c.copy_(g, non_blocking=True)), ("CPU->GPU", lambda: g.copy_(c, non_blocking=True))]:
    f(); torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize()
    print(f"{name} 1 GiB: {1/(time.perf_counter()-t):.1f} GiB/s")
print("SETUP OK")
EOF
