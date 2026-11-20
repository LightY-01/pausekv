#!/usr/bin/env bash
# Start a PauseKV job queue on the shared server, following the team's launch.sh rules:
#   GPU pick + free-memory check, MPS env, nohup (survives logout), log in logs/<initials>/,
#   code snapshot next to the log, registry entry in ~/gpu_jobs/ for jobs.sh.
#
#   scripts/server/pk_launch.sh <initials> <jobs-file>
#   scripts/server/pk_launch.sh hs jobs/day1a_checks.txt
#
# Env overrides: GPU=<n> (nvidia-smi index), MIN_FREE_MB (default 32000), FORCE=1 (ask the team first),
#                MEM_LIMIT (MPS hard cap for our process, default 30G).
set -euo pipefail
[ $# -eq 2 ] || { sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
OWNER="$1"; JOBS="$2"
[[ "$OWNER" =~ ^[a-z0-9]{1,8}$ ]] || { echo "error: owner must be 1-8 lowercase letters/digits" >&2; exit 1; }
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
[ -f "$JOBS" ] || { echo "error: $JOBS not found" >&2; exit 1; }
[ -x .venv/bin/python ] || { echo "error: .venv missing; run scripts/server/setup_env.sh first" >&2; exit 1; }

export CUDA_MPS_PIPE_DIRECTORY="${CUDA_MPS_PIPE_DIRECTORY:-$HOME/mps/pipe}"
export CUDA_MPS_LOG_DIRECTORY="${CUDA_MPS_LOG_DIRECTORY:-$HOME/mps/log}"
MIN_FREE_MB="${MIN_FREE_MB:-32000}"

# --- which GPU (same logic as the team's launch.sh) ---
ALL_GPUS="$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')"
MPS_PID="$(pgrep -u "$(id -u)" -f '^([^ ]*/)?nvidia-cuda-mps-control( |$)' | head -1 || true)"
MPS_GPUS=""
[ -n "$MPS_PID" ] && MPS_GPUS="$(tr '\0' '\n' < "/proc/$MPS_PID/environ" 2>/dev/null |
                                 sed -n 's/^CUDA_VISIBLE_DEVICES=//p' | head -1 | tr ',' ' ')"
USABLE="$(echo ${MPS_GPUS:-$ALL_GPUS})"
GPU="${GPU:-}"
if [ -z "$GPU" ]; then
  GPU="$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits |
         tr -d ',' | awk -v ok=" $USABLE " 'index(ok, " " $1 " ") {print $3 - $2, $1}' |
         sort -rn | head -1 | awk '{print $2}')"
fi
case " $USABLE " in *" $GPU "*) ;; *) echo "error: GPU $GPU not usable; usable: $USABLE" >&2; exit 1;; esac
CLIENT_IDX=0
for g in $USABLE; do [ "$g" = "$GPU" ] && break; CLIENT_IDX=$((CLIENT_IDX + 1)); done
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$CLIENT_IDX"
export PK_GPU="$GPU"   # nvidia-smi index, for scripts/wait_gpu_quiet.sh
# Hard cap on our device memory under MPS (protects other users even if our code misbehaves).
export CUDA_MPS_PINNED_DEVICE_MEM_LIMIT="0=${MEM_LIMIT:-30G}"

read -r USED TOTAL < <(nvidia-smi -i "$GPU" --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | tr -d ',')
FREE=$((TOTAL - USED))
echo "GPU $GPU: ${USED}/${TOTAL} MiB used, ${FREE} MiB free"
if [ "$FREE" -lt "$MIN_FREE_MB" ] && [ "${FORCE:-0}" != "1" ]; then
  echo "error: less than ${MIN_FREE_MB} MiB free. Check scripts/server/jobs.sh and wait." >&2; exit 1
fi

# Proxy must not leak into the job (team rule).
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

STAMP="$(date +%Y%m%d_%H%M%S)"
TASK="pausekv-$(basename "$JOBS" .txt)"
LOG_DIR="$REPO/logs/$OWNER"; mkdir -p "$LOG_DIR" "$HOME/gpu_jobs"
LOG="$LOG_DIR/${TASK}_${STAMP}.log"
CODE="$LOG_DIR/${TASK}_${STAMP}_code.tar.gz"
tar -czf "$CODE" --exclude='__pycache__' pausekv experiments tests scripts analysis jobs pyproject.toml uv.lock

export PATH="$REPO/.venv/bin:$PATH" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nohup bash scripts/queue.sh "$JOBS" > "$LOG" 2>&1 < /dev/null &
PID=$!
{
  echo "owner=$OWNER"; echo "task=$TASK"; echo "gpu=$GPU"; echo "pid=$PID"
  echo "start=$(date '+%Y-%m-%d %H:%M:%S')"; echo "log=$LOG"; echo "python=$REPO/.venv/bin/python"
  echo "code=$CODE"; echo "args=$JOBS"
} > "$HOME/gpu_jobs/$PID.info"
sleep 3
kill -0 "$PID" 2>/dev/null || { echo "error: exited at once:" >&2; tail -20 "$LOG" >&2; exit 1; }
echo "started pid=$PID gpu=$GPU  log: $LOG"
echo "watch: tail -f $LOG     stop: kill $PID   (then kill the running python child: pgrep -f experiments/)"
