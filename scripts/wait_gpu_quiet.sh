#!/usr/bin/env bash
# Wait until the GPU we run on has no other big job, so timing runs are not shared with another team's job.
# Used in job files before timed runs:  bash scripts/wait_gpu_quiet.sh && .venv/bin/python experiments/...
# Waits while memory used on GPU $PK_GPU (set by pk_launch.sh) is above QUIET_MB (default 3000 MiB; our own
# process has exited between jobs). Gives up after MAX_WAIT_S (default 3600) and runs anyway, with a warning:
# the analysis also flags runs where nvidia-smi showed another job.
g="${PK_GPU:-0}"; lim="${QUIET_MB:-3000}"; max="${MAX_WAIT_S:-3600}"; t=0
while :; do
  used="$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
  [ "$used" -le "$lim" ] && { [ "$t" -gt 0 ] && echo "$(date '+%F %T') wait_gpu_quiet: GPU $g quiet after ${t}s (${used} MiB)"; exit 0; }
  [ "$t" -ge "$max" ] && { echo "$(date '+%F %T') wait_gpu_quiet: WARNING GPU $g still ${used} MiB after ${t}s, running anyway"; exit 0; }
  [ "$t" -eq 0 ] && echo "$(date '+%F %T') wait_gpu_quiet: GPU $g has ${used} MiB in use by others, waiting"
  sleep 30; t=$((t + 30))
done
