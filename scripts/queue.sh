#!/usr/bin/env bash
# Run jobs from a file one after another (one GPU process at a time).
# Blank lines and lines starting with # are skipped. You can APPEND lines while it runs.
# Usage: scripts/queue.sh jobs/day1.txt
set -u
cd "$(dirname "$0")/.."
f="$1"
mkdir -p logs/queue
q="logs/queue/$(basename "$f" .txt).log"
i=0
while IFS= read -r line || [ -n "$line" ]; do
  line="${line%$'\r'}"   # tolerate Windows line endings (a stray CR once broke a job's last argument)
  [[ -z "${line// }" || "$line" == \#* ]] && continue
  i=$((i+1))
  echo "$(date '+%F %T') START [$i] $line" | tee -a "$q"
  bash -c "$line"
  rc=$?
  echo "$(date '+%F %T') END   [$i] rc=$rc" | tee -a "$q"
done < "$f"
echo "$(date '+%F %T') QUEUE FINISHED ($i jobs)" | tee -a "$q"
