#!/usr/bin/env bash
# Collects GPU-server details for PauseKV planning. Read-only: installs nothing, changes nothing.
# Usage:  bash server_info.sh > server_info.txt 2>&1     then send server_info.txt back.

sec() { echo; echo "===== $1 ====="; }

sec "Date / host / uptime"
date; hostname; uptime

sec "OS"
uname -a
head -4 /etc/os-release 2>/dev/null

sec "GPU list"
nvidia-smi -L

sec "GPU details"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version,compute_cap,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current --format=csv

sec "Processes on the GPU (other users)"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv

sec "MIG mode"
nvidia-smi -q | grep -i -A2 "MIG Mode"

sec "Full nvidia-smi"
nvidia-smi

sec "CUDA toolkit (optional)"
nvcc --version 2>/dev/null || echo "nvcc not found (fine: PyTorch wheels bring their own CUDA)"

sec "CPU"
nproc
lscpu | grep -E "Model name|Socket|Core|Thread|NUMA node\(s\)"

sec "CPU RAM (needed for offload)"
free -h

sec "Pinned-memory limit (ulimit -l; 'unlimited' is best)"
ulimit -l

sec "Disk space (need ~60 GB for models + data + logs)"
df -h ~ /tmp 2>/dev/null
echo "HF_HOME=$HF_HOME"
du -sh ~/.cache/huggingface 2>/dev/null

sec "Python and tools"
for t in python3 python pip uv conda tmux screen git rsync; do
  printf "%-8s -> " "$t"; command -v "$t" || echo "not found"
done
python3 --version

sec "Existing PyTorch (if any)"
python3 -c "import torch; print(torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())" 2>&1

sec "Job scheduler (Slurm?)"
command -v sbatch && squeue -u "$USER" 2>/dev/null || echo "no Slurm found"

sec "Internet access"
for u in https://huggingface.co https://pypi.org https://github.com https://download.pytorch.org; do
  printf "%-32s -> " "$u"
  curl -s -o /dev/null -w "%{http_code}\n" --max-time 10 "$u" || echo "FAIL"
done

sec "Proxy variables (only whether set; credentials are NOT printed)"
for v in http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy; do
  if [ -n "${!v}" ]; then echo "$v is SET"; else echo "$v not set"; fi
done

sec "Shell limits"
ulimit -a

sec "MPS daemon and limits"
pgrep -af nvidia-cuda-mps-control || echo "MPS control daemon NOT running"
env | grep -E "^CUDA_MPS" || echo "no CUDA_MPS_* vars in this shell"

sec "Team venv (venv_mjlab) - read only"
ls -d ~/venv_mjlab 2>/dev/null && ~/venv_mjlab/bin/python -c "import torch, sys; print(sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda, 'avail', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" 2>&1
~/venv_mjlab/bin/python -c "import transformers; print('transformers', transformers.__version__)" 2>&1 | tail -1

sec "Team launcher scripts"
for f in ~/Harsha/scripts/server/launch.sh ~/Harsha/scripts/server/jobs.sh; do
  echo "----- $f"; cat "$f" 2>/dev/null || echo "not found"
done
echo "----- ~/gpu_jobs (latest 3 entries)"
ls -t ~/gpu_jobs 2>/dev/null | head -3 | while read e; do echo ">> $e"; cat ~/gpu_jobs/"$e" 2>/dev/null | head -20; done

sec "Current jobs (jobs.sh)"
(cd ~/Harsha 2>/dev/null && scripts/server/jobs.sh) 2>&1 | head -40
