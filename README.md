# PauseKV: managing the KV cache of LLM agents while they wait for tools

IE624 (Generative and Agentic AI, IIT Bombay) course project, Batch 24:
Harsha Sai Srinivas Pamarthi (23B1202) and Jaswin Reddy M (23B1289).

When an LLM agent calls a tool, its KV cache sits idle in GPU memory until the tool returns. For each waiting
agent there are four choices: **keep** the cache, **offload** it to CPU memory, **recompute** it later, or
**compress** it. PauseKV measures what each action costs on your GPU and model, and picks one at every pause.

## Results (Qwen3-8B, multi-hop QA with a search tool, one RTX PRO 6000 Blackwell)

- **Same speed with 10x less GPU memory.** With a 2 GB cache budget, 40 agents finished as fast as the
  vLLM-style default (keep caches, rebuild when memory runs out) with 20 GB.
- **Fits a 24 GB GPU.** PauseKV peaked at 20.9 GB in total (weights included); the default at that speed needs ~40 GB.
- **Twice the agents in the same memory.** 80 agents in 2 GB: +38% tasks per minute, 0 cache rebuilds
  (default: 227 per run).
- **Against the default at 3 GB:** +32% tasks per minute, 21% lower completion time, resume after a tool call
  in 11 ms instead of 472 ms.
- **Compression accuracy:** compressing only older turns cut the paused cache by up to 66% with no measurable
  accuracy loss on Qwen3-8B (500 questions); Qwen3-4B lost 1-3 points. Compressing all tokens equally broke answers.
- **Adapts to the hardware:** on a fast link offloading wins and PauseKV matches it; on slower links (2-16 GB/s,
  emulated) PauseKV beats every fixed policy.

Scope: one GPU worker without batching, one task (HotpotQA), slower links emulated. Details and all numbers are
in the report.

## Repository layout

| Path | What |
|---|---|
| `pausekv/` | The runtime: cache actions (`kv.py`: offload/reload, drop, compress, pinned memory pool), cost model and controller (`controller.py`), ReAct agent (`agent.py`), model wrapper (`lm.py`), BM25 search tool (`tools.py`), run logging (`runlog.py`) |
| `experiments/` | `bench_costs.py` (cost of each action), `exp1_quality.py` (accuracy cost of compression), `exp2_serving.py` (many agents under a memory budget) |
| `analysis/` | Tables and figures (`exp2_table.py`, `figures.py`, `slide_figures.py`), LLM judge (`judge.py`), paired statistics (`paired.py`) |
| `dashboard/` | Streamlit app that replays runs: agent states, memory, decisions |
| `tests/` | Position handling (`test_positions.py`), action-vs-keep ladder (`ladder.py`), pinned pool (`test_pinned_pool.py`) |
| `jobs/` | Every GPU job we ran, in order, with exact arguments (`day1a_checks.txt` ... `day7b_keep_big.txt`) |
| `scripts/` | Data preparation, model download, job queue, shared-server launcher |
| `configs/` | Accuracy drops from Experiment 1 used by the controller |

## Quick start

Requires Python 3.12, an NVIDIA GPU (CUDA 12.8) and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                                # dependencies (pinned in uv.lock)
uv run python scripts/prep_data.py                     # HotpotQA pool, questions, BM25 index (CPU)
uv run python scripts/prep_data.py --tag 1000 --n_eval 1000   # questions_1000.jsonl used in the experiments
uv run python scripts/download_models.py Qwen/Qwen3-0.6B      # small model for a first try
```

A short debug run with a few agents on a small GPU:

```bash
uv run python experiments/exp2_serving.py --model models/Qwen3-0.6B --questions questions_1000.jsonl \
    --q_offset 500 --policy pausekv --n_agents 4 --budget_gb 0.3 --waits short --pinned_gb 0 --warmup --debug
```

The full experiments (Qwen3-8B, about 30 GB of GPU memory, 50 GB for the largest budgets) are the job files in
`jobs/`; the report's appendix walks through them. Each run writes `runs/<time>_<name>/` with its git commit,
command, configuration, environment and data hashes, and refuses to start with uncommitted changes.

Analysis and dashboard (`uv sync --group viz`):

```bash
uv run python analysis/exp2_table.py --prefix exp2p    # per-run tables
uv run python analysis/figures.py --exp2_prefix exp2p  # report figures and tables
uv run python -m streamlit run dashboard/app.py         # replay runs
```

## References

Built on Hugging Face Transformers and Qwen3. Related work: InferCept (ICML 2024), Continuum (arXiv 2511.02230),
vLLM / PagedAttention (SOSP 2023), SnapKV (NeurIPS 2024), H2O (NeurIPS 2023). Full list in the report.
