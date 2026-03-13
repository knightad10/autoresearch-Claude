# autoresearch-Claude

Minimalist autonomous LLM training experimentation framework. An AI agent modifies `train.py`, runs 5-minute GPU training experiments, measures `val_bpb` (lower = better), and keeps or discards each change. The human programs the agent via `program.md`; the agent programs `train.py`.

---

## Repository Structure

| File | Status | Purpose |
|---|---|---|
| `prepare.py` | **READ-ONLY** | Constants, data download, BPE tokenizer, dataloader, evaluation harness |
| `train.py` | **AGENT-MODIFIABLE** | GPT model, MuonAdamW optimizer, training loop, all hyperparameters |
| `program.md` | **HUMAN-MODIFIABLE** | Research protocol and agent instructions for this session |
| `pyproject.toml` | Do not modify | Python dependencies via uv — no new packages during experiments |
| `analysis.ipynb` | Reference only | Jupyter notebook for post-hoc analysis of `results.tsv` |
| `results.tsv` | **Never commit** | Tab-separated experiment log — create fresh per session, gitignored |
| `CLAUDE.md` | **Never commit** | This file — generated per session, gitignored |

---

## Development Setup

**Requirements:** Single NVIDIA GPU (tested on H100), Python 3.10, [`uv`](https://docs.astral.sh/uv/) package manager.

```bash
uv sync                    # Install all dependencies from uv.lock
uv run prepare.py          # One-time: downloads data shards + trains BPE tokenizer (~2 min)
```

Data and tokenizer are cached at `~/.cache/autoresearch/`. Re-running `prepare.py` is safe — it skips already-downloaded shards and an already-trained tokenizer.

**Verify setup is ready:**
```bash
ls ~/.cache/autoresearch/data/      # should contain .parquet shard files
ls ~/.cache/autoresearch/tokenizer/ # should contain tokenizer files
```

---

## Key Workflows

### Run a single experiment
```bash
uv run train.py                           # Runs for exactly 5 min, prints summary at end
uv run train.py > run.log 2>&1            # Capture all output (required for autonomous runs)
grep "^val_bpb:" run.log                  # Extract primary metric
grep "^val_bpb:\|^peak_vram_mb:" run.log  # Extract metric + VRAM
tail -n 50 run.log                        # Diagnose crashes
```

### Autonomous experiment loop
```bash
git checkout -b autoresearch/<tag>   # e.g. autoresearch/mar13 — fresh branch per session
# 1. Edit train.py with experimental idea
# 2. git commit -m "description"
# 3. uv run train.py > run.log 2>&1
# 4. grep "^val_bpb:" run.log
# 5a. If val_bpb improved: keep the commit, log as "keep"
# 5b. If val_bpb equal/worse: git reset --hard HEAD~1, log as "discard"
# 5c. If crashed: fix trivial bugs and re-run, or log as "crash" and revert
# 6. GOTO 1
```

### Log results to results.tsv (tab-separated, never commit)
```
commit	val_bpb	memory_gb	status	description
a1b2c3d	0.997900	44.0	keep	baseline
b2c3d4e	0.993200	44.2	keep	increase MATRIX_LR to 0.04
c3d4e5f	1.005000	44.0	discard	switch to GeLU activation
d4e5f6g	0.000000	0.0	crash	double model width (OOM)
```

Columns: 7-char git hash, val_bpb (6 decimal places), `peak_vram_mb / 1024` rounded to 1 decimal, status (`keep`/`discard`/`crash`), short description. Use `0.000000` / `0.0` for crashes.

---

## Architecture Overview

### prepare.py exports (imported by train.py — do not replicate)

| Symbol | Value | Purpose |
|---|---|---|
| `MAX_SEQ_LEN` | 2048 | Context length, fixed for evaluation |
| `TIME_BUDGET` | 300 | Training wall-clock seconds (5 min) |
| `EVAL_TOKENS` | 40 × 524288 | Tokens used in validation eval |
| `Tokenizer` | class | BPE tokenizer wrapper (vocab size 8192) |
| `make_dataloader` | fn | BOS-aligned best-fit packing dataloader (100% utilization, no padding) |
| `evaluate_bpb` | fn | Fixed evaluation — **do not replicate or modify** |

### train.py classes

- **`GPTConfig`** (dataclass): model shape — `n_layer`, `n_head`, `n_kv_head`, `n_embd`, `sequence_len`, `vocab_size`, `window_pattern`
- **`GPT`**: full transformer — shared rotary embeddings, value embeddings (ResFormer-style) on alternating layers, per-layer `resid_lambdas` and `x0_lambdas` scalars, logit softcapping at 15, RMSNorm
- **`CausalSelfAttention`**: multi-head attention via Flash Attention 3. Supports GQA (`n_kv_head`), sliding window via `WINDOW_PATTERN`
- **`MLP`**: two-layer feed-forward with relu-squared activation (`F.relu(x).square()`)
- **`Block`**: pre-norm residual block (attention then MLP, both pre-normed)
- **`MuonAdamW`**: hybrid optimizer — Muon (Newton-Schulz orthogonalization) for all 2D matrix params, AdamW for embeddings/scalars/lm_head

### Hyperparameters block (`train.py` lines 432–451)

These are the primary experiment knobs:

```python
# Model architecture
ASPECT_RATIO = 64        # model_dim = DEPTH * ASPECT_RATIO (rounded up to HEAD_DIM multiple)
HEAD_DIM = 128           # attention head dimension
WINDOW_PATTERN = "SSSL"  # L=full context, S=half context; repeats across layers; last layer always L

# Optimization
TOTAL_BATCH_SIZE = 2**19  # ~524K tokens per optimizer step
EMBEDDING_LR = 0.6        # Adam LR for token embeddings
UNEMBEDDING_LR = 0.004    # Adam LR for lm_head
MATRIX_LR = 0.04          # Muon LR for weight matrices
SCALAR_LR = 0.5           # Adam LR for per-layer scalars
WEIGHT_DECAY = 0.2        # weight decay for Muon
ADAM_BETAS = (0.8, 0.95)  # Adam beta1, beta2
WARMUP_RATIO = 0.0        # fraction of budget for LR warmup
WARMDOWN_RATIO = 0.5      # fraction of budget for cosine cooldown
FINAL_LR_FRAC = 0.0       # final LR as fraction of peak

# Model size
DEPTH = 8                 # number of transformer layers — primary complexity knob
DEVICE_BATCH_SIZE = 128   # per-device microbatch (reduce if OOM)
```

`model_dim = ((DEPTH * ASPECT_RATIO + HEAD_DIM - 1) // HEAD_DIM) * HEAD_DIM`. With defaults: `model_dim = 512`, `n_head = 4`.

### Training loop details

- **Gradient accumulation**: `grad_accum_steps = TOTAL_BATCH_SIZE // (DEVICE_BATCH_SIZE * MAX_SEQ_LEN)`
- **LR schedule**: linear warmup → flat → cosine cooldown to `FINAL_LR_FRAC * peak_lr`
- **AdamW LRs** scaled by `(model_dim / 768) ** -0.5` (μP-style dimension scaling)
- **GC**: frozen after step 0 to avoid ~500ms stalls; manual collect every 5000 steps
- **Fast-fail**: `exit(1)` if `loss > 100` or `NaN` (prints `FAIL`)
- **Timeout**: runs exceeding 10 minutes should be killed by the agent and treated as crashes
- **Compilation**: `torch.compile(model, dynamic=False)` applied after construction; first 10 steps are warmup excluded from `training_seconds`

### Output format

```
val_bpb:          0.997900   # PRIMARY METRIC — lower is better, vocab-size-independent
training_seconds: 300.1      # wall-clock training time (excludes startup/compilation)
total_seconds:    325.9      # total wall-clock time including startup
peak_vram_mb:     45060.2
mfu_percent:      39.80      # model FLOPs utilization (normalized to H100 bf16 peak)
total_tokens_M:   499.6
num_steps:        953
num_params_M:     50.3
depth:            8
```

---

## Code Conventions

- All hyperparameters are module-level `ALL_CAPS` constants in `train.py`; no CLI argument parsing
- `norm(x)` is a module-level alias for `F.rms_norm(x, (x.size(-1),))`
- Value embeddings are on layers where `layer_idx % 2 == (n_layer - 1) % 2` (alternating, last layer always included)
- Flash Attention 3 is loaded from `"varunneal/flash-attention-3"` on Hopper (H100) and `"kernels-community/flash-attn3"` on others — **do not change this**
- Model is constructed on `"meta"` device, then moved to CUDA with `to_empty` + `init_weights()`
- `PYTORCH_ALLOC_CONF=expandable_segments:True` is set at the top of `train.py` before torch import
- `TOTAL_BATCH_SIZE` must be divisible by `DEVICE_BATCH_SIZE * MAX_SEQ_LEN`

---

## Research Agent Instructions

### Constraints (hard)

1. **Only modify `train.py`** — never touch `prepare.py`
2. **No new package installs** — use only what is in `pyproject.toml`
3. **Do not replicate or wrap `evaluate_bpb`** — it is the ground truth metric
4. `TOTAL_BATCH_SIZE` must remain divisible by `DEVICE_BATCH_SIZE * MAX_SEQ_LEN`

### Constraints (soft)

- **VRAM**: some increase acceptable for meaningful `val_bpb` gains; OOM = crash, log and revert
- **Simplicity**: prefer simpler code. A 0.001 improvement adding 20 hacky lines is usually not worth keeping. Deleting code and getting equal results is a win.

### Decision rule

| Outcome | Action |
|---|---|
| `val_bpb` strictly lower | Keep commit, advance branch, log `keep` |
| `val_bpb` equal or higher | `git reset --hard HEAD~1`, log `discard` |
| Trivial crash (typo, off-by-one) | Fix and re-run |
| Non-trivial crash (OOM, broken idea) | Log `crash`, revert, move on |

### Experiment ideas (non-exhaustive)

- **Hyperparameters**: `DEPTH`, `ASPECT_RATIO`, `HEAD_DIM`, `TOTAL_BATCH_SIZE`, learning rates, `WEIGHT_DECAY`, `WARMDOWN_RATIO`, `ADAM_BETAS`
- **Architecture**: GQA (reduce `n_kv_head`), MLP expansion ratio, activation function, value embedding layer count, softcap value
- **Optimizer**: Muon `ns_steps`, `FINAL_LR_FRAC`, warmup shape
- **Attention**: `WINDOW_PATTERN` variants (`"L"`, `"SL"`, `"SSSSL"`, etc.)

### Never stop

Once the experiment loop starts, **do not ask the human whether to continue**. Run until manually interrupted. If out of ideas, re-read `prepare.py` and `train.py`, try combinations of previous near-misses, or try more radical architectural changes.

---

## Troubleshooting

**Missing data or tokenizer:**
```bash
uv run prepare.py
```

**OOM crash (`CUDA out of memory`):**
Reduce `DEVICE_BATCH_SIZE` (e.g. 64 or 32) or reduce `DEPTH`. Log as `crash`, revert.

**NaN loss / `loss > 100` (prints `FAIL`, exits 1):**
Check for very high learning rates, bad weight init, unusual activation. Revert and log as `crash`.

**Run exceeds 10 minutes:**
Kill the process. Log as `crash` with `0.000000` / `0.0`, revert, move on.

**`AssertionError: TOTAL_BATCH_SIZE % tokens_per_fwdbwd == 0`:**
`TOTAL_BATCH_SIZE` must be divisible by `DEVICE_BATCH_SIZE * 2048`. Keep both as powers of 2.

**Flash Attention import error:**
The FA3 kernel loads from HuggingFace Hub at import time via the `kernels` package — requires network on first load. Do not modify the `get_kernel` lines.

**`val_bpb` not found in run.log:**
```bash
tail -n 50 run.log   # look for Python traceback
```
The summary block only prints if training completes normally. Empty grep output = crash.
