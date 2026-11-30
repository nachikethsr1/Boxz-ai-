# PyTorch engine — migration report

Measured, not projected. Every number here came from a command run in this
repository; the command is named next to it.

The NumPy engine is **not** removed. It remains the reference implementation,
still passes its full test suite, and still serves the chat app. PyTorch is an
additional, higher-throughput path.

---

## 1. What was built

| component | file | status |
|---|---|---|
| PyTorch Transformer, identical parameter names | `boxz/torch_engine/model.py` | ✅ |
| Checkpoint converter (NumPy ⇄ PyTorch) | `boxz/torch_engine/convert.py` | ✅ |
| Resumable training loop (GPU/CPU, AMP, accumulation) | `boxz/torch_engine/trainer.py` | ✅ |
| Benchmark harness (measured, refuses to estimate) | `boxz/torch_engine/bench.py` | ✅ |
| CLI: `boxz torch train / convert / bench` | `boxz/cli.py` | ✅ |
| Kaggle entry point | `tools/train_gpu.py` | ✅ |
| Kaggle notebook | `kaggle/boxz_train.ipynb` | ✅ |
| Tests (15) | `tests/test_torch_engine.py` | ✅ |

## 2. Numerical equivalence (plan §12 stages B and C)

The port is verified against the NumPy engine rather than assumed correct.

```bash
python -m pytest tests/test_torch_engine.py -q     # 15 passed
```

| property | result |
|---|---|
| parameter names mapped 1:1 | 76/76 (tiny) and 124/124 (26M shape) |
| parameter count identical | yes, e.g. 3,492,864 both |
| forward logits max abs diff | `< 1e-3` at logit scale ≈ 0.3 |
| **argmax agreement** | **100 %** on a real 8.1M checkpoint |
| loss agreement | `< 1e-4` |
| gradient agreement (relative) | `< 5e-3`; measured worst 2.4e-4 |
| weighted (masked-SFT) loss | `< 1e-4` |

A real checkpoint converts losslessly:

```bash
python -m boxz torch convert --checkpoint checkpoints/live-sft/best
# [convert] 8,115,200 parameters
# [convert] 76/76 tensors bitwise identical
```

## 3. Three defects found during the migration

### 3.1 GELU: tanh approximation vs erf — **fixed**

`boxz/engine/ops.py` implements the **tanh approximation** of GELU (the GPT-2
formulation). `torch.nn.functional.gelu` defaults to the **exact erf** version.
Individually the two differ by ~1e-3, which looks like rounding; through six
stacked blocks it became a **5.08 absolute logit difference** on a trained
checkpoint and changed the generated text. The PyTorch port now passes
`approximate="tanh"`.

### 3.2 Silent training corruption on resume — **fixed**

`trainer.pt` (which carries the data cursor) was written *before* the cursor was
attached to the training state. Every resume therefore restarted the data stream
at position 0 while looking completely valid. Fixed by writing the resumable
state first. The regression test compares a resumed run against an uninterrupted
one and requires **bitwise-identical weights**.

### 3.3 Causality violation in the NumPy engine — **fixed, and it was the big one**

This was not a migration artefact. `ops.masked_softmax` added a finite `-30`
bias to masked entries and *then* took the row max. Softmax is invariant only to
a constant added across a whole row, so the `-30` shifted masked entries
relative to real ones. With small scores this saturates harmlessly. With the
large-magnitude scores a trained model actually produces, **the masked entries
won the softmax**.

Measured on the 8.1M checkpoint, block 1, real attention scores
`[-11168.9, -11371.5, -11320.7]` with a causal mask produced:

| | position 0 weights |
|---|---|
| correct | `[1.0, 0.0, 0.0]` |
| **old code** | `[0.0, 0.5, 0.5]` |

Position 0 attended **only to future tokens**. The model was not strictly causal
in the regime it actually operated in.

**Why no test caught it:** `test_causality_future_tokens_do_not_affect_past`
runs on a *randomly initialised* model, whose logits are O(1) — inside the
narrow regime where the bug is invisible. The fix adds
`tests/test_attention_causality.py`, which tests magnitudes up to 1e5, the exact
score pattern observed in production, exact zeros on masked positions, and a
behavioural causality test at realistic magnitude. **The new test fails against
the old code and passes against the fix** — verified by temporarily reverting it.

Effect on the trained model: attention outputs now match the PyTorch engine to
`1.2e-3` (was `5.08`), and generated code is correctly fenced:

```
before:  "Here is three."
after:   "Here is CSS that does that:\n```\n.card {\n..."
```

## 4. Measured throughput (plan §7)

```bash
python -m boxz torch bench --config configs/boxz-1m.json --batch-size 8 --steps 3
```

Machine: 2 vCPU, 3.9 GB RAM, **no CUDA device**.

| backend | tokens/s | ms/step | speedup |
|---|---|---|---|
| numpy (fp32) | 2,652.9 | 385.99 | 1.00× |
| **torch CPU (fp32)** | **3,900.0** | **262.56** | **1.47×** |
| torch CUDA fp32 | — | — | **not measured (no GPU)** |
| torch CUDA bf16/fp16 | — | — | **not measured (no GPU)** |

The GPU rows are reported as `available: false` with a reason. **No GPU speedup
is claimed**, because no GPU has been used. `reports/torch_bench.json` records
the environment alongside the numbers.

The honest expectation for a T4/P100 is a large win, but it stays a projection
until the Kaggle notebook runs and prints the measured figure.

## 5. Checkpoint recovery (plan §9)

A checkpoint directory contains:

```
model.pt            weights (+ config) for PyTorch resume
trainer.pt          optimizer, AMP scaler, RNG (python/numpy/torch/cuda),
                    train_state incl. data cursor
tokenizer.json      vocabulary
config.json         full training config
train_state.json    step, tokens, best val, run id, config hash,
                    tokenizer sha256, data cursor
model.npz           NumPy-engine copy, so the existing app can serve it
```

**Verified behaviour**

| test | result |
|---|---|
| interrupt at step 2, resume, compare with uninterrupted 4-step run | **bitwise identical weights** |
| resume with no checkpoint present | refuses, explicit error |
| resume after changing the model config | refuses (config hash mismatch) |
| resume onto a different corpus | refuses (window count mismatch) |
| `max_minutes` reached | stops at a step boundary, writes a complete, resumable checkpoint |
| generation retention | `keep_last` defaults to 3 |

The refusal cases are the point of §9: a missing or incompatible checkpoint must
never silently become a fresh run.

## 6. What is *not* done

Stated plainly, because the plan asks for measured claims only:

* **No GPU run has happened.** CUDA, bf16/fp16 and `torch.compile` paths are
  implemented and will engage automatically, but they are unexercised here.
* **Rust is not integrated.** The crate at `rust/boxz_rust/` has never compiled
  (no toolchain, and `static.rust-lang.org` is unreachable from this
  environment). Per plan §14.4 and §13, Rust comes *after* measurement shows a
  data-pipeline gap. No such gap has been demonstrated at 26M on a T4; the
  bottleneck is the Python loop, which `TorchBatchStream` already removes.
  Integrating Rust now would be speculative cost.
* **No production 10,000-step run** at the frozen 26,208,000-parameter shape.
  The engine for it is ready; the compute is not present in this sandbox.
* The pretrained NumPy checkpoints were trained **while the causality bug was
  live** (see §3.3). They are numerically valid for their objective but were
  optimised under a subtly wrong attention mask. A PyTorch run from scratch is
  the clean way forward, and the fix means the two engines now agree.

## 7. Reproduce

```bash
pip install numpy torch

python -m boxz torch convert --checkpoint checkpoints/live-sft/best
python -m boxz torch bench --config configs/boxz-1m.json --batch-size 8 --steps 5
python -m boxz torch train --config configs/boxz-live-8m.json \
    --checkpoint-dir checkpoints/torch --resume latest
python -m pytest tests/test_torch_engine.py tests/test_attention_causality.py -q
```

On Kaggle: open `kaggle/boxz_train.ipynb`, attach the repo + corpus, GPU T4,
Run All.
