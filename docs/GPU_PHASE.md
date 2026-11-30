# GPU phase — harness, verification, and what is still unmeasured

The GPU phase is **built and tested**, but **not yet run on a GPU**: this build
environment has no CUDA device. This document is explicit about which is which,
because the whole point of the phase is a *measurable* system.

```bash
python -m boxz torch verify                 # exit 0 = GPU proven, 4 = no GPU
python -m boxz torch profile  --config ...  # data/forward/backward/optim split
python -m boxz torch gpu-bench --config ... # fp32 vs bf16 vs fp16 (+ compile)
```

---

## 1. Environment in this sandbox (measured)

```json
{
  "torch_version": "2.15.0+cu132",
  "torch_cuda_build": "13.2",
  "cuda_available": false,
  "device_count": 0,
  "nvml_available": false,
  "sdpa_backends": ["flash_attention", "math"],
  "reason": "torch was built for CUDA but no device is visible to the process"
}
```

`nvidia-smi` is absent and `/dev/nvidia*` does not exist. **No GPU measurement is
possible here**, and `boxz torch verify` / `gpu-bench` exit **4** to say so. They
never emit a zero that could be mistaken for a result.

## 2. Causal masking in the PyTorch path — verified

The PyTorch attention uses
`F.scaled_dot_product_attention(..., is_causal=True)`. That is *not* taken on
trust; three tests in `tests/test_attention_causality.py` prove it:

| test | what it proves |
|---|---|
| `test_torch_sdpa_is_causal_exactly` | `is_causal=True` equals an explicit lower-triangular mask (max diff 3.6e-07) |
| `test_torch_attention_cannot_see_the_future` | perturbing token *t* leaves all outputs at `< t` **bit-identical** |
| `test_torch_block_is_causal_at_large_activation_scale` | still causal with 400× amplified projections — the trained-model regime that defeated the NumPy engine |

The NumPy escape (the `-30` masking bug) **cannot recur in the PyTorch path**:
there is no hand-written mask to get wrong.

## 3. Real CPU-side bottleneck — measured, Rust not justified

`python -m boxz torch profile --config configs/boxz-1m.json --batch-size 8 --steps 30`

| phase | ms/step | share |
|---|---|---|
| data (batch + transfer) | 0.119 | **0.0 %** |
| forward | 87.154 | 33.5 % |
| backward | 154.188 | 59.2 % |
| optim | 19.042 | 7.3 % |
| **total** | **260.503** | |

Verdict from the harness: *"forward+backward are 92.7 % of the step. A faster
host data engine cannot fix CPU-bound matmuls, so Rust is not justified by this
profile."*

This is the measurement item 10 asked for. `TorchBatchStream` already makes data
loading free; the remaining cost is arithmetic, which only a GPU addresses. The
GPU profile cell in the notebook will re-run this on real hardware and will flip
the verdict only if `data` actually crosses 25 %.

## 4. What the GPU benchmark will produce

`boxz torch gpu-bench` measures, for each configuration:

- tokens/s, steps/s, median ms/step **and** standard deviation
- peak allocated **and** reserved GPU memory
- mean and max GPU utilisation, mean memory utilisation (via NVML)
- `speedup_vs_fp32` for every row
- for `torch.compile`: compilation time reported separately from step time

Configurations: `cuda-fp32`, `cuda-bf16`, `cuda-fp16` (skipped below compute
capability 7.0), `cuda-bf16-compiled`.

**Measurement rules enforced in code**

1. 5 warm-up steps before any timing.
2. Every timed region bracketed by `torch.cuda.synchronize()` — the plan's
   §7 requirement, otherwise async kernels report impossible throughput.
3. `_NvmlSampler` returns `None`, never `0`, when `pynvml` is missing.
4. Unavailable configurations are reported as `available: false` with a reason.
5. The result embeds the environment and the exact workload (params, batch size,
   context length, grad accumulation, steps), so two runs are comparable.

## 5. Checkpoint separation (item 9)

GPU runs write to `checkpoints/torch-gpu/` (the CLI default) or an explicit
`--checkpoint-dir`. They never touch the historical NumPy tree. Verified:

```
before:  checkpoints/live-sft/best/model.npz  md5 9ba747fe0bd7284131dd
after a full GPU-dir train + resume:          md5 9ba747fe0bd7284131dd
```

Each PyTorch checkpoint additionally contains `model.npz` (NumPy layout) so the
existing chat app can serve it without conversion.

## 6. Recovery — verified, not assumed

Already covered in `tests/test_torch_engine.py`:

| property | result |
|---|---|
| interrupt at step 2, resume, compare to uninterrupted run | **bitwise identical weights** |
| resume with no checkpoint | refuses with an explicit error |
| resume after a config change | refuses (config hash mismatch) |
| resume onto a different corpus | refuses (window-count mismatch) |
| time limit reached | stops at a step boundary, writes a complete resumable checkpoint |

The notebook re-runs this on the GPU as step **5e**, *before* the long run, per
the instruction not to start training until recovery passes.

## 7. Order of operations on Kaggle

The notebook enforces the gating explicitly:

```
5a verify CUDA        (exit 4 -> stop)
5b profile            (is the GPU fed?)
5c benchmark          fp32 / bf16 / fp16 / compiled
5d smoke test         50 steps
5e recovery test      interrupt + resume
5  long run           only after 5a-5e pass
```

## 8. Still unmeasured — stated plainly

- **Every CUDA number.** No device exists here. The BF16/FP16/`torch.compile`
  rows remain `available: false` until the notebook runs.
- **GPU utilisation.** Reported as `null` for the same reason.
- Whether BF16 is numerically safe *for this model* over a long run. PyTorch's
  `GradScaler` is enabled for FP16, and no scaler is used for BF16 (it does not
  need one), but a long-run divergence check can only happen on hardware.

Until those run, the only throughput claim this repository makes is the measured
CPU one: **PyTorch 3,900 tok/s vs NumPy 2,653 tok/s (1.47×)** on a 2-core box.


---

## 9. Kaggle readiness checklist (verified before hand-off)

Audited on the branch, not assumed.

| # | Check | Status |
|---|---|---|
| 1 | notebook committed to the same branch as the latest code | ✅ blob `91d4e48` on `arena/4106a7ce-boxz-ai` |
| 2 | every code cell is valid Python (no `!` magics) | ✅ 14/14 parse, 0 magics |
| 3 | dependencies installed explicitly, not assumed | ✅ numpy + torch (verified, CUDA build installed only if missing) + pynvml |
| 4 | one canonical checkpoint path | ✅ `/kaggle/working/checkpoints-gpu` in every cell |
| 5 | checkpoint path is persistent output | ✅ under `/kaggle/working` |
| 6 | CUDA gate aborts the run when no GPU | ✅ raises `SystemExit` on exit 4 |
| 7 | recovery test runs **before** the long run | ✅ cell 21 vs cell 22 |
| 8 | corpus bootstrap works on a bare checkout | ✅ `--fetch` reproduces 5,476,658 chars |

### Two blockers found and fixed during this audit

**Dependency installation was incomplete.** The original cell ran
`pip install numpy` and then *assumed* a CUDA torch was present. It did not
verify `torch.version.cuda`, so a CPU-only wheel would have been accepted
silently. Now: torch presence **and** CUDA build are checked, a CUDA wheel is
installed when missing, `nvidia-ml-py3` is installed for real utilisation
numbers, and the cell prints a clear warning when no device is visible.

**The corpus was not reproducible on Kaggle.** `data/raw/*` and
`data/processed/*` are gitignored, so a session with only the repository
attached has **no training data**. `tools/build_live_corpus.py` would then
write a 30,306-character file (instructions only) and exit **0** — a 180×
shortfall reported as success. Fixed: the builder now has `--fetch`, which runs
the project's own licence-checked fetchers, and refuses (exit 2) below 1M
characters with an actionable message. Verified to reproduce the full
**5,476,658 characters** from a bare checkout.

Also fixed: `--until-step` and the time limit now always leave a numbered
`step_*` generation, so a mid-schedule stop on Kaggle is resumable even if
`final` is later overwritten by a notebook re-run.
