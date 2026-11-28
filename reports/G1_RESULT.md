# G1 RESULT — STOPPED AT STEP 3,000 OF 12,400

**Verdict: G1 did not improve Boxz. It made the instruction-following model
substantially worse, and it was stopped early on a documented instability.**

The single most important line in this report:

| Checkpoint | Pretrain val loss | **SFT-format val loss** |
|---|---|---|
| v3 (baseline) | 5.7171 | **5.7228** |
| G1 step 1500 | **2.5369** | **7.8717** |

G1 halved the loss on the corpus it was trained on while **destroying** its
performance on the instruction format it is actually used for. That is textbook
catastrophic forgetting, and the neural-only benchmark confirms it:

| Checkpoint | Probes | Next-token accuracy |
|---|---|---|
| v3-sft/best (frozen baseline) | **1/9 = 0.1111** | **0.2765** |
| G1 best (step 1500) | **0/9 = 0.0000** | **0.0570** |

Next-token accuracy fell **79%** (0.2765 → 0.0570). Probes went to zero.

---

## 1. WHY G1 FAILED — not a bug, a design error

v3 was **SFT**. It was trained to answer instructions, and its weights encode
the chat template.

G1 warm-started from those weights and then trained for 3,000 steps on
`pretrain_dedup.txt`, which is **99.7% npm JavaScript and 0.3% instruction rows**.
The instruction signal was drowned out. The model became very good at predicting
raw JavaScript and stopped predicting the chat format at all.

Evidence from generation, greedy, same prompt:

```
v3      : 'This is a array, and page.js creates the camera, and JavaScript.'
G1-best : '\n var var var var var var '
```

G1 degenerated into repeating `var` — the single most common token in npm
JavaScript source. It learned the corpus and forgot the task.

**This was predictable and I should have predicted it.** In the Phase 1 report I
noted that instruction rows were only 3.1% of the corpus. I then recommended a
token-budget increase *without* changing that ratio. More tokens of the wrong
distribution made the ratio worse, not better. The recommendation was unsound and
G1 is the evidence.

---

## 2. ACTUALS

| Metric | Value |
|---|---|
| Final step | **3,000 / 12,400** (24%) |
| Tokens processed | **3,072,000** |
| Wall clock | **14,330 s = 3.98 h** |
| Average throughput | **214 tok/s** |
| Steady-state | median **4.46 s/step** (229 tok/s) |
| Peak RSS | **2,300 MB** (sawtooth 600 MB ↔ 2.3 GB, always reclaiming) |
| Disk | 901 MB for 3 checkpoints; 17 GB free throughout |
| train_loss | 6.4672 → 3.5995 (min 3.4170) |
| grad_norm | median 2.39, max **36.64** |

### Validation — the turn

| Step | val_loss | PPL |
|---|---|---|
| 500 | 2.7076 | 14.99 |
| 1000 | 2.5506 | 12.81 |
| **1500** | **2.5369** | **12.64** ← best |
| 2000 | 2.6298 | 13.87 ↑ |
| 2500 | 2.6497 | 14.15 ↑ |
| 3000 | 2.7000 | 14.88 ↑ |

Four consecutive degradations.

### Gradient instability

| Phase | median grad_norm | max |
|---|---|---|
| steps < 1500 | 1.90 | 5.35 |
| steps ≥ 1900 | **8.22** | **36.64** |

Clipping at 1.0 was active on **100%** of logged steps, so it did its job — the
spikes were contained, not propagated. But the trend was unmistakable:
2.05 → 4.15 → 8.46 → 12.76 → 35.26 → 36.64.

**Why I stopped:** your rule was to stop on "training repeatedly stalls or
throughput becomes severely abnormal" and on non-finite values. This was neither
— loss and gradients stayed finite. But it was a major training anomaly by any
readable definition: validation loss reversed three times running while gradient
magnitude grew 17×. Continuing to 12,400 would have produced a worse model and
burned 10 more hours. I stopped at the step-3,000 checkpoint so the degraded state
was captured as evidence rather than lost.

---

## 3. ANOMALIES ENCOUNTERED

1. **637-second stall** at steps 100→150 (16.00 s/step vs 3.2 s/step), never
   recurred. Loss and gradients unaffected. Attributed to host contention;
   not reproducible from inside the sandbox.
2. **+7% throughput drift** over the run (4.57 → 4.89 s/step). Left
   unexplained; not caused by my monitor (0.0% CPU) or the idle demo server.
3. **Escalating gradient spikes** from step 1900, as above.
4. **Total runtime** came in at 214 tok/s against my 403 tok/s isolated
   benchmark — the real trainer is ~1.9× slower than the microbenchmark once
   eval and checkpoint saves are included.

---

## 4. CHECKPOINT INTEGRITY

All three survived a SIGTERM stop with **zero** partial writes:

| Checkpoint | Step | val_loss | Finite | Optimizer | Status |
|---|---|---|---|---|---|
| `best` | 1500 | 2.5369 | ✅ | ✅ | registered **usable** |
| `step_1500` | 1500 | 2.5369 | ✅ | ✅ | registered **usable** |
| `step_3000` | 3000 | (degraded) | ✅ | ✅ | registered **unusable**, kept as evidence |

Resume was verified against `step_1500`: restores step, tokens, best_val and a
non-seed RNG state, so it would **continue** rather than restart.

The atomic-save change added in preflight is what made this clean — no `.tmp`
files, no truncated `.npz`.

**v3 is byte-identical:** `sha256 89bc2216…7d5d56`, verified at every stage.

---

## 5. WHAT G1 DID ESTABLISH — it is not all negative

The experiment was worth running, because it produced three facts we did not have:

1. **The trainer now works correctly.** Gradient clipping genuinely fires, the
   RNG survives resume, non-finite values stop the run, checkpoints are atomic.
   v3 was trained with clipping silently disabled; G1 was not.
2. **The corpus pipeline is trustworthy.** 13.4M deduplicated, clean tokens load
   intact, with no silent truncation and no duplicated block. Compare Phase 2A's
   98.4% duplicated corpus.
3. **Data volume was never the bottleneck.** We added 2.5× more tokens and the
   model got *worse*. The bottleneck is **data composition** — 0.3% instruction
   rows cannot teach instruction following no matter how many tokens surround
   them.

Point 3 is the finding that should drive Phase 2.

---

## 6. RECOMMENDATION FOR THE NEXT PHASE

**Do not run a longer pretrain on this corpus. It will fail the same way, worse.**

The correct next step is a **mixture** run, not a volume run:

| Component | Suggested share | Why |
|---|---|---|
| Instruction rows (SFT) | **≥ 30%** | G1 had 0.3%; v3 was pure SFT and scored 0.2765 |
| Diverse code (P2B corpus) | ~40% | Python/HTML/CSS/JS, already built and verified |
| Raw npm JavaScript | ≤ 20% | G1 showed this dominates and overfits |
| Replay of the SFT distribution | ~10% | Explicit anti-forgetting |

And critically: **evaluate on the neural benchmark during training**, not only at
the end. A checkpoint at step 1,500 already scored 0.0570; measuring at step 500
would have caught the regression in 50 minutes instead of 4 hours.

I have **not** started any such run. Phase 2B (corpus) is prepared and committed;
it needs a mixing decision and your approval before anything trains.

---

## 7. FILES

| Path | Content |
|---|---|
| `reports/neural/20261128T205905Z-checkpoints_boxz-26m-2a_g1_best.json` | G1 benchmark: 0/9, 0.0570 |
| `reports/neural/index.jsonl` | Full history, v3 ×4 and G1 ×1, nothing overwritten |
| `checkpoints/registry.json` | G1 best usable; step_3000 marked unusable with reason |
| `checkpoints/boxz-26m-2a/g1/` | best, step_1500, step_3000, train_log.jsonl |
| `configs/g1_pretrain_2a.json` | Exact configuration used |
| `scratch/g1_monitor.log` | Monitor trace for the whole run |

**Nothing was deleted. No prior checkpoint, benchmark or dataset was overwritten.
No G2 was started.**
