# Phase 3B.1 — Mixture Feasibility Review

**Research and measurement only.** No training, no E0, no checkpoint rebuild, no
dataset or tokenizer change, no modification to historical results. No source
code was altered: three defects were found and are **reported below for
approval**, not fixed.

Predecessor: `design/PHASE3B_IMPLEMENTATION.md` (commit `b3335af`).

---

## 0. Correction to the previous report

The Step 1–3 report stated *"676 total, 675 pass, 1 fail, 22 skipped."* That was
arithmetic error: 676 − 1 fails to subtract the 22 skips. **The correct figure is
653 passed**, and the report's "675" double-counted skipped tests as passes.

### Exact pytest summary

```
$ .venv/bin/python -m pytest tests/ --tb=no
FAILED tests/test_inference.py::test_generate_ids_does_not_leak_stop_token - ...
1 failed, 653 passed, 22 skipped in 55.37s
```

| Quantity | Value | Note |
|---|---|---|
| Collected | 676 | |
| Passed | **653** | |
| Failed | **1** | |
| Skipped | 22 | |
| Errors | 0 | |

**Are skips included in the total?** Yes. pytest counts collected = passed +
failed + skipped + errors. `676 = 653 + 1 + 22`. The 22 skips are counted in the
676; they are not passes. `pytest -q`'s last output line is the `=====` rule,
which is why the summary has to be read from the `-q` tail or a JUnit XML.

### The single failure, and its historical status

`tests/test_inference.py::test_generate_ids_does_not_leak_stop_token` calls
`load_checkpoint("checkpoints/v3-sft/best")`, which does not exist.

**Confirmed pre-existing, not caused by this branch.** Verified by checking out
the base commit `4151c82` and running the single test:

```
at commit 4151c82:
FAILED tests/test_inference.py::test_generate_ids_does_not_leak_stop_token
E  FileNotFoundError: checkpoint not found: checkpoints/v3-sft/best
```

`git ls-files checkpoints/` returns only `README.md` and `registry.json`; every
checkpoint directory is gitignored (`.gitignore` lines 18–19), so the weights
never existed in the repository. The test's own docstring says it *"Uses the real
tokenizer + checkpoint when available; skipped otherwise"*, but the
`load_checkpoint` call sits **outside** any skip guard, so it raises instead of
skipping. That is a latent test bug, unrelated to Phase 3B.

---

## 1. The feasibility problem, stated exactly

Mixture M2 requests 4% CSS. The CSS stratum holds **18,250 marked tokens** in
**9 documents**. A stratum of `a` tokens at share `s` caps total training tokens
at `a × epochs / s`, so:

```
18,250 × 3 epochs / 0.04 = 1,368,750 tokens   (3-epoch ceiling)
18,250 × 43.09 / 0.04 = 19,659,813 tokens     (the design's 19.66M target)
```

CSS alone determines the ceiling. Measured across every stratum:

| css epochs | max total tokens | steps @1,024 tok | hours @214 tok/s |
|---|---|---|---|
| 1 | 456,250 | 446 | 0.59 |
| 2 | 912,500 | 891 | 1.18 |
| **3** | **1,368,750** | **1,337** | **1.78** |
| 5 | 2,281,250 | 2,228 | 2.96 |
| 10 | 4,562,500 | 4,456 | 5.92 |
| 13.5 | 6,159,375 | 6,015 | 8.00 |
| 43.1 | 19,664,375 | 19,203 | 25.52 |

The 19.66M target is reachable only at **43 CSS epochs**, **17.7 html epochs**
and **12.4 SFT-replay epochs** — six of eight strata past five passes.

### Related arithmetic corrections

Two figures in the design are inconsistent with the design's own config:

1. **Steps.** The design's §7 table sets `batch_size 1` × `grad_accum_steps 8` ×
   ctx 512 = **4,096 tokens/step**, and 1,500 steps × 4,096 = 6.14M. But the
   measured G1 run used `batch 2 × accum 1 × 512` = **1,024 tokens/step**
   (`configs/boxz-26m-run.json`; 3,000 steps × 1,024 = 3,072,000 tokens, and
   `reports/G1_RESULT.md` confirms 3.98 h, i.e. 4.78 s/step). At the design's
   own 1,024 tok/step, **1,500 steps = 1,536,000 tokens, not 6.14M**.
2. **Duration.** 6.14M tokens at the measured 214 tok/s sustained is **7.98 h**,
   not the "~3.5 h" in §7.1 and §7.2. The "3.5 h" implies ~487 tok/s, which is
   1.9× the sustained rate the design itself says not to use for planning
   (§7.2: *"the isolated microbenchmark said 557. Do not use it"*). This phase's
   tables use **214 tok/s** throughout.

### The epoch ceiling is not the only binding scheduling constraint

The design's `warmup_steps: 150` is a fixed count. At a 3-epoch run of 1,337
steps that is 11% of the run; at a 1-epoch run of 446 steps it is 34%.

---

## 2. Additional CSS data — research only, nothing downloaded

### What already exists

| source | CSS content | verdict |
|---|---|---|
| P2B `css` stratum | 9 docs, 18,250 tokens, **no duplicate hashes** | thin but clean |
| npm / three.js region | **0 stylesheets**; 4,833 CSS-like declarations inside `.js` files | **not CSS** |
| `pretrain_rebuild.txt` | 4 `// …html` headers, none are stylesheets (they are blog/article links) | none |

The npm corpus is 5,472 files: **4,860 `.js`, 605 `.mjs`, 4 `.html`, 2 `.cjs`,
1 `.md`, 0 `.css`**. The 4,833 "CSS-like declarations" are property assignments
inside JavaScript style objects (e.g. `three/LUT3DStyle.js`). They teach CSS-in-JS
objects, not stylesheets, so they must **not** be counted toward CSS coverage.

### Quality of the 9 existing CSS documents

| signal | count |
|---|---|
| `@media` queries | 6 |
| `@keyframes` | **0** |
| CSS custom properties (`--x:`) | 5 |
| flexbox declarations | 16 |
| CSS grid declarations | **0** |
| pseudo-classes (`:hover` etc.) | 19 |
| comments | 101 |

Sources are MIT-licensed repositories (`google/material-design-lite` ×6,
`necolas/normalize.css` ×1, `microsoft/Web-Dev-For-Beginners` ×2). All nine are
distinct. The material is real but narrow: **no grid, no keyframes**, and only a
handful of media queries.

### Candidate sources — licensing verified, sizes are estimates

| source | license | why suitable | caveat |
|---|---|---|---|
| Bootstrap `dist/css/*.css` + scss | **MIT** | largest real-world CSS in the wild; grid, utilities, components, breakpoints | compiled output is highly repetitive |
| Tailwind CSS source + compiled | **MIT** | utility-first idiom covers the largest real style vocabulary | generated utilities repeat structurally |
| Font Awesome CSS | **MIT** (code); SIL OFL for fonts, CC BY 4.0 for icons | icon-font CSS, `:before` content | icons are not CSS we need |
| Bulma / Foundation / Materialize | **MIT** | grid + component CSS | overlapping idioms |
| `necolas/normalize.css`, `csstools/sanitize.css` | **MIT** | small, canonical resets | already partly covered |
| MDN browser-compat data | **CC0** | authoritative feature list for coverage checks | not training prose |
| Common Corpus / The Stack v2 (CSS subset) | permissive, file-level filtering | bulk scale, 67.5 TB corpus | provenance uneven; needs its own audit |

**Licensing caveat that matters:** several permissive CSS sources also ship
upstream assets under different terms — Font Awesome's *icons* are CC BY 4.0 and
its *fonts* SIL OFL, even though its CSS is MIT. Only the `.css`/`.scss` files
should be used, and their headers retained.

Facts worth recording: Common Corpus (~2T tokens) provides per-file license
metadata and reports 142.7B MIT and 68.8B Apache-2.0 tokens; The Stack v2 is
Apache-2.0 at the corpus level with per-file provenance. Both still require
per-file filtering rather than trusting the umbrella license.

### Rules any future acquisition must follow (not yet executed)

1. **License check per file**, not per repository; record the license in the
   manifest beside each document.
2. **Deduplicate** by normalised hash; compiled CSS (Bootstrap dist) repeats
   heavily and would inflate epochs without adding coverage.
3. **Strip minified files.** A minified stylesheet is one enormous single line
   and teaches almost nothing about authoring.
4. **Hold out evaluation CSS.** All 11 `html_css` tasks (3a1) and the 50 "HTML
   and CSS" tasks (3a) must be excluded from any new CSS source. The suite is
   frozen and its digests are pinned, so leakage would invalidate every
   historical comparison.
5. **Keep the tokenizer frozen.** New CSS text must encode with the existing
   4,096-token vocabulary (`b650def3…`); no re-tokenisation.
6. **New documents must not enter `p2b_train.txt`** — that file's digest is part
   of the historical record.

### How much CSS would actually be enough

To lift the ceiling to a realistic run without exceeding 5 epochs:

| target total | css needed at 4% share | css needed at 1.5% share |
|---|---|---|
| 2.28M (5 ep today) | 18,250 (current) | 6,844 |
| 4.56M | 36,500 | 13,688 |
| 6.14M | 49,120 | 18,420 |
| 19.66M | 157,184 | 58,944 |

**~157,000 CSS tokens (about 1,100 documents of current average size) would make
the design's 19.66M target feasible at 4% and 5 epochs.** That is a modest,
achievable acquisition — two or three permissively licensed CSS frameworks —
and it is the cleanest fix available.

---

## 3. Alternative mixture configurations

All figures computed from measured marked-token availability, 214 tok/s,
1,024 tokens/step, **5-epoch cap**.

| | A (design) | B | C | D |
|---|---|---|---|---|
| sft_replay | 15% | 15% | 15% | 16% |
| p2b_instruction | 12% | 12% | 12% | 13% |
| python | 20% | 20% | 20% | 20% |
| javascript | 12% | 12% | 12% | 14% |
| html | 9% | 9% | 9% | 4% |
| css | **4%** | **1.5%** | **2%** | **1.5%** |
| text | 8% | 8% | 8% | 8.5% |
| npm | 20% | 22.5% | 22% | 23% |
| **max total tokens** | 2,281,250 | 5,547,667 | 4,562,500 | 6,083,333 |
| **steps** | 2,228 | 5,418 | 4,456 | 5,941 |
| **hours** | 2.96 | 7.20 | 5.92 | 7.90 |
| **binding stratum** | css | html | css | css |
| instruction-bearing | 27.0% | 27.0% | 27.0% | 29.0% |

Per-stratum epochs **at each mix's own 3-epoch-cap total**:

| stratum | A | B | C | D |
|---|---|---|---|---|
| sft_replay | 0.86 | 2.09 | 1.72 | 2.45 |
| p2b_instruction | 0.66 | 1.61 | 1.33 | 1.92 |
| python | 0.78 | 1.91 | 1.57 | 2.09 |
| javascript | 0.50 | 1.21 | 1.00 | 1.55 |
| html | 1.23 | 3.00 | 2.47 | 1.46 |
| css | **3.00** | **2.74** | **3.00** | **3.00** |
| text | 0.31 | 0.76 | 0.62 | 0.88 |
| npm | 0.02 | 0.05 | 0.04 | 0.06 |

An availability-proportional mix (one pass over everything, no repetition) is
included for reference but rejected: npm is **89.5%** of available tokens, so it
reproduces the G1 imbalance at 1.59% instruction.

### What each configuration gives up

| config | gains | sacrifices |
|---|---|---|
| **A — 4% css, as designed** | CSS is properly weighted against a shrinking corpus; honest intent | Caps the run at 2.28M tokens (2,228 steps, 2.96 h). At 3 epochs, **every stratum is under one pass** except CSS — the model sees each language once and CSS three times. Lowest information exposure of any option. |
| **B — css 1.5%** | Longest honest run available before HTML binds (5.55M); every stratum reaches a real fraction of a pass; CSS still gets 2.7 passes | CSS is de-prioritised to 1.5% — it becomes the *thinnest* language while `html_css` is 11 of 60 3a1 tasks. HTML becomes the new binding constraint at 3.0 epochs. |
| **C — css 2%** | Middle path; 4.56M tokens; CSS exactly at the cap | Still CSS-bound; no stratum exceeds 3 passes |
| **D — rebalanced** | Largest run (6.08M); JS raised to 14% to match its availability; instruction raised to 29% | Cuts HTML from 9% to 4% while `html_css` carries 11/60 3a1 tasks; the biggest departure from the designed mix, so the least comparable to the design's E1 experiment |

**None of these is a capability claim.** No configuration here has been run, and
no evidence exists that any of them improves anything.

---

## 4. Curriculum vs fixed mixture — against the actual trainer

The question is whether staged scheduling beats one fixed mixture. The answer
depends on what `Trainer.fit` can do.

### Measured capabilities

| capability | status | evidence |
|---|---|---|
| Sample from a mixture per step | **no** | `fit()` draws every batch from `self.corpus`, fixed at `__init__` |
| Swap mixture mid-run | **no** | no hook; `self.corpus` is read-only in the loop |
| Stop at an arbitrary step | **no** | only exit is `while self.step < cfg.max_steps`, or `max_minutes` (wall clock) |
| Resume with weights + optimizer + RNG + step | **yes** | `_resume` restores all four |
| Resume with the LR schedule position | **no** | `train_state` stores step/optimizer/rng but **not** `max_steps`; the schedule is rebuilt from the *current* config |
| Warm start via `init_from` | yes, but discards optimizer state | docstring: *"weights only, step 0, fresh optimizer and schedule"* |

### What that means for a staged curriculum

**With matching `max_steps`** the LR is continuous across a resume — measured
jump −0.12% at step 600, −0.32% at step 1200. So the *schedule* is not the
problem.

**The problem is stage boundaries.** There is no `max_steps`-per-stage
parameter: `fit()` runs until `cfg.max_steps`. To stop stage A at step 600 you
must either

- set `max_steps=600`, resume, and **accept a rebuilt schedule** (the resume
  then re-warms and re-anneals, so the run is three schedules, not one), or
- use `max_minutes` and stop on the wall clock, which cannot land on an exact
  step: a 600-step stage is 0.85 h at 557 tok/s but 1.97 h at 214 tok/s, so an
  operator cannot hit step 600 reliably. A boundary missed by 40 steps silently
  changes the curriculum the report claims to have run.

**My earlier claim of a "+514% LR spike" was wrong** and is retracted: it came
from comparing stages with mismatched `max_steps`. The real defect is the
inability to end a stage at a chosen step, not an LR discontinuity.

### Verdict

**A fixed mixture is the only option the current trainer supports faithfully.**
Implementing a curriculum requires one of:

- (a) a small, additive change: honour a `stop_at_step` (or reuse
  `train_state["max_steps"]` on resume so the schedule continues), or
- (b) constructing each stage's corpus and calling `fit()` in sequence with
  `init_from`, accepting three separate schedules and three optimizer resets.

Both are **code changes and need approval**. Neither was made.

**Even with support, the evidence does not favour a curriculum yet.** The design's
justification for staging is a hypothesis (§5, [HYPOTHESIS]); the measured facts
point the other way: with only 1.4–6M tokens available, a 3-stage curriculum gives
each stage ~0.3–2 passes over its materials, which is too little to learn from
before the mixture changes again. A fixed mixture also has the practical advantage
of being reproducible from one manifest and one seed.

---

## 5. Checkpoint gates: justified vs provisional

### Experimentally justified

| rule | justification (measured) |
|---|---|
| **Loss never selects a checkpoint** | G1: pretrain val 5.7171 → 2.5369 ("best") while SFT-val went 5.7228 → 7.8717 and probes 1/9 → 0/9, next-token 0.2765 → 0.0570 |
| **Instruction, language and coding gated independently** | G1 regressed all three simultaneously; any single aggregate score would have hidden it |
| **A family gain never offsets another family's loss** | Structural consequence of the above |
| **probe_passes_drop = 0** | n = 9; one probe is 11.1 pp, so no drop is within noise |
| **Degenerate output rejects outright** | G1's selected checkpoint emitted `var var var` |
| **Missing baseline ⇒ UNVERIFIABLE, not pass** | The v3 weights do not exist in this repository |

### Provisional — stated as tolerances, not targets

| rule | value | why provisional |
|---|---|---|
| `next_token_drop_pp` | 5.0 | four historical v3 runs all measured 0.2765, but that is one model at one point; 5 pp is plausible, not calibrated |
| `suite_pass_rate_drop_pp` | 3.0 | 3 pp of 514 = 15.4 tasks. Wilson 95% CI half-width at low pass rates is 1.26–1.91 pp, so 3 pp *just* clears noise — but it was chosen before that calculation was done |
| `category_fail_regression` | 2 | allows two categories to worsen; arbitrary |
| `loss_veto_pp` | 15.0 | one data point (G1's +37.5%); no distribution |

### Defect found — reported, not fixed

`boxz/training/gate.py` lines 50–51 justify `suite_pass_rate_drop_pp` with:

> *"smallest suite category has ~3 tasks; 1/3 = 33 pp"*

**This is factually wrong.** The 3a suite has 9 categories of **50–53 tasks**
each; 3a1 has **python 18, javascript 16, composition 15, html_css 11**. The
smallest category anywhere holds **11 tasks**, so one task is 9.09 pp of it, not
33 pp. The gate's *value* (3.0 pp) remains defensible on the noise argument
above, but the stated rationale does not support it.

Per the restriction on changing implemented code, **this is reported for
approval and not corrected.**

### Establishing acceptance without the v3 checkpoint

The v3 weights are gone (`checkpoints/` holds only `registry.json` and empty
`registry` metadata; no `v3-sft` directory has ever been tracked). Acceptance
therefore cannot be a comparison against a re-measured v3 run. Options, in order
of preference:

1. **In-run baseline.** Warm-start every arm from *the same* subject checkpoint
   and treat that checkpoint's own measurements, taken in this run, as the
   baseline. Comparison stays apples-to-apples because all arms share a parent.
2. **Paired seeds with recorded provenance.** Run the candidate and a
   fixed-mixture control under identical seeds, data and schedule; the control
   *is* the baseline, and its numbers supersede the historical table.
3. **Historical scores as a sanity band, never a gate.** The recorded v3 numbers
   (0.2765, 1/9, 5.7228) can flag a gross anomaly. They cannot accept or reject a
   checkpoint, because the weights that produced them no longer exist.

**None of these weakens regression protection.** Option 1 and 2 are *stricter*
than a historical comparison, because both sides are measured under the same
conditions. What is removed is only the fiction that a number whose provenance
cannot be re-checked is a gate.

**What must not happen:** lowering a threshold so a candidate passes. The 90%
gates from the earlier design remain unattained and unclaimed; the best measured
next-token accuracy in this repository is **0.2765**, the best probe result is
**1/9**.

---

## 6. Recommendation

**Recommended: Configuration B′, with CSS acquisition as the durable fix.**

**Do now (no code change):**

1. Adopt **CSS at 1.5%** and **HTML at 7%**, freeing the difference to npm. This
   is mix B moved one step further; it lifts the 5-epoch ceiling from 2.28M to
   6.08M tokens while keeping every stratum ≤ 5 passes and instruction at 27%.
2. Keep the run at **≤ 6.1M tokens (≤ 5,940 steps)** — the most the corpus
   supports at 5 epochs — and state the epoch count per stratum in the report
   rather than a nominal step target.
3. Set `warmup_steps` **proportional to the run** (~5%), not the fixed 150.
4. Use a **fixed mixture**. Do not attempt a curriculum until a stage boundary
   can be honoured by the trainer.

**Do next, if more capability is wanted (needs approval):**

5. Acquire **~157,000 CSS tokens** from permissively licensed framework sources
   (Bootstrap, Tailwind, Font Awesome CSS only). That is the one change that
   makes a large CSS share affordable and removes CSS as the binding constraint.
   Follow the six rules in §2 — especially per-file license records, minified-file
   exclusion, dedupe, and CSS evaluation holdout.
6. Fix two documentation defects: the `gate.py` category-size claim, and the
   design's step/duration arithmetic (§1).

### Risks

| risk | severity | mitigation |
|---|---|---|
| Any acquired CSS contains suite tasks | **high** — invalidates 514-task comparisons | holdout check before use; suite digests already pinned |
| Minified CSS inflates tokens without teaching | medium | strip files with very long lines |
| Compiled framework CSS repeats structurally | medium | dedupe by normalised hash; measure distinct selectors |
| 1.5% CSS starves a category worth 11/60 3a1 tasks | medium | report `html_css` separately; do not average it away |
| A run under 6M tokens learns little | **high** | unavoidable given the corpus; this is the honest ceiling |
| Chasing a nominal 1,500-step target | high | 1,500 steps × 1,024 = 1.53M tokens; do not confuse it with 6.14M |
| Curriculum attempted without trainer support | high | fixed mixture until a step boundary exists |

### Limitations of this review

- **No training was run.** Nothing here is a capability claim.
- Candidate CSS sizes in §2 are **estimates**, not measured downloads.
- The 5-epoch cap is a **convention**, not a measured safe threshold; no
  experiment in this repository has isolated repetition effects.
- Throughput (214 tok/s) is one G1 measurement with a documented stall; a
  different machine will differ.
- The design's 90% gates remain unattained, and this review does not claim the
  recommended configuration gets closer to them.
- Three defects are reported but **not fixed**, awaiting approval:
  `gate.py`'s category-size rationale, the design's step/duration arithmetic, and
  the latent skip-guard bug in `test_generate_ids_does_not_leak_stop_token`.
