# Phase 3B — Balanced Learning System Design

**Status: DESIGN ONLY. Nothing here has been run.** No training, no checkpoint
rebuild, no G2, no mixture pilot, no dataset or benchmark modification. Every
number below is either (a) measured and cites where it came from, or (b) labelled
HYPOTHESIS or RECOMMENDATION.

Companion machine-readable annex: `design/PHASE3B_MIX_CALCULATOR.json`

---

## 0. How to read this document

Every substantive claim carries one of three tags:

| Tag | Meaning |
|---|---|
| **[FACT]** | Measured in this repository or verified from a named artifact. Reproducible. |
| **[HYPOTHESIS]** | A reasoned belief that this design would test. Not yet evidenced. |
| **[RECOMMENDATION]** | A decision I am proposing for your approval. |

I have not written "Boxz will improve". There are no weights, so nothing here can
improve anything yet. What follows is a plan to find out.

---

## 1. The evidence base

### 1.1 What actually happened in G1

**[FACT]** From `reports/G1_RESULT.md`, with checkpoints we still possess:

| Checkpoint | Pretrain val loss | **SFT-format val loss** | 9 probes | Next-token acc |
|---|---|---|---|---|
| v3 (frozen baseline) | 5.7171 | **5.7228** | **1/9** | **0.2765** |
| G1 step 1500 ("best") | **2.5369** | **7.8717** | **0/9** | **0.0570** |

G1 halved the loss on its training distribution and destroyed the capability it
was supposed to retain. Next-token accuracy fell **79%**.

### 1.2 The three compounding causes

**Cause 1 — instruction signal was effectively absent. [FACT]**

`pretrain_dedup.txt` was **99.7% raw npm JavaScript, 0.3% instruction**. At G1's
best checkpoint it had seen 6,144,000 tokens, of which roughly 18,400 were
instruction — **0.09 epochs of the 210,016-token SFT set**. The model could not
have retained instruction following; it was never shown any.

**Cause 2 — checkpoint selection used the wrong metric. [FACT]**

At step 1500 the *training* val loss was at its **minimum** (2.5369) while the
*instruction* val loss was at 7.8717, near its worst. The `best` checkpoint was
therefore chosen by the metric that was improving *because* instruction
performance was collapsing. **The selection rule selected the most forgotten
checkpoint.** This is arguably the most important single finding in the project.

**Cause 3 — the naive mixture is not a mixture. [FACT — measured this phase]**

I ran the actual data pipeline:

```
cfg = DataConfig(dataset=["pretrain_sft_clean.txt", "pretrain_rebuild.txt"])
_resolve_text(cfg)  ->  pure concatenation
combined chars : 35,420,084
source 1 share : 3.08%
source 2 share : 96.92%
is pure concat : True
```

`_resolve_text` in `boxz/data/corpus.py` iterates the list and
`"\n\n".join(chunks)` them. **There is no weighting, no interleaving and no
proportional sampling anywhere in the data path.** A config that *looks* like a
50/50 mix produces 3.08%/96.92%. Anyone proposing a "balanced mixture" today
would silently reproduce G1 through a config that appears correct.

**[FACT]** The corpus is also sampled contiguously — `TokenizedCorpus.batch`
picks a random start index into the concatenated token array. Since the
concatenation is [3% instruction][97% npm], a batch is instruction-bearing only
when a random offset happens to land inside the first 3% — **and then a 512-token
window straddles instruction rows and raw JavaScript inside one sequence**.

### 1.3 The remaining artifacts

**[FACT]** `reports/neural/index.jsonl` holds 5 preserved runs: v3 at
**0.2765 next-token / 1-of-9 probes** (×4) and G1 at **0.0570 / 0-of-9**. These
are the historical anchors and must not be re-derived or overwritten.

**[FACT]** v3's SFT-format val loss (**5.7228**) is recorded. Its checkpoint is
gone, so that number cannot be re-measured — it is a *fixed historical constant*,
not a live baseline. A new run can measure its own SFT-val, but the comparison
to 5.7228 is across a lost artifact and carries that caveat permanently.

### 1.4 Infrastructure facts that constrain the design

| Fact | Value | Source |
|---|---|---|
| Model | 26,208,000 params, vocab 4096, ctx 512, 10 layers | frozen architecture |
| Measured throughput, v3 config (b1×a8) | 7.35 s/step, 557 tok/s, 1,481 MB | RECOVERY_PREP_REPORT |
| Measured sustained (G1, real run incl. eval+ckpt) | **214 tok/s**, 4.46 s/step median | G1_RESULT |
| Sustained penalty vs microbenchmark | **~1.9×** | G1_RESULT |
| Peak RSS, G1 config (b2×a1) | 2,300 MB | G1_RESULT |
| Tokenizer | sha256 `b650def3…`, 4096 vocab, seed-independent | Phase 1/3 |
| P2B corpus | 3,417,580 chars, 26.3% instruction, 42.7% Python | manifest.json |
| Corpus A | 34,328,369 chars → 13,952,846 tokens, 3.18% instruction | Phase 3 |
| SFT set | 210,016 train tokens / 11,120 val tokens | Phase 3 |

**[FACT]** Gradient accumulation averages correctly (`loss * 1/n`, then one
`optimizer.step`). Clipping at 1.0 fired on 100% of G1 steps. Non-finite values
halt the run. Checkpoints are atomic. **The trainer is not the problem** — G1
established this explicitly.

**[FACT]** These are *absent* from the codebase and would have to be built:

| Missing capability | Consequence for this design |
|---|---|
| Per-source weighting / interleaving in the data path | Mixture must be **materialised as documents**, or the code must be extended |
| Per-token loss weights in the pretrain loop | Replay up-weighting needs either doc repetition or a trainer change |
| LR warmup from a non-zero start | Warm-start currently restarts the cosine schedule at `lr` after warmup |
| Gradient centering | No logit-bias fix available without a code change |
| Expected-missing handling for the one failing test | Suite reports 1 failure unrelated to code |

---

## 2. Recommended learning strategy

### 2.1 The central recommendation

**[RECOMMENDATION] R-A — Warm-start from an SFT checkpoint and continue with a
document-level balanced mixture, selected by a multi-metric gate, evaluated
every few hundred steps.**

Concretely, four decisions that differ from everything tried so far:

1. **The mixture is materialised as documents**, not as concatenated blobs, so
   the realised proportions are *measured and asserted*, not intended.
2. **Checkpoint selection uses a gate on eval suites and SFT-val loss**, never
   training val loss alone.
3. **Evaluation happens during training at short intervals**, so a regression is
   caught in ~40 minutes of compute, not 4 hours.
4. **Instruction data is never below ~20% of the mixture** at any point in
   training, including the last step.

### 2.2 Why warm-start rather than train from scratch

**[FACT]** There is no base checkpoint other than what an SFT run would produce;
v3 is lost. A from-scratch run must first relearn instruction following, which is
what v3's SFT stage did, and we no longer have its parent either.

**[RECOMMENDATION]** Reproduce a short SFT "subject" from scratch, back it up
immediately, and warm-start the balanced run from it. This makes forgetting
*measurable*: we know exactly what capability existed at step 0 of the balanced
stage.

**[HYPOTHESIS]** A 2,000-step SFT subject on `v3_train.jsonl` (210,016 tokens,
~41 epochs) will reach an SFT-val in the region of 5.7-6.5. This is a guess and
must be measured, not assumed.

### 2.3 Strategy comparison table

**[HYPOTHESIS]** except where a row is marked [FACT]. Cost is derived from
214 tok/s measured sustained throughput.

| # | Strategy | Mechanism | Cost | Evidence for | Evidence against | Verdict |
|---|---|---|---|---|---|---|
| A | **Volume pretrain (G1)** | more tokens, same mix | 3.98 h for 3,000 steps [FACT] | — | **Measured: cost 79% of next-token acc** [FACT] | **Rejected — this is the failure** |
| B | **Pure SFT** | instruction only | low | v3 scored 0.2765 as pure SFT [FACT] | no code/project capability; is exactly the model we have | insufficient alone |
| C | **Balanced mixture, doc-level** | 20-30% instruction + code + text | ~2-4 h | G1 §6 recommends exactly this [FACT]; P2B already 26.3% instruction [FACT] | untested at this scale | **Primary candidate** |
| D | **Mixture + replay** | ≥10% draws from the SFT set, log-weighted | +~15% | replay is the standard anti-forgetting tool [HYPOTHESIS] | G1 §6 recommends it but it was never run | **Fold into C as a parameter** |
| E | **Curriculum: code → projects** | stage the mixture, easy to hard | same or more | matches user's §3 requirement | no evidence at 26M; risk of forgetting in each transition | **Secondary, test after C** |
| F | **LoRA / partial freeze** | train adapters only | cheaper? | would limit drift | no implementation; freezing a 26M model may leave too little capacity | **Not now — but see §10 risk R6** |
| G | **Distillation from own output** | self-teach | — | — | circular; would reinforce existing errors | **Rejected** |

### 2.4 What I explicitly recommend against

- **[RECOMMENDATION]** Do not run any configuration specified as
  `dataset: [a, b]`. It is concatenation. This is how G1 can happen twice.
- **[RECOMMENDATION]** Do not select a checkpoint by training val loss, at all,
  for any run that warm-starts from an instruction-tuned model.
- **[RECOMMENDATION]** Do not repeat the earlier "more tokens" recommendation.
  G1 §5 point 3 establishes that data volume was never the bottleneck.
- **[RECOMMENDATION]** Do not mix raw npm JavaScript into the balanced corpus at
  more than ~10%, and never in a contiguous block.

---

## 3. Training-data composition and quality

### 3.1 Available components (measured)

| Component | Chars | Tokens (est) | Instruction share | Notes |
|---|---|---|---|---|
| SFT set `v3_train.jsonl` | 1,349,360 | 210,016 [FACT] | 100% | **must be replay source** |
| Corpus B `p2b_train.txt` | 3,417,580 | 1,406,611 [FACT] | 26.3% [FACT] | per-language split measured: Python 42.7%, JS 13.6%, HTML 11.8%, CSS 3.3%, text 2.2% |
| Corpus A `pretrain_rebuild.txt` | 34,328,369 | 13,952,846 [FACT] | 3.18% | npm-dominated; **use as text/npm component only** |
| `pretrain_sft_clean.txt` | 1,091,713 | ~450,000 | ~100% | the instruction half of Corpus A |

### 3.2 Missing components for the required curriculum

The user's curriculum asks for **reasoning, code understanding, debugging and
project composition** training data. **[FACT]** None of these exist as corpora:

| Domain | Train corpus today | Gap |
|---|---|---|
| Language | Corpus A / B text 2.2% | thin |
| Instruction following | SFT set 210k tokens | adequate |
| Reasoning | — | **no corpus** |
| Python | 42.7% of Corpus B | good |
| HTML | 11.8% | thin |
| CSS | 3.3% | **very thin** |
| JavaScript | 13.6% | thin |
| Three.js | — | **no corpus** |
| Code understanding / debugging | partial inside instruction rows | **no dedicated corpus** |
| Project composition | — | **no corpus** |

**[RECOMMENDATION]** Do not write new training data in this phase; that is a
separate approval. But the design must state the consequence honestly: **a
"balanced curriculum" cannot be built from data that does not exist.** Any run
authorised immediately would be balanced across *available* domains only, and
must be reported as such.

**[HYPOTHESIS]** Deriving reasoning/debugging/composition training data from the
*format* of the 3a evaluation tasks is possible and cheap, but risks teaching the
benchmark. That is a leakage question for a later phase and is flagged in §10.

---

## 4. Proposed dataset proportions

### 4.1 The rule that dominates everything

**[RECOMMENDATION] R1 — Instruction-bearing tokens never fall below 20% of any
mixture, at any point in training.**

Justification is measured, not aesthetic:

| Corpus | Instruction share | Outcome |
|---|---|---|
| Corpus A (G1) | 0.3% [FACT] | next-token 0.2765 → 0.0570 [FACT] |
| v3 (pure SFT) | 100% [FACT] | 0.2765, retained [FACT] |
| Corpus B (P2B) | 26.3% [FACT] | untested on a model |

The one observation we have of instruction capability surviving is at 100%
share; the one observation of it dying is at 0.3%. 20% is the conservative
recommendation in the unexplained gap between them, and **the first experiment
should treat it as a variable, not a constant** (§8).

### 4.2 Three candidate mixtures

**[RECOMMENDATION]** All figures are *measured post-hoc* from the materialised
document file and asserted to ±1 percentage point, not intended.

| Component | M1 "Conservative" | M2 "Balanced" | M3 "Instruction-heavy" |
|---|---|---|---|
| SFT replay (`v3_train.jsonl`) | **20%** | **15%** | **30%** |
| P2B instruction rows | 10% | 12% | 12% |
| P2B Python | 18% | 20% | 14% |
| P2B JavaScript | 12% | 12% | 9% |
| P2B HTML | 9% | 9% | 6% |
| P2B CSS | 4% | 4% | 3% |
| P2B text/prose | 7% | 8% | 6% |
| Corpus A npm (capped) | 20% | 20% | 20% |
| **Instruction-bearing total** | **30%** | **27%** | **42%** |
| Rationale | maximal retention | general capability | instruction is the scarce skill |

### 4.3 Why these numbers

- **[FACT]** Corpus B's *natural* split is 42.7% Python / 13.6% JS / 11.8% HTML
  / 3.3% CSS. The proposals **reduce Python and raise CSS/HTML**, because the
  454-task suite has 50 HTML/CSS and 50 JavaScript tasks against 51 Python, and
  the training data is badly skewed toward Python relative to what is evaluated.
- **[RECOMMENDATION]** CSS is raised from 3.3% to 3-4% only. It cannot be raised
  much without writing data that does not exist; the honest position is that
  **CSS and Three.js will remain under-trained** and the evaluation should expect
  that.
- **[FACT]** Corpus A is 96.8% npm. The 20% cap keeps a large chunk (7M of 13.9M
  tokens) permanently unused. That is deliberate: it proved actively harmful.
- **[RECOMMENDATION] R2 — the npm component is treated as *filler for syntax
  fluency*, not as capability.** If experiments show it can be dropped without
  loss, drop it.

### 4.4 The data-scarcity finding — the constraint that reshapes everything

I generated the mixture annex (`design/PHASE3B_MIX_CALCULATOR.json`) and it
surfaced a problem I had not quantified when choosing the numbers above.

**[FACT] Non-npm usable training material totals 1,616,627 tokens** (Corpus B
1,406,611 + SFT 210,016). Against a 26.2M-parameter model:

| Reference | Tokens | Usable data covers |
|---|---|---|
| Chinchilla-compute-optimal (20×params) | 524,160,000 | **0.31%** |
| *All* material incl. npm (13.95M) | 13,952,846 | **2.66%** |

**[FACT] Consequence for a 3,000-step run (12.29M tokens):**

| Mix | SFT replay tokens | **SFT epochs** | Instruction-bearing |
|---|---|---|---|
| M1 Conservative | 2,457,600 | **11.7** | 30% |
| M2 Balanced | 1,843,200 | **8.8** | 27% |
| M3 Instruction-heavy | 3,686,400 | **17.6** | 42% |

**Every candidate mixture replays a 210,016-token set between 9 and 18 times,
and iterates Corpus B roughly 9.6 times.** That is not "balanced learning"; it is
a small model memorising a tiny corpus that happens to be well-proportioned.

**[HYPOTHESIS]** This almost certainly explains part of why 0.2765 next-token
accuracy is low in absolute terms. A 26M model shown 1.6M tokens of real
material cannot learn broad capability — it can only learn the material.

**[RECOMMENDATION] R10 — shorten the balanced run to 1,500 steps (6.14M tokens),
not 3,000.**

| Steps | Tokens | M2 SFT epochs | Corpus B epochs | Est. wall clock |
|---|---|---|---|---|
| 1,000 | 4.10M | 2.9 | 1.6 | ~2.3 h |
| **1,500** | **6.14M** | **4.4** | **2.3** | **~3.5 h** |
| 2,000 | 8.19M | 5.9 | 3.1 | ~4.6 h |
| 3,000 | 12.29M | 8.8 | 9.6 | ~6.9 h |

At 1,500 steps, G1-style collapse and anything learned in the first ~2.3 passes
over the data are both still visible, while overfitting is held near 4 epochs —
which v3 already demonstrated is survivable (it ran ~41 epochs of the SFT set and
retained 0.2765).

**[RECOMMENDATION] R11 — report this scarcity prominently in every result.** A
category score of, say, 12/50 on Three.js with zero Three.js training data is a
statement about the corpus, not about the model's capacity to learn Three.js.

This finding does not weaken the plan; it defines it. The honest framing of Phase
3B is: *how should a 26M model ingest 1.6M tokens of usable material without
losing what it has?* — which is exactly the forgetting question, and the reason
mixture proportions matter more than token volume.

### 4.5 Proportions must be *realised*, not *requested*

**[RECOMMENDATION] R3 — the builder measures the realised composition and the
trainer asserts it before step 1.**

A measured example of why:

**[FACT]** `dataset: [sft_clean, rebuild]` → measured 3.08% / 96.92%. The
framework accepted it silently, trained, and the result was G1.

The build step must emit, and the run must refuse to start unless, the pattern
in §7.3 is satisfied.

---

## 5. Balanced curriculum

### 5.1 Why a curriculum at all

**[HYPOTHESIS]** At 26M parameters with 512 context, the model probably cannot
learn to *compose* projects before it can reliably emit the component pieces.
Project composition is a conjunction task — it needs every component right at
once. Training on projects throughout may therefore be wasted tokens early.

**[HYPOTHESIS — competing]** Curricula introduce distribution shifts, and G1
shows this model is sensitive to distribution shift. A curriculum could cause
forgetting *at each stage boundary*. That is a real risk and the main reason the
curriculum is a secondary experiment, not the primary one.

### 5.2 The three proposed stages

**[RECOMMENDATION]** If a curriculum is run, use three stages with **replay
carried through every one** (that is what makes it safe):

| Stage | Steps (of 3,000) | Focus | Mixture shift |
|---|---|---|---|
| **S1 Foundations** | 0-1,200 | language, instruction, Python, JS, HTML, CSS fundamentals | M2 as specified |
| **S2 Connected components** | 1,200-2,200 | reasoning, debugging, multi-function components; **replay retained at 15%** | Python -4pp, debug/reasoning +6pp |
| **S3 Project composition** | 2,200-3,000 | whole projects; **replay raised to 20%** | composition +8pp, replay +5pp |

**[RECOMMENDATION] R4 — replay share *increases* at each stage boundary rather
than decreasing.** The intuition is that each shift is the moment forgetting
happens, so the anchor to the old distribution should be strongest there.

**[FACT]** This is unproven. It is a design choice justified by G1's failure
mode, and experiment E4 in §8 exists to test it.

### 5.3 The blocking problem with the curriculum

**[FACT]** S2 and S3 require training data for reasoning, debugging, code
understanding and project composition. **None exists.** The only composition
material in the repository is the 3A.1 *evaluation* set (15 tasks), which must
never be trained on.

**[RECOMMENDATION]** S1 is runnable now. S2/S3 are **not runnable** and should
not be simulated by re-labelling existing data. The design should proceed with
S1 and a data-creation phase as a prerequisite for S2/S3.

---

## 6. Catastrophic-forgetting prevention

This is the heart of the phase. Five mechanisms, ranked by evidence strength.

### 6.1 M1 — Composition floor (strongest)

**[RECOMMENDATION]** Instruction-bearing tokens ≥20% at every step, asserted
from the materialised corpus.

**Evidence:** G1 at 0.3% lost 79% of next-token accuracy [FACT]. This is the
mechanism with direct measured support, and it is the only one where we know
what happens when it is violated.

### 6.2 M2 — Checkpoint selection gate (equal strongest)

**[RECOMMENDATION]** A checkpoint may only be promoted to `best` if **all** hold:

```
(1) SFT-format val loss <= 1.05 x its value at step 0     # no format collapse
(2) 3a1 functional dimension >= 90% of its step-0 value   # behaviour retained
(3) 3a overall >= 90% of its step-0 value                 # 454-task retention
(4) training val loss is finite and not NaN               # sanity only
```

**Evidence:** G1's `best` was selected at the exact step where instruction loss
was 7.87 against a 5.72 baseline — the selection rule actively chose the worst
checkpoint [FACT]. Criterion (1) alone would have prevented shipping G1.

**[RECOMMENDATION]** Criterion (4) is deliberately *not* the selector. Loss is a
veto, never a picker.

### 6.3 M3 — Explicit replay (supporting)

**[RECOMMENDATION]** ≥15% of training tokens drawn from `v3_train.jsonl` (the
SFT distribution), **always present, never ramped to zero**.

**Evidence:** recommended in G1 §6 [FACT as a recommendation; unproven as a
mechanism]. Cost is small: at 15% of a 3,000-step run it is ~1.8M tokens ≈
8.8 epochs of the SFT set, which the model has demonstrably survived before
(v3 was trained on it for ~41 epochs).

**[HYPOTHESIS]** There is a real risk here: **replaying 8-9 epochs may cause the
model to overfit the 210k-token SFT set**, producing a model that scores well on
3a instruction tasks by memorisation. Experiment E3 tests this directly and
includes a held-out instruction set as a guard.

### 6.4 M4 — Domain-balanced batches (supporting)

**[RECOMMENDATION]** Build batches by drawing from a *pre-shuffled, mixed
document stream* rather than from a concatenated blob.

**Evidence:** the current path concatenates, so a 512-token window straddles
instruction rows and npm JavaScript *within one sequence* [FACT]. That is a
plausible mechanism for why a 3% instruction share produces less learning than
3% would suggest. **[HYPOTHESIS]** untested; cheap to fix.

### 6.5 M5 — Low learning rate on warm-start (supporting)

**[RECOMMENDATION]** Peak LR **3e-4**, one half of G1's 6e-4, with warmup.

**Evidence:** G1's gradient norm median jumped from 1.90 to 8.22 and peaked at
36.64 in its second half [FACT]. Halving the LR is the standard blunt
instrument. **[HYPOTHESIS]** that G1's instability was LR-driven and not
corpus-driven; it may be entirely corpus-driven, in which case this does nothing.
Experiment E5 tests it.

### 6.6 What will *not* save a model

**[RECOMMENDATION]** Do not rely on:
- gradient clipping — it fired on 100% of G1 steps and G1 still failed [FACT]
- early stopping on training val loss — it picked G1's worst checkpoint [FACT]
- "more data" — G1 proved this backwards [FACT]
- a single low LR — untested, and cannot fix a 0.3% instruction share

---

## 7. Training configuration proposal

### 7.1 Core configuration

**[RECOMMENDATION]** Proposed, not run.

| Parameter | Value | Justification |
|---|---|---|
| Architecture | unchanged: 10 layers, 448 d, 7 heads, vocab 4096, ctx 512 | **frozen by project rule** |
| `init_from` | SFT subject checkpoint | warm start, weights only [FACT: supported] |
| `batch_size` | 1 | measured: 2 fits but costs 2,305 MB vs 1,481 MB |
| `grad_accum_steps` | 8 | 4,096 tokens/step [FACT: v3 config] |
| `max_steps` | **1,500** | 6.14M tokens; **~3.5 h at 214 tok/s sustained** — see §4.4 on data scarcity |
| `lr` | **3e-4** | half of G1's; hypothesis-driven |
| `min_lr` | 3e-5 | 10% cosine floor |
| `warmup_steps` | 150 | 5% of run |
| `schedule` | cosine | existing implementation |
| `weight_decay` | 0.01 | matches v3 and G1 |
| `grad_clip` | 1.0 | matches; **known to fire constantly** |
| `beta1`, `beta2` | 0.9, 0.95 | matches G1 |
| `seed` | fixed per arm, documented | comparability |
| `eval_interval` | **250 steps** | ~18 min; regression caught in the first hour |
| `checkpoint_interval` | 500 steps | ~30 min; with `backup pack` immediately after |

### 7.2 Compute reality check

**[FACT]** G1 ran 214 tok/s sustained; the isolated microbenchmark said 557. Do
not use the microbenchmark number for planning — it overstated by 1.9×.

| Run | Tokens | Estimated wall clock |
|---|---|---|
| SFT subject, 2,000 steps @ b8×ctx512 | 8.2M | **~10.6 h** |
| Balanced M2, **1,500** steps × 4,096 | 6.14M | **~3.5 h** |
| (previously proposed 3,000 steps) | 12.3M | ~6.9 h — **rejected, 8.8 SFT epochs** |
| + evaluation sweep (514 tasks × ~120 tok) | 0.06M | +0.1 h, negligible |

**[FACT]** The SFT stage is the expensive part, not the balanced run. That is
because `tune_v3` uses batch 8 × ctx 512 and the 512-wide model forward is the
dominant cost.

### 7.3 Run-start assertions

**[RECOMMENDATION]** The run must refuse to start unless all of these pass:

```
[ ] realised composition measured and within ±1pp of the requested mixture
[ ] instruction-bearing share >= 20%
[ ] tokenizer sha256 == b650def3... (never retrain)
[ ] SFT-val and 3a/3a1 baseline evaluated on the starting checkpoint
[ ] checkpoint backed up to external storage BEFORE training starts
[ ] seed, config sha256, corpus sha256 recorded
[ ] eval suites present and their sha256 recorded
```

**[FACT]** `prepare_dataset` will **retrain a tokenizer** if `tokenizer_path` is
missing and no cache exists. With vocab 4096 frozen by rule, that would silently
change the entire task. The assertion above is not bureaucratic.

---

## 8. Controlled experiment design

### 8.1 Controls held fixed

**[RECOMMENDATION]** Every arm shares:

- identical `init_from` checkpoint, whose sha256 is recorded
- identical tokenizer (`b650def3…`, never retrained)
- identical architecture (frozen)
- identical decoding at evaluation (temperature 0, top_k 1, seed 20261127) [FACT: already fixed in the runner]
- identical evaluation corpora (3a 454 + 3a1 60), digests recorded
- identical eval schedule (every 250 steps)
- identical token budget (12.3M), so differences are composition, not volume

### 8.2 The experiment matrix

**[RECOMMENDATION]** Ordered by information per hour. E0 is a prerequisite.

| ID | Question | Design | Arms | Est. cost |
|---|---|---|---|---|
| **E0** | Does the harness work end to end? | tiny 2-layer model, 50 steps, full pipeline incl. backup | 1 | **~5 min** |
| **E1** | **What instruction share prevents collapse?** | 1,500 steps, vary instruction share, everything else fixed | 10% / 20% / 30% | 3 × 3.5 h |
| **E2** | Does replay beat proportion alone? | 30% instruction share, 0% vs 15% explicit SFT replay | 2 | 2 × 3.5 h |
| **E3** | Does replay overfit? | E2 replay arm, measured with a **held-out** instruction set | reuses E2 | ~0 |
| **E4** | Is a curriculum better than a flat mix? | flat M2 vs S1→S2→S3 (S1 only, data permitting) | 2 | 2 × 3.5 h |
| **E5** | Is G1 instability LR or corpus? | M2 at 3e-4 vs 6e-4, tracking grad-norm | reuses E1 arm + 1 | 1 × 3.5 h |
| **E6** | Does npm help at all? | M2 at 20% npm vs 0% npm | reuses E1 arm + 1 | 1 × 3.5 h |

**Total: 10 runs ≈ 35 h of training ≈ 1.5 days of wall clock**, plus the SFT
subject. That is a real budget and should be approved as such. (The earlier
3,000-step proposal was ~69 h; §4.4 is the reason it was halved.)

**[RECOMMENDATION] R12 — run a 1,000-step "canary" arm of the chosen mix first
(2.3 h).** If the forgetting gate or the stopping rules fire by step 1,000, a
3.5 h run is wasted; if nothing fires, continue to 1,500. This is cheaper than
discovering the failure mode at full length, which is precisely what G1 did.

### 8.3 Decision rule, fixed in advance

**[RECOMMENDATION]** Declare the winner by this rule **before** seeing results,
to prevent post-hoc rationalisation:

```
A run "passes" the forgetting gate if:
    SFT-val      <= 1.05 x baseline        (no format collapse)
    3a1 functional >= 90% of baseline      (behaviour retained)
    3a overall     >= 90% of baseline      (454-task retention)

Among runs that pass the gate, the winner is the one with:
    highest (3a1 functional pass rate)
    tie-broken by highest (3a pass rate)
    tie-broken by lower SFT-val
```

**[RECOMMENDATION] R5 — a run that improves 3a1 but fails the 3a gate is
rejected, not "noted as a trade-off".** This is the project's existing
Phase-3 reject rule, made concrete and numeric.

### 8.4 Seeds and variance

**[FACT]** One seed per arm cannot separate a real effect from run-to-run noise.
The repository has no measured seed variance for this model, so **the width of
the noise floor is unknown**.

**[RECOMMENDATION]** Two options, and I recommend the cheaper one:

- **Cheap (recommended):** one seed per arm for E1, then **re-run the winning
  arm and the runner-up with 2 further seeds** to estimate variance on the
  decision that actually matters. Cost: +2 runs.
- **Rigorous:** 3 seeds per arm everywhere. Cost: 3 × the matrix, which I do not
  recommend spending before we know the effect exists.

**[RECOMMENDATION] R6 — every reported comparison includes Wilson intervals.**
With 50 tasks per category, a 2-task difference is noise. The Phase 3A.1
infrastructure already computes these; it must be used for decisions, not
decoration.

### 8.5 Stopping rules

**[RECOMMENDATION]** Stop a run immediately if:

```
[ ] any loss is NaN or Inf                     (trainer already halts) [FACT]
[ ] SFT-val exceeds 1.5 x baseline at any eval  (format is collapsing)
[ ] 3a1 functional drops to 0 at any eval       (behaviour is gone)
[ ] grad_norm median exceeds 20 for 3 consecutive evals
```

The second and third are the ones G1 lacked, and each would have fired by step
500 of G1. **[FACT]** G1's SFT-val at its best step was 1.38× the v3 baseline
(7.8717 / 5.7228), so the 1.5× threshold would have caught it one checkpoint later.

---

## 9. Evaluation and checkpoint safety

### 9.1 Evaluation procedure

**[FACT]** Both suites exist and are frozen:

| Suite | Tasks | Digest | Dimensions |
|---|---|---|---|
| 3a | 454 | `629d036f…` | syntax, semantic, functional, instruction |
| 3a1 | 60 | `ed7d6724…` | syntax, functional, + composition flag |
| Combined | 514 | — | all five |

**[FACT]** Evaluating 514 tasks costs ~60k generated tokens ≈ **0.08 h** at
measured throughput. It is cheap enough to run every 250 steps; there is no
performance excuse for evaluating only at the end.

**[RECOMMENDATION] R7 — evaluate at every 250-step checkpoint, both suites,
both dimensions, and record to `reports/neural/index.jsonl` without ever
overwriting an entry.**

### 9.2 The SFT-val detector

**[FACT]** v3's SFT-format val loss is 5.7228, from a checkpoint that no longer
exists. **This number cannot be re-measured.**

**[RECOMMENDATION]** Therefore:

- For a **warm-started** run, the baseline is the *starting checkpoint's own*
  SFT-val, measured at step 0. Comparison is live and exact.
- For comparison against v3's 5.7228, the report must state plainly that the
  reference is a **historical constant from a destroyed artifact**, and that
  matching it does not prove parity with v3.

This distinction matters and will be easy to lose in a summary table.

### 9.3 Regression detection by category

**[RECOMMENDATION]** Per-category gates, not just an overall number:

| Category | 3a tasks | 3a1 tasks | Gate |
|---|---|---|---|
| language | 53 | 0 | ≥90% of baseline |
| instruction | 50 | 0 | ≥90% of baseline |
| python | 51 | 18 | ≥90% |
| html_css | 50 | 11 | ≥90% |
| javascript | 50 | 16 | ≥90% |
| threejs | 50 | 0 | ≥90% |
| reasoning | 50 | 0 | ≥90% |
| debugging | 50 | 0 | ≥90% |
| composition | 50 | 15 | ≥90% |

**[RECOMMENDATION] R8 — the project's existing reject rule is enforced here:
a checkpoint where coding improves while language/instruction falls below 90%
of baseline is rejected outright, regardless of its overall score.**

### 9.4 Checkpoint safety

**[FACT]** `boxz/training/backup.py` is proven: 104,866,686 B → 96,985,617 B
(92.5%), 3 shards ≤33.5 MB, verify/unpack byte-identical, corruption and missing
shards detected (8 tests).

**[FACT]** `model.npz` exceeds GitHub's 100 MiB file limit by 9,086 bytes, so raw
checkpoints can never be committed; sharded backups can.

**[RECOMMENDATION]** The procedure for every checkpoint:

```
1. trainer saves atomically                          (already true) [FACT]
2. python -m boxz.training.backup pack <ckpt> --out backups/<run>/<step> \
        --copy-to <external path outside the repo>
3. backup verify                                     (sha256 per shard + manifest)
4. record config sha256, corpus sha256, eval sha256 in backups/<run>/manifest
5. register in checkpoints/registry.json             (existing mechanism)
6. push shards if <= 100 MB total, else external only
```

**[RECOMMENDATION] R9 — the external copy is taken before training proceeds,
not after.** The environment wipe already destroyed one set of weights
permanently; a backup taken after a wipe protects nothing.

**[FACT]** What an external copy can and cannot be: it survives *this sandbox*
being reset. It does not survive loss of the user's own storage. The documented
external procedure must name a location the user controls, and the report must
state that no such copy exists today because there is nothing to copy.

---

## 10. Risks and unresolved questions

### 10.1 Risks, ranked

| # | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R1 | **Mixture realised ≠ mixture requested** (the 3.08% trap) | High if unasserted | Critical | §7.3 assertion; materialise docs; measure |
| R2 | **Checkpoint selected by training loss again** | Medium | Critical | M2 gate; loss is a veto only |
| R3 | **No training data exists for reasoning/debugging/composition** | Certain | High | scope S1 only; flag S2/S3 blocked |
| R4 | **Replay overfits the 210k SFT set** | Medium | High | E3 with held-out instruction guard |
| R5 | **Seed noise larger than the effect** | Medium | High | Wilson intervals; seed re-runs on finalists |
| R6 | **26M params cannot hold all 10 domains** | Unknown | High | the gate will show it; capacity is not improvable (frozen) |
| R7 | **SFT subject run costs 10.6 h before any science** | Certain | Medium | E0 first; accept the cost or reduce steps |
| R8 | **Evaluation leaks into training data** | Low today | High | datasets frozen; re-audit if any new corpus is built |
| R9 | **External backup never actually taken** | Medium | Critical | R9 above; verify the copy exists, not just the command |
| R10 | **Only 1.6M usable tokens for a 26M model** (0.31% of compute-optimal) | **Certain** | High | shorter runs, more epochs; **cannot be fixed by training longer** |
| R11 | **Overfitting the 210k SFT set via replay** | High at 3,000 steps, moderate at 1,500 | High | R10 shortening; E3 held-out guard |

### 10.2 Unresolved questions I cannot answer from this repository

1. **What is the run-to-run variance of this model at 3,000 steps?** Unknown.
   Without it, E1's three arms may be indistinguishable.
2. **Is 20% the right floor?** It sits between a measured success (100%) and a
   measured failure (0.3%) with nothing in between. E1 exists to bound it.
3. **Did G1 fail from instruction starvation alone, or also from the
   contiguous-concatenation batching?** Both mechanisms are present and
   confounded. E1 with doc-level batching would help separate them.
4. **Can this model compose projects at all at 512 context?** A "project" in the
   3a1 composition set is a page plus a script; whether 512 tokens is enough to
   express and learn one is unestablished.
5. **Is the SFT set (210k tokens) enough to define instruction following?** v3
   retained 0.2765 from it, but 0.2765 is low in absolute terms.
6. **What does "balanced" mean when CSS is 3.3% and Three.js is 0%?** The honest
   answer is that the corpus cannot support the stated curriculum yet.

### 10.3 What this design deliberately does not do

- It does not propose new architectures or parameter counts (frozen).
- It does not propose retraining the tokenizer (frozen).
- It does not propose more tokens as a solution (G1 disproved it).
- It does not claim any model will improve.
- It does not write training data; it states clearly what is missing.

---

## 11. Summary of measured facts vs hypotheses

**Measured [FACT]:** G1 lost 79% of next-token accuracy at 0.3% instruction
share · checkpoint selection picked G1's worst checkpoint · `dataset: [a,b]` is
pure concatenation and yields 3.08%/96.92% · the trainer's accumulation, clipping,
atomic saves and RNG resume are correct · 214 tok/s sustained, 1.9× below the
microbenchmark · Corpus B is 26.3% instruction, 42.7% Python, 3.3% CSS · the 454
and 60-task suites are frozen with digests · 514 tasks evaluate in ~0.08 h ·
tokenizer is seed-independent at `b650def3…`.

**Hypothesis [HYPOTHESIS]:** 20-30% instruction share suffices · replay prevents
re-learning collapse · a curriculum beats a flat mix · 3e-4 is more stable than
6e-4 · doc-level batching improves instruction learning per token · a 2,000-step
SFT subject lands near 5.7-6.5 SFT-val.

**Recommendation [RECOMMENDATION]:** warm-start + document-level balanced
mixture + ≥20% instruction floor + replay + multi-metric gate + 250-step
evaluation + sharded external backup, tested through E0→E6 with a pre-registered
decision rule.

---

## 12. Proposed implementation steps, pending approval

Ordered so that the cheapest check comes first and no long run starts without an
external backup.

| # | Step | Cost | Blocking? |
|---|---|---|---|
| 1 | Build a document-level mixture builder with realised-proportion assertion | code only | no |
| 2 | Add run-start assertions (§7.3) to the trainer entry point | code only | no |
| 3 | Add the multi-metric checkpoint gate (§6.2) | code only | no |
| 4 | Run **E0**: 5-minute end-to-end smoke incl. backup + verify + restore | 5 min | yes |
| 5 | Build the SFT subject, back it up externally, evaluate baseline | 10.6 h | yes |
| 6 | Run the 1,000-step **canary** of M2 | 2.3 h | yes |
| 7 | Run **E1** (10% / 20% / 30% instruction share) | 10.5 h | yes |
| 8 | Analyse E1 with Wilson intervals; pick the instruction floor | analysis | — |
| 9 | Run **E2/E3** (replay on/off, overfit guard) | 7.0 h | — |
| 10 | Only then consider E4/E5/E6 and the S2/S3 curriculum | 14.0 h | — |

**Nothing above starts without your explicit approval of the specific step.**

---

## 13. The three things I would want you to take away

1. **The 3.08% trap.** A mixture that looks balanced in a config file is not
   balanced. This is the most likely way to repeat G1 while believing we fixed
   it, and it is one measured line of code away from being prevented.

2. **G1 selected its own worst checkpoint.** The loss curve's minimum was the
   forgetting maximum. Any run that picks "best" by training loss will do this
   again, and no amount of data balancing fixes a selection rule.

3. **There is 0.31% of the data a model this size would want.** 1.6M usable
   tokens against a 26.2M-parameter model. Training longer does not fix this — it
   just replays the same small corpus more times. Every result must be read as
   "given 1.6M tokens", not as "Boxz's capacity".

4. **The curriculum you asked for cannot be built yet.** Reasonable, Three.js,
   debugging and composition training data do not exist in this repository.
   S1 is runnable; S2 and S3 are blocked on data creation, and I would rather
   say so now than produce a "balanced curriculum" from five domains and call
   it ten.
