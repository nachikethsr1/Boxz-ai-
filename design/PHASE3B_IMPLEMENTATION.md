# Phase 3B Implementation — Steps 1–3

**Status: implemented, tested, NOT executed.** No training, no checkpoint rebuild,
no E0, no SFT subject run, no canary, no E1, no dataset or tokenizer regeneration.
No model improvement is claimed: there are still no weights.

Design: `design/PHASE3B_LEARNING_DESIGN.md` (commit `4151c82`).

---

## What was built

| Step | Module | Purpose |
|---|---|---|
| 1 | `boxz/training/mixture/builder.py` | document-level mixture with realised-token-proportion assertions; fails closed |
| 1 | `boxz/training/mixture/sampler.py` | batch-level sampling verification on packed streams |
| 2 | `boxz/training/preflight.py` | run-start assertions incl. strict tokenizer SHA-256 |
| 3 | `boxz/training/gate.py` | multi-metric checkpoint selection; loss may veto, never select |

Tests: `tests/test_phase3b_implementation.py` — **85 tests**, all passing.

---

## Step 1 — mixture builder

### Realised proportions on the real M2 mixture

Built from the actual corpora into `data/processed/phase3b/m2_mixture.txt`
(gitignored, 53.5 MB, 102,825 documents, 19,677,081 tokens):

| stratum | requested | realised | delta | tokens | epochs |
|---|---|---|---|---|---|
| sft_replay | 15.00% | 14.99% | −0.01 | 2,949,151 | 12.37 |
| p2b_instruction | 12.00% | 11.99% | −0.01 | 2,359,350 | 9.53 |
| python | 20.00% | 20.00% | −0.00 | 3,934,468 | 11.26 |
| javascript | 12.00% | 12.01% | +0.01 | 2,363,763 | 7.18 |
| html | 9.00% | 9.02% | +0.02 | 1,774,772 | 17.77 |
| css | 4.00% | 4.01% | +0.01 | 788,815 | 43.22 |
| text | 8.00% | 8.00% | +0.00 | 1,574,592 | 4.47 |
| npm | 20.00% | 19.98% | −0.02 | 3,932,170 | 6.73 |

Instruction-bearing realised **26.98%** against a 27% request. Every stratum is
within **0.02 pp** of its request. Build time 5.8 s.

### Three findings that correct the design

**(1) Character proportions are not token proportions.** Design §3 quotes P2B by
characters. The model trains on tokens, and the two disagree materially because
code packs about twice as many characters per token as prose:

| reading | instruction | python | javascript | text | html | css |
|---|---|---|---|---|---|---|
| characters (design §3) | 26.32% | 23.07% | 22.68% | 19.23% | 7.48% | 1.21% |
| tokens, body only | 16.23% | 25.44% | 24.11% | 25.61% | 7.28% | 1.33% |
| tokens, with `<|doc|>`/`<|end|>` markers | 17.75% | 25.00% | 23.68% | 25.10% | 7.16% | 1.31% |

So a character-balanced corpus under-weights instruction by 10.1 pp and
over-weights prose by 6.4 pp. The builder counts tokens only.

**(2) The marker charge is flat and regressive.** `<|doc|>` is *not* a reserved
token — it encodes to 6 ordinary tokens — while `<|end|>` is reserved (id 7), so
framing costs a constant **7 tokens per document**. Instruction documents average
60 tokens, so 7 tokens is 11.7% of each; a 1,711-token python document pays
0.41%. This is why the instruction share reads 16.23% body-only and 17.75% with
markers. It is measured, not assumed.

**(3) P2B documents carry an exact kind label.** All 4,218 bodies begin with one
of `instruction`/`python`/`javascript`/`text`/`html`/`css` (3719/203/144/77/66/9),
with **zero** unlabelled. Strata are separated by that label, not by guessing
from content. npm splits into **5,472** files on its `// <path>` headers, not on
document markers (it has none).

### Batch sampling — the defect this step exists to catch

File-level proportions are not what the model sees. Sampling the real mixture and
measuring the **tokens inside actual 512-token windows** exposes a failure the
manifest cannot: **100% of `sft_replay` and 100% of `p2b_instruction` documents
are shorter than one window** (instruction averages 60 tokens). Drawing whole
documents into 512-token slots pads each one to the slot:

```
requested instruction   12.0%
realised if unpacked     1.57%   = 0.12*(60/512) / (0.12*(60/512) + 0.88*1.0)
```

A 10.4 pp collapse, with the selection still exact to 0.01 pp. **Packing**
documents into one stream and drawing windows from it fixes this, measured over
8,000 real windows (4.096M tokens):

| stratum | requested | sampled | delta |
|---|---|---|---|
| sft_replay | 15.00% | 14.98% | −0.02 |
| p2b_instruction | 12.00% | 11.92% | −0.08 |
| python | 20.00% | 19.96% | −0.04 |
| javascript | 12.00% | 12.09% | +0.09 |
| html | 9.00% | 8.89% | −0.11 |
| css | 4.00% | 4.19% | +0.19 |
| text | 8.00% | 7.74% | −0.26 |
| npm | 20.00% | 20.23% | +0.23 |

Worst deviation **0.26 pp**, inside the 1.0 pp tolerance.

**Packing alone is not sufficient.** Packing a *clustered* stream reproduces the
G1 mechanism exactly — windows then sample the geometry of the cluster rather
than the quota. Order must be shuffled, which it is, by the spec seed so runs
reproduce.

### Sampling noise floor, measured

A single batch says almost nothing. Measured deviation against a 20% target:

| sequences | realised | 95% binomial |
|---|---|---|
| 80 | 0.2625 | 8.8 pp |
| 400 | 0.2400 | 3.9 pp |
| 800 | 0.2288 | 2.8 pp |
| 4,000 | 0.2000 | 1.2 pp |
| 16,000 | 0.2019 | 0.6 pp |

`verify_batch_sampling` therefore **raises** below 4,000 sequences at a 1 pp
tolerance instead of returning a report that looks precise and is not.

---

## Step 2 — run-start assertions

`boxz/training/preflight.py` collects every failure and reports them together.

| check | guards against |
|---|---|
| tokenizer SHA-256 | `prepare_dataset` **silently retrains** a tokenizer when a path is missing — changing every token id, checkpoint and benchmark |
| tokenizer specials | a different tokenizer with the same vocab size would pass a size check; ids 0–7 are pinned |
| architecture | 26,208,000 params, vocab 4096, ctx 512 all frozen |
| mixture manifest | realised proportions within tolerance, instruction floor, and file hash matching the manifest |
| suite digests | 3a `629d036f`, 3a1 `ed7d6724`, 514 tasks |
| external backup | a copy must exist **outside the repository**, because the sandbox wipe already destroyed one set of weights |

The tokenizer check **never repairs or rebuilds** — missing and mismatched are
distinguished and both stop the run. Verified against the real tokenizer
(`b650def303cdfeef…`): passes; a one-byte change is detected; a missing file
produces an explicit refusal and writes nothing.

Integrity is checked **before** content policy: a file that is not the file the
manifest describes is a more fundamental failure than a dilute mixture.

---

## Step 3 — checkpoint selection

**Loss may veto; loss may never select.** That is the measured lesson of G1.

Replaying the real historical numbers through the gate:

```
G1 vs v3  ->  REJECTED
  instruction: probes 1/9 -> 0/9 (drop 1 > allowed 0)
  language:    next-token 0.2765 -> 0.0570 (drop 22.0 pp > allowed 5.0 pp)
  coding:      suite 11.1% -> 2.0% (drop 9.1 pp > allowed 3.0 pp)
  coding:      3 categories regressed beyond 3.0 pp (allowed 2): css, html, python
  loss veto:   SFT-val 5.7228 -> 7.8717 (+37.5% > allowed 15%)
```

Five independent grounds. The gate would have refused G1 before it was ever
registered as the "best" checkpoint. Replaying only the *shape* — loss improves
to 2.5369 while everything else collapses — is also rejected.

Families are kept separate and **no family's gain offsets another's loss**: a
candidate that improves next-token accuracy 0.2765 → 0.50 *and* the suite
11.1% → 30% is still refused when probes fall 1 → 0.

### Thresholds are tolerances, not targets

| threshold | default | rationale |
|---|---|---|
| probe_passes_drop | 0 | one probe is 11.1 pp of 9 items; there is no noise budget at n=9 |
| next_token_drop_pp | 5.0 | four historical v3 runs measured 0.2765 exactly; 5 pp is well outside observed variance |
| suite_pass_rate_drop_pp | 3.0 | smallest suite category holds ~3 tasks, so 1 task is 33 pp |
| category_fail_regression | 2 | a thin category cannot veto a run alone |
| loss_veto_pp | 15.0 | veto only — a fall in loss never selects anything |

**No claim is made that the 90% gates from the Phase 3A design are achievable.**
The best measured next-token accuracy in this repository is 0.2765 and the best
probe result is 1/9. Those thresholds are regression tolerances on a project
that has never passed a 90% gate.

### The missing v3 checkpoint

`checkpoints/` holds G1 registry metadata and **no v3 weights**. Historical
*scores* survive in `reports/neural/index.jsonl`, but a score without weights
cannot be re-measured. `evaluate_candidate(..., baseline=None)` therefore returns
**UNVERIFIABLE**, not a pass and not a guess:

> baseline checkpoint 'v3-sft' is absent from checkpoints/; the original v3
> weights were lost with the environment reset … this run may be **REPORTED but
> not SELECTED**.

---

## A finding that changes the run schedule

The design's own mixture is **infeasible as written**, and the builder measured
it rather than assumed it.

Available tokens per stratum (measured, marked tokens):

| stratum | available | M2 share | epochs at 19.66M |
|---|---|---|---|
| sft_replay | 238,450 | 15% | 12.37 |
| p2b_instruction | 247,545 | 12% | 9.53 |
| python | 349,389 | 20% | 11.25 |
| javascript | 329,169 | 12% | 7.17 |
| html | 99,858 | 9% | 17.72 |
| **css** | **18,250** | **4%** | **43.09** |
| text | 352,415 | 8% | 4.46 |
| npm (capped 30%) | 13,909,351 | 20% | 0.28 |

A stratum holding `a` tokens at share `s` caps total tokens at `a × epochs / s`.
The smallest stratum sets the ceiling:

| epoch cap | max total | hours @ 214 tok/s |
|---|---|---|
| 2 | 912,500 | 1.18 |
| 3 | 1,368,750 | 1.78 |
| 5 | 2,281,250 | 2.96 |
| 10 | 4,562,500 | 5.92 |
| 43 | 19,618,750 | 25.47 |

So the design's 19,660,800-token run needs **43 epochs on CSS, 17.7 on html and
12.4 on SFT replay** — six of eight strata past five epochs, which is
memorisation territory — for 25.5 hours. At a defensible 3-epoch cap the whole
run is **1.37M tokens (1.78 h)**.

CSS is the lever because it is 1.21% of characters but only 18,250 tokens:

| css share | 3-epoch cap | hours |
|---|---|---|
| 4.0% (design) | 1,368,750 | 1.78 |
| 3.0% | 1,825,000 | 2.37 |
| 2.0% | 2,737,500 | 3.55 |
| 1.5% | 3,328,600 | 4.32 (html then binds) |

**This is reported, not resolved.** Choosing between a short honest run, a
lower CSS weight, or more CSS data is a design decision requiring approval, and
it changes the E1 comparison the design specifies.

---

## Limitations

1. **Nothing was trained.** No claim about model behaviour, and no evidence that
   any threshold is attainable.
2. **The v3 baseline cannot be re-measured.** Weight-independent historical
   scores exist; weights do not. All step-3 comparisons are *structural* against
   recorded numbers, not fresh measurements.
3. **Probe and suite metrics in the gate replay are the recorded historical
   values**, used verbatim. They validate the decision logic, not the model.
4. **`0.2765` next-token accuracy and `1/9` probes are not re-derivable** without
   weights — they are treated as fixed historical constants.
5. **The mixture file is gitignored** (53.5 MB). It is rebuildable in 5.8 s from
   the spec in the manifest; the manifest itself is reproducible from the spec.
6. **Sampling noise dominates below ~4,000 sequences**, documented and enforced.
7. **CSS coverage is 9 documents / 18,250 tokens.** Any CSS share above ~2% at a
   reasonable epoch cap is repetition, not coverage.
8. **npm is capped at 30% of available files** (5,472 → shortest 30%), an
   arbitrary cap carried over from the design; it is not measured.

---

## Files

| file | status |
|---|---|
| `boxz/training/mixture/__init__.py` | new |
| `boxz/training/mixture/builder.py` | new |
| `boxz/training/mixture/sampler.py` | new |
| `boxz/training/preflight.py` | new |
| `boxz/training/gate.py` | new |
| `tests/test_phase3b_implementation.py` | new (85 tests) |
| `design/PHASE3B_IMPLEMENTATION.md` | new (this document) |

Untouched: `checkpoints/`, `data/processed/` sources, `reports/`, the 454-task
benchmark, the 9-probe legacy benchmark, `boxz/data/corpus.py`,
`boxz/training/trainer.py`.
