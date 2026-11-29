# Phase 3A — Evaluation Suite Report

**Status:** complete and awaiting approval. **No model was trained, no
checkpoint was reconstructed, and no historical report or dataset was modified
or deleted.**

- Suite version: `3a.1`
- Tasks: **454** across 9 categories (target: ≥50 each)
- Tests added: 29 (all pass; full repo suite 478 passed / 1 pre-existing
  failure / 22 skipped)
- Machine-readable manifest: `reports/SUITE3A_MANIFEST.json`

---

## 1. Why this suite exists

The previous benchmark had **nine probes**. Two checkpoints scored 1/9 and 0/9
on it. A nine-question test cannot distinguish a model that has improved from a
model that got lucky, and it cannot tell you *where* a model is weak. This suite
replaces it for all future comparisons while leaving the original nine probes
byte-for-byte untouched, so the historical numbers stay comparable to
themselves.

## 2. Categories and counts

| Category | Held-out examples |
|---|---|
| General language understanding | 53 |
| Conversation and instruction following | 50 |
| Python coding | 51 |
| HTML and CSS | 50 |
| JavaScript | 50 |
| Three.js | 50 |
| Code reasoning | 50 |
| Debugging | 50 |
| Multi-step project composition | 50 |
| **Total** | **454** |

Every category meets the ≥50 target. 255 of 454 tasks carry more than one
grader, and **all 454 graders must pass** for a task to score a point.

## 3. How a task is graded

Twelve grader kinds, all deterministic functions of the generated text:

| Kind | Count | What it checks |
|---|---|---|
| `code_block` | 248 | a fenced block of the right language exists and passes the project's syntax validator |
| `code_contains` | 254 | the required construct appears **inside** the fenced block |
| `contains_any` | 145 | at least one accepted phrase is present |
| `contains` | 67 | a required phrase is present |
| `executes` | 7 | the snippet runs in a sandbox and prints the expected text |
| `word_count_max` / `line_count` / `comma_count` / `regex` / others | 21 | instruction-following constraints |

### The fix that mattered most

The first draft graded 228 coding tasks on `code_block` alone. The deterministic
template baseline — a six-rule `if/else` responder that is *not a model* —
scored **33.3%** on that draft, and 100% on JavaScript and Three.js, because
`let a = 1` is syntactically valid whether or not it answers the question.

After adding `code_contains` requirements that inspect the *inside of the code
block* (so prose that merely mentions `console.log` earns nothing), the same
template baseline scores **4.0% overall** — 0/53 language, 0/51 Python, 2/50
JavaScript, 1/50 Three.js. That 4% is the honest floor: a model must beat it by
actually producing the requested construct.

## 4. Train/eval leakage audit

Every one of the 454 prompts was checked against every available training
source:

- `data/processed/v3/v3_train.jsonl` (805,538 chars of SFT text)
- `data/processed/v3/v3_val.jsonl`
- `data/processed/v3/pretrain_sft_clean.txt` (1,091,713)
- `data/processed/v3/pretrain_rebuild.txt` (34,328,369)
- `data/processed/p2b/p2b_train.txt` (3,417,580)
- `data/processed/p2b/p2b_corpus.txt` (3,832,312)

**Method:** normalised exact substring matching (lowercase, punctuation
stripped, whitespace collapsed) plus **near-duplicate** detection by 5-gram and
8-gram shingle containment, with 0.50 as the flag threshold.

**Result of the first pass: 3 exact leaks and 9 near-duplicates.**

| Task | Finding |
|---|---|
| `lang_def_css` | exact: `"What is CSS?"` is a training question |
| `lang_def_array` | exact: `"What is an array?"` is a training question |
| `lang_def_variable` | exact: `"What is a variable?"` is a training question |
| `dbg_var_leak` | near-dup 0.67: near-identical to a trained `var`-in-loop bug |
| `dbg_array_length` | near-dup 0.57: near-identical to a trained `<= arr.length` bug |
| `cr_explain_loop` | near-dup 0.60: the exact `for (let i = 0; i < 3; i++)` snippet is in training |
| `cr_explain_eq` | near-dup 0.50: `==` vs `===` appears as a P2B keyword row |
| `js_function` | near-dup 0.50: same wording as a training prompt |
| `lang_x_opposite_hot` / `_up` | near-dup 0.50: same wording as training prompts |
| `cr_x_length` | near-dup 0.50: same wording as a trained rope-length question |
| `cr_x_event_loop` | near-dup 0.50: phrase appears in P2B keyword clusters |

**All 12 prompts were rewritten** and the audit re-run clean: 0 exact matches,
0 near-duplicates at the 0.50 threshold. The rewritten debug tasks are now
genuinely held out — for example `var`-in-loop is tested via a described
callback symptom instead of the trained snippet.

The full audit runs as a test (`test_no_prompt_appears_verbatim_in_training_data`,
`test_no_prompt_is_a_near_duplicate_of_training_data`) in about 10 seconds, so a
future addition that leaks will fail CI rather than quietly inflate a score.

## 5. Determinism

- Fixed prompt construction through the trained chat template
  (`Conversation.render_prompt`).
- Decoding pinned for every task: `temperature=0.0`, `top_k=1`, `top_p=1.0`,
  `repetition_penalty=1.0`, `seed=20261127`, fixed per-task token budget.
- Scoring is a pure function of the output string; no timestamps, no
  randomness, no network.
- The report records `model_sha256`, `config_sha256`, `tokenizer_sha256`,
  `suite_sha256` (hash of `tasks.py` + `scoring.py`), `suite_version`, the full
  decoding block, and the Python/platform versions.

## 6. Neural results kept separate from engines

`boxz.chat.engine.ChatEngine.reply()` substitutes a **math-engine** answer for
arithmetic questions and a **coding-engine** answer for some code requests.
Reporting those as model output would be dishonest, so the runner **does not use
`ChatEngine` at all**: it calls `generate_ids` on the prompt directly and grades
only what the model sampled.

Non-neural numbers are recorded under their own `kind` and can never be confused
with model evidence:

| `kind` | Meaning | Baseline score |
|---|---|---|
| `neural` | the model's own tokens | — (no weights exist to run) |
| `template` | a fixed if/else responder | **18/454 = 4.0%** |
| engines | math/coding engine replies | not run; excluded by design |

Every template report carries an explicit warning string saying it must never be
presented as model capability.

## 7. Safe execution grading

The `executes` grader runs untrusted generated code under these constraints:

- fresh `tempfile.mkdtemp` working directory, removed afterwards
- hard **10-second** timeout; a hang is a failure, not a stall
- environment rebuilt from scratch (`PATH`, `HOME`, `TMPDIR`, `LANG` only) —
  caller variables are not inherited (proven by a test that sets a secret and
  asserts it is invisible)
- stdin connected to `DEVNULL`; no network is configured for the process
- Python runs as `-I -S` (isolated, no site packages); Node with
  `--max-old-space-size=256`
- used by only **7 tasks** with short, self-contained expected output

## 8. Regression tests (29 new, all passing)

| Group | What it protects |
|---|---|
| Structure (7) | 9 categories, ≥50 each, unique ids, distinct prompts, complete schema, every coding task requires a construct |
| Reachability (5) | every grader kind used is implemented; an unknown kind fails closed; every task is satisfiable by some output; blank output scores zero; prose cannot pass a coding task |
| Leakage (2) | exact and near-duplicate audits against all six training sources |
| Determinism (4) | repeated scoring is identical; case handling; all-graders-must-pass; aggregation |
| Execution safety (8) | extraction incl. unterminated fences and aliases; Python execution; crash rejection; timeout; environment isolation; throwaway cwd; graceful skip with no interpreter |
| Runner honesty (2) | refuses to evaluate a missing checkpoint; template baseline is labelled non-neural |

### Bugs the tests caught during development

1. `test_blank_output_scores_zero` — an empty reply passed two
   `word_count_max` tasks. Fixed: a length cap now requires content.
2. `test_every_task_is_achievable` — CSS/HTML stub generation exposed that the
   reachability checker itself was wrong, not the tasks.
3. A `constructs.extend(str)` bug split strings into characters, producing
   `# f\n# o\n# r` instead of `# for `. Fixed and covered.
4. The near-duplicate test originally built Python tuples over 34M characters
   and **timed out at 15 minutes**; replacing it with a vectorised NumPy
   rolling-hash index brought it to ~10 seconds.

## 9. Full repository test run

| | Count |
|---|---|
| total | 501 |
| passed | 478 |
| failed | 1 |
| skipped | 22 |

The single failure is `tests/test_inference.py::test_generate_ids_does_not_leak_stop_token`,
which requires `checkpoints/v3-sft/best`. **No weights exist** — they were
destroyed when the agent environment was reset. This is a missing-artefact
failure, not a code regression, and was failing before this phase began.

## 10. How to run it

```bash
# category counts only
python -m boxz.eval.suite3a.runner --list

# deterministic non-neural floor
python -m boxz.eval.suite3a.runner --baseline-template

# the real thing, once a checkpoint exists again
python -m boxz.eval.suite3a.runner \
    --model checkpoints/<run>/best --config configs/boxz-26m.json \
    --out reports/suite3a

# subset while iterating
python -m boxz.eval.suite3a.runner --model ... --category python --limit 5
```

Reports are written to `reports/suite3a/` as
`suite3a_<kind>_<UTC timestamp>.json` and contain per-task outputs, per-grader
verdicts, per-category rates and the full provenance block.

## 11. What this suite does **not** prove

- **No neural number exists.** There are no weights to evaluate, so the suite
  currently demonstrates only that the harness works and that the non-neural
  floor is 4.0%. It says nothing about model capability.
- **No improvement claim is made or implied.** The historical baselines (v3
  1/9 probes at 0.2765; G1 0/9 at 0.0570) are on the old nine-probe scale and
  are **not** comparable to these 454 tasks. They have not been rewritten.
- **`code_contains` is a substring test, not a semantic proof.** It proves the
  model emitted the right construct somewhere in a valid block; it does not
  prove the code is correct. Only the 7 `executes` tasks check behaviour.
- **Composition tasks are graded on structure, not on running.** A "spinning
  cube" is checked for `Scene`, `BoxGeometry` and an animation loop, not
  rendered. Rendering would need a browser and would not be deterministic.
- **The suite is 454 tasks written by one author.** It has no inter-annotator
  agreement study; its defence is that every task is mechanically checkable and
  every one is proven reachable.

## 12. Decision requested

The evaluation system is ready. It cannot produce a model score until a
checkpoint exists again.

The previously reported plan — short 2,000-step v3′ subject, immediate
`backup pack`, then a three-arm mixture pilot (Corpus A 3.2% instruction /
Corpus B 26.7% / 50:50) — remains **unauthorised and not started**.

Awaiting approval before any training begins.
