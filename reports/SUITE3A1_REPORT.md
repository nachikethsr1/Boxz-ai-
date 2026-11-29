# Phase 3A.1 — Evaluation-Strengthening Report

**Status:** complete, awaiting approval. **No model was trained, no checkpoint
rebuilt, no dataset modified, no architecture change, and no historical report
overwritten.**

- New corpus: **60 tasks**, all new `x31_` ids, all leakage-audited
- Frozen corpus: **454 tasks, bit-identical** to Phase 3A (digest `629d036f…`)
- Combined: **514 tasks**
- Tests: **571 total, 548 passed, 1 pre-existing failure, 22 skipped**
- Manifest: `reports/SUITE3A1_MANIFEST.json`

---

## 1. The problem this phase fixes

Phase 3A graded 228 coding tasks on `code_block` alone, and after adding
`code_contains` it graded them on "the right construct appears somewhere in a
valid block". The template baseline scored 4.0% on that, which looked like a
respectable floor.

It wasn't a floor for the right reason. This phase added graders that **run the
code**, and the same template baseline — six `if/else` rules, not a model —
scores:

| Corpus | Template baseline | 95% CI |
|---|---|---|
| 3a (construct matching) | 18/454 = 4.0% | [2.5%, 6.2%] |
| **3a1 (behavioural)** | **0/60 = 0.0%** | [0.0%, 6.0%] |

And within 3a1 the breakdown is the point:

| Dimension | Template |
|---|---|
| syntax (`code_block`) | **30/45 = 66.7%** |
| functional (runs correctly) | **0/60 = 0.0%** |

The template writes syntactically valid Python, JavaScript, CSS and HTML two
times out of three. It never once produces code that does the right thing. Any
benchmark that stops at syntax is measuring the first row and calling it
capability.

## 2. Functional execution: 7 → 60 behavioural graders

| Grader | 3a | 3a1 | What it does |
|---|---|---|---|
| `python_behavior` | 0 | **18** | runs the snippet, feeds stdin, compares stdout |
| `js_behavior` | 0 | **16** | runs under Node, compares stdout |
| `dom_behavior` | 0 | **15** | loads page + script in jsdom, clicks, reads the DOM back |
| `css_computed` | 0 | **11** | applies the stylesheet and reads the browser-computed value |
| `executes` | 7 | 0 | unchanged, still present on the 3a corpus |

The task set: arithmetic and I/O in Python, `map`/`filter`/`reduce`/closures in
JavaScript, computed colours and layout properties in CSS, and wired-up pages in
composition.

## 3. Multi-step composition: features must connect

15 tasks ask for several features that have to work **together**, and are graded
by simulating a user:

| Task | What must happen |
|---|---|
| `x31_comp_counter_three` | three clicks → the paragraph reads `3` |
| `x31_comp_input_echo` | type `hello`, click → the paragraph reads `hello` |
| `x31_comp_sum_two_inputs` | set 4 and 9, click → the paragraph reads `13` |
| `x31_comp_two_counters` | click A twice → A shows 2 **and B still shows 0** |
| `x31_comp_add_to_list` | two clicks → exactly 2 `<li>` elements exist |
| `x31_comp_clear_list` | click → 0 `<li>` elements remain |
| `x31_comp_class_toggle` | click → `#box.active` exists |
| `x31_comp_disable_after_click` | click → `#btn[disabled]` exists |
| `x31_comp_form_error` | empty field + click → paragraph reads `required` |
| `x31_comp_modal_open` | click → the modal's computed `display` becomes `block` |
| (+ 5 more) | | |

`x31_comp_two_counters` is the sharpest: a single shared counter variable passes
every "there is a click handler" check and fails this one, because clicking A
would also move B.

## 4. Browser testing: measured, not assumed

I could not add a browser. What was available:

| Option | Verdict |
|---|---|
| Chromium / Firefox binaries | **absent** from the environment |
| Playwright download | CDN **unreachable** (network allowlist) |
| Selenium / pyppeteer | not installed; installing needs your approval |
| **jsdom 31.0.1** | installs from npm in **2.5 s** |

Cost, measured rather than estimated: **275 KB** tarball, **23 MB** installed,
**28** packages, **1,479** files, **7.7 ms** per fresh document, 69 ms to load
and interact with a page.

Verified working by probe, not by assumption: `querySelector`,
`createElement`, `appendChild`, `classList`, `innerHTML`, `addEventListener`,
`.click()`, `preventDefault`, computed styles from a `<style>` sheet,
`localStorage` (with an origin), `setTimeout`.

**Hard limitations, stated because they bound what the suite may claim:**

| Capability | jsdom |
|---|---|
| layout geometry (`getBoundingClientRect`, `offsetWidth`) | **returns 0** — unusable |
| canvas 2D | **not implemented** |
| `fetch` | **absent** |

So the suite may claim *"the click handler updated the DOM"* and *"the computed
colour is red"*. It may **not** claim *"the element is 200 px wide"* or *"the
canvas drew a circle"*. Composition tasks needing canvas are still graded on
their code, not their painted output — and the report says so.

The harness is optional: `npm install --prefix tools/browser_probe`. Without it,
DOM graders report `unavailable` and are excluded from every denominator.

## 5. Score breakdowns

Five dimensions, every grader tagged with exactly one:

| Dimension | Graders | Question |
|---|---|---|
| **syntax** | `code_block` | is it well-formed at all? |
| **semantic** | `code_contains`, `code_regex`, `contains*`, `regex` | is the right construct present? |
| **functional** | `executes`, `python_behavior`, `js_behavior`, `dom_behavior`, `css_computed` | does it behave correctly? |
| **instruction** | `not_contains`, `line_count*`, `word_count_max`, `comma_count`, `contains_count` | did it obey the requested shape? |
| **composition** | the task's overall verdict, on flagged tasks | did separate features work together? |

Measured on the frozen 3a corpus with the template baseline:

```
syntax       161/248    64.9%
semantic      13/467     2.8%
functional     0/7       0.0%
instruction    6/9      66.7%
```

That single table is more useful than the old pass/fail number: the template is
*two-thirds competent at syntax and three percent competent at meaning*.

## 6. Timeouts, crashes, incomplete and invalid output

Every reply is classified **before** it is graded, so a truncation is never
filed as a wrong answer:

| Outcome | Meaning |
|---|---|
| `ok` | gradable output produced |
| `empty` | nothing generated |
| `refused` | apologised instead of answering |
| `budget_exhausted` | hit the token limit mid-answer |
| `no_code_block` | a block was required, none appeared |
| `unterminated_block` | fence opened, never closed |
| `invalid_syntax` | a block was produced and does not parse |
| `error` | generation itself raised |

Resources are bounded: **8 s** per behavioural probe (10 s for `executes`),
**64 KB** output cap, isolated interpreter (`-I -S`), stripped environment, no
inherited stdin, fresh temp directory per run.

A refusal is now correctly identified: `"I'm sorry"` matched but `"I am sorry"`
did not, so **half of all refusals were misfiled** as vague missing blocks. Both
phrasings are covered now, and the fix has a regression test.

## 7. Uncertainty: why 50 tasks cannot support a claim

Every rate carries a 95% Wilson interval. Wilson is used because the textbook
normal approximation reports ±0 at 0% and 100% — exactly where a small model
lives.

| Result | Rate | 95% CI | Width |
|---|---|---|---|
| 9-probe benchmark, 1/9 | 11.1% | [2.0%, 43.5%] | **41.5 pp** |
| 3a1, 0/60 | 0.0% | [0.0%, 6.0%] | 6.0 pp |
| 3a, 18/454 | 4.0% | [2.5%, 6.2%] | 3.7 pp |

The old nine-probe benchmark could not distinguish a model that scores 2% from
one that scores 44%. That is the strongest argument for this phase, and it is
arithmetic rather than opinion.

**No capability claim is made anywhere in this report.** Every number above
describes a deterministic template or a grader, never a model.

## 8. Neural-only scores are structurally protected

Requirement: templates, routers, retrieval and external generators must not
reach a neural score. Enforcement is code, not documentation
(`boxz/eval/suite3a/provenance.py`):

1. **One declared subject per run** — `neural` (the only kind that may be
   reported as model capability) or `template` / `router` / `engine` /
   `retrieval` / `external`, each of which carries a mandatory warning.
2. **`validate_report`** rejects a report if: it is `neural` without a
   `model_sha256`; it is `neural` with maths/coding/router tools enabled; it is
   `neural` while any template/router/retrieval/external step is active; it is a
   non-neural report without an explicit non-neural warning; or its `kind`
   disagrees with its provenance. Applied on every run before a file is written.
3. **The runner's import graph is asserted by test** to exclude
   `boxz.chat.engine`, `boxz.router`, `boxz.coding.system` and `boxz.math`. It
   calls `generate_ids` directly, so `ChatEngine`'s math/coding substitution can
   never be captured as model output.
4. **`assert_neural_subject`** refuses a `ChatEngine` with tool attributes on.

Seven provenance scenarios are tested, including an end-to-end case where a real
template report is relabelled `neural` and must be rejected.

## 9. Leakage audit for the 60 new tasks

All six training sources, exact plus 5-gram/8-gram near-duplicate:

| Check | Result |
|---|---|
| exact normalised matches | **0** |
| near-duplicates ≥ 0.50 containment | **0** |
| tasks audited | **60 / 60** |

Sources: `v3_train.jsonl`, `v3_val.jsonl`, `pretrain_sft_clean.txt`,
`pretrain_rebuild.txt`, `p2b_train.txt`, `p2b_corpus.txt`.

## 10. The 454-task corpus is bit-identical

A digest over every 3a task's id, prompt and graders:

```
at Phase 3A commit bbaa0a5 : 629d036fc5b63661b6ae040c8fc22ccb...
after Phase 3A.1           : 629d036fc5b63661b6ae040c8fc22ccb...
IDENTICAL — 454 → 454 tasks
```

This is now a test (`test_frozen_3a_corpus_digest_is_unchanged`), so any future
edit that would invalidate a historical 3a score fails CI instead of being
discovered later.

## 11. Proof the graders discriminate

The point of every new grader is that it separates working code from plausible
code. Ten adversarial replies were written, each containing the requested
construct in a syntactically valid block, none of them working:

| Task | Adversarial reply | Verdict |
|---|---|---|
| `x31_py_arith` | `print(0)  # 17 * 23` | stdout was `'0\n'` |
| `x31_js_arithmetic` | `console.log('17 * 23')` | stdout was `'17 * 23\n'` |
| `x31_css_color_red` | comment says red, rule says blue | colour was `rgb(0,0,255)` |
| `x31_css_hidden` | `.gone { display: inline; }` | display was `'inline'` |
| `x31_comp_counter` | handler wired to `#nothing` | out stayed `'start'` |
| `x31_comp_add_to_list` | prose saying "append li" | 0 items, wanted 2 |
| ...6 more | | **all rejected** |

**Dead code that passed: NONE.** And the mirror check holds: all **60/60**
hand-written correct answers pass (`tests/golden_3a1.py`).

Four real bugs were caught by writing those golden answers:

1. `css_computed` checked every stylesheet against a hard-coded `.box` page, so
   tasks about `.panel`, `h1`, `.framed` could never pass. Fixed with a scaffold
   derived from the selector.
2. `dom_behavior` ignored its page scaffold entirely — a correct counter scored
   zero. Fixed.
3. A `<script>` executes while the document is still parsing, so it can only see
   markup that *precedes* it; behaviour-only fragments are now appended after
   the scaffold.
4. `x31_comp_toggle_twice` was arithmetically wrong by my own design (two
   clicks of a toggle returns to `off`, not `on`). Fixed.

## 12. Test results

**Full suite, exact:**

| | Count |
|---|---|
| tests | **571** |
| passed | **548** |
| failed | **1** |
| skipped | 22 |

The failure is `tests/test_inference.py::test_generate_ids_does_not_leak_stop_token`,
which needs `checkpoints/v3-sft/best`. **No weights exist** — they were destroyed
when the agent environment was reset. It is a missing-artefact failure that
predates this phase; 501 → 571 tests with no new failures.

New in Phase 3A.1: **70 tests** in `tests/test_eval_suite_3a1.py`.

## 13. Changed files

| File | Change |
|---|---|
| `boxz/eval/suite3a/tasks_3a1.py` | **new** — 60 tasks, new `x31_` ids |
| `boxz/eval/suite3a/functional.py` | **new** — Python/JS/DOM behavioural probes |
| `boxz/eval/suite3a/dimensions.py` | **new** — 5 dimensions, Wilson intervals |
| `boxz/eval/suite3a/provenance.py` | **new** — neural-only enforcement |
| `boxz/eval/suite3a/scoring.py` | grader `status`, 5 new graders, failure taxonomy |
| `boxz/eval/suite3a/runner.py` | `--suite 3a\|3a1\|all`, dimensions, outcomes, validation |
| `boxz/eval/suite3a/tasks.py` | `_t(composition=)` added, default False; **corpus unchanged** |
| `tests/test_eval_suite_3a1.py` | **new** — 70 tests |
| `tests/golden_3a1.py` | **new** — 60 hand-written correct answers |
| `tools/browser_probe/` | **new** — pin, harness, README with measurements |
| `reports/SUITE3A1_MANIFEST.json`, `reports/SUITE3A1_REPORT.md` | **new** |
| `.gitignore` | ignores jsdom `node_modules` and generated 3a1 reports |

## 14. Remaining limitations

1. **No neural measurement exists.** There are no weights. Every number here
   describes a template or a grader. This phase says nothing about Boxz.
2. **No real browser.** jsdom has no layout engine, no canvas, no `fetch`. Visual
   correctness and canvas drawing are **unverified**.
3. **CSS coverage is property-level.** Computed `color`/`display`/`padding` are
   checked; cascade conflicts, specificity and responsive breakpoints are not.
4. **Composition is DOM wiring, not rendering.** "Two counters stay independent"
   is verified; "the layout looks right" is not.
5. **Neural-only protection is structural, not adversarial.** It stops
   accidental contamination (a tool left on, a report mislabelled). It does not
   stop a determined person editing a report by hand — no in-process check can.
6. **60 new tasks is still a small sample.** At 0/60 the 95% CI is [0%, 6%]:
   "very low", not "exactly zero". At 30/45 syntax the CI is ±13 pp.
7. **Author bias.** One author wrote every task and every golden answer. The
   defence is mechanical reachability, not inter-annotator agreement.
8. **Node and jsdom are optional.** On a machine without them, 42 of 60 new
   tasks lose their behavioural grader and report `unavailable`.
9. **`python_behavior` runs untrusted code.** It is sandboxed by process
   isolation and timeouts, not by a real security boundary.

## 15. Recommendation

**Do not train yet.** The evaluation system can now distinguish "wrote code"
from "wrote working code", but it has **never been pointed at a model** — there
are no weights. Running a 2,000-step v3′ subject would cost ~4 h and produce the
first real 3a and 3a1 numbers; that is a decision for you, not for me.

Recommended order when you authorise work:

1. **Cheapest informative step (~0 h, no training).** Nothing more to build.
   The suite is ready and the 454-task corpus is frozen.
2. **A short subject run, then full evaluation.** On a 60-task behavioural
   corpus a checkpoint scoring 0/60 with 30/45 syntax is measurably different
   from one scoring 0/60 with 0/45 syntax — the dimensions separate "cannot
   write code" from "writes code that does nothing". That distinction was
   invisible before this phase.
3. **Fix the artifact gap.** One failing test needs `checkpoints/v3-sft/best`.
   It cannot be restored; it should be marked expected-missing so the suite goes
   green and a *new* failure is visible.

One thing worth stating plainly: the strongest result in this phase is not a
score, it is the measurement that the nine-probe benchmark had a **41.5
percentage-point** confidence width. That benchmark could never have supported a
claim about Boxz in either direction.

Awaiting approval.
