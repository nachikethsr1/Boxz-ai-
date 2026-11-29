"""Regression tests for Phase 3A.1: functional checks, dimensions, provenance.

The Phase 3A suite proved a model *emitted* the right constructs.  These tests
protect the stronger claim: that the emitted code **does the thing**.  The
central test is :func:`test_dead_code_fails`, which takes replies that contain
every required construct and no behaviour at all, and asserts they score zero.

Nothing here may be weakened to make a model look better.  If a grader stops
distinguishing working code from plausible code, that is the failure this file
exists to catch.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from boxz.eval.suite3a import dimensions, provenance
from boxz.eval.suite3a.dimensions import DIMENSIONS, wilson
from boxz.eval.suite3a.functional import (dom_harness_available, node_available,
                                          probe_available, run_dom_behavior,
                                          run_js_behavior, run_python_behavior)
from boxz.eval.suite3a.provenance import (ProvenanceError, Subject,
                                          validate_report)
from boxz.eval.suite3a.scoring import classify_output, score_output
from boxz.eval.suite3a.tasks import TASKS
from boxz.eval.suite3a.tasks_3a1 import COMPOSITION_IDS, TASKS_3A1

from golden_3a1 import GOLDEN   # tests/ is on sys.path via conftest

REPO = Path(__file__).resolve().parents[1]
NEW = {t["id"]: t for t in TASKS_3A1}


# ---------------------------------------------------------------------------
# 1. the original corpus is untouched
# ---------------------------------------------------------------------------
def test_original_corpus_is_still_exactly_454():
    assert len(TASKS) == 454
    assert len({t["id"] for t in TASKS}) == 454


def test_new_tasks_never_reuse_an_existing_id():
    old = {t["id"] for t in TASKS}
    clash = old & {t["id"] for t in TASKS_3A1}
    assert not clash, f"new tasks reuse old ids: {sorted(clash)}"


def test_every_new_task_has_an_x31_id():
    bad = [t["id"] for t in TASKS_3A1 if not t["id"].startswith("x31_")]
    assert not bad, f"new tasks must be identifiable by prefix: {bad}"


def test_original_tasks_gained_no_composition_flag():
    """The 3a corpus must keep its exact shape, or its historical score moves."""
    flagged = [t["id"] for t in TASKS if t.get("composition")]
    assert not flagged, f"3a tasks must not be reclassified: {flagged}"


# ---------------------------------------------------------------------------
# 2. every new task is passable by correct code
# ---------------------------------------------------------------------------
def test_every_new_task_has_a_golden_answer():
    missing = [t["id"] for t in TASKS_3A1 if t["id"] not in GOLDEN]
    assert not missing, f"tasks with no proof of passability: {missing}"


def test_every_new_task_passes_its_golden_answer():
    failed = []
    for t in TASKS_3A1:
        r = score_output(t, GOLDEN[t["id"]])
        if not r.passed:
            failed.append((t["id"], [(g.kind, g.detail) for g in r.graders
                                     if not g.passed]))
    assert not failed, f"golden answers failed: {failed[:4]}"


def test_new_task_ids_are_unique():
    ids = [t["id"] for t in TASKS_3A1]
    assert len(ids) == len(set(ids))


def test_new_prompts_are_distinct_from_each_other_and_from_3a():
    seen = {}
    for t in list(TASKS) + list(TASKS_3A1):
        key = re.sub(r"\s+", " ", t["prompt"].lower().strip())
        assert key not in seen, f"{t['id']} duplicates {seen[key]}"
        seen[key] = t["id"]


# ---------------------------------------------------------------------------
# 3. dead code must fail -- the whole point of the phase
# ---------------------------------------------------------------------------
DEAD_CODE = {
    "x31_py_arith": "```python\nprint(0)  # 17 * 23\n```",
    "x31_py_input_double": "```python\nn = input()\nprint('doubled')\n```",
    "x31_js_reduce_sum": (
        "```javascript\n[4,5,6].reduce((a,b)=>a+b,0); // sum\nconsole.log(0);\n```"),
    "x31_js_arithmetic": "```javascript\nconsole.log('17 * 23');\n```",
    "x31_css_color_red": "```css\n/* .box { color: red; } */\n.box { color: blue; }\n```",
    "x31_css_hidden": "```css\n.gone { display: inline; }\n```",
    "x31_comp_counter": (
        "```html\n<!-- button counter increment -->\n"
        "<script>document.getElementById('nothing');</script>\n```"),
    "x31_comp_toggle_text": "```html\n<script>\n// on off toggle\n</script>\n```",
    "x31_comp_add_to_list": "```html\n<p>append li to list</p>\n```",
    "x31_comp_class_toggle": "```html\n<button id='btn'>x</button>\n```",
}


@pytest.mark.parametrize("task_id", sorted(DEAD_CODE))
def test_dead_code_fails(task_id):
    """A reply full of the right words, with no behaviour, must score zero."""
    task = NEW[task_id]
    result = score_output(task, DEAD_CODE[task_id])
    assert not result.passed, (
        f"{task_id} accepted a reply that does not work. Graders: "
        f"{[g.to_dict() for g in result.graders]}")


def test_dead_replies_are_syntactically_valid():
    """Prove the adversarial replies would satisfy a *syntax-only* benchmark.

    This is the property that makes them adversarial.  Phase 3A graded most
    coding tasks on ``code_block`` alone; every reply below passes that check
    and none of them works.  If a dead reply ever stops parsing, the test above
    would start passing for the wrong reason.
    """
    from boxz.eval.suite3a.scoring import extract_fenced

    valid = 0
    for task_id, reply in DEAD_CODE.items():
        task = NEW[task_id]
        lang = ""
        for g in task["graders"]:
            if g.get("kind") in ("code_block", "dom_behavior", "python_behavior"):
                lang = g.get("language") or lang
        if not lang:
            continue
        blocks = extract_fenced(reply, lang)
        assert blocks, f"{task_id}: dead reply has no {lang} block"
        syntax = score_output({"id": task_id, "category": "python",
                               "graders": [{"kind": "code_block",
                                            "language": lang}]}, reply)
        assert syntax.passed, (
            f"{task_id}: dead reply does not even parse, so it is not adversarial")
        valid += 1
    assert valid >= 8


def test_prose_only_reply_fails_a_behavioural_task():
    task = NEW["x31_comp_counter"]
    reply = "Clicking the button increments a counter and writes it to the page."
    assert not score_output(task, reply).passed


# ---------------------------------------------------------------------------
# 4. functional probes behave
# ---------------------------------------------------------------------------
def test_python_probe_runs_and_compares_stdout():
    assert run_python_behavior("print(6 * 7)", "42").passed
    bad = run_python_behavior("print(41)", "42")
    assert not bad.passed
    assert bad.status == "ok"


def test_python_probe_feeds_stdin():
    assert run_python_behavior("print(int(input()) * 2)", "14", stdin_text="7\n").passed


def test_python_probe_reports_a_crash_as_a_failure():
    r = run_python_behavior("raise SystemExit(3)", "anything")
    assert not r.passed
    assert "exit 3" in r.detail


def test_python_probe_times_out_instead_of_hanging():
    r = run_python_behavior("while True:\n    pass\n", "x", timeout=1)
    assert not r.passed
    assert "timeout" in r.detail


def test_python_probe_caps_runaway_output():
    r = run_python_behavior("print('x' * 200000)", "x")
    assert not r.passed
    assert "exceeded" in r.detail


def test_python_probe_rejects_infinite_loop_as_failure_not_error():
    r = run_python_behavior("while True: pass", "x", timeout=1)
    assert r.status in ("ok",)


@pytest.mark.skipif(not node_available(), reason="node is not installed")
def test_js_probe_runs_and_compares_stdout():
    assert run_js_behavior("console.log([1,2,3].reduce((a,b)=>a+b,0));", "6").passed
    assert not run_js_behavior("console.log(0);", "6").passed


@pytest.mark.skipif(not dom_harness_available(), reason="jsdom harness not installed")
def test_dom_probe_observes_a_click():
    html = '<button id="b">+</button><p id="o">0</p>'
    script = ("let n=0;document.getElementById('b').addEventListener('click',"
              "()=>{document.getElementById('o').textContent=String(++n)});")
    ok = run_dom_behavior(html, script, [{"click": "#b"}], {"text": {"o": "#o"}})
    assert ok.passed
    assert json.loads(ok.stdout)["dom"]["o"] == "1"


@pytest.mark.skipif(not dom_harness_available(), reason="jsdom harness not installed")
def test_dom_probe_detects_a_dead_button():
    html = '<button id="b">+</button><p id="o">0</p>'
    dead = run_dom_behavior(html, "", [{"click": "#b"}], {"text": {"o": "#o"}})
    assert dead.passed, "the page loads; the click simply changes nothing"
    assert json.loads(dead.stdout)["dom"]["o"] == "0"


@pytest.mark.skipif(not dom_harness_available(), reason="jsdom harness not installed")
def test_dom_probe_reads_computed_style():
    page = "<style>.k{color:red}</style><div class='k'>x</div>"
    r = run_dom_behavior(page, "", [], {"style": {"s": {"selector": ".k",
                                                       "props": ["color"]}}})
    assert r.passed
    assert json.loads(r.stdout)["styles"]["s"]["color"] == "rgb(255, 0, 0)"


@pytest.mark.skipif(not dom_harness_available(), reason="jsdom harness not installed")
def test_dom_probe_reports_a_missing_element():
    r = run_dom_behavior("<div></div>", "", [{"click": "#nope"}], {})
    assert not r.passed
    assert "no element" in r.detail


def test_css_grader_uses_the_scaffold_matching_its_selector():
    """A task about ``.panel`` must not be checked against a ``.box`` page."""
    task = NEW["x31_css_background_blue"]
    assert score_output(task, GOLDEN["x31_css_background_blue"]).passed


def test_css_grader_fails_a_stylesheet_for_the_wrong_selector():
    task = NEW["x31_css_color_red"]
    wrong = "```css\n.unrelated { color: red; }\n```"
    assert not score_output(task, wrong).passed


# ---------------------------------------------------------------------------
# 5. unavailable toolchains never become passes or failures
# ---------------------------------------------------------------------------
def test_unavailable_probe_is_excluded_from_the_denominator(monkeypatch):
    from boxz.eval.suite3a import functional

    monkeypatch.setattr(functional, "node_available", lambda: False)
    monkeypatch.setattr(functional, "dom_harness_available", lambda: False)
    assert probe_available("js_behavior") is False

    from boxz.eval.suite3a.scoring import GradeResult
    rep = dimensions.DimensionReport()
    rep.add_task(NEW["x31_comp_counter"],
                 [GradeResult("dom_behavior", False, "no jsdom", status="unavailable")],
                 False)
    tally = rep.tallies["functional"]
    assert tally.total == 0, "an unavailable grader must not enter the denominator"
    assert tally.unavailable == 1


def test_unknown_grader_kind_still_fails_closed():
    task = {"id": "x", "category": "python",
            "graders": [{"kind": "python_behavior_v2", "expect": "1"}]}
    assert not score_output(task, "```python\nprint(1)\n```").passed


# ---------------------------------------------------------------------------
# 6. score dimensions
# ---------------------------------------------------------------------------
def test_dimensions_cover_every_grader_kind_the_suites_use():
    used = {g["kind"] for t in list(TASKS) + list(TASKS_3A1) for g in t["graders"]}
    unknown = used - set(dimensions.DIMENSION_OF)
    assert not unknown, f"graders with no dimension: {sorted(unknown)}"


def test_every_dimension_is_one_of_the_five():
    assert set(dimensions.DIMENSION_OF.values()) <= set(DIMENSIONS)
    assert len(DIMENSIONS) == 5


def test_dimension_report_separates_syntax_from_functional():
    rep = dimensions.build_dimension_report([
        {"category": "python", "passed": False, "graders": [
            {"kind": "code_block", "passed": True},
            {"kind": "python_behavior", "passed": False}]},
    ])
    assert rep.tallies["syntax"].passed == 1
    assert rep.tallies["functional"].passed == 0
    assert rep.tallies["syntax"].rate == 1.0


def test_composition_dimension_counts_the_conjunction():
    rep = dimensions.build_dimension_report([
        {"category": "composition", "passed": False, "composition": True, "graders": [
            {"kind": "dom_behavior", "passed": False}]},
        {"category": "composition", "passed": True, "composition": True, "graders": [
            {"kind": "dom_behavior", "passed": True}]},
    ])
    assert rep.tallies["composition"].total == 2
    assert rep.tallies["composition"].passed == 1


def test_non_composition_tasks_do_not_enter_the_composition_dimension():
    rep = dimensions.build_dimension_report([
        {"category": "python", "passed": True, "graders": [{"kind": "code_block",
                                                            "passed": True}]},
    ])
    assert rep.tallies["composition"].total == 0


# ---------------------------------------------------------------------------
# 7. uncertainty
# ---------------------------------------------------------------------------
def test_wilson_interval_is_sane_at_the_extremes():
    """The normal approximation reports +-0 at 0% and 100%.  Wilson must not."""
    zero = wilson(0, 50)
    assert zero.low == 0.0
    assert 0.0 < zero.high < 0.10
    full = wilson(50, 50)
    assert full.high == 1.0
    assert 0.90 < full.low < 1.0


def test_small_samples_get_wide_intervals():
    """Nine examples cannot support a capability claim.

    ``1/9`` spans 41.5 percentage points; ``44/50`` spans 18.2.  At equal
    proportions the gap is starker still: ``1/9`` and ``5/45`` are both ~11% but
    their intervals differ by a factor of five.
    """
    nine = wilson(1, 9)
    ninety = wilson(10, 90)
    # Measured: 41.5 pp vs 13.1 pp -- a factor of 3.2 at equal proportions.
    assert (nine.high - nine.low) > 3 * (ninety.high - ninety.low)
    assert nine.high - nine.low > 0.35


def test_interval_narrows_as_n_grows():
    a = wilson(40, 50)
    b = wilson(400, 500)
    assert (b.high - b.low) < (a.high - a.low)


def test_every_category_reports_an_interval():
    from boxz.eval.suite3a.dimensions import summarise_categories

    rows = [{"category": "python", "passed": True, "graders": []}] * 3
    table = summarise_categories(rows)
    assert "ci95" in table["python"]
    assert table["python"]["ci95"]["n"] == 3


# ---------------------------------------------------------------------------
# 8. nothing non-neural can reach a neural score
# ---------------------------------------------------------------------------
def test_only_neural_is_a_neural_subject():
    assert Subject("neural").counts_as_neural
    for kind in ("template", "router", "engine", "retrieval", "external"):
        assert not Subject(kind).counts_as_neural
        assert Subject(kind).warning


def test_unknown_subject_is_refused():
    with pytest.raises(ProvenanceError):
        Subject("clever-prompt")


def test_neural_report_without_a_model_hash_is_refused():
    with pytest.raises(ProvenanceError):
        validate_report({"kind": "neural",
                         "provenance": {"kind": "neural", "model_sha256": None}})


def test_neural_report_with_engines_enabled_is_refused():
    for tool in ("math", "coding", "router"):
        with pytest.raises(ProvenanceError):
            validate_report({"kind": "neural", "provenance": {
                "kind": "neural", "model_sha256": "abc",
                "tools": {tool: True}}})


def test_neural_report_with_a_retrieval_or_external_step_is_refused():
    for key in ("template", "router", "retrieval", "external"):
        with pytest.raises(ProvenanceError):
            validate_report({"kind": "neural", "provenance": {
                "kind": "neural", "model_sha256": "abc", key: True}})


def test_non_neural_report_without_a_warning_is_refused():
    with pytest.raises(ProvenanceError):
        validate_report({"kind": "template", "provenance": {"kind": "template"}})


def test_non_neural_report_cannot_claim_to_be_neural():
    with pytest.raises(ProvenanceError):
        validate_report({"kind": "template", "provenance": {
            "kind": "template", "warning": "not a model", "counts_as_neural": True}})


def test_report_kind_and_provenance_must_agree():
    with pytest.raises(ProvenanceError):
        validate_report({"kind": "neural", "provenance": {
            "kind": "template", "model_sha256": "abc"}})


def test_a_clean_neural_report_is_accepted():
    validate_report({"kind": "neural", "provenance": {
        "kind": "neural", "model_sha256": "abc", "tools": {}}})


def test_chat_engine_with_tools_enabled_is_refused_as_neural():
    class FakeEngine:
        use_tools = True
        use_kv_cache = True
        last_route = None

    with pytest.raises(ProvenanceError):
        provenance.assert_neural_subject(FakeEngine())


def test_the_runner_does_not_import_the_answering_engines():
    """The neural path must not even load the engines that can answer for it.

    Checked against the runner's real import graph, not its prose: the module
    docstring legitimately names ``ChatEngine`` to explain why it is avoided.
    """
    import ast

    source = (REPO / "boxz/eval/suite3a/runner.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            imported.extend(f"{mod}.{a.name}" for a in node.names)
            imported.append(mod)
    banned = ("boxz.chat.engine", "boxz.router", "boxz.coding.system",
              "boxz.coding.session", "boxz.math")
    offending = [m for m in imported
                 if any(m == b or m.startswith(b + ".") for b in banned)
                 or m.split(".")[-1] in ("ChatEngine", "CodingSystem",
                                         "route_question")]
    assert not offending, f"runner imports answering engines: {offending}"


def test_the_runner_imports_only_inference_and_scoring():
    """A positive statement of the same rule, so the test cannot pass vacuously."""
    import ast

    source = (REPO / "boxz/eval/suite3a/runner.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert any("inference.generator" in m for m in mods), (
        "the runner must import generate_ids directly")


def test_a_template_report_cannot_be_validated_as_neural(tmp_path):
    """End to end: a real generated report is rejected if relabelled."""
    from boxz.eval.suite3a.runner import _build_report, RunProvenance, _utc_now
    from boxz.eval.suite3a.scoring import TaskScore

    prov = RunProvenance(kind="template", task_count=0, started_utc=_utc_now(),
                         counts_as_neural=False, warning="not a model")
    prov.tools = {"template_rules": True}
    report = _build_report(prov, [])
    validate_report(report)                      # fine as a template
    report["kind"] = "neural"                    # now it is a lie
    report["provenance"]["kind"] = "neural"
    with pytest.raises(ProvenanceError):
        validate_report(report)


# ---------------------------------------------------------------------------
# 9. failure taxonomy
# ---------------------------------------------------------------------------
def test_empty_output_is_classified_empty():
    assert classify_output(NEW["x31_py_arith"], "")["outcome"] == "empty"


def test_truncated_output_is_classified_budget_exhausted():
    r = classify_output(NEW["x31_py_arith"], "", finish_reason="length")
    assert r["outcome"] == "budget_exhausted"
    r2 = classify_output(NEW["x31_py_arith"], "```python\nprint(1)\n```",
                         finish_reason="length")
    assert r2["outcome"] == "budget_exhausted"


def test_missing_code_block_is_classified():
    r = classify_output(NEW["x31_py_arith"], "The answer is 391.")
    assert r["outcome"] == "no_code_block"


def test_refusal_is_classified_refused():
    ruffled = {"id": "t", "category": "language",
               "graders": [{"kind": "contains", "expect": "x"}]}
    assert classify_output(ruffled, "I am sorry, I cannot help with that.")["outcome"] \
        == "refused"


def test_refusal_on_a_coding_task_is_still_classified_refused():
    """A refusal is a refusal whichever category asked the question.

    Before Phase 3A.1 the classifier only matched "I'm sorry" and missed the
    far more common "I am sorry", so half of all refusals were filed under the
    vaguer "no code block".  Reporting the real cause matters: a model that
    refuses needs different treatment from one that writes the wrong code.
    """
    r = classify_output(NEW["x31_py_arith"], "I am sorry, I cannot help.")
    assert r["outcome"] == "refused"
    # ...but a code-shaped non-answer that is not a refusal keeps its own label.
    assert classify_output(NEW["x31_py_arith"], "Here you go:")["outcome"] \
        == "no_code_block"


def test_invalid_syntax_is_classified():
    r = classify_output(NEW["x31_py_arith"], "```python\nprint(\n```")
    assert r["outcome"] == "invalid_syntax"


def test_unterminated_fence_is_classified():
    r = classify_output(NEW["x31_py_arith"], "```python\nprint(391)")
    assert r["outcome"] in ("unterminated_block", "ok")


def test_a_good_reply_is_classified_ok():
    r = classify_output(NEW["x31_py_arith"], GOLDEN["x31_py_arith"])
    assert r["outcome"] == "ok"


def test_outcome_never_grants_a_pass():
    """Classification explains a failure; it can never turn one into a pass."""
    for outcome_trigger in ("", "I am sorry", "```python\nprint(\n```"):
        r = score_output(NEW["x31_py_arith"], outcome_trigger)
        assert not r.passed


# ---------------------------------------------------------------------------
# 10. the new corpus is cheaper to run than a full model sweep
# ---------------------------------------------------------------------------
def test_new_corpus_has_a_generation_budget_per_task():
    for t in TASKS_3A1:
        assert 16 <= t["max_new_tokens"] <= 512, f"{t['id']} budget out of range"


def test_composition_tasks_are_flagged():
    flagged = [t["id"] for t in TASKS_3A1 if t.get("composition")]
    assert flagged == COMPOSITION_IDS
    assert len(flagged) >= 12, "too few connected-feature tasks to claim coverage"


# ---------------------------------------------------------------------------
# 11. the frozen 3a corpus must never drift
# ---------------------------------------------------------------------------
#: sha256 over every 3a task's id, prompt and graders, in declaration order.
#: Pinned to Phase 3A commit bbaa0a5.  If this changes, a historical 3a score is
#: no longer comparable, so a change must be deliberate and documented.
FROZEN_3A_DIGEST = "629d036fc5b63661b6ae040c8fc22ccb29e0afc3702cfb9395f69d376f111e2a"


def _corpus_digest(corpus) -> str:
    import hashlib

    h = hashlib.sha256()
    for t in corpus:
        h.update(t["id"].encode())
        h.update(b"\0")
        h.update(t["prompt"].encode())
        h.update(b"\0")
        h.update(json.dumps(t["graders"], sort_keys=True).encode())
        h.update(b"\0")
    return h.hexdigest()


def test_frozen_3a_corpus_digest_is_unchanged():
    assert _corpus_digest(TASKS) == FROZEN_3A_DIGEST, (
        "the 454-task corpus changed, so historical 3a scores are no longer "
        "comparable. Add new tasks with new ids instead.")


def test_adding_3a1_did_not_touch_3a():
    from boxz.eval.suite3a.runner import corpus_for

    assert _corpus_digest(corpus_for("3a")) == FROZEN_3A_DIGEST
    assert len(corpus_for("all")) == 514
    assert len(corpus_for("3a1")) == 60
