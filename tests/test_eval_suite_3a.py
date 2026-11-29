"""Regression tests for the Phase 3A evaluation suite.

These tests exist to stop the benchmark from silently rotting.  A suite that
drifts -- a task whose graders can never pass, a prompt that leaks into the
training data, a scoring rule that changes under us -- produces numbers that
look authoritative and are not.

What is checked here
--------------------
1. Structure: ids unique, categories complete, counts >= 50, budgets sane.
2. Grader reachability: every grader kind the corpus uses is implemented, and
   every task can be satisfied by *some* output (so a zero score means the
   model failed, not that the task was impossible).
3. Leakage: every prompt is compared against every training source, exactly
   and by near-duplicate shingle containment.
4. Determinism: scoring is a pure function of the output text.
5. Safety: the ``executes`` grader runs untrusted code in a bounded subprocess
   and never inherits the caller's environment.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from boxz.eval.suite3a import scoring
from boxz.eval.suite3a.scoring import (extract_fenced, grade_task, run_snippet,
                                       score_output)
from boxz.eval.suite3a.tasks import CATEGORIES, REQUIREMENTS, TASKS, tasks_by_category

REPO = Path(__file__).resolve().parents[1]

#: Minimum held-out examples per category, per the user's requirement.
MIN_PER_CATEGORY = 50

#: Shingle containment at or above this is treated as a near-duplicate.
NEAR_DUP_THRESHOLD = 0.50


# ---------------------------------------------------------------------------
# 1. structure
# ---------------------------------------------------------------------------
def test_categories_complete():
    keys = {c["key"] for c in CATEGORIES}
    assert keys == {"language", "instruction", "python", "html_css",
                    "javascript", "threejs", "reasoning", "debugging",
                    "composition"}
    assert len(CATEGORIES) == 9


def test_every_category_has_at_least_fifty_examples():
    by = tasks_by_category()
    short = {k: len(v) for k, v in by.items() if len(v) < MIN_PER_CATEGORY}
    assert not short, f"categories below {MIN_PER_CATEGORY}: {short}"


def test_task_ids_are_unique():
    ids = [t["id"] for t in TASKS]
    dupes = [i for i, n in Counter(ids).items() if n > 1]
    assert not dupes, f"duplicate task ids: {dupes}"


def test_task_schema_is_complete():
    for t in TASKS:
        assert t["id"] and isinstance(t["id"], str)
        assert t["category"] in {c["key"] for c in CATEGORIES}
        assert t["prompt"].strip(), f"{t['id']} has an empty prompt"
        assert t["graders"], f"{t['id']} has no graders"
        assert 16 <= t["max_new_tokens"] <= 512, f"{t['id']} budget out of range"


def test_prompts_are_distinct():
    seen = {}
    for t in TASKS:
        key = re.sub(r"\s+", " ", t["prompt"].lower().strip())
        assert key not in seen, f"{t['id']} duplicates the prompt of {seen.get(key)}"
        seen[key] = t["id"]


def test_every_coding_task_requires_a_construct():
    """A valid-but-empty snippet must not earn a point."""
    for t in TASKS:
        kinds = {g["kind"] for g in t["graders"]}
        if "code_block" in kinds or "executes" in kinds:
            assert "code_contains" in kinds or "executes" in kinds, (
                f"{t['id']} accepts any syntactically valid block"
            )


def test_requirements_reference_real_tasks():
    ids = {t["id"] for t in TASKS}
    unknown = sorted(set(REQUIREMENTS) - ids)
    assert not unknown, f"requirements for missing tasks: {unknown}"


# ---------------------------------------------------------------------------
# 2. every grader kind is implemented, and every task is reachable
# ---------------------------------------------------------------------------
_USED_KINDS = {g["kind"] for t in TASKS for g in t["graders"]}

_IMPLEMENTED = {
    "contains", "contains_any", "contains_all", "not_contains", "regex",
    "code_block", "executes", "code_contains", "code_regex",
    "line_count", "line_count_min", "line_count_max", "word_count_max",
    "comma_count", "contains_count",
}


def test_every_used_grader_kind_is_implemented():
    missing = _USED_KINDS - _IMPLEMENTED
    assert not missing, f"tasks use unimplemented graders: {sorted(missing)}"


def test_unknown_grader_kind_fails_closed():
    task = {"id": "x", "category": "language",
            "graders": [{"kind": "no_such_grader", "expect": "anything"}]}
    score = score_output(task, "anything at all")
    assert not score.passed, "an unknown grader must never pass"


#: A minimal output that should satisfy each task.  Where a task inspects code
#: we synthesise a block that contains its required constructs.
def _valid_stub(code_lang: str, constructs) -> str:
    """A syntactically valid snippet that contains every required construct.

    Real requirements are things like ``console.log`` or ``.map(``; plugging a
    bare substring into Python would not parse, so each construct is wrapped in
    a comment (which still contains the text) and the snippet is padded with a
    harmless statement when comments alone are not enough.
    """
    if isinstance(constructs, str):
        constructs = [constructs]
    joined = " ".join(constructs)
    if code_lang == "python":
        return "# " + joined + "\npass"
    if code_lang == "html":
        return f"<!-- {joined} -->\n<p>ok</p>"
    if code_lang == "css":
        return f"/* {joined} */\n.a {{ color: red; }}"
    if code_lang == "json":
        return '{"a": 1}'
    return f"// {joined}\n;"


def _synthetic_output(task) -> str:
    parts: list[str] = []
    code_lang = ""
    for g in task["graders"]:
        if g["kind"] in ("code_block", "executes", "code_contains", "code_regex"):
            code_lang = g.get("language") or code_lang
    is_code_task = any(g["kind"] in ("code_block", "executes")
                       for g in task["graders"])
    for g in task["graders"]:
        kind = g["kind"]
        if kind == "contains":
            parts.append(str(g["expect"]))
        elif kind == "contains_any":
            parts.append(str(list(g["expect"])[0]))
        elif kind == "contains_all":
            parts.extend(str(x) for x in g["expect"])
        elif kind == "regex":
            parts.append(_regex_witness(str(g["expect"])))
        elif kind == "comma_count":
            n = int(g["expect"])
            parts.append(", ".join(f"item{i}" for i in range(n)))
        elif kind == "contains_count":
            parts.append(" ".join([str(g["expect"])] * int(g.get("count", 1))))
        elif kind in ("line_count", "line_count_min"):
            n = int(g["expect"])
            parts.append("\n".join(f"line{i}" for i in range(max(n, 1))))
        elif kind == "line_count_max":
            parts.append("one line")
        elif kind == "word_count_max":
            parts.append("short")
    constructs: list[str] = []
    for g in task["graders"]:
        if g["kind"] == "code_contains":
            exp = g["expect"]
            if isinstance(exp, str):
                exp = [exp]
            constructs.extend(str(x) for x in exp)
        elif g["kind"] == "code_regex":
            constructs.append(_regex_witness(str(g["expect"])))
    if code_lang:
        if isinstance(constructs, str):
            constructs = [constructs]
        parts.append(f"```{code_lang}\n{_valid_stub(code_lang, constructs)}\n```")
    return "\n".join(parts)


def _regex_witness(pattern: str) -> str:
    """A crude witness string for the tiny regexes this suite uses."""
    if "c" in pattern and "a-z" in pattern:
        return "c"
    # fall back: strip anchors and groups, drop anything that is not literal
    lit = re.sub(r"\(\?[^)]*\)|[\\^$.*+?{}\[\]|]", "", pattern)
    return lit or "x"


def test_every_task_is_achievable():
    """If a task cannot be passed by *any* output, its zero is an artefact."""
    unreachable = []
    for t in TASKS:
        if any(g["kind"] == "executes" for g in t["graders"]):
            continue       # covered by the execution tests below
        out = _synthetic_output(t)
        if not score_output(t, out).passed:
            detail = [(g.kind, g.detail) for g in score_output(t, out).graders
                      if not g.passed]
            unreachable.append((t["id"], detail))
    assert not unreachable, f"tasks no output can satisfy: {unreachable[:6]}"


def test_blank_output_scores_zero():
    """An empty reply must not pass anything."""
    passed = [t["id"] for t in TASKS
              if score_output(t, "").passed and
              not any(g["kind"] in ("not_contains",) for g in t["graders"])]
    assert not passed, f"blank output passed: {passed[:6]}"


def test_prose_cannot_satisfy_a_coding_task():
    """Mentioning the API in prose is not writing the code."""
    prose = "You should use console.log to print the value."
    js = [t for t in TASKS if t["id"] == "js_hello"][0]
    assert not score_output(js, prose).passed


# ---------------------------------------------------------------------------
# 3. leakage
# ---------------------------------------------------------------------------
def _training_sources() -> dict[str, str]:
    out: dict[str, str] = {}
    sft = REPO / "data/processed/v3/v3_train.jsonl"
    if sft.exists():
        chunks = []
        for line in sft.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            chunks.extend(m["content"] for m in row["messages"])
        out["v3_train.jsonl"] = "\n".join(chunks)
    for name in ("pretrain_sft_clean.txt", "pretrain_rebuild.txt"):
        p = REPO / "data/processed/v3" / name
        if p.exists():
            out[name] = p.read_text(encoding="utf-8", errors="replace")
    for name in ("p2b_train.txt", "p2b_corpus.txt"):
        p = REPO / "data/processed/p2b" / name
        if p.exists():
            out[name] = p.read_text(encoding="utf-8", errors="replace")
    return out


_SOURCES = _training_sources()


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", text.lower())).strip()


@pytest.mark.skipif(not _SOURCES, reason="training sources are not present")
def test_no_prompt_appears_verbatim_in_training_data():
    """Normalise each source *once*.  Re-normalising 40M chars per task -- the
    old shape of this test -- took twenty minutes."""
    normalised = {name: _norm(text) for name, text in _SOURCES.items()}
    leaks = []
    for t in TASKS:
        needle = _norm(t["prompt"])
        if not needle:
            continue
        for name, text in normalised.items():
            if needle in text:
                leaks.append((t["id"], name))
    assert not leaks, f"prompts leaked verbatim into training data: {leaks}"


def _shingle_hashes(ids, k):
    """Sorted unique hashes of every k-gram of a uint32 word-id array."""
    n = len(ids) - k + 1
    if n <= 0:
        return np.zeros(0, dtype=np.uint64)
    h = np.zeros(n, dtype=np.uint64)
    ids64 = ids.astype(np.uint64)
    pw = np.uint64(1)
    for j in range(k):
        h += ids64[j:j + n] * pw
        pw = np.uint64(int(pw) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF)
    return np.unique(h)


def _word_ids(text: str, vocab: dict) -> "np.ndarray":
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        i = vocab.get(w)
        if i is None:
            i = len(vocab) + 1
            vocab[w] = i
        out.append(i)
    return np.array(out, dtype=np.uint32)


@pytest.mark.skipif(not _SOURCES, reason="training sources are not present")
def test_no_prompt_is_a_near_duplicate_of_training_data():
    """5-gram containment: catches reworded copies that exact matching misses.

    The scan is vectorised -- a Python set of 5-grams over 34M characters takes
    minutes and hundreds of megabytes, which is how this test used to time out.
    """
    k = 5
    vocab: dict = {}
    prompt_ids = {t["id"]: _word_ids(t["prompt"], vocab) for t in TASKS}
    worst = {t["id"]: (0.0, "") for t in TASKS}
    for name, text in _SOURCES.items():
        ids = _word_ids(text, vocab)
        table = _shingle_hashes(ids, k)
        for t in TASKS:
            pids = prompt_ids[t["id"]]
            n = len(pids) - k + 1
            if n <= 0 or table.size == 0:
                continue
            ph = _shingle_hashes(pids, k)
            pos = np.clip(np.searchsorted(table, ph), 0, table.size - 1)
            hit = float((table[pos] == ph).sum()) / len(ph)
            if hit > worst[t["id"]][0]:
                worst[t["id"]] = (hit, name)
        del table, ids
    flagged = {tid: v for tid, v in worst.items() if v[0] >= NEAR_DUP_THRESHOLD}
    assert not flagged, f"near-duplicate prompts: {flagged}"


# ---------------------------------------------------------------------------
# 4. determinism
# ---------------------------------------------------------------------------
def test_scoring_is_deterministic():
    for t in TASKS[:40]:
        out = _synthetic_output(t)
        a = [g.to_dict() for g in score_output(t, out).graders]
        b = [g.to_dict() for g in score_output(t, out).graders]
        assert a == b


def test_scoring_is_case_insensitive_for_text_graders():
    task = {"id": "x", "category": "language",
            "graders": [{"kind": "contains", "expect": "paris"}]}
    assert score_output(task, "PARIS").passed
    assert score_output(task, "Paris is the capital").passed


def test_all_graders_must_pass():
    task = {"id": "x", "category": "language", "graders": [
        {"kind": "contains", "expect": "alpha"},
        {"kind": "not_contains", "expect": ["sorry"]}]}
    assert score_output(task, "alpha").passed
    assert not score_output(task, "alpha, sorry").passed
    assert not score_output(task, "beta").passed


def test_aggregate_reports_per_category_and_overall():
    scores = [score_output(t, _synthetic_output(t)) for t in TASKS[:12]]
    table = scoring.aggregate(scores)
    assert "__overall__" in table
    assert table["__overall__"]["total"] == 12


# ---------------------------------------------------------------------------
# 5. code extraction and execution safety
# ---------------------------------------------------------------------------
def test_extract_fenced_finds_language_blocks():
    text = "intro\n```python\nprint(1)\n```\noutro"
    assert extract_fenced(text, "python") == ["print(1)\n"]


def test_extract_fenced_accepts_aliases():
    assert extract_fenced("```js\nlet a = 1;\n```", "javascript")


def test_extract_fenced_handles_unterminated_block():
    assert extract_fenced("```python\nprint(1)", "python") == ["print(1)"]


def test_executes_grader_runs_python_and_checks_stdout():
    task = {"id": "x", "category": "python", "graders": [
        {"kind": "executes", "language": "python", "expect": "42"}]}
    assert score_output(task, "```python\nprint(6 * 7)\n```").passed
    assert not score_output(task, "```python\nprint(41)\n```").passed


def test_executes_grader_rejects_a_crash():
    task = {"id": "x", "category": "python", "graders": [
        {"kind": "executes", "language": "python", "expect": "1"}]}
    assert not score_output(task, "```python\nraise SystemExit(1)\n```").passed


def test_run_snippet_times_out_instead_of_hanging():
    ran, _, note = run_snippet("while True:\n    pass\n", "python", timeout=1)
    assert not ran
    assert "timeout" in note


def test_run_snippet_does_not_leak_the_caller_environment(monkeypatch):
    monkeypatch.setenv("BOXZ_SECRET_TOKEN", "do-not-leak")
    ran, out, _ = run_snippet(
        "import os\nprint(os.environ.get('BOXZ_SECRET_TOKEN', 'absent'))\n",
        "python")
    assert ran
    assert "do-not-leak" not in out


def test_run_snippet_works_in_a_throwaway_directory():
    ran, out, _ = run_snippet(
        "import os\nprint(os.path.basename(os.getcwd()))\n", "python")
    assert ran
    assert out.strip().startswith("boxz-exec-")


def test_executes_grader_skips_politely_when_no_interpreter():
    ran, _, note = run_snippet("print(1)", "cobol")
    assert not ran
    assert "no interpreter" in note


# ---------------------------------------------------------------------------
# 6. the runner never fakes a result
# ---------------------------------------------------------------------------
def test_runner_refuses_a_missing_checkpoint(tmp_path):
    from boxz.eval.suite3a.runner import run_suite

    with pytest.raises(FileNotFoundError):
        run_suite(tmp_path / "nope.npz", tmp_path / "out", write=False)


def test_template_baseline_is_labelled_as_not_a_model():
    from boxz.eval.suite3a.runner import RunProvenance

    prov = RunProvenance(kind="template")
    d = prov.to_dict()
    assert d["kind"] == "template"
    assert d["model_sha256"] is None
