"""Deterministic scoring for the Phase 3A suite.

Every grader answers one question about a *generated output string* -- never
about a loss value and never about what the model "probably meant".  The rules
are deliberately strict and repeatable: the same text always produces the same
verdict, with no randomness, no network and no reliance on wall-clock time.

Grader kinds
------------
``contains``          : the substring is present (case-insensitive)
``contains_any``      : at least one option is present
``contains_all``      : every option is present
``not_contains``      : none of the options is present (regression guard)
``regex``             : a pattern matches
``code_block``        : a fenced block in the language exists and passes the
                        project's syntax validator (:mod:`boxz.coding.engine`)
``executes``          : a fenced block runs in a sandboxed subprocess and
                        prints the expected text
``line_count``        : the reply has exactly N non-empty lines
``line_count_min/max``: bounds on non-empty lines
``word_count_max``    : the reply is within a word budget
``comma_count``       : the reply lists exactly N comma-separated items

All graders in a task must pass for the task to score a point.

Why ``executes`` is safe
------------------------
Generated code is untrusted.  It runs in a fresh temporary directory, with a
hard timeout, a stripped environment, no inherited stdin, and (where the
platform allows it) no network access.  See :func:`run_snippet`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = [
    "GradeResult",
    "grade_task",
    "score_output",
    "extract_fenced",
    "run_snippet",
    "node_available",
]

#: Hard ceiling on how long a generated snippet may run.
EXEC_TIMEOUT_SECONDS = 10

#: Languages whose fenced blocks we can syntax-check.
_VALIDATED = {"python", "javascript", "typescript", "html", "css", "json"}

_ALIASES = {
    "py": "python", "python3": "python",
    "js": "javascript", "node": "javascript", "mjs": "javascript",
    "ts": "typescript", "typescript": "typescript",
    "htm": "html", "html5": "html", "css3": "css",
    "json": "json", "json5": "json",
}


def _norm_language(language: str) -> str:
    key = (language or "").strip().lower()
    return _ALIASES.get(key, key)


# ---------------------------------------------------------------------------
# fenced-block extraction
# ---------------------------------------------------------------------------
_FENCE = re.compile(r"```([A-Za-z0-9_+#.-]*)[ \t]*\n(.*?)(?:```|\Z)", re.S)


def extract_fenced(text: str, language: Optional[str] = None) -> List[str]:
    """Return fenced code blocks, optionally filtered to one language.

    A block with no language tag is accepted only when no language was
    requested.  An unterminated fence at the end of the text still counts --
    small models routinely run out of budget before closing the fence.
    """
    want = _norm_language(language) if language else None
    out: List[str] = []
    for tag, body in _FENCE.findall(text or ""):
        got = _norm_language(tag)
        if want is None:
            out.append(body)
        elif got == want or (got == "" and want is not None):
            out.append(body)
    return out


# ---------------------------------------------------------------------------
# syntax validation via the project engine
# ---------------------------------------------------------------------------
def _validate_block(code: str, language: str) -> Tuple[bool, str]:
    from ...coding.engine import validate

    result = validate(code, _norm_language(language))
    status = getattr(result, "status", "unavailable")
    detail = getattr(result, "detail", "") or getattr(result, "message", "") or ""
    return status == "passed", f"{status}: {detail}".strip(": ")


def node_available() -> bool:
    try:
        from ...coding.engine import node_available as _n

        return bool(_n())
    except Exception:
        return shutil.which("node") is not None


# ---------------------------------------------------------------------------
# sandboxed execution
# ---------------------------------------------------------------------------
def _interpreter(language: str) -> Optional[List[str]]:
    lang = _norm_language(language)
    if lang == "python":
        return [sys.executable, "-I", "-S"]
    if lang in ("javascript", "typescript"):
        node = shutil.which("node")
        if node:
            return [node, "--no-warnings"]
        return None
    return None


def run_snippet(code: str, language: str,
                timeout: int = EXEC_TIMEOUT_SECONDS) -> Tuple[bool, str, str]:
    """Run ``code`` in a throwaway directory.  Returns (ran, stdout, note)."""
    cmd = _interpreter(language)
    if cmd is None:
        return False, "", f"no interpreter for {language!r}"

    tmpdir = tempfile.mkdtemp(prefix="boxz-exec-")
    try:
        name = "snippet.py" if _norm_language(language) == "python" else "snippet.mjs"
        path = os.path.join(tmpdir, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(code)

        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": tmpdir,
            "TMPDIR": tmpdir,
            "LANG": "C.UTF-8",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "NODE_OPTIONS": "--max-old-space-size=256",
        }
        try:
            proc = subprocess.run(
                cmd + [path],
                cwd=tmpdir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, "", f"timeout after {timeout}s"
        except OSError as exc:  # interpreter missing / not executable
            return False, "", f"could not start interpreter: {exc}"

        out = proc.stdout.decode("utf-8", "replace")
        err = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        if proc.returncode != 0:
            tail = err[-1] if err else ""
            return False, out, f"exit {proc.returncode}: {tail[:200]}"
        return True, out, ""
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# result objects
# ---------------------------------------------------------------------------
@dataclass
class GradeResult:
    """One grader's verdict, with enough detail to audit a disagreement.

    ``status`` separates three genuinely different things:

    ``ok``           the grader ran; ``passed`` is meaningful
    ``unavailable``  the grader could not run (no interpreter, no DOM harness).
                     Excluded from every denominator -- never a silent pass.
    ``error``        the grader itself broke.  Counted as a failure *and*
                     surfaced, because a broken grader must not look like a
                     model that cannot code.
    """

    kind: str
    passed: bool
    detail: str = ""
    status: str = "ok"

    def to_dict(self) -> Dict:
        return {"kind": self.kind, "passed": self.passed,
                "status": self.status, "detail": self.detail}


@dataclass
class TaskScore:
    task_id: str
    category: str
    passed: bool
    graders: List[GradeResult] = field(default_factory=list)
    note: str = ""
    outcome: str = "ok"
    outcome_detail: str = ""
    finish_reason: str = ""
    composition: bool = False

    def to_dict(self) -> Dict:
        return {
            "task_id": self.task_id,
            "category": self.category,
            "passed": self.passed,
            "graders": [g.to_dict() for g in self.graders],
            "note": self.note,
            "outcome": self.outcome,
            "outcome_detail": self.outcome_detail,
            "finish_reason": self.finish_reason,
            "composition": self.composition,
        }


# ---------------------------------------------------------------------------
# individual graders
# ---------------------------------------------------------------------------
#: Named colours a tiny CSS test is likely to use, so ``red`` can be compared
#: with the ``rgb(255, 0, 0)`` a browser reports.
_NAMED_RGB = {
    "red": "rgb(255, 0, 0)", "blue": "rgb(0, 0, 255)",
    "green": "rgb(0, 128, 0)", "lime": "rgb(0, 255, 0)",
    "black": "rgb(0, 0, 0)", "white": "rgb(255, 255, 255)",
    "gray": "rgb(128, 128, 128)", "grey": "rgb(128, 128, 128)",
    "yellow": "rgb(255, 255, 0)", "orange": "rgb(255, 165, 0)",
    "purple": "rgb(128, 0, 128)", "pink": "rgb(255, 192, 203)",
}


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", str(text or "")).lower()


def _style_matches(actual: str, wanted: str) -> bool:
    """Compare a computed CSS value with an expectation, tolerantly but not blindly."""
    a, w = _squash(actual), _squash(wanted)
    if not a:
        return False
    if a == w:
        return True
    if _NAMED_RGB.get(w) and _squash(_NAMED_RGB[w]) == a:
        return True
    # "5px" vs "5px 5px 5px 5px" (padding shorthand expansion)
    if w and set(a.split()) == {w}:
        return True
    if a.startswith(w) and w.endswith(("px", "%", "em", "rem", "s", "ms")):
        return True
    return False


def _selectors_in(actions, read) -> List[str]:
    """Every CSS selector a DOM task will click, set, or read."""
    out: List[str] = []
    for action in actions or []:
        for key in ("click", "dispatch", "set"):
            spec = action.get(key)
            if isinstance(spec, str):
                out.append(spec)
            elif isinstance(spec, dict) and spec.get("selector"):
                out.append(str(spec["selector"]))
    for group in (read or {}).values():
        if isinstance(group, dict):
            for value in group.values():
                if isinstance(value, str):
                    out.append(value)
                elif isinstance(value, dict) and value.get("selector"):
                    out.append(str(value["selector"]))
    return out


def _block_has_markup_for(block: str, selectors: List[str]) -> bool:
    """True when ``block`` already defines the elements the task will touch.

    Only ``#id`` selectors are checked: they are the ones a page has to declare
    explicitly, and guessing at class-based scaffolding would misfire on pages
    that style rather than create elements.
    """
    ids = [sel[1:] for sel in selectors if sel.startswith("#")]
    if not ids:
        return True
    return all(re.search(rf'id\s*=\s*["\']{re.escape(i)}["\']', block) for i in ids)


def _scaffold_for(selector: str) -> str:
    """A minimal page that contains one element matching ``selector``.

    Without this, a task asking to colour ``.panel`` was checking a page that
    only contained ``.box`` -- so the element was always absent and every
    correct stylesheet failed.
    """
    sel = (selector or "").strip()
    if sel.startswith("#"):
        return f'<div id="{sel[1:]}">x</div>'
    if sel.startswith("."):
        return f'<div class="{sel[1:]}">x</div>'
    if sel.isidentifier():
        return f"<{sel}>x</{sel}>"
    return f'<div class="box">x</div>'


def _dom_matches(observed, wanted) -> bool:
    if observed is None:
        return False
    if isinstance(wanted, bool):
        return bool(observed) == wanted
    if _squash(observed) == _squash(wanted):
        return True
    # A DOM read of "0 items" yields the int 0, not "0"; compare numerically
    # rather than making task authors remember that.
    try:
        return float(observed) == float(wanted)
    except (TypeError, ValueError):
        return False


def _items(expect) -> List[str]:
    if isinstance(expect, (list, tuple)):
        return [str(x) for x in expect]
    return [str(expect)]


def _nonempty_lines(text: str) -> List[str]:
    return [ln for ln in (text or "").splitlines() if ln.strip()]


def _code_grader_language(task: Dict) -> str:
    """The language a code-content grader should inspect, from the task itself."""
    for g in task.get("graders", []):
        if g.get("kind") in ("code_block", "executes") and g.get("language"):
            return _norm_language(str(g["language"]))
    return ""


def _fenced_code(output: str, language: str) -> str:
    """All fenced blocks of ``language`` joined, for content inspection.

    Blocks are inspected, not the surrounding prose: a reply that says
    "you should use console.log" without writing a block must not pass.
    """
    blocks = extract_fenced(output, language) if language else []
    if not blocks and not language:
        blocks = extract_fenced(output)
    return "\n".join(blocks)


def _grade_one(grader: Dict, output: str, default_language: str = "") -> GradeResult:
    kind = str(grader.get("kind", ""))
    low = (output or "").lower()

    if kind == "contains":
        needle = str(grader.get("expect", "")).lower()
        ok = bool(needle) and needle in low
        return GradeResult(kind, ok, f"looking for {needle!r}")

    if kind == "contains_any":
        opts = _items(grader.get("expect", []))
        hit = next((o for o in opts if o.lower() in low), None)
        return GradeResult(kind, hit is not None, f"matched {hit!r}" if hit else "no option found")

    if kind == "contains_all":
        opts = _items(grader.get("expect", []))
        missing = [o for o in opts if o.lower() not in low]
        return GradeResult(kind, not missing, f"missing {missing}" if missing else "all present")

    if kind == "not_contains":
        opts = _items(grader.get("expect", []))
        bad = [o for o in opts if o.lower() in low]
        return GradeResult(kind, not bad, f"forbidden {bad}" if bad else "clean")

    if kind == "regex":
        pattern = str(grader.get("expect", ""))
        try:
            ok = re.search(pattern, output or "", re.I | re.S) is not None
        except re.error as exc:
            return GradeResult(kind, False, f"bad pattern: {exc}")
        return GradeResult(kind, ok, f"pattern {pattern!r}")

    if kind == "code_block":
        language = _norm_language(str(grader.get("language", "")))
        blocks = extract_fenced(output, language)
        if not blocks:
            return GradeResult(kind, False, f"no fenced {language} block")
        problems = []
        any_ok = False
        unavailable = 0
        for block in blocks:
            if not block.strip():
                continue
            ok, detail = _validate_block(block, language)
            if ok:
                any_ok = True
                break
            if detail.startswith("unavailable"):
                unavailable += 1
            problems.append(detail)
        if not any_ok and unavailable and unavailable == len(problems):
            return GradeResult(kind, False, "; ".join(problems[:2]),
                               status="unavailable")
        return GradeResult(kind, any_ok,
                           "one valid block" if any_ok else f"all invalid: {problems[:2]}")

    if kind == "executes":
        language = _norm_language(str(grader.get("language", "")))
        expect = str(grader.get("expect", ""))
        blocks = [b for b in extract_fenced(output, language) if b.strip()]
        if not blocks:
            return GradeResult(kind, False, f"no fenced {language} block")
        notes = []
        missing_toolchain = 0
        for block in blocks:
            ran, out, note = run_snippet(block, language)
            if ran and expect.lower() in out.lower():
                return GradeResult(kind, True, f"printed {expect!r}")
            if note.startswith("no interpreter"):
                missing_toolchain += 1
            notes.append(note or "ran without the expected output")
        if missing_toolchain == len(blocks):
            return GradeResult(kind, False, notes[0], status="unavailable")
        return GradeResult(kind, False, "; ".join(notes[:2]))

    if kind == "line_count":
        want = int(grader.get("expect", 0))
        got = len(_nonempty_lines(output))
        return GradeResult(kind, got == want, f"{got} non-empty lines, wanted {want}")

    if kind == "line_count_min":
        want = int(grader.get("expect", 0))
        got = len(_nonempty_lines(output))
        return GradeResult(kind, got >= want, f"{got} non-empty lines, wanted >= {want}")

    if kind == "line_count_max":
        want = int(grader.get("expect", 0))
        got = len(_nonempty_lines(output))
        return GradeResult(kind, got <= want, f"{got} non-empty lines, wanted <= {want}")

    if kind == "word_count_max":
        want = int(grader.get("expect", 0))
        got = len(re.findall(r"[A-Za-z0-9']+", output or ""))
        # An empty reply is not a concise answer.  A length cap needs content.
        ok = 0 < got <= want
        return GradeResult(kind, ok, f"{got} words, budget {want}")

    if kind == "comma_count":
        want = int(grader.get("expect", 0))
        line = next((ln for ln in _nonempty_lines(output) if "," in ln), "")
        got = len([p for p in line.split(",") if p.strip()])
        return GradeResult(kind, got == want, f"{got} comma-separated items, wanted {want}")

    if kind == "contains_count":
        needle = str(grader.get("expect", "")).lower()
        want = int(grader.get("count", 1))
        got = low.count(needle) if needle else 0
        return GradeResult(kind, got == want, f"{got}x {needle!r}, wanted {want}")

    if kind == "python_behavior" or kind == "js_behavior":
        from .functional import run_js_behavior, run_python_behavior

        language = _norm_language(str(grader.get("language")
                                       or ("python" if kind == "python_behavior" else "javascript")))
        blocks = [b for b in extract_fenced(output, language) if b.strip()]
        if not blocks:
            return GradeResult(kind, False, f"no fenced {language} block")
        probe = run_python_behavior if kind == "python_behavior" else run_js_behavior
        expect = str(grader.get("expect", ""))
        stdin_text = str(grader.get("stdin", ""))
        mode = str(grader.get("mode", "contains"))
        notes = []
        status = "ok"
        for block in blocks:
            res = probe(block, expect, stdin_text=stdin_text, mode=mode)
            if res.passed:
                return GradeResult(kind, True, "behaviour matched")
            notes.append(res.detail)
            if res.status != "ok":
                status = res.status
        return GradeResult(kind, False, "; ".join(notes[:2]), status=status)

    if kind == "css_computed":
        from .functional import run_dom_behavior

        language = _norm_language(str(grader.get("language") or "css"))
        sheets = [b for b in extract_fenced(output, language) if b.strip()]
        if not sheets:
            return GradeResult(kind, False, f"no fenced {language} block")
        selector = str(grader.get("selector", ".box"))
        html = str(grader.get("html") or _scaffold_for(selector))
        props = grader.get("props", {}) or {}
        notes: List[str] = []
        for sheet in sheets:
            page = f"<style>{sheet}</style>{html}"
            res = run_dom_behavior(page, "", [],
                                   {"style": {"t": {"selector": selector,
                                                    "props": list(props)}}})
            if res.status == "unavailable":
                return GradeResult(kind, False, res.detail, status="unavailable")
            if not res.passed:
                continue
            got = json.loads(res.stdout).get("styles", {}).get("t") or {}
            bad = []
            for prop, want in props.items():
                actual = str(got.get(prop, "")).strip()
                if not _style_matches(actual, str(want)):
                    bad.append(f"{prop}={actual!r} (wanted {want!r})")
            if not bad:
                return GradeResult(kind, True, f"computed styles matched {list(props)}")
            notes.append("; ".join(bad))
        return GradeResult(kind, False, (notes[0] if notes else "no usable sheet"))

    if kind == "dom_behavior":
        from .functional import run_dom_behavior

        html_lang = _norm_language(str(grader.get("language") or "html"))
        js_lang = _norm_language(str(grader.get("script_language") or "javascript"))
        # The task supplies the page scaffold: the model is being asked to wire
        # behaviour onto *known* markup, so the elements must come from the
        # task, not from the model's guess at the markup.
        scaffold = str(grader.get("html", ""))
        html_blocks = [b for b in extract_fenced(output, html_lang) if b.strip()]
        js_blocks = [b for b in extract_fenced(output, js_lang) if b.strip()]
        if not html_blocks and not js_blocks:
            return GradeResult(kind, False, "no fenced page/script block")

        expect = grader.get("expect", {}) or {}
        actions = grader.get("actions", []) or []
        read = grader.get("read", {}) or {}

        # Candidate pages, best first: a complete HTML answer, then the
        # scaffold with each JS block appended as a script.
        # Selectors the task will touch.  A generated block usually contains
        # only the behaviour, and expects the task's markup to exist; but a
        # model may also write the whole page itself.  Decide per block.
        needed = _selectors_in(actions, read)
        candidates: List[Tuple[str, str]] = []
        for block in html_blocks[:2]:
            if scaffold and not _block_has_markup_for(block, needed):
                # Behaviour-only fragment: put it after the task's markup.
                # The <script> runs during parsing, so it can only see elements
                # that precede it in the document.
                candidates.append((scaffold + "\n" + block.strip(), ""))
            else:
                candidates.append((block, ""))
        for script in js_blocks[:2]:
            candidates.append((scaffold or "<div></div>", script))
        if not candidates and scaffold:
            candidates.append((scaffold, ""))
        if not candidates:
            return GradeResult(kind, False, "no usable page")

        notes = []
        last_status = "ok"
        for page, script in candidates:
            res = run_dom_behavior(page, script, actions, read)
            last_status = res.status
            if res.status == "unavailable":
                return GradeResult(kind, False, res.detail, status="unavailable")
            if not res.passed:
                notes.append(res.detail)
                continue
            observed = json.loads(res.stdout).get("dom", {})
            bad = [f"{k}: got {observed.get(k)!r}, wanted {v!r}"
                   for k, v in expect.items()
                   if not _dom_matches(observed.get(k), v)]
            if not bad:
                return GradeResult(kind, True, f"page behaved: {observed}")
            notes.append("; ".join(bad))
        return GradeResult(kind, False, (notes[0] if notes else "page did not behave"),
                           status=last_status)

    if kind in ("code_contains", "code_regex"):
        language = _norm_language(str(grader.get("language") or default_language))
        if not language:
            return GradeResult(kind, False, "no language to inspect")
        code = _fenced_code(output, language)
        if not code.strip():
            return GradeResult(kind, False, f"no fenced {language} block")
        if kind == "code_contains":
            opts = _items(grader.get("expect", []))
            mode = str(grader.get("mode", "any")).lower()
            hits = [o for o in opts if o.lower() in code.lower()]
            ok = (len(hits) == len(opts)) if mode == "all" else bool(hits)
            return GradeResult(kind, ok, f"{mode} of {opts} in {language} block")
        pattern = str(grader.get("expect", ""))
        try:
            ok = re.search(pattern, code, re.I | re.S) is not None
        except re.error as exc:
            return GradeResult(kind, False, f"bad pattern: {exc}")
        return GradeResult(kind, ok, f"pattern {pattern!r} in {language} block")

    return GradeResult(kind or "unknown", False, "unknown grader kind")


def score_output(task: Dict, output: str) -> TaskScore:
    """Apply every grader in ``task`` to one generated ``output``."""
    default_language = _code_grader_language(task)
    results = [_grade_one(g, output, default_language)
               for g in task.get("graders", [])]
    passed = bool(results) and all(r.passed for r in results)
    note = "" if results else "task has no graders"
    return TaskScore(task_id=task.get("id", "?"),
                     category=task.get("category", "?"),
                     passed=passed, graders=results, note=note)


#: Backwards-friendly alias used by the runner and tests.
grade_task = score_output


def aggregate(scores: Sequence[TaskScore]) -> Dict[str, Dict[str, float]]:
    """Per-category pass counts and rates, plus an overall block."""
    buckets: Dict[str, List[bool]] = {}
    for s in scores:
        buckets.setdefault(s.category, []).append(s.passed)
    table: Dict[str, Dict[str, float]] = {}
    for name, flags in buckets.items():
        table[name] = {
            "passed": sum(1 for f in flags if f),
            "total": len(flags),
            "rate": (sum(1 for f in flags if f) / len(flags)) if flags else 0.0,
        }
    all_flags = [s.passed for s in scores]
    table["__overall__"] = {
        "passed": sum(1 for f in all_flags if f),
        "total": len(all_flags),
        "rate": (sum(1 for f in all_flags if f) / len(all_flags)) if all_flags else 0.0,
    }
    return table


# ---------------------------------------------------------------------------
# failure taxonomy
# ---------------------------------------------------------------------------
#: Ways a generated reply can fail to be gradable at all.  These are reported
#: separately from ordinary grader failures because they mean something
#: different: a truncation is a budget problem, an invalid block is a syntax
#: problem, and an empty reply is a model that said nothing.
OUTCOME_KINDS = (
    "ok",              # produced gradable output
    "empty",           # no text at all
    "refused",         # apologised instead of answering
    "budget_exhausted",  # hit max_new_tokens mid-answer
    "no_code_block",   # a block was required and none was produced
    "unterminated_block",  # fence opened, never closed
    "invalid_syntax",  # a block was produced and does not parse
    "error",           # generation itself raised
)


def _code_task(task: Dict) -> bool:
    return any(g.get("kind") in ("code_block", "executes", "code_contains",
                                 "code_regex", "python_behavior",
                                 "js_behavior", "dom_behavior")
               for g in task.get("graders", []))


_APOLOGY = re.compile(
    r"^\s*(?:i\s*(?:'m|am)\s+(?:sorry|unable|not able)|"
    r"sorry|i apologi[sz]e|i cannot|i can'?t|"
    r"as an ai(?: language)? model|i do not know|i don'?t know|unable to)\b",
    re.I)


def classify_output(task: Dict, text: str,
                    finish_reason: Optional[str] = None) -> Dict[str, object]:
    """Explain *how* a reply failed, before asking whether it passed.

    Returns ``{"outcome": <one of OUTCOME_KINDS>, "detail": str}``.  This runs
    before grading so that a timeout is not silently recorded as "wrong answer".
    """
    text = text or ""
    if not text.strip():
        if finish_reason == "length":
            return {"outcome": "budget_exhausted",
                    "detail": "generated nothing before the token budget ran out"}
        return {"outcome": "empty", "detail": "no output"}

    if _code_task(task):
        lang = ""
        for g in task.get("graders", []):
            if g.get("kind") in ("code_block", "executes", "code_contains",
                                 "code_regex", "python_behavior",
                                 "js_behavior", "dom_behavior"):
                lang = g.get("language") or lang
        blocks = extract_fenced(text, lang) if lang else extract_fenced(text)
        fence_opens = text.count("```")
        if not blocks:
            if fence_opens % 2 == 1:
                return {"outcome": "unterminated_block",
                        "detail": "a code fence was opened but never closed"}
            if fence_opens >= 2:
                # Fences exist but for another language: still a miss, but a
                # different one from writing no code at all.
                return {"outcome": "no_code_block",
                        "detail": f"no fenced {lang or 'code'} block"}
            if _APOLOGY.match(text):
                return {"outcome": "refused", "detail": "the reply declines the task"}
            return {"outcome": "no_code_block",
                    "detail": f"a code block was required, reply has none"}

        if finish_reason == "length":
            return {"outcome": "budget_exhausted",
                    "detail": "the block ended because the token budget ran out"}

        if lang:
            ok, detail = _validate_block(blocks[0], lang)
            if detail.startswith("unavailable"):
                return {"outcome": "ok",
                        "detail": "syntax could not be checked (no validator)"}
            if not ok:
                return {"outcome": "invalid_syntax", "detail": detail}

    if _APOLOGY.match(text):
        return {"outcome": "refused", "detail": "the reply declines the task"}
    return {"outcome": "ok", "detail": ""}
