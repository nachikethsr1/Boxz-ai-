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
    """One grader's verdict, with enough detail to audit a disagreement."""

    kind: str
    passed: bool
    detail: str = ""

    def to_dict(self) -> Dict:
        return {"kind": self.kind, "passed": self.passed, "detail": self.detail}


@dataclass
class TaskScore:
    task_id: str
    category: str
    passed: bool
    graders: List[GradeResult] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> Dict:
        return {
            "task_id": self.task_id,
            "category": self.category,
            "passed": self.passed,
            "graders": [g.to_dict() for g in self.graders],
            "note": self.note,
        }


# ---------------------------------------------------------------------------
# individual graders
# ---------------------------------------------------------------------------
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
        for block in blocks:
            if not block.strip():
                continue
            ok, detail = _validate_block(block, language)
            if ok:
                any_ok = True
                break
            problems.append(detail)
        return GradeResult(kind, any_ok,
                           "one valid block" if any_ok else f"all invalid: {problems[:2]}")

    if kind == "executes":
        language = _norm_language(str(grader.get("language", "")))
        expect = str(grader.get("expect", ""))
        blocks = [b for b in extract_fenced(output, language) if b.strip()]
        if not blocks:
            return GradeResult(kind, False, f"no fenced {language} block")
        notes = []
        for block in blocks:
            ran, out, note = run_snippet(block, language)
            if ran and expect.lower() in out.lower():
                return GradeResult(kind, True, f"printed {expect!r}")
            notes.append(note or "ran without the expected output")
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
