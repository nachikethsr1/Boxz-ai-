"""Score breakdowns for the Phase 3A suite.

A single pass/fail number hides *why* a model failed.  "The code did not parse"
and "the code parsed but clicked the wrong element" are different failures and
need different fixes, so every grader is tagged with the capability it measures.

The five dimensions
-------------------
``syntax``
    Did the model produce something well-formed at all?  Measured only by
    ``code_block`` -- a fenced block of the requested language that passes the
    project's syntax validator.
``semantic``
    Did it contain the construct the question asked for?  ``code_contains``,
    ``contains``, ``contains_any``, ``contains_all``, ``regex``.
``functional``
    Did the code actually *behave* correctly?  ``executes``, ``python_behavior``,
    ``js_behavior``, ``dom_behavior``, ``css_computed``.
``instruction``
    Did it obey the shape of the request -- length limits, line counts,
    forbidden phrases?  ``not_contains``, ``line_count*``, ``word_count_max``,
    ``comma_count``, ``contains_count``.
``composition``
    Did separate features work *together*?  Only meaningful for multi-step
    tasks; scored as the task's overall verdict for tasks flagged
    ``composition=True``, because "the pieces connect" is exactly "all of the
    pieces passed at once".

A grader that could not run -- no browser harness, no interpreter -- is reported
as ``unavailable`` and is **excluded from the denominator**, never counted as a
pass or a fail.  Silence must not flatter a model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

__all__ = ["DIMENSIONS", "DIMENSION_OF", "WilsonInterval", "wilson",
           "dimension_of", "DimensionReport", "build_dimension_report"]

#: Order matters: this is the order reports and tables use.
DIMENSIONS = ("syntax", "semantic", "functional", "instruction", "composition")

#: Grader kind -> the capability it measures.
DIMENSION_OF: Dict[str, str] = {
    # syntax only
    "code_block": "syntax",
    # content / understanding
    "code_contains": "semantic",
    "code_regex": "semantic",
    "contains": "semantic",
    "contains_any": "semantic",
    "contains_all": "semantic",
    "regex": "semantic",
    # behavioural
    "executes": "functional",
    "python_behavior": "functional",
    "js_behavior": "functional",
    "dom_behavior": "functional",
    "css_computed": "functional",
    # request shape
    "not_contains": "instruction",
    "line_count": "instruction",
    "line_count_min": "instruction",
    "line_count_max": "instruction",
    "word_count_max": "instruction",
    "comma_count": "instruction",
    "contains_count": "instruction",
}


def dimension_of(kind: str) -> str:
    """Dimension for a grader kind; unknown kinds are ``semantic`` by default.

    Failing closed here would be wrong -- an unknown kind already fails the
    grader -- so the tag only decides where a failure is *reported*.
    """
    return DIMENSION_OF.get(kind, "semantic")


# ---------------------------------------------------------------------------
# uncertainty
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WilsonInterval:
    """A 95% Wilson score interval for a proportion.

    Wilson is used rather than the textbook normal approximation because the
    normal approximation produces nonsense near 0% and 100% -- which is exactly
    where a small model's scores live.  With 50 tasks a 0/50 result is reported
    as 0.0% [0.0%, 7.1%], not 0.0% +- 0.0%.
    """

    low: float
    high: float
    centre: float
    n: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "low": round(self.low, 4),
            "high": round(self.high, 4),
            "centre": round(self.centre, 4),
            "n": self.n,
            "width_pp": round((self.high - self.low) * 100, 2),
        }


def wilson(passed: int, total: int, z: float = 1.959963985) -> WilsonInterval:
    """95% Wilson interval for ``passed`` out of ``total``."""
    if total <= 0:
        return WilsonInterval(0.0, 0.0, 0.0, 0)
    p = passed / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    margin = (z / denom) * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return WilsonInterval(max(0.0, centre - margin), min(1.0, centre + margin), centre, total)


# ---------------------------------------------------------------------------
# per-dimension tally
# ---------------------------------------------------------------------------
@dataclass
class Tally:
    passed: int = 0
    total: int = 0
    unavailable: int = 0

    def add(self, passed: bool, available: bool = True) -> None:
        if not available:
            self.unavailable += 1
            return
        self.total += 1
        if passed:
            self.passed += 1

    @property
    def rate(self) -> Optional[float]:
        return (self.passed / self.total) if self.total else None

    def to_dict(self, with_interval: bool = True) -> Dict[str, object]:
        d: Dict[str, object] = {
            "passed": self.passed,
            "total": self.total,
            "unavailable": self.unavailable,
            "rate": None if self.rate is None else round(self.rate, 4),
        }
        if with_interval and self.total:
            d["ci95"] = wilson(self.passed, self.total).to_dict()
        return d


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
@dataclass
class DimensionReport:
    """Dimension tallies for one category, or for the suite as a whole."""

    tallies: Dict[str, Tally] = field(
        default_factory=lambda: {d: Tally() for d in DIMENSIONS})
    tasks: int = 0

    def add_task(self, task: Dict, grader_results: Sequence, passed: bool) -> None:
        """Fold one task's grader verdicts into the tallies.

        ``grader_results`` are :class:`boxz.eval.suite3a.scoring.GradeResult`
        objects.  A ``status`` of ``"unavailable"`` is excluded rather than
        counted as a failure.
        """
        self.tasks += 1
        for g in grader_results:
            available = getattr(g, "status", "ok") != "unavailable"
            self.tallies[dimension_of(g.kind)].add(bool(g.passed), available)
        if task.get("composition"):
            # Composition is the conjunction: every feature worked together.
            self.tallies["composition"].add(bool(passed), True)

    def merge(self, other: "DimensionReport") -> None:
        self.tasks += other.tasks
        for name, tally in other.tallies.items():
            mine = self.tallies[name]
            mine.passed += tally.passed
            mine.total += tally.total
            mine.unavailable += tally.unavailable

    def to_dict(self) -> Dict[str, object]:
        out: Dict[str, object] = {"tasks": self.tasks}
        for name in DIMENSIONS:
            t = self.tallies[name]
            if t.total or t.unavailable:
                out[name] = t.to_dict()
        return out

    def headline(self) -> Dict[str, Optional[float]]:
        return {name: self.tallies[name].rate for name in DIMENSIONS}


def build_dimension_report(rows: Iterable[Dict]) -> DimensionReport:
    """Build a report from runner result rows.

    Each row needs ``category``, ``passed``, ``graders`` (list of dicts with
    ``kind``/``passed``/``status``) and optionally ``composition``.  This shape
    is what :func:`boxz.eval.suite3a.runner._build_report` writes, so a saved
    report can be re-analysed without re-running the model.
    """
    from .scoring import GradeResult

    report = DimensionReport()
    for row in rows:
        graders = [
            GradeResult(kind=g.get("kind", ""), passed=bool(g.get("passed")),
                        status=g.get("status", "ok"), detail=g.get("detail", ""))
            for g in row.get("graders", [])
        ]
        report.add_task(row, graders, bool(row.get("passed")))
    return report


def summarise_categories(rows: Iterable[Dict]) -> Dict[str, Dict[str, object]]:
    """Per-category pass counts with 95% intervals, plus per-dimension rates."""
    rows = list(rows)
    buckets: Dict[str, List[Dict]] = {}
    for r in rows:
        buckets.setdefault(r.get("category", "?"), []).append(r)

    out: Dict[str, Dict[str, object]] = {}
    overall = DimensionReport()
    for name in sorted(buckets):
        items = buckets[name]
        passed = sum(1 for r in items if r.get("passed"))
        dims = build_dimension_report(items)
        overall.merge(dims)
        out[name] = {
            "passed": passed,
            "total": len(items),
            "rate": round(passed / len(items), 4) if items else 0.0,
            "ci95": wilson(passed, len(items)).to_dict(),
            "dimensions": dims.to_dict(),
        }
    all_passed = sum(1 for r in rows if r.get("passed"))
    out["__overall__"] = {
        "passed": all_passed,
        "total": len(rows),
        "rate": round(all_passed / len(rows), 4) if rows else 0.0,
        "ci95": wilson(all_passed, len(rows)).to_dict(),
        "dimensions": overall.to_dict(),
    }
    return out
