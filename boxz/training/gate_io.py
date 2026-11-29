"""Adapters that turn recorded evaluation artefacts into gate ``Metrics``.

Why this exists
---------------
``boxz/training/gate.py`` can decide whether a checkpoint is selectable, but it
had no way to obtain a ``Metrics`` object from anything this project actually
produces, so it was unusable outside its own tests.

The two artefacts that do exist are:

* ``reports/neural/index.jsonl`` -- one row per neural benchmark run, with
  ``probe_accuracy``, ``next_token_accuracy``, ``val_loss``.
* ``reports/suite3a/*.json`` (and the 3a1 equivalents) -- capability-suite
  results with per-task pass/fail.

Neither alone fills ``Metrics``.  This module joins them, and it is deliberately
strict about what it will claim:

* a missing field stays ``None`` rather than becoming ``0.0``, because the gate
  treats "not measured" and "measured as zero" differently -- and 0.0 would look
  like a catastrophic regression;
* a probe accuracy is converted to integer passes against the *recorded* n, so
  ``1/9`` is never silently rounded to ``0``;
* conflicting records for one checkpoint raise rather than being averaged.

Nothing here evaluates a model, trains anything, or writes a report.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .gate import Metrics

__all__ = ["load_neural_row", "load_neural_metrics", "load_suite_row",
           "probe_counts", "join_metrics", "gate_report", "GateIOError"]


class GateIOError(ValueError):
    """Raised when recorded artefacts cannot be turned into honest metrics."""


# ---------------------------------------------------------------------------
# neural benchmark records
# ---------------------------------------------------------------------------
def _rows(index_path: Path) -> List[Dict[str, Any]]:
    if not index_path.exists():
        raise GateIOError(f"neural index not found: {index_path}")
    rows: List[Dict[str, Any]] = []
    for line in index_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _match(rows: Iterable[Dict[str, Any]], checkpoint: Optional[str],
           name: Optional[str]) -> List[Dict[str, Any]]:
    out = []
    for row in rows:
        if checkpoint is not None and row.get("checkpoint") == checkpoint:
            out.append(row)
        elif name is not None and (row.get("checkpoint") or "").endswith(name):
            out.append(row)
    return out


def load_neural_row(checkpoint: str, index_path: "str | Path" =
                    "reports/neural/index.jsonl") -> Dict[str, Any]:
    """The recorded benchmark row for ``checkpoint``.

    Raises if absent, and if several *disagreeing* rows exist.  Multiple
    identical rows are fine (the historical v3 checkpoint was measured four
    times with identical results); silent averaging is not.
    """
    path = Path(index_path)
    matches = _match(_rows(path), checkpoint, None)
    if not matches:
        raise GateIOError(f"{checkpoint!r} has no row in {path}")
    fields = ("next_token_accuracy", "probe_accuracy", "val_loss")
    distinct = {tuple(row.get(f) for f in fields) for row in matches}
    if len(distinct) > 1:
        raise GateIOError(
            f"{checkpoint!r} has {len(matches)} rows in {path} that disagree on "
            f"{fields}: {sorted(distinct)}. Refusing to pick one or average them.")
    return matches[-1]


def probe_counts(row: Dict[str, Any], probe_total: int = 9) -> Optional[int]:
    """Convert a recorded probe accuracy into an integer pass count.

    ``0.1111`` on a nine-probe set is one pass, not zero.  Rounding down would
    turn the historical v3 result (1/9) into a total failure and make the gate's
    own regression test meaningless.
    """
    acc = row.get("probe_accuracy")
    if acc is None:
        return None
    passes = int(round(float(acc) * probe_total))
    if passes < 0 or passes > probe_total:
        raise GateIOError(
            f"probe_accuracy {acc!r} implies {passes} passes of {probe_total}")
    # the recorded accuracy must be consistent with an integer pass count
    if abs(passes / probe_total - float(acc)) > 0.02:
        raise GateIOError(
            f"probe_accuracy {acc!r} is not consistent with {passes}/{probe_total}")
    return passes


def load_neural_metrics(checkpoint: str,
                        index_path: "str | Path" = "reports/neural/index.jsonl",
                        name: Optional[str] = None,
                        probe_total: int = 9) -> Metrics:
    """A ``Metrics`` object carrying only the language + instruction families."""
    row = load_neural_row(checkpoint, index_path)
    return Metrics(
        name=name or checkpoint,
        sft_val_loss=row.get("val_loss"),
        next_token_accuracy=row.get("next_token_accuracy"),
        probe_passes=probe_counts(row, probe_total),
        probe_total=probe_total,
    )


# ---------------------------------------------------------------------------
# capability-suite records
# ---------------------------------------------------------------------------
def load_suite_row(path: "str | Path") -> Dict[str, Any]:
    """Load one suite result file and validate its shape.

    Accepted shapes: ``{"tasks": [...], "passed": int, "total": int}`` or a
    ``{"categories": {name: {"passed": p, "total": t}}}`` mapping.
    """
    p = Path(path)
    if not p.exists():
        raise GateIOError(f"suite record not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise GateIOError(f"{p}: expected a JSON object")
    return data


def _suite_rates(data: Dict[str, Any]) -> Tuple[Optional[float], Optional[int],
                                                Dict[str, float]]:
    """(overall pass rate, total tasks, per-category pass rates)."""
    cats: Dict[str, float] = {}
    raw_cats = data.get("categories") or {}
    for name, row in raw_cats.items():
        if isinstance(row, dict) and row.get("total"):
            cats[name] = float(row["passed"]) / float(row["total"])
        elif isinstance(row, dict) and "pass_rate" in row:
            cats[name] = float(row["pass_rate"])

    passed, total = data.get("passed"), data.get("total")
    if passed is None or total is None:
        tasks = data.get("tasks")
        if isinstance(tasks, list) and tasks:
            total = len(tasks)
            passed = sum(1 for t in tasks if t.get("passed"))
    if total:
        return float(passed) / float(total), int(total), cats
    return None, None, cats


def join_metrics(checkpoint: str,
                 neural_index: "str | Path" = "reports/neural/index.jsonl",
                 suite_3a: Optional["str | Path"] = None,
                 suite_3a1: Optional["str | Path"] = None,
                 name: Optional[str] = None,
                 probe_total: int = 9) -> Metrics:
    """Join the neural and suite records for one checkpoint.

    Families are kept separate and any that is absent stays ``None``.  A gate
    decision made on a partial record must be able to say so.
    """
    m = load_neural_metrics(checkpoint, neural_index, name=name,
                            probe_total=probe_total)

    rates, totals, cats = [], [], {}
    for path in (suite_3a, suite_3a1):
        if path is None:
            continue
        rate, total, c = _suite_rates(load_suite_row(path))
        if rate is not None:
            rates.append(rate)
            totals.append(total)
        cats.update(c)

    if rates:
        # Weighted by task count, so the 454-task suite dominates the 60-task one
        # while the categories stay separately visible for the category rule.
        m.suite_pass_rate = sum(r * t for r, t in zip(rates, totals)) / sum(totals)
        m.suite_total = sum(totals)
    if cats:
        m.category_pass_rate = cats
    return m


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
def gate_report(candidates: Iterable[str],
                baseline: Optional[str] = None,
                neural_index: "str | Path" = "reports/neural/index.jsonl",
                thresholds=None) -> Dict[str, Any]:
    """Run the gate over recorded checkpoints and return a JSON-able summary.

    Read-only: consumes the benchmark index, writes nothing.  When ``baseline``
    is absent or unmeasurable the decision is UNVERIFIABLE, never a pass.
    """
    from .gate import Thresholds, compare_checkpoints, evaluate_candidate

    base = None
    if baseline:
        try:
            base = load_neural_metrics(baseline, neural_index)
        except GateIOError as exc:
            base = None
            base_error = str(exc)
        else:
            base_error = None
    else:
        base_error = "no baseline checkpoint supplied"

    decisions = []
    for ckpt in candidates:
        try:
            cand = load_neural_metrics(ckpt, neural_index)
        except GateIOError as exc:
            decisions.append({"checkpoint": ckpt, "status": "unmeasurable",
                              "error": str(exc)})
            continue
        decision = evaluate_candidate(cand, base, thresholds)
        decisions.append({"checkpoint": ckpt,
                          "metrics": {
                              "next_token_accuracy": cand.next_token_accuracy,
                              "probe_passes": cand.probe_passes,
                              "probe_total": cand.probe_total,
                              "sft_val_loss": cand.sft_val_loss},
                          "decision": decision.to_dict()})
    return {
        "baseline": baseline,
        "baseline_error": base_error,
        "thresholds": (thresholds or Thresholds()).to_dict(),
        "decisions": decisions,
        "selectable": [d["checkpoint"] for d in decisions
                       if d.get("decision", {}).get("selectable")],
    }
