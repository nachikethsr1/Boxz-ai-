"""Checkpoint selection that loss is not allowed to decide.

The rule
--------
**Loss may veto; loss may never select.**

That is not a stylistic preference. It is the measured lesson of G1:

    step 1500  SFT-val 5.7228   probes 1/9   next-token 0.2765   <- v3
    G1 "best"  SFT-val 7.8717   probes 0/9   next-token 0.0570   <- selected

The trainer's rule was "save when pretraining validation loss improves".  It
improved -- from 5.7171 to 2.5369 -- and the checkpoint it chose had lost 79% of
its next-token accuracy and every probe it had.  A model that gets steadily
better at predicting the training distribution it is being fed can get steadily
worse at everything it was evaluated on.  Validation loss, as computed by this
trainer (``boxz/training/trainer.py``), is the average loss on the validation
split of the *same corpus*, so it measures "fit to the mixture", not "fit to the
task".

So selection requires **all** of:

1. no regression beyond a threshold in *each* metric family, kept separate:
   * language-modelling (val loss / next-token accuracy)
   * instruction-following (probe passes)
   * functional coding (suite 3a and 3a1, per category)
2. an explicit improvement in at least one family, so a run that regresses
   nothing but also improves nothing does not "win" by default
3. a non-degenerate output check, because G1's winner emitted ``var var var``

Thresholds and their rationale
------------------------------
Every threshold below is a *tolerance on regression*, not a claim of achievement.
None of these numbers say the 90% gates from the Phase 3A design are reachable;
no run in this project has ever scored above 1/9 probes.  The defaults are
deliberately loose because the measurement resolution is coarse: the probe set
has 9 items, so one item is 11.1 percentage points. Suite categories are much
larger than that -- 3a has nine categories of 50-53 tasks, 3a1 has 18/16/15/11 --
so the smallest category anywhere holds 11 tasks and one task moves it by
9.09 pp.

=========================  =========  ===========================================
threshold                  default    rationale
=========================  =========  ===========================================
probe_passes_drop          0          one probe is 11.1 pp of a 9-item set; any
                                      loss is a real signal, there is no noise
                                      budget worth tolerating at n=9
next_token_drop_pp         5.0        historical spread across four v3 runs was
                                      0.2765 x4 (identical seed-free eval), so
                                      5 pp on a 0-1 scale is well outside any
                                      observed variance
suite_pass_rate_drop_pp    3.0        3 pp of 514 tasks = 15.4 tasks. Wilson
                                      95% CI half-width on 514 tasks is 1.26 pp
                                      at a 2% pass rate and 1.91 pp at 5%, so
                                      3 pp clears sampling noise for the
                                      aggregate. It is a noise floor, NOT a
                                      per-category test: 3 pp of an 11-task
                                      category is 0.33 tasks, which is why
                                      category_fail_regression exists.
category_fail_regression   2          allow at most 2 categories to worsen, so a
                                      single thin category cannot veto a run on
                                      its own
=========================  =========  ===========================================

Loss treatment
--------------
``loss`` is accepted only as a **veto**: if validation loss rises by more than
``loss_veto_pp`` relative to the baseline, the checkpoint is rejected.  A fall in
loss never selects a checkpoint and never offsets a regression elsewhere.

The missing v3 checkpoint
-------------------------
The baseline this run would be compared against (the v3 SFT checkpoint) does not
exist in this repository -- ``checkpoints/`` holds G1 registry metadata and no v3
weights.  Rather than invent a baseline, comparison against it returns
:attr:`Status.UNVERIFIABLE` and that state propagates to the decision.  A run
whose baseline cannot be measured cannot be *selected*; it can only be reported.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

__all__ = ["Status", "Thresholds", "Metrics", "Decision", "CheckpointGate",
           "evaluate_candidate", "compare_checkpoints", "load_metrics",
           "unverifiable_baseline"]


class Status(str, Enum):
    """Outcome of a gate evaluation."""

    SELECTED = "selected"          # improves, regresses nothing beyond tolerance
    REJECTED = "rejected"          # regresses beyond tolerance in some family
    NO_IMPROVEMENT = "no_improvement"  # acceptable but nothing got better
    UNVERIFIABLE = "unverifiable"  # baseline absent; no claim is possible
    INVALID = "invalid"            # metrics malformed or degenerate output


@dataclass(frozen=True)
class Thresholds:
    """Regression tolerances. All are *tolerances*, never targets."""

    probe_passes_drop: int = 0
    next_token_drop_pp: float = 5.0
    suite_pass_rate_drop_pp: float = 3.0
    category_fail_regression: int = 2
    loss_veto_pp: float = 15.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "probe_passes_drop": self.probe_passes_drop,
            "next_token_drop_pp": self.next_token_drop_pp,
            "suite_pass_rate_drop_pp": self.suite_pass_rate_drop_pp,
            "category_fail_regression": self.category_fail_regression,
            "loss_veto_pp": self.loss_veto_pp,
        }


@dataclass
class Metrics:
    """One checkpoint's measurements, with families deliberately separate.

    Nothing here is derived from anything else. ``loss`` is not an input to any
    selection decision except as a veto.
    """

    name: str
    sft_val_loss: Optional[float] = None
    next_token_accuracy: Optional[float] = None
    probe_passes: Optional[int] = None
    probe_total: int = 9
    suite_pass_rate: Optional[float] = None
    suite_total: Optional[int] = None
    category_pass_rate: Dict[str, float] = field(default_factory=dict)
    #: Fraction of generation samples that were degenerate (e.g. repeated token).
    degenerate_rate: Optional[float] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Metrics":
        known = {f for f in cls.__dataclass_fields__}     # type: ignore[attr-defined]
        return cls(**{k: v for k, v in (data or {}).items() if k in known})

    def available_families(self) -> List[str]:
        fams = []
        if self.sft_val_loss is not None or self.next_token_accuracy is not None:
            fams.append("language")
        if self.probe_passes is not None:
            fams.append("instruction")
        if self.suite_pass_rate is not None or self.category_pass_rate:
            fams.append("coding")
        return fams

    def has_any_measurement(self) -> bool:
        return bool(self.available_families())


@dataclass
class Decision:
    status: Status
    reasons: List[str] = field(default_factory=list)
    regressions: List[str] = field(default_factory=list)
    improvements: List[str] = field(default_factory=list)
    #: Whether the decision is permitted to *select* a checkpoint at all.
    selectable: bool = False
    thresholds: Optional[Thresholds] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "selectable": self.selectable,
            "reasons": self.reasons,
            "regressions": self.regressions,
            "improvements": self.improvements,
            "thresholds": self.thresholds.to_dict() if self.thresholds else None,
        }


def unverifiable_baseline(name: str = "v3-sft") -> Decision:
    """The honest result when the baseline weights are gone.

    ``checkpoints/`` in this repository contains no v3 weights -- they were lost
    with the environment reset. Historical *scores* survive in
    ``reports/neural/index.jsonl`` but a score without weights cannot be
    re-measured, and a checkpoint cannot be selected against a number whose
    provenance cannot be re-checked in the same run.
    """
    return Decision(
        status=Status.UNVERIFIABLE,
        selectable=False,
        reasons=[
            f"baseline checkpoint {name!r} is absent from checkpoints/; the "
            f"original v3 weights were lost with the environment reset",
            "historical scores exist in reports/neural/index.jsonl but cannot "
            "be re-measured without weights, so no comparison is verified",
            "this run may be REPORTED but not SELECTED",
        ],
    )


def _validate(m: Metrics) -> List[str]:
    """Structural problems that make a decision impossible."""
    problems = []
    if not m.has_any_measurement():
        problems.append(f"{m.name}: no metric family present")
    if m.probe_passes is not None and not (0 <= m.probe_passes <= m.probe_total):
        problems.append(
            f"{m.name}: probe_passes {m.probe_passes} outside 0..{m.probe_total}")
    if m.suite_pass_rate is not None and not (0.0 <= m.suite_pass_rate <= 1.0):
        problems.append(f"{m.name}: suite_pass_rate {m.suite_pass_rate} outside 0..1")
    for cat, rate in (m.category_pass_rate or {}).items():
        if not (0.0 <= float(rate) <= 1.0):
            problems.append(f"{m.name}: category {cat!r} rate {rate} outside 0..1")
    for field_name in ("sft_val_loss", "next_token_accuracy"):
        value = getattr(m, field_name)
        if value is not None and (value != value or value in (float("inf"), float("-inf"))):
            problems.append(f"{m.name}: {field_name} is not finite ({value})")
    return problems


def compare_checkpoints(candidate: Metrics, baseline: Metrics,
                        thresholds: Optional[Thresholds] = None) -> Decision:
    """Decide whether ``candidate`` may be selected over ``baseline``.

    Regressions are checked **per family, independently**; no family's
    improvement can offset another family's regression. Loss is a veto only.
    """
    th = thresholds or Thresholds()
    reasons: List[str] = []
    regressions: List[str] = []
    improvements: List[str] = []

    problems = _validate(candidate) + _validate(baseline)
    if problems:
        return Decision(Status.INVALID, reasons=problems, selectable=False,
                        thresholds=th)

    if candidate.degenerate_rate is not None and candidate.degenerate_rate > 0.10:
        return Decision(
            Status.REJECTED, selectable=False, thresholds=th,
            reasons=[f"degenerate output rate {candidate.degenerate_rate:.1%} "
                     f"> 10%: G1's selected checkpoint emitted 'var var var'"],
            regressions=["degenerate output"])

    # --- instruction family ------------------------------------------------
    if candidate.probe_passes is not None and baseline.probe_passes is not None:
        drop = baseline.probe_passes - candidate.probe_passes
        if drop > th.probe_passes_drop:
            regressions.append(
                f"instruction: probes {baseline.probe_passes}/{baseline.probe_total}"
                f" -> {candidate.probe_passes}/{candidate.probe_total} "
                f"(drop {drop} > allowed {th.probe_passes_drop})")
        elif candidate.probe_passes > baseline.probe_passes:
            improvements.append(
                f"instruction: probes {baseline.probe_passes}"
                f" -> {candidate.probe_passes}")

    # --- language family ---------------------------------------------------
    if (candidate.next_token_accuracy is not None
            and baseline.next_token_accuracy is not None):
        drop_pp = (baseline.next_token_accuracy
                   - candidate.next_token_accuracy) * 100
        if drop_pp > th.next_token_drop_pp:
            regressions.append(
                f"language: next-token {baseline.next_token_accuracy:.4f} -> "
                f"{candidate.next_token_accuracy:.4f} "
                f"(drop {drop_pp:.1f} pp > allowed {th.next_token_drop_pp} pp)")
        elif candidate.next_token_accuracy > baseline.next_token_accuracy:
            improvements.append(
                f"language: next-token {baseline.next_token_accuracy:.4f} -> "
                f"{candidate.next_token_accuracy:.4f}")

    # --- coding family -----------------------------------------------------
    if candidate.suite_pass_rate is not None and baseline.suite_pass_rate is not None:
        drop_pp = (baseline.suite_pass_rate - candidate.suite_pass_rate) * 100
        if drop_pp > th.suite_pass_rate_drop_pp:
            regressions.append(
                f"coding: suite {baseline.suite_pass_rate:.1%} -> "
                f"{candidate.suite_pass_rate:.1%} "
                f"(drop {drop_pp:.1f} pp > allowed {th.suite_pass_rate_drop_pp} pp)")
        elif candidate.suite_pass_rate > baseline.suite_pass_rate:
            improvements.append(
                f"coding: suite {baseline.suite_pass_rate:.1%} -> "
                f"{candidate.suite_pass_rate:.1%}")

    if candidate.category_pass_rate and baseline.category_pass_rate:
        worse = []
        for cat, base in baseline.category_pass_rate.items():
            cand = candidate.category_pass_rate.get(cat)
            if cand is None:
                continue
            if (float(base) - float(cand)) * 100 > th.suite_pass_rate_drop_pp:
                worse.append(cat)
        if len(worse) > th.category_fail_regression:
            regressions.append(
                f"coding: {len(worse)} categories regressed beyond "
                f"{th.suite_pass_rate_drop_pp:.1f} pp (allowed "
                f"{th.category_fail_regression}): {', '.join(sorted(worse))}")

    # --- loss: veto only ---------------------------------------------------
    if candidate.sft_val_loss is not None and baseline.sft_val_loss:
        rel = ((candidate.sft_val_loss - baseline.sft_val_loss)
               / baseline.sft_val_loss) * 100
        if rel > th.loss_veto_pp:
            regressions.append(
                f"loss veto: SFT-val {baseline.sft_val_loss:.4f} -> "
                f"{candidate.sft_val_loss:.4f} (+{rel:.1f}% > allowed "
                f"{th.loss_veto_pp:.0f}%)")
        elif rel < 0:
            # recorded for the record, NEVER as justification for selection
            reasons.append(
                f"loss improved {rel:.1f}% -- recorded only; loss cannot select "
                f"a checkpoint")

    if regressions:
        return Decision(Status.REJECTED, selectable=False, thresholds=th,
                        reasons=reasons + ["regression in a protected family"],
                        regressions=regressions, improvements=improvements)

    if not improvements:
        return Decision(
            Status.NO_IMPROVEMENT, selectable=False, thresholds=th,
            reasons=reasons + ["no family improved; nothing selects this checkpoint"],
            improvements=[])

    if not (candidate.available_families() and baseline.available_families()):
        return Decision(Status.INVALID, selectable=False, thresholds=th,
                        reasons=reasons + ["no family measured on one side"])

    return Decision(Status.SELECTED, selectable=True, thresholds=th,
                    reasons=reasons + ["no protected family regressed; at least "
                                       "one family improved"],
                    improvements=improvements)


@dataclass
class CheckpointGate:
    """Sequential gate over a list of checkpoints, keeping the best so far."""

    thresholds: Thresholds = field(default_factory=Thresholds)
    baseline: Optional[Metrics] = None
    history: List[Dict[str, Any]] = field(default_factory=list)

    def evaluate(self, candidate: Metrics) -> Decision:
        if self.baseline is None:
            decision = unverifiable_baseline("v3-sft")
            self.history.append({"candidate": candidate.name,
                                 "decision": decision.to_dict()})
            return decision
        decision = compare_checkpoints(candidate, self.baseline, self.thresholds)
        self.history.append({"candidate": candidate.name,
                             "decision": decision.to_dict()})
        if decision.status is Status.SELECTED:
            self.baseline = candidate
        return decision

    def best(self) -> Optional[Metrics]:
        return self.baseline

    def save(self, path: "str | Path") -> None:
        Path(path).write_text(json.dumps(
            {"thresholds": self.thresholds.to_dict(),
             "baseline": self.baseline.__dict__ if self.baseline else None,
             "history": self.history}, indent=2), encoding="utf-8")


def load_metrics(path: "str | Path") -> Metrics:
    """Load one metrics record (JSON object, or JSONL's first matching row)."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            return Metrics.from_dict(json.loads(stripped))
        except json.JSONDecodeError:
            pass
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if row.get("name") == p.stem:
            return Metrics.from_dict(row)
    raise ValueError(f"{p}: no metrics object found")


def evaluate_candidate(candidate: Metrics, baseline: Optional[Metrics],
                       thresholds: Optional[Thresholds] = None) -> Decision:
    """Convenience wrapper: absent baseline yields UNVERIFIABLE, never a guess."""
    if baseline is None or not baseline.has_any_measurement():
        return unverifiable_baseline(baseline.name if baseline else "v3-sft")
    return compare_checkpoints(candidate, baseline, thresholds)
