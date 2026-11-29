"""Guarding neural-only scores against every non-neural contributor.

Requirement: a template, a router, a retrieval step, or an external generator
must not be able to contribute to a number labelled "neural".

The defence is structural, not documentary.  Three mechanisms:

1. **A generation source is declared up front and is immutable.**  Every run
   names exactly one *subject* (``neural`` | ``template`` | ``router`` |
   ``engine`` | ``retrieval`` | ``external``).  Non-neural subjects are marked
   ``counts_as_neural = False`` and carry a mandatory warning in the report.

2. **The neural runner never touches a generator that can answer for the
   model.**  It calls ``generate_ids`` on a loaded checkpoint.  ``ChatEngine``
   is banned, and ``assert_neural_subject`` fails if any of its tool attributes
   are switched on.

3. **Every generated token must be traceable to the checkpoint.**  Before
   scoring, the model file's sha256 is recorded in the report; a run whose
   subject is ``neural`` but whose model hash is null is rejected at report
   build time.

``validate_report`` is the enforcement point: it can be called on any saved
report, including one written by an older version of the suite, and it refuses
the report if the bookkeeping is inconsistent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

__all__ = [
    "SUBJECTS",
    "NEURAL_ONLY_KINDS",
    "NON_NEURAL_KINDS",
    "Subject",
    "ProvenanceError",
    "assert_neural_subject",
    "validate_report",
    "forbid_non_neural_paths",
]

#: Every legitimate origin for a graded output.  Only ``neural`` may be
#: reported as model capability.
SUBJECTS = ("neural", "template", "router", "engine", "retrieval", "external")

#: Report ``kind`` values that mean "these were the model's own tokens".
NEURAL_ONLY_KINDS = frozenset({"neural"})

#: Everything else is a comparator or a demonstration.  It may be reported as
#: context; it may never be reported as the model's score.
NON_NEURAL_KINDS = frozenset(SUBJECTS) - NEURAL_ONLY_KINDS


class ProvenanceError(ValueError):
    """Raised when a report claims neural evidence it cannot have produced."""


#: Attributes on ``ChatEngine`` that substitute a deterministic answer for the
#: model's own.  If any is enabled while claiming a neural run, the run is not
#: neural.
_ENGINE_SWITCHES = ("use_tools", "use_kv_cache")


@dataclass(frozen=True)
class Subject:
    """The declared origin of a graded output."""

    kind: str
    counts_as_neural: bool = field(init=False)
    warning: str = field(init=False)

    def __post_init__(self) -> None:
        if self.kind not in SUBJECTS:
            raise ProvenanceError(
                f"unknown subject {self.kind!r}; expected one of {SUBJECTS}")
        object.__setattr__(self, "counts_as_neural", self.kind in NEURAL_ONLY_KINDS)
        if self.counts_as_neural:
            object.__setattr__(self, "warning", "")
        else:
            object.__setattr__(
                self, "warning",
                f"kind={self.kind!r} is NOT neural output. It is a comparator "
                f"or demonstration only and must never be reported as model "
                f"capability.")

    def to_dict(self) -> Dict[str, object]:
        return {"kind": self.kind,
                "counts_as_neural": self.counts_as_neural,
                "warning": self.warning}


def assert_neural_subject(engine) -> None:
    """Refuse to treat a ``ChatEngine`` as a neural generator when it is not.

    ``ChatEngine.reply`` returns a math-engine answer for arithmetic and a
    coding-engine answer for some code requests.  Both are honest products; both
    are non-neural.  If every tool is disabled the engine *is* a thin wrapper
    over ``generate_ids``, but the suite still prefers calling ``generate_ids``
    directly so the distinction never depends on a configuration flag being
    remembered.
    """
    problems: List[str] = []
    for attr in _ENGINE_SWITCHES:
        if getattr(engine, attr, False):
            problems.append(attr)
    if problems:
        raise ProvenanceError(
            "this ChatEngine has deterministic answer substitution enabled "
            f"({', '.join(problems)}); its replies are not neural-only. "
            "Call generate_ids directly, or declare subject='engine'.")
    for attr in ("last_route",):
        route = getattr(engine, attr, None)
        if route is not None and getattr(route, "used_math", False):
            raise ProvenanceError("the last route used the math engine")


def forbid_non_neural_paths() -> List[str]:
    """Names of modules that would make a run non-neural if imported.

    Exposed for tests: the neural runner's import set must exclude all of them.
    """
    return ["boxz.chat.engine", "boxz.router", "boxz.coding.session",
            "boxz.math", "boxz.coding.system"]


def validate_report(report: Dict) -> None:
    """Reject a report whose provenance does not support its claim.

    Raises :class:`ProvenanceError` with a specific reason.  This is the single
    place where "is this number allowed to be called neural?" is decided, so
    every consumer -- CLI, tests, a future report generator -- gets the same
    answer.
    """
    if not isinstance(report, dict):
        raise ProvenanceError("report is not a mapping")
    kind = report.get("kind")
    if kind not in SUBJECTS:
        raise ProvenanceError(f"report kind {kind!r} is not a declared subject")

    prov = report.get("provenance")
    if not isinstance(prov, dict):
        raise ProvenanceError("report has no provenance block")

    declared = prov.get("kind")
    if declared is not None and declared != kind:
        raise ProvenanceError(
            f"report kind {kind!r} disagrees with provenance kind {declared!r}")

    if kind in NON_NEURAL_KINDS:
        if not prov.get("warning"):
            raise ProvenanceError(
                f"a {kind!r} report must carry an explicit non-neural warning; "
                f"without one it can be mistaken for model evidence")
        if prov.get("counts_as_neural"):
            raise ProvenanceError(f"a {kind!r} report must not claim to be neural")
        return

    # --- kind == "neural": the strict checks -------------------------------
    if not prov.get("model_sha256"):
        raise ProvenanceError(
            "a neural report must record the checkpoint's sha256; without it "
            "the output cannot be traced to any model file")
    if prov.get("counts_as_neural") is False:
        raise ProvenanceError("a neural report cannot deny being neural")
    tools = prov.get("tools") or {}
    if tools:
        enabled = [k for k, v in tools.items() if v]
        if enabled:
            raise ProvenanceError(
                f"a neural report must not have answer-substituting tools "
                f"enabled: {enabled}")
    for key in ("template", "router", "retrieval", "external"):
        if prov.get(key):
            raise ProvenanceError(
                f"a neural report must not be produced with {key!r} active")


def neural_rows(rows: Iterable[Dict]) -> List[Dict]:
    """Filter result rows to those a neural run could legitimately produce.

    Rows carry an optional ``source``; anything not ``neural`` is dropped.  Used
    when a report mixes subjects so that an aggregate can never silently add a
    template row to a model row.
    """
    return [r for r in rows if (r.get("source") or "neural") == "neural"]
