"""Trustworthy evaluation artifact format connected to the checkpoint gate.

Every evaluation artifact records benchmark version, task-set hash, model
identity, neural-only provenance, per-category/syntax/functional scores, failed
task IDs, evaluation config, and timestamp.  Missing metrics remain ``None``
rather than being fabricated as ``0.0``.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .gate import Metrics

__all__ = [
    "EvalArtifact",
    "EvalArtifactError",
    "save_eval_artifact",
    "load_eval_artifact",
    "validate_eval_artifact",
    "artifact_to_metrics",
]


class EvalArtifactError(ValueError):
    """Raised when an evaluation artifact is corrupted, incomplete, or untrustworthy."""


_REQUIRED_FIELDS = (
    "benchmark_version",
    "task_set_hash",
    "model_identity",
    "neural_only",
    "category_scores",
    "syntax_scores",
    "functional_scores",
    "failed_task_ids",
    "eval_config",
    "timestamp",
)


@dataclass
class EvalArtifact:
    benchmark_version: str
    task_set_hash: str
    model_identity: str
    neural_only: bool
    category_scores: Dict[str, Optional[float]] = field(default_factory=dict)
    syntax_scores: Dict[str, Optional[float]] = field(default_factory=dict)
    functional_scores: Dict[str, Optional[float]] = field(default_factory=dict)
    failed_task_ids: List[str] = field(default_factory=list)
    eval_config: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(
        default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    )
    suite_score: Optional[float] = None
    next_token_accuracy: Optional[float] = None
    probe_passes: Optional[int] = None
    probe_total: Optional[int] = None
    val_loss: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvalArtifact":
        if not isinstance(data, dict):
            raise EvalArtifactError("evaluation artifact must be a JSON object")
        missing = [k for k in _REQUIRED_FIELDS if k not in data]
        if missing:
            raise EvalArtifactError(f"evaluation artifact missing required fields: {missing}")
        if not isinstance(data["neural_only"], bool):
            raise EvalArtifactError("evaluation artifact 'neural_only' must be a boolean")
        return cls(
            benchmark_version=str(data["benchmark_version"]),
            task_set_hash=str(data["task_set_hash"]),
            model_identity=str(data["model_identity"]),
            neural_only=data["neural_only"],
            category_scores=dict(data["category_scores"]),
            syntax_scores=dict(data["syntax_scores"]),
            functional_scores=dict(data["functional_scores"]),
            failed_task_ids=list(data["failed_task_ids"]),
            eval_config=dict(data["eval_config"]),
            timestamp=str(data["timestamp"]),
            suite_score=data.get("suite_score"),
            next_token_accuracy=data.get("next_token_accuracy"),
            probe_passes=data.get("probe_passes"),
            probe_total=data.get("probe_total"),
            val_loss=data.get("val_loss"),
        )


def save_eval_artifact(artifact: EvalArtifact, path: Union[str, Path]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(artifact.to_dict(), indent=2), encoding="utf-8")
    return p


def load_eval_artifact(path: Union[str, Path]) -> EvalArtifact:
    p = Path(path)
    if not p.exists():
        raise EvalArtifactError(f"evaluation artifact not found: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EvalArtifactError(f"corrupted evaluation artifact {p}: {exc}") from exc
    return EvalArtifact.from_dict(data)


def validate_eval_artifact(
    artifact: EvalArtifact,
    expected_benchmark_version: Optional[str] = None,
    expected_task_set_hash: Optional[str] = None,
) -> None:
    if not artifact.neural_only:
        raise EvalArtifactError(
            "non-neural provenance rejected: deterministic/template results "
            "cannot masquerade as neural model performance"
        )
    if not artifact.model_identity.strip():
        raise EvalArtifactError("evaluation artifact has empty model_identity")
    if not artifact.task_set_hash.strip():
        raise EvalArtifactError("evaluation artifact has empty task_set_hash")
    if not artifact.benchmark_version.strip():
        raise EvalArtifactError("evaluation artifact has empty benchmark_version")
    if expected_benchmark_version is not None and artifact.benchmark_version != expected_benchmark_version:
        raise EvalArtifactError(
            f"incompatible benchmark version: expected {expected_benchmark_version!r}, "
            f"got {artifact.benchmark_version!r}"
        )
    if expected_task_set_hash is not None and artifact.task_set_hash != expected_task_set_hash:
        raise EvalArtifactError(
            f"task_set_hash mismatch: expected {expected_task_set_hash!r}, "
            f"got {artifact.task_set_hash!r}"
        )


def artifact_to_metrics(
    artifact: EvalArtifact,
    expected_benchmark_version: Optional[str] = None,
    expected_task_set_hash: Optional[str] = None,
) -> Metrics:
    """Convert a validated :class:`EvalArtifact` into gate :class:`Metrics`.

    Missing metrics remain ``None`` rather than becoming ``0.0``.
    """
    validate_eval_artifact(
        artifact,
        expected_benchmark_version=expected_benchmark_version,
        expected_task_set_hash=expected_task_set_hash,
    )
    cat_rates = {
        k: v for k, v in artifact.category_scores.items() if v is not None
    }
    return Metrics(
        name=artifact.model_identity,
        sft_val_loss=artifact.val_loss,
        next_token_accuracy=artifact.next_token_accuracy,
        probe_passes=artifact.probe_passes,
        probe_total=artifact.probe_total if artifact.probe_total is not None else 9,
        suite_pass_rate=artifact.suite_score,
        category_pass_rate=cat_rates,
    )
