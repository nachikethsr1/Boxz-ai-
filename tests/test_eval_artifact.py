"""Tests for Step 3: Trustworthy evaluation artifacts."""

from __future__ import annotations

from pathlib import Path

import pytest

from boxz.training.eval_artifact import (
    EvalArtifact,
    EvalArtifactError,
    artifact_to_metrics,
    load_eval_artifact,
    save_eval_artifact,
)


def _valid_artifact() -> EvalArtifact:
    return EvalArtifact(
        benchmark_version="3a.1",
        task_set_hash="abc123",
        model_identity="v3-prime",
        neural_only=True,
        category_scores={"python": 0.4, "html_css": None},
        syntax_scores={"python": 0.8},
        functional_scores={"python": 0.4},
        failed_task_ids=["py_01"],
        eval_config={"temperature": 0.0},
        timestamp="2026-11-29T00:00:00Z",
        suite_score=0.4,
        next_token_accuracy=0.35,
        probe_passes=3,
        probe_total=9,
        val_loss=None,
    )


def test_eval_artifact_roundtrip_preserves_none(tmp_path: Path):
    art = _valid_artifact()
    p = tmp_path / "eval.json"
    save_eval_artifact(art, p)
    loaded = load_eval_artifact(p)
    assert loaded == art
    assert loaded.val_loss is None
    assert loaded.category_scores["html_css"] is None

    metrics = artifact_to_metrics(loaded, expected_benchmark_version="3a.1", expected_task_set_hash="abc123")
    assert metrics.name == "v3-prime"
    assert metrics.sft_val_loss is None
    assert metrics.suite_pass_rate == 0.4


def test_eval_artifact_rejects_non_neural_provenance():
    art = _valid_artifact()
    art.neural_only = False
    with pytest.raises(EvalArtifactError, match="non-neural provenance rejected"):
        artifact_to_metrics(art)


def test_eval_artifact_rejects_incompatible_benchmark_version():
    art = _valid_artifact()
    with pytest.raises(EvalArtifactError, match="incompatible benchmark version"):
        artifact_to_metrics(art, expected_benchmark_version="3a.2")


def test_eval_artifact_rejects_corrupted_json(tmp_path: Path):
    p = tmp_path / "bad.json"
    p.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(EvalArtifactError, match="corrupted evaluation artifact"):
        load_eval_artifact(p)


def test_eval_artifact_rejects_missing_required_fields(tmp_path: Path):
    p = tmp_path / "incomplete.json"
    p.write_text('{"benchmark_version": "3a.1"}', encoding="utf-8")
    with pytest.raises(EvalArtifactError, match="missing required fields"):
        load_eval_artifact(p)
