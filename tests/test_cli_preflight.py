"""Tests for Step 2: Mandatory training preflight by default."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from boxz import cli
from boxz.training.preflight import PreflightError


def test_train_runs_preflight_by_default_and_blocks_on_failure(tmp_path: Path):
    cfg_path = tmp_path / "bad.json"
    cfg_path.write_text(
        json.dumps(
            {
                "run_name": "bad",
                "model": {
                    "vocab_size": 4096,
                    "n_layer": 2,
                    "n_head": 2,
                    "d_model": 64,
                    "d_ff": 128,
                    "context_length": 64,
                },
                "data": {"dataset": "tinyshakespeare", "vocab_size": 4096},
                "checkpoint_dir": str(tmp_path / "ckpt"),
            }
        ),
        encoding="utf-8",
    )
    with patch("boxz.training.Trainer") as mock_trainer:
        rc = cli.main(["train", "--config", str(cfg_path)])
        assert rc != 0
        mock_trainer.assert_not_called()


def test_train_no_preflight_warns_explicitly(tmp_path: Path, capsys):
    cfg_path = tmp_path / "tiny.json"
    cfg_path.write_text(
        json.dumps(
            {
                "run_name": "tiny",
                "model": {
                    "vocab_size": 4096,
                    "n_layer": 2,
                    "n_head": 2,
                    "d_model": 64,
                    "d_ff": 128,
                    "context_length": 64,
                },
                "data": {"dataset": "tinyshakespeare", "vocab_size": 4096},
                "checkpoint_dir": str(tmp_path / "ckpt"),
            }
        ),
        encoding="utf-8",
    )
    with patch("boxz.training.Trainer") as mock_trainer:
        mock_trainer.return_value.fit.return_value.to_dict.return_value = {"ok": True}
        rc = cli.main(["train", "--config", str(cfg_path), "--no-preflight"])
        assert rc == 0
        mock_trainer.assert_called_once()

    captured = capsys.readouterr()
    assert "WARNING: preflight checks skipped via --no-preflight" in captured.err
