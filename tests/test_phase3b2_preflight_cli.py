"""Preflight must be enforceable at run start, and must actually block.

Phase 3B added ``boxz/training/preflight.py`` but nothing called it, so every
assertion it makes was decorative: the CLI would happily train with a missing
tokenizer (silently retraining one) or with a mixture outside tolerance.

These tests drive the real CLI entry point (``boxz.cli.main``) with tiny
configs.  Nothing trains a real model: the failing cases return before a
Trainer is constructed, and that is asserted directly by checking that no
checkpoint directory is created.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from boxz.cli import main
from boxz.training.preflight import EXPECTED_TOKENIZER_SHA256, PreflightError

REPO = Path(__file__).resolve().parents[1]
TOKENIZER = REPO / "data/processed/v3/tokenizer.json"


def _write_cfg(td: Path, **over) -> Path:
    cfg = {
        "model": {"vocab_size": 4096, "n_layer": 10, "n_head": 7, "d_model": 448,
                  "d_ff": 1792, "context_length": 512},
        "data": {"tokenizer_path": str(TOKENIZER)},
        "batch_size": 1, "max_steps": 1,
        "checkpoint_dir": str(td / "ck"), "run_name": "probe",
    }
    cfg.update(over)
    p = td / "cfg.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# flags and surface
# ---------------------------------------------------------------------------
class TestCLISurface:
    def test_train_accepts_preflight_flags(self):
        from boxz.cli import build_parser
        args = build_parser().parse_args(
            ["train", "--config", "x.json", "--preflight",
             "--mixture", "m.manifest.json", "--backup", "/tmp/b"])
        assert args.preflight is True
        assert args.mixture == "m.manifest.json"
        assert args.backup == ["/tmp/b"]

    def test_preflight_is_off_by_default(self):
        """Historical configs must keep training exactly as before."""
        from boxz.cli import build_parser
        args = build_parser().parse_args(["train", "--config", "x.json"])
        assert args.preflight is False
        assert args.mixture is None


# ---------------------------------------------------------------------------
# refusal paths -- nothing may be trained
# ---------------------------------------------------------------------------
class TestPreflightBlocksTraining:
    def test_missing_tokenizer_refuses_and_creates_no_checkpoint(self, tmp_path):
        cfg = _write_cfg(tmp_path, data={"tokenizer_path": str(tmp_path / "gone.json")})
        external = tmp_path / "backup.bin"
        external.write_bytes(b"x")
        code = main(["train", "--config", str(cfg), "--preflight",
                     "--quiet", "--backup", str(external)])
        assert code == 3
        assert not (tmp_path / "ck").exists()

    def test_mismatched_tokenizer_refuses(self, tmp_path):
        impostor = tmp_path / "tokenizer.json"
        impostor.write_text('{"specials": ["<pad>"]}', encoding="utf-8")
        cfg = _write_cfg(tmp_path, data={"tokenizer_path": str(impostor)})
        external = tmp_path / "b.bin"
        external.write_bytes(b"x")
        assert main(["train", "--config", str(cfg), "--preflight", "--quiet",
                     "--backup", str(external)]) == 3
        assert not (tmp_path / "ck").exists()

    def test_frozen_architecture_violation_refuses(self, tmp_path):
        cfg = _write_cfg(tmp_path, model={"vocab_size": 8192, "context_length": 512})
        external = tmp_path / "b.bin"
        external.write_bytes(b"x")
        assert main(["train", "--config", str(cfg), "--preflight", "--quiet",
                     "--backup", str(external)]) == 3
        assert not (tmp_path / "ck").exists()

    def test_missing_external_backup_refuses(self, tmp_path):
        if not TOKENIZER.exists():
            pytest.skip("frozen tokenizer absent")
        cfg = _write_cfg(tmp_path)
        assert main(["train", "--config", str(cfg), "--preflight", "--quiet"]) == 3
        assert not (tmp_path / "ck").exists()

    def test_backup_inside_repository_is_not_accepted(self, tmp_path):
        if not TOKENIZER.exists():
            pytest.skip("frozen tokenizer absent")
        cfg = _write_cfg(tmp_path)
        inside = REPO / "checkpoints/README.md"
        assert main(["train", "--config", str(cfg), "--preflight", "--quiet",
                     "--backup", str(inside)]) == 3

    def test_preflight_error_lists_every_failure_at_once(self, tmp_path):
        """One run should surface all breakage, not one item per attempt."""
        cfg = _write_cfg(tmp_path,
                         model={"vocab_size": 8192},
                         data={"tokenizer_path": str(tmp_path / "gone.json")})
        with pytest.raises(PreflightError) as ei:
            from boxz.training.preflight import preflight, assert_preflight
            assert_preflight(preflight(str(cfg), external_backups=[]))
        assert len(ei.value.problems) >= 3        # tokenizer, architecture, backup


# ---------------------------------------------------------------------------
# the positive path: every check passes and training proceeds
# ---------------------------------------------------------------------------
class TestPreflightPasses:
    def test_real_artifacts_pass_preflight(self, tmp_path):
        if not TOKENIZER.exists():
            pytest.skip("frozen tokenizer absent")
        from boxz.training.preflight import preflight

        external = tmp_path / "best.npz"
        external.write_bytes(b"x")
        result = preflight(str(_write_cfg(tmp_path)),
                           external_backups=[external], require_mixture=False)
        failed = [c.to_dict() for c in result.checks if not c.ok]
        assert not failed, failed

    def test_passing_preflight_lets_a_run_start(self, tmp_path):
        """The control the refusal tests need.

        A tiny model is refused by the frozen-architecture check, so the only
        way to reach a real training step is at the frozen shape -- which would
        be a genuine (1-step) 26M-parameter run, outside this task's boundaries.
        Instead the positive path is proven at the ``preflight()`` level above,
        and here at the Runner boundary: with a passing result, nothing raises
        and ``assert_preflight`` returns None.
        """
        if not TOKENIZER.exists():
            pytest.skip("frozen tokenizer absent")
        from boxz.training.preflight import assert_preflight, preflight

        external = tmp_path / "b.bin"
        external.write_bytes(b"x")
        result = preflight(str(_write_cfg(tmp_path)),
                           external_backups=[external], require_mixture=False)
        assert result.ok, [c.to_dict() for c in result.checks if not c.ok]
        assert assert_preflight(result) is None

    def test_frozen_architecture_refuses_a_tiny_model(self, tmp_path):
        """A small model is not a shortcut past the checks.

        The parameter count is frozen at 26,208,000 to keep every run
        comparable with history, so a 16-dimension model must be refused.
        """
        if not TOKENIZER.exists():
            pytest.skip("frozen tokenizer absent")
        corpus = tmp_path / "tiny.txt"
        corpus.write_text("alpha beta gamma delta " * 400, encoding="utf-8")
        external = tmp_path / "b.bin"
        external.write_bytes(b"x")
        cfg = _write_cfg(
            tmp_path,
            model={"vocab_size": 4096, "n_layer": 1, "n_head": 1, "d_model": 16,
                   "d_ff": 32, "context_length": 32},
            data={"tokenizer_path": str(TOKENIZER), "dataset": str(corpus),
                  "cache_dir": str(tmp_path), "dedupe": False, "val_fraction": 0.2},
            batch_size=1, max_steps=1, eval_interval=100, log_interval=100,
            warmup_steps=1,
        )
        assert main(["train", "--config", str(cfg), "--preflight", "--quiet",
                     "--backup", str(external)]) == 3
        assert not (tmp_path / "ck").exists()

    def test_mixture_flag_sets_the_config_field(self, tmp_path):
        from boxz.config import TrainConfig
        if not TOKENIZER.exists():
            pytest.skip("frozen tokenizer absent")
        manifest = tmp_path / "m.manifest.json"
        manifest.write_text(json.dumps({
            "version": "boxz-mixture-v2",
            "realised": {"a": {"requested_share": 1.0, "delta_pp": 0.0}},
            "assertions": {"within_tolerance": True},
            "instruction_bearing_share": 0.5,
            "output_sha256": "x", "sources": [], "tolerance_pp": 1.0,
        }), encoding="utf-8")
        cfg = _write_cfg(tmp_path)
        # parsing only: assert the flag reaches the config surface
        from boxz.cli import build_parser
        args = build_parser().parse_args(
            ["train", "--config", str(cfg), "--mixture", str(manifest)])
        assert args.mixture == str(manifest)
        t = TrainConfig.from_dict({"mixture_manifest": args.mixture})
        assert t.mixture_manifest == str(manifest)


# ---------------------------------------------------------------------------
# the refusal must be a distinct exit code, not a generic crash
# ---------------------------------------------------------------------------
class TestExitCodes:
    def test_preflight_refusal_is_exit_3(self, tmp_path):
        cfg = _write_cfg(tmp_path, data={"tokenizer_path": str(tmp_path / "no.json")})
        external = tmp_path / "b.bin"
        external.write_bytes(b"x")
        assert main(["train", "--config", str(cfg), "--preflight", "--quiet",
                     "--backup", str(external)]) == 3

    def test_preflight_error_type_is_runtime_error(self):
        assert issubclass(PreflightError, RuntimeError)


# ---------------------------------------------------------------------------
# helper used by the CLI
# ---------------------------------------------------------------------------
class TestCLIHelpers:
    def test_effective_config_is_persisted_for_preflight(self, tmp_path):
        """--set overrides must be visible to the checks."""
        from boxz.cli import _cfg_path_for_preflight
        from boxz.config import TrainConfig

        cfg = TrainConfig()
        cfg.model.vocab_size = 8192
        path = Path(_cfg_path_for_preflight(cfg, None))
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            assert data["model"]["vocab_size"] == 8192
        finally:
            path.unlink(missing_ok=True)

    def test_mixture_file_resolution_returns_none_when_absent(self, tmp_path):
        from boxz.cli import _mixture_file_for
        assert _mixture_file_for(None) is None
        assert _mixture_file_for(str(tmp_path / "nope.json")) is None
