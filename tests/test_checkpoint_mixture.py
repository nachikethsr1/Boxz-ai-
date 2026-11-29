"""Tests for Step 1: Checkpoint mixture integrity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from boxz.config import DataConfig, ModelConfig, TrainConfig
from boxz.data.corpus import TokenizedCorpus
from boxz.model.transformer import build_model
from boxz.tokenizer.bpe import BPETokenizer
from boxz.training.checkpoint import (
    compute_mixture_digest,
    load_checkpoint,
    save_checkpoint,
)
from boxz.training.trainer import Trainer


def _tiny_setup(tmp_path: Path):
    tok = BPETokenizer()
    tok.train(["hello world foo bar baz " * 10], vocab_size=300)
    mc = ModelConfig(
        vocab_size=tok.vocab_size,
        n_layer=1,
        n_head=2,
        d_model=16,
        d_ff=32,
        context_length=16,
    )
    model = build_model(mc, seed=1)
    return tok, mc, model


def test_checkpoint_saves_and_verifies_mixture_manifest(tmp_path: Path):
    tok, mc, model = _tiny_setup(tmp_path)
    manifest = {"version": 1, "strata": [{"name": "py", "share": 0.6}, {"name": "js", "share": 0.4}]}
    ckpt_dir = tmp_path / "ckpt"
    save_checkpoint(ckpt_dir, model, tok, mixture_manifest=manifest)

    loaded = load_checkpoint(ckpt_dir)
    assert loaded.mixture_manifest == manifest
    assert loaded.mixture_sha256 == compute_mixture_digest(manifest)


def test_checkpoint_detects_corrupted_mixture_manifest_json(tmp_path: Path):
    tok, mc, model = _tiny_setup(tmp_path)
    manifest = {"version": 1, "strata": [{"name": "py", "share": 1.0}]}
    ckpt_dir = tmp_path / "ckpt"
    save_checkpoint(ckpt_dir, model, tok, mixture_manifest=manifest)

    (ckpt_dir / "mixture_manifest.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="corrupted mixture_manifest.json"):
        load_checkpoint(ckpt_dir)


def test_checkpoint_detects_tampered_mixture_manifest_digest(tmp_path: Path):
    tok, mc, model = _tiny_setup(tmp_path)
    manifest = {"version": 1, "strata": [{"name": "py", "share": 1.0}]}
    ckpt_dir = tmp_path / "ckpt"
    save_checkpoint(ckpt_dir, model, tok, mixture_manifest=manifest)

    payload = json.loads((ckpt_dir / "mixture_manifest.json").read_text(encoding="utf-8"))
    payload["manifest"]["strata"][0]["share"] = 0.5
    (ckpt_dir / "mixture_manifest.json").write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="digest mismatch"):
        load_checkpoint(ckpt_dir)


def test_checkpoint_detects_missing_mixture_manifest_file(tmp_path: Path):
    tok, mc, model = _tiny_setup(tmp_path)
    manifest = {"version": 1, "strata": [{"name": "py", "share": 1.0}]}
    ckpt_dir = tmp_path / "ckpt"
    save_checkpoint(ckpt_dir, model, tok, mixture_manifest=manifest)

    (ckpt_dir / "mixture_manifest.json").unlink()
    with pytest.raises(ValueError, match="missing mixture_manifest.json"):
        load_checkpoint(ckpt_dir)


def test_legacy_checkpoint_loads_without_mixture_metadata(tmp_path: Path):
    tok, mc, model = _tiny_setup(tmp_path)
    ckpt_dir = tmp_path / "legacy"
    save_checkpoint(ckpt_dir, model, tok)

    loaded = load_checkpoint(ckpt_dir)
    assert loaded.mixture_manifest is None
    assert loaded.mixture_sha256 is None


def test_trainer_resume_rejects_changed_mixture_manifest(tmp_path: Path):
    tok, mc, _ = _tiny_setup(tmp_path)
    src = tmp_path / "py.jsonl"
    src.write_text((json.dumps({"prompt": "write f", "response": "def f(): return 1"}) + "\n") * 20, encoding="utf-8")
    ids = np.array(tok.encode("def f(): return 1\n" * 40), dtype=np.int32)
    corpus = TokenizedCorpus(ids, len(ids) - 32, tok)

    man1_path = tmp_path / "man1.json"
    man1 = {
        "version": 1,
        "seed": 1,
        "tolerance_pp": 2.0,
        "target_tokens": 200,
        "sources": [{"name": "py", "path": str(src), "fmt": "jsonl"}],
        "realised": {"py": {"requested_share": 1.0}},
    }
    man1_path.write_text(json.dumps(man1), encoding="utf-8")

    ckpt_dir = tmp_path / "ckpt"
    save_checkpoint(
        ckpt_dir,
        build_model(mc, seed=1),
        tok,
        mixture_manifest=man1,
        train_state={"step": 1},
    )

    man2_path = tmp_path / "man2.json"
    man2 = {
        "version": 1,
        "seed": 1,
        "tolerance_pp": 2.0,
        "target_tokens": 200,
        "sources": [{"name": "py", "path": str(src), "fmt": "jsonl"}],
        "realised": {"py": {"requested_share": 0.9}},
    }
    man2_path.write_text(json.dumps(man2), encoding="utf-8")

    cfg = TrainConfig(
        model=mc,
        data=DataConfig(vocab_size=tok.vocab_size),
        batch_size=1,
        max_steps=2,
        checkpoint_dir=str(tmp_path / "out"),
        mixture_manifest=str(man2_path),
        resume=str(ckpt_dir),
    )
    with pytest.raises(ValueError, match="mixture manifest mismatch on resume"):
        Trainer(cfg, corpus=corpus, tokenizer=tok, verbose=False, batch_sampler=object())
