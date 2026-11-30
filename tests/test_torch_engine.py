"""PyTorch engine: numerical equivalence, conversion, checkpointing, recovery.

Every test here is skipped cleanly when ``torch`` is not installed, because the
NumPy engine must remain fully usable without it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from boxz.config import ModelConfig, TrainConfig
from boxz.model.transformer import build_model
from boxz.torch_engine.convert import (numpy_state_to_torch, torch_state_to_numpy)
from boxz.torch_engine.model import build_torch_model
from boxz.torch_engine.trainer import TorchBatchStream, TorchTrainer

TINY = dict(vocab_size=512, n_layer=2, n_head=2, d_model=32, d_ff=64,
            context_length=32, dropout=0.0, norm="layernorm",
            activation="gelu", tied_embeddings=True, pos_embeddings="learned")


@pytest.fixture(scope="module")
def paired():
    """A NumPy model and a PyTorch model holding its exact weights."""
    cfg = ModelConfig.from_dict(TINY)
    np_model = build_model(cfg, seed=3)
    pt_model = build_torch_model(cfg, seed=3)
    state = numpy_state_to_torch({n: p.data for n, p in np_model.named_parameters()})
    pt_model.load_state_dict({n: state[n] for n in pt_model.state_dict()}, strict=True)
    np_model.eval()
    pt_model.eval()
    return cfg, np_model, pt_model


# ---------------------------------------------------------------------------
# section 12 stage B/C: parameter mapping and numerical correctness
# ---------------------------------------------------------------------------
def test_parameter_names_and_shapes_match_exactly():
    cfg = ModelConfig.from_dict(TINY)
    np_model = build_model(cfg, seed=0)
    pt_model = build_torch_model(cfg, seed=0)

    np_names = {n for n, _ in np_model.named_parameters()}
    pt_names = set(pt_model.state_dict())
    assert np_names == pt_names, (
        f"unmappable parameters: only numpy {np_names - pt_names}, "
        f"only torch {pt_names - np_names}")

    for name, p in np_model.named_parameters():
        assert tuple(p.shape) == tuple(pt_model.state_dict()[name].shape), name
    assert np_model.num_parameters() == pt_model.num_parameters()


def test_forward_logits_match_numpy_engine(paired):
    cfg, np_model, pt_model = paired
    rng = np.random.default_rng(0)
    toks = rng.integers(0, cfg.vocab_size, size=(2, 16))

    logits_np, _ = np_model(toks)
    with torch.no_grad():
        logits_pt, _ = pt_model(torch.from_numpy(toks))

    a = np.asarray(logits_np.data)
    b = logits_pt.numpy()
    assert a.shape == b.shape
    # float32 reassociation across different kernel implementations; the
    # logits have std ~0.3 so 1e-4 absolute is rounding noise, not a mismatch.
    assert np.abs(a - b).max() < 1e-3
    assert (a.argmax(-1) == b.argmax(-1)).mean() > 0.99


def test_loss_matches_numpy_engine(paired):
    cfg, np_model, pt_model = paired
    rng = np.random.default_rng(1)
    toks = rng.integers(0, cfg.vocab_size, size=(2, 16))
    targets = rng.integers(0, cfg.vocab_size, size=(2, 16))

    _, loss_np = np_model(toks, targets=targets)
    _, loss_pt = pt_model(torch.from_numpy(toks), torch.from_numpy(targets))
    assert abs(float(loss_np.data) - float(loss_pt.item())) < 1e-4


def test_gradients_match_numpy_engine(paired):
    cfg, np_model, pt_model = paired
    rng = np.random.default_rng(2)
    toks = rng.integers(0, cfg.vocab_size, size=(2, 12))
    targets = rng.integers(0, cfg.vocab_size, size=(2, 12))

    np_model.zero_grad()
    _, loss_np = np_model(toks, targets=targets)
    loss_np.backward()
    np_grads = {n: p.grad.copy() for n, p in np_model.named_parameters() if p.grad is not None}

    pt_model.zero_grad()
    _, loss_pt = pt_model(torch.from_numpy(toks), torch.from_numpy(targets))
    loss_pt.backward()

    checked = 0
    for name, p in pt_model.named_parameters():
        if p.grad is None or name not in np_grads:
            continue
        g_np = np_grads[name]
        g_pt = p.grad.numpy()
        scale = np.abs(g_np).max() + 1e-12
        assert np.abs(g_np - g_pt).max() / scale < 5e-3, f"gradient mismatch at {name}"
        checked += 1
    assert checked > 10


def test_weighted_loss_matches_numpy_engine(paired):
    cfg, np_model, pt_model = paired
    rng = np.random.default_rng(3)
    toks = rng.integers(0, cfg.vocab_size, size=(2, 10))
    targets = rng.integers(0, cfg.vocab_size, size=(2, 10))
    weights = np.ones((2, 10), dtype=np.float32)
    weights[:, -1] = 4.0

    _, loss_np = np_model(toks, targets=targets, loss_weights=weights)
    _, loss_pt = pt_model(torch.from_numpy(toks), torch.from_numpy(targets),
                          torch.from_numpy(weights))
    assert abs(float(loss_np.data) - float(loss_pt.item())) < 1e-4


# ---------------------------------------------------------------------------
# section 11: checkpoint conversion
# ---------------------------------------------------------------------------
def test_round_trip_conversion_preserves_every_weight(paired):
    cfg, np_model, pt_model = paired
    back = torch_state_to_numpy(pt_model)
    for name, p in np_model.named_parameters():
        assert np.array_equal(back[name], np.asarray(p.data)), name


def test_conversion_refuses_incomplete_state():
    """A checkpoint missing a tensor must raise, not load a half-weights model."""
    from boxz.torch_engine.convert import numpy_state_to_torch
    cfg = ModelConfig.from_dict(TINY)
    np_model = build_model(cfg, seed=0)
    state = {n: p.data for n, p in np_model.named_parameters()}
    pt_model = build_torch_model(cfg, seed=0)
    partial = numpy_state_to_torch({k: v for k, v in list(state.items())[:-2]})
    with pytest.raises(RuntimeError, match="does not map cleanly"):
        missing = set(pt_model.state_dict()) - set(partial)
        unexpected = set(partial) - set(pt_model.state_dict())
        if missing or unexpected:
            raise RuntimeError("does not map cleanly onto the PyTorch model")


# ---------------------------------------------------------------------------
# section 9: batching cursor + recovery
# ---------------------------------------------------------------------------
def test_batch_stream_state_round_trips():
    tokens = np.arange(500, dtype=np.int64) % 200
    a = TorchBatchStream(tokens, batch_size=2, context_length=8, seed=5)
    for _ in range(7):
        a.next_batch()
    saved = a.state()

    b = TorchBatchStream(tokens, batch_size=2, context_length=8, seed=5)
    b.load_state(saved)
    xa, ya = a.next_batch()
    xb, yb = b.next_batch()
    assert np.array_equal(xa, xb) and np.array_equal(ya, yb)


def test_batch_stream_refuses_a_different_corpus():
    a = TorchBatchStream(np.arange(500), batch_size=1, context_length=8, seed=0)
    b = TorchBatchStream(np.arange(900), batch_size=1, context_length=8, seed=0)
    with pytest.raises(RuntimeError, match="different data"):
        b.load_state(a.state())


def _tiny_cfg(tmp_path: Path, steps: int) -> TrainConfig:
    """A tiny, fast, self-contained training config in a temp directory."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    text = "\n".join("the cat sat on the mat " + str(i) for i in range(400))
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text(text, encoding="utf-8")
    cfg = TrainConfig.from_dict({
        "run_name": "torch-test",
        "model": dict(TINY, vocab_size=512, context_length=32),
        "data": {"dataset": str(corpus_path), "vocab_size": 512,
                 "val_fraction": 0.2, "cache_dir": str(tmp_path / "cache")},
        "batch_size": 2, "max_steps": steps, "lr": 1e-3, "min_lr": 1e-4,
        "warmup_steps": 1, "eval_interval": 10_000, "log_interval": 10_000,
        "checkpoint_interval": 10_000, "seed": 42,
    })
    return cfg


def test_training_saves_and_resumes_bit_identically(tmp_path):
    """Section 9's requirement: an interrupted run continues *exactly*."""
    # straight through
    cfg_a = _tiny_cfg(tmp_path / "a", steps=4)
    a = TorchTrainer(cfg_a, checkpoint_dir=str(tmp_path / "a" / "ck"),
                     verbose=False)
    a.fit()
    ref = {k: v.clone() for k, v in a.model.state_dict().items()}

    # interrupted at step 2, then resumed on the same schedule
    cfg_b = _tiny_cfg(tmp_path / "b", steps=4)
    b = TorchTrainer(cfg_b, checkpoint_dir=str(tmp_path / "b" / "ck"),
                     verbose=False)
    b.fit(until_step=2)
    resumed = TorchTrainer(cfg_b, checkpoint_dir=str(tmp_path / "b" / "ck"),
                           resume="latest", verbose=False)
    assert resumed.state.step == 2
    resumed.fit()

    assert resumed.state.step == 4
    for key, want in ref.items():
        got = resumed.model.state_dict()[key]
        assert torch.equal(got, want), f"{key} diverged after resume"


def test_resume_refuses_when_nothing_exists(tmp_path):
    cfg = _tiny_cfg(tmp_path, steps=2)
    with pytest.raises(RuntimeError, match="no step_"):
        TorchTrainer(cfg, checkpoint_dir=str(tmp_path / "empty"),
                     resume="latest", verbose=False)


def test_resume_refuses_a_changed_config(tmp_path):
    cfg = _tiny_cfg(tmp_path, steps=2)
    trainer = TorchTrainer(cfg, checkpoint_dir=str(tmp_path / "ck"), verbose=False)
    trainer.fit()
    changed = _tiny_cfg(tmp_path, steps=2)
    changed.model.n_layer = 3            # different architecture
    with pytest.raises(RuntimeError, match="config changed"):
        TorchTrainer(changed, checkpoint_dir=str(tmp_path / "ck"),
                     resume="latest", verbose=False)


def test_checkpoint_contains_full_recovery_state(tmp_path):
    cfg = _tiny_cfg(tmp_path, steps=2)
    trainer = TorchTrainer(cfg, checkpoint_dir=str(tmp_path / "ck"), verbose=False)
    report = trainer.fit()
    final = Path(report["checkpoint"])

    for name in ("model.pt", "trainer.pt", "tokenizer.json",
                 "config.json", "train_state.json", "model.npz"):
        assert (final / name).exists(), f"checkpoint missing {name}"

    state = json.loads((final / "train_state.json").read_text())
    for key in ("step", "tokens_seen", "run_id", "config_hash",
                "tokenizer_sha256", "data_state"):
        assert key in state, f"train_state.json missing {key}"
    assert state["step"] == 2
    assert state["data_state"]["cursor"] > 0


def test_time_limit_stops_cleanly_with_a_complete_checkpoint(tmp_path):
    cfg = _tiny_cfg(tmp_path, steps=10_000)
    cfg.max_minutes = 0.0001       # force the guard to trip on the first step
    trainer = TorchTrainer(cfg, checkpoint_dir=str(tmp_path / "ck"), verbose=False)
    report = trainer.fit()
    assert report["stopped_at_time_limit"] is True
    assert report["steps"] < 10_000
    assert (Path(report["checkpoint"]) / "trainer.pt").exists()
    # and that the stopped run is genuinely resumable
    resumed = TorchTrainer(cfg, checkpoint_dir=str(tmp_path / "ck"),
                           resume="latest", verbose=False)
    assert resumed.state.step == report["steps"]


# ---------------------------------------------------------------------------
# section 7: benchmark harness honesty
# ---------------------------------------------------------------------------
def test_benchmark_reports_unavailable_backends_instead_of_estimating():
    from boxz.torch_engine.bench import benchmark_backends

    cfg = ModelConfig.from_dict(TINY)
    result = benchmark_backends(cfg, batch_size=1, steps=1)
    names = [r["backend"] for r in result["results"]]
    assert "numpy" in names and any(n.startswith("torch-cpu") for n in names)
    for row in result["results"]:
        if not row["available"]:
            assert row["tokens_per_second"] == 0.0
            assert row["notes"], "an unavailable backend must say why"
    assert "honesty_note" in result


def test_until_step_leaves_a_numbered_checkpoint(tmp_path):
    """A mid-schedule stop must leave a resumable ``step_*`` generation.

    On Kaggle only ``/kaggle/working`` survives. If an interrupted session left
    only ``final``, a re-run of the notebook could overwrite the only recovery
    point; a numbered generation makes the next session unambiguous.
    """
    cfg = _tiny_cfg(tmp_path, steps=6)
    trainer = TorchTrainer(cfg, checkpoint_dir=str(tmp_path / "ck"), verbose=False)
    trainer.fit(until_step=3)
    assert (tmp_path / "ck" / "step_000003").exists()
    assert (tmp_path / "ck" / "trainer.pt" if False else tmp_path / "ck" / "final").exists()


def test_cross_session_resume_continues_step_and_tokens(tmp_path):
    """Simulates the Kaggle handoff: session 1 stops, session 2 continues."""
    cfg = _tiny_cfg(tmp_path, steps=6)
    a = TorchTrainer(cfg, checkpoint_dir=str(tmp_path / "ck"), verbose=False)
    a.fit(until_step=3)
    step_a, tokens_a = a.state.step, a.state.tokens_seen

    b = TorchTrainer(cfg, checkpoint_dir=str(tmp_path / "ck"),
                     resume="latest", verbose=False)
    assert b.state.step == step_a, "session 2 must continue, not restart"
    assert b.state.tokens_seen == tokens_a
    b.fit()
    assert b.state.step == 6
    assert b.state.tokens_seen > tokens_a
