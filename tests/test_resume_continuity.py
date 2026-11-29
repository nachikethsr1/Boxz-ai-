"""Tests for Step 5: Resume continuity (bit-identical uninterrupted vs resumed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from boxz.config import DataConfig, ModelConfig, TrainConfig
from boxz.data.corpus import TokenizedCorpus
from boxz.tokenizer.bpe import BPETokenizer
from boxz.training.trainer import Trainer


def _setup_corpus(tmp_path: Path):
    tok = BPETokenizer()
    tok.train(["hello world foo bar baz qux " * 20], vocab_size=300)
    ids = np.array(tok.encode("hello world foo bar baz qux " * 40), dtype=np.int32)
    corpus = TokenizedCorpus(ids, len(ids) - 48, tok)
    mc = ModelConfig(
        vocab_size=tok.vocab_size,
        n_layer=1,
        n_head=2,
        d_model=16,
        d_ff=32,
        context_length=16,
        dropout=0.1,
    )
    return tok, corpus, mc


def test_resume_continuity_bit_identical_with_dropout_and_grad_accum(tmp_path: Path):
    tok, corpus, mc = _setup_corpus(tmp_path)

    # Run A: uninterrupted 4 steps
    cfg_a = TrainConfig(
        run_name="uninterrupted",
        model=mc,
        data=DataConfig(vocab_size=tok.vocab_size),
        batch_size=2,
        grad_accum_steps=2,
        max_steps=4,
        lr=1e-3,
        min_lr=1e-4,
        warmup_steps=1,
        eval_interval=100,
        checkpoint_interval=100,
        checkpoint_dir=str(tmp_path / "run_a"),
        seed=42,
    )
    trainer_a = Trainer(cfg_a, corpus=corpus, tokenizer=tok, verbose=False)
    trainer_a.fit()
    state_a = trainer_a.model.state_dict()
    opt_a = trainer_a.optimizer.state_dict()
    lr_a = trainer_a.schedule.get(trainer_a.step)
    trainer_a.close()

    # Run B1: 4-step horizon, interrupted at step 2
    cfg_b1 = TrainConfig(
        run_name="resumed",
        model=mc,
        data=DataConfig(vocab_size=tok.vocab_size),
        batch_size=2,
        grad_accum_steps=2,
        max_steps=2,
        lr=1e-3,
        min_lr=1e-4,
        warmup_steps=1,
        eval_interval=100,
        checkpoint_interval=2,
        checkpoint_dir=str(tmp_path / "run_b"),
        seed=42,
    )
    trainer_b1 = Trainer(cfg_b1, corpus=corpus, tokenizer=tok, verbose=False)
    trainer_b1.schedule.max_steps = 4
    trainer_b1.fit()
    ckpt_path = trainer_b1._save("step_2")
    trainer_b1.close()

    # Run B2: resume from step 2 to step 4
    cfg_b2 = TrainConfig(
        run_name="resumed",
        model=mc,
        data=DataConfig(vocab_size=tok.vocab_size),
        batch_size=2,
        grad_accum_steps=2,
        max_steps=4,
        lr=1e-3,
        min_lr=1e-4,
        warmup_steps=1,
        eval_interval=100,
        checkpoint_interval=100,
        checkpoint_dir=str(tmp_path / "run_b"),
        resume=str(ckpt_path),
        seed=42,
    )
    trainer_b2 = Trainer(cfg_b2, corpus=corpus, tokenizer=tok, verbose=False)
    trainer_b2.fit()
    state_b = trainer_b2.model.state_dict()
    opt_b = trainer_b2.optimizer.state_dict()
    lr_b = trainer_b2.schedule.get(trainer_b2.step)
    trainer_b2.close()

    assert lr_a == lr_b
    for k in state_a:
        assert np.array_equal(state_a[k], state_b[k]), f"parameter {k} diverged"
    assert opt_a["step"] == opt_b["step"]
    for m_a, m_b in zip(opt_a["m"], opt_b["m"]):
        assert np.array_equal(m_a, m_b)
    for v_a, v_b in zip(opt_a["v"], opt_b["v"]):
        assert np.array_equal(v_a, v_b)


def test_resume_continuity_mixture_sampler_rng_and_next_batch(tmp_path: Path):
    import json
    from boxz.training.trainer import _iter_dropouts

    tok, corpus, mc = _setup_corpus(tmp_path)
    src = tmp_path / "py.txt"
    src.write_text("hello world foo bar baz qux\n" * 40, encoding="utf-8")
    man_path = tmp_path / "manifest.json"
    man = {
        "version": 1,
        "seed": 7,
        "tolerance_pp": 2.0,
        "target_tokens": 200,
        "sources": [{"name": "py", "path": str(src), "fmt": "tail_after", "marker": "hello"}],
        "realised": {"py": {"requested_share": 1.0}},
    }
    man_path.write_text(json.dumps(man), encoding="utf-8")

    cfg_a = TrainConfig(
        run_name="mix_a",
        model=mc,
        data=DataConfig(vocab_size=tok.vocab_size),
        batch_size=1,
        grad_accum_steps=1,
        max_steps=4,
        eval_interval=100,
        checkpoint_interval=100,
        checkpoint_dir=str(tmp_path / "mix_a"),
        mixture_manifest=str(man_path),
        seed=7,
    )
    ta = Trainer(cfg_a, corpus=corpus, tokenizer=tok, verbose=False)
    ta.fit()
    next_batch_a = ta._train_batch()
    dropout_states_a = [m._rng.bit_generator.state for m in _iter_dropouts(ta.model)]
    sampler_state_a = ta.batch_sampler.rng.bit_generator.state
    ta.close()

    cfg_b1 = TrainConfig(
        run_name="mix_b",
        model=mc,
        data=DataConfig(vocab_size=tok.vocab_size),
        batch_size=1,
        grad_accum_steps=1,
        max_steps=2,
        eval_interval=100,
        checkpoint_interval=2,
        checkpoint_dir=str(tmp_path / "mix_b"),
        mixture_manifest=str(man_path),
        seed=7,
    )
    tb1 = Trainer(cfg_b1, corpus=corpus, tokenizer=tok, verbose=False)
    tb1.schedule.max_steps = 4
    tb1.fit()
    ckpt = tb1._save("step_2")
    tb1.close()

    cfg_b2 = TrainConfig(
        run_name="mix_b",
        model=mc,
        data=DataConfig(vocab_size=tok.vocab_size),
        batch_size=1,
        grad_accum_steps=1,
        max_steps=4,
        eval_interval=100,
        checkpoint_interval=100,
        checkpoint_dir=str(tmp_path / "mix_b"),
        mixture_manifest=str(man_path),
        resume=str(ckpt),
        seed=7,
    )
    tb2 = Trainer(cfg_b2, corpus=corpus, tokenizer=tok, verbose=False)
    tb2.fit()
    next_batch_b = tb2._train_batch()
    dropout_states_b = [m._rng.bit_generator.state for m in _iter_dropouts(tb2.model)]
    sampler_state_b = tb2.batch_sampler.rng.bit_generator.state
    tb2.close()

    assert dropout_states_a == dropout_states_b
    assert sampler_state_a == sampler_state_b
    assert np.array_equal(next_batch_a[0], next_batch_b[0])
    assert np.array_equal(next_batch_a[1], next_batch_b[1])
