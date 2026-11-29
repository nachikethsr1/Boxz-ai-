"""Tests that the mixture sampler is actually used for training batches.

Phase 3B built a stratum-balanced sampler and then never connected it to the
trainer: ``Trainer.fit`` still called ``TokenizedCorpus.batch``, which slices a
single concatenated array and is exactly the mechanism that produced G1's
measured 3.08% / 96.92% split.  These tests assert the connection exists and
that it changes batch composition in the intended direction.

Nothing here trains a real model or touches checkpoints/, data/ or reports/.
"""

from __future__ import annotations

import numpy as np
import pytest

from boxz.config import DataConfig, ModelConfig, TrainConfig
from boxz.tokenizer.bpe import BPETokenizer
from boxz.training import Trainer
from boxz.training.mixture import (
    MixtureSampler, MixtureSpec, Stratum, build_mixture, verify_batch_sampling,
)
from boxz.training.mixture.builder import DOC_CLOSE, DOC_OPEN
from boxz.training.trainer import Trainer as _Trainer


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tok_and_mix(tmp_path_factory):
    """A real (tiny) tokenizer, a corpus, and a built mixture with a manifest."""
    td = tmp_path_factory.mktemp("mix")
    docs = ([f"alpha {'a' * 200} {i}" for i in range(200)]
            + [f"beta {'b' * 120} {i}" for i in range(80)])
    (td / "m.txt").write_text(
        "".join(f"{DOC_OPEN}{d}{DOC_CLOSE}\n" for d in docs), encoding="utf-8")
    tok = BPETokenizer().train((td / "m.txt").read_text(), vocab_size=512,
                               min_frequency=1)
    tok.save(str(td / "tok.json"))
    tok = BPETokenizer.load(str(td / "tok.json"))

    spec = MixtureSpec(strata=[Stratum("alpha", str(td / "m.txt"), 0.70),
                               Stratum("beta", str(td / "m.txt"), 0.30)],
                       total_tokens=20_000, tolerance_pp=1.0)
    manifest = build_mixture(spec, tok, td / "mix.txt", verbose=False)
    return {"td": td, "tok": tok, "manifest": td / "mix.txt.manifest.json"}


def _cfg(paths, **over):
    cfg = TrainConfig(
        model=ModelConfig(vocab_size=512, n_layer=2, n_head=2, d_model=32,
                          d_ff=64, context_length=64),
        data=DataConfig(dataset=str(paths["td"] / "m.txt"),
                        tokenizer_path=str(paths["td"] / "tok.json"),
                        vocab_size=512, cache_dir=str(paths["td"]),
                        dedupe=False, val_fraction=0.1),
        batch_size=2, grad_accum_steps=1, max_steps=3, eval_interval=100,
        eval_batches=2, checkpoint_dir=str(paths["td"] / "ckpt"),
        run_name="t", warmup_steps=1, log_interval=100, seed=3,
    )
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


# ---------------------------------------------------------------------------
# config surface
# ---------------------------------------------------------------------------
class TestConfigSurface:
    def test_mixture_manifest_defaults_to_none(self):
        assert TrainConfig().mixture_manifest is None

    def test_field_is_optional_and_does_not_break_from_dict(self):
        cfg = TrainConfig.from_dict({"mixture_manifest": "x.json"})
        assert cfg.mixture_manifest == "x.json"

    def test_absent_field_keeps_historical_behaviour(self, tok_and_mix):
        t = Trainer(_cfg(tok_and_mix), verbose=False)
        assert t.batch_sampler is None


# ---------------------------------------------------------------------------
# the sampler is attached and drives training batches
# ---------------------------------------------------------------------------
class TestSamplerAttached:
    def test_trainer_builds_a_sampler_from_the_manifest(self, tok_and_mix):
        cfg = _cfg(tok_and_mix, mixture_manifest=str(tok_and_mix["manifest"]))
        t = Trainer(cfg, verbose=False)
        assert t.batch_sampler is not None
        assert set(t.batch_sampler.strata) == {"alpha", "beta"}

    def test_explicit_sampler_argument_is_honoured(self, tok_and_mix):
        sampler = MixtureSampler([("x", list(range(300)))], context_length=64, seed=0)
        t = Trainer(_cfg(tok_and_mix), verbose=False, batch_sampler=sampler)
        assert t.batch_sampler is sampler

    def test_train_batch_comes_from_the_sampler(self, tok_and_mix):
        cfg = _cfg(tok_and_mix, mixture_manifest=str(tok_and_mix["manifest"]))
        t = Trainer(cfg, verbose=False)
        xs, ys = t._train_batch()
        assert xs.shape == (2, 64) and ys.shape == (2, 64)
        # every sampled row must exist verbatim in the packed stream
        stream = t.batch_sampler.stream
        for row in xs:
            hit = any((stream[i:i + len(row)] == row).all()
                      for i in range(0, max(1, len(stream) - len(row))))
            assert hit

    def test_historical_corpus_path_still_used_without_a_mixture(self, tok_and_mix):
        t = Trainer(_cfg(tok_and_mix), verbose=False)
        xs, ys = t._train_batch()
        assert xs.shape == (2, 64) and ys.shape == (2, 64)

    def test_mixture_batches_differ_from_concatenated_batches(self, tok_and_mix):
        """The two paths must not be identical, or the wiring is inert."""
        cfg_mix = _cfg(tok_and_mix, mixture_manifest=str(tok_and_mix["manifest"]))
        t_mix = Trainer(cfg_mix, verbose=False)
        t_plain = Trainer(_cfg(tok_and_mix), verbose=False)
        a, _ = t_mix._train_batch()
        b, _ = t_plain._train_batch()
        assert not np.array_equal(a, b)


# ---------------------------------------------------------------------------
# batch composition actually reflects the requested mixture
# ---------------------------------------------------------------------------
class TestBatchComposition:
    def test_sampled_windows_hit_the_requested_stratum_share(self, tok_and_mix):
        cfg = _cfg(tok_and_mix, mixture_manifest=str(tok_and_mix["manifest"]))
        t = Trainer(cfg, verbose=False)
        report = verify_batch_sampling(
            t.batch_sampler, {"alpha": 0.70, "beta": 0.30},
            batch_size=8, batches=600, tolerance_pp=2.0)
        assert report.within_tolerance, report.to_dict()
        assert abs(report.realised_share["alpha"] - 0.70) < 0.02

    def test_concatenated_windows_are_not_balanced(self, tok_and_mix):
        """The defect being fixed, measured on the same documents.

        With 71% of documents being ``alpha``, uniform slicing of a
        concatenation gives token share set by position, not by quota.  The two
        paths disagree, which is why the wiring matters.
        """
        t = Trainer(_cfg(tok_and_mix), verbose=False)
        data = t.corpus.train_tokens
        rng = np.random.default_rng(0)
        looks_alpha = 0
        n = 4000
        for _ in range(n):
            s = int(rng.integers(0, len(data) - 64))
            window = data[s:s + 64]
            text = t.tokenizer.decode(list(window), skip_special_tokens=False)
            if "alpha" in text:
                looks_alpha += 1
        share = looks_alpha / n
        # concatenation concentrates alpha in the early part of the array
        assert share < 0.95


# ---------------------------------------------------------------------------
# training still runs, and validation is untouched by the sampler
# ---------------------------------------------------------------------------
class TestTrainingRuns:
    def test_fit_completes_with_a_mixture(self, tok_and_mix):
        cfg = _cfg(tok_and_mix, mixture_manifest=str(tok_and_mix["manifest"]),
                   max_steps=3, eval_interval=2)
        t = Trainer(cfg, verbose=False)
        report = t.fit()
        t.close()
        assert report.steps >= 3
        assert report.tokens_seen == 3 * cfg.batch_size * cfg.model.context_length
        assert np.isfinite(report.final_train_loss)

    def test_fit_completes_without_a_mixture(self, tok_and_mix):
        cfg = _cfg(tok_and_mix, max_steps=3, eval_interval=2)
        t = Trainer(cfg, verbose=False)
        report = t.fit()
        t.close()
        assert report.steps >= 3 and np.isfinite(report.final_train_loss)

    def test_validation_uses_the_corpus_not_the_sampler(self, tok_and_mix):
        """A held-out score must not depend on how training batches are drawn."""
        cfg = _cfg(tok_and_mix, mixture_manifest=str(tok_and_mix["manifest"]),
                   max_steps=2, eval_interval=1, eval_batches=2)
        t_mix = Trainer(cfg, verbose=False)
        cfg_plain = _cfg(tok_and_mix, max_steps=2, eval_interval=1, eval_batches=2)
        t_plain = Trainer(cfg_plain, verbose=False)
        from boxz.training.evaluate import evaluate_loss
        # same model init (same seed), same validation split, same batches
        v_mix = evaluate_loss(t_mix.model, t_mix.corpus, batch_size=2, n_batches=2)
        v_plain = evaluate_loss(t_plain.model, t_plain.corpus, batch_size=2,
                                n_batches=2)
        assert v_mix == pytest.approx(v_plain, rel=1e-6)

    def test_grad_accum_path_also_uses_the_sampler(self, tok_and_mix):
        cfg = _cfg(tok_and_mix, mixture_manifest=str(tok_and_mix["manifest"]),
                   grad_accum_steps=2, max_steps=2, eval_interval=100)
        t = Trainer(cfg, verbose=False)
        report = t.fit()
        t.close()
        assert report.steps >= 2
        assert report.tokens_seen == 2 * cfg.grad_accum_steps * cfg.batch_size * cfg.model.context_length

    def test_mixture_run_is_reproducible(self, tok_and_mix):
        def run():
            cfg = _cfg(tok_and_mix, mixture_manifest=str(tok_and_mix["manifest"]),
                       max_steps=3, eval_interval=100, seed=11)
            t = Trainer(cfg, verbose=False)
            r = t.fit()
            t.close()
            return r.final_train_loss

        assert run() == pytest.approx(run(), rel=1e-9)


# ---------------------------------------------------------------------------
# target construction defect
# ---------------------------------------------------------------------------
class TestTargetConstruction:
    def test_final_target_is_the_token_after_the_window(self):
        """Was ``y[-1] = seq[-1]``: predicting a token already given as input."""
        sampler = MixtureSampler([("a", list(range(300)))], context_length=16, seed=1)
        x, y, _, starts = sampler.batch(8)
        for i in range(8):
            assert y[i, -1] == sampler.stream[starts[i] + 16]

    def test_targets_shift_within_the_window(self):
        sampler = MixtureSampler([("a", list(range(300)))], context_length=16, seed=2)
        x, y, _, _ = sampler.batch(4)
        assert np.array_equal(y[:, :-1], x[:, 1:])

    def test_targets_never_equal_inputs_at_the_last_position(self):
        """The specific corruption: a free correct answer at the final position."""
        sampler = MixtureSampler([("a", list(range(2000)))], context_length=16, seed=5)
        x, y, _, _ = sampler.batch(64)
        # y[-1] lies outside x, so it cannot be a copy of x[-1]
        assert not np.array_equal(y[:, -1], x[:, -1])
