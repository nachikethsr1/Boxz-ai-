"""Causality and masking correctness for attention.

These exist because of a real, silent defect: ``ops.masked_softmax`` added a
finite ``-30`` bias to masked entries *before* taking the row max.  Softmax is
only invariant to a constant added to a whole row, so for large-magnitude scores
the masked entries won the softmax outright and position 0 attended exclusively
to future tokens.

The defect survived the existing test suite because
``test_causality_future_tokens_do_not_affect_past`` runs on a *randomly
initialised* model, whose logits are O(1) and therefore in the regime where the
bug is invisible.  A trained model has logits in the thousands.

Every test here uses magnitudes that a real checkpoint reaches.
"""

from __future__ import annotations

import numpy as np
import pytest

from boxz.engine import ops
from boxz.engine.tensor import Tensor


def _reference_softmax(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    x = np.where(mask, x, -np.inf)
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


@pytest.mark.parametrize("scale", [1.0, 1e2, 1e3, 1e4, 1e5])
def test_masked_softmax_matches_reference_at_every_magnitude(scale):
    """Masked entries must never receive weight, whatever the score scale."""
    mask = np.tril(np.ones((4, 4), dtype=bool))
    rng = np.random.default_rng(0)
    scores = (rng.normal(size=(1, 2, 4, 4)) * scale).astype(np.float32)
    got = np.asarray(ops.masked_softmax(Tensor(scores), mask, axis=-1).data)
    want = _reference_softmax(scores, mask)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)
    assert not np.isnan(got).any()
    np.testing.assert_allclose(got.sum(-1), 1.0, rtol=0, atol=1e-5)


def test_negative_large_scores_case_that_broke_production():
    """The exact score pattern observed on a trained 8.1M checkpoint."""
    mask = np.tril(np.ones((3, 3), dtype=bool))
    scores = np.array([[[-11168.9, -1.0, -1.0],
                        [-11121.7, -11323.6, -1.0],
                        [-11242.0, -11445.9, -11395.0]]], dtype=np.float32)
    got = np.asarray(ops.masked_softmax(Tensor(scores), mask, axis=-1).data)
    # the input is (1, 3, 3): one batch, one head, 3 positions
    # position 0 may only attend to itself
    assert got[0, 0, 0] == pytest.approx(1.0)
    assert got[0, 1, 0] == pytest.approx(1.0)
    # strictly-causal: nothing above the diagonal may receive weight
    assert np.all(got[0][~mask] == 0.0)


def test_masked_positions_are_exactly_zero():
    mask = np.tril(np.ones((5, 5), dtype=bool))
    scores = np.random.default_rng(1).normal(0, 1e4, (1, 3, 5, 5)).astype(np.float32)
    got = np.asarray(ops.masked_softmax(Tensor(scores), mask, axis=-1).data)
    assert np.all(got[:, :, ~mask] == 0.0)


def test_fully_masked_row_does_not_produce_nan():
    """A row with nothing to attend to must be finite (defensive)."""
    mask = np.zeros((2, 2), dtype=bool)
    scores = np.zeros((1, 1, 2, 2), dtype=np.float32)
    got = np.asarray(ops.masked_softmax(Tensor(scores), mask, axis=-1).data)
    assert not np.isnan(got).any()


def test_attention_cannot_see_the_future_at_realistic_magnitude():
    """The behavioural property the bug violated: logits at t don't depend on t+1."""
    from boxz.config import ModelConfig
    from boxz.model.transformer import build_model

    cfg = ModelConfig.from_dict({
        "vocab_size": 512, "n_layer": 2, "n_head": 2, "d_model": 32, "d_ff": 64,
        "context_length": 16, "dropout": 0.0, "norm": "layernorm",
        "activation": "gelu", "tied_embeddings": True,
        "pos_embeddings": "learned"})
    model = build_model(cfg, seed=0)
    # Blow the attention projections up so the scores become large-magnitude,
    # reproducing the trained-model regime inside a tiny, fast test.
    for blk in model.blocks:
        blk.attn.qkv_proj.weight.data *= 400.0
        blk.ln_attn.gamma.data *= 1.0
    model.eval()

    x = np.random.default_rng(2).integers(0, cfg.vocab_size, size=(1, 10))
    base, _ = model(x)
    base = np.asarray(base.data)

    for pos in (5, 8, 9):
        x2 = x.copy()
        x2[0, pos] = (x2[0, pos] + 13) % cfg.vocab_size
        changed, _ = model(x2)
        changed = np.asarray(changed.data)
        # positions strictly before `pos` must be untouched
        np.testing.assert_allclose(base[0, :pos], changed[0, :pos],
                                   rtol=0, atol=1e-3,
                                   err_msg=f"position {pos} leaked into the past")


# ---------------------------------------------------------------------------
# The PyTorch implementation must not repeat the NumPy bug.
# ---------------------------------------------------------------------------
torch = pytest.importorskip("torch")


def test_torch_sdpa_is_causal_exactly():
    """``is_causal=True`` must equal an explicit lower-triangular mask."""
    import torch.nn.functional as F

    torch.manual_seed(0)
    B, H, T, D = 2, 3, 7, 8
    q, k, v = (torch.randn(B, H, T, D) for _ in range(3))
    fused = F.scaled_dot_product_attention(q, k, v, is_causal=True)

    scores = (q @ k.transpose(-1, -2)) / (D ** 0.5)
    keep = torch.tril(torch.ones(T, T, dtype=torch.bool))
    weights = torch.softmax(scores.masked_fill(~keep, float("-inf")), -1)
    reference = weights @ v

    assert torch.allclose(fused, reference, atol=1e-6)


def test_torch_attention_cannot_see_the_future():
    """Behavioural: perturbing token t must not move outputs at positions < t."""
    import torch.nn.functional as F

    torch.manual_seed(1)
    B, H, T, D = 1, 2, 8, 8
    q, k, v = (torch.randn(B, H, T, D) for _ in range(3))
    base = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    for pos in (3, 6, T - 1):
        v2 = v.clone()
        v2[:, :, pos] += 50.0
        changed = F.scaled_dot_product_attention(q, k, v2, is_causal=True)
        assert torch.equal(base[:, :, :pos], changed[:, :, :pos]), \
            f"position {pos} leaked into the past"


def test_torch_block_is_causal_at_large_activation_scale():
    """The trained-model regime: large activations must not break causality."""
    from boxz.config import ModelConfig
    from boxz.torch_engine.model import build_torch_model

    cfg = ModelConfig.from_dict({
        "vocab_size": 512, "n_layer": 2, "n_head": 2, "d_model": 32, "d_ff": 64,
        "context_length": 16, "dropout": 0.0, "norm": "layernorm",
        "activation": "gelu", "tied_embeddings": True,
        "pos_embeddings": "learned"})
    model = build_torch_model(cfg, seed=0).eval()
    with torch.no_grad():
        for blk in model.blocks:
            blk.attn.qkv_proj.weight.mul_(400.0)

        tokens = torch.randint(0, cfg.vocab_size, (1, 10))
        base, _ = model(tokens)
        for pos in (5, 9):
            t2 = tokens.clone()
            t2[0, pos] = (t2[0, pos] + 13) % cfg.vocab_size
            changed, _ = model(t2)
            assert torch.allclose(base[0, :pos], changed[0, :pos], atol=1e-3), \
                f"position {pos} leaked into the past"
