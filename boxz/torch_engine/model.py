"""PyTorch implementation of the Boxz decoder-only Transformer.

This is a *drop-in numerical equivalent* of :mod:`boxz.model.transformer`, not a
redesign.  Parameter names and shapes match the NumPy engine exactly so a
checkpoint can be converted losslessly (see :mod:`boxz.torch_engine.convert`).

Design rules taken from the migration plan:

* Same architecture: learned positional embeddings, pre-norm blocks, fused QKV
  projection, tied output embeddings, GELU, LayerNorm.
* Same parameter names/shapes, so conversion is a pure copy, never a reshape
  guess.
* CUDA when available, CPU fallback otherwise.  The fallback is not an
  afterthought: every test in this repository runs on it.
* Device/dtype are explicit.  No implicit CPU<->GPU copies in the train loop.

Nothing here is imported at package import time: ``torch`` is optional and the
NumPy engine remains the reference implementation.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig

__all__ = ["TorchBoxzLM", "build_torch_model"]


def _activation(kind: str):
    if kind == "gelu":
        # The NumPy engine implements the *tanh approximation* of GELU
        # (y = 0.5x(1+tanh(c(x+0.044715x^3))), the GPT-2 formulation), while
        # torch.nn.functional.gelu defaults to the exact erf definition.  The
        # two agree to O(1e-3) on individual activations but diverge through
        # six blocks: measured max |logit diff| 5.08 on a trained checkpoint,
        # which changed the sampled text.  approximate="tanh" is required for
        # numerical equivalence; do not "simplify" this away.
        return lambda x: F.gelu(x, approximate="tanh")
    if kind == "relu":
        return F.relu
    if kind == "silu":
        return F.silu
    raise ValueError(f"unknown activation {kind!r}")


class TorchLayerNorm(nn.Module):
    """LayerNorm with the Boxz parameter names (``gamma`` / ``beta``)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (x.shape[-1],), self.gamma, self.beta, self.eps)


class TorchRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.gamma


def _norm_layer(cfg: ModelConfig, dim: int) -> nn.Module:
    if cfg.norm == "rmsnorm":
        return TorchRMSNorm(dim, eps=cfg.norm_eps)
    return TorchLayerNorm(dim, eps=cfg.norm_eps)


class TorchCausalSelfAttention(nn.Module):
    """Fused-QKV causal multi-head self-attention (numerically matches NumPy)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        d = cfg.d_model
        if d % cfg.n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.n_head = cfg.n_head
        self.head_dim = d // cfg.n_head
        self.context_length = cfg.context_length
        self.dropout_p = float(cfg.dropout)
        self.qkv_proj = nn.Linear(d, 3 * d, bias=cfg.bias)
        self.o_proj = nn.Linear(d, d, bias=cfg.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        if T > self.context_length:
            raise ValueError(f"sequence length {T} exceeds context_length {self.context_length}")
        H, Dh = self.n_head, self.head_dim

        qkv = self.qkv_proj(x).view(B, T, 3, H, Dh)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        q = q.transpose(1, 2)      # (B, H, T, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # is_causal gives the exact lower-triangular mask the NumPy engine builds,
        # using the fused SDPA kernel (Flash on CUDA, math fallback on CPU).
        y = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(y)


class TorchMLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        d, f = cfg.d_model, int(cfg.d_ff or 4 * cfg.d_model)
        self.fc_in = nn.Linear(d, f, bias=cfg.bias)
        self.fc_out = nn.Linear(f, d, bias=cfg.bias)
        self.dropout_p = float(cfg.dropout)
        self.act = _activation(cfg.activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc_in(x))
        h = self.fc_out(h)
        return F.dropout(h, self.dropout_p, training=self.training)


class TorchBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.ln_attn = _norm_layer(cfg, d)
        self.attn = TorchCausalSelfAttention(cfg)
        self.ln_mlp = _norm_layer(cfg, d)
        self.mlp = TorchMLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_attn(x))
        x = x + self.mlp(self.ln_mlp(x))
        return x


class TorchBoxzLM(nn.Module):
    """The Boxz Transformer in PyTorch with identical parameter naming."""

    def __init__(self, cfg: ModelConfig, seed: Optional[int] = None) -> None:
        super().__init__()
        self.cfg = cfg
        d, v = cfg.d_model, cfg.vocab_size

        self.tok_emb = nn.Embedding(v, d)
        if cfg.pos_embeddings == "learned":
            self.pos_emb = nn.Parameter(torch.zeros(cfg.context_length, d))
        else:
            self.register_parameter("pos_emb", None)

        self.blocks = nn.ModuleList([TorchBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_final = _norm_layer(cfg, d)
        self.dropout_p = float(cfg.dropout)

        if not cfg.tied_embeddings:
            self.lm_head = nn.Linear(d, v, bias=False)
        else:
            self.register_module("lm_head", None)

        self.apply(self._init_weights)
        if cfg.pos_embeddings == "learned":
            nn.init.normal_(self.pos_emb, mean=0.0, std=cfg.init_std)
        self.seed = seed

    # -- initialisation ----------------------------------------------------
    def _init_weights(self, module: nn.Module) -> None:
        std = float(self.cfg.init_std)
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)

    # -- forward -----------------------------------------------------------
    def forward(self, tokens: torch.Tensor,
                targets: Optional[torch.Tensor] = None,
                loss_weights: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run on integer token ids ``(B, T)``; returns ``(logits, loss)``."""
        if tokens.dim() != 2:
            raise ValueError(f"tokens must be (batch, seq); got shape {tuple(tokens.shape)}")
        B, T = tokens.shape
        if T > self.cfg.context_length:
            raise ValueError(f"sequence length {T} > context_length {self.cfg.context_length}")

        x = self.tok_emb(tokens)
        if self.pos_emb is not None:
            x = x + self.pos_emb[:T].to(x.dtype)
        x = F.dropout(x, self.dropout_p, training=self.training)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_final(x)

        if self.lm_head is not None:
            logits = self.lm_head(x)
        else:
            # Tied embeddings: logits = x @ tok_emb.weight.T
            logits = F.linear(x, self.tok_emb.weight)

        loss = None
        if targets is not None:
            flat = logits.reshape(B * T, -1).float()
            tgt = targets.reshape(B * T)
            if loss_weights is None:
                loss = F.cross_entropy(flat, tgt)
            else:
                per = F.cross_entropy(flat, tgt, reduction="none")
                w = loss_weights.reshape(B * T).float()
                loss = (per * w).sum() / w.sum().clamp_min(1e-8)
        return logits, loss

    # -- introspection -----------------------------------------------------
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_torch_model(cfg: ModelConfig, seed: Optional[int] = None,
                      device: str | torch.device = "cpu",
                      dtype: Optional[torch.dtype] = None) -> TorchBoxzLM:
    if seed is not None:
        torch.manual_seed(seed)
    model = TorchBoxzLM(cfg, seed=seed)
    if dtype is not None:
        model = model.to(dtype=dtype)
    return model.to(device)
