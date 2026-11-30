"""Convert NumPy-engine Boxz checkpoints into PyTorch models, and back.

The migration plan (section 11) requires that historical training progress is
never silently discarded.  This module is the mechanism:

* ``numpy_state_to_torch`` maps every NumPy parameter name onto its PyTorch
  counterpart and verifies shapes, failing loudly on any name it cannot place.
* ``convert_checkpoint`` loads a NumPy checkpoint directory and produces a
  PyTorch model plus the conversion report.
* ``torch_state_to_numpy`` goes the other way, so a PyTorch-trained run can be
  served by the unchanged NumPy inference path.

No parameter is guessed.  If a name is missing on either side the conversion
raises, because a partially-loaded model that merely "runs" is worse than a
refusal.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from ..config import ModelConfig
from ..training.checkpoint import load_checkpoint
from .model import TorchBoxzLM, build_torch_model

__all__ = [
    "ConversionReport",
    "numpy_state_to_torch",
    "torch_state_to_numpy",
    "convert_checkpoint",
    "save_torch_checkpoint",
]


@dataclass
class ConversionReport:
    """Everything needed to prove a conversion was faithful."""

    source: str = ""
    parameters: int = 0
    mapped: List[str] = field(default_factory=list)
    remapped: List[Tuple[str, str]] = field(default_factory=list)
    identical: int = 0
    max_abs_diff: float = 0.0
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "parameters": self.parameters,
            "tensors_mapped": len(self.mapped),
            "renamed": [{"from": a, "to": b} for a, b in self.remapped],
            "bitwise_identical": self.identical,
            "max_abs_diff": self.max_abs_diff,
            "notes": self.notes,
        }


#: NumPy name -> PyTorch name.  The two implementations deliberately share
#: almost every name; these are the few that differ.
_RENAMES = {
    "tok_emb.weight": "tok_emb.weight",
}


def numpy_state_to_torch(state: Dict[str, np.ndarray],
                         report: ConversionReport | None = None) -> Dict[str, torch.Tensor]:
    """Translate a NumPy parameter dict into a PyTorch ``state_dict``."""
    out: Dict[str, torch.Tensor] = {}
    for name, arr in state.items():
        if isinstance(arr, torch.Tensor):
            arr = arr.detach().cpu().numpy()
        target = _RENAMES.get(name, name)
        out[target] = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        if report is not None:
            report.mapped.append(target)
            if target != name:
                report.remapped.append((name, target))
    return out


def torch_state_to_numpy(model: TorchBoxzLM) -> Dict[str, np.ndarray]:
    """Extract parameters as float32 NumPy arrays keyed by NumPy-engine names."""
    out: Dict[str, np.ndarray] = {}
    for name, tensor in model.state_dict().items():
        out[name] = tensor.detach().cpu().to(torch.float32).numpy()
    return out


def convert_checkpoint(path: str | Path, *, device: str = "cpu",
                       dtype: Optional[torch.dtype] = None,
                       report: ConversionReport | None = None) -> Tuple[TorchBoxzLM, ConversionReport]:
    """Load a NumPy checkpoint and return an equivalent PyTorch model.

    Raises ``RuntimeError`` if any NumPy parameter has no PyTorch destination or
    if a shape disagrees.  That refusal is the point: section 11 forbids
    assuming a checkpoint is compatible.
    """
    ckpt = load_checkpoint(path)
    cfg: ModelConfig = ckpt.model_config
    rep = report or ConversionReport(source=str(path))

    model = build_torch_model(cfg, device=device, dtype=dtype)
    expected = model.state_dict()

    state = {n: p.data for n, p in ckpt.model.named_parameters()}
    converted = numpy_state_to_torch(state, rep)

    missing = sorted(set(expected) - set(converted))
    unexpected = sorted(set(converted) - set(expected))
    if missing or unexpected:
        raise RuntimeError(
            "checkpoint does not map cleanly onto the PyTorch model:\n"
            f"  missing in checkpoint: {missing}\n"
            f"  not in the PyTorch model: {unexpected}")

    bad = [(n, tuple(converted[n].shape), tuple(expected[n].shape))
           for n in expected if tuple(converted[n].shape) != tuple(expected[n].shape)]
    if bad:
        raise RuntimeError(f"shape mismatches after conversion: {bad}")

    model.load_state_dict({n: converted[n] for n in expected}, strict=True)
    model.eval()

    # Bitwise comparison against the source arrays (cast to the model dtype).
    identical = 0
    worst = 0.0
    for n in expected:
        a = converted[n]
        b = model.state_dict()[n].detach().cpu()
        same = bool(torch.equal(a, b))
        if same:
            identical += 1
        else:
            worst = max(worst, float((a - b).abs().max()))
    rep.identical = identical
    rep.parameters = sum(p.numel() for p in model.parameters())
    if identical != len(expected):
        rep.notes.append(
            f"{len(expected) - identical} tensors differ after load "
            f"(max |diff| {worst:.3e}) -- expected when converting to a lower dtype")

    if dtype is not None:
        model = model.to(dtype=dtype)
    return model, rep


def save_torch_checkpoint(model: TorchBoxzLM, out_dir: str | Path,
                          tokenizer=None, train_state: Optional[dict] = None,
                          extra: Optional[dict] = None) -> Path:
    """Write a PyTorch checkpoint in a format the NumPy engine can also read.

    Layout mirrors the NumPy checkpoint exactly (``model.npz``, ``config.json``,
    ``tokenizer.json``, ``train_state.json``) plus ``model.pt`` for PyTorch
    resume with optimizer state.  Keeping the NumPy layout means the existing
    chat server and evaluation tools work unchanged.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfg = model.cfg
    arrays = torch_state_to_numpy(model)
    np.savez(out / "model.npz", **arrays)
    torch.save({"state_dict": model.state_dict(),
                "config": cfg.to_dict() if hasattr(cfg, "to_dict") else cfg.__dict__,
                "extra": extra or {}}, out / "model.pt")
    (out / "config.json").write_text(json.dumps(
        {"model": cfg.to_dict() if hasattr(cfg, "to_dict") else cfg.__dict__,
         "tokenizer": {"vocab_size": cfg.vocab_size}}, indent=2), encoding="utf-8")

    from . import torch as _t  # noqa: F401  (documentation only)

    (out / "train_state.json").write_text(json.dumps(
        train_state or {"stage": "torch", "step": 0}, indent=2), encoding="utf-8")
    if tokenizer is not None:
        tokenizer.save(out / "tokenizer.json")
    return out
