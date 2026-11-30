"""PyTorch engine for Boxz (optional, higher-throughput path).

The NumPy engine in :mod:`boxz.engine` remains the reference implementation and
stays fully functional.  This package adds a numerically equivalent PyTorch
implementation used when GPU training or higher throughput is wanted.

Importing this package requires ``torch``; importing ``boxz`` does not.
"""

from __future__ import annotations

__all__ = ["TorchBoxzLM", "build_torch_model", "torch_available"]


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def __getattr__(name: str):
    if name == "TorchBoxzLM":
        from .model import TorchBoxzLM
        return TorchBoxzLM
    if name == "build_torch_model":
        from .model import build_torch_model
        return build_torch_model
    raise AttributeError(name)
