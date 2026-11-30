"""Benchmark harness: NumPy engine vs PyTorch (CPU/CUDA), measured not assumed.

Rules from the migration plan sections 7 and 8 that this file actually enforces:

* The same model configuration, batch size and sequence length are used for
  every backend.
* The GPU is warmed up before timing.
* ``torch.cuda.synchronize()`` brackets the timed region, otherwise async
  kernels would report impossible throughput.
* Nothing is extrapolated: each backend runs its own steps and is timed.
* A backend that cannot run (no CUDA, no torch) is reported as unavailable
  rather than skipped silently.
"""

from __future__ import annotations

import json
import platform
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from ..config import ModelConfig

__all__ = ["benchmark_backends", "BenchResult"]


@dataclass
class BenchResult:
    backend: str
    available: bool
    device: str = ""
    precision: str = "fp32"
    tokens_per_second: float = 0.0
    steps_per_second: float = 0.0
    ms_per_step: float = 0.0
    ms_per_step_std: float = 0.0
    peak_memory_mb: float = 0.0
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "backend": self.backend, "available": self.available,
            "device": self.device, "precision": self.precision,
            "tokens_per_second": round(self.tokens_per_second, 1),
            "steps_per_second": round(self.steps_per_second, 3),
            "ms_per_step": round(self.ms_per_step, 2),
            "ms_per_step_std": round(self.ms_per_step_std, 2),
            "peak_memory_mb": round(self.peak_memory_mb, 1),
            "notes": self.notes,
        }


def _make_batch(batch_size: int, ctx: int, vocab: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, vocab, size=(batch_size, ctx)).astype(np.int64)
    y = rng.integers(0, vocab, size=(batch_size, ctx)).astype(np.int64)
    return x, y


# ---------------------------------------------------------------------------
def bench_numpy(cfg: ModelConfig, batch_size: int, steps: int,
                warmup: int = 2) -> BenchResult:
    try:
        from ..model.transformer import build_model
        from ..engine.optim import AdamW
    except Exception as exc:  # pragma: no cover
        return BenchResult("numpy", False, notes=[str(exc)])

    model = build_model(cfg, seed=0)
    opt = AdamW(model.parameters(), lr=1e-4)
    x, y = _make_batch(batch_size, cfg.context_length, cfg.vocab_size)
    times: List[float] = []
    for i in range(warmup + steps):
        t0 = time.perf_counter()
        model.zero_grad()
        _, loss = model(x, targets=y)
        loss.backward()
        opt.step()
        dt = time.perf_counter() - t0
        if i >= warmup:
            times.append(dt)
    med = statistics.median(times)
    tps = batch_size * cfg.context_length / med
    return BenchResult("numpy", True, device="cpu", precision="fp32",
                       tokens_per_second=tps, steps_per_second=1 / med,
                       ms_per_step=med * 1e3,
                       ms_per_step_std=statistics.pstdev(times) * 1e3)


def bench_torch(cfg: ModelConfig, batch_size: int, steps: int,
                device: str = "cpu", precision: str = "fp32",
                warmup: int = 3) -> BenchResult:
    try:
        import torch
        from .model import build_torch_model
    except Exception as exc:  # pragma: no cover
        return BenchResult(f"torch-{device}-{precision}", False, notes=[str(exc)])

    if device == "cuda" and not torch.cuda.is_available():
        return BenchResult(f"torch-cuda-{precision}", False, device="cuda",
                           notes=["CUDA is not available on this machine"])

    dev = torch.device(device)
    model = build_torch_model(cfg, seed=0, device=dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    autocast = (precision != "fp32" and device == "cuda")
    dtype = torch.bfloat16 if precision == "bf16" else (
        torch.float16 if precision == "fp16" else None)
    scaler = torch.amp.GradScaler("cuda", enabled=(precision == "fp16"))

    xs, ys = _make_batch(batch_size, cfg.context_length, cfg.vocab_size)
    xb = torch.from_numpy(xs).to(dev)
    yb = torch.from_numpy(ys).to(dev)
    notes: List[str] = []

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    times: List[float] = []
    for i in range(warmup + steps):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype, enabled=autocast):
            _, loss = model(xb, yb)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if i >= warmup:
            times.append(dt)

    med = statistics.median(times)
    peak = (torch.cuda.max_memory_allocated() / 1e6) if device == "cuda" else 0.0
    if device == "cuda":
        notes.append(f"{torch.cuda.get_device_name(0)}")
    return BenchResult(f"torch-{device}-{precision}", True, device=device,
                       precision=precision,
                       tokens_per_second=batch_size * cfg.context_length / med,
                       steps_per_second=1 / med, ms_per_step=med * 1e3,
                       ms_per_step_std=statistics.pstdev(times) * 1e3,
                       peak_memory_mb=peak, notes=notes)


def benchmark_backends(cfg: ModelConfig, batch_size: int = 8, steps: int = 5,
                       include_numpy: bool = True) -> Dict[str, Any]:
    """Run every backend that *can* run here and return measured results."""
    results: List[BenchResult] = []

    if include_numpy:
        results.append(bench_numpy(cfg, batch_size, steps))

    results.append(bench_torch(cfg, batch_size, steps, device="cpu", precision="fp32"))

    try:
        import torch
        has_cuda = torch.cuda.is_available()
    except Exception:
        has_cuda = False
    if has_cuda:
        results.append(bench_torch(cfg, batch_size, steps, device="cuda", precision="fp32"))
        results.append(bench_torch(cfg, batch_size, steps, device="cuda", precision="bf16"))
        results.append(bench_torch(cfg, batch_size, steps, device="cuda", precision="fp16"))
    else:
        results.append(BenchResult("torch-cuda-*", False, device="cuda",
                                   notes=["CUDA not available; GPU paths were NOT measured"]))

    baseline = next((r for r in results if r.backend == "numpy" and r.available), None)
    rows = []
    for r in results:
        d = r.to_dict()
        if baseline and r.available and r.tokens_per_second > 0:
            d["speedup_vs_numpy"] = round(r.tokens_per_second / baseline.tokens_per_second, 2)
        rows.append(d)

    return {
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": _torch_version(),
            "cuda": _cuda_name(),
            "cpu_count": __import__("os").cpu_count(),
        },
        "model": {"params": _param_count(cfg), "context_length": cfg.context_length,
                  "batch_size": batch_size, "vocab_size": cfg.vocab_size},
        "results": rows,
        "honesty_note": ("Every row is a measurement on the machine named in "
                         "'environment'. Unavailable backends are listed as "
                         "available=false and were not estimated."),
    }


def _torch_version() -> Optional[str]:
    try:
        import torch
        return torch.__version__
    except Exception:
        return None


def _cuda_name() -> Optional[str]:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return None


def _param_count(cfg: ModelConfig) -> int:
    from .model import TorchBoxzLM
    return TorchBoxzLM(cfg).num_parameters()
