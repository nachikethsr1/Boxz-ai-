"""Profile one PyTorch training step to find real CPU-side bottlenecks.

The plan (section 13) says not to reach for Rust until profiling shows a CPU
bottleneck.  This is that profiling, and it is deliberately split so the answer
is useful on both CPU-only and GPU machines:

    data      batch construction + transfer (TorchBatchStream / host->device)
    forward   model forward pass
    backward  loss.backward()
    optim     optimizer step + scaler + clipping

On a GPU box, a large ``data`` share means the input pipeline is starving the
accelerator -- the only situation in which a faster data engine (e.g. Rust)
would pay for itself.  On CPU, ``forward``/``backward`` dominate and no host-side
work can fix it.

Every phase is timed with ``perf_counter`` and, on CUDA, bracketed by
``torch.cuda.synchronize()``.
"""

from __future__ import annotations

import json
import statistics
import time
from typing import Any, Dict, List, Optional

__all__ = ["profile_training_step"]


def profile_training_step(cfg, batch_size: int = 8, steps: int = 30,
                           warmup: int = 5, device: Optional[str] = None,
                           precision: str = "fp32") -> Dict[str, Any]:
    import numpy as np
    import torch

    from .model import build_torch_model
    from .trainer import TorchBatchStream

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    on_cuda = device == "cuda" and torch.cuda.is_available()

    model = build_torch_model(cfg, seed=0, device=device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    amp = precision != "fp32" and on_cuda
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(precision == "fp16" and on_cuda))

    # Synthetic tokens through the *real* batch stream, so the measured cost is
    # the cost the trainer actually pays.
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, cfg.vocab_size, size=max(4096, batch_size * cfg.context_length * 20))
    stream = TorchBatchStream(tokens, batch_size, cfg.context_length, seed=0)

    phases: Dict[str, List[float]] = {"data": [], "forward": [], "backward": [], "optim": []}

    def sync() -> None:
        if on_cuda:
            torch.cuda.synchronize()

    for i in range(warmup + steps):
        record = i >= warmup

        sync(); t0 = time.perf_counter()
        xs, ys = stream.next_batch()
        xb = torch.from_numpy(xs).to(device, non_blocking=on_cuda)
        yb = torch.from_numpy(ys).to(device, non_blocking=on_cuda)
        sync(); t1 = time.perf_counter()

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype, enabled=amp):
            _, loss = model(xb, yb)
        sync(); t2 = time.perf_counter()

        scaler.scale(loss).backward()
        sync(); t3 = time.perf_counter()

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sync(); t4 = time.perf_counter()

        if record:
            phases["data"].append(t1 - t0)
            phases["forward"].append(t2 - t1)
            phases["backward"].append(t3 - t2)
            phases["optim"].append(t4 - t3)

    med = {k: statistics.median(v) for k, v in phases.items()}
    total = sum(med.values())
    breakdown = {k: {"ms": round(v * 1e3, 3),
                     "share_pct": round(100.0 * v / total, 1) if total else 0.0}
                 for k, v in med.items()}

    tokens_per_step = batch_size * cfg.context_length
    tokens_per_second = tokens_per_step / total if total else 0.0

    # ------------------------------------------------------------------
    # verdict: is a host-side rewrite worth it?
    # ------------------------------------------------------------------
    data_share = breakdown["data"]["share_pct"]
    if not on_cuda:
        verdict = (
            "CPU-only run: forward+backward are %.1f%% of the step. A faster "
            "host data engine cannot fix CPU-bound matmuls, so Rust is not "
            "justified by this profile."
            % (breakdown["forward"]["share_pct"] + breakdown["backward"]["share_pct"]))
        rust_justified = False
    elif data_share >= 25.0:
        verdict = (
            "The input pipeline is %.1f%% of the step -- the accelerator is "
            "starved. A faster host data path is worth investigating, and "
            "pinned memory + more DataLoader workers should be tried before "
            "writing Rust." % data_share)
        rust_justified = True
    else:
        verdict = (
            "Data loading is only %.1f%% of the step; the GPU is compute-bound. "
            "A faster data engine would change nothing. Rust is not justified."
            % data_share)
        rust_justified = False

    return {
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": device,
        "on_cuda": on_cuda,
        "precision": precision,
        "batch_size": batch_size,
        "context_length": cfg.context_length,
        "steps_timed": steps,
        "params": sum(p.numel() for p in model.parameters()),
        "ms_per_step_total": round(total * 1e3, 3),
        "tokens_per_second": round(tokens_per_second, 1),
        "breakdown": breakdown,
        "data_share_pct": data_share,
        "rust_justified_by_this_profile": rust_justified,
        "verdict": verdict,
    }
