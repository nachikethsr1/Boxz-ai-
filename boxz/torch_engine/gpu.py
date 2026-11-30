"""CUDA verification and GPU benchmarking.

Three things this module refuses to do, each because it would produce a
misleading number:

1. Report a GPU result when no GPU is present.  ``verify_cuda`` reports
   ``available: false`` with the reason; nothing is extrapolated.
2. Time asynchronous CUDA work without synchronising.  Every timed region is
   bracketed by ``torch.cuda.synchronize()``.
3. Fill in GPU utilisation from a guess.  Utilisation is read from NVML when it
   is installed; when it is not, the field is ``None`` and says so.  A number
   that was nought-but-labelled-measured is worse than an admitted gap.
"""

from __future__ import annotations

import platform
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

__all__ = [
    "verify_cuda",
    "run_gpu_execution_check",
    "bench_gpu_configs",
    "GpuBenchResult",
]


# ---------------------------------------------------------------------------
# 1. availability
# ---------------------------------------------------------------------------
def verify_cuda() -> Dict[str, Any]:
    """Report exactly what CUDA support exists here. Never guesses."""
    out: Dict[str, Any] = {
        "torch_version": None,
        "torch_cuda_build": None,
        "cuda_available": False,
        "device_count": 0,
        "devices": [],
        "bf16_supported": False,
        "tf32_available": None,
        "sdpa_backends": [],
        "nvml_available": False,
        "reason": None,
    }
    try:
        import torch
    except ImportError:
        out["reason"] = "torch is not installed"
        return out

    out["torch_version"] = torch.__version__
    out["torch_cuda_build"] = torch.version.cuda
    out["cuda_available"] = bool(torch.cuda.is_available())

    if not out["cuda_available"]:
        if torch.version.cuda is None:
            out["reason"] = ("this torch build is CPU-only (torch.version.cuda is "
                             "None); install a CUDA wheel")
        else:
            out["reason"] = ("torch was built for CUDA but no device is visible "
                             "to the process (no driver / no GPU / not exposed "
                             "to the container)")
        out["sdpa_backends"] = _sdpa_backends()
        return out

    out["device_count"] = torch.cuda.device_count()
    for i in range(out["device_count"]):
        props = torch.cuda.get_device_properties(i)
        out["devices"].append({
            "index": i,
            "name": props.name,
            "total_memory_gb": round(props.total_memory / 1e9, 2),
            "major": props.major,
            "minor": props.minor,
            "multi_processor_count": props.multi_processor_count,
        })
    out["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    out["sdpa_backends"] = _sdpa_backends()
    try:
        import pynvml  # noqa: F401
        out["nvml_available"] = True
    except Exception:
        out["nvml_available"] = False

    # TF32 is a real correctness/perf trade-off on Ampere+, so probe it.
    try:
        out["tf32_available"] = hasattr(torch.backends.cuda.matmul, "allow_tf32")
    except Exception:
        out["tf32_available"] = None
    return out


def _sdpa_backends() -> List[str]:
    """Which fused attention kernels this build can use."""
    names: List[str] = []
    try:
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel

        probes = {
            "flash_attention": SDPBackend.FLASH_ATTENTION,
            "efficient_attention": SDPBackend.EFFICIENT_ATTENTION,
            "math": SDPBackend.MATH,
        }
        for name, backend in probes.items():
            try:
                q = torch.randn(2, 2, 16, 16)
                with sdpa_kernel(backend):
                    torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
                names.append(name)
            except Exception:
                continue
    except Exception:
        pass
    return names


# ---------------------------------------------------------------------------
# 2. proof that computation actually happened on the GPU
# ---------------------------------------------------------------------------
def run_gpu_execution_check(cfg=None) -> Dict[str, Any]:
    """Prove the model runs on CUDA *and* that gradients land on the device.

    Availability alone is not evidence: a model can be built on CPU and merely
    *claim* a CUDA device.  This checks parameter device, forward-pass device,
    gradient device, that a real optimizer step changes a weight, and that a
    CPU-vs-GPU logit comparison is within tolerance.
    """
    import torch

    info = verify_cuda()
    if not info["cuda_available"]:
        return {"executed_on_gpu": False, "reason": info["reason"], "verify": info}

    from ..config import ModelConfig
    from .model import build_torch_model

    if cfg is None:
        cfg = ModelConfig.from_dict({
            "vocab_size": 512, "n_layer": 2, "n_head": 2, "d_model": 64,
            "d_ff": 128, "context_length": 32, "dropout": 0.0,
            "norm": "layernorm", "activation": "gelu",
            "tied_embeddings": True, "pos_embeddings": "learned"})

    torch.manual_seed(0)
    model = build_torch_model(cfg, device="cuda").train()
    checks: Dict[str, Any] = {}

    checks["all_params_on_cuda"] = all(p.device.type == "cuda" for p in model.parameters())

    tokens = torch.randint(0, cfg.vocab_size, (2, 16), device="cuda")
    targets = torch.randint(0, cfg.vocab_size, (2, 16), device="cuda")
    _, loss = model(tokens, targets)
    checks["loss_device"] = str(loss.device)
    checks["loss_on_cuda"] = loss.device.type == "cuda"
    checks["loss_is_finite"] = bool(torch.isfinite(loss).item())

    before = model.tok_emb.weight.detach().clone()
    loss.backward()
    checks["all_grads_on_cuda"] = all(
        (p.grad is None) or p.grad.device.type == "cuda" for p in model.parameters())
    checks["has_grads"] = any(p.grad is not None for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    opt.step()
    checks["weights_changed_by_step"] = bool(
        not torch.equal(before, model.tok_emb.weight.detach()))

    # A CPU/GPU logit comparison, so "it ran" also means "it computed the same".
    model.eval()
    with torch.no_grad():
        gpu_logits, _ = model(tokens)
    cpu_model = build_torch_model(cfg, device="cpu").eval()
    cpu_model.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
    with torch.no_grad():
        cpu_logits, _ = cpu_model(tokens.detach().cpu())
    diff = (gpu_logits.detach().cpu() - cpu_logits).abs().max().item()
    checks["max_cpu_gpu_logit_diff"] = diff
    checks["cpu_gpu_agree"] = bool(diff < 0.05)

    peak = torch.cuda.max_memory_allocated() / 1e6 if info["cuda_available"] else None
    checks["peak_memory_mb"] = peak

    executed = all([
        checks["all_params_on_cuda"], checks["loss_on_cuda"],
        checks["loss_is_finite"], checks["has_grads"],
        checks["all_grads_on_cuda"], checks["weights_changed_by_step"],
        checks["cpu_gpu_agree"],
    ])
    return {"executed_on_gpu": executed, "reason": None if executed else
            "one or more device/gradient/parity checks failed",
            "checks": checks, "verify": info}


# ---------------------------------------------------------------------------
# 3. benchmarking
# ---------------------------------------------------------------------------
@dataclass
class GpuBenchResult:
    label: str
    available: bool
    precision: str = "fp32"
    tokens_per_second: float = 0.0
    steps_per_second: float = 0.0
    ms_per_step: float = 0.0
    ms_per_step_std: float = 0.0
    peak_memory_mb: float = 0.0
    reserved_memory_mb: float = 0.0
    gpu_util_mean_pct: Optional[float] = None
    gpu_util_max_pct: Optional[float] = None
    memory_util_mean_pct: Optional[float] = None
    compile_seconds: Optional[float] = None
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "available": self.available,
            "precision": self.precision,
            "tokens_per_second": round(self.tokens_per_second, 1),
            "steps_per_second": round(self.steps_per_second, 3),
            "ms_per_step": round(self.ms_per_step, 2),
            "ms_per_step_std": round(self.ms_per_step_std, 2),
            "peak_memory_mb": round(self.peak_memory_mb, 1),
            "reserved_memory_mb": round(self.reserved_memory_mb, 1),
            "gpu_util_mean_pct": (None if self.gpu_util_mean_pct is None
                                  else round(self.gpu_util_mean_pct, 1)),
            "gpu_util_max_pct": (None if self.gpu_util_max_pct is None
                                 else round(self.gpu_util_max_pct, 1)),
            "memory_util_mean_pct": (None if self.memory_util_mean_pct is None
                                     else round(self.memory_util_mean_pct, 1)),
            "compile_seconds": (None if self.compile_seconds is None
                                else round(self.compile_seconds, 1)),
            "notes": self.notes,
        }


class _NvmlSampler:
    """Reads GPU utilisation from NVML in a background thread.

    If NVML is unavailable the sampler yields ``None`` values rather than zeros,
    so a missing measurement is never presented as a real one.
    """

    def __init__(self) -> None:
        self.ok = False
        self._handle = None
        self.samples: List[int] = []
        self.mem_samples: List[int] = []
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.ok = True
        except Exception:
            self.ok = False

    def sample(self) -> None:
        if not self.ok:
            return
        try:
            rates = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
            self.samples.append(int(rates.gpu))
            self.mem_samples.append(int(rates.memory))
        except Exception:
            self.ok = False

    def summary(self):
        if not self.ok or not self.samples:
            return None, None, None
        return (sum(self.samples) / len(self.samples),
                max(self.samples),
                sum(self.mem_samples) / len(self.mem_samples))


def _bench_one(cfg, batch_size: int, steps: int, precision: str,
               label: str, compile_model: bool = False,
               warmup: int = 5, grad_accum: int = 1) -> GpuBenchResult:
    import torch
    from .model import build_torch_model

    if not torch.cuda.is_available():
        return GpuBenchResult(label, False, precision,
                              notes=["CUDA not available -- not measured"])

    dev = torch.device("cuda")
    torch.manual_seed(0)
    model = build_torch_model(cfg, seed=0, device=dev).train()

    compile_seconds = None
    if compile_model:
        if not hasattr(torch, "compile"):
            return GpuBenchResult(label, False, precision,
                                  notes=["torch.compile is unavailable in this build"])
        t0 = time.perf_counter()
        model = torch.compile(model)
        # force compilation with a dummy step before timing anything real
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(precision != "fp32")):
            out = model(torch.randint(0, cfg.vocab_size, (batch_size, cfg.context_length),
                                      device=dev))
        out[1].backward()
        torch.cuda.synchronize()
        compile_seconds = time.perf_counter() - t0

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    amp = precision != "fp32"
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(precision == "fp16"))

    xs = torch.randint(0, cfg.vocab_size, (batch_size, cfg.context_length), device=dev)
    ys = torch.randint(0, cfg.vocab_size, (batch_size, cfg.context_length), device=dev)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    sampler = _NvmlSampler()
    times: List[float] = []
    for i in range(warmup + steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            with torch.autocast("cuda", dtype=dtype, enabled=amp):
                _, loss = model(xs, ys)
            scaler.scale(loss / grad_accum).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()          # never time async kernels
        dt = time.perf_counter() - t0
        sampler.sample()
        if i >= warmup:
            times.append(dt)

    med = statistics.median(times)
    util_mean, util_max, mem_mean = sampler.summary()
    notes: List[str] = []
    if not sampler.ok:
        notes.append("GPU utilisation unavailable: pynvml not installed "
                     "(pip install nvidia-ml-py3)")
    tokens_per_step = batch_size * cfg.context_length * grad_accum
    return GpuBenchResult(
        label=label, available=True, precision=precision,
        tokens_per_second=tokens_per_step / med,
        steps_per_second=1.0 / med,
        ms_per_step=med * 1e3,
        ms_per_step_std=statistics.pstdev(times) * 1e3,
        peak_memory_mb=torch.cuda.max_memory_allocated() / 1e6,
        reserved_memory_mb=torch.cuda.max_memory_reserved() / 1e6,
        gpu_util_mean_pct=util_mean, gpu_util_max_pct=util_max,
        memory_util_mean_pct=mem_mean,
        compile_seconds=compile_seconds,
        notes=notes,
    )


def bench_gpu_configs(cfg, batch_size: int = 8, steps: int = 100,
                      include_compile: bool = True,
                      grad_accum: int = 1) -> Dict[str, Any]:
    """The comparison the plan asks for: FP32 vs BF16 vs FP16, plus compile.

    ``steps`` defaults to 100 so a full run is a real measurement of steady-state
    throughput rather than a three-step warm-up artefact.
    """
    info = verify_cuda()
    results: List[GpuBenchResult] = []

    if not info["cuda_available"]:
        results.append(GpuBenchResult(
            "cuda", False, notes=[info["reason"] or "CUDA unavailable"]))
        return {
            "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "environment": _env(info),
            "workload": {"params": _params(cfg), "batch_size": batch_size,
                         "context_length": cfg.context_length,
                         "grad_accum": grad_accum, "steps_timed": steps,
                         "warmup_steps": 5},
            "results": [r.to_dict() for r in results],
            "verdict": "NO GPU MEASUREMENT POSSIBLE: " + (info["reason"] or "CUDA unavailable"),
        }

    results.append(_bench_one(cfg, batch_size, steps, "fp32", "cuda-fp32",
                              grad_accum=grad_accum))
    bf16 = _bench_one(cfg, batch_size, steps, "bf16", "cuda-bf16",
                      grad_accum=grad_accum)
    results.append(bf16)
    if info["devices"] and info["devices"][0]["major"] >= 7:
        results.append(_bench_one(cfg, batch_size, steps, "fp16", "cuda-fp16",
                                  grad_accum=grad_accum))
    else:
        results.append(GpuBenchResult(
            "cuda-fp16", False, "fp16",
            notes=["skipped: fp16 needs compute capability >= 7.0"]))

    if include_compile:
        results.append(_bench_one(cfg, batch_size, steps, "bf16", "cuda-bf16-compiled",
                                  compile_model=True, grad_accum=grad_accum))

    fp32 = next((r for r in results if r.label == "cuda-fp32" and r.available), None)
    rows = []
    for r in results:
        d = r.to_dict()
        if fp32 and r.available and r.tokens_per_second > 0:
            d["speedup_vs_fp32"] = round(r.tokens_per_second / fp32.tokens_per_second, 2)
        rows.append(d)

    return {
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": _env(info),
        "workload": {"params": _params(cfg), "batch_size": batch_size,
                     "context_length": cfg.context_length,
                     "grad_accum": grad_accum, "steps_timed": steps,
                     "warmup_steps": 5},
        "results": rows,
        "verdict": ("measured on %s; every timing brackets torch.cuda.synchronize()"
                    % info["devices"][0]["name"]),
    }


def _env(info: Dict[str, Any]) -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": info.get("torch_version"),
        "torch_cuda_build": info.get("torch_cuda_build"),
        "cuda_available": info.get("cuda_available"),
        "devices": info.get("devices"),
        "bf16_supported": info.get("bf16_supported"),
        "sdpa_backends": info.get("sdpa_backends"),
        "nvml_available": info.get("nvml_available"),
    }


def _params(cfg) -> int:
    try:
        from .model import TorchBoxzLM
        return TorchBoxzLM(cfg).num_parameters()
    except Exception:
        return 0
