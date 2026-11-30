"""GPU verification and profiling harness.

These tests run on CPU-only machines too.  Their job is to prove the harness
**cannot** report a GPU number when no GPU exists, because that is the failure
mode that would turn an unmeasured claim into a fake one.
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from boxz.config import ModelConfig
from boxz.torch_engine.gpu import (
    bench_gpu_configs,
    run_gpu_execution_check,
    verify_cuda,
)
from boxz.torch_engine.profile_step import profile_training_step

TINY = dict(vocab_size=512, n_layer=2, n_head=2, d_model=64, d_ff=128,
            context_length=32, dropout=0.0, norm="layernorm",
            activation="gelu", tied_embeddings=True, pos_embeddings="learned")


def _cfg():
    return ModelConfig.from_dict(TINY)


# ---------------------------------------------------------------------------
# availability reporting
# ---------------------------------------------------------------------------
def test_verify_cuda_reports_honestly():
    info = verify_cuda()
    assert isinstance(info["cuda_available"], bool)
    if not info["cuda_available"]:
        # a refusal must always carry a reason
        assert info["reason"], "an unavailable GPU must explain why"
        assert info["device_count"] == 0
        assert info["devices"] == []
    else:
        assert info["device_count"] >= 1
        assert info["devices"][0]["name"]
        assert info["devices"][0]["total_memory_gb"] > 0
        assert info["reason"] is None


def test_execution_check_never_claims_success_without_a_gpu():
    result = run_gpu_execution_check(_cfg())
    info = verify_cuda()
    if not info["cuda_available"]:
        assert result["executed_on_gpu"] is False
        assert result["reason"]
        assert "checks" not in result, "no device checks should be reported"
    else:
        assert result["executed_on_gpu"] is True
        checks = result["checks"]
        assert checks["all_params_on_cuda"]
        assert checks["all_grads_on_cuda"]
        assert checks["cpu_gpu_agree"]


# ---------------------------------------------------------------------------
# benchmark honesty
# ---------------------------------------------------------------------------
def test_gpu_bench_without_cuda_reports_no_measurement():
    result = bench_gpu_configs(_cfg(), batch_size=1, steps=1, include_compile=False)
    rows = result["results"]
    assert rows, "the harness must still return a row explaining the situation"
    for row in rows:
        if not row["available"]:
            assert row["tokens_per_second"] == 0.0
            assert row["ms_per_step"] == 0.0
            assert row["notes"], "an unmeasured backend must say why"
            # utilisation must be null, never a fabricated 0
            assert row["gpu_util_mean_pct"] is None
    if not verify_cuda()["cuda_available"]:
        assert "NO GPU MEASUREMENT POSSIBLE" in result["verdict"]


def test_gpu_bench_reports_workload_so_numbers_are_comparable():
    result = bench_gpu_configs(_cfg(), batch_size=4, steps=2, include_compile=False)
    w = result["workload"]
    assert w["batch_size"] == 4
    assert w["context_length"] == TINY["context_length"]
    assert w["steps_timed"] == 2
    assert w["params"] > 0


# ---------------------------------------------------------------------------
# profiling
# ---------------------------------------------------------------------------
def test_profile_splits_the_step_and_sums_to_the_total():
    r = profile_training_step(_cfg(), batch_size=2, steps=4, warmup=1, device="cpu")
    b = r["breakdown"]
    assert set(b) == {"data", "forward", "backward", "optim"}
    parts = sum(v["ms"] for v in b.values())
    assert parts == pytest.approx(r["ms_per_step_total"], rel=0.05)
    shares = sum(v["share_pct"] for v in b.values())
    assert shares == pytest.approx(100.0, abs=1.0)
    assert b["forward"]["ms"] > 0 and b["backward"]["ms"] > 0


def test_profile_gives_a_verdict_about_rust():
    r = profile_training_step(_cfg(), batch_size=2, steps=3, warmup=1, device="cpu")
    assert isinstance(r["rust_justified_by_this_profile"], bool)
    assert r["verdict"]
    if not r["on_cuda"]:
        # On CPU the answer is always "a host-side rewrite cannot help"
        assert r["rust_justified_by_this_profile"] is False


def test_profile_is_json_serialisable():
    r = profile_training_step(_cfg(), batch_size=2, steps=3, warmup=1, device="cpu")
    json.dumps(r)          # must not raise
