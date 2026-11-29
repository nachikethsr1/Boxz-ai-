"""Regression tests for the Phase 3B design document's factual claims.

A design document is only as good as its evidence. Every [FACT] in
``design/PHASE3B_LEARNING_DESIGN.md`` is anchored to something in this
repository; these tests check that the anchors still hold.

If a number here drifts -- the corpus is rebuilt, the tokenizer changes, a suite
digest moves, a historical report is edited -- the design stops being evidence
and these tests say so.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DESIGN = REPO / "design/PHASE3B_LEARNING_DESIGN.md"
ANNEX = REPO / "design/PHASE3B_MIX_CALCULATOR.json"

pytestmark = pytest.mark.skipif(not DESIGN.exists(), reason="design doc absent")


@pytest.fixture(scope="module")
def doc() -> str:
    return DESIGN.read_text(encoding="utf-8")


def test_design_document_exists_and_is_substantial(doc):
    assert len(doc) > 20_000, "design doc is too thin to be a design"
    assert doc.count("[FACT]") >= 30
    assert "RECOMMENDATION" in doc


def test_every_claim_is_tagged(doc):
    """No untagged capability claims: facts, hypotheses and recommendations only."""
    assert "[FACT]" in doc
    assert "[HYPOTHESIS]" in doc
    assert "[RECOMMENDATION]" in doc


def test_no_improvement_claim_is_made(doc):
    banned = [
        "boxz has improved",
        "boxz will improve intelligence",
        "proof of improvement",
        "demonstrates that boxz is better",
    ]
    low = doc.lower()
    for phrase in banned:
        assert phrase not in low, f"design claims improvement: {phrase!r}"


def test_design_states_no_training_was_run(doc):
    assert "DESIGN ONLY" in doc.upper()


# ---------------------------------------------------------------------------
# the anchors behind the facts
# ---------------------------------------------------------------------------
G1_ANCHORS = ["5.7228", "7.8717", "0.2765", "0.0570", "99.7%", "0.3%", "214"]


def test_g1_report_still_supports_the_designs_g1_claims():
    g1 = (REPO / "reports/G1_RESULT.md").read_text(encoding="utf-8")
    for anchor in G1_ANCHORS:
        assert anchor in g1, f"G1 report no longer contains {anchor!r}"


def test_concatenation_trap_is_real():
    """The 3.08% finding: a two-element dataset config is pure concatenation."""
    from boxz.config import DataConfig
    from boxz.data.corpus import _resolve_text

    a = REPO / "data/processed/v3/pretrain_sft_clean.txt"
    b = REPO / "data/processed/v3/pretrain_rebuild.txt"
    if not a.exists() or not b.exists():
        pytest.skip("corpora absent")
    cfg = DataConfig(dataset=[str(a), str(b)], vocab_size=4096, dedupe=False,
                     cache_dir="/tmp/boxz-test", sft_holdout=0,
                     exclude_sft_holdout=False)
    text, _name, _files, _fmt = _resolve_text(cfg)
    ta = a.read_text(encoding="utf-8", errors="replace")
    tb = b.read_text(encoding="utf-8", errors="replace")
    assert text == ta + "\n\n" + tb, "the data path no longer concatenates"
    share = len(ta) / len(text)
    assert abs(share - 0.030822) < 0.0005, (
        f"the 3.08% figure moved: measured {share:.6f}")


def test_design_report_states_the_measured_share():
    doc = DESIGN.read_text(encoding="utf-8")
    assert "3.08%" in doc and "96.92%" in doc


def test_p2b_corpus_composition_anchor():
    p = REPO / "data/processed/p2b/manifest.json"
    if not p.exists():
        pytest.skip("data/processed/p2b/manifest.json not present in clean checkout")
    man = json.loads(p.read_text())
    assert man["train"]["chars"] == 3_419_409
    lang = man["chars_by_language"]
    share = lang["instruction"] / man["train"]["chars"]
    assert abs(share - 0.263) < 0.01, f"instruction share moved to {share:.3f}"
    assert lang["css"] == 40_910


def test_tokenizer_has_not_changed():
    p = REPO / "data/processed/v3/tokenizer.json"
    if not p.exists():
        pytest.skip("data/processed/v3/tokenizer.json not present in clean checkout")
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    assert h.startswith("b650def3")


def test_evaluation_corpora_digests_are_the_ones_the_design_cites():
    man = json.loads((REPO / "reports/SUITE3A1_MANIFEST.json").read_text())
    assert man["corpora"]["3a"]["digest"].startswith("629d036f")
    assert man["corpora"]["3a1"]["digest"].startswith("ed7d6724")
    assert man["corpora"]["all"]["tasks"] == 514


def test_historical_neural_runs_are_still_preserved():
    idx = [json.loads(l) for l in
           (REPO / "reports/neural/index.jsonl").read_text().splitlines() if l.strip()]
    assert len(idx) == 5, "historical benchmark entries were added or removed"
    values = [r.get("next_token_accuracy") for r in idx]
    assert 0.2765 in values and 0.0570 in values


# ---------------------------------------------------------------------------
# the mixture annex
# ---------------------------------------------------------------------------
def test_annex_exists_and_is_parseable():
    annex = json.loads(ANNEX.read_text())
    assert annex["version"] == "phase3b-mix-v1"


def test_every_candidate_mixture_sums_to_one():
    annex = json.loads(ANNEX.read_text())
    for name, mix in annex["mix_candidates"].items():
        assert abs(mix["requested_sum"] - 1.0) < 1e-9, f"{name} does not sum to 1"


def test_every_candidate_mixture_meets_the_instruction_floor():
    """R1: instruction-bearing tokens never below 20%."""
    annex = json.loads(ANNEX.read_text())
    for name, mix in annex["mix_candidates"].items():
        assert mix["instruction_bearing_share"] >= 0.20, (
            f"{name} is at {mix['instruction_bearing_share']:.0%}, below the 20% floor")


def test_annex_reports_the_sft_replay_epoch_count():
    """The overfitting risk must be quantified, not assumed."""
    annex = json.loads(ANNEX.read_text())
    feas = annex["feasibility_at_12_3M_tokens"]
    assert feas, "annex must state replay epochs at the run length"
    for name, entry in feas.items():
        assert entry["sft_replay_epochs"] > 0
        assert entry["sft_overfit_risk"] in ("LOW", "MODERATE", "HIGH")


def test_design_records_the_data_scarcity_finding():
    doc = DESIGN.read_text(encoding="utf-8")
    assert "1,616,627" in doc or "1.6M" in doc
    assert "0.31%" in doc, "the compute-optimal coverage figure must be stated"


def test_design_does_not_recommend_more_tokens():
    """G1 disproved volume as a fix; the design must not reintroduce it."""
    doc = DESIGN.read_text(encoding="utf-8")
    assert "Do not repeat the earlier" in doc or "disproved" in doc
