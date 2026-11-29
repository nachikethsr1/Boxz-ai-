"""The checkpoint gate must be usable from real recorded artefacts.

``boxz/training/gate.py`` could decide, but nothing could give it a ``Metrics``
object from anything the project produces, so it was dead code outside its own
unit tests.  ``gate_io`` joins the neural benchmark index with suite records and
``boxz gate`` exposes the decision.

All tests are read-only: they read ``reports/neural/index.jsonl`` and write
nothing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from boxz.training.gate import Metrics, Status
from boxz.training.gate_io import (
    GateIOError, gate_report, join_metrics, load_neural_metrics,
    load_neural_row, probe_counts,
)

REPO = Path(__file__).resolve().parents[1]
INDEX = REPO / "reports/neural/index.jsonl"
V3 = "checkpoints/v3-sft/best"
G1 = "checkpoints/boxz-26m-2a/g1/best"


pytestmark = pytest.mark.skipif(not INDEX.exists(),
                                reason="reports/neural/index.jsonl absent")


# ---------------------------------------------------------------------------
# probe-count conversion
# ---------------------------------------------------------------------------
class TestProbeCounts:
    def test_one_in_nine_is_one_not_zero(self):
        """0.1111 must not round down to 0 -- that would fabricate a collapse."""
        assert probe_counts({"probe_accuracy": 0.1111}) == 1

    def test_zero_accuracy_is_zero_passes(self):
        assert probe_counts({"probe_accuracy": 0.0}) == 0

    def test_full_accuracy_is_all_passes(self):
        assert probe_counts({"probe_accuracy": 1.0}) == 9

    def test_absent_accuracy_stays_none(self):
        assert probe_counts({"probe_accuracy": None}) is None

    def test_inconsistent_accuracy_raises(self):
        with pytest.raises(GateIOError, match="not consistent"):
            probe_counts({"probe_accuracy": 0.5})       # 4.5/9

    def test_out_of_range_raises(self):
        with pytest.raises(GateIOError):
            probe_counts({"probe_accuracy": 2.0})


# ---------------------------------------------------------------------------
# reading the neural index
# ---------------------------------------------------------------------------
class TestNeuralIndex:
    def test_v3_row_reads_historical_values(self):
        row = load_neural_row(V3, INDEX)
        assert row["next_token_accuracy"] == 0.2765
        assert abs(row["probe_accuracy"] - 0.1111) < 1e-4

    def test_v3_metrics_are_one_of_nine(self):
        m = load_neural_metrics(V3, INDEX)
        assert m.probe_passes == 1 and m.probe_total == 9
        assert m.next_token_accuracy == 0.2765

    def test_g1_metrics_are_zero_of_nine(self):
        m = load_neural_metrics(G1, INDEX)
        assert m.probe_passes == 0
        assert m.next_token_accuracy == 0.057

    def test_unknown_checkpoint_raises_rather_than_returning_zeros(self):
        with pytest.raises(GateIOError, match="no row"):
            load_neural_metrics("checkpoints/does-not-exist/best", INDEX)

    def test_missing_val_loss_stays_none(self):
        """Recorded val_loss is null; it must not become 0.0 (a huge "gain")."""
        assert load_neural_metrics(V3, INDEX).sft_val_loss is None

    def test_duplicate_identical_rows_are_accepted(self):
        """v3 was benchmarked four times with identical results."""
        assert load_neural_metrics(V3, INDEX) is not None

    def test_conflicting_rows_are_refused(self, tmp_path):
        p = tmp_path / "index.jsonl"
        p.write_text(
            json.dumps({"checkpoint": "c", "next_token_accuracy": 0.3,
                        "probe_accuracy": 0.1111, "val_loss": None}) + "\n"
            + json.dumps({"checkpoint": "c", "next_token_accuracy": 0.1,
                          "probe_accuracy": 0.0, "val_loss": None}) + "\n",
            encoding="utf-8")
        with pytest.raises(GateIOError, match="disagree"):
            load_neural_metrics("c", p)

    def test_missing_index_raises(self, tmp_path):
        with pytest.raises(GateIOError, match="not found"):
            load_neural_metrics("c", tmp_path / "nope.jsonl")


# ---------------------------------------------------------------------------
# suite joining
# ---------------------------------------------------------------------------
class TestSuiteJoin:
    def test_suite_rates_are_joined_and_weighted(self, tmp_path):
        a = tmp_path / "3a.json"
        a.write_text(json.dumps({"passed": 100, "total": 200,
                                 "categories": {"python": {"passed": 5, "total": 10}}}),
                     encoding="utf-8")
        b = tmp_path / "3a1.json"
        b.write_text(json.dumps({"passed": 30, "total": 60,
                                 "categories": {"html_css": {"passed": 3, "total": 11}}}),
                     encoding="utf-8")
        m = join_metrics(V3, INDEX, suite_3a=a, suite_3a1=b)
        expected = (100 + 30) / (200 + 60)
        assert m.suite_pass_rate == pytest.approx(expected)
        assert m.suite_total == 260
        assert set(m.category_pass_rate) == {"python", "html_css"}

    def test_absent_suite_leaves_rate_none(self):
        m = join_metrics(V3, INDEX)
        assert m.suite_pass_rate is None and m.category_pass_rate == {}

    def test_absent_suite_file_raises(self, tmp_path):
        with pytest.raises(GateIOError, match="not found"):
            join_metrics(V3, INDEX, suite_3a=tmp_path / "missing.json")


# ---------------------------------------------------------------------------
# the report
# ---------------------------------------------------------------------------
class TestGateReport:
    def test_no_baseline_is_unverifiable_never_selectable(self):
        r = gate_report([G1], baseline=None, neural_index=INDEX)
        assert r["selectable"] == []
        assert r["decisions"][0]["decision"]["status"] == "unverifiable"
        assert r["decisions"][0]["decision"]["selectable"] is False

    def test_g1_is_rejected_against_the_recorded_v3_baseline(self):
        r = gate_report([G1], baseline=V3, neural_index=INDEX)
        d = r["decisions"][0]["decision"]
        assert d["status"] == "rejected"
        assert d["selectable"] is False
        joined = " ".join(d["regressions"])
        assert "probes" in joined and "next-token" in joined

    def test_v3_against_itself_is_not_an_improvement(self):
        r = gate_report([V3], baseline=V3, neural_index=INDEX)
        d = r["decisions"][0]["decision"]
        assert d["status"] in ("no_improvement", "rejected")
        assert d["selectable"] is False

    def test_unmeasurable_candidate_is_reported_not_crashed(self):
        r = gate_report(["checkpoints/absent/best"], baseline=V3, neural_index=INDEX)
        assert r["decisions"][0]["status"] == "unmeasurable"
        assert r["selectable"] == []

    def test_report_is_json_serialisable(self):
        r = gate_report([V3, G1], baseline=V3, neural_index=INDEX)
        json.dumps(r)          # must not raise

    def test_unmeasurable_baseline_is_explained(self, tmp_path):
        r = gate_report([V3], baseline="checkpoints/absent/best",
                        neural_index=INDEX)
        assert r["baseline_error"] and "no row" in r["baseline_error"]
        assert r["selectable"] == []


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
class TestGateCLI:
    def test_returns_4_when_nothing_is_selectable(self):
        from boxz.cli import main
        assert main(["gate", "--candidate", G1, "--baseline", V3]) == 4

    def test_parser_requires_a_candidate(self):
        from boxz.cli import build_parser
        with pytest.raises(SystemExit):
            build_parser().parse_args(["gate"])

    def test_cli_accepts_multiple_candidates(self):
        from boxz.cli import build_parser
        args = build_parser().parse_args(
            ["gate", "--candidate", V3, "--candidate", G1, "--baseline", V3])
        assert args.candidate == [V3, G1]


# ---------------------------------------------------------------------------
# nothing is written
# ---------------------------------------------------------------------------
class TestReadOnly:
    def test_report_does_not_touch_the_benchmark_index(self):
        import hashlib
        before = hashlib.sha256(INDEX.read_bytes()).hexdigest()
        gate_report([V3, G1], baseline=V3, neural_index=INDEX)
        assert hashlib.sha256(INDEX.read_bytes()).hexdigest() == before

    def test_no_new_files_in_reports(self):
        before = {p.name for p in (REPO / "reports").iterdir()}
        gate_report([V3], baseline=V3, neural_index=INDEX)
        after = {p.name for p in (REPO / "reports").iterdir()}
        assert after == before
