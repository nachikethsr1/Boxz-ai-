"""The gate's documented thresholds must match the real suite.

Phase 3B.1 found that ``gate.py`` justified ``suite_pass_rate_drop_pp = 3.0``
with "the smallest suite category has ~3 tasks; 1/3 = 33 pp". That is false:
3a has nine categories of 50-53 tasks and 3a1 has 18/16/15/11, so the smallest
category holds 11 tasks. The value 3.0 pp survives on a different argument
(sampling noise on 514 tasks), and these tests pin both the corrected numbers
and the reasoning, so the wrong claim cannot come back.

The thresholds themselves are unchanged -- this is a documentation-accuracy
fix, and a test asserts that no numerical default moved.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

from boxz.training.gate import Thresholds

REPO = Path(__file__).resolve().parents[1]
GATE = REPO / "boxz/training/gate.py"
MANIFEST = REPO / "reports/SUITE3A1_MANIFEST.json"
SUITE3A = REPO / "reports/SUITE3A_REPORT.md"


def _source() -> str:
    return GATE.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# the false claim must be gone
# ---------------------------------------------------------------------------
class TestFalseClaimRemoved:
    @pytest.mark.parametrize("claim", [
        "smallest suite category has ~3 tasks",
        "1/3 = 33 pp",
        "between 3 and 40 tasks",
    ])
    def test_incorrect_rationale_is_absent(self, claim):
        assert claim not in _source(), f"stale claim still present: {claim!r}"

    def test_corrected_category_sizes_are_documented(self):
        src = _source()
        assert "50-53" in src or "50–53" in src
        assert "18 / 16 / 15 / 11" in src or "18/16/15/11" in src

    def test_wilson_noise_argument_is_documented(self):
        src = _source()
        assert "Wilson" in src
        assert "1.26" in src and "1.91" in src


# ---------------------------------------------------------------------------
# and the numbers it now states must be true
# ---------------------------------------------------------------------------
class TestStatedNumbersAreTrue:
    def test_3a_has_nine_categories_of_at_least_50(self):
        if not SUITE3A.exists():
            pytest.skip("3a report absent")
        text = SUITE3A.read_text(encoding="utf-8")
        # Scope to the "Held-out examples" table only: the report has other
        # tables whose numbers would otherwise be picked up.
        start = text.index("Held-out examples")
        table = text[start:start + 2000]
        rows = re.findall(r"^\|\s*([A-Za-z][^|]*?)\s*\|\s*(\d+)\s*\|\s*$",
                          table, re.M)
        counts = [int(n) for name, n in rows]
        assert len(counts) == 9, counts
        assert min(counts) == 50 and max(counts) == 53, counts
        assert sum(counts) == 454

    def test_3a1_category_sizes_are_18_16_15_11(self):
        if not MANIFEST.exists():
            pytest.skip("3a1 manifest absent")
        cats = json.loads(MANIFEST.read_text(encoding="utf-8"))["corpora"]["3a1"]["categories"]
        assert cats == {"python": 18, "javascript": 16, "html_css": 11,
                        "composition": 15}

    def test_smallest_category_is_eleven_tasks(self):
        cats = json.loads(MANIFEST.read_text(encoding="utf-8"))["corpora"]["3a1"]["categories"]
        assert min(cats.values()) == 11
        assert min(cats.values()) != 3, "the old claim said ~3"

    def test_one_task_in_the_smallest_category_is_9_09_pp(self):
        assert 100 / 11 == pytest.approx(9.0909, abs=1e-3)

    def test_three_pp_of_514_is_about_fifteen_tasks(self):
        total = json.loads(MANIFEST.read_text(encoding="utf-8"))["corpora"]["all"]["tasks"]
        assert total == 514
        assert 0.03 * total == pytest.approx(15.42, abs=0.01)

    @pytest.mark.parametrize("rate,expected_halfwidth", [
        (0.02, 1.26), (0.05, 1.91),
    ])
    def test_wilson_confidence_intervals_quoted_are_correct(self, rate,
                                                            expected_halfwidth):
        n = 514
        z = 1.96
        d = 1 + z * z / n
        centre = (rate + z * z / (2 * n)) / d
        half = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / d
        assert half * 100 == pytest.approx(expected_halfwidth, abs=0.02)

    def test_3pp_clears_the_noise_floor(self):
        """The corrected argument: 3 pp is larger than the CI half-width."""
        n = 514
        z = 1.96
        for rate in (0.02, 0.05):
            d = 1 + z * z / n
            half = z * math.sqrt(rate * (1 - rate) / n
                                 + z * z / (4 * n * n)) / d
            assert 0.03 > half


# ---------------------------------------------------------------------------
# the thresholds themselves must not have moved
# ---------------------------------------------------------------------------
class TestThresholdsUnchanged:
    def test_defaults_are_the_phase3b_values(self):
        t = Thresholds()
        assert t.probe_passes_drop == 0
        assert t.next_token_drop_pp == 5.0
        assert t.suite_pass_rate_drop_pp == 3.0
        assert t.category_fail_regression == 2
        assert t.loss_veto_pp == 15.0

    def test_no_claim_that_the_90_percent_gates_are_reachable(self):
        src = _source().lower()
        assert "90%" in src
        assert "none of these numbers say the 90%" in src

    def test_loss_is_still_veto_only(self):
        src = _source().lower()
        assert "loss may veto" in src or "veto only" in src
