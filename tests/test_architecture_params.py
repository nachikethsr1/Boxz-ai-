"""Regression test for frozen 26,208,000-parameter architecture."""

from __future__ import annotations

import json
from pathlib import Path

from boxz.config import ModelConfig
from boxz.model.transformer import build_model


def test_frozen_26m_architecture_exact_parameter_count():
    cfg_data = json.loads(Path("configs/boxz-26m.json").read_text(encoding="utf-8"))
    mc = ModelConfig.from_dict(cfg_data["model"])
    model = build_model(mc, seed=0)
    assert model.num_parameters() == 26_208_000
    assert mc.estimated_parameters() == 26_208_000
