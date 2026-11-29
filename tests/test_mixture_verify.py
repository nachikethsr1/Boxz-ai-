"""Tests for Step 4: Read-only mixture verification CLI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from boxz import cli


def _make_manifest(tmp_path: Path, share_drift: float = 0.0) -> Path:
    src = tmp_path / "py.txt"
    content = b"def f(): return 1\n"
    src.write_bytes(content)
    sha = hashlib.sha256(content).hexdigest()
    man = {
        "version": 1,
        "target_tokens": 1000,
        "tolerance_pp": 2.0,
        "sources": [{"name": "py", "path": str(src), "sha256": sha}],
        "realised": {"py": {"requested_share": 1.0, "realised_share": 1.0 - share_drift}},
    }
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(man), encoding="utf-8")
    return p


def test_mixture_verify_passes_on_valid_manifest(tmp_path: Path, capsys):
    p = _make_manifest(tmp_path)
    before = p.read_bytes()
    rc = cli.main(["mixture", "verify", "--manifest", str(p)])
    assert rc == 0
    assert p.read_bytes() == before
    assert "OK:" in capsys.readouterr().out


def test_mixture_verify_fails_on_changed_source_file(tmp_path: Path, capsys):
    p = _make_manifest(tmp_path)
    (tmp_path / "py.txt").write_bytes(b"def f(): return 2\n")
    rc = cli.main(["mixture", "verify", "--manifest", str(p)])
    assert rc != 0
    assert "sha256 mismatch" in capsys.readouterr().err


def test_mixture_verify_fails_on_missing_source_file(tmp_path: Path, capsys):
    p = _make_manifest(tmp_path)
    (tmp_path / "py.txt").unlink()
    rc = cli.main(["mixture", "verify", "--manifest", str(p)])
    assert rc != 0
    assert "missing file" in capsys.readouterr().err


def test_mixture_verify_fails_on_share_drift(tmp_path: Path, capsys):
    p = _make_manifest(tmp_path, share_drift=0.05)
    rc = cli.main(["mixture", "verify", "--manifest", str(p)])
    assert rc != 0
    assert "exceeds tolerance" in capsys.readouterr().err
