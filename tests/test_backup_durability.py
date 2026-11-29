"""Regression tests for durable checkpoint backups.

Phase 3 lost every trained weight: checkpoints were correctly gitignored as
large binaries, and the sandbox filesystem is ephemeral.  model.npz is
104,866,686 bytes -- 9 KB over GitHub's 100 MiB per-file limit -- so it cannot
simply be committed.  These tests pin the split/verify/restore mechanism that
makes weights survive a wipe.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from boxz.training.backup import CORE_FILES, PART_BYTES, pack, unpack, verify


def _make_ckpt(d: Path, n_bytes: int = 200_000) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    arr = rng.standard_normal(n_bytes // 4).astype(np.float32)
    np.savez(d / "model.npz", w=arr)
    (d / "config.json").write_text('{"model": {}}', encoding="utf-8")
    (d / "train_state.json").write_text('{"step": 1}', encoding="utf-8")
    (d / "tokenizer.json").write_text('{"vocab": 4096}', encoding="utf-8")
    return d


def test_pack_produces_shards_under_the_github_limit(tmp_path):
    ck = _make_ckpt(tmp_path / "ck")
    out = tmp_path / "bk"
    m = pack(ck, out, part_bytes=64 * 1024)
    assert m["parts"], "no shards written"
    for p in m["parts"]:
        assert p["bytes"] <= 64 * 1024
        # 100 MiB is GitHub's hard per-file limit
        assert p["bytes"] < 100 * 1024 * 1024


def test_verify_round_trips(tmp_path):
    ck = _make_ckpt(tmp_path / "ck")
    out = tmp_path / "bk"
    pack(ck, out, part_bytes=64 * 1024)
    r = verify(out)
    assert r["ok"] is True
    assert r["bytes"] == sum(f["bytes"] for f in
                             __import__("json").loads((out / "manifest.json").read_text())["files"])


def test_unpack_restores_byte_identical_model(tmp_path):
    ck = _make_ckpt(tmp_path / "ck")
    out = tmp_path / "bk"
    pack(ck, out, part_bytes=64 * 1024)
    dest = tmp_path / "restored"
    unpack(out, dest)
    a = hashlib.sha256((ck / "model.npz").read_bytes()).hexdigest()
    b = hashlib.sha256((dest / "model.npz").read_bytes()).hexdigest()
    assert a == b


def test_single_byte_corruption_is_detected(tmp_path):
    """A silent corrupt shard would restore a broken model; it must raise."""
    ck = _make_ckpt(tmp_path / "ck")
    out = tmp_path / "bk"
    m = pack(ck, out, part_bytes=64 * 1024)
    part = out / m["parts"][0]["name"]
    raw = bytearray(part.read_bytes())
    raw[10] ^= 0xFF
    part.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="corrupt"):
        verify(out)


def test_missing_shard_is_detected(tmp_path):
    ck = _make_ckpt(tmp_path / "ck")
    out = tmp_path / "bk"
    m = pack(ck, out, part_bytes=64 * 1024)
    (out / m["parts"][0]["name"]).unlink()
    with pytest.raises(FileNotFoundError):
        verify(out)


def test_manifest_records_every_core_file(tmp_path):
    ck = _make_ckpt(tmp_path / "ck")
    out = tmp_path / "bk"
    m = pack(ck, out, part_bytes=64 * 1024)
    names = {f["name"] for f in m["files"]}
    assert "model.npz" in names
    assert names <= set(CORE_FILES)


def test_copy_outside_the_working_tree(tmp_path):
    ck = _make_ckpt(tmp_path / "ck")
    out = tmp_path / "bk"
    outside = tmp_path / "elsewhere" / "ck"
    m = pack(ck, out, part_bytes=64 * 1024, copy_to=outside)
    assert m["copied_to"] == str(outside)
    assert (outside / "model.npz").exists()


def test_part_size_default_is_under_github_limit():
    assert PART_BYTES < 100 * 1024 * 1024
