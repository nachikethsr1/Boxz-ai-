"""Durable checkpoint backups.

Phase 3 lost every trained weight because checkpoints were correctly gitignored
as large binaries, and the sandbox filesystem is ephemeral.  The lesson is not
"commit the binaries" -- ``model.npz`` is 104,866,686 bytes, which is **9 KB over
GitHub's 100 MiB per-file limit**, so it cannot be pushed as a single blob.

This module makes a checkpoint durable in two independent ways:

1. **Split + compress into git-committable shards.**  The bytes are zlib
   compressed and cut into fixed-size parts, each well under the GitHub limit,
   with a manifest recording the part hashes and the whole-file hash.  Restoring
   is verified against the original sha256, so a corrupt shard is detected rather
   than silently producing a broken model.
2. **A local copy outside the working tree** (``--copy-to``), for node-local
   redundancy when another filesystem is mounted.

Neither replaces the other: shards survive a sandbox wipe because they live in
git; the local copy survives a git mistake because it is not in the repo.

CLI::

    python -m boxz.training.backup pack   checkpoints/v3-sft/best --out backups/v3-sft
    python -m boxz.training.backup verify backups/v3-sft
    python -m boxz.training.backup unpack backups/v3-sft --dest /tmp/restored
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zlib
from pathlib import Path
from typing import Dict, List, Optional

__all__ = ["pack", "verify", "unpack", "PART_BYTES"]

#: Target size of each committed shard.  GitHub's hard limit is 100 MiB per
#: file; 32 MiB keeps every part comfortably clear of it and keeps individual
#: blobs small enough that a failed push does not need redoing wholesale.
PART_BYTES = 32 * 1024 * 1024

#: Files that make up a checkpoint, in a fixed order so packing is deterministic.
CORE_FILES = (
    "model.npz",
    "config.json",
    "train_state.json",
    "tokenizer.json",
    "tokenizer.vocab.txt",
    "optimizer.npz",
    "optimizer_meta.json",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pack(ckpt_dir: Path, out_dir: Path, part_bytes: int = PART_BYTES,
         copy_to: Optional[Path] = None) -> Dict[str, object]:
    """Compress and split one checkpoint into committable shards.

    Returns the manifest that was written, so a caller (or a test) can assert on
    it without re-reading the file.
    """
    ckpt_dir = Path(ckpt_dir)
    out_dir = Path(out_dir)
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"no such checkpoint directory: {ckpt_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, object] = {
        "source": str(ckpt_dir),
        "part_bytes": part_bytes,
        "files": [],
        "parts": [],
    }

    blob = bytearray()
    for name in CORE_FILES:
        f = ckpt_dir / name
        if not f.exists():
            continue
        raw = f.read_bytes()
        manifest["files"].append({                      # type: ignore[union-attr]
            "name": name,
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "offset": len(blob),
        })
        blob.extend(raw)

    whole = bytes(blob)
    manifest["total_bytes"] = len(whole)
    manifest["archive_sha256"] = hashlib.sha256(whole).hexdigest()

    packed = zlib.compress(whole, 6)
    manifest["compressed_bytes"] = len(packed)

    for i in range(0, len(packed), part_bytes):
        chunk = packed[i : i + part_bytes]
        name = f"part_{i // part_bytes:04d}.bin"
        (out_dir / name).write_bytes(chunk)
        manifest["parts"].append({                      # type: ignore[union-attr]
            "name": name,
            "bytes": len(chunk),
            "sha256": hashlib.sha256(chunk).hexdigest(),
        })

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")

    if copy_to is not None:
        copy_to = Path(copy_to)
        copy_to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(ckpt_dir, copy_to, dirs_exist_ok=True)
        manifest["copied_to"] = str(copy_to)
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest


def _load_manifest(backup_dir: Path) -> Dict[str, object]:
    p = Path(backup_dir) / "manifest.json"
    if not p.exists():
        raise FileNotFoundError(f"no manifest in {backup_dir}")
    return json.loads(p.read_text(encoding="utf-8"))


def verify(backup_dir: Path) -> Dict[str, object]:
    """Reassemble from shards and prove the result matches the recorded hash."""
    m = _load_manifest(backup_dir)
    backup_dir = Path(backup_dir)
    blob = bytearray()
    for part in m["parts"]:                             # type: ignore[union-attr]
        p = backup_dir / part["name"]
        if not p.exists():
            raise FileNotFoundError(f"missing shard {p}")
        data = p.read_bytes()
        got = hashlib.sha256(data).hexdigest()
        if got != part["sha256"]:
            raise ValueError(f"shard {part['name']} is corrupt")
        blob.extend(data)
    whole = zlib.decompress(bytes(blob))
    if hashlib.sha256(whole).hexdigest() != m["archive_sha256"]:
        raise ValueError("reassembled archive does not match archive_sha256")
    for f in m["files"]:                                # type: ignore[union-attr]
        start, n = f["offset"], f["bytes"]
        if hashlib.sha256(whole[start : start + n]).hexdigest() != f["sha256"]:
            raise ValueError(f"file {f['name']} does not match its hash")
    return {"ok": True, "files": len(m["files"]), "bytes": len(whole),
            "parts": len(m["parts"])}


def unpack(backup_dir: Path, dest: Path) -> List[str]:
    """Restore a checkpoint to ``dest``, verifying everything first."""
    verify(backup_dir)
    m = _load_manifest(backup_dir)
    backup_dir, dest = Path(backup_dir), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    whole = zlib.decompress(b"".join((backup_dir / p["name"]).read_bytes()
                                     for p in m["parts"]))   # type: ignore[union-attr]
    written = []
    for f in m["files"]:                                # type: ignore[union-attr]
        start, n = f["offset"], f["bytes"]
        (dest / f["name"]).write_bytes(whole[start : start + n])
        written.append(f["name"])
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="boxz.training.backup")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("pack")
    p.add_argument("checkpoint")
    p.add_argument("--out", required=True)
    p.add_argument("--copy-to", default=None,
                   help="also copy the checkpoint outside the working tree")

    v = sub.add_parser("verify")
    v.add_argument("backup")

    u = sub.add_parser("unpack")
    u.add_argument("backup")
    u.add_argument("--dest", required=True)

    a = ap.parse_args(argv)
    if a.cmd == "pack":
        m = pack(Path(a.checkpoint), Path(a.out),
                 copy_to=Path(a.copy_to) if a.copy_to else None)
        print(json.dumps({k: m[k] for k in
                          ("total_bytes", "compressed_bytes", "archive_sha256")},
                         indent=2))
        print(f"  {len(m['parts'])} shards written to {a.out}")   # type: ignore[arg-type]
    elif a.cmd == "verify":
        print(json.dumps(verify(Path(a.backup)), indent=2))
    else:
        written = unpack(Path(a.backup), Path(a.dest))
        print(f"  restored {len(written)} files to {a.dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
