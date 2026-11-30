"""Assemble one plain-text pretraining corpus from the repo's own data sources.

Sources (all already present or fetched by the project's own tools):
  * data/raw/tinyshakespeare.txt          public domain
  * data/raw/code_corpus/clean.json       MIT three.js + jQuery (cleaned)
  * data/raw/p2b/corpus.jsonl             licence-verified Python/JS/HTML/CSS/docs
  * data/sources/boxz_instruct_expanded.jsonl   project-authored instructions

Output: data/processed/live_corpus.txt  (documents separated by blank lines,
each prefixed with a one-line header naming language and source).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

OUT = Path("data/processed/live_corpus.txt")
parts, stats = [], {}

#: Below this the corpus is too small to pretrain on, and almost certainly means
#: the raw sources were never fetched (they are gitignored, so a fresh clone or a
#: Kaggle session with only the repo attached has none of them).
MIN_USEFUL_CHARS = 1_000_000


def add(name, text):
    parts.append(text)
    stats[name] = len(text)


def _fetch_sources(verbose: bool = True) -> None:
    """Fetch the gitignored raw corpora using the project's own tools.

    Every source is licence-checked by the fetcher itself; nothing new is
    introduced here. Network failures are reported and skipped so an offline
    run still produces whatever is locally available.
    """
    steps = [
        ([sys.executable, "-m", "boxz", "data", "tinyshakespeare"], "tinyshakespeare"),
        ([sys.executable, "-m", "boxz.data.code_corpus", "fetch", "--max-files", "120"],
         "three.js + jQuery"),
        ([sys.executable, "-m", "boxz.data.code_quality", "--clean"], "code cleaning"),
        ([sys.executable, "-m", "boxz.data.fetch_p2b", "data/raw/p2b"], "p2b multi-language"),
    ]
    for cmd, label in steps:
        if verbose:
            print(f"  fetching {label} ...", flush=True)
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            if r.returncode != 0:
                print(f"  WARNING: {label} failed (exit {r.returncode}); skipping",
                      file=sys.stderr)
        except Exception as exc:
            print(f"  WARNING: {label} failed ({exc}); skipping", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description="Assemble the live pretraining corpus")
    ap.add_argument("--fetch", action="store_true",
                    help="fetch missing gitignored sources first (needs network)")
    ap.add_argument("--allow-small", action="store_true",
                    help="do not fail when the corpus is too small to be useful")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    if args.fetch:
        print("fetching raw corpus sources (gitignored, not in the repo):")
        _fetch_sources()

    sh = Path("data/raw/tinyshakespeare.txt")
    if sh.exists():
        add("shakespeare", sh.read_text(encoding="utf-8", errors="ignore"))

    clean = Path("data/raw/code_corpus/clean.json")
    if clean.exists():
        docs = json.loads(clean.read_text(encoding="utf-8"))
        buf = []
        for d in docs:
            code = d.get("code") or d.get("text") or ""
            if code.strip():
                buf.append(f"<!-- file: {d.get('path','')} -->\n{code}")
        add("web_code", "\n\n".join(buf))

    p2b = Path("data/raw/p2b/corpus.jsonl")
    if p2b.exists():
        buf = []
        for ln in p2b.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            d = json.loads(ln)
            text = (d.get("text") or "").strip()
            if text:
                buf.append(f"// {d.get('lang')} — {d.get('source')} — {d.get('path')}\n{text}")
        add("p2b", "\n\n".join(buf))

    ins = Path("data/sources/boxz_instruct_expanded.jsonl")
    if ins.exists():
        buf = []
        for ln in ins.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            ex = json.loads(ln)
            msg = []
            for m in ex.get("messages", []):
                msg.append(f"<|{m['role']}|>\n{m['content']}\n<|end|>")
            buf.append("\n".join(msg))
        add("instructions", "\n\n".join(buf))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n\n".join(parts), encoding="utf-8")
    total = sum(stats.values())
    for k, v in stats.items():
        print(f"  {k:14s} {v:>10,} chars")
    print(f"  {'TOTAL':14s} {total:>10,} chars -> {out_path}")

    if total < MIN_USEFUL_CHARS and not args.allow_small:
        print(
            f"\nREFUSING: only {total:,} chars, under the {MIN_USEFUL_CHARS:,} "
            f"needed to pretrain. The raw sources are gitignored, so a fresh "
            f"checkout has none of them.\n"
            f"  Fix: re-run with --fetch (needs network), or attach a corpus "
            f"dataset containing live_corpus.txt.\n"
            f"  The partial file was written so nothing is lost, but do not "
            f"train on it.",
            file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
