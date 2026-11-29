"""Assemble one plain-text pretraining corpus from the repo's own data sources.

Sources (all already present or fetched by the project's own tools):
  * data/raw/tinyshakespeare.txt          public domain
  * data/raw/code_corpus/clean.json       MIT three.js + jQuery (cleaned)
  * data/raw/p2b/corpus.jsonl             licence-verified Python/JS/HTML/CSS/docs
  * data/sources/boxz_instruct_expanded.jsonl   project-authored instructions

Output: data/processed/live_corpus.txt  (documents separated by blank lines,
each prefixed with a one-line header naming language and source).
"""
import json
from pathlib import Path

OUT = Path("data/processed/live_corpus.txt")
parts, stats = [], {}


def add(name, text):
    parts.append(text)
    stats[name] = len(text)


def main():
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

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n\n".join(parts), encoding="utf-8")
    total = sum(stats.values())
    for k, v in stats.items():
        print(f"  {k:14s} {v:>10,} chars")
    print(f"  {'TOTAL':14s} {total:>10,} chars -> {OUT}")


if __name__ == "__main__":
    main()
