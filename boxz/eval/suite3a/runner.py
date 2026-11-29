"""Deterministic runner for the Phase 3A suite.

Design rules, in priority order:

1. **Neural results are neural.**  The runner calls ``generate_ids`` directly.
   It never goes through :class:`boxz.chat.engine.ChatEngine`, because that
   class substitutes math-engine and coding-engine answers for some questions.
   A suite that reported those as model output would be lying.
2. **Same input, same output.**  Fixed prompt template, ``temperature=0``,
   ``top_k=1``, a fixed seed and a fixed token budget per task.  Greedy decoding
   is deterministic given the weights, so a re-run on the same checkpoint must
   reproduce the report byte for byte (apart from timing fields).
3. **Provenance is recorded, not assumed.**  The report carries the model
   file's sha256, the config's sha256, the tokenizer's sha256, the suite's own
   sha256, and the decoding parameters.
4. **Non-neural baselines are labelled.**  ``--baseline-template`` runs a
   deterministic template responder; ``--baseline-engines`` reports what the
   math/coding engines answer.  Both are recorded under their own key and can
   never be mistaken for model evidence.

Usage
-----
    python -m boxz.eval.suite3a.runner --model checkpoints/v3-sft/best \
        --out reports/suite3a --category python --limit 5
    python -m boxz.eval.suite3a.runner --model ... --baseline-template
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from .scoring import TaskScore, aggregate, score_output
from .tasks import CATEGORIES, TASKS

__all__ = ["RunProvenance", "run_suite", "template_baseline", "sha256_file",
           "sha256_text", "SUITE_VERSION"]

SUITE_VERSION = "3a.1"

#: Decoding is pinned for every task.  Do not make this configurable without
#: also bumping SUITE_VERSION -- comparability depends on it.
DECODING = {
    "temperature": 0.0,
    "top_k": 1,
    "top_p": 1.0,
    "repetition_penalty": 1.0,
    "repetition_window": 64,
    "seed": 20261127,
    "forbid_control_tokens": True,
    "utf8_safe": True,
    "stop_tokens": ("<|end|>", "<eos>"),
}


# ---------------------------------------------------------------------------
# hashing helpers
# ---------------------------------------------------------------------------
def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: "str | Path", chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _suite_source_hash() -> str:
    """Hash of the two files that define the benchmark, so edits are visible."""
    here = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for name in ("tasks.py", "scoring.py"):
        p = here / name
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# provenance
# ---------------------------------------------------------------------------
@dataclass
class RunProvenance:
    kind: str                       # "neural" | "template" | "engines"
    model_path: Optional[str] = None
    model_sha256: Optional[str] = None
    config_path: Optional[str] = None
    config_sha256: Optional[str] = None
    tokenizer_path: Optional[str] = None
    tokenizer_sha256: Optional[str] = None
    suite_hash: str = field(default_factory=_suite_source_hash)
    suite_version: str = SUITE_VERSION
    task_count: int = 0
    decoding: Dict = field(default_factory=dict)
    python: str = field(default_factory=lambda: platform.python_version())
    platform: str = field(default_factory=lambda: platform.platform())
    started_utc: str = ""
    seconds: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "kind": self.kind,
            "suite_version": self.suite_version,
            "suite_sha256": self.suite_hash,
            "task_count": self.task_count,
            "model_path": self.model_path,
            "model_sha256": self.model_sha256,
            "config_path": self.config_path,
            "config_sha256": self.config_sha256,
            "tokenizer_path": self.tokenizer_path,
            "tokenizer_sha256": self.tokenizer_sha256,
            "decoding": _jsonable_decoding(self.decoding),
            "python": self.python,
            "platform": self.platform,
            "started_utc": self.started_utc,
            "seconds": round(self.seconds, 3),
        }


def _jsonable_decoding(dec: Dict) -> Dict:
    out = {}
    for k, v in dec.items():
        out[k] = list(v) if isinstance(v, tuple) else v
    return out


def _find_tokenizer(model_path: Path) -> Optional[Path]:
    """Look for the tokenizer next to the checkpoint, then in the usual place."""
    for cand in (model_path.parent / "tokenizer.json",
                 model_path.parent.parent / "tokenizer.json",
                 Path("data/processed/v3/tokenizer.json")):
        if cand.exists():
            return cand
    return None


# ---------------------------------------------------------------------------
# model loading
# ---------------------------------------------------------------------------
def _load_model(model_path: Path, config_path: Optional[Path]):
    from ...model.transformer import BoxzLM, ModelConfig
    from ...tokenizer.bpe import BPETokenizer

    cfg = None
    if config_path and config_path.exists():
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        model_block = raw.get("model", raw)
        known = {f for f in ModelConfig.__dataclass_fields__}      # type: ignore[attr-defined]
        cfg = ModelConfig(**{k: v for k, v in model_block.items() if k in known})

    model = BoxzLM.load(str(model_path), config=cfg) if cfg else BoxzLM.load(str(model_path))

    tok_path = _find_tokenizer(model_path)
    tokenizer = BPETokenizer.load(str(tok_path)) if tok_path else None
    return model, tokenizer, cfg


def _build_prompt(prompt: str) -> str:
    """The exact chat template the model was instruction-tuned on."""
    from ...chat.format import Conversation

    conv = Conversation()
    conv.add_user(prompt)
    return conv.render_prompt()


# ---------------------------------------------------------------------------
# a deterministic non-neural baseline, for contrast only
# ---------------------------------------------------------------------------
_TEMPLATE_RULES: Sequence[tuple] = (
    (r"\bprint\b.*python|python.*\bprint\b", "```python\nprint(\"hello\")\n```"),
    (r"\bhtml\b", "```html\n<p>Hello</p>\n```"),
    (r"\bcss\b", "```css\nbody { color: #000; }\n```"),
    (r"\bjavascript|three\.js|threejs\b", "```javascript\nconsole.log(\"hello\");\n```"),
    (r"\bcapital\b", "The capital is unknown to a template."),
    (r"\bbug\b", "The bug is likely a typo."),
)


def template_baseline(prompt: str) -> str:
    """A fixed if/else responder.  This is NOT a model and proves nothing."""
    low = prompt.lower()
    for pattern, reply in _TEMPLATE_RULES:
        if re.search(pattern, low):
            return reply
    return "I am a deterministic template, not a model."


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------
def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def run_suite(
    model_path: "str | Path",
    out_dir: "str | Path",
    config_path: Optional["str | Path"] = None,
    categories: Optional[Iterable[str]] = None,
    limit: Optional[int] = None,
    max_new_tokens_cap: Optional[int] = None,
    write: bool = True,
    progress: bool = True,
) -> Dict:
    """Run the suite against ``model_path`` and optionally write a report."""
    from ...config import GenerationConfig
    from ...inference.generator import generate_ids

    model_path = Path(model_path)
    out_dir = Path(out_dir)
    config_path = Path(config_path) if config_path else None

    if not model_path.exists():
        raise FileNotFoundError(
            f"no checkpoint at {model_path}. Nothing is being evaluated: the "
            f"suite will not invent a number for a model file that is absent."
        )

    tasks = _select_tasks(categories, limit)
    prov = RunProvenance(kind="neural", task_count=len(tasks),
                         decoding=dict(DECODING), started_utc=_utc_now())
    prov.model_path = str(model_path)
    prov.model_sha256 = sha256_file(model_path)
    if config_path and config_path.exists():
        prov.config_path = str(config_path)
        prov.config_sha256 = sha256_file(config_path)

    model, tokenizer, _ = _load_model(model_path, config_path)
    tok_path = _find_tokenizer(model_path)
    if tok_path:
        prov.tokenizer_path = str(tok_path)
        prov.tokenizer_sha256 = sha256_file(tok_path)
    if tokenizer is None:
        raise RuntimeError("a tokenizer is required to evaluate text output")

    cfg = GenerationConfig(**DECODING)
    stop_ids = [tokenizer.special_id(t) for t in ("<|end|>", "<|user|>", "<|system|>", "<eos>")
                if tokenizer.special_id(t) is not None]

    scores: List[TaskScore] = []
    t0 = time.time()
    for i, task in enumerate(tasks, 1):
        budget = task.get("max_new_tokens", 120)
        if max_new_tokens_cap is not None:
            budget = min(budget, max_new_tokens_cap)
        cfg.max_new_tokens = int(budget)
        prompt = _build_prompt(task["prompt"])
        ids = tokenizer.encode(prompt)
        try:
            res = generate_ids(model, ids, cfg, tokenizer, stop_ids=stop_ids)
            text = res.text
        except Exception as exc:                      # never crash a whole run
            text = ""
            scores.append(TaskScore(task["id"], task["category"], False,
                                    note=f"generation error: {type(exc).__name__}: {exc}"))
            continue
        score = score_output(task, text)
        score.note = text
        scores.append(score)
        if progress:
            mark = "PASS" if score.passed else "fail"
            print(f"  [{i:4d}/{len(tasks)}] {mark} {task['id']}", flush=True)

    prov.seconds = time.time() - t0
    report = _build_report(prov, scores)
    if write:
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        path = out_dir / f"suite3a_neural_{stamp}.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["_written_to"] = str(path)
    return report


def _select_tasks(categories: Optional[Iterable[str]],
                  limit: Optional[int]) -> List[Dict]:
    wanted = set(categories) if categories else None
    if wanted:
        unknown = wanted - {c["key"] for c in CATEGORIES}
        if unknown:
            raise ValueError(f"unknown categories: {sorted(unknown)}")
    tasks = [t for t in TASKS if wanted is None or t["category"] in wanted]
    if limit is not None:
        per: Dict[str, int] = {}
        trimmed = []
        for t in tasks:
            n = per.get(t["category"], 0)
            if n >= limit:
                continue
            per[t["category"]] = n + 1
            trimmed.append(t)
        tasks = trimmed
    return tasks


def _build_report(prov: RunProvenance, scores: Sequence[TaskScore]) -> Dict:
    table = aggregate(scores)
    return {
        "suite_version": prov.suite_version,
        "kind": prov.kind,
        "provenance": prov.to_dict(),
        "summary": table,
        "results": [
            {
                "task_id": s.task_id,
                "category": s.category,
                "passed": s.passed,
                "graders": [g.to_dict() for g in s.graders],
                "output": s.note,
            }
            for s in scores
        ],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Phase 3A deterministic evaluation suite")
    p.add_argument("--model", help="checkpoint file to evaluate")
    p.add_argument("--config", help="config JSON used to rebuild the model")
    p.add_argument("--out", default="reports/suite3a", help="report directory")
    p.add_argument("--category", action="append", dest="categories",
                   help="restrict to a category (repeatable)")
    p.add_argument("--limit", type=int, help="max tasks per category")
    p.add_argument("--max-new-tokens-cap", type=int, default=None,
                   help="cap the per-task generation budget")
    p.add_argument("--baseline-template", action="store_true",
                   help="run the deterministic template baseline instead of a model")
    p.add_argument("--list", action="store_true", help="print category counts and exit")
    p.add_argument("--no-write", action="store_true", help="do not create a report file")
    args = p.parse_args(argv)

    if args.list:
        from .tasks import tasks_by_category

        by = tasks_by_category()
        total = 0
        for c in CATEGORIES:
            n = len(by[c["key"]])
            total += n
            print(f"  {c['key']:12s} {c['title']:42s} {n:3d}")
        print(f"  {'total':12s} {'':42s} {total:3d}")
        return 0

    if args.baseline_template:
        tasks = _select_tasks(args.categories, args.limit)
        prov = RunProvenance(kind="template", task_count=len(tasks),
                             started_utc=_utc_now())
        t0 = time.time()
        scores = []
        for task in tasks:
            text = template_baseline(task["prompt"])
            s = score_output(task, text)
            s.note = text
            scores.append(s)
        prov.seconds = time.time() - t0
        report = _build_report(prov, scores)
        report["warning"] = (
            "kind='template' is a fixed if/else responder. It is shown only as a "
            "floor and must never be reported as model capability."
        )
        if not args.no_write:
            out_dir = Path(args.out)
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            path = out_dir / f"suite3a_template_{stamp}.json"
            path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            report["_written_to"] = str(path)
        _print_summary(report)
        return 0

    if not args.model:
        p.error("--model is required unless --baseline-template or --list is used")

    report = run_suite(
        args.model, args.out, config_path=args.config,
        categories=args.categories, limit=args.limit,
        max_new_tokens_cap=args.max_new_tokens_cap, write=not args.no_write,
    )
    _print_summary(report)
    return 0


def _print_summary(report: Dict) -> None:
    prov = report["provenance"]
    print()
    print(f"  kind        {prov['kind']}")
    print(f"  model_sha   {prov['model_sha256']}")
    print(f"  suite_sha   {prov['suite_sha256']}")
    print(f"  seconds     {prov['seconds']}")
    print()
    table = report["summary"]
    for c in CATEGORIES:
        row = table.get(c["key"])
        if row:
            print(f"  {c['key']:12s} {row['passed']:3d}/{row['total']:<3d} {row['rate']:6.1%}")
    overall = table["__overall__"]
    print(f"  {'OVERALL':12s} {overall['passed']:3d}/{overall['total']:<3d} {overall['rate']:6.1%}")


if __name__ == "__main__":
    raise SystemExit(main())
