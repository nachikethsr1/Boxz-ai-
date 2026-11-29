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

from .dimensions import DIMENSIONS, build_dimension_report, summarise_categories
from .provenance import Subject, validate_report
from .scoring import TaskScore, aggregate, classify_output, score_output
from .tasks import CATEGORIES, TASKS
from .tasks_3a1 import TASKS_3A1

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
    counts_as_neural: bool = True
    warning: str = ""
    tools: Dict[str, bool] = field(default_factory=dict)
    suite: str = "3a"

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
            "counts_as_neural": self.counts_as_neural,
            "warning": self.warning,
            "tools": self.tools,
            "engine_used": False,
            "corpus": self.suite,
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
    suite: str = "3a",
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

    tasks = _select_tasks(categories, limit, suite)
    subject = Subject("neural")
    prov = RunProvenance(kind="neural", task_count=len(tasks),
                         decoding=dict(DECODING), started_utc=_utc_now(),
                         counts_as_neural=subject.counts_as_neural,
                         warning=subject.warning,
                         tools={"math": False, "coding": False, "router": False})
    prov.suite = suite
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
            failed = TaskScore(task["id"], task["category"], False,
                               note=f"generation error: {type(exc).__name__}: {exc}")
            failed.outcome = "error"
            failed.outcome_detail = f"{type(exc).__name__}: {exc}"
            failed.finish_reason = "error"
            scores.append(failed)
            continue
        outcome = classify_output(task, text, getattr(res, "finish_reason", None))
        score = score_output(task, text)
        score.note = text
        score.outcome = outcome["outcome"]
        score.outcome_detail = str(outcome["detail"])
        score.finish_reason = getattr(res, "finish_reason", "") or ""
        score.composition = bool(task.get("composition"))
        scores.append(score)
        if progress:
            mark = "PASS" if score.passed else f"fail({score.outcome})"
            print(f"  [{i:4d}/{len(tasks)}] {mark:18s} {task['id']}", flush=True)

    prov.seconds = time.time() - t0
    report = _build_report(prov, scores)
    validate_report(report)          # refuses to emit an unsupportable claim
    if write:
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        path = out_dir / f"suite3a_neural_{prov.suite}_{stamp}.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["_written_to"] = str(path)
    return report


#: Named corpora.  ``3a`` is the frozen 454-task set; ``3a1`` is the additive
#: functional/composition set.  They are combined only when asked for, so a
#: historical 3a score can always be reproduced exactly.
SUITES: Dict[str, List[Dict]] = {"3a": TASKS, "3a1": TASKS_3A1}


def corpus_for(suite: str = "3a") -> List[Dict]:
    if suite == "all":
        return list(TASKS) + list(TASKS_3A1)
    if suite not in SUITES:
        raise ValueError(f"unknown suite {suite!r}; expected 3a, 3a1 or all")
    return list(SUITES[suite])


def _select_tasks(categories: Optional[Iterable[str]], limit: Optional[int],
                  suite: str = "3a") -> List[Dict]:
    wanted = set(categories) if categories else None
    if wanted:
        unknown = wanted - {c["key"] for c in CATEGORIES}
        if unknown:
            raise ValueError(f"unknown categories: {sorted(unknown)}")
    tasks = [t for t in corpus_for(suite)
             if wanted is None or t["category"] in wanted]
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
    rows = [
        {
            "task_id": s.task_id,
            "category": s.category,
            "passed": s.passed,
            "graders": [g.to_dict() for g in s.graders],
            "output": s.note,
            "source": prov.kind,
            "outcome": getattr(s, "outcome", "ok"),
            "outcome_detail": getattr(s, "outcome_detail", ""),
            "finish_reason": getattr(s, "finish_reason", ""),
            "composition": bool(getattr(s, "composition", False)),
        }
        for s in scores
    ]
    report = {
        "suite_version": prov.suite_version,
        "corpus": prov.suite,
        "kind": prov.kind,
        "provenance": prov.to_dict(),
        "summary": summarise_categories(rows),
        "outcomes": _outcome_counts(rows),
        "results": rows,
    }
    if prov.warning:
        report["warning"] = prov.warning
    return report


def _outcome_counts(rows: Sequence[Dict]) -> Dict[str, Dict[str, int]]:
    """Count failure *modes* per category: how did replies fail, not just how many."""
    out: Dict[str, Dict[str, int]] = {}
    for r in rows:
        bucket = out.setdefault(r["category"], {})
        key = r.get("outcome", "ok")
        bucket[key] = bucket.get(key, 0) + 1
    overall: Dict[str, int] = {}
    for bucket in out.values():
        for k, v in bucket.items():
            overall[k] = overall.get(k, 0) + v
    out["__overall__"] = overall
    return out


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
    p.add_argument("--suite", choices=("3a", "3a1", "all"), default="3a",
                   help="which corpus to run (default: the frozen 454-task 3a set)")
    p.add_argument("--list", action="store_true", help="print category counts and exit")
    p.add_argument("--no-write", action="store_true", help="do not create a report file")
    args = p.parse_args(argv)

    if args.list:
        corpus = corpus_for(args.suite)
        by: Dict[str, int] = {}
        for t in corpus:
            by[t["category"]] = by.get(t["category"], 0) + 1
        total = 0
        for c in CATEGORIES:
            n = by.get(c["key"], 0)
            total += n
            print(f"  {c['key']:12s} {c['title']:42s} {n:3d}")
        print(f"  {'total':12s} {'':42s} {total:3d}")
        if args.suite == "3a1":
            print(f"\n  composition tasks: "
                  f"{sum(1 for t in corpus if t.get('composition'))}")
        return 0

    if args.baseline_template:
        tasks = _select_tasks(args.categories, args.limit, args.suite)
        subject = Subject("template")
        prov = RunProvenance(kind="template", task_count=len(tasks),
                             started_utc=_utc_now(),
                             counts_as_neural=subject.counts_as_neural,
                             warning=subject.warning,
                             suite=args.suite)
        prov.tools = {"template_rules": True}
        t0 = time.time()
        scores = []
        for task in tasks:
            text = template_baseline(task["prompt"])
            s = score_output(task, text)
            s.note = text
            scores.append(s)
        prov.seconds = time.time() - t0
        report = _build_report(prov, scores)
        if not args.no_write:
            out_dir = Path(args.out)
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            path = out_dir / f"suite3a_template_{args.suite}_{stamp}.json"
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
        suite=args.suite,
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
    print(f"  {'category':12s} {'pass':>9s} {'rate':>7s} {'95% CI':>16s}")
    for c in CATEGORIES:
        row = table.get(c["key"])
        if row:
            ci = row.get("ci95", {})
            band = f"[{ci.get('low',0):.1%}, {ci.get('high',1):.1%}]"
            print(f"  {c['key']:12s} {row['passed']:3d}/{row['total']:<3d}   "
                  f"{row['rate']:6.1%} {band:>16s}")
    overall = table["__overall__"]
    ci = overall.get("ci95", {})
    print(f"  {'OVERALL':12s} {overall['passed']:3d}/{overall['total']:<3d}   "
          f"{overall['rate']:6.1%} "
          f"[{ci.get('low',0):.1%}, {ci.get('high',1):.1%}]")
    dims = overall.get("dimensions", {})
    show = [d for d in DIMENSIONS if d in dims]
    if show:
        print()
        print(f"  {'dimension':12s} {'pass':>9s} {'rate':>7s}")
        for d in show:
            row = dims[d]
            unavail = row.get("unavailable", 0)
            extra = f"  ({unavail} unavailable)" if unavail else ""
            rate = row["rate"]
            print(f"  {d:12s} {row['passed']:3d}/{row['total']:<3d}   "
                  f"{(rate if rate is not None else 0):6.1%}{extra}")
    outcomes = report.get("outcomes", {}).get("__overall__", {})
    bad = {k: v for k, v in outcomes.items() if k != "ok"}
    if bad:
        print()
        print("  failure modes:", ", ".join(f"{k}={v}" for k, v in sorted(bad.items())))


if __name__ == "__main__":
    raise SystemExit(main())
