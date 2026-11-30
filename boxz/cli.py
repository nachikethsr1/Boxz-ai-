#!/usr/bin/env python
"""Boxz command line interface.

    python -m boxz train   --config configs/boxz-tiny.json
    python -m boxz sample  --checkpoint checkpoints/tiny/final --prompt "ROMEO:"
    python -m boxz eval    --checkpoint checkpoints/tiny/final
    python -m boxz chat    --checkpoint checkpoints/tiny/final
    python -m boxz tokenize --corpus data/raw/tinyshakespeare.txt --vocab-size 4096
    python -m boxz info    --checkpoint checkpoints/tiny/final

Every command operates on a real trained checkpoint; nothing is simulated.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from boxz.config import GenerationConfig, TrainConfig, load_json
from boxz.data.corpus import prepare_dataset
from boxz.training.checkpoint import load_checkpoint
from boxz.training.evaluate import evaluate, evaluate_loss, bits_per_byte, perplexity
from boxz.inference.generator import generate_text
from boxz.tokenizer.bpe import BPETokenizer


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _cfg_path_for_preflight(cfg, args) -> str:
    """Persist the effective config so preflight checks exactly what will run.

    Overrides supplied with ``--set`` are not visible to the preflight otherwise,
    and checking a different config than the one being trained would be worse
    than not checking at all.
    """
    import tempfile

    fd, path = tempfile.mkstemp(suffix=".json", prefix="boxz-preflight-")
    with open(fd, "w", encoding="utf-8") as fh:
        json.dump(cfg.to_dict(), fh, indent=2)
    return path


def _mixture_file_for(manifest: "str | None"):
    """The mixture .txt a manifest describes, if it still exists on disk."""
    if not manifest:
        return None
    from pathlib import Path as _P
    try:
        data = json.loads(_P(manifest).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    out = data.get("output")
    return out if out and _P(out).exists() else None


def cmd_train(args: argparse.Namespace) -> int:
    from boxz.training import Trainer

    if args.config:
        cfg = TrainConfig.load(args.config)
    else:
        cfg = TrainConfig()
    for override in args.set or []:
        key, _, value = override.partition("=")
        section, _, fieldname = key.rpartition(".")
        target = cfg
        if section == "model":
            target = cfg.model
            key = fieldname
        elif section == "data":
            target = cfg.data
            key = fieldname
        else:
            key = key
        cur = getattr(target, key)
        if isinstance(cur, bool):
            val = value.lower() in ("1", "true", "yes")
        elif isinstance(cur, int) and not isinstance(cur, bool):
            val = int(value)
        elif isinstance(cur, float):
            val = float(value)
        else:
            val = value
        setattr(target, key, val)

    if args.mixture:
        cfg.mixture_manifest = args.mixture

    if getattr(args, "no_preflight", False):
        print(
            "[preflight] WARNING: preflight checks skipped via --no-preflight; "
            "tokenizer, architecture, mixture and backup checks were NOT verified.",
            file=sys.stderr,
        )
    else:
        from boxz.training.preflight import assert_preflight, preflight

        result = preflight(
            args.config if args.config else _cfg_path_for_preflight(cfg, args),
            tokenizer_path=cfg.data.tokenizer_path,
            mixture_manifest=cfg.mixture_manifest,
            mixture_path=_mixture_file_for(cfg.mixture_manifest),
            external_backups=list(getattr(args, "backup", []) or []),
            require_mixture=bool(cfg.mixture_manifest),
        )
        for check in result.checks:
            mark = "ok  " if check.ok else "FAIL"
            print(f"[preflight] {mark} {check.name}: {check.detail}",
                  file=sys.stderr if not check.ok else sys.stdout)
        assert_preflight(result)
        print("[preflight] all checks passed", file=sys.stderr)

    trainer = Trainer(cfg, verbose=not args.quiet)
    report = trainer.fit()
    trainer.close()
    _print(report.to_dict())
    if args.report:
        Path(args.report).write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    """Apply the acceptance gate to already-recorded benchmark rows.

    Read-only: it reports whether a checkpoint *would* be selectable.  It never
    evaluates a model and never writes a report.
    """
    from boxz.training.gate_io import gate_report

    report = gate_report(list(args.candidate or []), baseline=args.baseline,
                         neural_index=args.index)
    _print(report)
    # Non-zero when nothing is selectable, so a script can detect the refusal.
    return 0 if report["selectable"] else 4


def cmd_sample(args: argparse.Namespace) -> int:
    ckpt = load_checkpoint(args.checkpoint)
    gen = GenerationConfig(
        max_new_tokens=args.max_new_tokens, temperature=args.temperature,
        top_k=args.top_k, top_p=args.top_p, repetition_penalty=args.repetition_penalty,
        seed=args.seed,
    )
    if args.num_samples > 1:
        for i in range(args.num_samples):
            res = generate_text(ckpt.model, ckpt.tokenizer, args.prompt, gen)
            print(f"--- sample {i + 1} ({res.tokens_generated} tokens, "
                  f"{res.tokens_generated / max(res.seconds, 1e-9):.1f} tok/s) ---")
            print(args.prompt + res.text)
    else:
        res = generate_text(ckpt.model, ckpt.tokenizer, args.prompt, gen)
        print(args.prompt + res.text)
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    ckpt = load_checkpoint(args.checkpoint)
    data_cfg = ckpt.train_config.data if ckpt.train_config else None
    if data_cfg is None:
        raise SystemExit("checkpoint has no data config; pass --dataset")
    if args.dataset:
        data_cfg.dataset = args.dataset
    corpus, _ = prepare_dataset(data_cfg, ckpt.tokenizer, verbose=True)
    metrics = evaluate(ckpt.model, corpus, batch_size=args.batch_size, n_batches=args.batches)
    metrics["tokens_train"] = corpus.n_tokens("train")
    metrics["tokens_val"] = corpus.n_tokens("val")
    metrics["parameters"] = ckpt.model.num_parameters()
    _print(metrics)
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    from boxz.chat.engine import ChatEngine
    ckpt = load_checkpoint(args.checkpoint)
    engine = ChatEngine(ckpt.model, ckpt.tokenizer, build_kv_cache=args.kv_cache,
                        system_prompt=args.system)
    print("Boxz chat. Ctrl-D or /quit to exit.  /reset clears history.")
    while True:
        try:
            line = input("\nyou> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if line.strip() in ("/quit", "/exit"):
            break
        if line.strip() == "/reset":
            engine.reset()
            continue
        result = engine.reply(line, GenerationConfig(
            max_new_tokens=args.max_new_tokens, temperature=args.temperature,
            top_k=args.top_k, top_p=args.top_p,
        ))
        print(f"\nboxz> {result.text}")
    return 0


def cmd_tokenize(args: argparse.Namespace) -> int:
    text = Path(args.corpus).read_text(encoding="utf-8", errors="replace")
    tok = BPETokenizer().train(text[: args.chars], vocab_size=args.vocab_size, verbose=True)
    tok.save(args.output)
    ids = tok.encode(text)
    _print({
        "vocab_size": tok.vocab_size,
        "tokens": len(ids),
        "chars": len(text),
        "bytes_per_token": round(len(text.encode()) / max(1, len(ids)), 3),
        "roundtrip_ok": tok.decode(ids) == text,
        "stats": tok.stats(),
        "saved_to": args.output,
    })
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    ckpt = load_checkpoint(args.checkpoint)
    _print({
        "model_config": ckpt.model_config.to_dict(),
        "parameters": ckpt.model.num_parameters(),
        "tokenizer_vocab_size": ckpt.tokenizer.vocab_size,
        "train_state": ckpt.train_state,
    })
    return 0


def cmd_sft(args: argparse.Namespace) -> int:
    from boxz.training.sft import InstructionTuner, SFTConfig
    cfg = SFTConfig(dataset=args.dataset, steps=args.steps, batch_size=args.batch_size,
                    lr=args.lr, max_length=args.max_length, out_dir=args.out)
    report = InstructionTuner(args.checkpoint, cfg).fit()
    _print(report)
    return 0


def cmd_math(args: argparse.Namespace) -> int:
    from boxz.math.engine import list_capabilities, solve
    if args.capabilities:
        for c in list_capabilities():
            print(f"  - {c}")
        return 0
    a = solve(" ".join(args.expression))
    print(a.sentence() if a.ok else f"cannot compute: {a.error}")
    return 0 if a.ok else 1


def cmd_check_code(args: argparse.Namespace) -> int:
    from pathlib import Path

    from boxz.coding.engine import list_capabilities, validate_reply, verdict
    if args.capabilities:
        for c in list_capabilities():
            print(f"  - {c}")
        return 0
    text = Path(args.file).read_text(encoding="utf-8") if args.file else args.code
    blocks = validate_reply(text)
    if not blocks:
        print("no fenced code blocks found")
        return 1
    for b in blocks:
        print(f"block {b.index}: tag={b.tag or '-'} lang={b.language} -> {b.validation.summary()}")
    print()
    print(verdict(blocks))
    return 0 if all(b.validation.ok for b in blocks) else 1


def cmd_router(args: argparse.Namespace) -> int:
    """Score the router against coding_requests.txt (router test data)."""
    from boxz.coding.requests import (parse_coding_requests,
                                      write_router_jsonl)
    from boxz.coding.system import build_default_system

    system = build_default_system()
    if system is None:
        print("coding system unavailable")
        return 1

    if args.export:
        info = write_router_jsonl(args.export, implemented=list(system.templates))
        print(f"wrote {info['records']} records to {info['path']}")
        for outcome, n in sorted(info["by_outcome"].items()):
            print(f"  {outcome:12s} {n}")
        return 0

    corpus = parse_coding_requests(args.corpus)
    rows = []
    for block in corpus.blocks:
        want = ("match" if block.kind == "TEMPLATE"
                else "clarify" if block.kind == "CLARIFY" else "unsupported")
        for req in block.requests:
            got = system.selector.classify(req)
            ok = got.outcome == want and (
                block.kind != "TEMPLATE" or got.template_id == block.id)
            rows.append((ok, block, want, req, got))

    # recall is only meaningful for templates that actually exist
    shipped = [r for r in rows if r[1].kind == "TEMPLATE" and r[1].id in system.templates]
    edge = [r for r in rows if r[1].kind != "TEMPLATE"]
    other = [r for r in rows if r[1].kind == "TEMPLATE" and r[1].id not in system.templates]

    def rate(rs):
        return (sum(r[0] for r in rs) / len(rs)) if rs else 0.0

    clar = [r for r in edge if r[1].kind == "CLARIFY"]
    uns = [r for r in edge if r[1].kind == "NO_TEMPLATE"]
    built_wrong = sum(1 for r in clar if r[4].outcome == "match")

    print(f"implemented templates : {sum(r[0] for r in shipped)}/{len(shipped)}"
          f" = {rate(shipped):.1%}")
    print(f"  wrong template built: {len(shipped) - sum(r[0] for r in shipped)}")
    print(f"unsupported requests  : {sum(r[0] for r in uns)}/{len(uns)}"
          f" = {rate(uns):.1%}")
    print(f"clarify requests      : {sum(r[0] for r in clar)}/{len(clar)}"
          f" = {rate(clar):.1%}")
    print(f"  wrongly built anyway: {built_wrong}")
    print(f"not-yet-built (info)  : {sum(r[0] for r in other)}/{len(other)}"
          f" = {rate(other):.1%}")

    misses = [r for r in shipped if not r[0]]
    if misses:
        print("\nmisses:")
        for _ok, block, want, req, got in misses[:10]:
            print(f"  want {block.id:24s} got {got.outcome}/{got.template_id}")
            print(f"       {req}")
    ok = (rate(shipped) >= 0.90 and rate(uns) >= 0.90 and built_wrong == 0)
    return 0 if ok else 1


def cmd_code(args: argparse.Namespace) -> int:
    """Build a project from a coding request, or list the template library."""
    import json

    from boxz.coding.system import build_default_system

    system = build_default_system()
    if system is None:
        print("coding system unavailable: coding_requests.txt or "
              "data/templates is missing")
        return 1

    if args.list:
        for item in system.available():
            print(f"{item['id']:26s} {item['title']:24s} "
                  f"{item['category']:20s} {item['status']}")
        return 0

    if not args.request:
        print("give a request, or use --list")
        return 2

    result = system.handle(args.request)
    print(f"outcome : {result.outcome}")
    print(f"source  : {result.source or '(model)'}")
    if result.template_id:
        print(f"template: {result.template_id}")
    print()
    print(result.text)

    if args.out and result.project is not None:
        import pathlib
        root = pathlib.Path(args.out)
        for path, _lang, body in result.project.items():
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(body, encoding="utf-8")
            print(f"wrote {target}")

    if args.json:
        print()
        print(json.dumps(result.to_dict(), indent=2))
    return 0 if result.outcome in ("match", "clarify") else 3


def cmd_sft_v3(args: argparse.Namespace) -> int:
    from boxz.training.sft_v3 import SFTV3Config, tune_v3
    cfg = SFTV3Config(train=args.train, val=args.val, steps=args.steps,
                      batch_size=args.batch_size, lr=args.lr, out_dir=args.out)
    res = tune_v3(args.checkpoint, cfg)
    _print(res.to_dict())
    return 0


def cmd_eval_v3(args: argparse.Namespace) -> int:
    from boxz.eval.v3_suite import main as suite_main
    argv = ["--out", args.out]
    if args.checkpoint:
        argv += ["--checkpoint", args.checkpoint]
    if args.n:
        argv += ["--n", str(args.n)]
    return suite_main(argv)


def cmd_compare(args: argparse.Namespace) -> int:
    from boxz.eval.compare import main as cmp_main
    argv = ["--after", args.after, "--out", args.out]
    if args.before:
        argv += ["--before", args.before]
    return cmp_main(argv)


def cmd_bench_suite(args: argparse.Namespace) -> int:
    from boxz.training.benchmark_suite import main as suite_main
    return suite_main(["--checkpoint", args.checkpoint, "--out", args.out])


def cmd_fetch(args: argparse.Namespace) -> int:
    from boxz.data.registry import fetch_source, list_sources
    if args.name == "list":
        for s in list_sources():
            print(f"{s.name:20s} {s.licence:20s} {s.url}\n    {s.notes}\n")
        return 0
    fetch_source(args.name, force=args.force)
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from boxz.bench.bench import run_benchmarks
    run_benchmarks(args.config, args.json)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="boxz", description="Boxz AI engine")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train a model")
    t.add_argument("--config")
    t.add_argument("--set", action="append", help="override e.g. model.n_layer=6")
    t.add_argument("--quiet", action="store_true")
    t.add_argument("--report")
    t.add_argument("--no-preflight", action="store_true",
                   help="skip mandatory start-up assertions (issues a warning)")
    t.add_argument("--mixture", help="mixture manifest for balanced batches")
    t.add_argument("--backup", action="append", default=[],
                   help="external backup path that must exist for preflight")
    t.set_defaults(func=cmd_train)

    mix = sub.add_parser("mixture", help="mixture manifest utilities")
    mix_sub = mix.add_subparsers(dest="mixture_command", required=True)
    mv = mix_sub.add_parser("verify", help="verify a mixture manifest (read-only)")
    mv.add_argument("--manifest", required=True, help="path to mixture manifest JSON")
    mv.set_defaults(func=cmd_mixture_verify)

    s = sub.add_parser("sample", help="generate text from a checkpoint")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--prompt", default="")
    s.add_argument("--max-new-tokens", type=int, default=200)
    s.add_argument("--temperature", type=float, default=0.8)
    s.add_argument("--top-k", type=int, default=40)
    s.add_argument("--top-p", type=float, default=0.95)
    s.add_argument("--repetition-penalty", type=float, default=1.0)
    s.add_argument("--num-samples", type=int, default=1)
    s.add_argument("--seed", type=int, default=None)
    s.set_defaults(func=cmd_sample)

    e = sub.add_parser("eval", help="evaluate a checkpoint")
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--dataset", default=None)
    e.add_argument("--batch-size", type=int, default=8)
    e.add_argument("--batches", type=int, default=20)
    e.set_defaults(func=cmd_eval)

    c = sub.add_parser("chat", help="interactive chat with a checkpoint")
    c.add_argument("--checkpoint", required=True)
    c.add_argument("--system", default=None)
    c.add_argument("--max-new-tokens", type=int, default=160)
    c.add_argument("--temperature", type=float, default=0.8)
    c.add_argument("--top-k", type=int, default=40)
    c.add_argument("--top-p", type=float, default=0.95)
    c.add_argument("--kv-cache", action="store_true")
    c.set_defaults(func=cmd_chat)

    k = sub.add_parser("tokenize", help="train a tokenizer")
    k.add_argument("--corpus", required=True)
    k.add_argument("--vocab-size", type=int, default=4096)
    k.add_argument("--chars", type=int, default=4_000_000)
    k.add_argument("--output", default="data/processed/tokenizer.json")
    k.set_defaults(func=cmd_tokenize)

    i = sub.add_parser("info", help="inspect a checkpoint")
    i.add_argument("--checkpoint", required=True)
    i.set_defaults(func=cmd_info)

    st = sub.add_parser("sft", help="instruction-tune a checkpoint")
    st.add_argument("--checkpoint", required=True)
    st.add_argument("--dataset", default="data/sources/boxz_instruct_v2.jsonl")
    st.add_argument("--steps", type=int, default=400)
    st.add_argument("--batch-size", type=int, default=8)
    st.add_argument("--lr", type=float, default=3e-4)
    st.add_argument("--max-length", type=int, default=None,
                    help="example length in tokens (default: model context length)")
    st.add_argument("--out", default="checkpoints/sft")
    st.set_defaults(func=cmd_sft)

    es = sub.add_parser("eval-suite", help="capability evaluation of a checkpoint")
    es.add_argument("--checkpoint", required=True)
    es.add_argument("--out", default="reports/eval.json")
    es.set_defaults(func=cmd_bench_suite)

    f = sub.add_parser("data", help="list or fetch datasets")
    f.add_argument("name")
    f.add_argument("--force", action="store_true")
    f.set_defaults(func=cmd_fetch)

    m = sub.add_parser("math", help="evaluate an expression with the math engine")
    m.add_argument("expression", nargs="*")
    m.add_argument("--capabilities", action="store_true")
    m.set_defaults(func=cmd_math)

    cc = sub.add_parser("check-code", help="syntax-check fenced code")
    cc.add_argument("code", nargs="?", default="")
    cc.add_argument("--file")
    cc.add_argument("--capabilities", action="store_true")
    cc.set_defaults(func=cmd_check_code)

    rt = sub.add_parser("router", help="score the coding router")
    rt.add_argument("--corpus", default="coding_requests.txt")
    rt.add_argument("--export", default=None,
                    help="write router JSONL here instead of scoring")
    rt.set_defaults(func=cmd_router)

    cd = sub.add_parser("code", help="build a project from a coding request")
    cd.add_argument("request", nargs="?", default="")
    cd.add_argument("--list", action="store_true", help="list templates")
    cd.add_argument("--out", default=None, help="write the generated files here")
    cd.add_argument("--json", action="store_true", help="print the full result")
    cd.set_defaults(func=cmd_code)

    sv = sub.add_parser("sft-v3", help="instruction-tune on the V3 splits")
    sv.add_argument("--checkpoint", required=True)
    sv.add_argument("--train", default="data/processed/v3/v3_train.jsonl")
    sv.add_argument("--val", default="data/processed/v3/v3_val.jsonl")
    sv.add_argument("--steps", type=int, default=1200)
    sv.add_argument("--batch-size", type=int, default=8)
    sv.add_argument("--lr", type=float, default=2e-4)
    sv.add_argument("--out", default="checkpoints/v3-sft")
    sv.set_defaults(func=cmd_sft_v3)

    ev = sub.add_parser("eval-v3", help="run the V3 acceptance suite")
    ev.add_argument("--checkpoint")
    ev.add_argument("--n", type=int, default=40)
    ev.add_argument("--out", default="reports/v3_suite.json")
    ev.set_defaults(func=cmd_eval_v3)

    cp = sub.add_parser("compare", help="compare two checkpoints on fixed prompts")
    cp.add_argument("--before")
    cp.add_argument("--after", required=True)
    cp.add_argument("--out", default="reports/compare.json")
    cp.set_defaults(func=cmd_compare)

    g = sub.add_parser("gate", help="apply checkpoint acceptance gates to "
                                    "recorded results (read-only)")
    g.add_argument("--candidate", action="append", required=True,
                   help="checkpoint path recorded in reports/neural/index.jsonl")
    g.add_argument("--baseline", help="baseline checkpoint path")
    g.add_argument("--index", default="reports/neural/index.jsonl")
    g.set_defaults(func=cmd_gate)

    tr = sub.add_parser("torch", help="PyTorch engine: train, convert, benchmark")
    tr_sub = tr.add_subparsers(dest="torch_command", required=True)

    tt = tr_sub.add_parser("train", help="train with the PyTorch engine (resumable)")
    tt.add_argument("--config", required=True)
    tt.add_argument("--set", action="append", help="override e.g. model.n_layer=6")
    tt.add_argument("--device", default=None, help="cpu | cuda (default: auto)")
    tt.add_argument("--amp", default="auto", choices=["auto", "off", "bf16", "fp16"])
    tt.add_argument("--checkpoint-dir", default="checkpoints/torch-gpu",
                    help="GPU runs write here, never into the NumPy "
                         "checkpoint tree")
    tt.add_argument("--resume", default="none",
                    help="'latest' | 'none' | path to a checkpoint directory")
    tt.add_argument("--until-step", type=int, default=None,
                    help="stop at this step boundary (keeps the same LR schedule)")
    tt.add_argument("--keep-last", type=int, default=3)
    tt.add_argument("--compile", action="store_true", help="torch.compile (CUDA only)")
    tt.add_argument("--quiet", action="store_true")
    tt.add_argument("--report")
    tt.set_defaults(func=cmd_torch_train)

    tc = tr_sub.add_parser("convert", help="convert a NumPy checkpoint to PyTorch")
    tc.add_argument("--checkpoint", required=True)
    tc.add_argument("--out", default=None, help="write a PyTorch checkpoint here")
    tc.add_argument("--device", default="cpu")
    tc.set_defaults(func=cmd_torch_convert)

    tv = tr_sub.add_parser("verify", help="verify CUDA availability and GPU execution")
    tv.add_argument("--out")
    tv.set_defaults(func=cmd_torch_verify)

    tg = tr_sub.add_parser("gpu-bench",
                           help="benchmark FP32 vs BF16 vs FP16 (+ torch.compile)")
    tg.add_argument("--config", required=True)
    tg.add_argument("--set", action="append")
    tg.add_argument("--batch-size", type=int, default=8)
    tg.add_argument("--steps", type=int, default=100)
    tg.add_argument("--grad-accum", type=int, default=1)
    tg.add_argument("--no-compile", action="store_true")
    tg.add_argument("--out")
    tg.set_defaults(func=cmd_torch_gpu_bench)

    tp = tr_sub.add_parser("profile", help="profile one training step")
    tp.add_argument("--config", required=True)
    tp.add_argument("--set", action="append")
    tp.add_argument("--batch-size", type=int, default=8)
    tp.add_argument("--steps", type=int, default=30)
    tp.add_argument("--precision", default="fp32", choices=["fp32", "bf16", "fp16"])
    tp.add_argument("--device", default=None)
    tp.add_argument("--out")
    tp.set_defaults(func=cmd_torch_profile)

    tb = tr_sub.add_parser("bench", help="benchmark NumPy vs PyTorch backends")
    tb.add_argument("--config", required=True)
    tb.add_argument("--set", action="append")
    tb.add_argument("--batch-size", type=int, default=8)
    tb.add_argument("--steps", type=int, default=5)
    tb.add_argument("--no-numpy", action="store_true", help="skip the NumPy baseline")
    tb.add_argument("--out")
    tb.set_defaults(func=cmd_torch_bench)

    b = sub.add_parser("benchmark", help="run micro-benchmarks")
    b.add_argument("--config", default=None)
    b.add_argument("--json", default="benchmarks/latest.json")
    b.set_defaults(func=cmd_benchmark)
    return p


def cmd_mixture_verify(args: argparse.Namespace) -> int:
    """Read-only verification of a mixture manifest and its source files."""
    import hashlib

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        print(f"[mixture verify] FAIL: manifest not found: {manifest_path}", file=sys.stderr)
        return 1
    try:
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"[mixture verify] FAIL: invalid JSON in {manifest_path}: {exc}", file=sys.stderr)
        return 1

    errors = []
    for req in ("sources", "realised", "target_tokens", "tolerance_pp"):
        if req not in man:
            errors.append(f"missing required manifest key: {req!r}")
    if errors:
        for e in errors:
            print(f"[mixture verify] FAIL: {e}", file=sys.stderr)
        return 1

    tol_pp = float(man["tolerance_pp"])
    sources = man["sources"]
    realised = man["realised"]
    if not isinstance(sources, list) or not isinstance(realised, dict):
        print("[mixture verify] FAIL: 'sources' must be a list and 'realised' a dict", file=sys.stderr)
        return 1

    for src in sources:
        name = src.get("name", "<unnamed>")
        src_path = Path(src.get("path", ""))
        if not src_path.exists():
            errors.append(f"source {name!r} missing file: {src_path}")
            continue
        expected_sha = src.get("sha256")
        if expected_sha:
            actual_sha = hashlib.sha256(src_path.read_bytes()).hexdigest()
            if actual_sha != expected_sha:
                errors.append(
                    f"source {name!r} sha256 mismatch: expected {expected_sha}, got {actual_sha}"
                )
        if name not in realised:
            errors.append(f"source {name!r} missing from 'realised' section")
            continue
        r = realised[name]
        if "requested_share" in r and "realised_share" in r:
            diff_pp = abs(float(r["realised_share"]) - float(r["requested_share"])) * 100.0
            if diff_pp > tol_pp:
                errors.append(
                    f"source {name!r} share drift {diff_pp:.2f} pp exceeds tolerance {tol_pp:.2f} pp"
                )

    if errors:
        for e in errors:
            print(f"[mixture verify] FAIL: {e}", file=sys.stderr)
        return 1

    print(f"[mixture verify] OK: {manifest_path} ({len(sources)} sources verified)")
    return 0


# ---------------------------------------------------------------------------
# PyTorch engine commands
# ---------------------------------------------------------------------------
def cmd_torch_train(args: argparse.Namespace) -> int:
    """Train with the PyTorch engine (GPU when present) and resumable checkpoints."""
    from boxz.torch_engine.trainer import TorchTrainer

    cfg = _load_train_config(args)
    resume = args.resume if args.resume != "none" else None
    trainer = TorchTrainer(
        cfg,
        device=args.device or None,
        checkpoint_dir=args.checkpoint_dir,
        keep_last=args.keep_last,
        resume=resume,
        amp=args.amp,
        compile_model=args.compile,
        verbose=not args.quiet,
    )
    report = trainer.fit(until_step=args.until_step)
    _print(report)
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


def cmd_torch_convert(args: argparse.Namespace) -> int:
    """Convert a NumPy checkpoint to PyTorch, verifying equivalence."""
    from boxz.torch_engine.convert import convert_checkpoint

    model, rep = convert_checkpoint(args.checkpoint, device=args.device or "cpu")
    print(f"[convert] {args.checkpoint} -> torch, {rep.parameters:,} parameters", flush=True)
    print(f"[convert] {rep.identical}/{len(rep.mapped)} tensors bitwise identical", flush=True)
    _print(rep.to_dict())
    if args.out:
        from boxz.torch_engine.convert import save_torch_checkpoint
        save_torch_checkpoint(model, args.out)
        print(f"[convert] wrote {args.out}")
    return 0


def cmd_torch_bench(args: argparse.Namespace) -> int:
    """Measure NumPy vs PyTorch backends on identical work."""
    from boxz.torch_engine.bench import benchmark_backends

    cfg = _load_train_config(args)
    result = benchmark_backends(cfg.model, batch_size=args.batch_size,
                                steps=args.steps, include_numpy=not args.no_numpy)
    _print(result)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"[bench] wrote {args.out}")
    return 0


def cmd_torch_verify(args: argparse.Namespace) -> int:
    """Verify CUDA availability and that computation really runs on the GPU."""
    from boxz.torch_engine.gpu import run_gpu_execution_check, verify_cuda

    print("[verify] CUDA support", flush=True)
    info = verify_cuda()
    _print(info)
    if not info["cuda_available"]:
        print("[verify] RESULT: no GPU work is possible on this machine. "
              "Nothing was measured.", file=sys.stderr)
        return 4

    print("[verify] device execution check", flush=True)
    result = run_gpu_execution_check()
    _print({k: v for k, v in result.items() if k != "verify"})
    if not result["executed_on_gpu"]:
        print(f"[verify] FAILED: {result['reason']}", file=sys.stderr)
        return 5
    print("[verify] OK: forward, backward and the optimizer step all ran on CUDA")
    if args.out:
        Path(args.out).write_text(json.dumps(
            {"cuda": info, "execution": {k: v for k, v in result.items() if k != "verify"}},
            indent=2, default=str), encoding="utf-8")
    return 0


def cmd_torch_gpu_bench(args: argparse.Namespace) -> int:
    """Benchmark FP32 vs BF16 vs FP16 and optionally torch.compile on the GPU."""
    from boxz.torch_engine.gpu import bench_gpu_configs

    cfg = _load_train_config(args)
    result = bench_gpu_configs(cfg.model, batch_size=args.batch_size,
                               steps=args.steps,
                               include_compile=not args.no_compile,
                               grad_accum=args.grad_accum)
    _print(result)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2, default=str),
                                  encoding="utf-8")
        print(f"[gpu-bench] wrote {args.out}")
    return 0 if any(r.get("available") for r in result["results"]) else 4


def cmd_torch_profile(args: argparse.Namespace) -> int:
    """Profile one training step: data / forward / backward / optim."""
    from boxz.torch_engine.profile_step import profile_training_step

    cfg = _load_train_config(args)
    result = profile_training_step(cfg.model, batch_size=args.batch_size,
                                   steps=args.steps, device=args.device or None,
                                   precision=args.precision)
    _print(result)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"[profile] wrote {args.out}")
    return 0


def _load_train_config(args: argparse.Namespace):
    """Load a TrainConfig, applying --set overrides exactly like ``train`` does."""
    from boxz.config import TrainConfig

    raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg = TrainConfig.from_dict(raw)
    for item in getattr(args, "set", []) or []:
        _apply_override(cfg, item)
    return cfg


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ValueError as exc:
        # A refused checkpoint is an expected outcome, not a crash: report it
        # on one line and exit non-zero so scripts can detect the refusal.
        msg = str(exc)
        if "registered as unusable" in msg:
            print(f"boxz: {msg}", file=sys.stderr)
            return 2
        raise
    except RuntimeError as exc:
        # A failed preflight must stop before training, with its own exit code
        # so that a wrapper script cannot mistake it for a generic crash.
        from boxz.training.preflight import PreflightError

        if isinstance(exc, PreflightError):
            print(f"boxz: refusing to start: {exc}", file=sys.stderr)
            return 3
        raise


if __name__ == "__main__":
    sys.exit(main())
