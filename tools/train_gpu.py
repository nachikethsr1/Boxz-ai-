#!/usr/bin/env python
"""One-shot GPU training entry point designed for Kaggle sessions.

    python tools/train_gpu.py --config configs/boxz-live-8m.json \
        --data /kaggle/input/boxz-corpus/live_corpus.txt \
        --checkpoint-dir /kaggle/working/checkpoints \
        --minutes 660

Behaviour that matters on Kaggle:

* Stops itself at a step boundary before the session dies (``--minutes``),
  writing a complete checkpoint.  Nothing is lost to a killed kernel.
* Resumes automatically from the newest valid checkpoint in
  ``--checkpoint-dir``.  Pass ``--fresh`` to deliberately start over.
* Uploads nothing and downloads nothing: point ``--data`` at a dataset you
  attached, and let Kaggle persist ``/kaggle/working`` as notebook output.
* Prints a single JSON summary at the end so the run is easy to record.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Allow running from a checked-out repo without installing it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Boxz GPU training (Kaggle friendly)")
    ap.add_argument("--config", default="configs/boxz-live-8m.json")
    ap.add_argument("--data", default=None, help="path to the corpus .txt")
    ap.add_argument("--tokenizer", default=None, help="path to a tokenizer.json")
    ap.add_argument("--checkpoint-dir", default="checkpoints/torch")
    ap.add_argument("--minutes", type=float, default=660.0,
                    help="wall-clock budget; leave headroom inside a 12h session")
    ap.add_argument("--resume", default="auto", choices=["auto", "none"],
                    help="auto = continue the newest checkpoint if one exists")
    ap.add_argument("--until-step", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--report", default=None)
    args = ap.parse_args(argv)

    try:
        import torch
    except ImportError:
        print("[gpu] torch is not installed. On Kaggle:  pip install torch --quiet",
              file=sys.stderr)
        return 2

    from boxz.config import TrainConfig
    from boxz.torch_engine.trainer import TorchTrainer

    cfg = TrainConfig.from_dict(json.loads(Path(args.config).read_text(encoding="utf-8")))
    if args.data:
        cfg.data.dataset = str(args.data)
    if args.tokenizer:
        cfg.data.tokenizer_path = str(args.tokenizer)
    if args.batch_size:
        cfg.batch_size = args.batch_size
    if args.lr:
        cfg.lr = args.lr
    cfg.max_minutes = args.minutes

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[gpu] torch {torch.__version__} | device={device}")
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"[gpu] {props.name} | {props.total_memory / 1e9:.1f} GB "
              f"| bf16={torch.cuda.is_bf16_supported()}")
    else:
        print("[gpu] WARNING: no CUDA device. Training will run on CPU and will "
              "be slow; this is a correctness check, not the target run.")

    ckpt_dir = Path(args.checkpoint_dir)
    resume = None
    if args.resume == "auto":
        found = TorchTrainer.find_latest(ckpt_dir)
        if found is not None:
            resume = "latest"
            print(f"[gpu] found checkpoint {found} -- resuming")
        else:
            print("[gpu] no checkpoint found -- starting a fresh run")

    trainer = TorchTrainer(cfg, device=device, checkpoint_dir=str(ckpt_dir),
                           resume=resume, compile_model=args.compile)
    report = trainer.fit(until_step=args.until_step)
    report["config"] = args.config
    print(json.dumps(report, indent=2))
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
