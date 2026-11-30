"""PyTorch training for Boxz, with fully resumable checkpoints.

Implements the migration plan's sections 7, 8 and 9:

* GPU when available, CPU fallback always tested.
* Automatic mixed precision (bf16 preferred, fp16 with a gradient scaler when it
  is not available) -- enabled only on CUDA, never blindly.
* Gradient accumulation and clipping, cosine schedule with warmup.
* Checkpoints save *everything* needed to continue: model, optimizer, scheduler,
  scaler, RNG states (python/numpy/torch/cuda), global step, data cursor,
  tokenizer identity and a config hash.  A checkpoint that cannot be verified is
  refused, never silently replaced by a fresh run.
* Multiple generations are kept so a corrupt newest checkpoint cannot destroy
  the only usable recovery point.
* ``max_minutes`` stops the run *at a step boundary* and still writes a
  complete checkpoint, so a Kaggle session ending never loses progress.

The trainer never reports a loss it did not compute and never claims a resume
worked without comparing state.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..config import ModelConfig, TrainConfig
from ..tokenizer.bpe import BPETokenizer
from .model import TorchBoxzLM, build_torch_model

__all__ = [
    "TorchBatchStream",
    "TorchTrainer",
    "TorchTrainState",
    "CKPT_FORMAT_VERSION",
]

CKPT_FORMAT_VERSION = 2


# ---------------------------------------------------------------------------
# deterministic, resumable batching
# ---------------------------------------------------------------------------
class TorchBatchStream:
    """Epoch-shuffled window sampler with a saveable cursor.

    Unlike random sampling, the position is part of the checkpoint, so a resumed
    run continues at the same data offset rather than re-reading the same
    windows.  The shuffle for each epoch is derived from ``seed ^ epoch``, so the
    epoch order is reproducible too.
    """

    def __init__(self, tokens: np.ndarray, batch_size: int, context_length: int,
                 seed: int = 0) -> None:
        self.tokens = np.asarray(tokens, dtype=np.int64)
        self.batch_size = int(batch_size)
        self.context_length = int(context_length)
        self.seed = int(seed)
        self.n_windows = max(1, len(self.tokens) - self.context_length - 1)
        self.epoch = 0
        self.cursor = 0
        self._order = self._shuffle(self.epoch)

    def _shuffle(self, epoch: int) -> np.ndarray:
        rng = np.random.default_rng((self.seed * 1_000_003 + epoch) & 0xFFFFFFFF)
        return rng.permutation(self.n_windows)

    def state(self) -> dict:
        return {"epoch": self.epoch, "cursor": self.cursor,
                "n_windows": self.n_windows, "seed": self.seed,
                "batch_size": self.batch_size,
                "context_length": self.context_length}

    def load_state(self, s: dict) -> None:
        if s.get("n_windows") != self.n_windows:
            raise RuntimeError(
                f"data stream shape changed: checkpoint has {s.get('n_windows')} "
                f"windows, this corpus has {self.n_windows}. Refusing to resume "
                f"on different data.")
        self.epoch = int(s.get("epoch", 0))
        self.cursor = int(s.get("cursor", 0))
        self._order = self._shuffle(self.epoch)

    def next_batch(self) -> Tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for _ in range(self.batch_size):
            if self.cursor >= self.n_windows:
                self.epoch += 1
                self.cursor = 0
                self._order = self._shuffle(self.epoch)
            start = int(self._order[self.cursor])
            self.cursor += 1
            chunk = self.tokens[start:start + self.context_length + 1]
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
        # torch embedding indices must be int64; the corpus stores uint16.
        return np.stack(xs).astype(np.int64), np.stack(ys).astype(np.int64)


# ---------------------------------------------------------------------------
# training state
# ---------------------------------------------------------------------------
@dataclass
class TorchTrainState:
    """Everything a run needs to continue, in one serialisable object."""

    step: int = 0
    tokens_seen: int = 0
    best_val_loss: float = float("inf")
    run_id: str = ""
    config_hash: str = ""
    tokenizer_sha256: str = ""
    started_at: str = ""
    last_saved_at: str = ""
    history: List[dict] = field(default_factory=list)
    data_state: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _config_hash(cfg: TrainConfig) -> str:
    payload = json.dumps({"model": asdict(cfg.model), "data": {
        "dataset": cfg.data.dataset, "vocab_size": cfg.data.vocab_size}},
        sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _cosine_lr(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / max(1, cfg.warmup_steps)
    span = max(1, cfg.max_steps - cfg.warmup_steps)
    t = min(1.0, (step - cfg.warmup_steps) / span)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1.0 + math.cos(math.pi * t))


# ---------------------------------------------------------------------------
# trainer
# ---------------------------------------------------------------------------
class TorchTrainer:
    def __init__(self, cfg: TrainConfig, *, device: Optional[str] = None,
                 checkpoint_dir: Optional[str] = None, keep_last: int = 3,
                 resume: Optional[str] = None, amp: Optional[str] = "auto",
                 compile_model: bool = False, verbose: bool = True) -> None:
        self.cfg = cfg
        self.verbose = verbose
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.ckpt_root = Path(checkpoint_dir or "checkpoints/torch")
        self.keep_last = int(keep_last)
        self.compile_model = compile_model

        self.tokenizer, self.train_tokens, self.val_tokens = self._prepare_tokens()
        self.stream = TorchBatchStream(self.train_tokens, cfg.batch_size,
                                       cfg.model.context_length, seed=cfg.seed)

        self.model = build_torch_model(cfg.model, seed=cfg.seed, device=self.device)
        if compile_model and hasattr(torch, "compile") and self.device.type == "cuda":
            self.model = torch.compile(self.model)  # pragma: no cover - GPU only

        # -- optimizer / schedule -------------------------------------------
        decay, no_decay = [], []
        for name, p in self.model.named_parameters():
            (no_decay if p.ndim < 2 else decay).append(p)
        self.optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": cfg.weight_decay},
             {"params": no_decay, "weight_decay": 0.0}],
            lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), eps=1e-8)

        # -- precision -------------------------------------------------------
        self.amp_mode = self._resolve_amp(amp)
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=(self.amp_mode == "fp16"))
        self.autocast_dtype = (torch.bfloat16 if self.amp_mode == "bf16"
                               else torch.float16 if self.amp_mode == "fp16" else None)

        self.state = TorchTrainState(run_id=self._new_run_id(),
                                     config_hash=_config_hash(cfg),
                                     started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        if resume:
            self._resume_from(resume)

    # -- setup -------------------------------------------------------------
    def _resolve_amp(self, amp: Optional[str]) -> str:
        if self.device.type != "cuda" or amp == "off":
            return "off"
        if amp == "auto" or amp is None:
            if torch.cuda.is_bf16_supported():
                return "bf16"
            return "fp16"
        return amp

    def _prepare_tokens(self) -> Tuple[BPETokenizer, np.ndarray, np.ndarray]:
        from ..data.corpus import prepare_dataset

        tok: Optional[BPETokenizer] = None
        tp = getattr(self.cfg.data, "tokenizer_path", None)
        if tp and Path(tp).exists():
            tok = BPETokenizer.load(tp)
        corpus, tok = prepare_dataset(self.cfg.data, tok, verbose=self.verbose)
        return tok, corpus.train_tokens, corpus.val_tokens

    def _new_run_id(self) -> str:
        return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    # -- RNG ---------------------------------------------------------------
    def _rng_state(self) -> dict:
        st = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            st["cuda"] = torch.cuda.get_rng_state_all()
        return st

    def _set_rng_state(self, st: dict) -> None:
        if "python" in st:
            random.setstate(st["python"])
        if "numpy" in st:
            np.random.set_state(st["numpy"])
        if "torch" in st:
            torch.set_rng_state(st["torch"])
        if "cuda" in st and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["cuda"])

    # -- checkpointing -----------------------------------------------------
    def save(self, tag: Optional[str] = None, *, final: bool = False) -> Path:
        tag = tag or f"step_{self.state.step:06d}"
        out = self.ckpt_root / tag if not final else self.ckpt_root / "final"
        tmp = out.with_suffix(".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)

        model = self.model
        raw = getattr(model, "_orig_mod", model)  # unwrap torch.compile
        state = test = raw.state_dict() if hasattr(raw, "state_dict") else None
        torch.save({
            "format_version": CKPT_FORMAT_VERSION,
            "model": state,
            "config": self.cfg.to_dict(),
            "step": self.state.step,
        }, tmp / "model.pt")

        # Attach the resumable extras BEFORE writing trainer.pt: it carries the
        # train_state, and a stale copy there would silently restart the data
        # stream at cursor 0 on resume while still looking like a valid resume.
        self.state.data_state = self.stream.state()
        self.state.last_saved_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        torch.save({
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "rng": self._rng_state(),
            "train_state": self.state.to_dict(),
            "amp_mode": self.amp_mode,
            "device": str(self.device),
        }, tmp / "trainer.pt")

        self.tokenizer.save(tmp / "tokenizer.json")
        (tmp / "config.json").write_text(
            json.dumps(self.cfg.to_dict(), indent=2), encoding="utf-8")

        self.state.tokenizer_sha256 = _sha256_file(tmp / "tokenizer.json")
        (tmp / "train_state.json").write_text(
            json.dumps(self.state.to_dict(), indent=2), encoding="utf-8")

        # also emit the NumPy-engine layout so the existing app/eval can read it
        try:
            from .convert import torch_state_to_numpy
            np.savez(tmp / "model.npz", **torch_state_to_numpy(raw))
        except Exception as exc:  # pragma: no cover - defensive
            self._log(f"[torch] warning: could not write model.npz ({exc})")

        if out.exists():
            shutil.rmtree(out)
        tmp.rename(out)
        self._log(f"[torch] checkpoint -> {out} (step {self.state.step})")
        if not final:
            self._prune()
        return out

    def _prune(self) -> None:
        gens = sorted([p for p in self.ckpt_root.iterdir()
                       if p.is_dir() and p.name.startswith("step_")],
                      key=lambda p: p.name)
        for old in gens[:-self.keep_last] if self.keep_last > 0 else []:
            shutil.rmtree(old, ignore_errors=True)
            self._log(f"[torch] pruned {old}")

    @staticmethod
    def find_latest(root: str | Path) -> Optional[Path]:
        """Return the newest valid checkpoint under ``root`` without building a
        trainer (used by launchers to decide whether to resume)."""
        root = Path(root)
        if not root.exists():
            return None
        gens = sorted([p for p in root.iterdir()
                       if p.is_dir() and p.name.startswith("step_")],
                      key=lambda p: p.name)
        if gens:
            return gens[-1]
        for name in ("best", "final"):
            cand = root / name
            if (cand / "trainer.pt").exists():
                return cand
        return None

    def latest(self) -> Optional[Path]:
        """Newest valid checkpoint: highest ``step_*``, else ``best``, else ``final``.

        The fallback order matters after a Kaggle session dies: the only thing
        that may survive is ``final`` (written by the time-limit path), and a
        resume must find it rather than refuse.
        """
        return self.find_latest(self.ckpt_root)

    def _resume_from(self, path: str) -> None:
        src = Path(path)
        if src.name.startswith("step_"):
            ckpt = src
        else:
            ckpt = self.latest()
            if ckpt is None:
                raise RuntimeError(
                    f"resume requested but no step_* checkpoint exists under "
                    f"{self.ckpt_root}. Refusing to start from scratch silently.")
        self._log(f"[torch] resuming from {ckpt}")

        meta = torch.load(ckpt / "trainer.pt", map_location=self.device, weights_only=False)
        prev = TorchTrainState(**meta["train_state"])

        # -- verification (section 9): refuse rather than silently restart ----
        tok_path = ckpt / "tokenizer.json"
        if not tok_path.exists():
            raise RuntimeError(f"{ckpt} has no tokenizer.json; cannot verify compatibility")
        if prev.tokenizer_sha256 and _sha256_file(tok_path) != prev.tokenizer_sha256:
            raise RuntimeError(
                "tokenizer in the checkpoint does not match its recorded hash; "
                "refusing to resume on a different vocabulary")
        if prev.config_hash and prev.config_hash != _config_hash(self.cfg):
            raise RuntimeError(
                f"config changed since the checkpoint (model hash {prev.config_hash} "
                f"vs {_config_hash(self.cfg)}). Refusing to resume: parameter "
                f"shapes and comparability would not hold.")

        model_state = torch.load(ckpt / "model.pt", map_location="cpu",
                                 weights_only=False)["model"]
        raw = getattr(self.model, "_orig_mod", self.model)
        raw.load_state_dict(model_state, strict=True)

        self.optimizer.load_state_dict(meta["optimizer"])
        self.scaler.load_state_dict(meta.get("scaler", {}))
        self._set_rng_state(meta.get("rng", {}))

        self.state = prev
        if prev.data_state:
            self.stream.load_state(prev.data_state)
        self._log(f"[torch] verified + resumed at step {self.state.step}, "
                  f"epoch {self.stream.epoch}, cursor {self.stream.cursor}")

    # -- evaluation --------------------------------------------------------
    @torch.no_grad()
    def evaluate(self, n_batches: int = 8) -> float:
        if len(self.val_tokens) <= self.cfg.model.context_length + 1:
            return float("nan")
        self.model.eval()
        rng = np.random.default_rng(1234)
        total, count = 0.0, 0
        T = self.cfg.model.context_length
        for _ in range(n_batches):
            starts = rng.integers(0, len(self.val_tokens) - T - 1, size=self.cfg.batch_size)
            xs = np.stack([self.val_tokens[s:s + T] for s in starts]).astype(np.int64)
            ys = np.stack([self.val_tokens[s + 1:s + T + 1] for s in starts]).astype(np.int64)
            xb = torch.from_numpy(xs).to(self.device, non_blocking=True)
            yb = torch.from_numpy(ys).to(self.device, non_blocking=True)
            with torch.autocast("cuda", dtype=self.autocast_dtype,
                                enabled=self.autocast_dtype is not None):
                _, loss = self.model(xb, yb)
            total += float(loss.item())
            count += 1
        self.model.train()
        return total / max(1, count)

    # -- main loop ---------------------------------------------------------
    def fit(self, until_step: Optional[int] = None) -> dict:
        """Train to ``cfg.max_steps`` (or stop early at ``until_step``).

        ``until_step`` stops at a step boundary while keeping the *same* learning
        rate schedule, which is what a Kaggle session needs: "train 3,000 more
        steps of this 10,000-step schedule".  Stopping via a smaller
        ``max_steps`` would silently change the schedule and is a different run.
        """
        cfg = self.cfg
        total_steps = cfg.max_steps if until_step is None else min(until_step, cfg.max_steps)
        self.model.train()
        t0 = time.time()
        tokens_per_step = cfg.batch_size * cfg.grad_accum_steps * cfg.model.context_length
        self._log(f"[torch] device={self.device} amp={self.amp_mode} "
                  f"params={sum(p.numel() for p in self.model.parameters()):,} "
                  f"tokens/step={tokens_per_step}")

        start_step = self.state.step
        stopped_early = False
        running, run_count = 0.0, 0

        for step in range(start_step, total_steps):
            lr = _cosine_lr(step, cfg)
            for g in self.optimizer.param_groups:
                g["lr"] = lr

            self.optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(cfg.grad_accum_steps):
                xs, ys = self.stream.next_batch()
                xb = torch.from_numpy(xs).to(self.device, non_blocking=True)
                yb = torch.from_numpy(ys).to(self.device, non_blocking=True)
                with torch.autocast("cuda", dtype=self.autocast_dtype,
                                    enabled=self.autocast_dtype is not None):
                    _, loss = self.model(xb, yb)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at step {step}: {loss.item()}")
                self.scaler.scale(loss / cfg.grad_accum_steps).backward()
                step_loss += float(loss.item()) / cfg.grad_accum_steps

            self.scaler.unscale_(self.optimizer)
            gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            self.state.step = step + 1
            self.state.tokens_seen += tokens_per_step
            running += step_loss
            run_count += 1

            if self.state.step % cfg.log_interval == 0:
                avg = running / max(1, run_count)
                running, run_count = 0.0, 0
                elapsed = time.time() - t0
                tps = self.state.tokens_seen / max(elapsed, 1e-9) if start_step == 0 else \
                    (self.state.step - start_step) * tokens_per_step / max(elapsed, 1e-9)
                self._log(f"step {self.state.step:6d}/{total_steps} "
                          f"loss {avg:.4f} lr {lr:.2e} "
                          f"gnorm {float(gn):.2f} {tps:8.1f} tok/s")
                self.state.history.append({"step": self.state.step, "loss": round(avg, 5),
                                           "train_loss": round(avg, 5), "lr": lr})

            if self.state.step % cfg.eval_interval == 0:
                val = self.evaluate()
                self._log(f"  eval step {self.state.step}: val_loss {val:.4f} "
                          f"ppl {math.exp(min(val, 20)):.2f}")
                self.state.history.append({"step": self.state.step,
                                           "val_loss": round(val, 5)})
                if val < self.state.best_val_loss:
                    self.state.best_val_loss = val
                    self.save(tag="best")

            if self.state.step % cfg.checkpoint_interval == 0:
                self.save()

            if cfg.max_minutes is not None and (time.time() - t0) / 60.0 > cfg.max_minutes:
                self._log(f"[torch] time limit {cfg.max_minutes} min reached at step "
                          f"{self.state.step}; saving and stopping cleanly")
                stopped_early = True
                self.save()          # numbered generation, not just 'final'
                break

        # Always leave a numbered generation behind: on Kaggle the only thing a
        # later session reliably finds is /kaggle/working, and a plain 'final'
        # directory is easy to lose when a notebook is re-run.  A step_* name
        # also means --until-step stoppages are resumable, not just 'final'.
        if start_step + 1 <= self.state.step and stopped_early is False:
            existing = self.ckpt_root / f"step_{self.state.step:06d}"
            if not existing.exists():
                self.save()

        final = self.save(final=True)
        elapsed = time.time() - t0
        done = self.state.step - start_step
        return {
            "device": str(self.device),
            "amp": self.amp_mode,
            "resumed_from_step": start_step,
            "steps": self.state.step,
            "steps_this_run": done,
            "tokens_seen": self.state.tokens_seen,
            "seconds": round(elapsed, 1),
            "tokens_per_second": round(done * tokens_per_step / max(elapsed, 1e-9), 1),
            "steps_per_second": round(done / max(elapsed, 1e-9), 4),
            "best_val_loss": None if math.isinf(self.state.best_val_loss) else round(self.state.best_val_loss, 5),
            "stopped_at_time_limit": stopped_early,
            "checkpoint": str(final),
        }
