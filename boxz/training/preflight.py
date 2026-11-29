"""Run-start assertions: refuse to train unless the run is what it claims.

Every check here exists because a specific failure already happened in this
project, or would silently invalidate every result after it:

===================  ==========================================================
check                failure it prevents
===================  ==========================================================
tokenizer sha256     ``prepare_dataset`` **retrains** a tokenizer when the path
                     is missing and no cache exists. With vocab 4096 frozen by
                     rule, a silent retrain changes every token id, every
                     checkpoint and every benchmark comparison.
tokenizer specials   ids 0-7 must be the same reserved tokens; a different
                     tokenizer with the same vocab size would pass a size check.
architecture         parameter count and shape are frozen at 26,208,000; a
                     config edit would break comparability with all history.
model config         vocab 4096 / ctx 512 frozen.
mixture manifest     the realised mixture must be within tolerance, and the
                     file must hash to what the manifest says.
suite digests        the 454 and 60-task corpora must be the ones every
                     historical score was measured with.
checkpoint backup    an external copy must exist *before* the run. The
                     environment wipe already destroyed one set of weights.
===================  ==========================================================

Nothing here trains anything.  ``preflight`` is a pure check that raises
:class:`PreflightError` with the entire list of problems, so a user fixes them
all at once rather than one per run.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

__all__ = ["PreflightError", "PreflightResult", "Check",
           "EXPECTED_TOKENIZER_SHA256", "EXPECTED_VOCAB", "EXPECTED_CONTEXT",
           "EXPECTED_PARAMETERS", "EXPECTED_SPECIALS",
           "check_tokenizer", "check_tokenizer_specials", "check_architecture",
           "check_mixture", "check_suites", "check_external_backup",
           "preflight", "assert_preflight",
           "hash_file", "hash_file_if_present"]

#: Frozen by project rule. Changing these invalidates every historical result.
EXPECTED_TOKENIZER_SHA256 = (
    "b650def303cdfeef845fcf7cf32b2fb0896e90824a9706f9a54ebd40cc2dfe43")
EXPECTED_VOCAB = 4096
EXPECTED_CONTEXT = 512
EXPECTED_PARAMETERS = 26_208_000

#: Reserved id assignments in the frozen tokenizer.  A replacement tokenizer
#: could match the vocabulary size and still be wrong; these pins catch that.
EXPECTED_SPECIALS = {
    "<pad>": 0, "<bos>": 2, "<eos>": 3, "<|user|>": 4,
    "<|assistant|>": 5, "<|system|>": 6, "<|end|>": 7,
}

#: Suite digests, as recorded in reports/SUITE3A1_MANIFEST.json.
EXPECTED_SUITE_DIGESTS = {
    "3a": "629d036f",
    "3a1": "ed7d6724",
}


class PreflightError(RuntimeError):
    """One or more run-start assertions failed. Nothing was trained."""

    def __init__(self, problems: List[str]):
        self.problems = list(problems)
        body = "\n".join(f"  [FAIL] {p}" for p in self.problems)
        super().__init__(
            f"{len(self.problems)} preflight check(s) failed; the run must not "
            f"start:\n{body}")


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "ok": self.ok, "detail": self.detail}


@dataclass
class PreflightResult:
    checks: List[Check] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)

    @property
    def problems(self) -> List[str]:
        return [f"{c.name}: {c.detail}" for c in self.checks if not c.ok]

    def to_dict(self) -> Dict[str, Any]:
        return {"ok": self.ok,
                "checks": [c.to_dict() for c in self.checks],
                "failed": self.problems}


def hash_file(path: "str | Path", chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def hash_file_if_present(path: "str | Path") -> Optional[str]:
    p = Path(path)
    return hash_file(p) if p.exists() else None


# ---------------------------------------------------------------------------
# individual checks
# ---------------------------------------------------------------------------
def check_tokenizer(path: "str | Path",
                    expected_sha256: str = EXPECTED_TOKENIZER_SHA256) -> Check:
    """Verify the tokenizer exists and hashes to the frozen value.

    Missing and mismatched are distinguished, and neither is ever repaired.
    Silently retraining here would change every token id in the run.
    """
    p = Path(path)
    if not p.exists():
        return Check("tokenizer_sha256", False,
                     f"tokenizer missing at {p}. Refusing to continue: "
                     f"prepare_dataset would retrain one, changing every token "
                     f"id. Restore the frozen tokenizer "
                     f"(sha256 {expected_sha256[:16]}...).")
    actual = hash_file(p)
    if actual != expected_sha256:
        return Check("tokenizer_sha256", False,
                     f"tokenizer mismatch at {p}: expected {expected_sha256}, "
                     f"got {actual}. Refusing to continue and refusing to "
                     f"rebuild it.")
    return Check("tokenizer_sha256", True, f"{actual[:16]}... at {p}")


def check_tokenizer_specials(tokenizer) -> Check:
    """The reserved id assignments must be the frozen ones."""
    bad = []
    for name, want in EXPECTED_SPECIALS.items():
        try:
            got = tokenizer.special_id(name)
        except Exception as exc:                      # noqa: BLE001
            bad.append(f"{name} unresolvable ({type(exc).__name__})")
            continue
        if got != want:
            bad.append(f"{name} id {got} != {want}")
    if bad:
        return Check("tokenizer_specials", False, "; ".join(bad))
    if getattr(tokenizer, "vocab_size", None) != EXPECTED_VOCAB:
        return Check("tokenizer_specials", False,
                     f"vocab_size {getattr(tokenizer, 'vocab_size', None)} "
                     f"!= {EXPECTED_VOCAB}")
    return Check("tokenizer_specials", True,
                 f"7 specials pinned, vocab {EXPECTED_VOCAB}")


def check_architecture(model_cfg: Dict[str, Any]) -> Check:
    """Frozen architecture: parameter count, vocab and context length."""
    from ..model.transformer import BoxzLM
    from ..config import ModelConfig

    known = {f for f in ModelConfig.__dataclass_fields__}   # type: ignore[attr-defined]
    mc = ModelConfig(**{k: v for k, v in (model_cfg or {}).items() if k in known})
    if mc.vocab_size != EXPECTED_VOCAB:
        return Check("architecture", False,
                     f"vocab_size {mc.vocab_size} != {EXPECTED_VOCAB} (frozen)")
    if mc.context_length != EXPECTED_CONTEXT:
        return Check("architecture", False,
                     f"context_length {mc.context_length} != {EXPECTED_CONTEXT} (frozen)")
    try:
        model = BoxzLM(mc, seed=0)
        n = int(model.num_parameters())
    except Exception as exc:                          # noqa: BLE001
        return Check("architecture", False,
                     f"could not build model to count parameters: "
                     f"{type(exc).__name__}: {exc}")
    if n != EXPECTED_PARAMETERS:
        return Check("architecture", False,
                     f"{n:,} parameters != {EXPECTED_PARAMETERS:,} (frozen)")
    return Check("architecture", True,
                 f"{n:,} params, vocab {mc.vocab_size}, ctx {mc.context_length}")


def check_mixture(manifest_path: "str | Path",
                  mixture_path: Optional["str | Path"] = None,
                  min_instruction_share: float = 0.20) -> Check:
    """The realised mixture must be within tolerance and hash as claimed."""
    from .mixture.builder import MANIFEST_VERSION, MixtureError, load_manifest

    p = Path(manifest_path)
    try:
        data = load_manifest(p)
    except FileNotFoundError:
        return Check("mixture", False, f"manifest missing at {p}")
    except MixtureError as exc:
        return Check("mixture", False, str(exc))
    except Exception as exc:                          # noqa: BLE001
        return Check("mixture", False, f"manifest unreadable: {type(exc).__name__}")

    if data.get("version") != MANIFEST_VERSION:
        return Check("mixture", False, f"unknown version {data.get('version')!r}")

    tol = float(data.get("tolerance_pp", 0.0))
    over = []
    for name, row in data.get("realised", {}).items():
        if name == "__total__" or not isinstance(row, dict):
            continue
        if abs(float(row.get("delta_pp", 0.0))) > tol:
            over.append(f"{name} {row.get('delta_pp'):+.2f} pp")
    if over:
        return Check("mixture", False,
                     f"realised proportions outside {tol:.2f} pp: {', '.join(over)}")

    if mixture_path is not None:
        mp = Path(mixture_path)
        if not mp.exists():
            return Check("mixture", False, f"mixture file missing at {mp}")
        want = data.get("output_sha256")
        got = hash_file(mp)
        if want and got != want:
            return Check("mixture", False,
                         f"mixture file hash {got[:16]}... does not match "
                         f"manifest {str(want)[:16]}...")

    share = float(data.get("instruction_bearing_share", 0.0))
    if share < min_instruction_share:
        return Check("mixture", False,
                     f"instruction-bearing share {share:.1%} is below the "
                     f"{min_instruction_share:.0%} floor (this is the G1 failure: "
                     f"0.3% instruction cost 79% of next-token accuracy)")

    return Check("mixture", True,
                 f"within {tol:.2f} pp, instruction-bearing {share:.1%}")


def check_suites(manifest_path: "str | Path" = "reports/SUITE3A1_MANIFEST.json"
                 ) -> Check:
    """The evaluation corpora must be the frozen ones."""
    p = Path(manifest_path)
    if not p.exists():
        return Check("suites", False, f"suite manifest missing at {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return Check("suites", False, f"suite manifest unreadable: {exc}")
    corpora = data.get("corpora", {})
    bad = []
    for name, prefix in EXPECTED_SUITE_DIGESTS.items():
        entry = corpora.get(name) or {}
        digest = str(entry.get("digest", ""))
        if not digest.startswith(prefix):
            bad.append(f"{name} digest {digest[:8] or 'absent'} != {prefix}")
    if bad:
        return Check("suites", False,
                     "; ".join(bad) + " -- historical scores would not be comparable")
    total = corpora.get("all", {}).get("tasks")
    return Check("suites", True, f"3a/3a1 digests pinned, {total} tasks total")


def check_external_backup(paths: List["str | Path"]) -> Check:
    """At least one copy of the starting checkpoint must live outside the tree.

    "Outside the tree" is checked structurally: the path must not resolve under
    the repository root, because a backup inside the repository dies with the
    sandbox exactly as the original weights did.
    """
    repo_root = Path(__file__).resolve().parents[2]
    if not paths:
        return Check("external_backup", False,
                     "no backup path supplied; an external copy must exist "
                     "before training starts")
    outside, missing = [], []
    for raw in paths:
        p = Path(raw).expanduser().resolve()
        try:
            p.relative_to(repo_root)
            inside = True
        except ValueError:
            inside = False
        if not p.exists():
            missing.append(str(p))
        elif not inside:
            outside.append(str(p))
    if missing:
        return Check("external_backup", False,
                     f"backup path(s) do not exist: {missing}")
    if not outside:
        return Check("external_backup", False,
                     "every backup path is inside the repository, so it is not "
                     "an external copy")
    return Check("external_backup", True, f"{len(outside)} external copy(ies)")


# ---------------------------------------------------------------------------
# aggregate
# ---------------------------------------------------------------------------
def preflight(
    config_path: "str | Path",
    *,
    tokenizer_path: Optional["str | Path"] = None,
    expected_tokenizer_sha256: str = EXPECTED_TOKENIZER_SHA256,
    mixture_manifest: Optional["str | Path"] = None,
    mixture_path: Optional["str | Path"] = None,
    suite_manifest: "str | Path" = "reports/SUITE3A1_MANIFEST.json",
    external_backups: Optional[List["str | Path"]] = None,
    min_instruction_share: float = 0.20,
    require_mixture: bool = True,
) -> PreflightResult:
    """Run every check and return the full result.

    Never raises for a failed check -- call ``result.ok`` or use
    :func:`assert_preflight`.  A failed check never mutates anything.
    """
    result = PreflightResult()
    cfg_path = Path(config_path)
    if not cfg_path.exists():
        result.checks.append(Check("config", False, f"config missing at {cfg_path}"))
        return result

    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        result.checks.append(Check("config", False, f"config unreadable: {exc}"))
        return result
    result.checks.append(Check("config", True, str(cfg_path)))

    data_cfg = cfg.get("data", {}) or {}
    tok = tokenizer_path or data_cfg.get("tokenizer_path")
    if tok is None:
        result.checks.append(Check(
            "tokenizer_sha256", False,
            "no tokenizer_path in config and none supplied; refusing to let "
            "prepare_dataset train one"))
    else:
        result.checks.append(check_tokenizer(tok, expected_tokenizer_sha256))
        p = Path(tok)
        if p.exists() and check_tokenizer(tok, expected_tokenizer_sha256).ok:
            try:
                from ..tokenizer.bpe import BPETokenizer
                result.checks.append(
                    check_tokenizer_specials(BPETokenizer.load(str(p))))
            except Exception as exc:                  # noqa: BLE001
                result.checks.append(Check(
                    "tokenizer_specials", False,
                    f"could not load tokenizer: {type(exc).__name__}: {exc}"))

    result.checks.append(check_architecture(cfg.get("model", {}) or {}))

    if require_mixture:
        if mixture_manifest is None:
            result.checks.append(Check(
                "mixture", False,
                "no mixture manifest supplied. A run may not start on a "
                "dataset list: DataConfig(dataset=[a, b]) concatenates, and a "
                "requested 50/50 measured 3.08/96.92."))
        else:
            result.checks.append(check_mixture(
                mixture_manifest, mixture_path, min_instruction_share))

    result.checks.append(check_suites(suite_manifest))
    result.checks.append(check_external_backup(list(external_backups or [])))
    return result


def assert_preflight(result: PreflightResult) -> None:
    """Raise :class:`PreflightError` carrying every failed check."""
    if not result.ok:
        raise PreflightError(result.problems)
