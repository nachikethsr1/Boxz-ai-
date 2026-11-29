"""Document-level mixture builder with realised-proportion assertions.

Three passes, all measured:

1. **Inventory** -- split every source into documents, tokenise each once, and
   record its exact token count.  Measured cost is ~1.87M tokens/s, so a full
   pass over all available material is about 20 seconds.  Exactness is cheap;
   guessing is not.
2. **Select** -- per stratum, draw documents until the requested token quota is
   met, honouring a source cap and cycling when a stratum is exhausted.
3. **Assert** -- compare realised token shares against the request.  A mismatch
   beyond tolerance raises :class:`MixtureError` and *nothing is written*.

Why the builder samples documents rather than trusting a file
-------------------------------------------------------------
Two measured traps in this project's own data:

* ``DataConfig(dataset=[a, b])`` **concatenates**. A config requesting a 50/50
  balance produced a measured **3.08% / 96.92%** split, and that is how G1
  destroyed its instruction following.
* ``data/processed/p2b/p2b_train.txt`` looks like one "balanced" corpus. By
  **characters** it is 26.32% instruction / 23.07% python / 22.68% javascript /
  19.23% text / 7.48% html / 1.21% css. By **tokens** -- the thing that is
  actually trained on -- it is **16.23% / 25.44% / 24.11% / 25.61% / 7.28% /
  1.33%**. Code compresses about twice as much per character as prose, so a
  character-measured "balanced" corpus is not token-balanced at all
  (instruction is 38% under-weighted, text 33% over-weighted).

So this module never describes a file. It labels documents and counts tokens.

Document formats
----------------
============================  ===================================================
``fmt``                        boundary
============================  ===================================================
``doc``                        literal ``<|doc|>`` ... ``<|end|>`` blocks
``jsonl``                      one document per row, rendered as chat
``headered``                   lines matching ``// <path>`` (npm/three.js layout)
``tail_after``                 everything after a marker
============================  ===================================================

``<|doc|>`` is **not** a reserved token here -- it encodes to six ordinary
tokens -- while ``<|end|>`` is reserved (id 7). Token counts therefore include
the opener's six tokens, because the model will see them.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = ["MixtureSpec", "Stratum", "MixtureError", "build_mixture",
           "measure_proportions", "load_manifest", "MANIFEST_VERSION",
           "DEFAULT_TOLERANCE_PP", "DOC_OPEN", "DOC_CLOSE", "inventory_source",
           "P2B_KIND_PREFIXES", "kind_of_body"]

#: Delimiters shared with the existing Phase 3 corpora.
DOC_OPEN = "<|doc|>"
DOC_CLOSE = "<|end|>"

MANIFEST_VERSION = "boxz-mixture-v2"

#: Default tolerance between requested and realised share, in percentage
#: points.  Rationale in ``design/PHASE3B_LEARNING_DESIGN.md`` §7.3: 1.0 pp is
#: tight enough that a 4% requested stratum cannot silently become 2%, and loose
#: enough that whole-document granularity can satisfy it.
DEFAULT_TOLERANCE_PP = 1.0

#: P2B document bodies begin with a single lowercase hyphen-free word naming
#: their kind. Measured over all 4,218 documents: instruction 3719, python 203,
#: javascript 144, text 77, html 66, css 9.
P2B_KIND_PREFIXES = ("instruction", "python", "javascript", "text", "html", "css")

#: npm / three.js source files begin with a line comment holding the file path.
_HEADER_RE = re.compile(r"^//\s+\S+\.(?:js|cjs|mjs|ts|json|md|css|html)\s*$", re.M)


class MixtureError(ValueError):
    """Raised when a mixture cannot be built to specification.

    The builder fails closed: this exception means *nothing was written*.
    """


def kind_of_body(body: str) -> str:
    """Return the P2B kind label of a document body, or ``"unknown"``.

    The label is a literal first word -- not a guess based on content -- so this
    is exact for this corpus.  Anything unrecognised is reported as
    ``"unknown"`` rather than being silently bucketed.
    """
    head = body.lstrip()[:24].split()
    if not head:
        return "unknown"
    word = head[0].strip(":").lower()
    return word if word in P2B_KIND_PREFIXES else "unknown"


# ---------------------------------------------------------------------------
# specification
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Stratum:
    """One component of the mixture.

    ``kinds`` restricts the stratum to documents whose label is listed; this is
    how the five P2B language strata are separated out of a single file.  A
    stratum matching zero documents is an error, never an empty quota.
    """

    name: str
    path: str
    share: float
    fmt: str = "doc"
    #: For ``jsonl``/``headered``/``tail_after``: a marker, unused for ``doc``.
    marker: str = ""
    #: Allowed document kind labels; empty means "all kinds".
    kinds: Tuple[str, ...] = ()
    #: Hard ceiling on the fraction of available documents this stratum may
    #: draw (1.0 = all of them).
    max_available: float = 1.0
    #: Chat markers in a document mark it as instruction-bearing.
    instruction: bool = False

    def accepts(self, body: str) -> bool:
        return (not self.kinds) or (kind_of_body(body) in self.kinds)


@dataclass
class MixtureSpec:
    """A requested mixture."""

    strata: List[Stratum]
    total_tokens: int
    tolerance_pp: float = DEFAULT_TOLERANCE_PP
    seed: int = 20261127

    def validate(self) -> None:
        if not self.strata:
            raise MixtureError("mixture has no strata")
        if self.total_tokens <= 0:
            raise MixtureError(f"total_tokens must be positive, got {self.total_tokens}")
        total = sum(s.share for s in self.strata)
        if abs(total - 1.0) > 1e-6:
            raise MixtureError(
                f"stratum shares sum to {total:.6f}, not 1.0. Refusing to build a "
                f"mixture whose request is already inconsistent. (Declaring "
                f"dataset: [a, b] is not the same as asking for 50/50 -- that is "
                f"exactly how a requested balance measured 3.08%/96.92%.)")
        for s in self.strata:
            if s.share < 0:
                raise MixtureError(f"stratum {s.name!r} has negative share")
        names = [s.name for s in self.strata]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise MixtureError(f"duplicate stratum names: {sorted(dupes)}")

    @property
    def instruction_share(self) -> float:
        return sum(s.share for s in self.strata if s.instruction)

    def digest(self) -> str:
        blob = json.dumps(
            {"total_tokens": self.total_tokens, "tolerance_pp": self.tolerance_pp,
             "seed": self.seed,
             "strata": [{"name": s.name, "path": s.path, "share": s.share,
                         "fmt": s.fmt, "marker": s.marker,
                         "kinds": list(s.kinds),
                         "max_available": s.max_available,
                         "instruction": s.instruction}
                        for s in self.strata]},
            sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()


# ---------------------------------------------------------------------------
# inventory
# ---------------------------------------------------------------------------
@dataclass
class Doc:
    """One candidate document, with its measured token count."""

    stratum: str
    text: str
    tokens: int
    source: str
    index: int
    kind: str = "unknown"

    def rendered(self) -> str:
        return DOC_OPEN + self.text + DOC_CLOSE


def _split_source(raw: str, stratum: Stratum, path: Path) -> List[str]:
    """Split a source file into raw document bodies."""
    if stratum.fmt == "doc":
        bodies = re.findall(
            re.escape(DOC_OPEN) + r"(.*?)" + re.escape(DOC_CLOSE), raw, re.S)
        if not bodies:
            raise MixtureError(
                f"{path} contains no {DOC_OPEN}...{DOC_CLOSE} documents")
        return bodies

    if stratum.fmt == "jsonl":
        from ...chat.template import render_messages

        out: List[str] = []
        for line in raw.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            msgs = row.get("messages") or []
            if not msgs:
                continue
            out.append(render_messages(msgs))
        if not out:
            raise MixtureError(f"{path} contains no usable JSONL rows")
        return out

    if stratum.fmt == "headered":
        # npm/three.js layout: "// three/Addons.js" precedes each file's body.
        pieces = _HEADER_RE.split(raw)
        # pieces[0] is any preamble (the first header is at the very start)
        bodies = [p for p in pieces if p.strip()]
        if not bodies:
            raise MixtureError(
                f"{path} contains no '// <path>' file headers; cannot split it "
                f"into documents")
        return bodies

    if stratum.fmt == "tail_after":
        if not stratum.marker:
            raise MixtureError(f"{stratum.name}: tail_after needs a marker")
        at = raw.rfind(stratum.marker)
        if at < 0:
            raise MixtureError(
                f"{path} does not contain the marker {stratum.marker!r}")
        return [raw[at:]]

    raise MixtureError(f"{stratum.name}: unknown fmt {stratum.fmt!r}")


def inventory_source(stratum: Stratum, tokenizer) -> List[Doc]:
    """Split one stratum into labelled documents and measure each exactly."""
    path = Path(stratum.path)
    if not path.exists():
        raise MixtureError(
            f"stratum {stratum.name!r} source is missing: {path}. "
            f"The builder will not substitute another file.")
    raw = path.read_text(encoding="utf-8", errors="replace")
    bodies = [b for b in _split_source(raw, stratum, path) if stratum.accepts(b)]
    if not bodies:
        wanted = ", ".join(stratum.kinds) if stratum.kinds else "any kind"
        raise MixtureError(
            f"stratum {stratum.name!r} matched zero documents in {path} "
            f"(wanted kinds: {wanted}). A stratum cannot be satisfied by "
            f"documents that do not exist.")

    docs: List[Doc] = []
    for i, body in enumerate(bodies):
        rendered = DOC_OPEN + body + DOC_CLOSE
        docs.append(Doc(stratum=stratum.name, text=body,
                        tokens=len(tokenizer.encode(rendered)),
                        source=str(path), index=i,
                        kind=kind_of_body(body)))
    total = sum(d.tokens for d in docs)
    if total <= 0:
        raise MixtureError(f"stratum {stratum.name!r} tokenised to zero tokens")
    return docs


def _inventory(spec: MixtureSpec, tokenizer, verbose: bool) -> Dict[str, List[Doc]]:
    out: Dict[str, List[Doc]] = {}
    for stratum in spec.strata:
        docs = inventory_source(stratum, tokenizer)
        out[stratum.name] = docs
        if verbose:
            print(f"  [inventory] {stratum.name:16s} {len(docs):>6,} docs "
                  f"{sum(d.tokens for d in docs):>12,} tokens", flush=True)
    return out


# ---------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------
def _select(spec: MixtureSpec, inventory: Dict[str, List[Doc]],
            rng) -> Dict[str, List[Doc]]:
    """Choose documents so realised token shares match the request.

    Quotas are in tokens, not documents.  Documents here differ in size by two
    orders of magnitude (a 30-token CSS rule, a 394,000-token instruction blob),
    so counting documents would give wildly wrong proportions.
    """
    selected: Dict[str, List[Doc]] = {}
    for stratum in spec.strata:
        pool = list(inventory[stratum.name])
        if stratum.max_available < 1.0:
            # Cap deterministically by taking the shortest documents, so the cap
            # represents a bulk of material rather than a lucky sample.
            pool.sort(key=lambda d: (d.tokens, d.index))
            pool = pool[:max(1, int(len(pool) * stratum.max_available))]
        want = stratum.share * spec.total_tokens
        chosen: List[Doc] = []
        got = 0
        guard = 0
        while got < want - 1e-9 and guard < 10_000:
            for doc in pool:
                chosen.append(doc)
                got += doc.tokens
                if got >= want - 1e-9:
                    break
            guard += 1
            if guard >= 10_000:
                raise MixtureError(
                    f"stratum {stratum.name!r} could not reach its quota")
        if not chosen:
            raise MixtureError(f"stratum {stratum.name!r} selected nothing")
        selected[stratum.name] = chosen
    return selected


def measure_proportions(selected: Dict[str, List[Doc]],
                        spec: MixtureSpec) -> Dict[str, Dict]:
    """Realised token counts and shares, measured from the selection."""
    out: Dict[str, Dict] = {}
    grand = sum(d.tokens for docs in selected.values() for d in docs)
    if grand <= 0:
        raise MixtureError("selection totals zero tokens")
    for stratum in spec.strata:
        docs = selected[stratum.name]
        tokens = sum(d.tokens for d in docs)
        distinct = len({d.index for d in docs})
        out[stratum.name] = {
            "requested_share": round(stratum.share, 6),
            "realised_share": round(tokens / grand, 6),
            "delta_pp": round((tokens / grand - stratum.share) * 100, 4),
            "tokens": tokens,
            "documents_drawn": len(docs),
            "distinct_documents": distinct,
            "epochs": round(len(docs) / max(1, distinct), 3),
            "instruction": stratum.instruction,
        }
    out["__total__"] = {"tokens": grand,
                        "documents": sum(len(d) for d in selected.values())}
    return out


def _assert_tolerance(props: Dict[str, Dict], spec: MixtureSpec) -> None:
    """Fail closed: a mixture outside tolerance is never written."""
    problems = []
    for stratum in spec.strata:
        delta = abs(props[stratum.name]["delta_pp"])
        if delta > spec.tolerance_pp:
            problems.append(
                f"  {stratum.name:16s} requested {stratum.share:6.2%} "
                f"realised {props[stratum.name]['realised_share']:6.2%} "
                f"({props[stratum.name]['delta_pp']:+.2f} pp, tolerance "
                f"{spec.tolerance_pp:.2f} pp)")
    if problems:
        raise MixtureError(
            "realised mixture is outside tolerance; nothing written.\n"
            + "\n".join(problems)
            + "\nIncrease total_tokens, loosen tolerance_pp deliberately, or add "
              "documents to the deficient stratum.")


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------
def build_mixture(spec: MixtureSpec, tokenizer, out_path: "str | Path",
                  verbose: bool = True) -> Dict:
    """Build ``out_path`` and its manifest, or raise MixtureError."""
    import numpy as np

    spec.validate()
    out_path = Path(out_path)
    t0 = time.time()

    if verbose:
        print(f"[mixture] spec {spec.digest()[:16]}  target "
              f"{spec.total_tokens:,} tokens", flush=True)
    inventory = _inventory(spec, tokenizer, verbose)
    rng = np.random.default_rng(spec.seed)
    selected = _select(spec, inventory, rng)
    props = measure_proportions(selected, spec)
    _assert_tolerance(props, spec)

    flat: List[Doc] = [d for docs in selected.values() for d in docs]
    order = rng.permutation(len(flat))
    flat = [flat[int(i)] for i in order]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(d.rendered() for d in flat) + "\n",
                        encoding="utf-8")

    manifest = {
        "version": MANIFEST_VERSION,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "spec_sha256": spec.digest(),
        "target_tokens": spec.total_tokens,
        "tolerance_pp": spec.tolerance_pp,
        "seed": spec.seed,
        "tokenizer_vocab_size": getattr(tokenizer, "vocab_size", None),
        "realised": props,
        "instruction_bearing_share": round(sum(
            props[s.name]["realised_share"] for s in spec.strata if s.instruction), 6),
        "sources": [{"name": s.name, "path": s.path, "fmt": s.fmt,
                     "kinds": list(s.kinds), "marker": s.marker,
                     "instruction": s.instruction,
                     "max_available": s.max_available} for s in spec.strata],
        "output": str(out_path),
        "output_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
        "build_seconds": round(time.time() - t0, 2),
        "assertions": {
            "within_tolerance": True,
            "shares_sum_to_one": abs(sum(
                props[s.name]["realised_share"] for s in spec.strata) - 1.0) < 1e-6,
        },
    }
    manifest_path = _manifest_path(out_path)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)

    if verbose:
        print(f"[mixture] wrote {out_path} ({out_path.stat().st_size:,} bytes) "
              f"in {manifest['build_seconds']}s")
        print(f"  {'stratum':16s} {'requested':>9s} {'realised':>9s} "
              f"{'delta':>8s} {'tokens':>12s} {'epochs':>7s}")
        for s in spec.strata:
            r = props[s.name]
            print(f"  {s.name:16s} {r['requested_share']:>9.2%} "
                  f"{r['realised_share']:>9.2%} {r['delta_pp']:>+8.2f} "
                  f"{r['tokens']:>12,} {r['epochs']:>7.2f}")
        print(f"  instruction-bearing realised: "
              f"{manifest['instruction_bearing_share']:.2%}")
    return manifest


def _manifest_path(out_path: Path) -> Path:
    return out_path.with_name(out_path.name + ".manifest.json")


def load_manifest(path: "str | Path") -> Dict:
    """Load a mixture manifest and check it says what it claims."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("version") != MANIFEST_VERSION:
        raise MixtureError(f"{path}: unknown manifest version {data.get('version')!r}")
    if not data.get("assertions", {}).get("within_tolerance"):
        raise MixtureError(f"{path}: manifest does not assert tolerance")
    return data
