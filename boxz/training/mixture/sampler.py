"""Batch-level verification that sampling preserves the mixture.

A manifest can be right and the trainer can still be wrong.  The failure mode
this module exists to catch is the one G1 had: the *dataset* was 3% instruction,
but because samples were drawn as contiguous windows out of a concatenated
token array, batches rarely contained instruction and, when they did, a single
512-token window straddled instruction rows and raw JavaScript.

So the check is not "what fraction of the file is instruction?" but
"**what fraction of the tokens in an actual batch of this exact shape is
instruction?**" -- measured by running the sampler.

Measured fact this module encodes: ``TokenizedCorpus.batch`` picks
``rng.integers(0, len(data) - ctx)`` per sample and slices 512 contiguous
tokens.  Sampling from a concatenated blob therefore has a per-token inclusion
probability, not a per-document one, and the variance in batch composition is
high.

``MixtureSampler`` instead samples **documents** and slices within them, which
gives per-document uniformity; the verification function measures what that
actually produces.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .builder import (DOC_CLOSE, DOC_OPEN, MixtureError, MixtureSpec,
                      Stratum, kind_of_body)

__all__ = ["MixtureSampler", "SamplingReport", "verify_batch_sampling",
           "estimate_concatenated_batch_share"]


@dataclass
class SamplingReport:
    """What a batch sampler actually produced."""

    batches: int
    batch_size: int
    context_length: int
    tokens_per_stratum: Dict[str, int]
    realised_share: Dict[str, float]
    requested_share: Dict[str, float]
    delta_pp: Dict[str, float]
    worst_delta_pp: float
    within_tolerance: bool
    tolerance_pp: float
    #: Fraction of sampled windows that contained no stratum marker at all.
    pure_windows: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "batches": int(self.batches),
            "batch_size": int(self.batch_size),
            "context_length": int(self.context_length),
            "tokens_per_stratum": {k: int(v) for k, v in
                                   self.tokens_per_stratum.items()},
            "realised_share": {k: round(v, 6) for k, v in self.realised_share.items()},
            "requested_share": {k: round(v, 6) for k, v in self.requested_share.items()},
            "delta_pp": {k: round(v, 4) for k, v in self.delta_pp.items()},
            "worst_delta_pp": round(float(self.worst_delta_pp), 4),
            "tolerance_pp": float(self.tolerance_pp),
            "within_tolerance": bool(self.within_tolerance),
        }


class MixtureSampler:
    """Draws fixed-shape batches from a *packed* mixture, tracking strata.

    Why packing, and why it is not the G1 trap
    ------------------------------------------
    Measured on the real M2 mixture: **100% of ``sft_replay`` documents and 100%
    of ``p2b_instruction`` documents are shorter than one 512-token window**
    (instruction documents average 60 tokens). Drawing whole documents into
    512-token slots therefore wastes up to 88% of every such slot on padding,
    and the realised per-slot share of instruction fell from 12.0% to 2.5% even
    though selection was exact to 0.01 pp.

    So documents are **packed** into one contiguous stream -- separated by their
    ``<|doc|>``/``<|end|>`` markers, so no window silently splices two unrelated
    documents together -- and windows are drawn from the packed stream. Every
    token in a window is then real content.

    G1 concatenated too, so the difference is worth stating precisely:

    * G1 concatenated **unweighted, unshuffled** sources, so the first 3% of the
      file was instruction and the remaining 97% was not, and a random window
      almost never landed in the instruction region.
    * This packs **documents chosen to the requested token quota** and **shuffles
      document order**, so instruction documents are spread throughout the
      stream and a random window gets the requested share.

    ``document_order`` is fixed by the spec seed, so a run is reproducible.
    """

    def __init__(self, documents: Sequence[Tuple[str, List[int]]],
                 context_length: int, seed: int = 0):
        if not documents:
            raise MixtureError("sampler needs at least one document")
        self.docs = list(documents)
        self.ctx = int(context_length)
        self.rng = np.random.default_rng(seed)
        # Packed stream plus a per-token stratum label, so a window can be
        # attributed token by token instead of guessed per document.
        ids: List[int] = []
        labels: List[int] = []
        self.strata = sorted({name for name, _ in self.docs})
        self._index = {name: i for i, name in enumerate(self.strata)}
        for name, doc in self.docs:
            idx = self._index[name]
            ids.extend(doc)
            labels.extend([idx] * len(doc))
        self.stream = np.asarray(ids, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int32)
        if len(self.stream) <= self.ctx:
            raise MixtureError(
                f"packed stream is {len(self.stream)} tokens, shorter than one "
                f"window of {self.ctx}")
        self._cum = np.cumsum(np.bincount(self.labels,
                                          minlength=len(self.strata)))
        self._cum = np.concatenate([[0], self._cum])

    @classmethod
    def from_manifest(cls, manifest_path: "str | Path", tokenizer,
                      context_length: int, seed: int = 0) -> "MixtureSampler":
        """Rebuild the exact mixture a manifest describes.

        Stratum membership cannot be recovered from the mixture file alone: an
        earlier version inferred it from document content and mislabelled 62,155
        npm documents as "unknown", making a correct mixture look 12 pp wrong.
        """
        import json

        from .builder import _inventory, _select

        man = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        strata = [Stratum(name=s["name"], path=s["path"], share=0.0, fmt=s["fmt"],
                          marker=s.get("marker") or "",
                          kinds=tuple(s.get("kinds") or ()),
                          max_available=float(s.get("max_available", 1.0)),
                          instruction=bool(s.get("instruction", False)))
                  for s in man["sources"]]
        for st, row in zip(strata, man["sources"]):
            object.__setattr__(
                st, "share", float(man["realised"][st.name]["requested_share"]))
        spec = MixtureSpec(strata=strata, total_tokens=int(man["target_tokens"]),
                           tolerance_pp=float(man["tolerance_pp"]),
                           seed=int(man["seed"]))
        inventory = _inventory(spec, tokenizer, verbose=False)
        selected = _select(spec, inventory, np.random.default_rng(spec.seed))
        # Replay the builder's own shuffle so the packed stream matches the file.
        flat = [d for docs in selected.values() for d in docs]
        order = np.random.default_rng(spec.seed).permutation(len(flat))
        docs: List[Tuple[str, List[int]]] = []
        for i in order:
            d = flat[int(i)]
            docs.append((d.stratum,
                         list(tokenizer.encode(DOC_OPEN + d.text + DOC_CLOSE))))
        return cls(docs, context_length=context_length, seed=seed)

    @classmethod
    def from_file(cls, path: "str | Path", tokenizer,
                  context_length: int, seed: int = 0) -> "MixtureSampler":
        """Best-effort loading without a manifest. Prefer :meth:`from_manifest`."""
        raw = Path(path).read_text(encoding="utf-8", errors="replace")
        bodies = re.findall(
            re.escape(DOC_OPEN) + r"(.*?)" + re.escape(DOC_CLOSE), raw, re.S)
        docs: List[Tuple[str, List[int]]] = []
        for body in bodies:
            stratum = ("sft_replay"
                       if ("<|user|>" in body or "<|assistant|>" in body)
                       else kind_of_body(body))
            docs.append((stratum, list(tokenizer.encode(
                DOC_OPEN + body + DOC_CLOSE))))
        if not docs:
            raise MixtureError(f"{path} contains no documents")
        return cls(docs, context_length=context_length, seed=seed)

    def batch(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, List[int], List[int]]:
        """Return (x, y, lengths, start_offsets) for one batch.

        ``start_offsets`` locate each window in the packed stream, so a caller
        can attribute tokens without drawing again (an earlier version re-drew
        inside verification, which desynchronised the tally from the batch).
        """
        x = np.zeros((batch_size, self.ctx), dtype=np.int64)
        y = np.zeros((batch_size, self.ctx), dtype=np.int64)
        hi = len(self.stream) - self.ctx
        starts = self.rng.integers(0, hi, size=batch_size)
        for i, start in enumerate(starts):
            seq = self.stream[start:start + self.ctx]
            x[i] = seq
            y[i, :-1] = seq[1:]
            # The final target is the token *after* the window, matching
            # TokenizedCorpus.batch (y = data[s+1 : s+1+ctx]).  Setting
            # y[-1] = seq[-1] instead asked the model to predict a token it had
            # just been given as input, i.e. a free correct answer at one
            # position in every window.
            y[i, -1] = self.stream[start + self.ctx]
        return x, y, [self.ctx] * batch_size, [int(s) for s in starts]

    def stratum_share(self, starts: Sequence[int]) -> Dict[str, float]:
        """Exact per-stratum share of the tokens in the given windows."""
        counts = np.zeros(len(self.strata), dtype=np.int64)
        for start in starts:
            window = self.labels[start:start + self.ctx]
            counts += np.bincount(window, minlength=len(self.strata))
        total = int(counts.sum()) or 1
        return {name: counts[i] / total for i, name in enumerate(self.strata)}


#: Measured convergence of window sampling on packed streams. A single batch
#: carries almost no information about the mixture, so a verification run below
#: these sizes cannot support a tight tolerance:
#:
#:     windows   realised(p=0.20)   binomial +-1.96 se
#:          80               0.26          8.8 pp
#:         400               0.24          3.9 pp
#:         800               0.23          2.8 pp
#:        4000               0.20          1.2 pp
#:       16000               0.20          0.6 pp
DEFAULT_MIN_SEQUENCES = 4000


def verify_batch_sampling(sampler: MixtureSampler,
                          requested: Dict[str, float],
                          batch_size: int,
                          batches: int,
                          tolerance_pp: float = 1.0,
                          min_sequences: int = DEFAULT_MIN_SEQUENCES) -> SamplingReport:
    """Measure realised per-stratum share across many real batches.

    Raises :class:`MixtureError` when the run is too short to support the
    requested tolerance, rather than returning a report that looks precise and
    is not.
    """
    n = int(batches) * int(batch_size)
    if n < min_sequences and tolerance_pp < 2.5:
        raise MixtureError(
            f"batch verification draws {n} sequences, below min_sequences="
            f"{min_sequences} for a {tolerance_pp:.1f} pp tolerance. "
            f"Measured: 80 sequences deviate ~8.8 pp by chance alone. "
            f"Raise batches/batch_size, or loosen tolerance deliberately.")
    starts: List[int] = []
    for _ in range(batches):
        _x, _y, _lengths, batch_starts = sampler.batch(batch_size)
        starts.extend(batch_starts)

    shares = sampler.stratum_share(starts)
    total_tokens = len(starts) * sampler.ctx
    tally = {name: int(round(share * total_tokens))
             for name, share in shares.items()}
    realised = dict(shares)
    deltas = {k: (realised.get(k, 0.0) - requested[k]) * 100 for k in requested}
    worst = max((abs(v) for v in deltas.values()), default=0.0)
    return SamplingReport(
        batches=batches, batch_size=batch_size,
        context_length=sampler.ctx,
        tokens_per_stratum={k: v for k, v in tally.items() if v},
        realised_share=realised,
        requested_share=dict(requested),
        delta_pp=deltas,
        worst_delta_pp=worst,
        within_tolerance=worst <= tolerance_pp,
        tolerance_pp=tolerance_pp,
    )


def estimate_concatenated_batch_share(document_tokens: Sequence[int],
                                      strata: Sequence[str],
                                      instruction_strata: Sequence[str],
                                      context_length: int, samples: int,
                                      seed: int = 0) -> float:
    """What share of a *contiguous* window would be instruction?

    Reproduces ``TokenizedCorpus.batch`` exactly: concatenate every document's
    tokens, then draw random contiguous windows. This is what G1 did, and
    quantifying it is the point of the comparison.
    """
    # build a per-token label vector
    labels: List[np.ndarray] = []
    for n, name in zip(document_tokens, strata):
        labels.append(np.full(n, 1 if name in instruction_strata else 0, dtype=np.int8))
    if not labels:
        return 0.0
    flat = np.concatenate(labels)
    if len(flat) <= context_length:
        return float(flat.mean())
    rng = np.random.default_rng(seed)
    hi = len(flat) - context_length
    total = 0
    for _ in range(samples):
        s = int(rng.integers(0, hi))
        total += int(flat[s:s + context_length].sum())
    return total / (samples * context_length)
