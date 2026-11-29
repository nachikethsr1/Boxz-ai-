"""Balanced-mixture construction for Boxz.

Design reference: ``design/PHASE3B_LEARNING_DESIGN.md``.

The problem this package solves, stated once and plainly:

``DataConfig(dataset=[a, b])`` **concatenates** its sources. A config that
requests 50/50 produced a measured 3.08% / 96.92% split, and that is how G1
destroyed its instruction following. Proportions that are *requested* are not
proportions that are *realised*.

So this package never trusts a request. It builds the mixture as a list of
documents, measures the realised per-stratum token proportions, and refuses to
write its output unless those proportions match the request within a stated
tolerance.
"""

from __future__ import annotations

from .builder import (MixtureSpec, Stratum, MixtureError, build_mixture,
                      measure_proportions, load_manifest, MANIFEST_VERSION,
                      DEFAULT_TOLERANCE_PP)
from .sampler import MixtureSampler, SamplingReport, verify_batch_sampling

__all__ = [
    "MixtureSpec", "Stratum", "MixtureError", "build_mixture",
    "measure_proportions", "load_manifest", "MANIFEST_VERSION",
    "DEFAULT_TOLERANCE_PP", "MixtureSampler", "SamplingReport",
    "verify_batch_sampling",
]
