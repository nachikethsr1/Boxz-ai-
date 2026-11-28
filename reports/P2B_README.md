# PHASE 2B — CORPUS PREPARED (NO TRAINING)

Committed in `81de366`. This file records the state so a future run can pick it up.

## What was built

| File | Purpose |
|---|---|
| `boxz/data/fetch_p2b.py` | Licence-verified fetcher (GitHub API check before download) |
| `boxz/data/build_p2b.py` | Corpus assembler with invariant assertions |
| `tests/test_corpus_pipeline_2b.py` | 20 regression tests |
| `data/processed/p2b/` | The built corpus (not committed; `data/processed/*` is ignored) |
| `reports/p2b/*.json` | Source and corpus manifests, committed |

## Composition — the point of Phase 2B

Phase 2A's corpus had **0% Python and 0% HTML**. The new one:

| Language | Chars | Share |
|---|---|---|
| text (explanations) | 708,633 | 20.7% |
| javascript | 861,993 | 25.2% |
| python | 855,361 | 25.0% |
| instruction | 912,971 | 26.7% |
| html | 272,989 | 8.0% |
| css | 40,910 | 1.2% |

**1,408,312 train tokens**, 165,055 val tokens. 4,686 documents.

## Licences — all verified before download

MIT ×13 repos, Apache-2.0 ×2 repos.

**Rejected by the licence gate** (would have been used by a naive fetcher):
mdn/content (NOASSERTION), free-programming-books (CC-BY-4.0),
coding-interview-university (CC-BY-SA), nodebestpractices (CC-BY-SA),
30-seconds-of-code (none), TheAlgorithms/JavaScript (GPL-3.0).

## Defect guards, each mapped to a Phase 2A failure

| Phase 2A defect | Guard | Test |
|---|---|---|
| npm block appeared twice | whole-document sha256 dedupe | `test_built_corpus_contains_no_duplicate_block` |
| no document terminator | `<|doc|> … <|end|>` per document | `test_document_boundaries_are_explicit` |
| 33 MB fused "turn" | 16,000-char cap, line-boundary truncation | `test_no_segment_exceeds_the_document_cap` |
| line dedupe destroyed code | never applied; asserted in manifest | `test_repeated_braces_survive_the_pipeline` |
| instructions fused to code | instruction rows are their own documents | language split in manifest |
| val leaked into train | split by document, asserted in `build()` | `test_build_rejects_a_leaking_split` |
| stale cache by char count | sha256 in manifest, verified against files | `test_manifest_records_content_hashes` |
| silent 40% truncation | trainer round-trip test | `test_trainer_reads_the_whole_corpus_not_a_truncated_prefix` |

## What is deliberately NOT done

- No training run on this corpus.
- No tokenizer change.
- No architecture change.
- No change to the G1 benchmark, so v3 remains comparable.

## Next step needs a decision, not more code

G1 proved that adding tokens to a 0.3%-instruction mixture makes the model worse.
Whatever trains on this corpus needs an explicit **mixture** with instruction
replay, and needs **mid-run neural benchmarking** so a regression is caught in
minutes rather than hours. See `reports/G1_RESULT.md` §6.

**Awaiting approval before any training run.**
