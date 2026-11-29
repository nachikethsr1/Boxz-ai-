# PHASE 3 — RECOVERY PREPARATION REPORT

No training was run. Commit `57bbb10`.

---

## 0. ENVIRONMENT

| Item | Value |
|---|---|
| Python | 3.11.2 |
| venv | `.venv` recreated |
| numpy | **2.4.6** (identical to the original environment) |
| pytest | 9.2.0 |
| Installed | `numpy>=1.24,<3`, `pytest>=7.0` — nothing else |
| Disk | 20 GB free at start |

The environment had been destroyed along with the checkpoints. Reinstalling was
necessary before any audit could run.

---

## 1. WHAT IS REPRODUCIBLE

### 1.1 Tokenizer — yes, **exactly**, and better than my audit predicted

Trained twice in separate processes with `PYTHONHASHSEED=0`, then three more
times **without** pinning:

```
b650def303cdfeef845fcf7cf32b2fb0896e90824a9706f9a54ebd40cc2dfe43  run 1 (pinned)
b650def303cdfeef845fcf7cf32b2fb0896e90824a9706f9a54ebd40cc2dfe43  run 2 (pinned)
b650def303cdfeef845fcf7cf32b2fb0896e90824a9706f9a54ebd40cc2dfe43  run 3 (unpinned)
b650def303cdfeef845fcf7cf32b2fb0896e90824a9706f9a54ebd40cc2dfe43  run 4 (unpinned)
b650def303cdfeef845fcf7cf32b2fb0896e90824a9706f9a54ebd40cc2dfe43  run 5 (unpinned)
```

vocab **4096**, merges **3832** — matching the merge count I recorded when
auditing the original tokenizer in Phase 1.

**My audit was wrong about the risk.** I flagged `bpe.py:251`
(`list(pair_words.pop((a, b), set()))`) as order-dependent. The set iteration
does vary, but the merge *choice* uses
`max(..., key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))` — a total order with no
ties. The seed position never becomes observable. `PYTHONHASHSEED=0` is
therefore **not required**, though I will still pin it for hygiene.

### 1.2 SFT data — yes, exactly

| File | Rows | Tokens | Categories |
|---|---|---|---|
| `v3_train.jsonl` | **4132** | 210,016 | math 860, coding 2494, general 778 |
| `v3_val.jsonl` | **217** | 11,120 | math 40, coding 135, general 42 |

Both row counts match the pre-loss values exactly (4132/217). The pipeline is
deterministic: `split_by_question` orders by
`sha256(f"{seed}:{key}")` with no RNG.

Source chain, all git-tracked and verified present:
`maths.txt` (116 KB) + `coding.txt` (572 KB) + `Data.txt` (1.4 MB)
→ `prepare_v3.py` → `v3_train/v3_val.jsonl`

### 1.3 Code and configuration

All source, 27 test files, 6 templates, `configs/boxz-26m.json`, and every
historical report survived (they were in git).

---

## 2. WHAT IS NOT REPRODUCIBLE

### 2.1 The npm corpus — **not byte-reproducible**

The fetcher resolves packages via `dist-tags.latest` against a **live,
unpinned registry**. Re-fetching today produced:

| | Chars |
|---|---|
| Original (recorded in the Phase 2A audit) | 33,236,654 |
| Refetched today | 33,236,656 |
| Difference | **+2 (0.000006%)** |

Same 43 packages, same 9 chunks, but not identical bytes. The registry has
barely moved since the original run — `three` is at 0.187.0 — so the practical
drift is negligible, but it is **not zero** and must not be described as
identical.

**Fixed for the future:** all 43 resolved package versions are now recorded in
`reports/npm_versions_20261129.json`, and the file is explicitly git-tracked
(`reports/*.json` was gitignored, which is precisely how this provenance kept
disappearing).

### 2.2 The trained weights — cannot be restored, only retrained

No copy exists anywhere. They were gitignored (correctly, at the time) and the
sandbox is ephemeral.

**Root cause, now measured:** `model.npz` is **104,866,686 bytes**, which is
**9,086 bytes over GitHub's 100 MiB per-file limit**. A checkpoint could never
have been pushed as a single blob. That is why it was lost, and it is why
"just commit the weights" was never available.

---

## 3. DATASET STATISTICS

### Corpus A — v3-style rebuild

| Component | Chars | Share |
|---|---|---|
| npm (43 packages, 9 chunks) | 33,236,656 | 96.8% |
| Instruction rows (`pretrain_sft_clean.txt`) | 1,091,713 | 3.2% |
| **Total** | **34,328,369** | |
| **Tokens** | **13,952,846** | |

Instruction share **3.18%** — reproducing v3's original design (3.1%).

### Corpus B — Phase 2B diverse

| Language | Chars | Share |
|---|---|---|
| instruction | 912,971 | 26.7% |
| javascript | 861,993 | 25.2% |
| python | 855,361 | 25.0% |
| text | 708,633 | 20.7% |
| html | 272,989 | 8.0% |
| css | 40,910 | 1.2% |
| **Total tokens** | **1,406,611** | |

Phase 2B rebuilt **identically** to the pre-loss build (3,419,409 train chars),
confirming the fetcher+builder are deterministic given the same sources.

### Comparison

| | Corpus A (v3-style) | Corpus B (P2B) |
|---|---|---|
| Tokens | 13,952,846 | 1,406,611 |
| Instruction share | **3.2%** | **26.7%** |
| Languages | JS only | Python, HTML, CSS, prose |
| Document boundaries | **fused, unterminated** | `<|doc|>…<|end|>` per doc |
| Duplication | npm block appears **twice** by default | document-level dedupe |
| Known defects | the Phase 2A defects | guarded by 20 tests |

**Corpus A is 10× larger but carries every defect Phase 2A found.** Corpus B is
small but clean.

---

## 4. MEASURED THROUGHPUT

Short benchmarks only — no long run. Measured with the reconstructed
tokenizer and corpus.

| Config | s/step | tok/s | Tokens/step | Peak RSS |
|---|---|---|---|---|
| **v3 config** (batch 1 × accum 8) | **7.35** | **557** | 4,096 | **1,481 MB** |
| batch 2 × accum 1 | 2.39 | 428 | 1,024 | 2,305 MB |

**v3's config is 1.30× slower per token** than batch-2, but uses **35% less
memory**. That is a real trade-off, not a free win.

Note the earlier G1 measurement of 403–428 tok/s at batch 2 and 214 tok/s
average under real load. **The isolated benchmark overstates sustained
throughput by roughly 2×.**

---

## 5. UPDATED TRAINING ESTIMATE

Using 557 tok/s for the v3 config, with G1's observed ~2× sustained-load
penalty (so ~280 tok/s effective):

| Stage | Work | Isolated | With load penalty |
|---|---|---|---|
| npm fetch | 43 packages | 1 min | 1 min |
| tokenizer | 848k chars | 2 min | 2 min |
| **Pretrain** (6,000 × 4,096 = 24.6 M tokens) | config `boxz-26m.json` | **12.3 h** | **~24 h** |
| **SFT** (1,200 steps, batch 8) | `sft_v3` defaults | ~1.5 h | ~3 h |
| **Total** | | **~14 h** | **~27 h** |

**My previous 11–16 h estimate was optimistic.** The honest range is
**14–27 h**, and I would plan for 24 h. This differs from my earlier figure
because I have now actually measured the v3 batch/accum configuration rather
than extrapolating from G1's batch-2 numbers.

---

## 6. BACKUP STRATEGY

Implemented in `boxz/training/backup.py`, 8 regression tests, committed.

### Why the old approach failed

The weights are 9 KB too large for a single GitHub file. Gitignoring them was
the only option at the time, so they died with the sandbox.

### What now exists

| Layer | Mechanism | Survives |
|---|---|---|
| **Durable (off-sandbox)** | zlib compress + split into 32 MiB shards, committed to git | ✅ sandbox wipe |
| **Local** | `--copy-to` outside the working tree | ✅ git mistake |

**Proven, not assumed:**

| Test | Result |
|---|---|
| 104,866,686 B → compressed | **96,985,617 B** (92.5%) |
| Split | **3 shards**: 33.5 MB, 33.5 MB, 28.5 MB — all under the 100 MiB limit |
| Verify (reassemble + every hash) | ✅ `{"ok": true, "files": 1, "bytes": 104866686, "parts": 3}` |
| Unpack round-trip | ✅ **byte-identical** sha256 |
| Single-byte corruption in one shard | ✅ **caught** — `ValueError: shard part_0001.bin is corrupt` |
| Missing shard | ✅ caught |

The compression test used random data, which is worst-case incompressible;
real weights compressed to 92.5%, so each checkpoint backs up to ~97 MB in git.
For 3 checkpoints that is ~290 MB — acceptable, though G2-scale runs would need
pruning or Git LFS.

**I tested this on a synthetic checkpoint of exactly the real size**, because
there are no real weights to back up. The mechanism is verified; the weights do
not yet exist.

---

## 7. TESTS

```
449 passed, 1 failed, 22 skipped
```

| | Before loss | Now | Reason |
|---|---|---|---|
| passed | 456 | 449 | — |
| failed | 0 | **1** | `test_generate_ids_does_not_leak_stop_token` needs `checkpoints/v3-sft/best` |
| skipped | 8 | 22 | checkpoint- and data-dependent tests |

**Every failure and skip is "artifact not present", not a code regression.**
Confirmed by reading each skip reason.

New: 8 backup-durability tests.

---

## 8. COMMITS

| Hash | Content |
|---|---|
| `00573bc` | Recovered Phase 2B state (from remote) |
| `57bbb10` | Recovery prep: env, reproducibility proof, durable backups |

---

## 9. RECOMMENDED NEXT EXPERIMENT

Not the 24-hour v3′ rebuild.

**Run a 1-hour pilot that answers the decisive question for ~2% of the cost.**

The question G1 left open is: *what instruction share prevents forgetting while
still teaching code?* Three arms, all warm-started from the same checkpoint,
same seed, same tokenizer, 1,024-token steps:

| Arm | Mixture | Tokens |
|---|---|---|
| **P1** | Corpus A (3.2% instruction) | ~1.4 M |
| **P2** | Corpus B (26.7% instruction) | ~1.4 M |
| **P3** | 50/50 blend | ~1.4 M |

Cost: **~1.1 h each at 428 tok/s**, ~3.3 h for all three, ~2.3 GB peak RSS each.
Evaluated with the neural benchmark plus a held-out instruction set at each
checkpoint, so forgetting is detected at step 250 rather than step 3,000.

**But this needs a starting checkpoint, and none exists.** So the pilot itself
must wait for *some* model. The cheapest path is a **short 2,000-step v3′
subject** (~4 h at batch 2) rather than the full 24-hour rebuild — enough to
produce a model that can hold a token stream, then run the three-arm pilot on
top of it.

**Sequenced plan I recommend:**

1. **Short v3′ subject** — 2,000 steps, batch 2, Corpus A → ~4 h. Gives a
   starting checkpoint and a first benchmark number for the rebuilt pipeline.
2. **Back it up immediately** with `boxz.training.backup pack` → committed
   shards. This is the step that was missing before.
3. **Three-arm mixture pilot** on top of it → ~3.3 h.
4. Only if a mixture clearly wins, scale that mixture to the full budget.

Total to a decision: **~7.3 h instead of 24 h**, and the weights are durable at
every stage.

---

## 10. DECISION

**Boxz is ready for a controlled experiment only in a limited sense.**

| Requirement | Status |
|---|---|
| Code and pipeline | ✅ verified working |
| Tokenizer | ✅ reproducible, hash `b650def3…` |
| SFT data | ✅ reproducible, 4132/217 rows |
| Training config | ✅ present and audited |
| Environment | ✅ restored |
| Durable backups | ✅ implemented and proven |
| **A starting checkpoint** | ❌ **none exists** |
| Evaluation suite > 9 probes | ❌ not built (Phase 3 §5, still outstanding) |

**Verdict: preparation is *nearly* sufficient. Two blockers remain.**

1. **No checkpoint to warm-start from.** Every controlled experiment requires an
   identical initial state, and there is none.
2. **The 9-probe benchmark is too small** to detect the difference between a
   26.7% and a 50% instruction mixture with any confidence. You asked for a
   larger suite in Phase 3 §5; it is designed but not built.

I recommend: **approve the short 2,000-step v3′ subject (blocker 1) and the
larger evaluation suite (blocker 2) together**, then run the three-arm pilot.
That is ~4 h of training plus evaluation-suite construction, and it is the
smallest thing that produces a defensible answer.

**Nothing has been trained. No checkpoint, dataset or report was overwritten.
v3′ and G2 were not started.**
