# Intake evaluation: huggingface-hub

This record uses the 7-area scoring of the intake template, as set out in [POLICY.md](POLICY.md).
It was written on 2026-12-18 for a component already in use (retroactive intake): the merge scripts
that produced the current model's weights are being published under `train/sft/`, and this record
is a proposal for the reviewers. Facts were checked on 2026-12-18 against PyPI, the GitHub API, and
api.scorecard.dev.

## Basic information

- **Candidate / version / commit:**
  [huggingface/huggingface_hub](https://github.com/huggingface/huggingface_hub) `1.27.0`; tag
  `v1.27.0` resolves to commit `a7d85da5de06e8b85e94999e7cf985f6e0f9991b`; released 2026-08-07;
  pinned with hashes in `train/uv.lock`. It was already locked there as a dependency of
  transformers, peft, datasets, and accelerate; `merge_adapter.py` imports it directly, so it is now
  declared in `train/pyproject.toml` at the same version. Latest release on 2026-12-18: 2.8.0.
- **Use:** `try_to_load_from_cache` in `train/sft/merge_adapter.py` finds the cached snapshot of
  `Qwen/Qwen3.5-9B` when `--base` is not given; `verify_merge.py` reuses that function. Nothing is
  downloaded through it.
- **Transitive licenses outside the Allowed class:** `tqdm` (MPL-2.0 AND MIT), already named in
  [intake-transformers.md](intake-transformers.md). Its other dependencies (`click`, `filelock`,
  `fsspec`, `hf-xet`, `httpx`, `packaging`, `pyyaml`, `typing-extensions`) are in the Allowed class
  and were already locked through transformers.
- **Distribution:** installed by the user with `uv sync` from PyPI; nothing is copied into this
  repository or a release.
- **Prepared by:** the Maintainers (see [MAINTAINERS.md](../../MAINTAINERS.md)).

## Candidates compared

| Candidate | Summary | Outcome |
|---|---|---|
| **huggingface-hub** | The cache layout transformers itself uses; one lookup that does not touch the network | Selected |
| A required `--base` path | No dependency | Workable: every run would need the snapshot path |
| `transformers.utils.cached_file` | No new direct dependency | Not selected: a wrapper around the same lookup in huggingface-hub |

## Fatal conditions

- [x] Official source and version identified (tag, SHA, and lock hashes above).
- [x] License identified: Apache-2.0 (allowed).
- [x] No condition forbids commercial use.
- [x] No unresolvable critical security risk: PyPI lists no advisory for 1.27.0, and the repository
      publishes no security advisory. The merge scripts only read the local cache.
- [x] Meets the functional need (locate the base snapshot in the local cache).
- [x] No code of unknown origin: published by Hugging Face.

## Scores

| Area | Max | Score | Facts and evidence | Judgment |
|---|---:|---:|---|---|
| License and rights | 20 | 19 | Apache-2.0; brings `tqdm` (MPL-2.0 AND MIT), already named in the transformers record | Allowed; one transitive notice |
| Security and supply chain | 20 | 17 | Lock hashes; no advisory for 1.27.0 on PyPI and none in the repository; security policy (`SECURITY.md`); OpenSSF Scorecard 7.1 (2026-11-30) | Good |
| Function and performance | 15 | 13 | One function, a cache lookup | Fits |
| Maintainability | 15 | 12 | Pushed 2026-12-18; 65 releases on PyPI in the last 12 months; one major version behind 2.8.0 (2.0.0 released 2026-09-24), held below 2.0 by transformers 5.15.0 and datasets 5.0.1 (`huggingface-hub<2.0`) | Active; upgrade tied to transformers |
| Architecture and operations | 10 | 8 | Nine dependencies, all already locked through transformers; a network client of which only the cache lookup is used | Acceptable |
| Community and governance | 10 | 9 | 4,154 stars; 451 contributors; company-backed | Good |
| Sustainability and replaceability | 10 | 9 | Replaceable by a required `--base` path | Low risk |
| **Total** | 100 | **87** | | |

## Decision

- **Decision:** Proposed — pending review: approve.
- **Proposed version and scope:** `1.27.0`, in the `train/` environment only.
- **Conditions:** (1) Keep the lock hashes. (2) Use it for local cache lookups only; the merge
  scripts do not download. (3) Move to 2.x only together with transformers and datasets, whose
  pinned versions require `huggingface-hub<2.0`.
- **Fallback:** a required `--base` path; huggingface-hub stays as a transitive dependency of
  transformers.
- **Re-evaluation:** 2027-03-28, or earlier on any trigger in
  [POLICY.md](POLICY.md#3-re-evaluation), in particular a new major version or a security advisory.

## Evaluation history

| Date | Result |
|---|---|
| 2026-12-18 | First intake record (proposed, pending review): approve, 87/100 |
