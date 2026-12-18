# Intake evaluation: safetensors

This record uses the 7-area scoring of the intake template, as set out in [POLICY.md](POLICY.md).
It was written on 2026-12-18 for a component already in use (retroactive intake): the merge scripts
that produced the current model's weights are being published under `train/sft/`, and this record
is a proposal for the reviewers. Facts were checked on 2026-12-18 against PyPI, the GitHub API, and
api.scorecard.dev.

## Basic information

- **Candidate / version / commit:** [huggingface/safetensors](https://github.com/huggingface/safetensors)
  `0.8.0`; tag `v0.8.0` resolves to commit `a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6`; released
  2026-06-09; pinned with hashes in `train/uv.lock`. It was already locked there as a dependency of
  transformers, peft, and accelerate; the merge scripts import it directly, so it is now declared in
  `train/pyproject.toml` at the same version. Latest release on 2026-12-18: 0.8.0 (0.9.0 is at
  release candidate 0.9.0rc1).
- **Use:** `safe_open`, `load_file`, and `save_file` in `train/sft/merge_adapter.py`, which copies the
  base model's weight shards and rewrites only the LoRA target weights, and `load_file` in
  `train/sft/verify_merge.py`, which compares the merged shards with the base.
- **Transitive licenses outside the Allowed class:** none; safetensors has no Python dependencies.
- **Distribution:** installed by the user with `uv sync` from PyPI; nothing is copied into this
  repository or a release.
- **Prepared by:** the Maintainers (see [MAINTAINERS.md](../../MAINTAINERS.md)).

## Candidates compared

| Candidate | Summary | Outcome |
|---|---|---|
| **safetensors** | The format of the base checkpoint and of the adapters; reads and writes one shard at a time without building the model | Selected |
| PEFT `merge_and_unload` + transformers `save_pretrained` | No direct dependency | Not selected: loads the whole model and writes new shards from the loaded class, so the merge cannot keep every non-target weight and the shard layout of the base as they are |
| `torch.load` / `torch.save` checkpoints | No extra package | Not selected: the base and the adapters are safetensors files, and pickle files can run code when loaded |

## Fatal conditions

- [x] Official source and version identified (tag, SHA, and lock hashes above).
- [x] License identified: Apache-2.0 (allowed).
- [x] No condition forbids commercial use.
- [x] No unresolvable critical security risk: PyPI lists no advisory for 0.8.0, and the repository
      publishes no security advisory. The format holds tensors and a JSON header only, so loading a
      file runs no code.
- [x] Meets the functional need: the published model's shards were written with it, and running the
      published merge script again reproduces them byte for byte.
- [x] No code of unknown origin: published by Hugging Face.

## Scores

| Area | Max | Score | Facts and evidence | Judgment |
|---|---:|---:|---|---|
| License and rights | 20 | 20 | Apache-2.0; no Python dependencies | Allowed list |
| Security and supply chain | 20 | 16 | Lock hashes; no advisory for 0.8.0 on PyPI and none in the repository; security policy (`SECURITY.md`); no Scorecard result published; loading runs no code | Good |
| Function and performance | 15 | 14 | Wrote the shards of the published model | Fits |
| Maintainability | 15 | 14 | Pushed 2026-12-18; 0.8.0 is the latest release, 0.9.0 in release candidates | Active |
| Architecture and operations | 10 | 10 | Three functions in two scripts; no dependencies | Simple |
| Community and governance | 10 | 8 | 4,085 stars; 85 contributors; company-backed | Good |
| Sustainability and replaceability | 10 | 9 | The checkpoint format of the Hugging Face ecosystem; the format is documented and simple | Low risk |
| **Total** | 100 | **91** | | |

## Decision

- **Decision:** Proposed — pending review: approve.
- **Proposed version and scope:** `0.8.0`, in the `train/` environment only.
- **Conditions:** keep the lock hashes; keep the version equal to the one transformers and peft
  resolve, so the training and merge steps read and write the same format.
- **Fallback:** none needed; safetensors stays as a transitive dependency of transformers.
- **Re-evaluation:** 2027-03-28, or earlier on any trigger in
  [POLICY.md](POLICY.md#3-re-evaluation), in particular a new major version or a security advisory.

## Evaluation history

| Date | Result |
|---|---|
| 2026-12-18 | First intake record (proposed, pending review): approve, 91/100 |
