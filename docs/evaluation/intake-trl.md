# Intake evaluation: trl

This record uses the 7-area scoring of the intake template, as set out in [POLICY.md](POLICY.md).
It was written on 2026-12-16 for a component already in use (retroactive intake): the GRPO training
code that produced the current model is being prepared for publication under `train/grpo/`, and
this record is a proposal for the reviewers. Facts were checked on 2026-12-16 against PyPI, the
GitHub API, the GitHub advisory database, and api.scorecard.dev.

## Basic information

- **Candidate / version / commit:** [huggingface/trl](https://github.com/huggingface/trl) `1.12.0`;
  tag `v1.12.0` resolves to commit `59c4a8e104413fa9f4ca1a54eaf2ff93c0f299be`; released 2026-08-26;
  pinned with hashes in `train/grpo/envs/qwen35/uv.lock`. Latest release on 2026-12-16: 1.20.0.
- **Use:** `GRPOConfig` and `GRPOTrainer` in `train/grpo/` (`training/trl_config.py`,
  `training/trl_session.py`): the GRPO trainer of the current model. Rollouts come from the
  separate vLLM server ([intake-vllm.md](intake-vllm.md)), so TRL runs with `use_vllm=False`. The
  code also imports two internal helpers, `trl.trainer.utils.split_tensor_dict` and
  `trl.models.utils._ForwardRedirection`.
- **Transitive licenses outside the Allowed class:** the ones named in
  [intake-torch.md](intake-torch.md) (the CUDA 13 set in its 2026-12-16 history row, through
  accelerate), [intake-transformers.md](intake-transformers.md), and
  [intake-datasets.md](intake-datasets.md): `tqdm` (MPL-2.0 AND MIT) and `certifi` (MPL-2.0), both
  Allowed with stronger notice. trl adds none: each of its 74 transitive packages is already in
  the closure of torch, transformers, datasets, or accelerate.
- **Distribution:** installed by the user with `uv sync` from PyPI; nothing is copied into this
  repository or a release.
- **Prepared by:** the Maintainers (see [MAINTAINERS.md](../../MAINTAINERS.md)).

## Candidates compared

| Candidate | Summary | Outcome |
|---|---|---|
| **trl** | `GRPOTrainer` on top of `transformers.Trainer`; the same `Trainer`, PEFT, and Liger integration as the SFT code | Selected |
| OpenRLHF | Apache-2.0; Ray-based RL framework | Not selected: a second training stack and a Ray cluster for a 2-GPU job |
| verl | Apache-2.0; RL framework with its own rollout workers | Not selected: its own model and rollout abstractions would replace the agent rollout path |
| Hand-written GRPO loop on `Trainer` | No extra package | Not selected: group advantages, KL, and clipping to write and test by hand |

## Fatal conditions

- [x] Official source and version identified (tag, SHA, and lock hashes above).
- [x] License identified: Apache-2.0 (allowed).
- [x] No condition forbids commercial use.
- [x] No unresolvable critical security risk: PyPI lists no advisory for 1.12.0. The transitive
      advisories below are fixed by lock updates, except the accelerate one, which already has a
      recorded mitigation in [intake-accelerate.md](intake-accelerate.md).
- [x] Meets the functional need (GRPO with a LoRA policy and an adapter-disabled reference).
- [x] No code of unknown origin: published by Hugging Face.

## Scores

| Area | Max | Score | Facts and evidence | Judgment |
|---|---:|---:|---|---|
| License and rights | 20 | 20 | Apache-2.0 | Allowed list |
| Security and supply chain | 20 | 12 | Lock hashes; no advisory for 1.12.0 on PyPI; `SECURITY.md` in the repository; no Scorecard result published. Transitive advisories on PyPI: accelerate 1.14.0 (GHSA-4j2p-28q2-5m79, no fixed version), aiohttp 3.14.3 (fixed in 3.14.4), multidict 6.7.1 (6.9.1), filelock 3.32.5 (4.3.0), urllib3 2.7.0 (2.8.0), setuptools 80.10.2 (84.1.0), certifi 2026.7.22 (2026.10.18) | Acceptable after a lock update |
| Function and performance | 15 | 15 | Trained the GRPO policy of the current model (325-step run, checkpoint 300) | Fits |
| Maintainability | 15 | 11 | Pushed 2026-12-16; 37 releases in the last 12 months; 1.12.0 is 8 minor versions behind 1.20.0; two internal imports can break on upgrade | Fast-moving upstream, old pin |
| Architecture and operations | 10 | 7 | 74 transitive packages; the session subclasses the trainer and depends on its loss and batching internals | Coupled to internals |
| Community and governance | 10 | 9 | 20,028 stars; company-backed | Good |
| Sustainability and replaceability | 10 | 7 | GRPO can be reimplemented on `Trainer`; the KL and loss diagnostics are written against TRL's tensors | Replaceable with effort |
| **Total** | 100 | **81** | | |

## Decision

- **Decision:** Proposed — pending review: approve with conditions.
- **Proposed version and scope:** `1.12.0`, in the `train/grpo/envs/qwen35/` environment only.
- **Conditions:** (1) Keep the lock hashes. (2) Regenerate the public lock so that the transitive
  packages above are at their fixed versions, as was done for `train/uv.lock` in
  [#22](https://github.com/Sparrow-Co-Ltd/SecLLM-Dataset/pull/22) to
  [#32](https://github.com/Sparrow-Co-Ltd/SecLLM-Dataset/pull/32).
  (3) Load only the official base model, the merged SFT model, and checkpoints you trained
  yourself (the accelerate mitigation). (4) After any trl upgrade, run the `train/grpo/` tests
  and the CPU dry run of the session, because the code imports two internal helpers.
- **Fallback:** a hand-written GRPO loop on `transformers.Trainer`.
- **Re-evaluation:** 2027-03-28, or earlier on any trigger in
  [POLICY.md](POLICY.md#3-re-evaluation), in particular a new major version or a security advisory.

## Evaluation history

| Date | Result |
|---|---|
| 2026-12-16 | First intake record (proposed, pending review): approve with conditions, 81/100 |
