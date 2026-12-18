# Intake evaluation: flash-linear-attention and fla-core

This record uses the 7-area scoring of the intake template, as set out in [POLICY.md](POLICY.md).
It was written on 2026-12-16 for a component already in use (retroactive intake): the GRPO training
code that produced the current model is being prepared for publication under `train/grpo/`, and
this record is a proposal for the reviewers. Facts were checked on 2026-12-16 against PyPI, the
GitHub API, and api.scorecard.dev.

## Basic information

- **Candidate / version / commit:**
  [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (PyPI
  `flash-linear-attention`) `0.5.2`; tag `v0.5.2` resolves to commit
  `9c8e42e762fce087c27b673af4922795d9edb85e`; released 2026-07-27; pinned with hashes in
  `train/grpo/envs/qwen35/uv.lock`. Latest release on 2026-12-16: 0.6.1.
- **Companion component:** `fla-core` `0.5.2`, the kernel package built from the same repository
  and tag, which `flash-linear-attention` pins exactly. It is pinned in the same lock file and
  covered by this record. `fla-core` declares torch and triton only under extras; the environment
  gets them from its own torch pin.
- **Use:** Triton kernels for the gated delta-rule (linear-attention) layers of Qwen3.5. The code
  does not import it: `transformers` 5.15.0 resolves
  `fla.ops.gated_delta_rule.chunk_gated_delta_rule` when the package is installed, which is the
  path of full-sequence forward and backward passes in training, and uses a pure-torch
  implementation otherwise. The GRPO run manifest records whether
  the package was available (`flash_linear_attention_available` in `training/live_run.py`). The
  vLLM server does not need this package.
- **Transitive licenses outside the Allowed class:** the ones named in
  [intake-transformers.md](intake-transformers.md): `tqdm` (MPL-2.0 AND MIT) and `certifi`
  (MPL-2.0), both Allowed with stronger notice. flash-linear-attention adds none (`fla-core` and
  `einops` are MIT).
- **Distribution:** installed by the user with `uv sync` from PyPI; nothing is copied into this
  repository or a release.
- **Prepared by:** the Maintainers (see [MAINTAINERS.md](../../MAINTAINERS.md)).

## Candidates compared

| Candidate | Summary | Outcome |
|---|---|---|
| **flash-linear-attention** | Reference Triton kernels for gated DeltaNet; the package transformers looks for | Selected |
| Pure-torch path in transformers | No extra package | Not selected: slower for the long rollout sequences of GRPO |
| Kernels from the Hugging Face Hub (`kernels` package) | Same kernels, downloaded at run time | Not selected: code fetched at run time instead of pinned with hashes |

## Fatal conditions

- [x] Official source and version identified (tag, SHA, and lock hashes above).
- [x] License identified: MIT for both packages (allowed). PyPI carries the license text in the
      `License` field and no SPDX expression; the repository license is MIT.
- [x] No condition forbids commercial use.
- [x] No unresolvable critical security risk: PyPI lists no advisory for 0.5.2; the kernels read
      only tensors produced by the training process.
- [x] Meets the functional need (fast gated delta-rule forward and backward in the trainer).
- [x] No code of unknown origin: published by the fla-org organization.

## Scores

| Area | Max | Score | Facts and evidence | Judgment |
|---|---:|---:|---|---|
| License and rights | 20 | 20 | MIT (2 packages) | Allowed list |
| Security and supply chain | 20 | 11 | Lock hashes; no advisory for 0.5.2 on PyPI; GitHub reports no security policy; no Scorecard result published; Triton kernels compile at first use | Acceptable |
| Function and performance | 15 | 13 | Used by transformers for the linear-attention layers of the policy in the GRPO run | Fits |
| Maintainability | 15 | 11 | Pushed 2026-12-16; 7 releases in the last 12 months; 0.5.2 is one 0.x minor version behind 0.6.1 | Active, pre-1.0 |
| Architecture and operations | 10 | 8 | 2 packages pinned together; transformers picks the kernel at import time | Simple |
| Community and governance | 10 | 7 | 6,146 stars; 229 contributors; most commits from three maintainers | Adequate |
| Sustainability and replaceability | 10 | 8 | Removing it falls back to the pure-torch path at a speed cost | Replaceable |
| **Total** | 100 | **78** | | |

## Decision

- **Decision:** Proposed — pending review: approve.
- **Proposed version and scope:** `flash-linear-attention` and `fla-core` `0.5.2`, in the
  `train/grpo/envs/qwen35/` environment only.
- **Conditions:** keep the lock hashes; upgrade both packages together, and check after an
  upgrade of either them or transformers that the run manifest still reports
  `flash_linear_attention_available: true`; 0.x minor versions are treated as major versions for
  re-evaluation.
- **Fallback:** uninstall it; transformers uses the pure-torch path.
- **Re-evaluation:** 2027-03-28, or earlier on any trigger in
  [POLICY.md](POLICY.md#3-re-evaluation), in particular a new major version or a security advisory.

## Evaluation history

| Date | Result |
|---|---|
| 2026-12-16 | First intake record (proposed, pending review): approve, 78/100 |
