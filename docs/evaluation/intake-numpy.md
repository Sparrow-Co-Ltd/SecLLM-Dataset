# Intake evaluation: numpy

This record uses the 7-area scoring of the intake template, as set out in [POLICY.md](POLICY.md).
It was written on 2026-12-16 for a component already in use (retroactive intake): the GRPO training
code that produced the current model is being prepared for publication under `train/grpo/`, and
this record is a proposal for the reviewers. Facts were checked on 2026-12-16 against PyPI, the
GitHub API, and api.scorecard.dev.

## Basic information

- **Candidate / version / commit:** [numpy/numpy](https://github.com/numpy/numpy), two pins:
  - `2.3.5` in the GRPO runtime, set by `override-dependencies` in
    `train/grpo/envs/qwen35/pyproject.toml` and pinned with hashes in
    `train/grpo/envs/qwen35/uv.lock`; tag `v2.3.5` resolves to commit
    `c3d60fc8393f3ca3306b8ce8b6453d43737e3d90`; released 2025-11-16. The reference GRPO run used
    this version.
  - `2.4.3` as declared in `train/grpo/pyproject.toml` and pinned with hashes in
    `train/grpo/uv.lock` (the package environment for tests and type checks); tag `v2.4.3`
    resolves to commit `8bcb2e72e67c343e55165e6064fe6a9dc011e954`; released 2026-03-09.
  - Latest release on 2026-12-16: 2.5.5.
- **Use:** no module under `train/grpo/` imports numpy. transformers, peft, and vllm depend on it
  directly, and trl (through accelerate and datasets) and flash-linear-attention (through
  transformers) indirectly, so the environments need it; the direct pin fixes its version. The
  override to 2.3.5 exists because `mistral-common`, which vllm needs, requires `numpy<2.4` on
  Python 3.12, while the package pin asks for 2.4.3.
- **Transitive licenses outside the Allowed class:** none; numpy has no dependencies. The Linux
  wheels of both versions bundle native libraries, listed in the wheel's own license file:
  OpenBLAS (BSD-3-Clause), LAPACK (BSD-3-Clause-Open-MPI), the GCC runtime library libgfortran
  (GPL-3.0-or-later WITH GCC-exception-3.1), and libquadmath (LGPL-2.1-or-later). The numpy 2.5.2
  wheels locked in `train/uv.lock` through transformers bundle the same libraries.
- **Distribution:** installed by the user with `uv sync` from PyPI; nothing is copied into this
  repository or a release.
- **Prepared by:** the Maintainers (see [MAINTAINERS.md](../../MAINTAINERS.md)).

## Candidates compared

| Candidate | Summary | Outcome |
|---|---|---|
| **numpy, pinned directly** | One version fixed for the whole GRPO stack | Selected |
| numpy as a transitive dependency only | No direct pin; the resolver picks a version every dependency accepts | Workable once the package pin no longer conflicts with the runtime (see Conditions) |
| No numpy | Not possible | transformers, trl, peft, and vllm require it |

## Fatal conditions

- [x] Official source and version identified (tags, SHAs, and lock hashes above).
- [x] License identified: BSD-3-Clause (allowed). 2.4.3 declares `BSD-3-Clause AND 0BSD AND MIT AND
      Zlib AND CC0-1.0`, all in the Allowed class; 2.3.5 carries the license text and the BSD
      classifier. The bundled GCC runtime libraries are named above for the reviewers.
- [x] No condition forbids commercial use.
- [x] No unresolvable critical security risk: PyPI lists no advisory for 2.3.5 or 2.4.3.
- [x] Meets the functional need: required by the training and serving stack, although the GRPO code
      does not call it directly.
- [x] No code of unknown origin: published by the NumPy project (NumFOCUS).

## Scores

| Area | Max | Score | Facts and evidence | Judgment |
|---|---:|---:|---|---|
| License and rights | 20 | 18 | BSD-3-Clause; the wheels bundle libgfortran (GPL-3.0-or-later WITH GCC-exception-3.1) and libquadmath (LGPL-2.1-or-later) | Allowed; bundled runtime libraries to note |
| Security and supply chain | 20 | 17 | Lock hashes; no advisory for 2.3.5 or 2.4.3 on PyPI; OpenSSF Scorecard 8.8 (2026-12-16); security policy in the organization's `.github` repository | Good |
| Function and performance | 15 | 11 | Not called by the GRPO code; needed by its dependencies | Needed by the stack |
| Maintainability | 15 | 13 | Pushed 2026-12-16; 12 releases in the last 12 months; 2.3.5 is two minor versions behind 2.5.5 | Active |
| Architecture and operations | 10 | 7 | No dependencies; two versions across the two GRPO environments and an override to reconcile them | Version split |
| Community and governance | 10 | 10 | 33,672 stars; 2,221 contributors; NumFOCUS-sponsored project | Strong |
| Sustainability and replaceability | 10 | 9 | De facto standard; no replacement needed | Low risk |
| **Total** | 100 | **85** | | |

## Decision

- **Decision:** Proposed — pending review: approve with conditions.
- **Proposed version and scope:** `2.3.5` in `train/grpo/envs/qwen35/` and `2.4.3` in `train/grpo/`.
- **Conditions:** (1) Keep the lock hashes. (2) Before publication, make the two GRPO environments
  agree: either pin `numpy==2.3.5` in `train/grpo/pyproject.toml` and drop the override, or drop
  the direct pin and let the resolver choose. The reviewers decide which. (3) After any numpy
  change, run the `train/grpo/` tests in the runtime environment, because vllm's dependencies
  limit the numpy versions that work there.
- **Fallback:** none needed; numpy stays as a transitive dependency.
- **Re-evaluation:** 2027-03-28, or earlier on any trigger in
  [POLICY.md](POLICY.md#3-re-evaluation), in particular a new major version or a security advisory.

## Evaluation history

| Date | Result |
|---|---|
| 2026-12-16 | First intake record (proposed, pending review): approve with conditions, 85/100 |
