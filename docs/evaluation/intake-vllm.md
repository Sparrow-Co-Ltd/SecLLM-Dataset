# Intake evaluation: vllm

This record uses the 7-area scoring of the intake template, as set out in [POLICY.md](POLICY.md).
It was written on 2026-12-16 for a component already in use (retroactive intake): the GRPO training
code that produced the current model is being prepared for publication under `train/grpo/`, and
this record is a proposal for the reviewers. Facts were checked on 2026-12-16 against PyPI, the
GitHub API, the GitHub advisory database, and api.scorecard.dev.

## Basic information

- **Candidate / version / commit:** [vllm-project/vllm](https://github.com/vllm-project/vllm)
  `0.27.1`; tag `v0.27.1` resolves to commit `6e448d0ea9bf3d88d898b65449ca6dc2aec170ac`; released
  2026-08-11; pinned with hashes in `train/grpo/envs/qwen35/uv.lock`. Latest release on 2026-12-16:
  0.35.0.
- **Use:** the rollout server of GRPO training and the server of checkpoint evaluation. It runs as
  a separate process (`python -m vllm.entrypoints.openai.api_server`) from the same environment;
  no module under `train/grpo/` imports it. The code talks to it over HTTP: chat completions that
  return exact token IDs and log-probabilities for every rollout (`chat/chat_model.py`,
  `chat/chat_http.py`), and weight sync before every generation, which loads the current LoRA
  adapter through `load_lora_adapter` and checks with a short completions probe that the server
  applies it (`training/adapter_sync.py`).
- **Transitive licenses outside the Allowed class:** vllm has 195 transitive packages, 115 of them
  only through vllm.
  - Through torch and transformers: the ones named in [intake-torch.md](intake-torch.md) (the CUDA
    13 set in its 2026-12-16 history row) and [intake-transformers.md](intake-transformers.md).
  - Allowed with stronger notice: `certifi` (MPL-2.0) and `tqdm` (MPL-2.0 AND MIT).
  - Conditional, LGPL: `pycountry` 26.2.16 (LGPL-2.1-only), through `mistral-common[image]` and
    `pydantic-extra-types[pycountry]`.
  - Conditional, NVIDIA proprietary (in addition to the torch set): `nvidia-cuda-cccl`,
    `nvidia-cuda-crt`, `nvidia-cuda-nvcc`, `nvidia-cuda-nvdisasm`, and `nvidia-nvvm`
    (`LicenseRef-NVIDIA-Proprietary`); `cuda-python` 13.3.1 (NVIDIA Software License for CUDA
    Python); `nvidia-cutlass-dsl` 4.6.0 and its four `nvidia-cutlass-dsl-libs-*` packages (NVIDIA
    Software License Agreement for the CUTLASS DSLs, a separate agreement from the CUDA wheels).
  - In no class of section 2, so "Legal review first": `cffi` 2.1.1 (MIT-0, through `pyzmq`);
    `email-validator` 2.3.0 (Unlicense, through `fastapi[standard]`; the Unlicense is on the data
    allowlist but not on the software list); `pyelftools` 0.33 (public-domain dedication, with a
    bundled copy of `construct` under MIT, through `humming-kernels[cu13]`); `supervisor` 4.3.0
    (Repoze-style BSD-derived license that also requires notices in modified files, through
    `model-hosting-container-standards`); `llvmlite` 0.47.0 (BSD-2-Clause AND Apache-2.0 WITH
    LLVM-exception, through `numba`); `nvtx` 0.2.15 (Apache-2.0 WITH LLVM-exception).
  - Checked and Allowed although the metadata has no license field: `humming-kernels` 0.1.10,
    `quack-kernels` 0.6.1, and `openai-harmony` 0.0.8 each ship an Apache-2.0 license file;
    `torchcodec` 0.16.0 ships a BSD-3-Clause license file, plus third-party notices that include
    the NVIDIA CUDA EULA for libnvjpeg.
  - Native libraries bundled in wheels whose own license is Allowed: `opencv-python-headless`
    5.0.0.93 (Apache-2.0) ships FFmpeg (LGPL-2.1), libgfortran (GPL-3.0-or-later WITH
    GCC-exception-3.1), and OpenSSL 1.1.1k; `pynvvideocodec` 2.0.4 (MIT) includes portions of
    FFmpeg under LGPL-3.0. Section 2 classifies a package by its declared license, so these are
    named for the reviewers but not classified here.
- **Distribution:** installed by the user with `uv sync` from PyPI; nothing is copied into this
  repository or a release.
- **Prepared by:** the Maintainers (see [MAINTAINERS.md](../../MAINTAINERS.md)).

## Candidates compared

| Candidate | Summary | Outcome |
|---|---|---|
| **vLLM** | OpenAI-compatible server with LoRA hot-loading, exact token log-probabilities, and Qwen3.5 support | Selected |
| SGLang | Apache-2.0; comparable serving engine | Not selected at the time; the nearest replacement |
| Generation inside the trainer (`transformers.generate`) | No server and no extra package | Not selected: far slower for 32 groups of multi-turn agent rollouts per step |
| TRL's built-in vLLM integration (`use_vllm=True`) | Same engine, driven by TRL | Not selected: rollouts go through an agent harness that calls an OpenAI-compatible chat endpoint with tool calls |

## Fatal conditions

- [x] Official source and version identified (tag, SHA, and lock hashes above).
- [x] License identified: Apache-2.0 (allowed). The transitive licenses above that are in no class
      still need the reviewers' decision (see Decision).
- [x] No condition forbids commercial use of vllm. The NVIDIA wheels are used unmodified under the
      vendor's terms and are not redistributed; their license texts were not reviewed clause by
      clause for this record.
- [x] No unresolvable critical security risk: every advisory below is fixed by an upgrade, and the
      reference rollout server is reachable only from the training host and accepts no media
      input. This holds only under conditions 1 to 3 below.
- [x] Meets the functional need (rollouts with exact token metadata and per-step LoRA swaps).
- [x] No code of unknown origin: published by the vLLM project.

## Scores

| Area | Max | Score | Facts and evidence | Judgment |
|---|---:|---:|---|---|
| License and rights | 20 | 12 | Apache-2.0. Transitive: NVIDIA proprietary wheels and LGPL `pycountry` (Conditional); 6 packages whose licenses are in no class; FFmpeg bundled in two wheels | Conditional; legal review items open |
| Security and supply chain | 20 | 6 | Lock hashes. PyPI lists 38 distinct advisories for 0.27.1 (53 entries with PYSEC and GHSA duplicates), all fixed in 0.28.0 to 0.32.0. The worst in the GitHub advisory database are High, CVSS 3.1 8.1: GHSA-h3rc-6mm3-gc2m (request-controlled `mm_processor_kwargs.code_revision` leads to remote code execution, fixed in 0.31.0) and GHSA-h3rc-j82p-2c3h (EPS image input reaches Ghostscript, fixed in 0.32.0); a duplicate of the first, GHSA-f623-hjm8-5wg5, is rated Critical (CVSS 4.0 9.2). Most need media input, KV-transfer connectors, or pooling endpoints. Transitive on PyPI: pillow 12.3.0 (42 advisories, fixed in 13.0.0), pyjwt 2.13.0 (15; GHSA-gvp8-978c-rx2q has no fixed version), aiohttp 3.14.3, mcp 2.1.1, dnspython 2.8.0, opentelemetry-api 1.44.0, multidict, filelock, urllib3, setuptools, certifi; `opencv-python-headless` bundles OpenSSL 1.1.1k, which reached end of life in 2023. `SECURITY.md` in the repository; no Scorecard result published | Open advisories; mitigated by configuration only |
| Function and performance | 15 | 14 | Served every rollout and LoRA swap of the 325-step GRPO run behind the current model, and the checkpoint evaluations | Fits |
| Maintainability | 15 | 10 | Pushed 2026-12-16; 33 releases in the last 12 months; 0.27.1 is 8 minor versions behind 0.35.0; 0.x minor versions change flags and APIs | Active upstream, old pin |
| Architecture and operations | 10 | 5 | 195 transitive packages; a second GPU process; this model needs `--language-model-only` and no speculative decoding (the merged MTP head is untrained) | Heavy |
| Community and governance | 10 | 10 | 98,931 stars; 4,434 contributors; `vllm-project` organization | Strong |
| Sustainability and replaceability | 10 | 6 | The chat API is OpenAI-compatible, but LoRA load and unload and the token metadata the trainer checks are vLLM-specific; SGLang is the nearest replacement | Replaceable with effort |
| **Total** | 100 | **63** | | |

## Decision

- **Decision:** Proposed — pending review: postpone. 63/100 is below the 70 points of the decision
  rule. The license area (12/20) meets the license minimum.
- **Proposed version and scope:** none yet. The version in use is `0.27.1`, in the
  `train/grpo/envs/qwen35/` environment only.
- **Conditions for a later approval:** (1) Run the rollout and evaluation servers on `127.0.0.1`
  only and never expose the port: the reference server has no API key, and runtime LoRA updating
  (`VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`) lets any client that reaches it load an adapter from a
  server-side path. (2) Serve with `--language-model-only`, and without KV-transfer connectors,
  `--mm-processor-cache-type shm`, or `--trust-request-chat-template`. (3) Serve only the official
  base model or models you produced, without `--trust-remote-code`. (4) Upgrade to 0.32.0 or
  later, which fixes every advisory listed on 2026-12-16, regenerate the lock with fixed
  transitive versions, and re-run the `train/grpo/` tests and a short GRPO run; the published run
  used 0.27.1, and the code records that version in its runtime manifest. Under
  [POLICY.md](POLICY.md#4-vulnerability-response-targets) the target for High is 1 week from
  triage; until the upgrade, conditions 1 to 3 are the recorded mitigation. (5) The reviewers
  classify the 6 licenses in no class (`cffi`, `email-validator`, `pyelftools`, `supervisor`, and
  the LLVM exception in `llvmlite` and `nvtx`) and decide whether bundled FFmpeg and GCC runtime
  libraries need entries of their own. (6) `pycountry` stays unmodified (LGPL condition), and the
  NVIDIA wheels are never committed or attached to a release.
- **Fallback:** SGLang behind the same OpenAI-compatible chat API, with a new adapter-sync client.
- **Re-evaluation:** after condition 4 or 5 is met, or earlier on any trigger in
  [POLICY.md](POLICY.md#3-re-evaluation).

## Evaluation history

| Date | Result |
|---|---|
| 2026-12-16 | First intake record (proposed, pending review): postpone, 63/100 |
