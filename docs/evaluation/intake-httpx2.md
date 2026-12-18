# Intake evaluation: httpx2

This record uses the 7-area scoring of the intake template, as set out in [POLICY.md](POLICY.md).
It was written on 2026-12-16 for a component already in use (retroactive intake): the GRPO training
code that produced the current model is being prepared for publication under `train/grpo/`, and
this record is a proposal for the reviewers. Facts were checked on 2026-12-16 against PyPI, the
GitHub API, and api.scorecard.dev.

## Basic information

- **Candidate / version / commit:** [pydantic/httpx2](https://github.com/pydantic/httpx2) `2.12.0`;
  tag `v2.12.0` resolves to commit `71ae23be5448f859c2b4e21d9972ddfa7b8d759d`; released
  2026-08-18; pinned with hashes in `train/grpo/uv.lock` and `train/grpo/envs/qwen35/uv.lock`.
  Latest release on 2026-12-16: 2.18.1.
- **What it is:** the continuation of `httpx` ([intake-httpx.md](intake-httpx.md)) under the
  stewardship of the Pydantic organization, published under a new name. The repository was
  created on 2026-05-11; its README says Pydantic took it on because `httpx` itself saw limited
  activity, to keep a maintained path with timely security updates. The GRPO code uses the same
  client classes it would use from `httpx` (`Client`, `HTTPTransport`, `Limits`, `Timeout`) under
  the module name `httpx2`. The PyPI author field still names the original `httpx`
  author, and the project links point to the Pydantic repository and documentation.
- **Companion components:** `httpcore2` `2.12.0`, the transport layer built from the same
  repository (`src/httpcore2`), pinned in both lock files. `httpx2-jsfetch` `1.0` (BSD-3-Clause),
  a transport for Emscripten and Pyodide by another author, appears in `train/grpo/uv.lock` only,
  under the marker `sys_platform == 'emscripten'`, and is never installed on Linux. Both are
  covered by this record.
- **Use:** HTTP client of the GRPO code for the local vLLM server: `chat/chat_http.py` posts each
  rollout request with bounded timeouts and retries, and `training/adapter_sync.py` lists models,
  loads and unloads LoRA adapters, and sends a short completions probe.
- **Transitive licenses outside the Allowed class:** none (`anyio`, `h11`, `httpcore2`, `idna`,
  `truststore`, and `typing-extensions` are MIT, BSD-3-Clause, or PSF-2.0). httpx2 verifies
  certificates with the system trust store through `truststore` and does not depend on `certifi`.
- **Distribution:** installed by the user with `uv sync` from PyPI; nothing is copied into this
  repository or a release.
- **Prepared by:** the Maintainers (see [MAINTAINERS.md](../../MAINTAINERS.md)).

## Candidates compared

| Candidate | Summary | Outcome |
|---|---|---|
| **httpx2** | The `httpx` client classes under a new module name; active releases; also required by `langsmith` in the same environment | Selected |
| httpx 0.28.1 | Approved for `train/judge/` ([intake-httpx.md](intake-httpx.md)) and already in the GRPO environments through the judge package and langchain-core | Not selected: no release since 2024-12-06 |
| openai SDK | Apache-2.0 | Not selected: does not cover the vLLM adapter endpoints, and is itself built on an HTTP client |
| `urllib.request` (standard library) | No dependency | Not selected: timeouts, pooling, and retries by hand |

## Fatal conditions

- [x] Official source and version identified (tag, SHA, and lock hashes above).
- [x] License identified: BSD-3-Clause (allowed), for `httpx2`, `httpcore2`, and `httpx2-jsfetch`.
- [x] No condition forbids commercial use.
- [x] No unresolvable critical security risk: PyPI lists no advisory for 2.12.0; the code talks
      only to the server address the user configures.
- [x] Meets the functional need.
- [x] No code of unknown origin: published from the Pydantic organization's repository.

## Scores

| Area | Max | Score | Facts and evidence | Judgment |
|---|---:|---:|---|---|
| License and rights | 20 | 20 | BSD-3-Clause (3 packages) | Allowed list |
| Security and supply chain | 20 | 13 | Lock hashes; no advisory for 2.12.0 on PyPI; private vulnerability reporting per the Pydantic organization's security policy; no Scorecard result published; a seven-month-old project name | Acceptable |
| Function and performance | 15 | 14 | Carried every rollout request and adapter sync of the GRPO run | Fits |
| Maintainability | 15 | 12 | Pushed 2026-12-14; 27 releases since a 0.0.0 placeholder on 2026-05-11; 2.12.0 is 6 minor versions behind 2.18.1 | Active |
| Architecture and operations | 10 | 8 | 6 small transitive packages; a second HTTP client next to `httpx` in the same environment | Simple |
| Community and governance | 10 | 8 | 1,732 stars; 310 contributors, the git history carried over from `httpx`; company-backed | Adequate |
| Sustainability and replaceability | 10 | 9 | `httpx` has the same classes; the standard library can replace it | Easy to replace |
| **Total** | 100 | **84** | | |

## Decision

- **Decision:** Proposed — pending review: approve.
- **Proposed version and scope:** `httpx2` and `httpcore2` `2.12.0`, in the `train/grpo/` and
  `train/grpo/envs/qwen35/` environments only.
- **Conditions:** keep the lock hashes; at each re-evaluation, check whether `train/judge/` should
  move from `httpx` to `httpx2` so that one client remains.
- **Fallback:** `httpx` 0.28.1 with the module name changed, or `urllib.request`.
- **Re-evaluation:** 2027-03-28, or earlier on any trigger in
  [POLICY.md](POLICY.md#3-re-evaluation), in particular a new major version or a security advisory.

## Evaluation history

| Date | Result |
|---|---|
| 2026-12-16 | First intake record (proposed, pending review): approve, 84/100 |
