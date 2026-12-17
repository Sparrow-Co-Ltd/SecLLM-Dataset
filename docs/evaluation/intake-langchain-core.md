# Intake evaluation: langchain-core

This record uses the 7-area scoring of the intake template, as set out in [POLICY.md](POLICY.md).
It was written on 2026-12-16 for a component already in use (retroactive intake): the GRPO training
code that produced the current model is being prepared for publication under `train/grpo/`, and
this record is a proposal for the reviewers. Facts were checked on 2026-12-16 against PyPI, the
GitHub API, and api.scorecard.dev.

## Basic information

- **Candidate / version / commit:**
  [langchain-ai/langchain](https://github.com/langchain-ai/langchain) (PyPI `langchain-core`, in
  `libs/core` of the repository) `1.6.1`; tag `langchain-core==1.6.1`
  resolves to commit `4fe9d3062f4b68e2e472eb92decf369c93aebb46`; released 2026-08-27; pinned with
  hashes in `train/grpo/uv.lock` and `train/grpo/envs/qwen35/uv.lock`. Latest release on
  2026-12-16: 1.9.5.
- **Use:** the chat-model interface the agent harness calls through. `chat/chat_model.py`
  subclasses `BaseChatModel` to send every model call of a rollout to the local vLLM server and
  return the exact token metadata; `chat/chat_payload.py`, `harness/`, and `trajectory/` use its
  message, tool-call, and tool types (`AIMessage`, `ToolCall`, `BaseTool`,
  `convert_to_openai_tool`).
- **Transitive licenses outside the Allowed class:** `certifi` (MPL-2.0) and `orjson`
  (MPL-2.0 AND (Apache-2.0 OR MIT), through `langsmith`), both Allowed with stronger notice.
  `langsmith` (MIT) is the client of the LangSmith tracing service; it sends nothing unless
  tracing is switched on with `LANGSMITH_TRACING=true` or `LANGCHAIN_TRACING_V2=true`.
- **Distribution:** installed by the user with `uv sync` from PyPI; nothing is copied into this
  repository or a release.
- **Prepared by:** the Maintainers (see [MAINTAINERS.md](../../MAINTAINERS.md)).

## Candidates compared

| Candidate | Summary | Outcome |
|---|---|---|
| **langchain-core** | The message, tool, and chat-model types the agent harness is written against | Selected |
| A minimal in-house chat-model protocol | No extra package | Not selected: the harness would need its own adapter layer for every model call |
| OpenAI SDK types | Apache-2.0; request and response models only | Not selected: no chat-model abstraction the harness can call |

## Fatal conditions

- [x] Official source and version identified (tag, SHA, and lock hashes above).
- [x] License identified: MIT (allowed).
- [x] No condition forbids commercial use.
- [x] No unresolvable critical security risk: PyPI lists no advisory for 1.6.1. The transitive
      `orjson` advisories below have no fixed version yet; only `langsmith` imports `orjson`
      (`langchain_core` and the GRPO code do not), for trace serialization.
- [x] Meets the functional need (a chat model the harness can call, with tool calls).
- [x] No code of unknown origin: published by LangChain.

## Scores

| Area | Max | Score | Facts and evidence | Judgment |
|---|---:|---:|---|---|
| License and rights | 20 | 20 | MIT | Allowed list |
| Security and supply chain | 20 | 12 | Lock hashes; no advisory for 1.6.1 on PyPI; OpenSSF Scorecard 5.9 (2026-11-16); security policy in the organization's `.github` repository. Transitive on PyPI: orjson 3.12.0 (4 advisories, no fixed version listed; latest 3.13.0 is also affected), urllib3 2.7.0 (fixed in 2.8.0), certifi 2026.7.22 (2026.10.18). `langsmith` can send traces to an external service when switched on | Acceptable with the conditions |
| Function and performance | 15 | 14 | Carried every model call of the GRPO rollouts | Fits |
| Maintainability | 15 | 12 | Pushed 2026-12-16; 91 releases in the last 12 months; 1.6.1 is 3 minor versions behind 1.9.5 | Very fast release cadence |
| Architecture and operations | 10 | 7 | 32 transitive packages, among them `langsmith`, `requests`, `httpx`, and `httpx2`; the adapter subclasses `BaseChatModel` | Coupled to its base class |
| Community and governance | 10 | 9 | 150,852 stars; company-backed | Good |
| Sustainability and replaceability | 10 | 6 | Needed as long as the harness speaks LangChain types; replacing it means a new harness interface | Tied to the harness |
| **Total** | 100 | **80** | | |

## Decision

- **Decision:** Proposed — pending review: approve with conditions.
- **Proposed version and scope:** `1.6.1`, in the `train/grpo/` and `train/grpo/envs/qwen35/`
  environments only.
- **Conditions:** (1) Keep the lock hashes. (2) Keep LangSmith tracing off: when it is on, prompts,
  completions, and tool calls, which contain dataset source code, go to an external service.
  (3) Move `orjson` and `urllib3` to fixed versions in the lock once they exist (urllib3 2.8.0
  already does).
- **Fallback:** a minimal in-house chat-model protocol, together with a harness that uses it.
- **Re-evaluation:** 2027-03-28, or earlier on any trigger in
  [POLICY.md](POLICY.md#3-re-evaluation), in particular a new major version or a security advisory.

## Evaluation history

| Date | Result |
|---|---|
| 2026-12-16 | First intake record (proposed, pending review): approve with conditions, 80/100 |
