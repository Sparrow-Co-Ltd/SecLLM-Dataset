# train/ — SFT and GRPO for a SAST fix-suggestion agent

Code that fine-tunes **Qwen3.5-9B** with LoRA so it fixes SAST findings as a tool-calling
agent, the pipeline that selects the supervised trajectories, and the [GRPO](#grpo) stage
that continues from the SFT model with reinforcement learning.

The agent works in a three-tool loop:

1. `read_code(offset, limit)` reads the working copy of the source file.
2. `edit_code(old_string, new_string)` applies an edit.
3. `submit_fix(desc)` submits the fix with a one-sentence Korean description (≤300 characters).

Training data are trajectories produced by a teacher model in that loop. Each finding is a
record shaped like the `input` field of `data/<lang>/input.jsonl` in this repository. A
trajectory is used only if its final patch passed a SAST re-scan.

## Layout

```
train/
├── pyproject.toml, uv.lock            # training environment (torch cu128, transformers, peft, liger-kernel)
├── .env.example                       # environment variables (copy to train/.env)
├── sft/
│   ├── train_sft.py                   # LoRA SFT
│   ├── srft_masking.py                # turn-boundary rendering + assistant-only label masking
│   ├── verify_template.py             # pre-training rendering/masking check
│   ├── smoke_generate.py              # post-training generation check (T1–T3)
│   ├── merge_adapter.py               # merge an adapter into full weights (GRPO start model, published model)
│   ├── verify_merge.py                # check a merge: files, HF, vLLM
│   ├── select/                        # one trajectory per finding
│   │   ├── select_candidates.py       # stage 1: deterministic filters and ranking
│   │   ├── judge_select.py            # stage 2: listwise LLM judge for competing patches
│   │   ├── export_sft.py              # stage 3: train/val export
│   │   ├── audit_unresolved.py        # dump judge cases without a decision for review
│   │   ├── judge_prompt.py, trajectory_features.py
│   └── tests/
├── judge/                             # judge environment + the judge modules stage 2 and GRPO import
│   ├── pyproject.toml, uv.lock
│   └── src/secllm_judge/              # schemas, corpus, diff_render, syntax_gate, prompt, judge_client,
│                                      # online, online_config (GRPO reward judge)
└── grpo/                              # GRPO (see below)
    ├── pyproject.toml, uv.lock        # package + test environment
    ├── envs/qwen35/                   # runtime environment: torch cu130, vLLM, TRL
    ├── configs/                       # model presets, published session, rollout server script
    ├── gate/                          # gate receipts of the published run, run decision template
    ├── src/secllm_grpo/
    │   ├── harness/                   # interface to the (unpublished) agent harness, trace events
    │   ├── cli/                       # entry point: python -m secllm_grpo.cli.cli run
    │   ├── data/, rollout/, chat/, sampling/   # prompts, data order, rollouts through the harness
    │   ├── rewards/                   # deterministic reward, judge-aware hybrid, GRPO-LEAD length
    │   ├── training/, trajectory/, masking/, weight_sync/   # TRL trainer, token alignment, adapter sync
    │   ├── live/, readiness/          # gate validation, readiness and baseline tools
    │   └── evaluation/                # checkpoint evaluation
    └── tests/
```

## Inputs (not included in this repository)

Every path is relative to the working directory the scripts run from. Each teacher set is a
directory `datas/sft/<dataset_id>/`:

| File | Contents |
|---|---|
| `sft_candidate_inputs.jsonl` | one request per line, finding fields under `userRequest`; line number = `idx` |
| `sft_candidate_metadata.jsonl` | `idx`, `language`, `code_hash` (SHA-256 of the original file), `issueNameKo`, … |
| `generations/<model>_runNN.jsonl` | one trajectory per `idx` per run: `messages`, `tools`, `trace`, `loop`, `response.codeModifications`, `terminal_cause`, and the SAST re-scan fields `sast_result` / `sast_verdict` / `sast_grader` |

Pass one `--dataset` per teacher set to stage 1. The selection output defaults to
`datas/sft/select/`; change it with `--out` / `--select-dir`. Nothing in the code is tied to
a particular teacher or judge model: the teacher is whatever produced the generation files,
and the judge is whichever model the `JUDGE_API_URL` server serves.

## Environments

```bash
uv sync --project train          # -> train/.venv        (stages 1 and 3, training, smoke test, merge)
uv sync --project train/judge    # -> train/judge/.venv  (stage 2, tests)
```

Settings come from environment variables. Copy [`.env.example`](.env.example) to
`train/.env` and fill it in:

| Variable | Used by | Required |
|---|---|---|
| `WANDB_API_KEY` | `train_sft.py` | required unless `WANDB_MODE=offline` or `disabled` |
| `WANDB_PROJECT`, `WANDB_ENTITY`, `WANDB_MODE` | `train_sft.py` | optional (project default `qwen35-secfix-sft`) |
| `HF_TOKEN` | model/tokenizer downloads | optional (the base model is public) |
| `JUDGE_API_URL` | `judge_select.py` (stage 2), GRPO reward judge | required for stage 2 and GRPO |
| `JUDGE_MODEL` | `judge_select.py` (stage 2) | required for stage 2 (GRPO uses the session's `judge.model`) |
| `JUDGE_API_KEY` | `judge_select.py` (stage 2), GRPO reward judge | optional for stage 2 (default `EMPTY`, accepted by local vLLM); GRPO needs it set, `EMPTY` included |
| `SECLLM_GRPO_HARNESS` | GRPO trainer, checkpoint evaluation, readiness tools | required for GRPO (see [GRPO](#grpo)) |

`train_sft.py` and `judge_select.py` read the first `.env` found walking up from their own
directory. Already-exported environment variables take precedence, and `judge_select.py`'s
`--judge-url` / `--judge-model` / `--api-key` flags override both. The other scripts do not
read `.env`; export the variables first if they need them (`set -a; . train/.env; set +a`).
`.env` is git-ignored.

## Pipeline

```bash
SEL=datas/sft/select

# 1. Deterministic selection -> $SEL/candidates.jsonl, $SEL/selection_report.json
train/.venv/bin/python train/sft/select/select_candidates.py \
    --dataset datas/sft/<teacher_set_a> --dataset datas/sft/<teacher_set_b> --out $SEL

# 2. Judge only the findings whose SAST-passing runs produced different patches.
#    Needs an OpenAI-compatible server (vLLM) serving the judge model, set by
#    JUDGE_API_URL / JUDGE_MODEL in train/.env; resumable.
PYTHONPATH=train/judge/src train/judge/.venv/bin/python \
    train/sft/select/judge_select.py --select-dir $SEL --profile thinking

# 3. Export one trajectory per finding -> $SEL/export/{train,val}.jsonl, stats.json
train/.venv/bin/python train/sft/select/export_sft.py --select-dir $SEL \
    --decisions $SEL/judging/decisions_<model_tag>_thinking.jsonl --all-rejected keep
# (<model_tag> = judge model name with characters outside [A-Za-z0-9._-] replaced by "_";
#  stage 2 prints the exact path on start)

# 4. Check rendering and masking (every row must be `ready`)
train/.venv/bin/python train/sft/verify_template.py --data $SEL/export/train.jsonl

# 5. Train (run name: qwen35-9b-secfix-<data_tag>-r<r>-lr<lr>-<MMDD-HHMM>)
#    The defaults (batch 4 x grad-accum 4) fit an 80 GB GPU. The published model's SFT ran on a
#    183 GB GPU with --batch-size 12 --grad-accum 2 (effective batch 24) and the defaults for
#    everything else: 3 epochs, lr 1e-4, LoRA r 32 / alpha 64 / dropout 0.05, seed 42.
CUDA_VISIBLE_DEVICES=0 train/.venv/bin/python train/sft/train_sft.py --data-tag <tag> \
    --train-file $SEL/export/train.jsonl --val-file $SEL/export/val.jsonl

# 6. Smoke test -> adapters/<run_name>/smoke_test.json
train/.venv/bin/python train/sft/smoke_generate.py --adapter adapters/<run_name> \
    --val-file $SEL/export/val.jsonl

# 7. Merge into Qwen/Qwen3.5-9B -> merged/<run_name>/ (+ merge_manifest.json): the GRPO start model
train/.venv/bin/python train/sft/merge_adapter.py --adapter adapters/<run_name>

# 8. Check the merge -> merged/<run_name>/merge_verify.json (see Merging). First serve the merged
#    model without LoRA from the GRPO runtime environment; without --vllm-url, the vLLM check is
#    skipped.
LORA=0 SERVED_NAME=merged PORT=18096 MODEL=merged/<run_name> CUDA_VISIBLE_DEVICES=1 \
    bash train/grpo/configs/serve_rollout.sh &
CUDA_VISIBLE_DEVICES=0 train/.venv/bin/python train/sft/verify_merge.py --merged merged/<run_name> \
    --adapter adapters/<run_name> --val-file $SEL/export/val.jsonl --n 16 \
    --vllm-url http://127.0.0.1:18096/v1
```

## Selection rules

- **Hard filter** (per trajectory):
  - the SAST re-scan passed and the harness ended with `pass`;
  - no edit errors, fuzzy matches, nudges, tool error results or invalid calls;
  - exactly one verifier attempt;
  - at least one added line;
  - the final patch equals the last verifier candidate;
  - the rendered length is within `--max-length`.
- **Ranking** (per finding):
  1. trajectories whose first `read_code` follows the prompt's pagination rule;
  2. then the patch most runs agree on;
  3. then fewer turns, fewer cumulative input tokens, fewer patch lines, a patch that touches a SAST trace line, and a seeded hash.
- **Judge**: competing patches are shown under shuffled labels A–D, with run numbers and agent text hidden.
  - Two votes are taken in reversed order, and a third if they disagree.
  - The winner is the best-ranked candidate the judge marks both `not_redetected` and `compiles`.
- **Export**: SAST pass is the acceptance criterion, so the judge only chooses and never removes a finding.
  - No-majority, judge-error and all-rejected cases use the stage-1 pick (`--unresolved fallback --all-rejected keep`).
  - The trailing verifier `PASS` tool message is removed, so every row ends with the `submit_fix` call.
  - 3% of findings go to validation, grouped by original-code hash.

## Constraints to keep when editing

- **Masking**: Qwen3.5's chat template has no `{% generation %}` marker. `srft_masking.py` renders turn boundaries itself and labels only assistant tokens. A broken prefix property is reported as `invalid_annotations`. Never suppress it.
- **Tool-call format**: tool calls render as `<function=...><parameter=...>` XML, so `arguments` must be dicts.
- **Thinking mode**: assistant turns render with an empty `<think>` block, and training masks match `enable_thinking=False`. Inference and serving must use `enable_thinking=False` too.
- **Length**: keep `--max-length` equal in `select_candidates.py`, `export_sft.py` and `train_sft.py`. The default is 12288.
- **Liger**: the Liger kernel is required. With a 248k vocabulary, disabling it costs about 42 GiB at batch size 1.

## GRPO

`grpo/` continues from the SFT model with GRPO (TRL `GRPOTrainer`). The policy generates
rollouts in the same three-tool loop through a vLLM server. A fresh LoRA adapter is trained on
one GPU and loaded into the server on the other after every optimizer step; with the adapter
disabled, the start model is the KL reference. The published model is checkpoint 300 of a run
stopped after 325 steps (32 findings x 8 rollouts per step), merged into full weights (see
[Merging](#merging)).

**Reward.** The terminal cause of each episode sets a deterministic score
(`rewards/rewards.py`): −0.30 to −0.05 for an episode that ends without an accepted patch,
and for an accepted patch 1.0 minus penalties for verifier rejections, edit errors, protocol
errors, nudges and long episodes. An accepted patch then goes to an LLM judge that decides
whether a SAST re-scan would still report the finding: `pass` scores 1.0 and `fail` 0.5, each
minus at most 0.2 of those penalties (`rewards/hybrid.py`). Some rollouts stay unscored and do
not enter the update: a connection failure, an unsupported input, an internal error other than
`model_protocol_error`, and an accepted patch whose judge call fails (`failure_policy: exclude`).
GRPO-LEAD length shaping (`rewards/length.py`) and difficulty weighting of the advantages
(`training/difficulty.py`) apply during training only.

### The agent harness is not included

The tool loop, its prompts, the patch verifier and the language rules belong to a separate agent
harness. Its implementation is not published. In outline, one episode is a LangChain
tool-calling loop over the code of one finding:

- The system prompt holds the fix rules. The first user turn carries the finding metadata, the
  checker description, the SAST trace, the code chunks around the reported line and the
  checker's unsafe and safe examples.
- `read_code(offset, limit)` pages through the file with line numbers. `edit_code(old_string,
  new_string)` replaces one span, trying an exact match before tolerant matches.
  `submit_fix(desc)` submits the edits: the harness turns them into `codeModifications`, and a
  verifier checks their shape, applies them and rejects a patch that adds syntax errors. A
  rejection goes back to the model, up to three attempts.
- Limits end an episode early (25 model turns, the session's `wall_clock_seconds`, 5 failed edits
  in a row), and a turn without a tool call gets a nudge, at most twice. The terminal cause
  (`pass`, `budget_exhausted`, `edit_exhausted`, `wall_clock`, ...) feeds the reward.

The trainer, the checkpoint evaluation and the readiness tools reach the harness only through the
`AgentHarness` protocol in
[`grpo/src/secllm_grpo/harness/port.py`](grpo/src/secllm_grpo/harness/port.py):

| Member | What the trainer needs |
|---|---|
| `system_prompt` | the system prompt of every rollout |
| `build_initial_message(InitialTask)` | the first user turn, from the finding fields and the target chunks |
| `resolve_language(CodeLanguageHint)` | the normalized language name, or `UnsupportedLanguageError` |
| `run_fix_with_trace(request, model, *, wall_clock_seconds, invoke_config)` | run one episode with the given LangChain chat model and return a `FixOutcome`: the response, the verifier attempts, the terminal cause and the loop counters |
| `chat_model(...)` | an OpenAI-compatible chat model (readiness baseline and checkpoint evaluation) |

The trainer also relies on behaviour the signatures do not show:

- Each episode is recorded through a LangChain callback in `invoke_config`
  (`harness/trace.py`), so the harness must pass `invoke_config` to every model call and every
  tool run. Whatever the harness adds between two model calls must be recorded as a tool result,
  a tool error or a nudge, or the rollout is rejected.
- A message the harness adds to steer the model carries `additional_kwargs["harness_nudge"] = <int>`.
- The tools are named `read_code`, `edit_code` and `submit_fix`; any other name counts as a
  protocol error.

Requests and responses use the models in `harness/contracts.py`. Point the trainer at an
implementation with `SECLLM_GRPO_HARNESS=<module>:<attribute>` (the module must be importable, for
example through `PYTHONPATH`), or call `secllm_grpo.harness.port.install_harness()` first.
[`grpo/tests/fake_harness.py`](grpo/tests/fake_harness.py) is a minimal implementation the tests
use; it shows the expected behaviour but is not a training harness.

To train with another harness, implement the protocol with the three tools, a verifier and
limits like the ones above, keep the behaviour listed above, and set `SECLLM_GRPO_HARNESS` before
the run below. The trainer, the reward and the data order stay the same, but the prompts, the
edit matching and the verifier shape every rollout: the published run's numbers are reproducible
only with the original harness.

### Environments

```bash
uv sync --project train/grpo                # -> train/grpo/.venv  (tests, lint, type checks)
uv sync --project train/grpo/envs/qwen35    # -> runtime: torch cu130, vLLM, TRL, flash-linear-attention
```

The runtime environment runs both the trainer and the rollout server. It needs Linux, CUDA GPUs
and an NVIDIA driver of 580 or later (or the cuda-compat 13.0 libraries on `LD_LIBRARY_PATH`).
The published run used two GPUs with 183 GB each.

### Inputs

| Input | Contents |
|---|---|
| start model | the SFT LoRA adapter merged into `Qwen/Qwen3.5-9B` (full weights; see [Merging](#merging)). The trainer's `model_path` and the rollout server's `MODEL` must be the same folder |
| `requests.jsonl` | one request per line, validated by `DatasetRequest` in [`grpo/src/secllm_grpo/data/schemas.py`](grpo/src/secllm_grpo/data/schemas.py). Besides the finding fields of a `data/<lang>/input.jsonl` record, it needs the request envelope (`userId`, `moduleKind`, `requestIdx`, `serviceHost`, `servicePort`, `model`, `provider`) and, in `userRequest`, `APIKEY` (may be empty), `locale`, `checkerId` and `sourceCode`, the target chunks of the file shown in the first turn. `checkerId`, the SAST checker's numeric id, is not in the published `input.jsonl` files. The published run used chunks made by the harness's own chunker |
| gate receipts | [`grpo/gate/`](grpo/gate/): the seven receipts of the pilot measurement that sized the run (step time, batch size, cost); they hold numbers and hashes only |
| run decision | a signed decision to train with the gate's numbers; copy [`grpo/gate/decision.template.json`](grpo/gate/decision.template.json), set `author` and `signer_id` (lowercase id, 3–64 characters) and an `issued_at` / `valid_until` window in UTC (`2026-01-01T00:00:00Z`); the trainer refuses an expired decision |
| session | [`grpo/configs/live/qwen35-9b-sft-lead-pool.json`](grpo/configs/live/qwen35-9b-sft-lead-pool.json), the published run's settings; replace the `/path/to/...` values |

The judge is any OpenAI-compatible server that serves the model named in the session's
`judge.model` (`qwen3.8-27b` in the published run). Its URL and key come from the environment
variables named by `judge.api_url_env` and `judge.api_key_env`.

**The published run's findings.** Its `requests.jsonl` holds 10,390 findings in seven languages,
so the 325 steps of 32 findings are one pass over them. They are an internal set of 15,673
findings minus the 5,283 that the base model already solved: before training, `Qwen/Qwen3.5-9B`
ran each finding eight times through the agent harness, every rollout was scored with the reward
above (`rewards/rewards.py`, `rewards/hybrid.py`, judge `qwen3.8-27b`), and a finding was removed
only if all eight rollouts scored 1.0. Findings whose eight scores were equal at another value
stayed in: 714 at 0.5, 8 at −0.30 and 11 others. None of the 10,390 shares a source file with
[`data/test/`](../data/test/). The base-model rollouts and the scripts that scored and filtered
them are not part of this repository.

### Run

```bash
set -a; . train/.env; set +a      # SECLLM_GRPO_HARNESS, JUDGE_API_URL, JUDGE_API_KEY, WANDB_API_KEY
# Rollout server (second GPU); wait until http://127.0.0.1:18095/v1/models answers.
MODEL=/path/to/merged-sft-model CUDA_VISIBLE_DEVICES=1 bash train/grpo/configs/serve_rollout.sh &
# Trainer (first GPU), from train/grpo
cd train/grpo
G=gate
CUDA_VISIBLE_DEVICES=0 TORCHDYNAMO_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PATH="$PWD/envs/qwen35/.venv/bin:$PATH" envs/qwen35/.venv/bin/python -m secllm_grpo.cli.cli run \
    --preset b4-full --backend trl-grpo \
    --readiness $G/readiness.json --baseline $G/baseline.json --pilot $G/pilot.json \
    --calibration $G/calibration.json --measurement $G/measurement.json \
    --decision /path/to/decision.json --cost-input $G/cost_input.json \
    --cost-source $G/cost_source.json \
    --live-session /path/to/session.json --stop-after 325
```

Checkpoints go to `output_dir` every 20 steps, and only the five most recent are kept
(`save_total_limit` 5); the served adapters go to `adapter_root`. A
fresh start (`"fresh_start": true`) needs an empty `output_dir`. To resume, set
`"fresh_start": false` and add `--resume <output_dir>/checkpoint-<step>`.
`python -m secllm_grpo.evaluation.checkpoint_eval_cli` evaluates checkpoints through the same
harness and judge (`--help` lists its options).

Rollout sampling, the judge's verdicts and GPU training are not bitwise reproducible. The data
order follows from the requests file (example ids hash `checkerId`, the code and the finding
line), so it matches the published run only with that run's `requests.jsonl`, which is not part
of this repository.

### Merging

The published weights come from two merges with
[`sft/merge_adapter.py`](sft/merge_adapter.py):

1. the SFT adapter into `Qwen/Qwen3.5-9B`, which gives the GRPO start model (step 7 of the
   [pipeline](#pipeline));
2. the GRPO adapter of checkpoint 300 into that start model, which gives the published model:

```bash
train/.venv/bin/python train/sft/merge_adapter.py --adapter <output_dir>/checkpoint-300 \
    --base merged/<sft_run_name> --out merged/<name>
```

A GRPO adapter names its start model's folder as its base, so that folder must be passed as
`--base`. Each merge copies the safetensors shards of the model it starts from and replaces only
the 128 LoRA target weights with W + (alpha/r)·B·A, computed in fp32 and stored in bf16 (r 32 and
alpha 64 in both adapters). Everything else stays as in the base: the architecture
(`Qwen3_5ForConditionalGeneration`), the weight names (`model.language_model.*`), the shard layout,
the vision tower, the MTP head and the tokenizer files. A new `generation_config.json` holds only
`eos_token_id` (`<|im_end|>`, `<|endoftext|>`) and `pad_token_id`, so that transformers'
`generate()` stops at the end of a turn. The MTP head was not trained with the adapters: serve a
merged model without speculative decoding. Whatever tool makes the start model, the trainer
(transformers) and the rollout server (vLLM) must read the same weights from it. Rerunning the
second merge on the published run's checkpoint 300 and start model reproduces the published shards
byte for byte.

[`sft/verify_merge.py`](sft/verify_merge.py) checks a merge in three steps (step 8 of the
pipeline):

- **files**: every non-target weight is bit-identical to the base, every target weight is
  W + (alpha/r)·B·A within one bf16 rounding, and the config and tokenizer files are the base's;
- **HF**: on validation trajectories rendered as in training, the merged model must agree with the
  base plus the adapter on at least 99% of the next-token top-1 predictions at assistant tokens,
  and its logprob difference from them must be at most 0.10 of the adapter's own effect;
- **vLLM**: the server's logprobs on its greedy tokens must be within 0.05 of the HF merged model's
  and at least five times closer to them than to the base's, which shows the server really serves
  the merged weights.

The published model's SFT merge passed all three. The GRPO merge was not run through this script;
the merged model was evaluated directly instead. The
[model card](https://huggingface.co/sparrow-co-ltd/qwen35-9b-secfix-grpo-lead-step300-merged)
describes the published weights.

## Tests

```bash
PYTHONPATH=train/judge/src:train/sft/select:train/sft \
    train/judge/.venv/bin/python -m pytest train/sft/tests/test_sft_select.py -q
# needs torch/transformers and the cached Qwen3.5-9B tokenizer; pytest is not in the training lock
cd train/sft && uv run --project .. --with pytest python -m pytest tests/test_srft_masking.py -q
# merge_adapter.py and the file check of verify_merge.py on a tiny synthetic checkpoint (CPU)
cd train/sft && uv run --project .. --with pytest python -m pytest tests/test_merge_adapter.py -q
# GRPO: CPU only, with the fake harness. Skipped without their prerequisites: two tests that
# need the runtime environment, one that needs transformers, and the seven sampling-parity tests,
# which need the harness sources (SECLLM_HARNESS_MODELS_SOURCE, SECLLM_HARNESS_CONFIG_SOURCE).
cd train/grpo && .venv/bin/python -m pytest -q
```

CI does not run these tests: they need the environments above, and `test_srft_masking.py` also
needs the cached tokenizer. Run them before opening a pull request that changes `train/`
(see [CONTRIBUTING.md](../CONTRIBUTING.md#training-code)).

## Dependencies

Every environment pins its packages with hashes in `uv.lock`. Each direct dependency has an intake
record under [docs/evaluation/](../docs/evaluation/POLICY.md), and adding or replacing one needs a
proposal issue and a record first. The CUDA build of torch installs NVIDIA runtime wheels under
NVIDIA's own license; they are downloaded at install time and are not part of this repository.

## License

The code under `train/` is licensed under the [Apache License 2.0](LICENSE), Copyright 2026 Sparrow
Co., Ltd. The repository-level [LICENSE](../LICENSE) (CC BY 4.0) covers the dataset only; see
[NOTICE.md](../NOTICE.md) and [GDR-0003](../docs/decisions/0003-train-code-license.md).
