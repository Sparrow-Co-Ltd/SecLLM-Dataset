from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from random import Random
from typing import Final, NewType

from pydantic import ValidationError

from secllm_grpo.data.schemas import (
    CorpusAudit,
    DatasetAudit,
    DatasetAuditError,
    DatasetRequest,
    DatasetRowError,
    EmptyDatasetError,
    WindowAudit,
    WindowDistinctnessError,
)
from secllm_grpo.harness.port import CodeLanguageHint, InitialTask, load_harness

ExampleId = NewType("ExampleId", str)
CodeHash = NewType("CodeHash", str)
WINDOW_SIZE: Final = 32
WINDOW_SEED: Final = 42
__all__: Final = ("DatasetAuditError", "DatasetRowError")


@dataclass(frozen=True, slots=True)
class PolicyExample:
    example_id: ExampleId
    code_hash: CodeHash
    system_prompt: str
    initial_message: str
    # Normalized language name (``java``, ``cpp``, ...); drives window stratification.
    language: str = "java"


def _validation_fields(error: ValidationError) -> str:
    return ",".join(
        ".".join(str(part) for part in detail["loc"])
        for detail in error.errors(
            include_context=False, include_input=False, include_url=False
        )
    )


def iter_requests(path: Path) -> Iterator[DatasetRequest]:
    with path.open("rb") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                raise DatasetRowError(path, line_number, "blank_jsonl_row")
            try:
                yield DatasetRequest.model_validate_json(line)
            except ValidationError as error:
                raise DatasetRowError(
                    path, line_number, _validation_fields(error)
                ) from error


def load_requests(path: Path) -> tuple[DatasetRequest, ...]:
    return tuple(iter_requests(path))


def stable_example_id(request: DatasetRequest) -> ExampleId:
    finding = request.user_request
    material = "\n".join(
        (str(finding.checker_id), finding.entire_code, str(finding.issue_line_number))
    )
    return ExampleId(sha256(material.encode()).hexdigest())


def _code_hash(request: DatasetRequest) -> CodeHash:
    return CodeHash(sha256(request.user_request.entire_code.encode()).hexdigest())


def _english_first(english: str | None, korean: str | None) -> str:
    return (english or "").strip() or (korean or "").strip()


def build_examples(requests: tuple[DatasetRequest, ...]) -> tuple[PolicyExample, ...]:
    harness = load_harness()
    examples: list[PolicyExample] = []
    for request in requests:
        finding = request.user_request
        # The harness shows the model the same normalized name it chunks and
        # verifies with (``build_meta``); mirror it so prompts agree across stages.
        language = harness.resolve_language(
            CodeLanguageHint(finding.programming_language, finding.file_extension)
        )
        metadata = {
            "programmingLanguage": language,
            "totalLines": len(finding.entire_code.split("\n")),
            "locale": finding.locale,
            "issueLineNumber": finding.issue_line_number,
            "issueRisk": finding.issue_risk,
            "issueName": _english_first(finding.issue_name_en, finding.issue_name_ko),
        }
        initial = harness.build_initial_message(
            InitialTask(
                issue_line_number=finding.issue_line_number,
                total_lines=len(finding.entire_code.split("\n")),
                meta_json=json.dumps(metadata, ensure_ascii=False, indent=2),
                trace_json=json.dumps(
                    [event.model_dump(by_alias=True) for event in finding.contexts],
                    ensure_ascii=False,
                    indent=2,
                ),
                target_chunks=finding.source_code,
                checker_description=_english_first(
                    finding.issue_description_en, finding.issue_description_ko
                ),
                dangerous_example=_english_first(
                    finding.dangerous_example_en, finding.dangerous_example_ko
                ),
                safe_example=_english_first(
                    finding.safe_example_en, finding.safe_example_ko
                ),
                language=language,
            )
        )
        examples.append(
            PolicyExample(
                stable_example_id(request),
                _code_hash(request),
                harness.system_prompt,
                initial,
                language,
            )
        )
    return tuple(examples)


def _seeded_epoch(
    examples: tuple[PolicyExample, ...], randomizer: Random
) -> tuple[PolicyExample, ...]:
    """Shuffle one epoch, then spread every language evenly across it.

    A plain shuffle leaves a 3% language out of a third of the 32-example windows.
    Each language's shuffled items are instead placed at evenly spaced fractional
    positions ``(k + offset) / n`` (one seeded offset per language) and merged by
    position, so every window holds each language in proportion to its share,
    give or take one example. A single-language corpus is the plain shuffle.
    """
    ordered = list(examples)
    randomizer.shuffle(ordered)
    by_language: dict[str, list[PolicyExample]] = {}
    for example in ordered:
        by_language.setdefault(example.language, []).append(example)
    if len(by_language) <= 1:
        return tuple(ordered)
    keyed: list[tuple[float, PolicyExample]] = []
    for items in by_language.values():
        offset = randomizer.random()
        keyed.extend(
            ((index + offset) / len(items), example)
            for index, example in enumerate(items)
        )
    keyed.sort(key=lambda pair: pair[0])
    return tuple(example for _, example in keyed)


def build_training_windows(
    examples: tuple[PolicyExample, ...], *, steps: int
) -> tuple[tuple[PolicyExample, ...], ...]:
    """Cut seeded epochs into windows of WINDOW_SIZE distinct examples.

    A window that straddles an epoch boundary could otherwise contain the same
    example twice (once from the tail of one epoch, once from the head of the
    next); the trainer's group sampler then emits that prompt as two separate
    groups and the rollout rejects the batch. An example already present in the
    window being filled is deferred to the front of the next window instead, so
    every epoch is still consumed in full and no window repeats a prompt.
    """
    if not examples:
        raise EmptyDatasetError
    distinct = len({example.example_id for example in examples})
    if distinct < WINDOW_SIZE:
        raise WindowDistinctnessError(distinct, WINDOW_SIZE)
    randomizer = Random(WINDOW_SEED)
    pool: list[PolicyExample] = []
    windows: list[tuple[PolicyExample, ...]] = []
    for _ in range(steps):
        group: list[PolicyExample] = []
        seen: set[ExampleId] = set()
        deferred: list[PolicyExample] = []
        while len(group) < WINDOW_SIZE:
            if not pool:
                pool = list(_seeded_epoch(examples, randomizer))
            candidate = pool.pop(0)
            if candidate.example_id in seen:
                deferred.append(candidate)
                continue
            group.append(candidate)
            seen.add(candidate.example_id)
        pool = deferred + pool
        windows.append(tuple(group))
    return tuple(windows)


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _corpus_audit(path: Path) -> tuple[CorpusAudit, set[ExampleId], set[CodeHash]]:
    example_ids: set[ExampleId] = set()
    code_hashes: set[CodeHash] = set()
    duplicates = 0
    code_duplicates = 0
    rows = 0
    language_rows: dict[str, int] = {}
    for request in iter_requests(path):
        rows += 1
        language = request.user_request.language
        language_rows[language] = language_rows.get(language, 0) + 1
        example_id = stable_example_id(request)
        code_hash = _code_hash(request)
        if example_id in example_ids:
            duplicates += 1
        else:
            example_ids.add(example_id)
        if code_hash in code_hashes:
            code_duplicates += 1
        else:
            code_hashes.add(code_hash)
    return (
        CorpusAudit(
            source_sha256=_sha256(path),
            rows=rows,
            duplicate_example_ids=duplicates,
            duplicate_code_hashes=code_duplicates,
            language_rows=dict(sorted(language_rows.items())),
        ),
        example_ids,
        code_hashes,
    )


def _window_audit(dataset_rows: int) -> WindowAudit:
    if dataset_rows == 0:
        raise EmptyDatasetError
    complete_windows, final_epoch_tail = divmod(dataset_rows, WINDOW_SIZE)
    next_epoch_prefix = (WINDOW_SIZE - final_epoch_tail) % WINDOW_SIZE
    steps = complete_windows + int(final_epoch_tail > 0)
    consumed_examples = steps * WINDOW_SIZE
    return WindowAudit(
        seed=42,
        group_size=32,
        steps=steps,
        complete_windows=complete_windows,
        distinct_first_epoch=complete_windows * WINDOW_SIZE,
        final_epoch_tail=final_epoch_tail,
        next_epoch_prefix=next_epoch_prefix,
        consumed_examples=consumed_examples,
        dataset_rows=dataset_rows,
        dataset_passes=consumed_examples / dataset_rows,
    )


def audit_datasets(train_path: Path, test_path: Path) -> DatasetAudit:
    train, train_ids, train_codes = _corpus_audit(train_path)
    test, test_ids, test_codes = _corpus_audit(test_path)
    overlapping_ids = len(train_ids & test_ids)
    overlapping_codes = len(train_codes & test_codes)
    failure = DatasetAuditError(
        train.duplicate_example_ids + test.duplicate_example_ids,
        train.duplicate_code_hashes + test.duplicate_code_hashes,
        overlapping_ids,
        overlapping_codes,
    )
    if any(
        (
            failure.duplicate_example_ids,
            failure.duplicate_code_hashes,
            failure.overlapping_example_ids,
            failure.overlapping_code_hashes,
        )
    ):
        raise failure
    return DatasetAudit(
        schema_version="1",
        train=train,
        test=test,
        overlapping_example_ids=0,
        overlapping_code_hashes=0,
        training_windows=_window_audit(train.rows),
    )


def main() -> int:
    arguments = tuple(sys.argv[1:])
    if (
        len(arguments) != len(("data-audit", "TRAIN_JSONL", "TEST_JSONL"))
        or arguments[0] != "data-audit"
    ):
        _ = sys.stdout.write(
            "usage: python -m secllm_grpo.data.data data-audit TRAIN_JSONL TEST_JSONL\n"
        )
        return 2
    _, train, test = arguments
    try:
        report = audit_datasets(Path(train), Path(test))
    except DatasetRowError as error:
        _ = sys.stdout.write(
            json.dumps({"error_code": "invalid_dataset", "error": str(error)}) + "\n"
        )
        return 2
    except DatasetAuditError as error:
        _ = sys.stdout.write(
            json.dumps({"error_code": "dataset_leakage", "error": str(error)}) + "\n"
        )
        return 2
    except EmptyDatasetError as error:
        _ = sys.stdout.write(
            json.dumps({"error_code": "empty_dataset", "error": str(error)}) + "\n"
        )
        return 2
    _ = sys.stdout.write(report.model_dump_json() + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
