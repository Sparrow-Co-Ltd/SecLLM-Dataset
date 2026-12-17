from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Final, Literal, Self, override

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError

MODEL_CONFIG: Final = ConfigDict(
    extra="forbid",
    frozen=True,
    populate_by_name=True,
    serialize_by_alias=True,
)
ISSUE_LINE_RANGE: Final = "issue_line_range"
ISSUE_LINE_MESSAGE: Final = "issueLineNumber exceeds entireCode line count"
LANGUAGE_EXTENSION: Final = "language_extension"
LANGUAGE_EXTENSION_MESSAGE: Final = "fileExtension not valid for programmingLanguage"

# Declared language names as the dataset writes them, mapped to the normalized
# name the agent harness resolves (`AgentHarness.resolve_language`).
ProgrammingLanguage = Literal[
    "Java", "JavaScript", "C", "C++", "Go", "Python", "TypeScript"
]
NORMALIZED_LANGUAGE: Final[dict[str, str]] = {
    "Java": "java",
    "JavaScript": "javascript",
    "C": "c",
    "C++": "cpp",
    "Go": "go",
    "Python": "python",
    "TypeScript": "typescript",
}
# File extensions the harness accepts for each declared language (its
# ``supported_extensions`` table, minus the empty extension the dataset never uses).
LANGUAGE_EXTENSIONS: Final[dict[str, frozenset[str]]] = {
    "Java": frozenset({".java"}),
    "JavaScript": frozenset({".js", ".jsx"}),
    "C": frozenset({".c", ".h"}),
    "C++": frozenset({".cpp", ".cc", ".cxx", ".h", ".hpp", ".hh", ".hxx"}),
    "Go": frozenset({".go"}),
    "Python": frozenset({".py"}),
    "TypeScript": frozenset({".ts", ".tsx"}),
}


class FrozenModel(BaseModel):
    model_config: ClassVar[ConfigDict] = MODEL_CONFIG


@dataclass(frozen=True, slots=True)
class DatasetRowError(Exception):
    path: Path
    line_number: int
    fields: str

    @override
    def __str__(self) -> str:
        return f"invalid dataset row at {self.path}:{self.line_number} ({self.fields})"


@dataclass(frozen=True, slots=True)
class DatasetAuditError(Exception):
    duplicate_example_ids: int
    duplicate_code_hashes: int
    overlapping_example_ids: int
    overlapping_code_hashes: int

    @override
    def __str__(self) -> str:
        return "dataset leakage audit failed"


@dataclass(frozen=True, slots=True)
class EmptyDatasetError(Exception):
    @override
    def __str__(self) -> str:
        return "cannot build windows from an empty dataset"


@dataclass(frozen=True, slots=True)
class WindowDistinctnessError(Exception):
    """Fewer distinct examples than one window needs; groups would repeat."""

    distinct: int
    required: int

    @override
    def __str__(self) -> str:
        return (
            f"a window needs {self.required} distinct examples, "
            f"the dataset has {self.distinct}"
        )


class ContextEvent(FrozenModel):
    line_no: int = Field(alias="lineNo", ge=1)
    event_type: str = Field(alias="eventType", min_length=1)
    message_key: str = Field(alias="messageKey", min_length=1)
    message: str
    params: dict[str, str | int] = Field(default_factory=dict)


class UserRequest(FrozenModel):
    """One SAST finding in the wire format shared by every supported language."""

    api_key: str = Field(alias="APIKEY")
    locale: Literal["ko", "en"]
    file_extension: str = Field(alias="fileExtension", min_length=2)
    programming_language: ProgrammingLanguage = Field(alias="programmingLanguage")
    checker_id: int = Field(alias="checkerId", ge=0)
    issue_risk: str | None = Field(default=None, alias="issueRisk")
    issue_name_ko: str | None = Field(default=None, alias="issueNameKo")
    issue_name_en: str | None = Field(default=None, alias="issueNameEn")
    issue_description_ko: str | None = Field(default=None, alias="issueDescriptionKo")
    issue_description_en: str | None = Field(default=None, alias="issueDescriptionEn")
    source_code: str = Field(alias="sourceCode", min_length=1)
    issue_line_number: int = Field(alias="issueLineNumber", ge=1)
    entire_code: str = Field(alias="entireCode", min_length=1)
    dangerous_example_ko: str | None = Field(default=None, alias="dangerousExampleKo")
    dangerous_example_en: str | None = Field(default=None, alias="dangerousExampleEn")
    safe_example_ko: str | None = Field(default=None, alias="safeExampleKo")
    safe_example_en: str | None = Field(default=None, alias="safeExampleEn")
    contexts: tuple[ContextEvent, ...] = Field(default_factory=tuple)

    @model_validator(mode="after")
    def issue_line_is_inside_entire_code(self) -> Self:
        if self.issue_line_number > len(self.entire_code.split("\n")):
            raise PydanticCustomError(ISSUE_LINE_RANGE, ISSUE_LINE_MESSAGE)
        return self

    @model_validator(mode="after")
    def extension_matches_language(self) -> Self:
        allowed = LANGUAGE_EXTENSIONS[self.programming_language]
        if self.file_extension.lower() not in allowed:
            raise PydanticCustomError(LANGUAGE_EXTENSION, LANGUAGE_EXTENSION_MESSAGE)
        return self

    @property
    def language(self) -> str:
        """The normalized language name the harness, verifier, and judge use."""
        return NORMALIZED_LANGUAGE[self.programming_language]


# Name kept for callers written when the corpus was Java-only.
JavaUserRequest = UserRequest


class DatasetRequest(FrozenModel):
    user_id: int = Field(alias="userId")
    module_kind: Literal["ActiveSuggestion"] = Field(alias="moduleKind")
    request_idx: int = Field(alias="requestIdx", ge=0)
    service_host: str = Field(alias="serviceHost", min_length=1)
    service_port: str = Field(alias="servicePort", min_length=1)
    model_name: str = Field(alias="model", min_length=1)
    provider: str = Field(min_length=1)
    user_request: UserRequest = Field(alias="userRequest")


class CorpusAudit(FrozenModel):
    source_sha256: str
    rows: int = Field(ge=0)
    duplicate_example_ids: int = Field(ge=0)
    duplicate_code_hashes: int = Field(ge=0)
    # Rows per normalized language name, e.g. {"java": 3784, "cpp": 3280}.
    language_rows: dict[str, int] = Field(default_factory=dict)


class WindowAudit(FrozenModel):
    seed: Literal[42]
    group_size: Literal[32]
    steps: int = Field(ge=1)
    complete_windows: int = Field(ge=0)
    distinct_first_epoch: int = Field(ge=0)
    final_epoch_tail: int = Field(ge=0, le=31)
    next_epoch_prefix: int = Field(ge=0, le=31)
    consumed_examples: int = Field(ge=1)
    dataset_rows: int = Field(ge=1)
    dataset_passes: float = Field(gt=0)


class DatasetAudit(FrozenModel):
    schema_version: Literal["1"]
    train: CorpusAudit
    test: CorpusAudit
    overlapping_example_ids: int = Field(ge=0)
    overlapping_code_hashes: int = Field(ge=0)
    training_windows: WindowAudit
