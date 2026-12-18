"""Wire format of one fix request and the harness's response.

The harness receives one ``AgentModuleRequest`` per episode and answers with an
``AgentModuleResponse`` (the patch) or an ``AgentModuleErrorResponse``. The
lines of ``requests.jsonl`` use the same format, but the trainer validates them
with the stricter ``secllm_grpo.data.schemas.DatasetRequest``. Field names are
camelCase on the wire and snake_case in Python.
"""

from __future__ import annotations

from typing import ClassVar, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

MODULE_KIND: Final = "ActiveSuggestion"

CONTRACT_MODEL_CONFIG: Final = ConfigDict(
    extra="ignore",
    frozen=True,
    populate_by_name=True,
    serialize_by_alias=True,
)


class ContractModel(BaseModel):
    model_config: ClassVar[ConfigDict] = CONTRACT_MODEL_CONFIG


class ContextEvent(ContractModel):
    line_no: int = Field(alias="lineNo")
    event_type: str = Field(alias="eventType")
    message_key: str = Field(alias="messageKey")
    message: str
    params: dict[str, str | int] = Field(default_factory=dict)


class AgentUserRequest(ContractModel):
    api_key: str = Field(default="", alias="APIKEY")
    locale: Literal["ko", "en"]
    programming_language: str = Field(alias="programmingLanguage")
    file_extension: str | None = Field(default=None, alias="fileExtension")
    checker_id: int | None = Field(default=None, alias="checkerId")
    issue_risk: str | None = Field(default=None, alias="issueRisk")
    issue_name_ko: str | None = Field(default=None, alias="issueNameKo")
    issue_name_en: str | None = Field(default=None, alias="issueNameEn")
    issue_description_ko: str | None = Field(default=None, alias="issueDescriptionKo")
    issue_description_en: str | None = Field(default=None, alias="issueDescriptionEn")
    source_code: str | None = Field(default=None, alias="sourceCode")
    issue_line_number: int = Field(alias="issueLineNumber", ge=1)
    entire_code: str = Field(alias="entireCode")
    dangerous_example_ko: str | None = Field(default=None, alias="dangerousExampleKo")
    dangerous_example_en: str | None = Field(default=None, alias="dangerousExampleEn")
    safe_example_ko: str | None = Field(default=None, alias="safeExampleKo")
    safe_example_en: str | None = Field(default=None, alias="safeExampleEn")
    contexts: list[ContextEvent] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_issue_line_range(self) -> Self:
        line_count = len(self.entire_code.splitlines())
        if self.issue_line_number > line_count:
            message = (
                f"issueLineNumber {self.issue_line_number} exceeds "
                f"entireCode line count {line_count}"
            )
            raise ValueError(message)
        return self


class AgentModuleRequest(ContractModel):
    user_id: int = Field(alias="userId")
    module_kind: Literal["ActiveSuggestion"] = Field(alias="moduleKind")
    request_idx: int = Field(alias="requestIdx")
    model_name: str = Field(alias="model")
    provider: str
    service_host: str = Field(alias="serviceHost")
    service_port: str = Field(alias="servicePort")
    user_request: AgentUserRequest = Field(alias="userRequest")


class CodeModification(ContractModel):
    type: Literal["add", "delete"]
    start_line: int = Field(alias="startLine")
    end_line: int | None = Field(default=None, alias="endLine")
    content: str | None = None


class Timings(ContractModel):
    explore_elapsed_time: float = 0.0
    fix_elapsed_time: float = 0.0
    select_elapsed_time: float = 0.0
    graph_elapsed_time: float = 0.0


class AgentModuleResponse(ContractModel):
    is_success: Literal[True] = Field(default=True, alias="isSuccess")
    user_id: int = Field(alias="userId")
    module_kind: Literal["ActiveSuggestion"] = Field(
        default=MODULE_KIND, alias="moduleKind"
    )
    request_idx: int = Field(alias="requestIdx")
    desc: str
    code_modifications: list[CodeModification] = Field(alias="codeModifications")
    timings: Timings


class AgentModuleErrorResponse(ContractModel):
    is_success: Literal[False] = Field(default=False, alias="isSuccess")
    user_id: int | None = Field(default=None, alias="userId")
    module_kind: Literal["ActiveSuggestion"] = Field(
        default=MODULE_KIND, alias="moduleKind"
    )
    request_idx: int | None = Field(default=None, alias="requestIdx")
    desc: str = ""
    code_modifications: list[CodeModification] = Field(
        default_factory=list, alias="codeModifications"
    )
    timings: Timings = Field(default_factory=Timings)
    error_code: str = Field(alias="errorCode")
    error_stage: str = Field(alias="errorStage")
    error_node: str = Field(alias="errorNode")
    error_type: str = Field(alias="errorType")
    error_message: str = Field(alias="errorMessage")
