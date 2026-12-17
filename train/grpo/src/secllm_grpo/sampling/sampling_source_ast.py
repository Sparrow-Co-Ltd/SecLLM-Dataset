"""Fail-closed AST extraction for independently maintained sampling sources."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import override

type SourceValues = tuple[float, float, float, float, float, float, float]


@dataclass(frozen=True, slots=True)
class SourceParityError(ValueError):
    """A source literal or fingerprint differs from the locked contract."""

    subject: str
    expected: str
    observed: str

    @override
    def __str__(self) -> str:
        """Describe a non-executing source parity failure."""
        return (
            f"sampling parity drift for {self.subject}: expected {self.expected}, "
            f"got {self.observed}"
        )


def parse_source(source: str, subject: str) -> ast.Module:
    """Parse a source file without evaluating it."""
    try:
        return ast.parse(source)
    except SyntaxError as error:
        raise SourceParityError(
            subject,
            "parseable source",
            type(error).__name__,
        ) from error


def scalar_value(module: ast.Module, name: str) -> float:
    """Resolve one statically assigned scalar literal."""
    bindings = _bindings(module)
    return _number(bindings, _resolve_name(bindings, name), name)


def model_values(module: ast.Module, prefix: str) -> SourceValues:
    """Read the direct runtime branch for one Qwen family."""
    bindings = _bindings(module)
    functions = [
        statement
        for statement in module.body
        if isinstance(statement, ast.FunctionDef)
        and statement.name == "resolve_sampling"
    ]
    function_subject = "resolve_sampling"
    if len(functions) != 1:
        raise SourceParityError(function_subject, "one static function", "ambiguous")
    marker = f"{prefix}_MODEL_MARKER"
    branches = [
        statement
        for statement in functions[0].body
        if isinstance(statement, ast.If)
        and any(
            isinstance(node, ast.Name) and node.id == marker
            for node in ast.walk(statement.test)
        )
    ]
    if len(branches) != 1 or len(branches[0].body) != 1:
        raise SourceParityError(
            prefix,
            "one direct static sampling branch",
            "ambiguous",
        )
    match branches[0].body[0]:
        case ast.Return(value=ast.Tuple(elts=[temperature, body])):
            return _numbers(
                bindings,
                temperature,
                body,
                _resolve_name(bindings, "FIX_MAX_TOKENS"),
                prefix,
            )
        case _:
            raise SourceParityError(prefix, "direct static sampling return", "dynamic")


def config_values(module: ast.Module) -> SourceValues:
    """Read the static instruct-general product preset."""
    bindings = _bindings(module)
    presets = _mapping(
        bindings,
        _resolve_name(bindings, "SAMPLING_PRESETS"),
        "presets",
    )
    subject = "instruct_general"
    preset = _mapping(
        bindings,
        _mapping_value(presets, subject, "presets"),
        subject,
    )
    return _numbers(
        bindings,
        _mapping_value(preset, "temperature", subject),
        _mapping_value(preset, "extra_body", subject),
        _resolve_name(bindings, "FIX_MAX_TOKENS"),
        subject,
    )


def _bindings(module: ast.Module) -> dict[str, list[ast.expr]]:
    bindings: dict[str, list[ast.expr]] = {}
    for statement in module.body:
        match statement:
            case ast.AnnAssign(target=ast.Name(id=name), value=value) if value:
                bindings.setdefault(name, []).append(value)
            case ast.Assign(targets=[ast.Name(id=name)], value=value):
                bindings.setdefault(name, []).append(value)
            case _:
                continue
    return bindings


def _resolve_name(
    bindings: dict[str, list[ast.expr]],
    name: str,
    seen: tuple[str, ...] = (),
) -> ast.expr:
    matches = bindings.get(name, [])
    if len(matches) != 1 or name in seen:
        observed = "ambiguous" if len(matches) > 1 else "missing or cyclic"
        raise SourceParityError(name, "one static assignment", observed)
    return _resolve_expression(bindings, matches[0], (*seen, name))


def _resolve_expression(
    bindings: dict[str, list[ast.expr]],
    expression: ast.expr,
    seen: tuple[str, ...],
) -> ast.expr:
    match expression:
        case ast.Name(id=name):
            return _resolve_name(bindings, name, seen)
        case ast.Call(func=ast.Name(id="dict"), args=[value], keywords=[]):
            return _resolve_expression(bindings, value, seen)
        case _:
            return expression


def _number(
    bindings: dict[str, list[ast.expr]],
    expression: ast.expr,
    subject: str,
) -> float:
    resolved = _resolve_expression(bindings, expression, ())
    match resolved:
        case ast.Constant(value=value) if isinstance(
            value,
            int | float,
        ) and not isinstance(value, bool):
            return float(value)
        case _:
            raise SourceParityError(
                subject,
                "static numeric literal",
                ast.unparse(resolved),
            )


def _mapping(
    bindings: dict[str, list[ast.expr]],
    expression: ast.expr,
    subject: str,
) -> dict[str, ast.expr]:
    resolved = _resolve_expression(bindings, expression, ())
    match resolved:
        case ast.Dict(keys=keys, values=values):
            result: dict[str, ast.expr] = {}
            for key, value in zip(keys, values, strict=True):
                if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
                    raise SourceParityError(
                        subject,
                        "static string dictionary keys",
                        "dynamic",
                    )
                if key.value in result:
                    raise SourceParityError(
                        subject,
                        "unique static dictionary keys",
                        "ambiguous",
                    )
                result[key.value] = value
            return result
        case _:
            raise SourceParityError(
                subject,
                "static dictionary assignment",
                ast.unparse(resolved),
            )


def _mapping_value(mapping: dict[str, ast.expr], name: str, subject: str) -> ast.expr:
    try:
        return mapping[name]
    except KeyError as error:
        raise SourceParityError(subject, f"required field {name}", "missing") from error


def _numbers(
    bindings: dict[str, list[ast.expr]],
    temperature: ast.expr,
    body: ast.expr,
    budget: ast.expr,
    subject: str,
) -> SourceValues:
    values = _mapping(bindings, body, subject)
    return (
        _number(bindings, temperature, subject),
        _number(bindings, _mapping_value(values, "top_p", subject), subject),
        _number(bindings, _mapping_value(values, "top_k", subject), subject),
        _number(bindings, _mapping_value(values, "min_p", subject), subject),
        _number(bindings, _mapping_value(values, "presence_penalty", subject), subject),
        _number(
            bindings,
            _mapping_value(values, "repetition_penalty", subject),
            subject,
        ),
        _number(bindings, budget, subject),
    )
