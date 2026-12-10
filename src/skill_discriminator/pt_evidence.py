"""Bind compound task evidence to a workflow in a skill document."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .profile import HEADING
from .pt_retrieval import PLOT_TOOLS, PLOT_TYPES, Requirement

EXCLUSION = re.compile(
    r"not support(?:ed)?|cannot|doesn't support|not for|do not use for|no ocr|不支持|无法|不适用|不能", re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"(?<=[.!?])(?:[*_'\"”)]{0,3})\s+|[。！？；;]\s*")
_SHARED_HEADING = re.compile(
    r"overview|purpose|when to use(?: this skill)?|(?:critical |general )?rules|do|"
    r"(?:output|export) (?:formats?|requirements)|(?:(?:the|common|shared) )?primitives|"
    r"概述|用途|适用范围|通用规则|输出(?:格式|要求)"
)
_NEGATIVE_HEADING = re.compile(
    r"(?:anti[- ]?patterns?|bad|do not use|not (?:when )?to use|avoid)\b|反例|不适用|禁用"
)
_AUTHORING_TOOLS = re.compile(
    r"\b(?:" + "|".join(map(re.escape, (*PLOT_TOOLS, "D3", "Bokeh", "ggplot2", "Mermaid", "PlantUML"))) + r")\b",
    re.IGNORECASE,
)
_UI_TOOLS = re.compile(r"\b(?:React(?:JS)?|Vue(?:[.]js)?|Svelte|Angular)\b", re.IGNORECASE)
_DEPLOYMENT_TOOLS = re.compile(r"\b(?:Docker[- ]Compose|Kubernetes|Helm)\b", re.IGNORECASE)
_PLOT_KINDS = re.compile("|".join(pattern for pattern, _, _ in PLOT_TYPES), re.IGNORECASE)
_PLOT_PREFIXES = tuple(f"{tool.casefold()}_" for tool in PLOT_TOOLS)


@dataclass(frozen=True)
class Claim:
    line: int
    text: str
    section: tuple[int, ...]
    headings: tuple[str, ...]
    synopsis: bool = False


def scoped_claims(rows: list[tuple[int, str]], header_lines: int) -> list[Claim]:
    sections = []
    path = headings = ()
    excluded = False
    claims = []
    for number, text in rows:
        heading = HEADING.match(text)
        if heading:
            level = len(text) - len(text.lstrip("#"))
            title = re.sub(r"^[^\w]+|[ #*]+$", "", heading[1]).casefold()
            while sections and sections[-1][0] >= level:
                sections.pop()
            sections.append((level, number, title))
            # A general rule inherits its parent workflow rather than forming a new branch.
            path = tuple(line for _, line, name in sections if not _SHARED_HEADING.fullmatch(name))
            headings = tuple(name for _, _, name in reversed(sections))
            excluded = any(_NEGATIVE_HEADING.match(name) for name in headings)
            continue
        if not excluded:
            claims.extend(
                Claim(number, clause, path, headings, synopsis=number <= header_lines)
                for clause in _SENTENCE_END.split(text) if clause
            )
    return claims


def _scope_applies(requested: re.Pattern, alternatives: re.Pattern, contexts: tuple[str, ...]) -> bool:
    nearest = next((part for part in contexts if alternatives.search(part)), "")
    return not nearest or bool(requested.search(nearest))


def _compose(
    operations: dict[tuple[int, ...], int],
    outputs: dict[tuple[int, ...], int],
) -> tuple[int, int] | None:
    for section, operation in operations.items():
        if section in outputs:
            return operation, outputs[section]
    # An ancestor's claim may apply to its descendants, never to a sibling branch.
    for rows, ancestors, reverse in ((operations, outputs, False), (outputs, operations, True)):
        for section, number in rows.items():
            for length in range(len(section) - 1, -1, -1):
                inherited = ancestors.get(section[:length])
                if inherited is not None:
                    return (inherited, number) if reverse else (number, inherited)
    return None


def paired_evidence(item: Requirement, claims: list[Claim], synopsis: str) -> tuple[int, int] | None:
    """Find two source lines in one documented scope, preferring a single complete claim."""
    alternatives = {
        "frontend": _UI_TOOLS,
        "postgres_compose": _DEPLOYMENT_TOOLS,
    }.get(item.id, _AUTHORING_TOOLS)
    plot = item.id.startswith(_PLOT_PREFIXES)
    operations, outputs = {}, {}
    synopsis_operation = None
    for claim in claims:
        if EXCLUSION.search(claim.text):
            continue
        contexts = (claim.text, *claim.headings)
        if item.context and (
            not any(item.context.search(part) for part in (*contexts, synopsis))
            or not _scope_applies(item.context, alternatives, contexts)
        ):
            continue
        if plot and not _scope_applies(item.evidence, _PLOT_KINDS, contexts):
            continue
        operation = item.evidence.search(claim.text)
        output = item.output.search(claim.text)
        if operation and output:
            return claim.line, claim.line
        if operation:
            if claim.synopsis:
                synopsis_operation = synopsis_operation or claim.line
            else:
                operations.setdefault(claim.section, claim.line)
        if output:
            outputs.setdefault(claim.section, claim.line)
    # Once the body names an operation, use its scope to interpret the description.
    if not operations and synopsis_operation is not None:
        operations[()] = synopsis_operation
    return _compose(operations, outputs)
