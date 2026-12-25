"""Bind compound task evidence to a workflow in a skill document."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .profile import HEADING
from .pt_retrieval import PLOT_TOOLS, PLOT_TYPES, Requirement

EXCLUSION = re.compile(
    r"not support(?:ed)?|cannot|doesn't support|not for|do not use for|no ocr|不支持|无法|不适用|不能", re.IGNORECASE,
)
_SENTENCE_END = re.compile(
    r"(?<!\be\.g\.)(?<!\bi\.e\.)(?<=[.!?])[*_'\"”)]{0,3}\s+|[。！？；;]\s*"
    r"|[,，]\s*(?=(?:while|whereas|but|never|do not|only)\b|但|而)", re.IGNORECASE,
)
_SETEXT = re.compile(r"=+|-+")
_SHARED_HEADING = re.compile(
    r"overview|purpose|when to use(?: this skill)?|(?:critical |general )?rules|do|"
    r"(?:output|export) (?:formats?|requirements)|(?:(?:the|common|shared) )?primitives|"
    r"(?:saving|exporting) (?:charts?|plots?|figures?)|"
    r"概述|用途|适用范围|通用规则|输出(?:格式|要求)"
)
_NEGATIVE_HEADING = re.compile(
    r"(?:anti[- ]?patterns?|bad|do not use|(?:when )?not to use|avoid|unsupported|out of scope)\b"
    r"|反例|不适用|禁用"
)
_NEGATIVE_CLAIM = re.compile(
    r"\b(?:never|do not|must not|not (?:supported|available)|unsupported|cannot)\b|不得|禁止|不支持",
    re.IGNORECASE,
)
_NON_OFFER = re.compile(
    r"\b(?:(?:does|did|can|will|should) not|doesn['’]t|won['’]t|not intended for|"
    r"out of scope|use (?:another|a different) skill|refer to (?:another|a different) skill)\b"
    r"|不提供|不用于|不具备|请改用|请使用其他|不包含",
    re.IGNORECASE,
)


def positive_claim(text: str) -> bool:
    """A match in a denial or referral is not affirmative evidence."""
    text = re.sub(
        r"\b(?:does not|doesn['’]t|do not) (?:require|need) (?:an? )?(?:network|internet)(?: access| connection)?\b",
        " ", text, flags=re.I,
    )
    return not (EXCLUSION.search(text) or _NEGATIVE_CLAIM.search(text) or _NON_OFFER.search(text))


_DENIED_AUTHORING = re.compile(
    r"\b(?:never|do not|must not|cannot)\s+(?:generate|create|draw|write|author)\b|(?:禁止|不得|不能)(?:生成|绘制|编写)",
    re.IGNORECASE,
)
_ARTIFACT_FORMAT = re.compile(r"\b(?:SVG|PNG|HTML|PDF|JPE?G|WebP|EPS|GIF|TIFF?)\b", re.IGNORECASE)
_OUTPUT_ONLY = re.compile(
    r"\b(?:export|save|output|write|render|format)\w*\b.{0,40}\bonly\b|\bonly\b.{0,28}"
    r"\b(?:export|save|output|write|render|format)\w*\b|仅(?:支持|限).{0,30}(?:导出|输出|保存)",
    re.IGNORECASE,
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
    in_description: bool


_BOLD_TITLE = re.compile(r"(\*\*|__)([^*_。！？.!?]{1,72})\1[:：]?")


_BRANCH = re.compile(
    r"(?i)(workflow|pipeline|method|procedure|option|alternative|variant|scenario|流程|方法|方案|选项)"
    r"\s*[-#:]?\s*([a-z]|[0-9]+|[一二三四五六七八九十]+)[:：]?"
)


def _peer_titles(rows: list[tuple[int, str]], header_lines: int) -> dict[int, str]:
    """Split explicitly indexed alternatives only when a sibling exists."""
    titles = {}
    groups = {}
    for index, (number, text) in enumerate(rows):
        if number <= header_lines:
            continue
        if HEADING.match(text) or _SETEXT.fullmatch(text):
            groups.clear()
            continue
        label = _BOLD_TITLE.fullmatch(text)
        if not label or index + 1 == len(rows):
            continue
        branch = _BRANCH.fullmatch(label[2].strip())
        if not branch or _SETEXT.fullmatch(rows[index + 1][1]):
            continue
        family, identifier = branch[1].casefold(), branch[2].casefold()
        first, lines = groups.setdefault(family, (identifier, {}))
        lines[number] = label[2]
        if next(iter(lines)) in titles:
            titles[number] = label[2]
        elif identifier != first:
            titles.update(lines)
    return titles


def scoped_claims(rows: list[tuple[int, str]], header_lines: int) -> list[Claim]:
    sections = []
    path = headings = ()
    excluded = False
    claims = []
    peer_titles = _peer_titles(rows, header_lines)
    underline_line = None
    for index, (number, text) in enumerate(rows):
        if number == underline_line:
            continue
        heading = HEADING.match(text)
        following = rows[index + 1] if index + 1 < len(rows) else (0, "")
        setext = (number > header_lines and following[0] == number + 1 and not text.startswith(("-", ">", "|", "*"))
                  and _SETEXT.fullmatch(following[1]))
        if heading:
            level = len(text) - len(text.lstrip("#"))
            heading_text = heading[1]
        elif setext:
            level = 1 if following[1].startswith("=") else 2
            heading_text = text
            underline_line = following[0]
        elif number in peer_titles:
            level = 7
            heading_text = peer_titles[number]
        else:
            heading_text = ""
        if heading_text:
            title = re.sub(r"^[^\w]+|[ #*]+$", "", heading_text).casefold()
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
                Claim(number, clause, path, headings, in_description=number <= header_lines)
                for clause in _SENTENCE_END.split(text) if clause
            )
    return claims


def _scope_applies(requested: re.Pattern, alternatives: re.Pattern, contexts: tuple[str, ...]) -> bool:
    nearest = next((part for part in contexts if alternatives.search(part)), "")
    return not nearest or bool(requested.search(nearest))


def _mentions_requested_scope(
    item: Requirement, alternatives: re.Pattern, plot: bool, contexts: tuple[str, ...],
) -> bool:
    return ((not item.context or _scope_applies(item.context, alternatives, contexts))
            and (not plot or _scope_applies(item.evidence, _PLOT_KINDS, contexts)))


def _denies_format(artifact: str, text: str) -> bool:
    formats = {name.casefold().replace("jpeg", "jpg") for name in _ARTIFACT_FORMAT.findall(text)}
    if not formats:
        return False
    if artifact.replace("jpeg", "jpg") not in formats:
        return bool(_OUTPUT_ONLY.search(text))
    name = "jpe?g" if artifact in {"jpg", "jpeg"} else re.escape(artifact)
    return bool(re.search(
        rf"\b{name}\b.{{0,24}}\b(?:not supported|not available|unsupported)\b"
        rf"|\b(?:no|unsupported|does not support)\s+{name}\b"
        rf"|\b(?:never|do not|must not|cannot)\s+(?:export|save|write|render|output)\b.{{0,40}}\b{name}\b"
        rf"|(?:不支持|禁止|不得|不能).{{0,12}}\b{name}\b",
        text, re.IGNORECASE,
    ))


def _within_restriction(section: tuple[int, ...], restrictions: set[tuple[int, ...]]) -> bool:
    return any(section[:length] in restrictions for length in range(len(section) + 1))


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
    description_operation = description_output = None
    description_pair = None
    directly_matched = {}
    restrictions = set()
    for claim in claims:
        contexts = (claim.text, *claim.headings)
        if item.context and not any(item.context.search(part) for part in (*contexts, synopsis)):
            continue
        if not _mentions_requested_scope(item, alternatives, plot, contexts):
            continue
        denies_format = item.artifact_format and _denies_format(item.artifact_format, claim.text)
        denies_authoring = (
            item.id in {"mermaid", "plantuml"}
            and _DENIED_AUTHORING.search(claim.text)
            and item.output.search(claim.text)
        )
        if not claim.in_description and (denies_format or denies_authoring):
            restrictions.add(claim.section)
            continue
        if not positive_claim(claim.text):
            continue
        operation = item.evidence.search(claim.text)
        output = item.output.search(claim.text)
        if output and not _mentions_requested_scope(item, alternatives, plot, (output[0],)):
            output = None
        if claim.in_description:
            if operation and output and description_pair is None:
                description_pair = (claim.line, claim.line)
            if operation and description_operation is None:
                description_operation = claim.line
            if output and description_output is None:
                description_output = claim.line
            continue
        if operation and output:
            directly_matched.setdefault(claim.section, claim.line)
        if operation:
            operations.setdefault(claim.section, claim.line)
        if output:
            outputs.setdefault(claim.section, claim.line)

    for section, number in directly_matched.items():
        if not _within_restriction(section, restrictions):
            return number, number
    if restrictions:
        operations = {scope: line for scope, line in operations.items() if not _within_restriction(scope, restrictions)}
        outputs = {scope: line for scope, line in outputs.items() if not _within_restriction(scope, restrictions)}
    pair = _compose(operations, outputs)
    if pair or restrictions:
        return pair
    if description_pair:
        return description_pair
    # A description can fill an unstated role. It cannot join two separate body procedures.
    if not operations and description_operation is not None:
        operations[()] = description_operation
    if not outputs and description_output is not None:
        outputs[()] = description_output
    return _compose(operations, outputs)
