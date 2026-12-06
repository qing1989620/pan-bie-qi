"""Portable task routing and bounded local workflows for PT hosts."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import asdict, dataclass

from .inspection import clean
from .pt_retrieval import plan

MAX_INPUT_BYTES = 1024 * 1024
TABLE_INPUTS = frozenset({".csv", ".tsv"})
PATCH_INPUTS = frozenset({".diff", ".patch"})
_POLITE = r"(?:(?:请\s*帮我|请|帮我|please\s+)\s*)?"
_DRAW = r"(?:画(?:出)?|生成|绘制|制作)"
_DIAGRAM = r"(?:简单的?|顺序)?\s*流程图"
_CHECK = r"(?:(?:核对|检查(?:一下)?|校验|查一下|看一下|看看)\s*|(?:check|inspect)\s+)"
_ATTACHED = r"(?:(?:附件(?:中|里)?的?|这[份张个]|上传的)\s*|(?:the|this)\s+(?:attached\s+)?|attached\s+)?"
_CHECK_ITEM = (
    r"\s*(?:中的|里的?|[的中：:，,、]|和|及|与|以及|for\b|and\b)?\s*"
    r"(?:(?:看看|看一下)?(?:有没有|是否有|是否存在|有无))?\s*"
)
_END = r"[。.！!？?]?"
_FLOW = re.compile(
    _POLITE + rf"(?:用\s*Mermaid\s*{_DRAW}\s*(?:一[张份个])?\s*{_DIAGRAM}"
    rf"|(?:{_DRAW}\s*)?(?:一[张份个])?\s*Mermaid\s*{_DIAGRAM}"
    r"|(?:draw|generate|create)\s+(?:a\s+)?(?:simple\s+|sequential\s+)?Mermaid\s+flowchart)"
    r"(?:\s*[：:]\s*(?P<steps>[^\r\n]+))?" + _END,
    re.I,
)
_TABLE = re.compile(
    _POLITE + _CHECK + _ATTACHED + r"(?P<format>CSV|TSV|表格)(?:\s*(?:文件|file\b))?"
    rf"(?:{_CHECK_ITEM}(?:空值|空单元格|缺失值|重复行|重复记录|列数|行数|表头|(?:有)?多少[行列]"
    r"|empty cells?|missing values?|duplicate rows?|row count|column count|headers?)){0,6}" + _END, re.I,
)
_PATCH = re.compile(
    _POLITE + _CHECK + _ATTACHED + r"(?:代码变更|(?:Git\s+)?diff|补丁|patch)(?:\s*(?:文件|file\b))?"
    rf"(?:{_CHECK_ITEM}(?:变更范围|文件范围|行末空白|(?:合并)?冲突标记"
    r"|trailing whitespace|(?:merge )?conflict markers?)){0,4}" + _END, re.I,
)
_STEPS = re.compile(r"\s*(?:→|->)\s*")
_LABEL = re.compile(r"""[\w ()（）/,.，·+&:'\-]{1,56}""", re.UNICODE)
_QUOTES = {"「": "」", "“": "”", '"': '"'}
_FOLLOW_ON_ACTION = (
    r"导出|另存|保存|渲染|转成|转换|生成|输出|发(?:送|到|给|邮件)|上传|同步|安装|部署|执行|调用|使用|读取|加入|加上|修改"
)
_RENDER_FORMAT = r"(?:SVG|PNG|JPE?G|PDF|PPTX|WebP)"
_EXTRA_REQUEST = re.compile(
    r"[，,]|(?:并(?:且)?|然后|接着|最后|之后|后|再|还(?:要|需(?:要)?)|同时)\s*(?:请\s*)?(?:帮我\s*)?"
    rf"(?:把|将|在|{_FOLLOW_ON_ACTION})"
    rf"|[\s(（]\s*(?:请|要求|需要|必须|只要|只给|只输出|不要|不用|用(?:上下|左右|横向|纵向)|{_FOLLOW_ON_ACTION})"
    r"|(?:\b(?:and(?:\s+then)?|then|also|please)\s+|[.(&]\s*)"
    r"(?:export|render|save|publish|upload|send|push|install|run|deploy|include|convert|open|add|attach)\b"
    rf"|\b(?:as|in)\s+(?:an?\s+)?{_RENDER_FORMAT}\b"
    rf"|\b{_RENDER_FORMAT}\s+(?:output|only|format|file)\b"
    r"|\bwith\s+(?:(?:an?|the)\s+)?(?:legend|title|layout|swimlanes?|colou?rs?)\b",
    re.I,
)
_HUNK = re.compile(r"^@@ -\d{1,9}(?:,(\d{1,9}))? \+\d{1,9}(?:,(\d{1,9}))? @@(?: .*)?$")
_CONFLICT = re.compile(r"^[ \t]*(?:<{7}|\|{7}|={7}|>{7})(?:\s|$)")


@dataclass(frozen=True)
class Workflow:
    id: str
    title: str
    input_hint: str
    version: int = 1


MERMAID = Workflow("mermaid_sequence", "Mermaid 顺序流程图", "请用箭头写出 2 至 20 个步骤，如「提交代码 → 运行测试 → 发布」。")
TABLE = Workflow("delimited_table", "表格结构核对", "请添加一份 UTF-8 或 GB18030 编码的 CSV 或 TSV。")
PATCH = Workflow("unified_diff", "代码补丁检查", "请添加一份 .diff 或 .patch 文件。")
WORKFLOWS = {workflow.id: workflow for workflow in (MERMAID, TABLE, PATCH)}


def _mermaid_steps(value: str) -> tuple[str, ...]:
    segments = _STEPS.split(value.strip().rstrip("。！!？?").rstrip())
    if not 2 <= len(segments) <= 20:
        return ()
    labels = []
    for segment in segments:
        quoted = len(segment) > 1 and _QUOTES.get(segment[0]) == segment[-1]
        label = segment[1:-1].strip() if quoted else segment
        # Commas and follow-on actions are ambiguous outside a quoted label.
        if not _LABEL.fullmatch(label) or (not quoted and _EXTRA_REQUEST.search(label)):
            return ()
        labels.append(label)
    return tuple(labels)


def _task_text(task: str) -> str:
    return re.sub(r"[^\S\r\n]+", " ", task.strip())


@dataclass(frozen=True)
class _LocalTask:
    workflow: Workflow
    input_hint: str
    steps: tuple[str, ...] = ()
    input_kinds: frozenset[str] = frozenset()

    def ready(self, input_kind: str | None) -> bool:
        return bool(self.steps) or input_kind in self.input_kinds


def _local_task(text: str) -> _LocalTask | None:
    if clean(text) != text:
        return None
    flow = _FLOW.fullmatch(text)
    if flow:
        steps = _mermaid_steps(flow["steps"]) if flow["steps"] else ()
        if steps or flow["steps"] is None:
            return _LocalTask(MERMAID, MERMAID.input_hint, steps=steps)
    table = _TABLE.fullmatch(text)
    if table:
        declared = table["format"].casefold()
        if declared in {"csv", "tsv"}:
            return _LocalTask(TABLE, f"请添加一份 UTF-8 或 GB18030 编码的 {declared.upper()}。",
                              input_kinds=frozenset({f".{declared}"}))
        return _LocalTask(TABLE, TABLE.input_hint, input_kinds=TABLE_INPUTS)
    if _PATCH.fullmatch(text):
        return _LocalTask(PATCH, PATCH.input_hint, input_kinds=PATCH_INPUTS)
    return None


def plan_task(task: str, *, available_workflows=(), input_kind: str | None = None) -> dict:
    """Plan from the current task and facts attested by the host, without I/O."""
    text = _task_text(task)
    parsed = plan(clean(text))
    local = _local_task(text)
    requirements = [{"id": item.id, "label": item.label} for item in parsed.requirements]
    if local and local.workflow.id in available_workflows:
        ready = local.ready(input_kind)
        return {
            "route": "local_workflow" if ready else "needs_input",
            "workflow": asdict(local.workflow),
            "reason": f"可使用本机的{local.workflow.title}流程。" if ready else local.input_hint,
            "requirements": requirements,
        }
    needs_check = bool(requirements or local)
    return {
        "route": "check_requirements" if needs_check else "standard",
        "reason": "先核对所需能力和实际运行条件，再决定是否查找公开 Skill。" if needs_check else "",
        "requirements": requirements,
    }


@dataclass(frozen=True)
class WorkflowResult:
    markdown: str
    checks: dict[str, int]
    artifact: tuple[str, bytes] | None = None


def _flowchart(steps: tuple[str, ...]) -> WorkflowResult:
    names = [f"S{index}" for index in range(1, len(steps) + 1)]
    nodes = [f'    {name}["{label}"]' for name, label in zip(names, steps)]
    links = [f"    {before} --> {after}" for before, after in zip(names, names[1:])]
    source = "\n".join(["flowchart TD", *nodes, *links, ""])
    # Check the emitted subset rather than reporting full Mermaid renderer coverage.
    lines = source.splitlines()
    checked_nodes = [re.fullmatch(r'    (S\d+)\["([^"\r\n]+)"\]', line) for line in lines[1:1 + len(steps)]]
    checked_edges = [re.fullmatch(r"    (S\d+) --> (S\d+)", line) for line in lines[1 + len(steps):]]
    if (
        not all(checked_nodes) or not all(checked_edges)
        or [item.groups() for item in checked_nodes] != list(zip(names, steps))
        or [item.groups() for item in checked_edges] != list(zip(names, names[1:]))
    ):
        raise ValueError("流程图节点或连线校验失败。")
    fence = chr(96) * 3
    return WorkflowResult(
        f"已生成 Mermaid 源码，核对了 **{len(nodes)} 个步骤**和 **{len(links)} 条顺序连线**。\n\n"
        f"{fence}mermaid\n{source}{fence}",
        {"nodes": len(nodes), "edges": len(links)},
        ("流程图.mmd", source.encode()),
    )


def _decode(content: bytes) -> str:
    if not content or len(content) > MAX_INPUT_BYTES:
        raise ValueError("本机核对支持大小在 1 MiB 以内的非空文件。")
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            text = content.decode(encoding)
        except UnicodeError:
            continue
        if "\x00" not in text:
            return text
    raise ValueError("请使用 UTF-8 或 GB18030 编码的文本文件。")


def _table(text: str, separator: str) -> WorkflowResult:
    rows = csv.reader(io.StringIO(text, newline=""), delimiter=separator, strict=True)
    try:
        header = next(rows, [])
        if not header:
            raise ValueError("表格第一条记录应为表头。")
        seen = set()
        blanks = duplicates = ragged = count = 0
        for row in rows:
            count += 1
            ragged += len(row) != len(header)
            blanks += sum(not field.strip() for field in row)
            key = tuple(row)
            duplicates += key in seen
            seen.add(key)
    except csv.Error:
        raise ValueError("分隔符、引号或字段长度有误，表格未完成核对。") from None
    headings = [item.strip() for item in header]
    checks = {"rows": count, "columns": len(header), "blank_cells": blanks,
              "duplicate_rows": duplicates, "irregular_rows": ragged,
              "blank_headers": headings.count(""), "repeated_headers": len(headings) - len(set(headings))}
    return WorkflowResult(
        f"已逐行核对表格结构。表头有 **{len(header)} 列**，共有 **{count} 条数据记录**。\n\n"
        f"- 空单元格 {blanks} 个，重复记录 {duplicates} 条，列数不一致 {ragged} 条。\n"
        f"- 空白列名 {checks['blank_headers']} 个，重复列名 {checks['repeated_headers']} 个。\n\n"
        "重复记录按原始字段完全相同计算。空值按已有字段统计。",
        checks,
    )


def _patch(text: str) -> WorkflowResult:
    files = added = deleted = whitespace = conflicts = 0
    remaining: tuple[int, int] | None = None
    has_headers = old_header = file_has_hunk = False
    for line in text.splitlines():
        if remaining is not None and any(remaining):
            if line.startswith("\\ No newline at end of file"):
                continue
            kind = line[:1]
            if kind not in (" ", "+", "-"):
                raise ValueError("补丁的 hunk 行数与声明不符。")
            remaining = (remaining[0] - (kind != "+"), remaining[1] - (kind != "-"))
            if min(remaining) < 0:
                raise ValueError("补丁的 hunk 行数与声明不符。")
            if kind == "+":
                added += 1
                whitespace += line.endswith((" ", "\t"))
                conflicts += bool(_CONFLICT.match(line[1:]))
            deleted += kind == "-"
            continue
        if line.startswith("diff --git "):
            if has_headers and not file_has_hunk:
                raise ValueError("补丁存在缺少 hunk 的文件。")
            has_headers = old_header = file_has_hunk = False
        elif line.startswith("--- "):
            if has_headers and not file_has_hunk:
                raise ValueError("补丁存在缺少 hunk 的文件。")
            old_header, has_headers = True, False
        elif line.startswith("+++ ") and old_header:
            has_headers, old_header = True, False
            file_has_hunk = False
        elif line.startswith("@@"):
            match = _HUNK.fullmatch(line)
            if not has_headers or not match:
                raise ValueError("请提供包含文件头和有效 hunk 的统一格式补丁。")
            if not file_has_hunk:
                files += 1
                file_has_hunk = True
            remaining = tuple(int(total) if total is not None else 1 for total in match.groups())
        elif line.startswith(("+", "-")):
            raise ValueError("补丁存在位于 hunk 范围之外的变更行。")
    if not files or not file_has_hunk or old_header or remaining is None or any(remaining):
        raise ValueError("补丁缺少完整的文件头或 hunk。")
    checks = {"files": files, "added_lines": added, "removed_lines": deleted,
              "trailing_whitespace": whitespace, "conflict_markers": conflicts}
    return WorkflowResult(
        f"已核对补丁。涉及 **{files} 个文本文件**，新增 {added} 行，删除 {deleted} 行。\n\n"
        f"- 新增行中的行末空白 {whitespace} 处，合并冲突标记 {conflicts} 处。\n"
        "- 检查范围为补丁结构和新增文本。",
        checks,
    )


def run_workflow(workflow_id: str, task: str, *, input_kind: str | None = None, content: bytes = b"") -> WorkflowResult:
    """Execute only the local workflow described by the accepted task contract."""
    local = _local_task(_task_text(task))
    if not local or local.workflow.id != workflow_id:
        raise ValueError("任务与本机工作流的处理范围不符。")
    if not local.ready(input_kind):
        raise ValueError(local.input_hint)
    if workflow_id == MERMAID.id:
        return _flowchart(local.steps)
    text = _decode(content)
    if workflow_id == TABLE.id:
        return _table(text, "\t" if input_kind == ".tsv" else ",")
    return _patch(text)
