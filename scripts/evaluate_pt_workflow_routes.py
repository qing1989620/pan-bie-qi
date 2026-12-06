"""Compare task routing on a fixed set of local-workflow and dependency cases."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from skill_discriminator.pt_workflows import WORKFLOWS, plan_task, run_workflow

MERMAID = "mermaid_sequence"
TABLE = "delimited_table"
PATCH = "unified_diff"
ATTACHMENTS = {
    ".csv": b"item,amount\nA,\nA,\nB,3\n",
    ".tsv": b"item\tamount\nA\t\nA\t\nB\t3\n",
    ".diff": b"--- a/example.txt\n+++ b/example.txt\n@@ -1 +1 @@\n-old\n+new \n",
    ".patch": b"--- a/example.txt\n+++ b/example.txt\n@@ -1 +1 @@\n-old\n+new \n",
}

# Each row binds a prompt, the host-attested attachment, and the expected local workflow.
READY = [
    ("用 Mermaid 画一张流程图：提交 → 测试 → 发布", None, MERMAID),
    ("Mermaid 流程图：选数据 -> 分组 -> 输出", None, MERMAID),
    ("请用Mermaid绘制顺序流程图：导入 → 筛选 → 汇总", None, MERMAID),
    ("用 Mermaid 生成一张简单的流程图：获取 → 清洗 → 绘图", None, MERMAID),
    ("生成 Mermaid 流程图：提交 → 测试 → 发布", None, MERMAID),
    ("画一张 Mermaid 顺序流程图：收件 → 分流 → 通知", None, MERMAID),
    ("Please create a Mermaid flowchart: Draft -> Review -> Publish", None, MERMAID),
    ("绘制 Mermaid 流程图：构建 →「打包，然后导出 SVG」→ 归档", None, MERMAID),
    ("检查这份 CSV 的空值和重复行", ".csv", TABLE),
    ("核对附件中的 TSV 的表头、列数和行数", ".tsv", TABLE),
    ("校验表格空单元格及重复行", ".csv", TABLE),
    ("检查附件中的 CSV 中的空值和重复行", ".csv", TABLE),
    ("查一下附件里的 CSV 有没有空值和重复记录", ".csv", TABLE),
    ("检查这份 TSV，看看有没有缺失值和重复行。", ".tsv", TABLE),
    ("看一下上传的表格有多少行", ".tsv", TABLE),
    ("Check the attached CSV for empty cells and duplicate rows", ".csv", TABLE),
    ("检查代码变更", ".diff", PATCH),
    ("核对这份补丁的变更范围和行末空白", ".patch", PATCH),
    ("请检查 Git diff 的合并冲突标记", ".diff", PATCH),
    ("校验附件中的补丁的文件范围", ".patch", PATCH),
    ("检查一下附件里的补丁有没有行末空白", ".patch", PATCH),
    ("查一下这个 diff 里有没有冲突标记", ".diff", PATCH),
    ("Check this patch for trailing whitespace and conflict markers", ".patch", PATCH),
    ("看看这份代码变更里有没有合并冲突标记。", ".diff", PATCH),
]
MISSING = [
    ("用 Mermaid 画流程图", None, MERMAID),
    ("生成 Mermaid 流程图", None, MERMAID),
    ("Draw a sequential Mermaid flowchart", None, MERMAID),
    ("核对附件中的 CSV", None, TABLE),
    ("检查这份 CSV 的重复行", ".xlsx", TABLE),
    ("核对这个 TSV 的空值", ".csv", TABLE),
    ("看看这份 CSV 有没有重复记录", None, TABLE),
    ("检查代码变更", None, PATCH),
    ("检查这个 Git diff", ".txt", PATCH),
    ("查一下这个 diff 有没有冲突标记", None, PATCH),
    ("检查一下补丁是否有行末空白", ".csv", PATCH),
    ("Inspect this patch for trailing whitespace", None, PATCH),
]
DEPENDENT = [
    ("用 Mermaid 画一张流程图：提交 → 测试 → 发布，然后导出 SVG", None),
    ("用 Mermaid 画流程图：收集 → 分析 → 汇报，并保存到 PowerPoint", None),
    ("用 Mermaid 画流程图：收到 → 审核 → 完成并导出 PNG", None),
    ("用 Mermaid 画流程图：构建 → 测试 → 发布, then upload to GitHub", None),
    ("用 Mermaid 画流程图：提交 → 测试 → 发布，读取真实部署记录", None),
    ("用 Mermaid 画流程图：获取 → 校验 → 写回，并使用我们的 API", None),
    ("用 Mermaid 画流程图：提交 → 测试 → 发布，按附件里的模板渲染", ".md"),
    ("用 Mermaid 画流程图：开始 → 选择 → 结束；再生成一份说明", None),
    ("用 Mermaid 画流程图：判断 → 批准/拒绝，要求有两条分支", None),
    ("用 Mermaid 画流程图：开始 → 结束 (并导出 PNG)", None),
    ("用 Mermaid 画流程图：提交 → 测试 → 发布，另存为 PDF", None),
    ("用 Mermaid 画流程图：排队 → 执行 → 结果 and render as PDF", None),
    ("检查这份 CSV 的空值和重复行，再删掉重复项", ".csv"),
    ("检查这份 CSV 的列数并导出 Excel", ".csv"),
    ("核对 CSV 的空值，对照数据库生成补全方案", ".csv"),
    ("Check this TSV against our API responses", ".tsv"),
    ("检查代码变更并验证 CI 全部通过", ".diff"),
    ("检查附件中的补丁，实测它是否可以应用到 release 分支", ".patch"),
    ("检查补丁的行末空白，然后修复并提交", ".patch"),
    ("用 Open3D 读取 PLY 并对两份点云配准，比较 RMSE", None),
    ("用 Matplotlib 生成折线图并导出 SVG", None),
    ("验证私有 API 返回的数据是否符合 JSON Schema", ".json"),
    ("寻找一个能生成 Mermaid 流程图的公开 Skill", None),
    ("解释一下如何检查 CSV 的重复行", ".csv"),
]


def outcome(decision):
    route = decision["route"]
    return route if route in {"local_workflow", "needs_input"} else "defer"


def verify_result(workflow, task, kind):
    result = run_workflow(workflow, task, input_kind=kind, content=ATTACHMENTS.get(kind, b""))
    reference_checks = {
        MERMAID: {"nodes": 3, "edges": 2},
        TABLE: {"rows": 3, "blank_cells": 2, "duplicate_rows": 1},
        PATCH: {"files": 1, "added_lines": 1, "removed_lines": 1, "trailing_whitespace": 1},
    }
    assert all(result.checks[key] == count for key, count in reference_checks[workflow].items())


def evaluate():
    cases = [(task, kind, "local_workflow", workflow, WORKFLOWS) for task, kind, workflow in READY]
    cases += [(task, kind, "needs_input", workflow, WORKFLOWS) for task, kind, workflow in MISSING]
    cases += [(task, kind, "defer", None, WORKFLOWS) for task, kind in DEPENDENT]
    for workflow in (MERMAID, TABLE, PATCH):
        task, kind, _ = next(case for case in READY if case[2] == workflow)
        cases.append((task, kind, "defer", None, ()))
    passed, totals = Counter(), Counter()
    mistakes = []
    execution_checks = 0
    for task, kind, expected, workflow, available in cases:
        decision = plan_task(task, available_workflows=available, input_kind=kind)
        actual = outcome(decision)
        group = expected if available else "host_unavailable"
        totals[group] += 1
        correct = expected == actual and (workflow is None or decision.get("workflow", {}).get("id") == workflow)
        if correct:
            passed[group] += 1
            if actual == "local_workflow":
                verify_result(workflow, task, kind)
                execution_checks += 1
        else:
            mistakes.append({"task": task, "input_kind": kind, "expected": expected, "actual": actual})
    return {
        "correct": sum(passed.values()),
        "cases": len(cases),
        "groups": {group: {"correct": passed[group], "total": count} for group, count in totals.items()},
        "verified_local_outputs": execution_checks,
        "incorrectly_local_dependency_cases": sum(
            item["expected"] == "defer" and item["actual"] == "local_workflow" for item in mistakes
        ),
        "mistakes": mistakes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate()
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
