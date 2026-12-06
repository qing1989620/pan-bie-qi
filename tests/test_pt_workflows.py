import pytest
from fastapi.testclient import TestClient

from skill_discriminator.api import create_app
from skill_discriminator.pt_workflows import MAX_INPUT_BYTES, WORKFLOWS, plan_task, run_workflow


FLOW = "用 Mermaid 画一张流程图：检出代码 → 运行测试 → 发布"
TABLE = "检查这份 CSV 的空值和重复行"
PATCH = "检查代码变更"


@pytest.mark.parametrize(("task", "input_kind", "expected"), [
    (FLOW, None, "local_workflow"),
    ("用 Mermaid 画流程图", None, "needs_input"),
    (TABLE, ".csv", "local_workflow"),
    (TABLE, ".xlsx", "needs_input"),
    (PATCH, None, "needs_input"),
    (PATCH, ".diff", "local_workflow"),
    ("解释一下如何检查 CSV", ".csv", "standard"),
    (FLOW + "；然后把图发到服务器", None, "check_requirements"),
    ("读取两份 PLY 点云并配准，对比误差", None, "check_requirements"),
])
def test_route_requires_exact_task_and_host_input(task, input_kind, expected):
    assert plan_task(task, available_workflows=WORKFLOWS, input_kind=input_kind)["route"] == expected


def test_task_plan_api_never_assumes_a_host_can_run_a_workflow():
    with TestClient(create_app()) as client:
        path = "/api/discriminator/task-plan"
        assert client.post(path, json={"task": FLOW}).json()["route"] == "check_requirements"
        result = client.post(path, json={"task": FLOW, "available_workflows": ["mermaid_sequence"]}).json()
        assert result["route"] == "local_workflow"
        assert result["workflow"]["version"] == 1


def test_task_plan_cannot_return_credentials_as_requirements():
    credential = "sk-" + "a" * 32
    with TestClient(create_app()) as client:
        response = client.post("/api/discriminator/task-plan", json={
            "task": "Use " + chr(96) + credential + chr(96) + " to greet.",
        })
    assert response.status_code == 200
    assert credential not in response.text
    assert response.json()["requirements"] == []


@pytest.mark.parametrize("tail", [
    "，然后导出 SVG",
    "后请保存为 PNG",
    "并输出 PDF",
    "并把图片上传到云盘",
    "并在右边加一个图例",
    " 另存为 SVG",
    " 要求保留泳道",
    " 不用给代码 只要 PNG",
    "还需导出为PNG",
    " 请附 PNG",
    " 用左右布局",
    "（渲染为图片）",
    " and render as PDF",
    ". Export to PDF",
    " & export to PDF",
    " as a PNG",
    " in SVG format",
    " (SVG output only)",
    " (render to PNG)",
    " with a legend",
])
def test_mermaid_cannot_consume_an_extra_deliverable_as_a_step(tail):
    task = FLOW + tail
    decision = plan_task(task, available_workflows=WORKFLOWS)
    assert decision["route"] == "check_requirements"
    assert "workflow" not in decision
    with pytest.raises(ValueError, match="处理范围"):
        run_workflow("mermaid_sequence", task)


def test_quoted_mermaid_label_is_kept_as_diagram_content():
    task = "生成 Mermaid 流程图：构建 R&D v1.2.0 → 「归档，然后导出 PDF」 → 通知"
    diagram = run_workflow("mermaid_sequence", task)
    assert diagram.checks == {"nodes": 3, "edges": 2}
    source = diagram.artifact[1].decode()
    assert 'S1["构建 R&D v1.2.0"]' in source
    assert 'S2["归档，然后导出 PDF"]' in source


def test_named_table_format_requires_matching_input():
    task = "查一下这份 TSV 有没有空值和重复行"
    decision = plan_task(task, available_workflows=WORKFLOWS, input_kind=".csv")
    assert decision["route"] == "needs_input"
    assert "TSV" in decision["reason"]
    with pytest.raises(ValueError, match="TSV"):
        run_workflow("delimited_table", task, input_kind=".csv", content=b"a,b\n1,\n")
    assert run_workflow("delimited_table", task, input_kind=".tsv", content=b"a\tb\n1\t\n").checks["blank_cells"] == 1


def test_local_workflows_return_checked_artifacts_and_measurements():
    diagram = run_workflow("mermaid_sequence", FLOW)
    assert diagram.checks == {"nodes": 3, "edges": 2}
    assert diagram.artifact[1].decode() == (
        'flowchart TD\n    S1["检出代码"]\n    S2["运行测试"]\n    S3["发布"]\n'
        '    S1 --> S2\n    S2 --> S3\n'
    )
    table = run_workflow("delimited_table", TABLE, input_kind=".csv", content=b"a,b\n1,\n1,\n2\n")
    assert table.checks == {"rows": 3, "columns": 2, "blank_cells": 2, "duplicate_rows": 1,
                            "irregular_rows": 1, "blank_headers": 0, "repeated_headers": 0}
    patch = run_workflow("unified_diff", PATCH, input_kind=".diff",
                         content=b"--- a/demo.py\n+++ b/demo.py\n@@ -1 +1,2 @@\n-old\n+new \n+<<<<<<< HEAD\n")
    assert patch.checks == {"files": 1, "added_lines": 2, "removed_lines": 1,
                            "trailing_whitespace": 1, "conflict_markers": 1}


@pytest.mark.parametrize(("task", "workflow", "kind", "data"), [
    (TABLE, "delimited_table", ".csv", b"a" * (MAX_INPUT_BYTES + 1)),
    (TABLE, "delimited_table", ".csv", b'a,b\n1,"incomplete'),
    (PATCH, "unified_diff", ".diff", b"--- a/x\n+++ b/x\n@@ -1 +1 @@\n-old\n"),
    (PATCH, "unified_diff", ".diff", b"--- a/x\n+++ b/x\n@@ -1 +1 @@\n-old\n+new\n--- a/y\n+++ b/y\n"),
])
def test_invalid_inputs_cannot_produce_a_verified_receipt(task, workflow, kind, data):
    with pytest.raises(ValueError):
        run_workflow(workflow, task, input_kind=kind, content=data)
