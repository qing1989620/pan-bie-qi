"""Replay the legacy untyped and new typed evidence rules on identical files.

Run under the source checkout (PYTHONPATH=src). Only fetch pinned public text.
This diagnostic checks textual matching, not complete recommendations.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import time

from skill_discriminator import pt
from skill_discriminator.pt_retrieval import Task, plan

A = "https://github.com/anthropics/knowledge-work-plugins/tree/cda82fc853026cda5cfac488ea6d931cf5c89859/data/skills/"
K = "https://github.com/K-Dense-AI/scientific-agent-skills/tree/e4e38c16181e688f379e7fbe287a9fae882b447d/skills/"
CASES = [
    (A + "explore-data", "exploration"),
    (A + "analyze", "exploration"),
    (K + "exploratory-data-analysis", "exploration"),
    (A + "data-visualization", "related"),
    (A + "validate-data", "related"),
    (A + "statistical-analysis", "related"),
    (K + "statistical-analysis", "related"),
    ("https://github.com/aj-geddes/useful-ai-prompts/tree/3f5182cfd739fc113f4af5244a1cf342ad7f7911/skills/exploratory-data-analysis", "exploration"),
]


def replay(case):
    url, category = case
    source = pt.source_import.import_link(url, overview_only=True, deadline=time.monotonic() + 50)
    files = source["package"]["files"]
    raw = files["SKILL.md"]
    doc = pt.document(url, raw, url.rsplit("/", 1)[1])
    q = "数据分析"
    # The 1.9.3 planner emitted no structured requirements for this request.
    # Its lexical fallback remains available for untyped tasks in 1.9.4.
    result = {"url": url, "category": category, "sha256": hashlib.sha256(raw.encode()).hexdigest()}
    for label, task in [("untyped", Task(q, (), (q,), q)), ("typed", plan(q))]:
        matches, _ = pt._task_fit(task, doc, files, source["source"])
        result[label] = [m["evidence"]["url"] for m in matches]
    return result


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(replay, CASES))
    print(json.dumps({"task": "数据分析", "cases": rows}, ensure_ascii=False, indent=2))
