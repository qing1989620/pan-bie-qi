"""Paired evaluation of task-to-document coverage, using fixed public sources and controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from unittest.mock import patch
from urllib.parse import quote
from urllib.request import urlopen

from skill_discriminator.pt import _task_fit
from skill_discriminator.pt_retrieval import document, plan


CONTRACTS = {
    "matplotlib_scatter": (
        "Create a Matplotlib scatter plot and export it as SVG.",
        "A guide to Matplotlib figures.", "Create scatter plots with Matplotlib.", "Save the result as SVG.",
    ),
    "altair_heatmap": (
        "Create an Altair heatmap and export it as PNG.",
        "A guide to Altair visualizations.", "Create heatmaps with Altair.", "Export the figure as PNG.",
    ),
    "plotly_line": (
        "Create a Plotly line chart and export it as HTML.",
        "A guide to Plotly visualizations.", "Build line charts using Plotly.", "Export the figure as HTML.",
    ),
    "mermaid": (
        "Create a Mermaid flowchart.",
        "Utilities for Mermaid.", "Create flowcharts from a text specification.", "Generate Mermaid source code.",
    ),
    "frontend": (
        "Build a React frontend with keyboard navigation.",
        "A set of React notes.", "Build a React frontend for a dashboard.", "Enable keyboard navigation for controls.",
    ),
    "postgres_compose": (
        "Create a Docker Compose configuration for a local PostgreSQL service.",
        "Docker Compose examples.", "Configure services using Docker Compose.", "Add a PostgreSQL container.",
    ),
}

# Each document is independently retrievable at an immutable revision.
SOURCES = {
    "hkphysics": (
        "hkphysics/scientific-agent-skills", "209390194c85b3466259853417eeac81ea4f0976", "skills/matplotlib/SKILL.md",
        "9c8cc0384efc2c100efd62b41372080ff96a10e5b2feed33a236fe3a69e7b498",
    ),
    "jaechang": (
        "jaechang-hits/sciagent-skills", "65d6ceb875e20b751ffb3a6d8ee19516558789e1",
        "skills/data-visualization/matplotlib-scientific-plotting/SKILL.md",
        "ebce1443bd5391d8cacbcf07f6dbf2fb75301854b7e119f59571e4b508e43c1e",
    ),
    "ton-matplotlib": (
        "tondevrel/scientific-agent-skills", "6e89d9e8c84188050bd50c420e48b639be484bb9", "skills/matplotlib/SKILL.md",
        "8b645381a612dbbd2ececaec11cf51ff531368c4c40818209f2528bbd4f5e3eb",
    ),
    "ton-plotly": (
        "tondevrel/scientific-agent-skills", "6e89d9e8c84188050bd50c420e48b639be484bb9", "skills/plotly/SKILL.md",
        "1602b076d956867de99c1352ff1a142b9fd0ff89120d8aeb3f5fad3feb543d86",
    ),
    "davila": (
        "davila7/claude-code-templates", "24d9d16c0053791c2a02ad755d8c54272e893b27",
        "cli-tool/components/skills/scientific/plotly/SKILL.md",
        "35afd5f0638e8908c1a1093b212a6ec075f9f15c3b283729cf43813b44eb2a11",
    ),
    "mermaid-guide": (
        "spillwavesolutions/design-doc-mermaid", "c36d83503d2ba9c1e51638dc2d8a34758a377dea", "SKILL.md",
        "a63eac94737b587294ee529c92bd24b72c17928521e24d500aa933e840c675e4",
    ),
    "plantuml-guide": (
        "spillwavesolutions/plantuml", "8aa811cf672dd895a970e81065b8f7e7cee52ded", "SKILL.md",
        "cd92a27cd4b97e43b7f97df778167e157a031e868e63846b8488cae3c121de7d",
    ),
    "salesforce": (
        "forcedotcom/sf-skills", "b09f91fe832e19b1f8c5eddd3bfb418640d997b4",
        "skills/external-diagram-mermaid-generate/SKILL.md",
        "102a1faaaa3d33c4a71088121e26340bc54a8379c78860bebfac09dc1a8598ce",
    ),
    "nexu": (
        "nexu-io/open-design", "6a74a1521ea2745fcf448bda7cdb8114f20d19b5", "skills/frontend-design/SKILL.md",
        "6963d8b4ae3d285b021342db2d797ec7aeaabbfd82ffefe9c90607e8a416b116",
    ),
    "docker": (
        "docker/skills", "fbcef37a595f1e0cc992524e31360b25f936706f", "skills/docker-compose-patterns/SKILL.md",
        "b43f4d71a18159de5868e0f1a352f0dd091bb81fe3ad29b24d79cffce6adfc4c",
    ),
    "compose-example": (
        "bagelhole/devops-security-agent-skills", "0365f57a079b1332f95cf26e31dd2d5332a8399f",
        "devops/containers/docker-compose/SKILL.md",
        "0a3ca0d9b2b521e639f408127066977cd14de75ef412bab3d921820f6c60ff0d",
    ),
}

MATPLOTLIB = CONTRACTS["matplotlib_scatter"][0]
MERMAID = "Create a Mermaid flowchart for our local release workflow."
PLANTUML = "Use PlantUML to create a flowchart."
COMPOSE = CONTRACTS["postgres_compose"][0]
PLOTLY_SCATTER = "Use Plotly to create a scatter plot and export it as HTML."
PLOTLY_HEATMAP = "Use Plotly to create a heatmap and export it as SVG."
PUBLIC = [
    ("hkphysics", "matplotlib_scatter", MATPLOTLIB, True, "Lines 22–26 declare scatter and vector export."),
    ("hkphysics", "matplotlib_bar", "Create a Matplotlib bar chart and export it as HTML.", False,
     "The file export examples document image formats, without HTML export."),
    ("jaechang", "matplotlib_scatter", MATPLOTLIB, True, "Lines 17–18 declare the chart type and SVG output."),
    ("ton-matplotlib", "matplotlib_scatter", MATPLOTLIB, True, "Lines 14 and 101 are applicability and general export rules."),
    ("ton-plotly", "plotly_scatter", PLOTLY_SCATTER, True, "Lines 77–80 show scatter and line 93 specifies HTML export."),
    ("ton-plotly", "plotly_heatmap", PLOTLY_HEATMAP, False, "The workflow describes HTML output, with no documented SVG export."),
    ("davila", "plotly_heatmap", PLOTLY_HEATMAP, True, "The description covers heatmaps and SVG export."),
    ("mermaid-guide", "mermaid", MERMAID, True, "Line 3 explicitly describes creating Mermaid flowcharts."),
    ("mermaid-guide", "plantuml", PLANTUML, False, "PlantUML is referred to as a separate option for other diagram types."),
    ("plantuml-guide", "plantuml", PLANTUML, True, "Lines 79–98 include the opt-in activity-diagram workflow."),
    ("plantuml-guide", "mermaid", MERMAID, False, "Line 41 points to a different skill for Mermaid."),
    ("salesforce", "mermaid", MERMAID, False, "Line 44 directs non-Salesforce tasks to a general diagramming skill."),
    ("nexu", "frontend", CONTRACTS["frontend"][0], True, "Lines 31 and 55 specify React and keyboard controls."),
    ("docker", "postgres_compose", COMPOSE, True, "Line 157 links a Compose example containing Postgres."),
    ("compose-example", "postgres_compose", COMPOSE, True, "Lines 33–67 contain executable-format example YAML, read as text."),
]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def public_documents(cache: Path, fetch: bool, captures: list[Path]) -> dict[str, tuple[str, str]]:
    archived = {}
    for capture in captures:
        for entry in json.loads(capture.read_bytes())["imports"].values():
            record = entry.get("value", {})
            source = record.get("source", {}).get("canonical_url")
            raw = record.get("package", {}).get("files", {}).get("SKILL.md")
            if source and raw is not None:
                archived.setdefault(source, raw.encode())
    documents = {}
    for name, (repo, revision, path, expected) in SOURCES.items():
        source = f"https://github.com/{repo}/blob/{revision}/{quote(path)}"
        local = cache / f"{expected}.md"
        if not local.exists():
            if source in archived:
                data = archived[source]
            elif fetch:
                url = f"https://raw.githubusercontent.com/{repo}/{revision}/{quote(path)}"
                with urlopen(url, timeout=20) as response:
                    data = response.read(600_001)
            else:
                raise FileNotFoundError(f"{name}: fill the cache with --fetch or --capture.")
            if sha(data) != expected:
                raise ValueError(f"Unexpected source bytes for {name}")
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(data)
        data = local.read_bytes()
        if sha(data) != expected:
            raise ValueError(f"Unexpected source bytes for {name}")
        documents[name] = (data.decode("utf-8"), source)
    return documents


def control_cases():
    for requirement, (task, description, operation, output) in CONTRACTS.items():
        variants = {
            "one-line": (True, f"## Workflow A\n{operation} {output}"),
            "same": (True, f"## Workflow A\n{operation}\n{output}"),
            "descendant": (True, f"## Workflow A\n{operation}\n### Finish\n{output}"),
            "shared-output-rule": (True, f"## Workflow A\n{operation}\n## Output formats\n{output}"),
            "sibling": (False, f"## Workflow A\n{operation}\n## Workflow B\n{output}"),
            "sibling-subsection": (False, f"## Workflow A\n{operation}\n## Workflow B\n### Output formats\n{output}"),
            "negative-example": (False, f"## Workflow A\n{operation}\n## Anti-patterns\n{output}"),
            "no-output": (False, f"## Workflow A\n{operation}\nCheck that the steps are complete."),
        }
        for name, (expected, body) in variants.items():
            raw = f"---\nname: example-skill\ndescription: {description}\n---\n\n# Skill\n{body}\n"
            yield f"{requirement}-{name}", requirement, task, expected, raw


EDGE_CASES = [
    ("other-chart", "matplotlib_scatter", MATPLOTLIB, False,
     "---\nname: chart-work\ndescription: Work with Matplotlib scatter plots and bar charts.\n---\n"
     "# Chart work\n## Scatter plots\nCreate a scatter plot and save it as PNG.\n"
     "## Bar charts\nCreate bar charts and export them as SVG.\n"),
    ("other-tool-same-line", "matplotlib_scatter", MATPLOTLIB, False,
     "---\nname: chart-work\ndescription: Chart work with Matplotlib and Plotly.\n---\n"
     "# Chart work\nCreate scatter plots with Matplotlib. Export bar charts as SVG with Plotly.\n"),
    ("other-framework", "frontend", CONTRACTS["frontend"][0], False,
     "---\nname: frontend\ndescription: Build React frontend interfaces.\n---\n"
     "# Workflows\n## React starter\nBuild a component dashboard.\n"
     "## Legacy Vue\nAdd keyboard navigation to legacy Vue components.\n"),
    ("shared-guide-for-scoped-operation", "matplotlib_scatter", MATPLOTLIB, True,
     "---\nname: chart-work\ndescription: Work with Matplotlib.\n---\n"
     "# Chart work\n## Usage\nDraw scatter plots.\n## Critical Rules\n### DO\nSave figures as SVG.\n"),
]

# Additional diagnostic cases supplied by the independent Spec reviewer after the first comparison.
REVIEW_CASES = [
    ("single-complete", "matplotlib_scatter", "Plotting guide.",
     "## Tutorial\nMake a scatter plot with Matplotlib and save it as SVG.", True),
    ("common-export", "matplotlib_scatter", "Matplotlib toolkit.",
     "## Steps\nPlot the scatter points with Matplotlib.\n## Output formats\n"
     "Use the shared writer to save figures as SVG.", True),
    ("vue-neighbor", "frontend", "React and Vue toolkit.",
     "## React\nBuild a React frontend.\n## Vue\nEnable keyboard navigation for Vue only.", False),
    ("other-tool-comma", "matplotlib_scatter", "Mixed library cookbook.",
     "Create a Matplotlib scatter plot in PNG, while Plotly exports dashboards as SVG.", False),
    ("independent-bold-workflows", "matplotlib_scatter", "Matplotlib chart cookbook.",
     "## Procedures\n**Scatter plotting**\nCreate a scatter plot and save it as PNG.\n\n"
     "**Exporting report logos**\nSave the generated logo as SVG.", False),
    ("abbreviation-export", "matplotlib_scatter", "Matplotlib guide.",
     "## Steps\nCreate a scatter plot with Matplotlib.\n"
     "Export the scatter plot in a vector format, e.g. SVG.", True),
    ("synopsis-contradicted", "matplotlib_scatter", "Create scatter plots with Matplotlib and export as SVG.",
     "## Scatter plots\nCreate scatter plots with Matplotlib. Export PNG only. SVG is not supported for this workflow.", False),
    ("mermaid-native", "mermaid", "Guide to Mermaid.",
     "## Creating diagrams\nMermaid flowcharts are supported. Author Mermaid syntax to depict each step.", True),
    ("non-author-mermaid", "mermaid", "Diagram guide.",
     "## Workflow\nCreate PlantUML flowcharts, never generate Mermaid source.", False),
    ("other-setup-setext", "postgres_compose", "Local Docker Compose setup notes.",
     "Redis stack\n-----------\nUse Docker Compose for the Redis service.\n\n"
     "Kubernetes stack\n----------------\nUse the PostgreSQL service.", False),
]


def read_case(ident, split, group, requirement, task, expected, raw, url, judgement=None):
    parsed = plan(task)
    if requirement not in {item.id for item in parsed.requirements}:
        raise ValueError(f"{ident}: target requirement missing")
    fits, _ = _task_fit(parsed, document(ident, raw), {"SKILL.md": raw}, {"canonical_url": url})
    witness = next((item for item in fits if item["id"] == requirement), None)
    return {
        "id": ident, "split": split, "group": group, "requirement": requirement, "task": task,
        "sha256": sha(raw.encode()), "source": url, "expected": expected, "covered": bool(witness),
        "evidence": [witness[key]["url"] for key in ("evidence", "output_evidence") if witness and key in witness],
        **({"judgement": judgement} if judgement else {}),
    }


def evaluate(cache: Path, fetch: bool, captures: list[Path]):
    cases = [
        read_case(ident, "controlled", requirement, requirement, task, expected, raw, "")
        for ident, requirement, task, expected, raw in [*control_cases(), *EDGE_CASES]
    ]
    documents = public_documents(cache, fetch, captures)
    for source, requirement, task, expected, judgement in PUBLIC:
        raw, url = documents[source]
        repo = SOURCES[source][0]
        family = "spillwave-diagrams" if source in {"mermaid-guide", "plantuml-guide"} else repo
        cases.append(read_case(f"{source}-{requirement}", "public", family, requirement, task, expected, raw, url, judgement))
    for ident, requirement, description, body, expected in REVIEW_CASES:
        task = CONTRACTS[requirement][0]
        raw = f"---\nname: probe\ndescription: {description!r}\n---\n\n{body}\n"
        cases.append(read_case(ident, "review", requirement, requirement, task, expected, raw, ""))
    counters = defaultdict(Counter)
    for case in cases:
        correct = case["expected"] == case["covered"]
        counters[case["split"]].update({
            "correct": correct,
            "positives": case["expected"],
            "negatives": not case["expected"],
            "true_coverage": case["expected"] and case["covered"],
            "false_coverage": not case["expected"] and case["covered"],
        })
    return {"summary": {split: dict(values) for split, values in counters.items()}, "cases": cases}


def compare(current, baseline):
    previous = {row["id"]: row for row in baseline["cases"]}
    changes = defaultdict(lambda: defaultdict(list))
    for row in current["cases"]:
        prior = previous.pop(row["id"])
        identity = ("split", "group", "requirement", "task", "source", "sha256", "expected")
        if any(prior[key] != row[key] for key in identity):
            raise ValueError(f"Paired inputs differ for {row['id']}")
        delta = int(row["covered"] == row["expected"]) - int(prior["covered"] == prior["expected"])
        changes[row["split"]][row["group"]].append(delta)
    if previous:
        raise ValueError("Baseline and current case counts differ")
    output = {}
    for split, groups in changes.items():
        clusters = list(groups.values())
        values = [value for cluster in clusters for value in cluster]
        rng = random.Random(307)
        replicates = sorted(
            mean(value for cluster in rng.choices(clusters, k=len(clusters)) for value in cluster)
            for _ in range(5000)
        )
        output[split] = {
            "pairs_improved": values.count(1), "pairs_regressed": values.count(-1), "groups": len(clusters),
            "accuracy_delta_pp": round(100 * mean(values), 2),
            "cluster_bootstrap_95_pp": [round(100 * replicates[index], 2) for index in (125, 4874)],
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("tmp/pt-evidence-sources"))
    parser.add_argument("--fetch", action="store_true", help="Fetch missing GitHub source bytes and verify each SHA-256.")
    parser.add_argument("--capture", type=Path, action="append", default=[], help="Use a previous public-source capture.")
    parser.add_argument("--variant", required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--pool-branches", action="store_true",
                        help="Ablation: permit composing unmatched operation and output lines across branches.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.pool_branches:
        def pooled(operations, outputs):
            if operations and outputs:
                return next(iter(operations.values())), next(iter(outputs.values()))

        with patch("skill_discriminator.pt_evidence._compose", pooled):
            outcome = evaluate(args.cache, args.fetch, args.capture)
    else:
        outcome = evaluate(args.cache, args.fetch, args.capture)
    report = {"variant": args.variant, **outcome}
    if args.baseline:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        report["baseline"] = baseline["variant"]
        report["paired"] = compare(report, baseline)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "cases"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
