"""Compare the official GoS PPR component with and without PT on fixed candidate pools.

Put graph-of-skills commit 203f60a2c689da055ce1ac351eb3cb9912a3bca7
and this project's src on PYTHONPATH. Populate the hash-checked source cache
with evaluate_pt_evidence_scope.py before the offline replay. Place the R3
skills_test.jsonl from revision 57d9285969cc in tmp/pt-benchmark/r3/.
"""
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from gos.core.retrieval import build_personalization, build_transition_matrix, personalized_pagerank
from skill_discriminator.profile import HEADING, prose_lines
from skill_discriminator.pt_evidence import _BOLD_TITLE, _SETEXT, _peer_titles
from evaluate_pt_evidence_scope import CONTRACTS, PUBLIC, public_documents, read_case
from skill_discriminator.pt_retrieval import Retrieval, document, terms


def broad_titles(rows: list[tuple[int, str]], header_lines: int) -> dict[int, str]:
    """Only repeated stand-alone bold labels in the same Markdown section create branches."""
    titles = {}
    peers = {}
    first_by_word = {}
    for index, (number, text) in enumerate(rows):
        if number <= header_lines:
            continue
        if HEADING.match(text) or _SETEXT.fullmatch(text):
            peers.clear()
            first_by_word.clear()
            continue
        label = _BOLD_TITLE.fullmatch(text)
        if not label or index + 1 == len(rows):
            continue
        following = rows[index + 1][1]
        if HEADING.match(following) or _SETEXT.fullmatch(following) or _BOLD_TITLE.fullmatch(following):
            continue
        title = label[2].strip()
        if not title or title.casefold().rstrip(":：") in {"input", "output", "steps", "输入", "输出", "步骤"}:
            continue
        peers[number] = title
        # A repeated label stem distinguishes parallel variants from consecutive steps.
        for word in re.findall(r"[a-z]{3,}", title.casefold()):
            if word in {"the", "and", "for", "step", "phase", "stage", "part"}:
                continue
            previous = first_by_word.setdefault(word, number)
            if previous != number and peers[previous].casefold() != title.casefold():
                titles[previous] = peers[previous]
                titles[number] = title
    return titles


@dataclass
class Node:
    name: str


@dataclass
class Edge:
    source: str
    target: str
    weight: float
    type: str = "semantic"


def pools():
    sources = public_documents(Path("tmp/pt-evidence-sources"), False, [])
    public = defaultdict(list)
    for name, requirement, task, expected, _ in PUBLIC:
        public[requirement, task].append((name, sources[name][0], expected))
    for (requirement, task), rows in public.items():
        yield "public", requirement, task, rows
    for requirement, (task, description, operation, output) in CONTRACTS.items():
        for style, headings, truth in [
            ("numbered_zh", ("**方案一**", "**方案二**"), False),
            ("numbered_mixed", ("__Option 12__", "**Option 24**"), False),
            ("sequential", ("**Step 1**", "**Step 2**"), True),
            ("shared_object", ("**Prepare dataset**", "**Deliver dataset**"), True),
            ("unrelated", ("**Desktop editor**", "**Cloud service**"), False),
            ("stages", ("**Preparation**", "**Delivery**"), True),
            ("fields", ("**Steps**", "**Output**"), True),
            ("independent", ("**Local pipeline**", "__Cloud pipeline__"), False),
            ("inline", ("**Pipeline A**:", "**Pipeline B**:"), False),
        ]:
            raw = (f"---\nname: guide\ndescription: {description}\n---\n\n"
                   f"{headings[0]}\n{operation}\n\n{headings[1]}\n{output}\n")
            yield style, requirement, task, [("boundary", raw, truth)]
        for style in ("**{}**", "__{}__", "## {}"):
            rows = []
            for title in ("Workflow", "Procedure", "Method"):
                first, second = [style.format(f"{title} {letter}") for letter in "AB"]
                for same in (True, False):
                    neutral = "Check the input."
                    left, right = (output, neutral) if same else (neutral, output)
                    raw = (f"---\nname: guide\ndescription: {description}\n---\n\n"
                           f"{first}\n{operation}\n{left}\n\n{second}\n{right}\n")
                    rows.append((sha256(raw.encode()).hexdigest(), raw, same))
            yield style, requirement, task, sorted(rows)


def experiment(style, requirement, task, rows):
    docs = [document(key, raw) for key, raw, _ in rows]
    vocab = [set(terms(doc.body)) for doc in docs]
    nodes = [Node(doc.key) for doc in docs]
    edges = []
    for i, source in enumerate(nodes):
        for j, target in enumerate(nodes):
            shared = vocab[i] & vocab[j]
            if i != j and shared:
                edges.append(Edge(source.name, target.name, len(shared) / len(vocab[i] | vocab[j])))
    matrix, _ = build_transition_matrix(nodes, edges)
    scores = Retrieval(docs).scores(task)["full_text"]
    seeds = sorted(range(len(rows)), key=lambda i: -scores.get(i, 0))
    prior = build_personalization(len(rows), seeds)
    ranking = personalized_pagerank(matrix, prior).argsort()[::-1].tolist()
    cases = [read_case(key, style, requirement, requirement, task, expected, raw, "")
             for key, raw, expected in rows]
    accepted = [i for i in ranking if cases[i]["covered"]]
    def success(order):
        return bool(cases[order[0]]["expected"]) if order else not any(row["expected"] for row in cases)
    with patch("skill_discriminator.pt_evidence._peer_titles", return_value={}):
        prior_cases = [read_case(key, style, requirement, requirement, task, expected, raw, "")
                       for key, raw, expected in rows]
    with patch("skill_discriminator.pt_evidence._peer_titles", broad_titles):
        broad = [read_case(key, style, requirement, requirement, task, expected, raw, "")
                 for key, raw, expected in rows]
    broad_accepted = [i for i in ranking if broad[i]["covered"]]
    prior_accepted = [i for i in ranking if prior_cases[i]["covered"]]
    return dict(broad=success(broad_accepted), broad_accepted=broad_accepted, before=success(prior_accepted), prior_accepted=prior_accepted, style=style, requirement=requirement, ppr=success(ranking), filtered=success(accepted),
                ranked=ranking, accepted=accepted, cases=cases)


if __name__ == "__main__":
    results = [experiment(*pool) for pool in pools()]
    summary = defaultdict(Counter)
    for row in results:
        summary[row["style"]].update(pools=1, broad=row["broad"], before=row["before"], ppr=row["ppr"], filtered=row["filtered"],
            pairs=len(row["cases"]), correct=sum(c["expected"] == c["covered"] for c in row["cases"]),
            false_positive=sum(c["covered"] and not c["expected"] for c in row["cases"]))
    corpus = Path("tmp/pt-benchmark/r3/skills_test.jsonl").read_bytes()
    if sha256(corpus).hexdigest() != "b80f88aa0d3826fb6456eb45f84be12e4ca6df23d60a1148ac92854a0ce2a6a5":
        raise ValueError("R3 source digest mismatch")
    texts = [json.loads(line)["text"].split(" | ", 2)[-1] for line in corpus.splitlines()]
    activations = Counter(len(_peer_titles(prose_lines(text, 0), 0)) for text in texts)
    scan = dict(sha256=sha256(corpus).hexdigest(), documents=len(texts), title_counts=activations)
    print(json.dumps(scan))
    Path("docs/results/pt-structure-replay.json").write_text(json.dumps(dict(summary=summary, scan=scan, pools=results), indent=2))
