"""Re-score official released predictions and localization inputs. No labels in fusion."""

from pathlib import Path
from types import SimpleNamespace
import json, hashlib
import numpy as np
from src.metrics import recall_at_k, full_coverage_at_k
from skillfabric_experiments.skillrouter.scoring import _score_terminal
from skillfabric_experiments.skillrouter.localization_analysis.ranking import (
    load_task_ranking,
)
from skillfabric_experiments.skillrouter.models import BenchmarkTask
import os

if os.name == "nt":
    import skillfabric_experiments.skillrouter.localization_analysis.ranking as mod

    def windows_read(path, *, label):
        path = Path(path)
        assert (
            path.is_file()
            and path.resolve().is_relative_to(P.resolve())
            and not path.is_symlink()
        )
        return path.read_bytes()

    mod.read_regular_bytes = windows_read
P = Path("tmp/fabric")
D = Path("docs/results")
root = Path("tmp/sr-official/data/eval_core")
g = json.loads((root / "relevance.json").read_bytes())
assert g == json.loads((P / "data_skillrouter_bench_relevance.json").read_bytes())
tasks = {
    x["task_id"]: x["instruction_text"]
    for x in map(json.loads, (root / "tasks.jsonl").read_bytes().splitlines())
    if g[x["task_id"]]["task_type"] != "generic_only"
}
ids = np.load(P / "trial.npz")["ids"].tolist()
lookup = {
    hashlib.sha256(b"skillrouter-hard\0" + k.encode()).hexdigest()[:16]: k for k in ids
}
assert len(lookup) == 79141


def score(t, rank, k):
    gt = set(g[t]["core_gt_ids"])
    a = recall_at_k(rank, gt, k), full_coverage_at_k(rank, gt, k)
    r = _score_terminal(
        SimpleNamespace(
            task_id=t,
            prediction_ids=rank,
            selected_count=len(rank),
            status="completed_nonempty" if rank else "completed_empty",
        ),
        SimpleNamespace(core_gt_ids=gt),
        k,
    )
    assert a == (r.recall, r.full_coverage)
    return a


summary = {}
for k in [5, 10]:
    vals = []
    for f in sorted(P.glob(f"*_K{k}_run*metrics.jsonl")):
        for x in map(json.loads, f.read_bytes().splitlines()):
            a = score(x["task_id"], x["prediction_ids"], k)
            assert np.allclose(a, [x["recall"], x["full_coverage"]])
            vals.append(a)
    assert len(vals) == 225
    summary[f"official{k}"] = (100 * np.mean(vals, axis=0)).tolist()
print(summary, flush=True)
lex = json.loads((D / "scope-expand.json").read_bytes())["runs"]["pool200"]
cache = P / "frozen-rank.json"
if cache.exists():
    fabric = json.loads(cache.read_bytes())
else:
    fabric = {}
    for t, query in tasks.items():
        path = P / f"runs/skillrouter/localization/inputs/candidates/{t}.json"
        m = json.loads(path.read_bytes())
        r = load_task_ranking(
            path,
            task=BenchmarkTask(t, query),
            graph_build_id=m["graph_build_id"],
            graph_fingerprint=m["graph_fingerprint"],
        )
        fabric[t] = [lookup[c.skill_id.rsplit("-", 1)[1]] for c in r.candidates[:200]]
    cache.write_text(json.dumps(fabric))


def fuse(a, b):
    z = {}
    for r in (a, b):
        for i, x in enumerate(r):
            z[x] = z.get(x, 0) + 1 / (61 + i)
    return sorted(z, key=z.get, reverse=True)


runs = {
    "lex": lex,
    "localization": fabric,
    "rrf": {t: fuse(fabric[t], lex[t]) for t in tasks},
}
for label, run in runs.items():
    for k in [5, 10, 20, 50, 200]:
        summary[f"{label}@{k}"] = (
            (100 * np.mean([score(t, run[t], k) for t in tasks], axis=0))
            .round(3)
            .tolist()
        )
print(summary)
(D / "scope-replay.json").write_text(
    json.dumps(dict(summary=summary, runs=runs), indent=1)
)
