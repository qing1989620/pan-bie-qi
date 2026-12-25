"""Expensive frozen-output ensemble. No task labels used to construct rankings."""

import json
from pathlib import Path
from skill_discriminator.route_fusion import fuse_routes
import numpy as np
from src.metrics import recall_at_k, full_coverage_at_k

P = Path("tmp/fabric")
D = Path("docs/results")
runs = []
for f in sorted(P.glob("*_K10_run*metrics.jsonl")):
    runs.append(
        {
            x["task_id"]: x["prediction_ids"]
            for x in map(json.loads, f.read_bytes().splitlines())
        }
    )
assert len(runs) == 3 and len(runs[0]) == 75
rrf = json.loads((D / "scope-replay.json").read_bytes())["runs"]["rrf"]


def merge(*lists):
    return fuse_routes(lists)


rankings = {}
rankings["vote"] = {t: merge(*(r[t] for r in runs)) for t in runs[0]}
rankings["vote+retrieval"] = {
    t: merge(*(r[t] for r in runs), rrf[t][:50]) for t in runs[0]
}
for name in ["fusion50", "dense-hard50", "dense-hardDSR"]:
    f = D / f"sr-{name}.json"
    if f.exists():
        rr = json.loads(f.read_bytes())["ranks"]
        rankings["vote+" + name] = {
            t: merge(*(r[t] for r in runs), rr[t]) for t in runs[0]
        }
        rankings["local+" + name] = {t: merge(rrf[t][:50], rr[t]) for t in runs[0]}
g = json.loads((P / "data_skillrouter_bench_relevance.json").read_bytes())
summary = {}
for name, r in rankings.items():
    for k in [5, 10]:
        obs = []
        for t, ls in r.items():
            gt = set(g[t]["core_gt_ids"])
            obs.append([recall_at_k(ls, gt, k), full_coverage_at_k(ls, gt, k)])
        summary[name + str(k)] = (np.mean(obs, axis=0) * 100).round(3).tolist()
paired = {}
for k in (5, 10):
    native = [
        {
            x["task_id"]: x["prediction_ids"]
            for x in map(json.loads, f.read_bytes().splitlines())
        }
        for f in sorted(P.glob(f"*_K{k}_run*metrics.jsonl"))
    ]
    assert len(native) == 3
    for source, base in [("native", native), ("from10", runs)]:

        def measure(t, ls):
            gt = set(g[t]["core_gt_ids"])
            return [recall_at_k(ls, gt, k), full_coverage_at_k(ls, gt, k)]

        data = np.array([[measure(t, r[t]) for t in runs[0]] for r in base])
        avg = data.mean(0)
        pred = {t: merge(*(r[t] for r in base)) for t in runs[0]}
        vote = np.array([measure(t, pred[t]) for t in runs[0]])
        diff = (vote - avg) * 100
        rng = np.random.default_rng(26)
        ci = np.percentile(
            diff[rng.integers(0, len(avg), size=(10000, len(avg)))].mean(1),
            [2.5, 97.5],
            axis=0,
        )
        paired[source + str(k)] = dict(
            single=(data.mean(1) * 100).tolist(),
            mean=(avg.mean(0) * 100).tolist(),
            vote=(vote.mean(0) * 100).tolist(),
            ci=ci.tolist(),
        )
        print(source, k, (vote.mean(0) * 100).round(2), ci.round(2))
print(summary)
(D / "scope-ensemble.json").write_text(
    json.dumps(dict(summary=summary, rankings=rankings, paired=paired), indent=1)
)
