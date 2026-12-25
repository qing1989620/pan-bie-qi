from pathlib import Path
import json
import numpy as np
from src.metrics import recall_at_k, full_coverage_at_k

D = Path("docs/results")
P = Path("tmp/fabric")
g = json.loads((P / "data_skillrouter_bench_relevance.json").read_bytes())
r = json.loads((D / "scope-ensemble.json").read_bytes())["rankings"]


def values(method, k):
    a = []
    for t in r["vote"]:
        ids = method[t]
        gt = set(g[t]["core_gt_ids"])
        a.append([recall_at_k(ids, gt, k), full_coverage_at_k(ids, gt, k)])
    return np.array(a)


def contrast(x, y):
    delta = x - y
    ix = np.random.default_rng(13).integers(0, len(x), (10000, len(x)))
    return dict(
        delta=(100 * delta.mean(0)).tolist(),
        ci=np.percentile(100 * delta[ix].mean(1), [2.5, 97.5], axis=0).tolist(),
        wins=int((delta[:, 1] > 0).sum()),
        losses=int((delta[:, 1] < 0).sum()),
    )


out = {}
for k in (5, 10):
    baselines = [
        {
            x["task_id"]: x["prediction_ids"]
            for x in map(json.loads, f.read_bytes().splitlines())
        }
        for f in sorted(P.glob(f"*_K{k}_run*metrics.jsonl"))
    ]
    assert len(baselines) == 3
    avg = np.mean([values(row, k) for row in baselines], axis=0)
    for key in ["vote+fusion50", "vote+dense-hard50", "vote+dense-hardDSR"]:
        if key not in r:
            continue
        x = values(r[key], k)
        out[key + "@" + str(k)] = dict(
            vs_native=contrast(x, avg), vs_vote=contrast(x, values(r["vote"], k))
        )
print(out)
(D / "sr-paired.json").write_text(json.dumps(out, indent=1))
