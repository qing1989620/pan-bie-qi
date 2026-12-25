"""Validate greedy incremental DPP against direct determinants and audit paired gains."""

from pathlib import Path
import json
import numpy as np
from scope_dpp import select

rng = np.random.default_rng(923)
for rep in range(100):
    x = rng.normal(size=(9, 12))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    q = rng.uniform(0.1, 1, 8)
    u = x[0]
    r = x[1:] @ (np.eye(12) - 0.85 * np.outer(u, u))
    r *= q[:, None] / np.linalg.norm(r, axis=1, keepdims=True)
    L = r @ r.T
    order = []
    for _ in range(8):
        choices = [order + [i] for i in range(8) if i not in order]
        order = max(choices, key=lambda a: np.linalg.slogdet(L[np.ix_(a, a)])[1])
    assert order == select(q, x, 0.85)
print("100 greedy orders verified")
d = Path("docs/results")
base = json.loads((d / "scope-expand.json").read_bytes())["runs"]["lex"]
o = json.loads((d / "scope-oof.json").read_bytes())
gold = json.loads(Path("tmp/fabric/data_skillrouter_bench_relevance.json").read_bytes())
assert list(base) == list(o["ranking"]) == list(o["residual"])
g = np.array(o["groups"])
u = np.unique(g)
w = rng.multinomial(len(u), [1 / len(u)] * len(u), size=5000) @ np.array(
    [g == a for a in u]
)
stats = {}
for k in [5, 10, 50]:

    def evaluate(r):
        return np.array(
            [
                [len(gt.intersection(r[t][:k])) / len(gt), float(gt <= set(r[t][:k]))]
                for t in base
                for gt in [set(gold[t]["core_gt_ids"])]
            ]
        )

    a = evaluate(o["residual"])
    b = evaluate(base)
    m = np.array([len(gold[t]["core_gt_ids"]) > 1 for t in base])
    diff = a - b
    stats[k] = dict(
        multi_before=(100 * b[m].mean(0)).tolist(),
        multi_after=(100 * a[m].mean(0)).tolist(),
        ci=np.percentile(
            w @ diff / w.sum(1, keepdims=True) * 100, [2.5, 97.5], axis=0
        ).tolist(),
        wins=int((diff[:, 1] > 0).sum()),
        losses=int((diff[:, 1] < 0).sum()),
    )
print(stats)
(d / "scope-paired.json").write_text(json.dumps(stats, indent=1))
