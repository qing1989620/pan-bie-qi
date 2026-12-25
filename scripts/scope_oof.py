"""Offline diagnostic only. Supervised on Hard itself, excluded from leaderboard."""

from pathlib import Path
import json, time
import numpy as np
from scipy.sparse import load_npz
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from scope_board_replay import terms, lines

P = Path("tmp/fabric")
D = Path("docs/results")
z = np.load(P / "cache.npz")
ids, tasks, idf, vocab = [z[k] for k in ["ids", "tasks", "idf", "vocab"]]
v = dict(zip(vocab, range(len(vocab))))
lookup = {k: i for i, k in enumerate(ids)}
F, H, B = [load_npz(P / (n + ".npz")) for n in "FHB"]
queries = {
    x["task_id"]: x["instruction_text"]
    for x in lines(P / "data_skillrouter_bench_tasks.jsonl")
}
gold = json.loads((P / "data_skillrouter_bench_relevance.json").read_bytes())
runs = json.loads((D / "scope-expand.json").read_bytes())["runs"]
pool = np.array([runs["pool200"][t] for t in tasks])
from scope_features import feats

X = np.array(
    [feats(queries[t], row, v, lookup, F, H, B, idf) for t, row in zip(tasks, pool)]
)
g = [set(gold[t]["core_gt_ids"]) for t in tasks]
Y = np.array([[int(k in gt) for k in r] for gt, r in zip(g, pool)])
groups = np.arange(len(tasks))
for i in range(len(g)):
    for j in range(i):
        if g[i] & g[j]:
            groups[groups == groups[i]] = groups[j]
pred = np.zeros_like(Y, dtype=float)
folds = np.zeros(len(Y), dtype=int)
lat = []
for n, (train, test) in enumerate(GroupKFold(5).split(X, groups=groups)):
    mask = ~np.isin(pool[train], pool[test].flatten())
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500))
    model.fit(X[train][mask], Y[train][mask])
    folds[test] = n
    for i in test:
        start = time.perf_counter()
        pred[i] = model.decision_function(X[i])
        lat.append(1000 * (time.perf_counter() - start))
order = np.take_along_axis(pool, np.argsort(-pred, axis=1, kind="stable"), axis=1)
from scope_dpp import select
from scipy.special import expit
from sklearn.preprocessing import normalize

# Same quality scores. Diversity representation based only on matched terms.
div = []
for i, t in enumerate(tasks):
    ix = sorted({v[token] for token in terms(queries[t]) if token in v})
    r = order[i, :50]
    e = F[ix][:, [lookup[k] for k in r]].toarray().T
    vectors = normalize(np.vstack([idf[ix], e]))
    quality = expit(np.sort(pred[i])[::-1][:50])
    div.append(r[select(quality, vectors, 0.85)])


def metric(r, k):
    return np.array(
        [
            [len(gt.intersection(ls[:k])) / len(gt), float(gt <= set(ls[:k]))]
            for gt, ls in zip(g, r)
        ]
    )


summary = {}
u = np.unique(groups)
rng = np.random.default_rng(12)
weights = np.stack([(groups == a) for a in u]).astype(float)
w = rng.multinomial(len(u), [1 / len(u)] * len(u), size=5000) @ weights
for k in [5, 10, 50]:
    x = metric(order, k)
    ci = np.percentile(
        w @ (x - metric(pool, k)) / w.sum(1, keepdims=True) * 100, [2.5, 97.5], axis=0
    )
    summary[k] = dict(mean=(100 * x.mean(0)).tolist(), ci=ci.tolist())
for k in [5, 10, 50]:
    x = metric(div, k)
    ci = np.percentile(
        w @ (x - metric(order, k)) / w.sum(1, keepdims=True) * 100, [2.5, 97.5], axis=0
    )
    summary["residual" + str(k)] = dict(
        mean=(100 * x.mean(0)).tolist(), ci_vs_pointwise=ci.tolist()
    )
assert np.array_equal(metric(div, 50), metric(order, 50))
print(len(u), summary, np.percentile(lat, [50, 95]))
(D / "scope-oof.json").write_text(
    json.dumps(
        dict(
            residual=dict(zip(tasks, np.array(div).tolist())),
            summary=summary,
            groups=groups.tolist(),
            folds=folds.tolist(),
            inference_ms=lat,
            ranking=dict(zip(tasks, order.tolist())),
        ),
        indent=1,
    )
)

model.fit(X.reshape(-1, X.shape[-1]), Y.flatten())
np.savez(
    D / "scope-router.npz",
    center=model[0].mean_,
    scale=model[0].scale_,
    coef=model[1].coef_[0],
    bias=model[1].intercept_[0],
)
