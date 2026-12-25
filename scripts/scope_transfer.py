from scope_board_replay import data, terms, matrix, score, norm, Path, json, np
from scope_features import feats
from scope_dpp import select
from scipy.special import expit
from sklearn.preprocessing import normalize
import time

D = Path("docs/results")
params = np.load(D / "scope-router.npz")
w = params["coef"] / params["scale"]
bias = params["bias"] - params["center"] @ w
import sys

board = sys.argv[1] if len(sys.argv) > 1 else "SRA"
d, q = data(board)
print(len(d), len(q), flush=True)
ids = np.array([x[0] for x in d])
lookup = dict(zip(ids, range(len(ids))))
words = [terms(x[1]) for x in q]
v = {t: i for i, t in enumerate(sorted(set().union(*map(set, words))))}
Q, _ = matrix(words, v)
Q.data[:] = 1
meta = [terms((a or "") + " " + (b or "")) for _, a, b, c in d]
H = score(*matrix(meta, v))[0]
F, B, idf = score(*matrix((m + terms(c or "") for m, (_, a, b, c) in zip(meta, d)), v))
tie = np.random.default_rng(20261225).permutation(len(d))
rows = []


def metric(g, ls):
    return [len(g.intersection(ls[:k])) / len(g) for k in [5, 10]] + [
        int(g <= set(ls[:k])) for k in [5, 10]
    ]


old = {
    x["key"]: x["ranks"]["SCOPE-lex"]
    for x in json.loads(Path(f"tmp/boards/{board}.json").read_bytes())
}
for i, (key, query, g, group) in enumerate(q):
    start = time.perf_counter()
    m = Q[i]
    x = (
        0.68 * norm((m @ F).toarray())
        + 0.22 * norm((m @ H).toarray())
        + 0.1 * (m @ B).toarray() / max(1e-10, (m @ idf)[0])
    )[0]
    row = ids[tie[np.argsort(-x[tie], kind="stable")[:200]]]
    assert list(row[:10]) == old[key]
    t1 = time.perf_counter()
    pred = feats(query, row, v, lookup, F, H, B, idf) @ w + bias
    j = np.argsort(-pred, kind="stable")[:50]
    r = row[j]
    t2 = time.perf_counter()
    ix = m.indices
    e = F[ix][:, [lookup[k] for k in r]].toarray().T
    div = r[select(expit(pred[j]), normalize(np.vstack([idf[ix], e])), 0.85)]
    t3 = time.perf_counter()
    # Fuse ordinal evidence, retaining a stronger lexical prior.
    pos = np.argsort(np.argsort(-pred, kind="stable"), kind="stable")
    rr = 2 / (10 + np.arange(len(row))) + 1 / (10 + pos)
    fused = row[np.argsort(-rr, kind="stable")[:10]]
    t4 = time.perf_counter()
    rows.append(
        [
            key,
            group,
            len(g),
            metric(set(g), row),
            metric(set(g), r),
            metric(set(g), div),
            metric(set(g), fused),
            [1000 * (t - start) for t in (t1, t2, t3, t4)],
        ]
    )
    if i % 1000 == 0:
        print(i, flush=True)
for sub in [rows, [x for x in rows if x[2] > 1]]:
    if sub:
        print(len(sub), np.mean([x[3:7] for x in sub], axis=0) * 100)
print(np.percentile([x[-1] for x in rows], [50, 95], axis=0))
(D / f"scope-blend-{board}.json").write_text(json.dumps(rows))
