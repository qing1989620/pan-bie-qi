"""Paired diagnostic. Query-only vocabulary cache from scope_fabric_trial."""

import json, time, re
import numpy as np
from scipy.sparse import load_npz
from scope_board_replay import terms, lines, Path

P = Path("tmp/fabric")
D = Path("docs/results")
z = np.load(P / "cache.npz")
ids, tasks, tie, idf, vocab = [z[k] for k in ["ids", "tasks", "tie", "idf", "vocab"]]
v = dict(zip(vocab, range(len(vocab))))
F, H, B, Q = [load_npz(P / (n + ".npz")) for n in "FHBQ"]
queries = {
    x["task_id"]: x["instruction_text"]
    for x in lines(P / "data_skillrouter_bench_tasks.jsonl")
}
gold = json.loads((P / "data_skillrouter_bench_relevance.json").read_bytes())


def unit(x):
    return x / max(1e-10, x.max())


def route(query):
    ix = sorted({v[t] for t in terms(query) if t in v})
    f, h, b = [mat[ix].toarray() for mat in (F, H, B)]
    a = unit(f.sum(0))
    base = 0.68 * a + 0.22 * unit(h.sum(0)) + 0.1 * b.sum(0) / max(1e-9, idf[ix].sum())
    chunks = [set(terms(c)) for c in re.split(r"[\n;。]|(?<=\.)\s+", query)]
    groups = [[i for i, j in enumerate(ix) if vocab[j] in c] for c in chunks]
    local = np.maximum.reduce(
        [unit(f[g].sum(0)) for g in groups if len(g) >= 4] + [np.zeros_like(a)]
    )
    blend = 0.75 * base + 0.25 * local

    def top(x):
        y = x[tie]
        cut = np.partition(y, -200)[-200]
        j = np.flatnonzero(y >= cut)
        return tie[j[np.argsort(-y[j], kind="stable")[:200]]]

    def budget(x):
        pool = top(x)
        m = b[:, pool]
        weight = np.ones(len(ix))
        out = []
        for _ in range(50):
            gain = unit(weight @ m)
            scores = 0.75 * x[pool] + 0.25 * gain
            scores[out] = -1
            j = int(np.argmax(scores))
            out.append(j)
            weight[m[:, j] > 0] *= 0.35
        return pool[out]

    return {
        "lex": top(base)[:50],
        "body": top(a)[:50],
        "segment": top(blend)[:50],
        "cover": budget(base),
        "both": budget(blend),
        "pool200": top(base),
    }


runs = {}
ms = []
for t in tasks:
    start = time.perf_counter()
    out = route(queries[t])
    ms.append((time.perf_counter() - start) * 1000)
    for k, r in out.items():
        runs.setdefault(k, {})[t] = ids[r].tolist()
assert {k: v[:10] for k, v in runs["lex"].items()} == json.loads(
    (D / "scope-fabric-hard.json").read_bytes()
)["runs"]["SCOPE-lex"]


def measure(t, r):
    g = set(gold[t]["core_gt_ids"])
    return len(g.intersection(r)) / len(g), int(g <= set(r))


summary = {}
for k in [5, 10, 50, 200]:
    for name, r in runs.items():
        if (name == "pool200") != (k == 200):
            continue
        x = np.array([measure(t, r[t][:k]) for t in tasks])
        if name == "lex":
            ref = x
        ci = (
            np.percentile(
                (x - ref)[
                    np.random.default_rng(7).integers(0, len(x), (5000, len(x)))
                ].mean(1)
                * 100,
                [2.5, 97.5],
                axis=0,
            )
            if k <= 50
            else None
        )
        print(name, k, np.round(x.mean(0) * 100, 2))
        summary[f"{name}@{k}"] = dict(
            mean=(100 * x.mean(0)).tolist(), ci=ci.tolist() if ci is not None else None
        )
print(np.percentile(ms, [50, 95]))
(D / "scope-expand.json").write_text(
    json.dumps(dict(summary=summary, runs=runs, ms=ms), indent=1)
)
