"""Compare predeclared fusion to each input, grouping queries sharing a gold skill."""

from pathlib import Path
import sys, hashlib, json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def summarize(n, mode):
    path = Path("docs/results") / f"scope-round2-{n}-{mode}.json"
    report = json.loads(path.read_bytes())
    f = Path("tmp/round2") / n / (mode + ".npz")
    assert hashlib.sha256(f.read_bytes()).hexdigest() == report["rank_sha256"]
    z = np.load(f)
    old = np.load("tmp/round1/" + n + ".npz")
    ids = {s: i for i, s in enumerate(old["ids"])}
    rows = json.loads(Path("tmp/boards", n + ".json").read_bytes())
    assert list(old["keys"]) == [x["key"] for x in rows]
    gold = [{ids[i] for i in x["gold"]} for x in rows]
    num = len(rows)
    edges = [(i, j + num) for i, g in enumerate(gold) for j in g]
    graph = csr_matrix(
        (np.ones(len(edges)), tuple(zip(*edges))), shape=(num + len(ids),) * 2
    )
    labels = connected_components(graph, directed=False)[1][:num]
    _, unit = np.unique(labels, return_inverse=True)
    counts = np.bincount(unit)

    def values(key):
        hit = np.array([[j in g for j in t] for t, g in zip(z[key], gold)])
        s = np.array(list(map(len, gold)))
        w = 1 / np.log2(np.arange(2, 12))
        v = np.column_stack(
            [
                hit[:, :10] @ w / np.cumsum(w)[np.minimum(s, 10) - 1],
                hit[:, :10].sum(1) / s,
                hit[:, :10].sum(1) == s,
                hit.sum(1) == s,
            ]
        )
        assert np.allclose(v.mean(0), [report["metrics"][key][k] for k in names])
        return v

    names = ["ndcg10", "recall10", "fc10", "fc50"]
    out = {
        "metrics": names,
        "groups": len(counts),
        "max_group": int(counts.max()),
        "primary": report["reference"],
        "rank_sha256": report["rank_sha256"],
    }
    primary = values(out["primary"])
    for control in ("base", "dense"):
        diff = primary - values(control)
        sums = np.zeros((len(counts), 4))
        np.add.at(sums, unit, diff)
        rng = np.random.default_rng(721)
        samples = []
        for _ in range(50):
            take = rng.integers(len(counts), size=(40, len(counts)))
            samples.extend(sums[take].sum(1) / counts[take].sum(1)[:, None])
        out[control] = {
            "delta_pp": (100 * diff.mean(0)).tolist(),
            "interval_pp": (100 * np.percentile(samples, [2.5, 97.5], axis=0)).tolist(),
            "win": (diff > 1e-10).sum(0).tolist(),
            "loss": (diff < -1e-10).sum(0).tolist(),
        }
    path.with_name(path.stem + "-paired.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    print(n, mode, out["base"])


if __name__ == "__main__":
    summarize(*sys.argv[1:])
