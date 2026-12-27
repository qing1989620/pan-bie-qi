"""Offline budget replay. Fixed evidence rule and expected score for random allocation."""

import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scope_round3 import BOARDS, sha, write, PRE
from scope_round4 import compare


def expand(s):
    # No positive yes/no logit, or first two have less than a 10x odds ratio.
    second, first = np.sort(s, axis=1)[:, -2:].T
    return (first <= 0) | (first - second < np.log(10))


def run(n):
    path = Path(f"docs/results/scope-round4-{n}-all.json")
    if not path.exists():
        return
    ref = json.loads(path.read_bytes())
    N = ref["queries"]
    ix = np.random.default_rng(ref["seed"]).permutation(N)
    f = PRE / n / "full.npz"
    assert sha(f) == ref["input_sha"]
    inputs = np.load(f)["rrf10_w1.0"][ix]

    def load(stage):
        rows = []
        for start in range(0, N, 16):
            b = json.loads(Path(f"tmp/round{stage}/{n}/{start:05}.json").read_bytes())
            assert b["source"] == ref["input_sha"] and b["model"] == ref["model"]
            rows.extend(b["rows"])
        assert [r[0] for r in rows] == list(ix)
        return np.array([r[1] for r in rows]), np.array([r[2] for r in rows])

    s, t = load(3)
    mask = expand(s)
    extra, u = load(4)
    ranks = compare(inputs, s, extra)
    ids = np.load(f"tmp/round1/{n}.npz")
    lookup = {k: i for i, k in enumerate(ids["ids"])}
    rows = json.loads(Path(f"tmp/boards/{n}.json").read_bytes())
    assert list(ids["keys"]) == [r["key"] for r in rows]
    gold = [{lookup[k] for k in rows[i]["gold"]} for i in ix]
    sizes = np.array(list(map(len, gold)))
    w = 1 / np.log2(np.arange(2, 12))

    def calc(key):
        hit = np.array([[j in g for j in row[:10]] for row, g in zip(ranks[key], gold)])
        v = np.column_stack(
            [
                hit @ w / np.cumsum(w)[np.minimum(sizes, 10) - 1],
                hit.sum(1) / sizes,
                hit.sum(1) == sizes,
            ]
        )
        assert np.allclose(v.mean(0), [ref["metrics"][key][k] for k in names])
        return v

    names = ["ndcg10", "recall10", "fc10"]
    a, b = calc("cross10"), calc("cross20")
    edges = [(i, N + j) for i, g in enumerate(gold) for j in g]
    graph = csr_matrix(
        (np.ones(len(edges)), tuple(zip(*edges))), shape=(N + len(lookup),) * 2
    )
    lab = connected_components(graph, directed=False)[1][:N]

    def assess(take):
        _, unit = np.unique(lab[take], return_inverse=True)
        count = np.bincount(unit)
        x, y, m = a[take], b[take], mask[take]
        gate = np.where(m[:, None], y, x)
        rand = x + m.mean() * (y - x)
        sums = np.zeros((len(count), 4))
        np.add.at(
            sums, unit, np.column_stack([gate[:, 0], x[:, 0], m, y[:, 0] - x[:, 0]])
        )
        rng = np.random.default_rng(721)
        diffs = []
        for _ in range(40):
            j = rng.integers(len(count), size=(50, len(count)))
            g0, x0, m0, d0 = (sums[j].sum(1) / count[j].sum(1)[:, None]).T
            diffs.extend(g0 - x0 - m0 * d0)
        return dict(
            n=len(m),
            expanded=int(m.sum()),
            mean_candidates=10 + 10 * m.mean(),
            gate=gate.mean(0).tolist(),
            random_expected=rand.mean(0).tolist(),
            cross10=x.mean(0).tolist(),
            cross20=y.mean(0).tolist(),
            delta_ndcg_vs_random_pp=100 * (gate - rand)[:, 0].mean(),
            ci95_pp=(100 * np.percentile(diffs, [2.5, 97.5])).tolist(),
            summed_seconds_p50_p95=np.percentile(
                (t + mask * u)[take], [50, 95]
            ).tolist(),
            fc_wins_vs10=int((y[:, 2] > x[:, 2]).sum()),
            fc_losses_vs10=int((y[:, 2] < x[:, 2]).sum()),
        )

    out = dict(source=sha(path), columns=names, all=assess(np.ones(N, bool)))
    for num in (1, 2, 3):
        take = sizes == num if num < 3 else sizes >= 3
        if take.any():
            out[str(num) if num < 3 else "3+"] = assess(take)
    write(path.with_name(path.stem + "-budget.json"), out)
    print(n, out["all"])
    for k in ["1", "2", "3+"]:
        if k in out:
            print(k, out[k]["cross10"][2], out[k]["cross20"][2])


if __name__ == "__main__":
    for n in BOARDS:
        run(n)
