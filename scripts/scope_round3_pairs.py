"""Audit fixed reranking against input order and previous baseline, including pilot-disjoint groups."""

from scope_round3 import BOARDS, D, PRE, rerank, write, sha
from pathlib import Path
import json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def audit(n, kind, expanded=False):
    stage = 4 if expanded else 3
    p = Path("docs/results") / f"scope-round{stage}-{n}-{kind}.json"
    if not p.exists():
        return
    ref = json.loads(p.read_bytes())
    f = PRE / n / "full.npz"
    assert sha(f) == ref["input_sha"]
    pool = np.load(f)
    ids = np.load(f"tmp/round1/{n}.npz")
    rows = json.loads(Path(f"tmp/boards/{n}.json").read_bytes())
    assert list(ids["keys"]) == [r["key"] for r in rows]
    lookup = {j: i for i, j in enumerate(ids["ids"])}
    gold = [set(lookup[j] for j in r["gold"]) for r in rows]
    N = len(rows)
    edges = [(i, N + j) for i, g in enumerate(gold) for j in g]
    graph = csr_matrix(
        (np.ones(len(edges)), tuple(zip(*edges))), shape=(N + len(lookup),) * 2
    )
    lab = connected_components(graph, directed=False)[1][:N]
    ix = np.random.default_rng(ref["seed"]).permutation(N)[: ref["queries"]]
    chunks = []
    for start in range(0, len(ix), 16):
        cache = json.loads((D / n / f"{start:05}.json").read_bytes())
        assert cache["source"] == ref["input_sha"] and cache["model"] == ref["model"]
        chunks.extend(cache["rows"])
    assert [r[0] for r in chunks] == list(ix)
    runs = rerank(pool["rrf10_w1.0"][ix], np.array([r[1] for r in chunks]))
    if expanded:
        from scope_round4 import compare, D as extra_dir

        tail = []
        for start in range(0, len(ix), 16):
            saved = json.loads((extra_dir / n / f"{start:05}.json").read_bytes())
            assert (
                saved["source"] == ref["input_sha"] and saved["model"] == ref["model"]
            )
            tail.extend(saved["rows"])
        assert [r[0] for r in tail] == list(ix)
        runs = compare(
            pool["rrf10_w1.0"][ix],
            np.array([r[1] for r in chunks]),
            np.array([r[1] for r in tail]),
        )
    runs["prior"] = pool["base"][ix]

    def calc(rank):
        h = np.array([[j in gold[i] for j in t[:10]] for i, t in zip(ix, rank)])
        w = 1 / np.log2(np.arange(2, 12))
        return (h @ w) / np.cumsum(w)[np.minimum([len(gold[i]) for i in ix], 10) - 1]

    v = {k: calc(r) for k, r in runs.items()}
    for k in ref["metrics"]:
        assert np.isclose(v[k].mean(), ref["metrics"][k]["ndcg10"])

    def subset(mask):
        _, unit = np.unique(lab[ix][mask], return_inverse=True)
        counts = np.bincount(unit)
        out = {
            "n": int(mask.sum()),
            "components": len(counts),
            "largest": int(counts.max()),
            "ndcg10": {k: float(x[mask].mean()) for k, x in v.items()},
        }
        target = "cross20" if expanded else "cross"
        for k in ("cross10", "prior") if expanded else ("unchanged", "prior"):
            diff = (v[target] - v[k])[mask]
            sums = np.bincount(unit, weights=diff)
            rng = np.random.default_rng(721)
            boot = []
            for _ in range(40):
                draw = rng.integers(len(counts), size=(50, len(counts)))
                boot.extend(sums[draw].sum(1) / counts[draw].sum(1))
            out[target + "_minus_" + k] = {
                "delta_pp": 100 * diff.mean(),
                "ci95_pp": (100 * np.percentile(boot, [2.5, 97.5])).tolist(),
                "wins": int((diff > 1e-12).sum()),
                "losses": int((diff < -1e-12).sum()),
            }
        return out

    result = {"source": sha(p), "sample": subset(np.ones(len(ix), bool))}
    if n == "SRA" and kind == "all":
        groups = np.array([rows[i]["group"] for i in ix])
        result["domains"] = {
            g: {
                "n": int((groups == g).sum()),
                "ndcg10": {k: float(x[groups == g].mean()) for k, x in v.items()},
            }
            for g in sorted(set(groups.tolist()))
        }
    if kind == "all":
        mask = ~np.isin(lab[ix], lab[ix[:128]])
        if mask.any():
            result["without_pilot_components"] = subset(mask)
    write(p.with_name(p.stem + "-paired.json"), result)
    print(n, kind, result["sample"])


if __name__ == "__main__":
    for n in BOARDS:
        for k in ("pilot", "all"):
            audit(n, k)
            audit(n, k, True)
