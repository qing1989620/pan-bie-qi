"""Candidate-only ablation: same first ten, ten extra slots, no relevance labels at selection."""

from pathlib import Path
import json, hashlib
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build(full, short):
    old = full["rrf10_w1.0"]
    pools = {"prefix": old[:, :20]}
    for name, streams in [
        ("balanced", [full["base"], full["dense"]]),
        ("three", [full["base"], full["dense"], short["dense"]]),
    ]:
        rows = []
        for i, row in enumerate(old):
            alternate = np.stack([s[i] for s in streams], axis=1).ravel()
            rows.append(list(dict.fromkeys([*row[:10], *alternate]))[:20])
        pools[name] = np.asarray(rows)
    for x in pools.values():
        assert x.shape == (len(old), 20) and np.array_equal(x[:, :10], old[:, :10])
        assert (np.diff(np.sort(x), axis=1) > 0).all()
    return pools


def run(n):
    folder = Path("tmp/round2") / n
    sources = {}
    for mode in ("short", "full"):
        p = folder / (mode + ".npz")
        sources[mode] = digest(p)
        assert (
            sources[mode]
            == json.loads(
                Path(f"docs/results/scope-round2-{n}-{mode}.json").read_bytes()
            )["rank_sha256"]
        )
    pools = build(np.load(folder / "full.npz"), np.load(folder / "short.npz"))
    path = Path("tmp/round4") / (n + ".npz")
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, **pools)
    ids = np.load("tmp/round1/" + n + ".npz")
    lookup = {j: i for i, j in enumerate(ids["ids"])}
    rows = json.loads(Path("tmp/boards", n + ".json").read_bytes())
    assert list(ids["keys"]) == [r["key"] for r in rows]
    gold = [{lookup[k] for k in r["gold"]} for r in rows]
    N = len(gold)
    edges = [(i, N + j) for i, g in enumerate(gold) for j in g]
    graph = csr_matrix(
        (np.ones(len(edges)), tuple(zip(*edges))), shape=(N + len(lookup),) * 2
    )
    lab = connected_components(graph, directed=False)[1][:N]
    _, unit = np.unique(lab, return_inverse=True)
    counts = np.bincount(unit)
    size = np.array(list(map(len, gold)))
    out = dict(
        inputs=sources, rank_hash=digest(path), n=N, groups=len(counts), policies={}
    )
    for k, v in pools.items():
        assert v.min() >= 0 and v.max() < len(lookup)
        found = np.array([len(g.intersection(row)) for g, row in zip(gold, v)])
        fc = (found == size).astype(float)
        if k == "prefix":
            original = fc
        diff = fc - original
        sums = np.bincount(unit, weights=diff)
        rng = np.random.default_rng(721)
        boot = []
        for _ in range(40):
            draw = rng.integers(len(counts), size=(50, len(counts)))
            boot.extend(sums[draw].sum(1) / counts[draw].sum(1))
        out["policies"][k] = dict(
            recall20=(found / size).mean(),
            fc20=fc.mean(),
            fc20_multi=fc[size > 1].mean(),
            wins=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
            delta_pp=100 * diff.mean(),
            ci95_pp=(100 * np.percentile(boot, [2.5, 97.5])).tolist(),
        )
        print(
            n,
            k,
            round(fc.mean() * 100, 2),
            round(fc[size > 1].mean() * 100, 2),
            np.round(out["policies"][k]["ci95_pp"], 2),
        )
    assert np.isclose(
        original.mean(),
        json.loads(Path(f"docs/results/scope-round2-{n}-full.json").read_bytes())[
            "metrics"
        ]["rrf10_w1.0"]["fc20"],
    )
    return out


if __name__ == "__main__":
    result = {n: run(n) for n in ("SkillRet", "R3", "SRA")}
    Path("docs/results/scope-round4-pools.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
