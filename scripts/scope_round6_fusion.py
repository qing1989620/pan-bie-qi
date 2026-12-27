"""R3: fixed shortlist-preserving and unrestricted score fusion, only after full replication."""

import hashlib, json, math
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

D = Path("tmp/round6")
B = Path("tmp/pt-benchmark/r3")
OUT = Path("docs/results")


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def ranks(ordered, logits):
    # ordered is in dense rank order. Break ties by earlier dense rank.
    positions = np.argsort(np.argsort(-logits, axis=1, kind="stable"), axis=1)
    fused = 1 / (11 + positions) + 1 / (11 + np.arange(20))

    def sorted_by(s):
        return np.take_along_axis(
            ordered, np.argsort(-s, axis=1, kind="stable"), axis=1
        )

    locked = fused.copy()
    locked[:, :10] += 1
    return dict(locked_rrf=sorted_by(locked), rrf=sorted_by(fused))


def checked(scores):
    ix = np.argsort(-scores, axis=1)[:, :20]
    sig = digest(Path("scripts/scope_round6.py"))
    arrays = []
    for start in range(0, len(ix), 8):
        f = D / f"{start:05}.npz"
        if not f.exists():
            break
        with np.load(f) as v:
            assert v["signature"].item() == sig and np.array_equal(
                v["indices"], ix[start : start + 8]
            )
            assert (
                v["scores"].shape == v["indices"].shape
                and np.isfinite(v["scores"]).all()
            )
            arrays.append(v["scores"])
    return ix, np.vstack(arrays)


def main():
    f = OUT / "scope-round6-R3.json"
    if not f.exists():
        raise SystemExit("Awaiting complete replication")
    ref = json.loads(f.read_bytes())
    assert ref["script"] == digest(Path("scripts/scope_round6.py"))
    assert all(digest(B / key) == v for key, v in ref["inputs"].items())
    src = (B / "reproduce.py").read_bytes()
    assert (
        hashlib.sha256(src).hexdigest()
        == "00c094970bacc79f265b606cf800fbec4c44d6aad1b149a9b68b15da3495f44d"
    )
    scope = dict(np=np, math=math)
    exec(src[src.index(b"METRIC_KEYS =") : src.index(b"def truncate_body")], scope)
    file = Path("tmp/pt-2026-reproduction/r3-dense.npz")
    assert (
        digest(file)
        == json.loads((OUT / "scope-round1.json").read_bytes())["inputs"][
            file.as_posix()
        ]
    )
    z = np.load(file)
    s = z["scores"]
    ix, logits = checked(s)
    assert logits.shape == ix.shape
    runs = ranks(ix, logits)
    assert np.array_equal(np.sort(ix[:, :10]), np.sort(runs["locked_rrf"][:, :10]))
    np.savez_compressed(D / "fusion.npz", **runs)
    ids = list(z["ordered_skill_ids"])
    lookup = {u: i for i, u in enumerate(ids)}
    gold = [
        {lookup[u] for u in json.loads(t)["skill_ids"]}
        for t in (B / "test.jsonl").read_bytes().splitlines()
    ]
    N = len(gold)
    edges = [(i, N + j) for i, g in enumerate(gold) for j in g]
    graph = csr_matrix(
        (np.ones(len(edges)), tuple(zip(*edges))), shape=(N + len(ids),) * 2
    )
    _, unit = np.unique(
        connected_components(graph, directed=False)[1][:N], return_inverse=True
    )
    counts = np.bincount(unit)
    rr = np.full_like(s, -1e9)
    np.put_along_axis(rr, ix, logits, axis=1)
    result = dict(source=digest(f), components=len(counts), metrics={}, comparisons={})
    nd = {}
    for key in ("embedding", "rerank", "locked_rrf", "rrf"):
        if key in runs:
            x = np.full_like(s, -1e9)
            np.put_along_axis(x, runs[key], np.arange(20, 0, -1)[None, :], axis=1)
        else:
            x = s if key == "embedding" else rr
        m = scope["metrics"](gold, x, list(range(len(ids))))
        if key in ref:
            assert m == ref[key]
        result["metrics"][key] = m
        t = np.argpartition(-x, 14, axis=1)[:, :15]
        top = np.take_along_axis(
            t, np.argsort(-np.take_along_axis(x, t, axis=1), axis=1), axis=1
        )
        hits = np.array([[j in g for j in row[:10]] for row, g in zip(top, gold)])
        w = 1 / np.log2(np.arange(2, 12))
        nd[key] = (hits @ w) / np.cumsum(w)[np.array(list(map(len, gold))) - 1]
        assert np.isclose(nd[key].mean(), m["ndcg@10"])
    for key in runs:
        for control in ("embedding", "rerank"):
            diff = nd[key] - nd[control]
            sums = np.bincount(unit, weights=diff)
            rng = np.random.default_rng(721)
            boot = []
            for _ in range(40):
                draw = rng.integers(len(counts), size=(50, len(counts)))
                boot.extend(sums[draw].sum(1) / counts[draw].sum(1))
            result["comparisons"][key + "_minus_" + control] = dict(
                delta_pp=100 * diff.mean(),
                ci95_pp=(100 * np.percentile(boot, [2.5, 97.5])).tolist(),
            )
    (OUT / "scope-round6-fusion.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
