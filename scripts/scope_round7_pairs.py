"""Check truncation intervention and cluster paired nDCG changes without refitting."""

import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scope_round6_fusion import OUT, B, checked, digest, ranks


def load():
    f = Path("tmp/pt-2026-reproduction/r3-dense.npz")
    assert (
        digest(f)
        == json.loads((OUT / "scope-round1.json").read_bytes())["inputs"][f.as_posix()]
    )
    z = np.load(f)
    ix, original = checked(z["scores"])
    sig = digest(Path("scripts/scope_round7.py"))
    masks = []
    values = []
    for i in range(0, len(ix), 8):
        p = Path("tmp/round7") / f"{i:05}.npz"
        if not p.exists():
            break
        with np.load(p) as block:
            assert block["signature"].item() == sig and np.array_equal(
                block["indices"], ix[i : i + 8]
            )
            a, mask = block["scores"], block["changed"]
            assert (
                a.shape == mask.shape == ix[i : i + 8].shape
                and np.isfinite(a).all()
                and mask.dtype == bool
            )
            assert np.array_equal(a[~mask], original[i : i + 8][~mask])
            masks.append(mask)
            values.append(a)
    return z, ix, original, np.vstack(values), np.vstack(masks)


def main():
    z, ix, original, new, mask = load()
    p = OUT / "scope-round7-R3.json"
    print(len(mask), len(ix), int(mask.sum()), int(mask.any(1).sum()))
    if len(mask) != len(ix) or not p.exists():
        return
    ref = json.loads(p.read_bytes())
    prev = json.loads((OUT / "scope-round6-fusion.json").read_bytes())
    assert ref["script"] == digest(Path("scripts/scope_round7.py"))
    assert (
        mask.sum() == ref["changed_pairs"]
        and mask.any(1).sum() == ref["affected_queries"]
    )
    ids = {u: i for i, u in enumerate(z["ordered_skill_ids"])}
    gold = [
        {ids[u] for u in json.loads(t)["skill_ids"]}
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
    w = 1 / np.log2(np.arange(2, 12))
    idcg = w.cumsum()[np.array(list(map(len, gold))) - 1]

    def scores(logits, report):
        full = np.full_like(z["scores"], -1e9)
        np.put_along_axis(full, ix, logits, axis=1)
        t = np.argpartition(-full, 14, axis=1)[:, :15]
        top = np.take_along_axis(
            t, np.argsort(-np.take_along_axis(full, t, axis=1), axis=1), axis=1
        )
        result = {}
        for key, order in dict(rerank=top, **ranks(ix, logits)).items():
            h = np.array([[j in g for j in row[:10]] for row, g in zip(order, gold)])
            result[key] = (h @ w) / idcg
            assert np.isclose(result[key].mean(), report["metrics"][key]["ndcg@10"])
        return result

    a, b = scores(original, prev), scores(new, ref)
    contrasts = {k: b[k] - a[k] for k in b}
    contrasts["protected_minus_rerank"] = b["locked_rrf"] - b["rerank"]
    out = dict(source=digest(p), components=len(counts), comparisons={})
    for k, d in contrasts.items():
        if k in b:
            assert not d[~mask.any(1)].any()
        sums = np.bincount(unit, weights=d)
        rng = np.random.default_rng(721)
        boot = []
        for _ in range(40):
            draw = rng.integers(len(counts), size=(50, len(counts)))
            boot.extend(sums[draw].sum(1) / counts[draw].sum(1))
        out["comparisons"][k] = dict(
            delta_pp=100 * d.mean(),
            ci95_pp=(100 * np.percentile(boot, [2.5, 97.5])).tolist(),
            wins=int((d > 1e-12).sum()),
            losses=int((d < -1e-12).sum()),
        )
    (OUT / "scope-round7-paired.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
