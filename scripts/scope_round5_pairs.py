"""Factorial contrasts on a frozen per-query ranking, paired by shared positive skill."""

import json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scope_round3 import BOARDS, PRE, sha, write, Path
from scope_round5 import D, K, STAGE


def effects(v):
    if "unconstrained" in v:
        return dict(monotone_minus_unconstrained=v["monotone"]-v["unconstrained"])
    base = v["base_cross"] - v["base"]
    fusion = v["fusion_cross"] - v["fusion"]
    if STAGE in (20,22):
        return dict(learned_before=v["base"]-v["fusion"],
                    learned_after=v["base_cross"]-v["fusion_cross"],
                    learned_after_rrf=v["base_rrf"]-v["fusion_rrf"],
                    rrf_on_control=v["fusion_rrf"]-v["fusion_cross"],
                    rrf_on_learned=v["base_rrf"]-v["base_cross"])
    if STAGE in (16,18,20,22):
        return dict(clause_before=v["base"]-v["fusion"],
                    clause_after=v["base_cross"]-v["fusion_cross"],
                    rerank_full=fusion, rerank_clause=base)
    return dict(
        rerank_base=base,
        rerank_fused=fusion,
        fusion_before=v["fusion"] - v["base"],
        fusion_after=v["fusion_cross"] - v["base_cross"],
        interaction=fusion - base,
    )


def summarize(v, groups, metric="ndcg10"):
    _, unit = np.unique(groups, return_inverse=True)
    counts = np.bincount(unit)
    diffs = effects(v)
    x = np.column_stack(list(diffs.values()))
    sums = np.zeros((len(counts), x.shape[1]))
    np.add.at(sums, unit, x)
    rng = np.random.default_rng(721)
    boot = []
    for _ in range(40):
        pick = rng.integers(len(counts), size=(50, len(counts)))
        boot.extend(sums[pick].sum(1) / counts[pick].sum(1)[:, None])
    intervals = np.percentile(boot, [2.5, 97.5], axis=0) * 100
    return dict(
        queries=len(unit),
        components=len(counts),
        largest=int(counts.max()),
        **{metric: {k: float(a.mean()) for k, a in v.items()}},
        contrasts={
            k: dict(
                delta_pp=100 * float(a.mean()),
                ci95_pp=intervals[:, j].tolist(),
                positive=int((a > 1e-12).sum()),
                negative=int((a < -1e-12).sum()),
            )
            for j, (k, a) in enumerate(diffs.items())
        },
    )


def audit(n):
    p = Path(f"docs/results/scope-round{STAGE}-{n}.json")
    if not p.exists():
        return
    ref = json.loads(p.read_bytes())
    f = D / n / "ranks.npz"
    assert (
        sha(f) == ref["rank_sha256"] and sha(PRE / n / "full.npz") == ref["input_sha"]
    )
    ranks = np.load(f)
    old = np.load(f"tmp/round1/{n}.npz")
    rows = json.loads(Path(f"tmp/boards/{n}.json").read_bytes())
    assert list(old["keys"]) == [r["key"] for r in rows]
    ids = {s: i for i, s in enumerate(old["ids"])}
    N = len(rows)
    ix = ranks["ix"]
    assert np.array_equal(ix, np.random.default_rng(ref["seed"]).permutation(N))
    gold = [{ids[j] for j in rows[i]["gold"]} for i in ix]
    edges = [(i, N + j) for i, g in enumerate(gold) for j in g]
    graph = csr_matrix(
        (np.ones(len(edges)), tuple(zip(*edges))), shape=(N + len(ids),) * 2
    )
    groups = connected_components(graph, directed=False)[1][:N]
    for k in ("base", "fusion"):
        assert np.array_equal(
            np.sort(ranks[k][:, :K]), np.sort(ranks[k + "_cross"][:, :K])
        )
    w = 1 / np.log2(np.arange(2, 12))
    idcg = np.cumsum(w)[np.minimum(list(map(len, gold)), 10) - 1]
    values = {}
    fc = {}
    fc20 = {}
    if STAGE in (16,18,20,22):
        assert sha(D/n/"pool.npy") == ref["pool_sha"]
        assert np.array_equal(np.load(D/n/"pool.npy")[ix], ranks["base"])
    if STAGE in (20,22):
        from scope_rank_fit import rank
        model = Path(f"docs/results/scope-round{STAGE-1}-model.json")
        assert sha(model)==ref["learned_sha"]
        coef = np.asarray(json.loads(model.read_bytes())["coef"])
        src = np.load(PRE/n/"full.npz")
        reconstructed = np.stack([rank(a,b,coef) for a,b in zip(src["dense"],src["base"],strict=True)])
        assert np.array_equal(reconstructed[ix], ranks["base"][:,:20])
        for k in ("base","fusion"):
            assert np.array_equal(np.sort(ranks[k][:,:20]),np.sort(ranks[k+"_rrf"][:,:20]))
    if STAGE == 18:
        assert np.array_equal(ranks["base"][:,:10],ranks["fusion"][:,:10])
    if STAGE in (11,16,18,20,22):
        prev = json.loads(Path(f"docs/results/scope-round4-{n}-all.json").read_bytes())
        for field in ("model", "input_sha", "queries", "documents", "seed"):
            assert prev[field] == ref[field]
        assert prev["metrics"]["cross20"] == ref["metrics"]["fusion_cross"]
    for k, m in ref["metrics"].items():
        h = np.array([[j in g for j in t[:10]] for t, g in zip(ranks[k], gold)])
        assert all(len(set(t[:K])) == K for t in ranks[k])
        fc[k] = (h.sum(1) == list(map(len, gold))).astype(float)
        assert np.isclose(fc[k].mean(), m["fc10"])
        if STAGE in (16,18,20,22):
            fc20[k] = np.array([g.issubset(t[:20]) for t,g in zip(ranks[k],gold)],dtype=float)
            assert np.isclose(fc20[k].mean(), m["fc20"])
        values[k] = h @ w / idcg
        assert np.isclose(values[k].mean(), m["ndcg10"])
    out = dict(source=sha(p), all=summarize(values, groups))
    if STAGE == 22:
        # Same fitting partition for both models. No additional cross-encoder calls.
        free = np.asarray(json.loads(model.read_bytes())["unconstrained"])
        control = np.stack([rank(a,b,free) for a,b in zip(src["dense"],src["base"],strict=True)])[ix]
        covered = np.array([g.issubset(t) for t,g in zip(control,gold,strict=True)],dtype=float)
        out["same_training_fc20"] = summarize(
            dict(monotone=fc20["base"],unconstrained=covered),groups,"fc20")
    if STAGE in (11,16,18,20,22):
        out["fc10_all"] = summarize(fc, groups, "fc10")
        out["board_sha256"] = sha(Path(f"tmp/boards/{n}.json"))
        sizes = np.array(list(map(len, gold)))
        metrics = {"ndcg10": values, "fc10": fc}
        if STAGE in (16,18,20,22):
            metrics["fc20"] = fc20
            out["fc20_all"] = summarize(fc20,groups,"fc20")
            out["methods"] = {"base":ref["base_method"] if STAGE in (18,20,22) else "whole + max clause", "fusion":"rrf10" if STAGE in (20,22) else "whole"}
        out["sensitivity"] = {}
        for label, mask in {
            "single": sizes == 1,
            "multi": sizes > 1,
            "omit_largest": groups != np.argmax(np.bincount(groups)),
        }.items():
            if mask.any():
                out["sensitivity"][label] = {
                    name: summarize({k: a[mask] for k, a in data.items()}, groups[mask], name)
                    for name, data in metrics.items()
                }
    keep = ~np.isin(groups, groups[:128])
    if keep.any():
        out["without_pilot_components"] = summarize(
            {k: v[keep] for k, v in values.items()}, groups[keep]
        )
    write(p.with_name(p.stem + "-paired.json"), out)
    print(n, out["all"]["ndcg10"], out["all"]["contrasts"]["learned_after" if STAGE in (20,22) else "clause_after" if STAGE in (16,18) else "fusion_after"])


if __name__ == "__main__":
    for n in BOARDS:
        audit(n)
