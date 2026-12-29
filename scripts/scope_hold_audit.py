"""Audit held-out ordering and new combinations. No fitting or test data."""
import json, hashlib, unicodedata
from pathlib import Path
import numpy as np


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def normalized(i):
    return " ".join(unicodedata.normalize("NFKC", rows[i]["query"]).casefold().split())


rows = list(map(json.loads, Path("tmp/boards/training.jsonl").read_bytes().splitlines()))
ids = {json.loads(t)["id"]: j for j, t in enumerate(Path("tmp/round8/skills.part").read_bytes().splitlines())}
seen, prior, used = set(), set(), set()
for n in (8, 9, 10, 12, 13, 14, 15, 17, 19, 21):
    folder = Path(f"tmp/round{n}")
    if n >= 14 and not (folder/"split.json").exists():
        continue
    split = folder / "split.json"
    meta = json.loads(split.read_bytes())
    indices = meta["indices"]
    sets = [frozenset(rows[i]["skill_ids"]) for i in indices]
    queries = {normalized(i) for i in indices}
    union = set.union(set(), *sets)
    overlap = len(union & used)
    assert not queries & seen and len(queries) == len(indices)
    assert not prior.intersection(sets)
    assert len(union) == sum(map(len, sets)) == meta["distinct_positive_ids"]
    assert n >= 13 or not overlap
    seen.update(queries)
    used.update(union)
    prior.update(sets)
    if n < 12:
        continue
    for f, digest in meta["sources"].items():
        assert sha(Path(f)) == digest
    info = dict(queries=len(indices), distinct_ids=len(union), reused_positive_ids=overlap,
                multi=sum(len(g)>1 for g in sets), split_sha=sha(split))
    print(n, info)
    result = Path(f"docs/results/scope-round{n}-transfer.json")
    if not result.exists():
        continue
    ref = json.loads(result.read_bytes())
    assert ref["split_sha"] == sha(split) and sha(folder/"ranks.npz") == ref["rank_sha"]
    z = np.load(folder/"ranks.npz")
    gold = [{ids[j] for j in g} for g in sets]
    size = np.array(list(map(len, gold)))
    w = 1/np.log2(np.arange(2, 12))
    metrics = {}
    fields = ["ndcg10", "fc10", "recall10"]
    keys = ["hybrid", "hybrid_cross", "hybrid_locked_rrf", "hybrid_rrf"]
    if n >= 14:
        method="learned" if n in (19,21) else "clauses"
        keys.extend([method, method+"_cross"])
        if n == 17:
            assert np.array_equal(z["clauses"][:,:10], z["hybrid"][:,:10])
            keys.append("unrestricted")
        fields.append("fc20")
        pools = np.load(folder/"pools.npz")
        if n in (19,21):
            keys.append("learned_rrf")
            if n==21:
                keys.append("unconstrained")
            model=Path(f"docs/results/scope-round{n}-model.json")
            assert sha(model)==ref["learned_sha"]
            from scope_rank_fit import rank
            coef=np.asarray(json.loads(model.read_bytes())["coef"])
            assert np.array_equal(np.stack([rank(a,b,coef) for a,b in zip(pools["dense"],pools["lexical"])]),z["learned"])
        else:
            info["decomposed"] = int(pools["mask"].sum())
        for key in ("hybrid", method):
            assert np.array_equal(pools[key], z[key])
    for key in keys:
        a = z[key]
        assert np.array_equal(np.sort(a), np.sort(z[key.split("_")[0]]))
        assert (np.diff(np.sort(a)) > 0).all()
        h = np.array([[j in g for j in t[:10]] for t,g in zip(a,gold)])
        metrics[key] = np.column_stack([h @ w / w.cumsum()[size-1], h.sum(1)==size, h.sum(1)/size])
        if n >= 14:
            full = [g.issubset(t) for g,t in zip(gold,a)]
            metrics[key] = np.column_stack([metrics[key],full])
        assert np.allclose(metrics[key].mean(0), [ref["metrics"][key][t] for t in fields])
    assert np.array_equal(np.sort(z["hybrid_locked_rrf"][:,:10]), np.sort(z["hybrid"][:,:10]))
    draws = np.random.default_rng(721).integers(len(size), size=(2000,len(size)))
    info.update(columns=fields, source=sha(result), contrasts_vs_cross={})
    for key in (["learned_cross","learned_rrf","unconstrained"] if n==21 else ["learned_cross","learned_rrf"] if n in (19,21) else ["clauses_cross","unrestricted"] if n == 17 else [method+"_cross"] if n >= 14 else ["hybrid_locked_rrf","hybrid_rrf","hybrid"]):
        d = metrics[key]-metrics["hybrid_cross"]
        if key == "learned_rrf":
            d = metrics[key]-metrics["hybrid_rrf"]
            key = "learned_rrf_minus_hybrid_rrf"
        if key == "unconstrained":
            d = metrics["learned"]-metrics[key]
            key = "mono_minus_unconstrained_before_cross"
        if key == "unrestricted":
            d = metrics["clauses"] - metrics["unrestricted"]
            key = "protected_minus_unrestricted_before_cross"
        rec = dict(delta_pp=(100*d.mean(0)).tolist(),
                   bounds_pp=(100*np.percentile(d[draws].mean(1), [2.5,97.5],axis=0)).tolist(),
                   gains=(d>1e-12).sum(0).tolist(),losses=(d< -1e-12).sum(0).tolist())
        info["contrasts_vs_cross"][key] = rec
        print(key, rec)
    result.with_name(result.stem+"-audit.json").write_text(json.dumps(info,indent=2)+"\n")
