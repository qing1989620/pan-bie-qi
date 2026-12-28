import json, hashlib, numpy as np
from pathlib import Path


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


rows = [
    json.loads(x) for x in Path("tmp/boards/training.jsonl").read_bytes().splitlines()
]
ids = {
    json.loads(x)["id"]: i
    for i, x in enumerate(Path("tmp/round8/skills.part").read_bytes().splitlines())
}
seen = set()
for n in [8, 9, 10]:
    d = Path(f"tmp/round{n}")
    split = json.loads((d / "split.json").read_bytes())
    gold = [{ids[k] for k in rows[i]["skill_ids"]} for i in split["indices"]]
    union = set.union(*gold)
    assert len(union) == sum(map(len, gold)) and not seen & union
    seen.update(union)
    path = Path(f"docs/results/scope-round{n}-transfer.json")
    if n == 8 or not path.exists():
        continue
    ref = json.loads(path.read_bytes())
    assert (
        sha(d / "ranks.npz") == ref["rank_sha"]
        and sha(d / "split.json") == ref["split_sha"]
    )
    z = np.load(d / "ranks.npz")
    s = np.array(list(map(len, gold)))
    vals = {}
    for k in ("rerank", "hybrid_cross"):
        r = z[k]
        assert np.array_equal(
            np.sort(r), np.sort(z["embedding" if k == "rerank" else "hybrid"])
        )
        h = np.array([[j in g for j in t[:10]] for t, g in zip(r, gold)])
        w = 1 / np.log2(np.arange(2, 12))
        vals[k] = np.column_stack(
            [h @ w / w.cumsum()[s - 1], h.sum(1) / s, h.sum(1) == s]
        )
        assert np.allclose(
            vals[k].mean(0),
            [ref["metrics"][k][m] for m in ("ndcg10", "recall10", "fc10")],
        )
    out = {}
    for name, mask in [("all", s > 0), ("single", s == 1), ("multi", s > 1)]:
        if not mask.any():
            continue
        a, b = [v[mask] for v in vals.values()]
        diff = b - a
        draw = np.random.default_rng(721).integers(len(a), size=(2000, len(a)))
        out[name] = dict(
            n=len(a),
            columns=["ndcg10", "recall10", "fc10"],
            dense_cross=a.mean(0).tolist(),
            hybrid_cross=b.mean(0).tolist(),
            delta_pp=(diff.mean(0) * 100).tolist(),
            interval_pp=(
                np.percentile(diff[draw].mean(1), [2.5, 97.5], axis=0) * 100
            ).tolist(),
        )
        print(n, name, len(a), a.mean(0), b.mean(0), out[name]["interval_pp"])
    path.with_name(path.stem + "-audit.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
