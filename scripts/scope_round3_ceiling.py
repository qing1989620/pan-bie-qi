"""Post-hoc fixed-candidate diagnostic. Oracle scores are never used for inference."""

import json
import numpy as np
from scope_round3 import BOARDS, D, PRE, sha, write, rerank, Path


def audit(n):
    p = Path(f"docs/results/scope-round3-{n}-all.json")
    if not p.exists():
        return
    ref = json.loads(p.read_bytes())
    pool = PRE / n / "full.npz"
    assert sha(pool) == ref["input_sha"]
    z = np.load(pool)
    old = np.load(f"tmp/round1/{n}.npz")
    ix = np.random.default_rng(ref["seed"]).permutation(ref["queries"])
    chunks = []
    for start in range(0, len(ix), 16):
        block = json.loads((D / n / f"{start:05}.json").read_bytes())
        assert block["source"] == ref["input_sha"] and block["model"] == ref["model"]
        chunks.extend(block["rows"])
    assert [x[0] for x in chunks] == list(ix)
    ranks = rerank(z["rrf10_w1.0"][ix], np.array([x[1] for x in chunks]))
    rows = json.loads(Path(f"tmp/boards/{n}.json").read_bytes())
    assert list(old["keys"]) == [r["key"] for r in rows]
    lookup = {v: i for i, v in enumerate(old["ids"])}
    gold = [{lookup[k] for k in rows[i]["gold"]} for i in ix]
    sizes = np.array([len(g) for g in gold])
    w = 1 / np.log2(np.arange(2, 12))
    cw = np.r_[0, w.cumsum()]
    results = {}
    for method in ("unchanged", "cross"):
        hit = np.array([[j in g for j in row] for g, row in zip(gold, ranks[method])])
        results[method] = hit[:, :10] @ w / cw[np.minimum(sizes, 10)]
        assert np.isclose(results[method].mean(), ref["metrics"][method]["ndcg10"])
    for k in (5, 10, 20, 50):
        count = hit[:, :k].sum(1)
        results[f"fc{k}"] = count == sizes
        if k >= 10:
            results[f"oracle_ndcg10_at_{k}"] = (
                cw[np.minimum(count, 10)] / cw[np.minimum(sizes, 10)]
            )
    assert np.isclose(results["fc10"].mean(), ref["metrics"]["cross"]["fc10"])
    masks = {
        "all": sizes > 0,
        "one": sizes == 1,
        "two": sizes == 2,
        "three_plus": sizes >= 3,
    }
    out = {}
    for key, mask in masks.items():
        if not mask.any():
            continue
        out[key] = {
            "n": int(mask.sum()),
            **{k: float(v[mask].mean()) for k, v in results.items()},
        }
        print(
            n,
            key,
            out[key]["n"],
            [round(v * 100, 2) for k, v in out[key].items() if k != "n"],
        )
    write(p.with_name(p.stem + "-ceiling.json"), {"source": sha(p), "groups": out})


if __name__ == "__main__":
    for n in BOARDS:
        audit(n)
