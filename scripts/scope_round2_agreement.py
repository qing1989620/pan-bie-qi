"""Exploratory fixed agreement gate. Identical policy across all inputs."""

import hashlib, json
from pathlib import Path
import numpy as np


def gate(base, dense, fused):
    agree = (base[:, :3, None] == dense[:, None, :3]).any(axis=(1, 2))
    return np.where(agree[:, None], fused, base), agree


def run(n, mode):
    folder = Path("tmp/round2") / n
    path = folder / (mode + ".npz")
    report = json.loads(Path(f"docs/results/scope-round2-{n}-{mode}.json").read_bytes())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == report["rank_sha256"]
    z = np.load(path)
    a, b, r = z["base"], z["dense"], z["rrf10_w1.0"]
    g, ok = gate(a, b, r)
    np.save(folder / (mode + "-agreement.npy"), g)
    old = np.load("tmp/round1/" + n + ".npz")
    rows = json.loads(Path("tmp/boards", n + ".json").read_bytes())
    assert list(old["keys"]) == [x["key"] for x in rows]
    ids = {v: i for i, v in enumerate(old["ids"])}
    truth = [set(ids[j] for j in x["gold"]) for x in rows]
    size = np.array(list(map(len, truth)))
    w = 1 / np.log2(np.arange(2, 12))

    def metric(x):
        hits = np.array([[j in t for j in row] for row, t in zip(x, truth)])
        return np.column_stack(
            [
                hits[:, :10] @ w / np.cumsum(w)[np.minimum(size, 10) - 1],
                hits[:, :10].sum(1) / size,
                hits[:, :10].sum(1) == size,
                hits.sum(1) == size,
            ]
        )

    base, fused, chosen = map(metric, [a, r, g])
    assert np.allclose(chosen, np.where(ok[:, None], fused, base))
    assert np.isclose(base[:, 0].mean(), report["metrics"]["base"]["ndcg10"])
    item = dict(
        input_hash=report["rank_sha256"],
        columns=["ndcg10", "recall10", "fc10", "fc50"],
        accepted=int(ok.sum()),
        total=len(ok),
        base=base.mean(0).tolist(),
        fused=fused.mean(0).tolist(),
        agreement=chosen.mean(0).tolist(),
        fusion_delta_if_agree=(fused - base)[ok].mean(0).tolist(),
        fusion_delta_if_disagree=(fused - base)[~ok].mean(0).tolist(),
    )
    print(
        n,
        mode,
        round(ok.mean(), 3),
        np.round(
            [
                item[k][0] * 100
                for k in [
                    "base",
                    "fused",
                    "agreement",
                    "fusion_delta_if_agree",
                    "fusion_delta_if_disagree",
                ]
            ],
            2,
        ),
    )
    return item


if __name__ == "__main__":
    result = {}
    for n in ("SkillRet", "R3", "SRA"):
        for mode in ("short", "full"):
            if Path(f"docs/results/scope-round2-{n}-{mode}.json").exists():
                result[n + "-" + mode] = run(n, mode)
    Path("docs/results/scope-round2-agreement.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
