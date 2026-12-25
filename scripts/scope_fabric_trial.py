"""SkillRouter Hard. Only name, description, body and instruction enter scoring."""

from pathlib import Path
import numpy as np
import json, gzip, hashlib
from scope_board_replay import terms, lines, matrix, score, norm

P = Path("tmp/fabric")
D = Path("docs/results")
m = json.loads((P / "data_skillrouter_bench_manifest.json").read_bytes())


def checked(p, h):
    assert "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest() == h["sha256"]
    return p


scored = {r["task_id"] for r in lines(next(P.glob("*_K5_run-02*")))}
q = [
    x
    for x in lines(checked(P / "data_skillrouter_bench_tasks.jsonl", m["tasks"]))
    if x["task_id"] in scored
]
gold = json.loads(
    checked(P / "data_skillrouter_bench_relevance.json", m["relevance"]).read_bytes()
)
assert len(q) == 75
words = [terms(x["instruction_text"]) for x in q]
v = {x: i for i, x in enumerate(sorted(set().union(*map(set, words))))}
Q, _ = matrix(words, v)
Q.data[:] = 1
ids = []
meta = []


def stream():
    for part in m["hard"]["parts"]:
        f = checked(P / "data/skillrouter/skills" / Path(part["path"]).name, part)
        with gzip.open(f) as fp:
            for line in fp:
                row = json.loads(line)
                ids.append(row["skill_id"])
                h = terms(str(row["name"] or "") + " " + str(row["description"] or ""))
                meta.append(h)
                yield h + terms(str(row["body"] or ""))


M = matrix(stream(), v)
F, B, idf = score(*M)
assert len(ids) == len(set(ids)) == 79141
H = score(*matrix(meta, v))[0]
a = norm((Q @ F).toarray())
b = norm((Q @ H).toarray())
mix = (
    0.68 * a
    + 0.22 * b
    + 0.1 * (Q @ B).toarray() / np.maximum(1e-10, (Q @ idf)[:, None])
)
tie = np.random.default_rng(42).permutation(len(ids))
from scipy.sparse import save_npz

for label, arr in [("F", F), ("H", H), ("B", B), ("Q", Q)]:
    save_npz(P / (label + ".npz"), arr)
np.savez(
    P / "cache.npz",
    idf=idf,
    ids=ids,
    tie=tie,
    vocab=list(v),
    tasks=[x["task_id"] for x in q],
)
runs = {}
for label, z in [("BM25", a), ("SCOPE-lex", mix)]:
    ranks = tie[np.argsort(-z[:, tie], axis=1, kind="stable")[:, :10]]
    runs[label] = {
        x["task_id"]: [ids[i] for i in top] for x, top in zip(q, ranks, strict=True)
    }


def obs(t, selected):
    g = set(gold[t]["core_gt_ids"])
    return [len(g.intersection(selected)) / len(g), int(g <= set(selected))]


idx = tie[np.argsort(-mix[:, tie], axis=1, kind="stable")[:, :50]]
np.savez_compressed(
    P / "trial.npz",
    idx=idx,
    ids=ids,
    quality=np.take_along_axis(mix, idx, axis=1),
    tasks=[x["task_id"] for x in q],
)
summary = {}
for k in (5, 10):
    for label, r in runs.items():
        summary[f"{label}@{k}"] = list(
            100 * np.mean([obs(t, p[:k]) for t, p in r.items()], axis=0)
        )
    fabric = []
    for f in sorted(P.glob(f"*_K{k}_run*metrics.jsonl")):
        records = lines(f)
        assert len(records) == 75 and {x["task_id"] for x in records} == set(
            runs["BM25"]
        )
        for x in records:
            vals = obs(x["task_id"], x["prediction_ids"])
            assert np.allclose(vals, [x["recall"], x["full_coverage"]])
            fabric.append(vals)
    assert len(fabric) == 225
    summary[f"Fabric@{k}"] = list(100 * np.mean(fabric, axis=0))
print(summary)
(D / "scope-fabric-hard.json").write_text(
    json.dumps(dict(summary=summary, runs=runs), indent=2), encoding="utf8"
)
