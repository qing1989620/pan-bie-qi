"""Run after scope_fabric_trial.py. Fetch Fabric d82228c in tmp/fabric-source."""

import gzip, json, hashlib, time, tempfile
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from skillfabric.indexing.bm25 import build_bm25_index, search_bm25
from skillfabric.registry.models import SkillNode

P = Path("tmp/fabric")
D = Path("docs/results")
z = np.load(P / "trial.npz")
pool = z["ids"][z["idx"]]
tasks = z["tasks"]
gold = json.loads((P / "data_skillrouter_bench_relevance.json").read_bytes())
queries = {
    x["task_id"]: x["instruction_text"]
    for x in map(
        json.loads, (P / "data_skillrouter_bench_tasks.jsonl").read_bytes().splitlines()
    )
}
wanted = set(pool.flatten()) | {k for v in gold.values() for k in v["relevance"]}
docs = {}
for part in json.loads((P / "data_skillrouter_bench_manifest.json").read_bytes())[
    "hard"
]["parts"]:
    f = P / "data/skillrouter/skills" / Path(part["path"]).name
    assert "sha256:" + hashlib.sha256(f.read_bytes()).hexdigest() == part["sha256"]
    with gzip.open(f) as fp:
        for line in fp:
            x = json.loads(line)
            if x["skill_id"] in wanted:
                docs[x["skill_id"]] = [
                    str(x[k] or "") for k in ("name", "description", "body")
                ]
(P / "shortlist.json").write_text(json.dumps(docs))
print(len(docs))
from scope_dpp import select


def trial(t, keys, q):
    query = queries[t]
    items = [docs[k] for k in keys]
    nodes = [
        SkillNode(str(i), "skill", a, b, "", c) for i, (a, b, c) in enumerate(items)
    ]
    with tempfile.TemporaryDirectory(dir=P) as tmp:
        db = Path(tmp) / "local.db"
        build_bm25_index(nodes, db)
        hits = search_bm25(db, query, limit=len(keys))
        import gc

        gc.collect()
    f = np.zeros(len(keys))
    for h in hits:
        f[int(h.skill_id)] = -h.raw_score
    f /= max(1e-9, f.max())
    X = (
        TfidfVectorizer(max_features=5000, sublinear_tf=True, stop_words="english")
        .fit_transform([query] + [" ".join(x) for x in items])
        .toarray()
    )
    # Rare shared bigrams provide specific operation/object evidence.
    Y = TfidfVectorizer(
        ngram_range=(2, 2), sublinear_tf=True, stop_words="english"
    ).fit_transform([query] + [" ".join(x) for x in items])
    y = (Y[1:] @ Y[0].T).toarray().ravel()
    y /= max(1e-9, y.max())
    fused = 0.65 * q + 0.35 * f
    revised = 0.8 * fused + 0.2 * y
    return {
        "lex": list(range(50)),
        "Fabric-FTS-local": np.argsort(-f, kind="stable"),
        "DPP": select(q, X, 0),
        "residual": select(q, X, 0.85),
        "fusion": np.argsort(-fused, kind="stable"),
        "phrase": np.argsort(-revised, kind="stable"),
        "combined": select(revised, X, 0.85),
    }


runs = {}
times = []
for t, keys, q in zip(tasks, pool, z["quality"], strict=True):
    start = time.perf_counter()
    ranks = trial(t, keys, q)
    times.append(1000 * (time.perf_counter() - start))
    for k, r in ranks.items():
        runs.setdefault(k, {})[t] = keys[r].tolist()


def metrics(t, ls, k):
    g = set(gold[t]["core_gt_ids"])
    return len(g.intersection(ls[:k])) / len(g), float(g <= set(ls[:k]))


summary = {}
for split, ts in [
    ("all", tasks),
    ("multi", [t for t in tasks if len(gold[t]["core_gt_ids"]) > 1]),
]:
    for k in [5, 10, 20, 50]:
        vals = {
            name: np.asarray([metrics(t, r[t], k) for t in ts])
            for name, r in runs.items()
        }
        for name, x in vals.items():
            delta = x - vals["lex"]
            rng = np.random.default_rng(42)
            ci = np.percentile(
                delta[rng.integers(0, len(ts), (5000, len(ts)))].mean(axis=1) * 100,
                [2.5, 97.5],
                axis=0,
            )
            summary[f"{split}-{name}@{k}"] = dict(
                n=len(ts), mean=(100 * x.mean(axis=0)).tolist(), delta_ci=ci.tolist()
            )
            if k in [5, 10, 50] and split == "all":
                print(k, name, np.round(x.mean(axis=0) * 100, 2))
        if k == 50:
            assert all(np.array_equal(v, vals["lex"]) for v in vals.values())
assert {k: v[:10] for k, v in runs["lex"].items()} == json.loads(
    (D / "scope-fabric-hard.json").read_bytes()
)["runs"]["SCOPE-lex"]
print(np.percentile(times, [50, 95]))
(D / "scope-subset.json").write_text(
    json.dumps(dict(summary=summary, ms=times, runs=runs), indent=1)
)
