"""Check ranks against pinned official evaluators and paired query intervals."""

from scope_round1 import P, OUT, np, json, Path, hashlib
import zipfile
import math


def sha(b):
    return hashlib.sha256(b).hexdigest()


s = zipfile.ZipFile(P / "sra.zip").read(
    "SR-Agents-main/src/sragents/retrieve/metrics.py"
)
assert sha(s) == "015d26997de99ba5992e4236498ac1f8018cb4314462a3d852541cc9277fb5b4"
a = {}
exec(s, a)
r = Path("tmp/pt-benchmark/r3/reproduce.py").read_bytes()
assert sha(r) == "00c094970bacc79f265b606cf800fbec4c44d6aad1b149a9b68b15da3495f44d"
b = dict(np=np, math=math)
exec(r[r.index(b"METRIC_KEYS =") : r.index(b"def truncate_body")], b)
stats = {}
inputs = [
    P / name for name in ["sra.zip", "queries.jsonl", "skills.jsonl", "qrels.jsonl"]
] + list(
    map(
        Path,
        [
            "tmp/pt-benchmark/r3/test.jsonl",
            "tmp/pt-benchmark/r3/skills_test.jsonl",
            "tmp/pt-2026-reproduction/r3-dense.npz",
        ],
    )
)
stats["inputs"] = {str(f.as_posix()): sha(f.read_bytes()) for f in inputs}
for n in ["R3", "SkillRet", "SRA"]:
    f = OUT / (n + ".npz")
    z = np.load(f)
    rows = json.loads((P / (n + ".json")).read_bytes())
    ids = z["ids"].tolist()
    assert list(z["keys"]) == [x["key"] for x in rows] and len(set(ids)) == len(ids)
    gold = [set(x["gold"]) for x in rows]
    groups = np.array([x["group"] for x in rows])
    names = ["hit1", "ndcg10", "recall10", "complete10"]

    def measure(rank):
        assert (
            rank.min() >= 0
            and rank.max() < len(ids)
            and (np.diff(np.sort(rank), axis=1) > 0).all()
        )
        h = np.array([[ids[j] in g for j in t[:10]] for g, t in zip(gold, rank)])
        w = 1 / np.log2(np.arange(2, 12))
        sizes = np.array(list(map(len, gold)))
        return np.column_stack(
            [
                h[:, 0],
                h @ w / np.cumsum(w)[np.minimum(sizes, 10) - 1],
                h.sum(1) / sizes,
                h.sum(1) == sizes,
            ]
        )

    # Resample connected components so shared gold skills stay together.
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    lookup = {u: i for i, u in enumerate(ids)}
    edges = [(i, len(rows) + lookup[g]) for i, gs in enumerate(gold) for g in gs]
    graph = csr_matrix(
        (np.ones(len(edges)), tuple(zip(*edges))), shape=(len(rows) + len(ids),) * 2
    )
    labels = connected_components(graph, directed=False)[1][: len(rows)]
    _, unit = np.unique(labels, return_inverse=True)
    counts = np.bincount(unit)
    old = measure(z["old"])
    out = {"sha256": sha(f.read_bytes()), "n": len(rows)}
    for k in z.files[2:]:
        rank = z[k]
        v = measure(rank)
        m = dict(zip(names, v.mean(0)))
        m["coverage_ceiling"] = {
            str(c): float(
                np.mean(
                    [g.issubset({ids[j] for j in t[:c]}) for g, t in zip(gold, rank)]
                )
            )
            for c in (10, 20, 50)
        }
        assert np.isclose(m["coverage_ceiling"]["10"], m["complete10"])
        delta = v - old
        rng = np.random.default_rng(721)
        samples = np.vstack(
            [delta[rng.integers(len(v), size=(50, len(v)))].mean(1) for _ in range(40)]
        )
        m["delta_ci95_vs_old"] = np.percentile(samples, [2.5, 97.5], axis=0).tolist()
        m["wins_losses_ndcg"] = [int((delta[:, 1] * i > 1e-12).sum()) for i in [1, -1]]
        m["components"] = len(counts)
        m["largest_component"] = int(counts.max())
        sums = np.bincount(unit, weights=delta[:, 1])
        boot = []
        for _ in range(40):
            draw = rng.integers(len(counts), size=(50, len(counts)))
            boot.extend(sums[draw].sum(1) / counts[draw].sum(1))
        m["component_ci95_ndcg"] = np.percentile(boot, [2.5, 97.5]).tolist()
        if n == "R3":
            x = np.zeros((len(rows), len(ids)), np.float32)
            np.put_along_axis(
                x, rank, np.arange(50, 0, -1, dtype=np.float32)[None, :], 1
            )
            m["official"] = b["metrics"](gold, x, ids)
            assert np.isclose(m["official"]["ndcg@10"], m["ndcg10"])
            if "locked" in k:
                assert np.array_equal(np.sort(rank[:, :10]), np.sort(z["R3"][:, :10]))
        if n == "SRA":
            m["official"] = {}
            for group in sorted(set(groups)):
                rec = [
                    dict(
                        gold_skill_ids=gold[i],
                        retrieved=[
                            dict(skill_id=ids[j], score=50 - l)
                            for l, j in enumerate(rank[i])
                        ],
                    )
                    for i in np.where(groups == group)[0]
                ]
                m["official"][group] = a["compute_retrieval_metrics"](rec, 50)
                assert np.isclose(
                    m["official"][group]["nDCG@10"], v[groups == group, 1].mean()
                )
        print(n, k, np.round(v.mean(0) * 100, 3), m["wins_losses_ndcg"], flush=True)
        out[k] = m
    stats[n] = out
Path("docs/results/scope-round1.json").write_text(json.dumps(stats, indent=2) + "\n")
