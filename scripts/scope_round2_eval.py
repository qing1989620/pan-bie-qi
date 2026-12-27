"""Fixed-budget comparisons. No query labels are passed to fusion."""

import sys, time, json, hashlib
from pathlib import Path
import numpy as np
from scope_board_replay import data
from src.common import format_query, format_skill


def vectors(folder, texts, limit):
    fp = hashlib.sha256(
        json.dumps(["c03c9bcee9fce92ab0262bb6dcf54d174a8ba558", limit, texts]).encode()
    ).hexdigest()
    assert (folder / "fingerprint").read_text() == fp
    a = np.vstack([np.load(p) for p in sorted(folder.glob("*.npy"))])
    assert len(a) == len(texts) and np.isfinite(a).all()
    return a[np.argsort(np.argsort(list(map(len, texts)), kind="stable"))]


def fuse(a, b, k, weight):
    out = []
    for x, y in zip(a, b):
        scores = {j: 1 / (i + k) for i, j in enumerate(x, 1)}
        for i, j in enumerate(y, 1):
            scores[j] = scores.get(j, 0) + weight / (i + k)
        out.append(sorted(scores, key=scores.get, reverse=True)[:50])
    return np.asarray(out)


def report(rank, gold):
    assert (np.diff(np.sort(rank), axis=1) > 0).all()
    hit = np.array([[j in g for j in row] for row, g in zip(rank, gold)])
    sizes = np.array(list(map(len, gold)))
    w = 1 / np.log2(np.arange(2, 12))
    nd = hit[:, :10] @ w / np.cumsum(w)[np.minimum(10, sizes) - 1]
    m = dict(hit1=hit[:, 0].mean(), ndcg10=nd.mean())
    for k in (5, 10, 20, 50):
        found = hit[:, :k].sum(1)
        m["recall" + str(k)] = (found / sizes).mean()
        m["fc" + str(k)] = (found == sizes).mean()
    mask = sizes > 1
    if mask.any():
        m["set_compat_multi"] = np.mean(
            [x[:s].all() for x, s in zip(hit, sizes) if s > 1]
        )
    return m


def verify(n, ranks, gold, result):
    import zipfile, math

    if n == "R3":
        r = Path("tmp/pt-benchmark/r3/reproduce.py").read_bytes()
        assert (
            hashlib.sha256(r).hexdigest()
            == "00c094970bacc79f265b606cf800fbec4c44d6aad1b149a9b68b15da3495f44d"
        )
        scope = dict(np=np, math=math)
        exec(r[r.index(b"METRIC_KEYS =") : r.index(b"def truncate_body")], scope)
    if n == "SRA":
        s = zipfile.ZipFile("tmp/boards/sra.zip").read(
            "SR-Agents-main/src/sragents/retrieve/metrics.py"
        )
        assert (
            hashlib.sha256(s).hexdigest()
            == "015d26997de99ba5992e4236498ac1f8018cb4314462a3d852541cc9277fb5b4"
        )
        scope = {}
        exec(s, scope)
    for k, v in ranks.items():
        assert v.min() >= 0 and v.max() < result["documents"]
        m = result["metrics"][k]
        if n == "R3":
            x = np.zeros((len(v), result["documents"]), np.float32)
            np.put_along_axis(x, v, np.arange(50, 0, -1)[None, :], 1)
            scores = scope["metrics"](gold, x, list(range(result["documents"])))
            assert np.isclose(m["set_compat_multi"], scores["set_compat"])
            assert np.isclose(m["ndcg10"], scores["ndcg@10"])
            m["official"] = scores
        if n == "SRA":
            rows = [
                dict(
                    gold_skill_ids=g,
                    retrieved=[dict(skill_id=j, score=50 - i) for i, j in enumerate(t)],
                )
                for g, t in zip(gold, v)
            ]
            scores = scope["compute_retrieval_metrics"](rows, 50)
            assert np.isclose(m["ndcg10"], scores["nDCG@10"])
            assert np.isclose(m["recall10"], scores["Recall@10"])
            m["official"] = scores


def main(n, mode):
    root = Path("tmp/round2") / n
    d, q = data(n)
    prior = np.load("tmp/round1/" + n + ".npz")
    assert list(prior["keys"]) == [x[0] for x in q] and list(prior["ids"]) == [
        x[0] for x in d
    ]
    Q = vectors(root / "queries", [format_query(x[1], max_len=8000) for x in q], 2048)
    docs = [
        format_skill(
            dict(name=a, description=b, body=c),
            desc_max=500,
            body_max=8000 if mode == "full" else 0,
        )
        for _, a, b, c in d
    ]
    F = vectors(root / mode, docs, 4096 if mode == "full" else 512)
    tie = np.random.default_rng(20261225).permutation(len(d))
    start = time.perf_counter()
    ft = F[tie].T
    dense = np.vstack(
        [
            tie[np.argsort(-(Q[i : i + 128] @ ft), axis=1, kind="stable")[:, :50]]
            for i in range(0, len(q), 128)
        ]
    )
    elapsed = time.perf_counter() - start
    base = prior["locked" if n == "R3" else "dependency"]
    ranks = {"base": base, "dense": dense}
    for k in (10, 60):
        for weight in (0.5, 1.0, 2.0):
            ranks[f"rrf{k}_w{weight}"] = fuse(dense, base, k, weight)
    if mode == "full":
        short = np.load(root / "short.npz")["dense"]
        ranks["views"] = fuse(dense, short, 10, 1)
        ranks["views_base"] = fuse(ranks["views"], base, 10, 1)
    np.savez_compressed(root / (mode + ".npz"), **ranks)
    index = {row[0]: i for i, row in enumerate(d)}
    gold = [{index[j] for j in x[2]} for x in q]
    result = {
        "dataset": n,
        "input": mode,
        "queries": len(q),
        "documents": len(d),
        "cpu_search_seconds": elapsed,
        "metrics": {k: report(v, gold) for k, v in ranks.items()},
    }
    previous = json.loads(Path("docs/results/scope-round1.json").read_bytes())
    for fn, expected in previous["inputs"].items():
        with open(fn, "rb") as fp:
            assert hashlib.file_digest(fp, "sha256").hexdigest() == expected
    for metric in ("ndcg10", "recall10"):
        assert np.isclose(
            result["metrics"]["base"][metric],
            previous[n]["locked" if n == "R3" else "dependency"][metric],
        )
    result["rank_sha256"] = hashlib.sha256(
        (root / (mode + ".npz")).read_bytes()
    ).hexdigest()
    result["reference"] = "rrf10_w1.0"
    result["groups"] = {}
    groups = np.array([x[3] for x in q])
    for group in sorted(set(groups)):
        take = np.where(groups == group)[0]
        result["groups"][group] = {
            k: report(v[take], [gold[i] for i in take])
            for k, v in ranks.items()
            if k in ("base", "dense", "rrf10_w1.0")
        }
    verify(n, ranks, gold, result)
    path = Path("docs/results") / f"scope-round2-{n}-{mode}.json"
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(path)
    print(
        n,
        mode,
        [(k, round(m["ndcg10"] * 100, 2)) for k, m in result["metrics"].items()],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
