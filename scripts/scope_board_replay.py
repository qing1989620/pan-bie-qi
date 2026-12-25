"""Run from repo with PYTHONPATH=src. Offline retrieval only, no agent inference."""

import hashlib
import io
import json
import sys
import zipfile
from array import array
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from skill_discriminator.pt_retrieval import terms

P = Path("tmp/boards")


def lines(f):
    return [json.loads(x) for x in f.open(encoding="utf8")]


def data(n):
    if n == "R3":
        b = P.parent / "pt-benchmark/r3"
        d = lines(b / "skills_test.jsonl")
        q = lines(b / "test.jsonl")
        return [(x["id"], *x["text"].split(" | ", 2)) for x in d], [
            (str(i), x["query"], x["skill_ids"], x["direction"])
            for i, x in enumerate(q)
        ]
    if n == "SkillRet":
        d = lines(P / "skills.jsonl")
        g = defaultdict(list)
        for x in lines(P / "qrels.jsonl"):
            if x["relevance"] > 0:
                g[x["query_id"]].append(x["skill_id"])
        return [(x["id"], x["name"], x["description"], x["skill_md"]) for x in d], [
            (x["id"], x["query"], g[x["id"]], "all") for x in lines(P / "queries.jsonl")
        ]
    z = zipfile.ZipFile(P / "sra.zip")
    assert z.comment.startswith(b"277fd8d")
    w = zipfile.ZipFile(
        io.BytesIO(z.read("SR-Agents-main/data/bench/corpus/corpus.json.zip"))
    )
    d = json.load(w.open("corpus.json"))
    q = [
        x
        for f in sorted(z.namelist())
        if "/bench/instances/" in f and f.endswith(".json")
        for x in json.loads(z.read(f))
    ]
    return [(x["skill_id"], x["name"], x["description"], x["content"]) for x in d], [
        (x["instance_id"], x["question"], x["skill_annotations"], x["dataset"])
        for x in q
    ]


def matrix(rows, v):
    ptr = array("i", [0])
    col = array("i")
    val = array("f")
    length = []
    for words in rows:
        length.append(len(words))
        for t, k in Counter(words).items():
            if t in v:
                col.append(v[t])
                val.append(k)
        ptr.append(len(col))
    return csr_matrix(
        (np.asarray(val), np.asarray(col), np.asarray(ptr)), shape=(len(length), len(v))
    ), np.array(length)


def score(x, l):
    df = np.bincount(x.indices, minlength=x.shape[1])
    idf = np.log((len(l) + 1) / (df + 0.5)) * (df > 0)
    b = x.copy()
    b.data[:] = 1
    x.data[:] = (
        2.2
        * x.data
        / (x.data + np.repeat(1.2 * (0.25 + 0.75 * l / l.mean()), np.diff(x.indptr)))
    )
    return x.multiply(idf).T.tocsr(), b.multiply(idf).T.tocsr(), idf


def norm(x):
    return x / np.maximum(1e-10, x.max(1, keepdims=True))


def run(n):
    d, q = data(n)
    print(n, len(d), len(q), flush=True)
    ids = [x[0] for x in d]
    universe = set(ids)
    assert all(g and set(g) <= universe for _, _, g, _ in q)
    words = [terms(x[1]) for x in q]
    v = {t: i for i, t in enumerate(sorted(set().union(*map(set, words))))}
    Q, _ = matrix(words, v)
    Q.data[:] = 1
    meta = [terms((a or "") + " " + (b or "")) for _, a, b, c in d]
    H = score(*matrix(meta, v))[0]
    F, B, idf = score(
        *matrix((m + terms(c or "") for m, (_, a, b, c) in zip(meta, d)), v)
    )
    if n == "R3":
        z = np.load(P.parent / "pt-2026-reproduction/r3-dense.npz")
        assert (
            list(z["ordered_skill_ids"]) == ids
            and hashlib.sha256(
                (P.parent / "pt-benchmark/r3/test.jsonl").read_bytes()
            ).hexdigest()
            == z["test_sha256"].item()
        )
        dense = z["scores"]
        fused = np.empty_like(dense, dtype=float)
    out = []
    # Deterministic tie ordering independent of corpus layout
    tie = np.random.default_rng(20261225).permutation(len(d))
    for i in range(0, len(q), 64):
        m = Q[i : i + 64]
        full = norm((m @ F).toarray())
        head = norm((m @ H).toarray())
        scope = (
            0.68 * full
            + 0.22 * head
            + 0.10 * (m @ B).toarray() / np.maximum((m @ idf)[:, None], 1e-10)
        )
        scores = {"BM25": full, "SCOPE-lex": scope}
        if n == "R3":
            fused[i : i + 64] = dense[i : i + 64] + 0.02 * scope
            scores.update(
                {
                    "R3": dense[i : i + 64],
                    "R3+SCOPE-lex": dense[i : i + 64] + 0.02 * scope,
                }
            )
        ranked = {
            k: tie[np.argsort(-a[:, tie], axis=1, kind="stable")[:, :10]]
            for k, a in scores.items()
        }
        for j, (key, _, gold, group) in enumerate(q[i : i + 64]):
            out.append(
                {
                    "key": key,
                    "group": group,
                    "gold": gold,
                    "ranks": {k: [ids[l] for l in a[j]] for k, a in ranked.items()},
                }
            )
    (P / (n + ".json")).write_text(json.dumps(out), encoding="utf8")
    if n == "R3":
        import runpy

        script = P.parent / "pt-benchmark/r3/reproduce.py"
        assert (
            hashlib.sha256(script.read_bytes()).hexdigest()
            == "00c094970bacc79f265b606cf800fbec4c44d6aad1b149a9b68b15da3495f44d"
        )
        metric = runpy.run_path(str(script))["metrics"]
        result = {
            k: metric([r[2] for r in q], s, ids)
            for k, s in [("dense", dense), ("fused", fused)]
        }
        Path("docs/results/scope-r3-official-metrics.json").write_text(
            json.dumps(result, indent=2)
        )
        print(result)
    print("done", n, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
