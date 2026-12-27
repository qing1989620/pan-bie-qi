"""Offline exploratory evaluation. Run from repo with PYTHONPATH=src."""

import sys
import hashlib
import re
from scope_board_replay import (
    P,
    data,
    terms,
    matrix,
    score,
    norm,
    np,
    json,
    Path,
)

OUT = Path("tmp/round1")
OUT.mkdir(exist_ok=True)


def phrases(w):
    return list(zip(w, w[1:]))


def vocab(rows):
    return {t: i for i, t in enumerate(sorted(set().union(*map(set, rows))))}


def retrieve(n, d, queries):
    words = [terms(x) for x in queries]
    v = vocab(words)
    Q, _ = matrix(words, v)
    Q.data[:] = 1
    pairs = list(map(phrases, words))
    pv = vocab(pairs)
    A, _ = matrix(pairs, pv)
    A.data[:] = 1
    head = [terms((a or "") + " " + (b or "")) for _, a, b, c in d]
    H = score(*matrix(head, v))[0]

    def full():
        for m, (_, a, b, c) in zip(head, d):
            yield m + terms(c or "")

    F, B, idf = score(*matrix(full(), v))
    T = score(*matrix((phrases(m) for m in full()), pv))[0]
    tie = np.random.default_rng(20261225).permutation(len(d))
    if n == "R3":
        z = np.load("tmp/pt-2026-reproduction/r3-dense.npz")
        assert (
            list(z["ordered_skill_ids"]) == [x[0] for x in d]
            and z["test_sha256"].item()
            == hashlib.sha256(
                Path("tmp/pt-benchmark/r3/test.jsonl").read_bytes()
            ).hexdigest()
        )
        dense = z["scores"]
    imports = [
        terms(" ".join(re.findall(r"(?m)^\s*(?:from|import)\s+([a-zA-Z_][\w.]*)", q)))
        for q in queries
    ]
    dependencies = matrix(imports, v)[0]
    dependencies.data[:] = 1
    out = {}
    for i in range(0, len(words), 48):
        m = Q[i : i + 48]
        f = norm((m @ F).toarray())
        base = (
            0.68 * f
            + 0.22 * norm((m @ H).toarray())
            + 0.1 * (m @ B).toarray() / np.maximum((m @ idf)[:, None], 1e-10)
        )
        p = norm((A[i : i + 48] @ T).toarray())
        new = 0.75 * base + 0.25 * p

        def top(x):
            return tie[np.argsort(-x[:, tie], axis=1, kind="stable")[:, :50]]

        if n == "R3":
            s = dense[i : i + 48]
            t = top(s)
            ranks = {"R3": t, "old": top(s + 0.02 * base)}
            for name, signal in [("locked", base), ("phrase_locked", new)]:
                r = t.copy()
                sub = np.take_along_axis(s + 0.02 * signal, t[:, :10], 1)
                r[:, :10] = np.take_along_axis(
                    t[:, :10], np.argsort(-sub, axis=1, kind="stable"), 1
                )
                ranks[name] = r
        else:
            ranks = {"BM25": top(f), "old": top(base), "phrase": top(new)}
            deps = dependencies[i : i + 48]
            prior = 0.7 * norm((deps @ H).toarray()) + 0.3 * norm((deps @ F).toarray())
            ranks["dependency"] = top(
                np.where(
                    prior.max(1, keepdims=True) > 0, 0.55 * base + 0.45 * prior, new
                )
            )
        for k, a in ranks.items():
            out.setdefault(k, []).append(a)
    return {k: np.vstack(a) for k, a in out.items()}


def run(n):
    d, q = data(n)
    ids = np.array([x[0] for x in d])
    print(n, len(d), len(q), flush=True)
    ranks = retrieve(n, d, [x[1] for x in q])
    np.savez_compressed(OUT / (n + ".npz"), ids=ids, keys=[x[0] for x in q], **ranks)
    old = json.loads((P / (n + ".json")).read_bytes())
    assert len(old) == len(q)
    for i, (key, _, g, _) in enumerate(q):
        assert key == old[i]["key"] and set(g) == set(old[i]["gold"])
        assert (
            list(ids[ranks["old"][i, :10]])
            == old[i]["ranks"]["R3+SCOPE-lex" if n == "R3" else "SCOPE-lex"]
        )
    print("verified", n)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        run(n)
