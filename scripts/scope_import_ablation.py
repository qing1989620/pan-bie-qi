"""Post-hoc test of avoiding reranking when a request declares Python imports."""

import ast, json
import numpy as np
from scope_round3 import BOARDS, PRE, D, Path, sha, write, rerank
from scope_board_replay import data


def has_import(text):
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(("import ", "from ")):
            try:
                tree = ast.parse(line)
            except (ValueError, SyntaxError, RecursionError):
                continue
            if any(isinstance(x, (ast.Import, ast.ImportFrom)) for x in tree.body):
                return True
    return False


def run(n):
    ref = json.loads(Path(f"docs/results/scope-round3-{n}-all.json").read_bytes())
    f = PRE / n / "full.npz"
    assert sha(f) == ref["input_sha"]
    pool = np.load(f)
    d, q = data(n)
    ids = np.load(f"tmp/round1/{n}.npz")
    assert list(ids["keys"]) == [x[0] for x in q] and list(ids["ids"]) == [
        x[0] for x in d
    ]
    ix = np.random.default_rng(ref["seed"]).permutation(len(q))
    saved = []
    for start in range(0, len(ix), 16):
        cache = json.loads((D / n / f"{start:05}.json").read_bytes())
        assert cache["source"] == ref["input_sha"] and cache["model"] == ref["model"]
        saved.extend(cache["rows"])
    assert [x[0] for x in saved] == list(ix)
    cross = rerank(pool["rrf10_w1.0"][ix], np.array([x[1] for x in saved]))["cross"]
    mask = np.array([has_import(q[i][1]) for i in ix])
    chosen = np.where(mask[:, None], pool["base"][ix], cross)
    np.save(D / n / "import-gated.npy", chosen)
    lookup = {s: i for i, s in enumerate(ids["ids"])}
    gold = [{lookup[x] for x in q[i][2]} for i in ix]
    size = np.array(list(map(len, gold)))
    w = 1 / np.log2(np.arange(2, 12))

    def calc(r):
        h = np.array([[j in g for j in row[:10]] for row, g in zip(r, gold)])
        return np.column_stack(
            [
                h @ w / np.cumsum(w)[np.minimum(size, 10) - 1],
                h[:, 0],
                h.sum(1) / size,
                h.sum(1) == size,
            ]
        )

    before = calc(cross)
    assert np.isclose(before[:, 0].mean(), ref["metrics"]["cross"]["ndcg10"])
    after = calc(chosen)
    group = np.array([q[i][3] for i in ix])

    def stats(m):
        return dict(
            n=int(m.sum()),
            triggered=int(mask[m].sum()),
            cross=before[m].mean(0).tolist(),
            gated=after[m].mean(0).tolist(),
            wins=int((after[m, 0] > before[m, 0]).sum()),
            losses=int((after[m, 0] < before[m, 0]).sum()),
        )

    out = dict(
        columns=["ndcg10", "hit1", "recall10", "fc10"],
        all=stats(np.ones(len(ix), bool)),
        groups={k: stats(group == k) for k in sorted(set(group.tolist()))},
        rank_sha=sha(D / n / "import-gated.npy"),
    )
    print(n, out["all"], out["groups"].get("bigcodebench", ""))
    return out


if __name__ == "__main__":
    assert (
        has_import("from numpy import mean")
        and not has_import("From the following list")
        and not has_import("import files from my laptop")
    )
    write(Path("docs/results/scope-import-ablation.json"), {n: run(n) for n in BOARDS})
