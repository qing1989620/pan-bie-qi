"""Local runner. Use pinned upstream projects on PYTHONPATH. No external model calls."""

import sys, json, gzip, hashlib, time
from pathlib import Path
import numpy as np
import torch
from src.common import (
    load_embedding_model,
    load_reranker_model,
    format_query,
    format_skill,
    encode_texts,
)
from src.run_open_model_eval import score_candidates_with_reranker
from src.metrics import recall_at_k, full_coverage_at_k
from scipy.special import expit
from scope_dpp import select

P = Path("tmp/fabric")
D = Path("docs/results")
W = Path("tmp/sr-run")
W.mkdir(exist_ok=True)
root = Path("tmp/sr-official/data/eval_core")
g = json.loads((root / "relevance.json").read_bytes())
tasks = {
    x["task_id"]: x["instruction_text"]
    for x in map(json.loads, (root / "tasks.jsonl").read_bytes().splitlines())
    if g[x["task_id"]]["task_type"] != "generic_only"
}
assert len(tasks) == 75 and torch.cuda.is_available()
device = torch.device("cuda")


def checkpoint(name):
    p = Path("tmp/sr-" + name)
    m = json.loads((p / "meta.api").read_bytes())
    assert (
        m["sha"]
        == {
            "Embedding": "c03c9bcee9fce92ab0262bb6dcf54d174a8ba558",
            "Reranker": "78986e1142d12857cfd85b8005e62902cd42d858",
        }[name]
    )
    for x in m["siblings"]:
        if "lfs" in x:
            with (p / x["rfilename"]).open("rb") as fp:
                assert (
                    hashlib.file_digest(fp, "sha256").hexdigest() == x["lfs"]["sha256"]
                )
    return str(p)


def getdocs(want=None):
    docs = {}
    for f in sorted((P / "data/skillrouter/skills").glob("*.gz")):
        with gzip.open(f) as fp:
            for line in fp:
                x = json.loads(line)
                if want is None or x["skill_id"] in want:
                    docs[x["skill_id"]] = x
    return docs


def report(name, ranks):
    metrics = {}
    for tag, ts in [
        ("all", tasks),
        ("multi", [t for t in tasks if len(g[t]["core_gt_ids"]) > 1]),
    ]:
        for k in (5, 10, 20, 50, 200):
            if k > min(map(len, ranks.values())):
                continue
            vals = []
            for t in ts:
                gt = set(g[t]["core_gt_ids"])
                vals.append(
                    [recall_at_k(ranks[t], gt, k), full_coverage_at_k(ranks[t], gt, k)]
                )
            metrics[tag + str(k)] = (100 * np.mean(vals, axis=0)).round(4).tolist()
    print(name, metrics, flush=True)
    (D / f"sr-{name}.json").write_text(
        json.dumps(dict(metrics=metrics, ranks=ranks), indent=1)
    )

    from scope_progress import refresh

    refresh()


def rerank(inputs, docs):
    m, tok = load_reranker_model(checkpoint("Reranker"))
    m.to(device).eval()

    # Only last token logits are used by upstream scorer.
    def last(**kw):
        return m(**kw, use_cache=False, logits_to_keep=1)

    for name, pool in inputs.items():
        cache = W / (name + ".json")
        scores = json.loads(cache.read_bytes()) if cache.exists() else {}
        start = time.monotonic()
        for i, (t, query) in enumerate(tasks.items()):
            ids = pool[t][:50]
            if t in scores:
                assert list(scores[t]) == ids
                continue
            if name == "dense-easy":
                prior = json.loads((W / "dense-hard.json").read_bytes())[t]
                if list(prior) == ids:
                    scores[t] = prior
                    continue
            items = [docs[k] for k in ids]

            def batch(items, n):
                return score_candidates_with_reranker(
                    last, tok, query, items, "flat-full", 4096, n, device
                )

            try:
                res = batch(items, 5)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                res = batch(items, 1)
            assert np.isfinite(res).all()
            scores[t] = dict(zip(ids, res, strict=True))
            cache.with_suffix(".tmp").write_text(json.dumps(scores))
            cache.with_suffix(".tmp").replace(cache)
            if i % 5 == 0:
                print(
                    name, i + 1, "/75", round(time.monotonic() - start, 1), flush=True
                )
        cache.write_text(json.dumps(scores))
        for k in (20, 50):
            report(
                name + str(k),
                {
                    t: sorted(list(row)[:k], key=row.get, reverse=True)
                    for t, row in scores.items()
                },
            )
        if name.startswith("dense"):
            vec = np.load(W / "selected.npz")
            v = dict(zip(vec["ids"], vec["X"]))
            ranks = {}
            for i, t in enumerate(tasks):
                a = scores[t]
                X = np.stack([vec["Q"][i]] + [v[j] for j in a]).astype(float)
                X /= np.maximum(1e-10, np.linalg.norm(X, axis=1, keepdims=True))
                ranks[t] = np.array(list(a))[
                    select(expit(list(a.values())), X, 0.85, shifted=True)
                ].tolist()
            report(name + "DSR", ranks)


if __name__ == "__main__" and sys.argv[1] == "fusion":
    pool = json.loads((D / "scope-replay.json").read_bytes())["runs"]["rrf"]
    rerank({"fusion": pool}, getdocs({k for row in pool.values() for k in row[:50]}))


def dense():
    tiers = json.loads(Path("tmp/sr-data/tiers.json").read_bytes())
    ids = tiers["hard"]
    texts = []
    for f in sorted(Path("tmp/sr-data/hard").glob("*.gz")):
        with gzip.open(f) as fp:
            for line in fp:
                x = json.loads(line)
                assert ids[len(texts)] == x["skill_id"]
                texts.append(format_skill(x, desc_max=500, body_max=8000))
    assert len(texts) == len(ids)
    m, tok = load_embedding_model(checkpoint("Embedding"))
    m.to(device).eval()
    m.config.use_cache = False

    def enc(texts, n):
        try:
            return encode_texts(m, tok, texts, 4096, n, device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            return encode_texts(m, tok, texts, 4096, 1, device)

    Q = enc([format_query(q, max_len=2000) for q in tasks.values()], 8)

    # Encode identical inputs once. No label-dependent candidate pruning.
    unique = list(dict.fromkeys(texts))
    ix = dict(zip(unique, range(len(unique))))
    positions = [ix[s] for s in texts]
    del ix, texts
    order = sorted(range(len(unique)), key=lambda i: len(unique[i]))
    print("unique", len(order), flush=True)
    blocks = []
    start = time.monotonic()
    for i in range(0, len(order), 256):
        chunk = [unique[j] for j in order[i : i + 256]]
        digest = hashlib.sha256(json.dumps(chunk).encode()).hexdigest()
        f = W / (digest + ".pt")
        if f.exists():
            block = torch.load(f, map_location="cpu", weights_only=True)
        else:
            # Minimize padding inside a cache block without changing its output order.
            lengths = tok(chunk, truncation=True, max_length=4096, return_length=True)[
                "length"
            ]
            perm = sorted(range(len(chunk)), key=lengths.__getitem__)
            batches = []
            cursor = 0
            while cursor < len(perm):
                n = min(8, len(perm) - cursor)
                while n > 1 and n * lengths[perm[cursor + n - 1]] > 8192:
                    n -= 1
                batches.append(enc([chunk[j] for j in perm[cursor : cursor + n]], n))
                cursor += n
            block = torch.cat(batches)[np.argsort(perm)]
            assert torch.isfinite(block).all() and len(block) == len(chunk)
            torch.save(block, f.with_suffix(".tmp"))
            f.with_suffix(".tmp").replace(f)
        assert block.shape == (len(chunk), Q.shape[1]) and torch.isfinite(block).all()
        blocks.append(block)
        print(
            "encoded",
            i + len(chunk),
            len(order),
            "elapsed",
            round(time.monotonic() - start),
            flush=True,
        )
    X = torch.cat(blocks)[np.argsort(order)][positions]
    m = None
    del blocks
    unique = []
    torch.cuda.empty_cache()
    pools = {}
    indices = {k: i for i, k in enumerate(ids)}
    for tier in ["hard", "easy"]:
        names = tiers[tier]
        scores = Q @ X[[indices[k] for k in names]].T
        ranks = {
            t: [names[j] for j in torch.topk(s, 200).indices.tolist()]
            for t, s in zip(tasks, scores)
        }
        report("retrieve-" + tier, ranks)
        pools["dense-" + tier] = ranks
    wanted = sorted(
        {k for pool in pools.values() for row in pool.values() for k in row[:50]}
    )
    np.savez(
        W / "selected.npz",
        ids=wanted,
        Q=Q.float().numpy(),
        X=X[[indices[k] for k in wanted]].float().numpy(),
    )
    del X
    rerank(pools, getdocs(set(wanted)))


if __name__ == "__main__" and sys.argv[1] == "dense":
    dense()
