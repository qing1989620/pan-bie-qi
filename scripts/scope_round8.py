"""Resume by rerunning from root with PYTHONPATH=tmp/sr-official;src."""

import time, os, json, hashlib, traceback, subprocess, sys, msvcrt
from pathlib import Path

MULTI = "--multi" in sys.argv
PROTECT = "--protect" in sys.argv
REPEAT = PROTECT or "--repeat" in sys.argv
CLAUSES = REPEAT or "--clauses" in sys.argv
MONO = "--mono" in sys.argv
LEARNED = MONO or "--learned" in sys.argv
COMBO = LEARNED or CLAUSES or "--combo" in sys.argv
HOLD = COMBO or "--hold" in sys.argv
NEXT = HOLD or MULTI or "--next" in sys.argv
ROUND = 21 if MONO else 19 if LEARNED else 17 if PROTECT else 15 if REPEAT else 14 if CLAUSES else 13 if COMBO else 12 if HOLD else 10 if MULTI else 9 if NEXT else 8
D = Path(f"tmp/round{ROUND}")
D.mkdir(exist_ok=True)


def check():
    if Path("STOP").exists() or Path("tmp/STOP").exists() or any(Path(f"tmp/round{i}/STOP").exists() for i in range(2, ROUND + 1)):
        sys.exit("STOP")


check()
guards = []
for i in range(2, ROUND):
    guard = Path(f"tmp/round{i}/worker.lock").open("a+b")
    msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
    guards.append(guard)
lock = (D / "worker.lock").open("a+b")
msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
(D / "pid").write_text(str(os.getpid()))


def log(*args):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *args, flush=True)


log("start", os.getpid())
import torch
import numpy as np
from src.common import load_embedding_model, format_query, format_skill, encode_texts
from scope_round3 import sha, write
from scope_round6_fusion import ranks
from scope_round2_eval import report
from src.common import load_reranker_model
from src.run_open_model_eval import score_candidates_with_reranker

modelpath = Path("tmp/sr-Embedding")
meta = json.loads((modelpath / "meta.api").read_bytes())
assert meta["sha"] == "c03c9bcee9fce92ab0262bb6dcf54d174a8ba558"
for item in meta["siblings"]:
    if "lfs" in item:
        with (modelpath / item["rfilename"]).open("rb") as stream:
            assert (
                hashlib.file_digest(stream, "sha256").hexdigest()
                == item["lfs"]["sha256"]
            )
device = torch.device("cuda")
log(torch.cuda.get_device_name(), meta["sha"])
model, tok = load_embedding_model(str(modelpath))
model.to(device).eval()
model.config.use_cache = False


def encode(texts, folder, limit):
    folder.mkdir(exist_ok=True, parents=True)
    fingerprint = hashlib.sha256(
        json.dumps([meta["sha"], limit, texts]).encode()
    ).hexdigest()
    marker = folder / "fingerprint"
    if marker.exists():
        assert marker.read_text() == fingerprint
    else:
        marker.write_text(fingerprint)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for j in range(0, len(order), 32):
        check()
        path = folder / f"{j:06}.npy"
        if path.exists():
            continue
        batch = [texts[i] for i in order[j : j + 32]]
        size = 4 if limit > 1024 and len(batch[-1]) > 3500 else 8
        while True:
            try:
                a = encode_texts(model, tok, batch, limit, size, device).float().numpy()
                break
            except torch.cuda.OutOfMemoryError:
                if size == 1:
                    raise
                size //= 2
                log("oom retry", size)
                torch.cuda.empty_cache()
        assert np.isfinite(a).all() and len(a) == len(batch)
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as f:
            np.save(f, a)
        tmp.replace(path)
        log(
            folder,
            min(len(order), j + 32),
            "/",
            len(order),
            "peakMiB",
            round(torch.cuda.max_memory_allocated() / 2**20),
        )
    vals = np.vstack([np.load(p) for p in sorted(folder.glob("*.npy"))])
    return vals[np.argsort(order)]


split = D / "split.json"
assert (
    sha(split) == "5c0e01c7f367b992eb28a994054cfdbb8d7f1e4dd75fd1f018f8e354e8289dce"
    if MONO
    else sha(split) == "c75f7f3d78ca596bc10ce32807462f80a985c2e99879558959eb879f63a15d06"
    if LEARNED
    else sha(split) == "fe64a3ab46ed9dae982b56e6d5afc153322358687f119c18165895bda9c2c224"
    if PROTECT
    else sha(split) == "7956ff75b677a6329f4ebf32182033b21a1d5ad1dd65a50ab5b8c132831c91d2"
    if REPEAT
    else sha(split) == "d3aa49ea79205e738c1fe5fd299aa97f0b0dabe3e692f31193e3e6e12b5a1054"
    if CLAUSES
    else sha(split) == "0416bf2b127890232243b72058dfad2e2372a428036b52ec54b2ec25803f8afd"
    if COMBO
    else sha(split) == "fe7d1b328f67f2513a4cf69c4bcd24516d4a70fec6a322239deac034462f4a7c"
    if HOLD
    else sha(split) == "ccf5c34c5e81f53739c5d2da84626f3cfe81283e4842b9f0f4f17fa2d7fb60f7"
    if MULTI
    else sha(split)
    == "66907452fd9cd448a60fde3c6ba0de1513397fe5003e6126245aecc4fc73d568"
    if NEXT
    else sha(split)
    == "0f4d221593b94a718fe935f80afea6e070f45fc98d271fc0b820bbda53ebef0b"
)
manifest = json.loads(split.read_bytes())
for path, h in manifest["sources"].items():
    assert sha(Path(path)) == h
docs = [json.loads(t) for t in Path("tmp/round8/skills.part").read_bytes().splitlines()]
lines = Path("tmp/boards/training.jsonl").read_bytes().splitlines()
queries = [json.loads(lines[i]) for i in manifest["indices"]]
del lines
Q = encode(
    [format_query(x["query"], max_len=8000) for x in queries], D / "queries", 2048
)
F = encode(
    [
        format_skill(
            dict(name=x["name"], description=x["description"], body=x["skill_md"]),
            desc_max=500,
            body_max=8000,
        )
        for x in docs
    ],
    Path("tmp/round8/docs"),
    4096,
)
if CLAUSES:
    import re
    spans, owners = [], []
    for i, row in enumerate(queries):
        parts = re.split(r"(?i)[;；。！？\n]+|(?<=[.!?])\s+|\b(?:and then|then|and|also|finally)\b|然后|并且", row["query"])
        parts = list(dict.fromkeys(x.strip() for x in parts if len(x.strip()) >= 12))[:6]
        if len(parts) >= 2:
            spans.extend(format_query(x, max_len=8000) for x in parts)
            owners.extend([i] * len(parts))
    log("clause retrieval", len(spans), len(set(owners)))
    extra = encode(spans, D / "clauses", 2048)
    combined = Q @ F.T
    best = np.full_like(combined, -np.inf)
    for off in range(0, len(extra), 128):
        check()
        np.maximum.at(best, owners[off:off+128], extra[off:off+128] @ F.T)
    mask = np.isfinite(best[:, 0])
    combined[mask] = (combined[mask] + best[mask]) * 0.5
    del best, extra
del model, tok
torch.cuda.empty_cache()
tie = np.random.default_rng(20261225).permutation(len(docs))
ix = tie[np.argsort(-(Q @ F[tie].T), axis=1, kind="stable")[:, :20]]
if NEXT:
    from scope_round1 import retrieve
    from scope_round2_eval import fuse

    lexical = retrieve(
        "transfer",
        [(r["id"], r["name"], r["description"], r["skill_md"]) for r in docs],
        [q["query"] for q in queries],
    )["dependency"]
    dense = tie[np.argsort(-(Q @ F[tie].T), axis=1, kind="stable")[:, :50]]
    assert np.array_equal(dense[:, :20], ix)
    hybrid = fuse(dense, lexical, 10, 1.0)[:, :20]
    if LEARNED:
        from scope_rank_fit import rank
        learned_path = Path(f"docs/results/scope-round{ROUND}-model.json")
        learned = json.loads(learned_path.read_bytes())
        assert learned["hold"] == sha(split)
        ix = np.stack([rank(a,b,np.asarray(learned["coef"])) for a,b in zip(dense,lexical,strict=True)])
        np.savez_compressed(D/"pools.npz",dense=dense,lexical=lexical,hybrid=hybrid,learned=ix)
    elif CLAUSES:
        contextual = tie[np.argsort(-combined[:, tie], axis=1, kind="stable")[:, :50]]
        expanded = fuse(contextual, lexical, 10, 1.0)
        ix = expanded[:, :20]
        if PROTECT:
            unrestricted = ix.copy()
            merged = fuse(fuse(dense, lexical, 10, 1.0), expanded, 10, 1.0)
            ix = np.asarray([list(dict.fromkeys([*row[:10], *rest]))[:20]
                             for row, rest in zip(hybrid, merged, strict=True)])
            assert np.array_equal(ix[:,:10], hybrid[:,:10])
            log("protected candidate changes", int(np.any(np.sort(ix)!=np.sort(hybrid),axis=1).sum()))
        assert np.array_equal(ix[~mask], hybrid[~mask])
        np.savez_compressed(D / "pools.npz", dense=dense, lexical=lexical, hybrid=hybrid,
                            contextual=contextual, mask=mask, clauses=ix)
        log("changed pools", int(np.any(np.sort(ix) != np.sort(hybrid), axis=1).sum()))
    else:
        np.savez_compressed(D / "pools.npz", dense=dense, lexical=lexical, hybrid=hybrid)
signature = hashlib.sha256(
    ix.tobytes() + (hybrid.tobytes() if NEXT else b"")
).hexdigest()
folder = Path("tmp/sr-Reranker")
rm = json.loads((folder / "meta.api").read_bytes())
assert rm["sha"] == "78986e1142d12857cfd85b8005e62902cd42d858"
for item in rm["siblings"]:
    if "lfs" in item:
        assert sha(folder / item["rfilename"]) == item["lfs"]["sha256"]
m, tok = load_reranker_model(str(folder))
m.to(device).eval()


def last(**kw):
    return m(**kw, use_cache=False, logits_to_keep=1)


all_scores = []
for start in range(0, len(queries), 8):
    check()
    part = D / f"{start:05}.json"
    if not part.exists():
        scores = []
        for i in range(start, start + 8):
            check()
            candidates = list(dict.fromkeys([*ix[i], *hybrid[i]])) if NEXT else ix[i]
            items = [
                dict(
                    name=docs[j]["name"] or "",
                    description=docs[j]["description"] or "",
                    body=docs[j]["skill_md"] or "",
                )
                for j in candidates
            ]

            def score(bs):
                return score_candidates_with_reranker(
                    last, tok, queries[i]["query"], items, "flat-full", 4096, bs, device
                )

            try:
                v = score(5)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                v = score(1)
            assert len(v) == len(candidates) and np.isfinite(v).all()
            if NEXT:
                mapping = dict(zip(candidates, v, strict=True))
                scores.append([[mapping[j] for j in pool[i]] for pool in (ix, hybrid)])
            else:
                scores.append(v)
        write(part, dict(signature=signature, scores=scores))
        log("rerank", start + 8, len(queries))
    cache = json.loads(part.read_bytes())
    assert cache["signature"] == signature
    all_scores.extend(cache["scores"])
logits = np.array(all_scores)
if NEXT:
    logits, hybrid_logits = logits[:, 0], logits[:, 1]
runs = dict(
    embedding=ix,
    rerank=np.take_along_axis(ix, np.argsort(-logits, axis=1, kind="stable"), 1),
    **ranks(ix, logits),
)
if NEXT:
    runs["hybrid"] = hybrid
    runs["hybrid_cross"] = np.take_along_axis(
        hybrid, np.argsort(-hybrid_logits, axis=1, kind="stable"), 1
    )
if HOLD:
    for key, ordering in ranks(hybrid, hybrid_logits).items():
        runs["hybrid_" + key] = ordering
if MONO:
    runs["unconstrained"] = np.stack([rank(a,b,np.asarray(learned["unconstrained"])) for a,b in zip(dense,lexical,strict=True)])
if PROTECT:
    runs["unrestricted"] = unrestricted
if CLAUSES:
    for old, new in zip(("embedding", "rerank", "rrf", "locked_rrf"),
                        ("clauses", "clauses_cross", "clauses_rrf", "clauses_locked_rrf")):
        runs[new] = runs.pop(old)
np.savez_compressed(D / "ranks.npz", **runs)
lookup = {x["id"]: i for i, x in enumerate(docs)}
gold = [{lookup[j] for j in x["skill_ids"]} for x in queries]
assert len(set.union(*gold)) == sum(map(len, gold)) == manifest["distinct_positive_ids"]
results = dict(
    split_sha=sha(split),
    rank_sha=sha(D / "ranks.npz"),
    embedding_revision=meta["sha"],
    rerank_revision=rm["sha"],
    n=len(queries),
    documents=len(docs),
    metrics={},
    paired={},
)
per = {}
w = 1 / np.log2(np.arange(2, 12))
for k, v in runs.items():
    results["metrics"][k] = {
        key: val for key, val in report(v, gold).items() if not key.endswith("50")
    }
    h = np.array([[j in g for j in t[:10]] for t, g in zip(v, gold)])
    per[k] = (h @ w) / w.cumsum()[np.array(list(map(len, gold))) - 1]
    assert np.isclose(per[k].mean(), results["metrics"][k]["ndcg10"])
draw = np.random.default_rng(721).integers(len(gold), size=(2000, len(gold)))
for k in (("clauses_locked_rrf", "clauses_rrf", "hybrid_cross") if CLAUSES else ("locked_rrf", "rrf", "hybrid_cross") if NEXT else ("locked_rrf", "rrf")):
    for ctrl in (("clauses", "clauses_cross") if CLAUSES else ("embedding", "rerank")):
        delta = per[k] - per[ctrl]
        results["paired"][k + "_minus_" + ctrl] = dict(
            delta_pp=100 * delta.mean(),
            ci95_pp=(100 * np.percentile(delta[draw].mean(1), [2.5, 97.5])).tolist(),
        )
if HOLD:
    for k in ("hybrid_locked_rrf", "hybrid_rrf"):
        for ctrl in ("hybrid_cross", "hybrid"):
            delta = per[k] - per[ctrl]
            results["paired"][k + "_minus_" + ctrl] = dict(
                delta_pp=100 * delta.mean(),
                ci95_pp=(100 * np.percentile(delta[draw].mean(1), [2.5, 97.5])).tolist(),
            )
    assert np.array_equal(np.sort(runs["hybrid_locked_rrf"][:, :10]), np.sort(hybrid[:, :10]))
if LEARNED:
    results["learned_sha"] = sha(learned_path)
    for store in (runs,results["metrics"]):
        for old,new in (("embedding","learned"),("rerank","learned_cross"),("rrf","learned_rrf"),("locked_rrf","learned_locked_rrf")):
            store[new]=store.pop(old)
    results["paired"]={key.replace("rerank","learned_cross").replace("embedding","learned"):val for key,val in results["paired"].items()}
    np.savez_compressed(D/"ranks.npz",**runs)
    results["rank_sha"]=sha(D/"ranks.npz")
write(Path(f"docs/results/scope-round{ROUND}-transfer.json"), results)
log("finished", results)
