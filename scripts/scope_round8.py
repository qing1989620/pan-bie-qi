"""Resume by rerunning from root with PYTHONPATH=tmp/sr-official;src."""

import time, os, json, hashlib, traceback, subprocess, sys, msvcrt
from pathlib import Path

D = Path("tmp/round8")
D.mkdir(exist_ok=True)


def check():
    if any(Path(f"tmp/round{i}/STOP").exists() for i in range(2, 9)):
        sys.exit("STOP")


check()
guards = []
for i in range(2, 8):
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
assert sha(split) == "0f4d221593b94a718fe935f80afea6e070f45fc98d271fc0b820bbda53ebef0b"
manifest = json.loads(split.read_bytes())
for path, h in manifest["sources"].items():
    assert sha(Path(path)) == h
docs = [json.loads(t) for t in (D / "skills.part").read_bytes().splitlines()]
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
    D / "docs",
    4096,
)
del model, tok
torch.cuda.empty_cache()
tie = np.random.default_rng(20261225).permutation(len(docs))
ix = tie[np.argsort(-(Q @ F[tie].T), axis=1, kind="stable")[:, :20]]
signature = hashlib.sha256(ix.tobytes()).hexdigest()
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
            items = [
                dict(
                    name=docs[j]["name"] or "",
                    description=docs[j]["description"] or "",
                    body=docs[j]["skill_md"] or "",
                )
                for j in ix[i]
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
            assert len(v) == 20 and np.isfinite(v).all()
            scores.append(v)
        write(part, dict(signature=signature, scores=scores))
        log("rerank", start + 8, len(queries))
    cache = json.loads(part.read_bytes())
    assert cache["signature"] == signature
    all_scores.extend(cache["scores"])
logits = np.array(all_scores)
runs = dict(
    embedding=ix,
    rerank=np.take_along_axis(ix, np.argsort(-logits, axis=1, kind="stable"), 1),
    **ranks(ix, logits),
)
np.savez_compressed(D / "ranks.npz", **runs)
lookup = {x["id"]: i for i, x in enumerate(docs)}
gold = [{lookup[j] for j in x["skill_ids"]} for x in queries]
assert len(set.union(*gold)) == sum(map(len, gold)) == 1578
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
for k in ("locked_rrf", "rrf"):
    for ctrl in ("embedding", "rerank"):
        delta = per[k] - per[ctrl]
        results["paired"][k + "_minus_" + ctrl] = dict(
            delta_pp=100 * delta.mean(),
            ci95_pp=(100 * np.percentile(delta[draw].mean(1), [2.5, 97.5])).tolist(),
        )
write(Path("docs/results/scope-round8-transfer.json"), results)
log("finished", results)
