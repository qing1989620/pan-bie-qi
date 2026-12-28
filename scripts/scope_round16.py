"""Frozen round 14 clause retrieval on three full evaluation sets."""
import hashlib, json, torch
import numpy as np
from pathlib import Path
from scope_round3 import PRE, BOARDS, log, sha
from scope_round2_eval import fuse
from scope_board_replay import data
from src.common import load_embedding_model, format_query, format_skill, encode_texts


def prepare(D, check):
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
            assert folder.parent.parent != PRE
            marker.write_text(fingerprint)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for j in range(0, len(order), 32):
            check()
            path = folder / f"{j:06}.npy"
            if path.exists():
                continue
            assert folder.parent.parent != PRE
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



    for n in BOARDS:
        check()
        d, queries = data(n)
        pool = np.load(PRE / n / "full.npz")
        Q = encode([format_query(x[1], max_len=8000) for x in queries], PRE/n/"queries", 2048)
        F = encode([format_skill(dict(name=a,description=b,body=c),desc_max=500,body_max=8000)
                    for _,a,b,c in d], PRE/n/"full", 4096)
        import re
        spans, owners = [], []
        for i, row in enumerate(queries):
            parts = re.split(r"(?i)[;；。！？\n]+|(?<=[.!?])\s+|\b(?:and then|then|and|also|finally)\b|然后|并且", row[1])
            parts = list(dict.fromkeys(x.strip() for x in parts if len(x.strip()) >= 12))[:6]
            if len(parts) >= 2:
                spans.extend(format_query(x, max_len=8000) for x in parts)
                owners.extend([i] * len(parts))
        log("clause retrieval", len(spans), len(set(owners)))
        extra = encode(spans, D / n / "clauses", 2048)

        tie = np.random.default_rng(20261225).permutation(len(d))
        ft = F[tie].T
        owners = np.asarray(owners)
        contextual = pool["dense"].copy()
        for i in range(0, len(Q), 128):
            check()
            combined = Q[i:i+128] @ ft
            best = np.full_like(combined, -np.inf)
            loc = np.flatnonzero((owners>=i) & (owners<i+128))
            for start in range(0, len(loc), 128):
                idx = loc[start:start+128]
                np.maximum.at(best, owners[idx]-i, extra[idx] @ ft)
            mask = np.isfinite(best[:,0])
            contextual[i:i+128][mask] = tie[np.argsort(-(combined[mask]+best[mask])*0.5,axis=1,kind="stable")[:,:50]]
        out = fuse(contextual,pool["base"],10,1.0)
        assert np.array_equal(fuse(pool["dense"],pool["base"],10,1.0),pool["rrf10_w1.0"])
        path = D/n/"pool.npy"
        if path.exists():
            assert np.array_equal(np.load(path),out)
        else:
            with path.with_suffix(".part").open("wb") as f:
                np.save(f,out)
            path.with_suffix(".part").replace(path)
        log(n, "pool",sha(path),len(set(owners)),len(owners))
        del F,ft,Q,extra,d
