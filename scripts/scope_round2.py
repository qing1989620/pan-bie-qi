"""Resume by rerunning from root with PYTHONPATH=tmp/sr-official;src."""

import time, os, json, hashlib, traceback, subprocess, sys, msvcrt
from pathlib import Path

D = Path("tmp/round2")
D.mkdir(exist_ok=True)
lock = (D / "worker.lock").open("a+b")
msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
(D / "pid").write_text(str(os.getpid()))


def log(*args):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *args, flush=True)


log("start", os.getpid())
import torch
import numpy as np
from src.common import load_embedding_model, format_query, format_skill, encode_texts
from scope_board_replay import data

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
        if (D / "STOP").exists():
            sys.exit("STOP requested")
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


fail = []
for n, mode in [
    ("SkillRet", "short"),
    ("R3", "short"),
    ("SRA", "short"),
    ("SkillRet", "full"),
    ("R3", "full"),
    ("SRA", "full"),
]:
    try:
        start = time.time()
        torch.cuda.reset_peak_memory_stats()
        log("begin", n, mode)
        d, q = data(n)
        prior = np.load("tmp/round1/" + n + ".npz")
        assert list(prior["keys"]) == [x[0] for x in q] and list(prior["ids"]) == [
            x[0] for x in d
        ]
        Q = encode(
            [format_query(x[1], max_len=8000) for x in q], D / n / "queries", 2048
        )
        docs = [
            format_skill(
                dict(name=a, description=b, body=c),
                desc_max=500,
                body_max=8000 if mode == "full" else 0,
            )
            for _, a, b, c in d
        ]
        F = encode(docs, D / n / mode, 4096 if mode == "full" else 512)
        log("encoded", n, mode, time.time() - start)
        subprocess.run(
            [sys.executable, "scripts/scope_round2_eval.py", n, mode], check=True
        )
        log("done", n, mode, time.time() - start)
    except Exception:
        traceback.print_exc()
        fail.append((n, mode))
        log("failure", n, mode)
        torch.cuda.empty_cache()
log("finished", fail)
sys.exit(bool(fail))
