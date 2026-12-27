"""Wait for the existing encoder, then rerank identical ten-item sets. Windows."""

import hashlib, json, msvcrt, os, sys, time
from pathlib import Path
import numpy as np

D = Path("tmp/round3")
PRE = D.parent / "round2"
BOARDS = ("SkillRet", "R3", "SRA")


def log(*args):
    print(
        time.strftime("%F %T".replace("%F", "%Y-%m-%d").replace("%T", "%H:%M:%S")),
        *args,
        flush=True,
    )


def check():
    if any((p / "STOP").exists() for p in (PRE, D)):
        sys.exit("STOP")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, item):
    part = path.with_suffix(".part")
    part.write_text(json.dumps(item, indent=2) + "\n")
    part.replace(path)


def rerank(rank, scores):
    assert rank.shape == (len(scores), 50) and scores.shape == (len(rank), 10)
    pos = np.argsort(-scores, axis=1, kind="stable")
    order = np.argsort(pos, axis=1)
    fused = np.argsort(
        -(1 / (11 + np.arange(10)) + 1 / (11 + order)), axis=1, kind="stable"
    )
    out = {"unchanged": rank}
    for key, ix in [("cross", pos), ("blend", fused)]:
        a = rank.copy()
        a[:, :10] = np.take_along_axis(rank[:, :10], ix, axis=1)
        assert np.array_equal(np.sort(a[:, :10]), np.sort(rank[:, :10]))
        out[key] = a
    return out


def main():
    D.mkdir(exist_ok=True)
    check()
    lock = (D / "worker.lock").open("a+b")
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    (D / "pid").write_text(str(os.getpid()))
    log("waiting on encoder lock", os.getpid())
    previous = (PRE / "worker.lock").open("a+b")
    while True:
        check()
        try:
            msvcrt.locking(previous.fileno(), msvcrt.LK_NBLCK, 1)
            break
        except OSError:
            time.sleep(30)
    check()
    log("encoder released")
    import torch
    from src.common import load_reranker_model
    from src.run_open_model_eval import score_candidates_with_reranker
    from scope_board_replay import data
    from scope_round2_eval import report, verify
    import subprocess

    for n in BOARDS:
        path = Path("docs/results") / f"scope-round2-{n}-full.json"
        assert path.exists()
        if not path.with_name(path.stem + "-paired.json").exists():
            subprocess.run(
                [
                    ".venv/Scripts/python.exe",
                    "scripts/scope_round2_pairs.py",
                    n,
                    "full",
                ],
                check=True,
            )
    for fn, h in json.loads(Path("docs/results/scope-round1.json").read_bytes())[
        "inputs"
    ].items():
        assert sha(Path(fn)) == h
    root = Path("tmp/sr-Reranker")
    meta = json.loads((root / "meta.api").read_bytes())
    assert meta["sha"] == "78986e1142d12857cfd85b8005e62902cd42d858"
    for item in meta["siblings"]:
        if "lfs" in item:
            assert sha(root / item["rfilename"]) == item["lfs"]["sha256"]
    device = torch.device("cuda")
    m, tok = load_reranker_model(str(root))
    m.to(device).eval()

    def last(**kw):
        return m(**kw, use_cache=False, logits_to_keep=1)

    for pilot in (True, False):
        for n in BOARDS:
            check()
            folder = D / n
            folder.mkdir(exist_ok=True)
            path = PRE / n / "full.npz"
            signature = sha(path)
            assert (
                signature
                == json.loads(
                    Path(f"docs/results/scope-round2-{n}-full.json").read_bytes()
                )["rank_sha256"]
            )
            rank = np.load(path)["rrf10_w1.0"]
            d, q = data(n)
            prior = np.load("tmp/round1/" + n + ".npz")
            assert list(prior["keys"]) == [x[0] for x in q] and list(prior["ids"]) == [
                x[0] for x in d
            ]
            idx = np.random.default_rng(20261227).permutation(len(q))
            if pilot:
                idx = idx[:128]
            batches = []
            log(n, "start", len(idx))
            for start in range(0, len(idx), 16):
                batch = idx[start : start + 16]
                cache = folder / f"{start:05}.json"
                if not cache.exists():
                    rows = []
                    for i in batch:
                        check()
                        items = [
                            dict(
                                name=d[j][1] or "",
                                description=d[j][2] or "",
                                body=d[j][3] or "",
                            )
                            for j in rank[i, :10]
                        ]
                        begin = time.monotonic()

                        def score(bs):
                            return score_candidates_with_reranker(
                                last, tok, q[i][1], items, "flat-full", 4096, bs, device
                            )

                        try:
                            res = score(5)
                        except torch.cuda.OutOfMemoryError:
                            torch.cuda.empty_cache()
                            res = score(1)
                        assert len(res) == 10 and np.isfinite(res).all()
                        rows.append([int(i), res, time.monotonic() - begin])
                    write(cache, dict(source=signature, model=meta["sha"], rows=rows))
                    log(
                        n,
                        start + len(batch),
                        len(idx),
                        "peakMiB",
                        round(torch.cuda.max_memory_allocated() / 2**20),
                    )
                saved = json.loads(cache.read_bytes())
                assert (
                    saved["source"] == signature
                    and saved["model"] == meta["sha"]
                    and [x[0] for x in saved["rows"]] == list(batch)
                )
                batches.extend(saved["rows"])
            runs = rerank(rank[idx], np.array([x[1] for x in batches]))
            ids = {x[0]: j for j, x in enumerate(d)}
            gold = [{ids[u] for u in q[i][2]} for i in idx]
            result = dict(
                model=meta["sha"],
                input_sha=signature,
                queries=len(idx),
                documents=len(d),
                seed=20261227,
                pilot=pilot,
                seconds_p50_p95=np.percentile(
                    [x[2] for x in batches], [50, 95]
                ).tolist(),
                metrics={k: report(v, gold) for k, v in runs.items()},
            )
            verify(n, runs, gold, result)
            name = "pilot" if pilot else "all"
            write(Path(f"docs/results/scope-round3-{n}-{name}.json"), result)
            log(n, name, [v["ndcg10"] for v in result["metrics"].values()])
    log("finished")


if __name__ == "__main__":
    main()
