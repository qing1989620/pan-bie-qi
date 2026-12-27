"""Incrementally score ranks 11–20 after the first ten complete."""

from scope_round3 import (
    D as PRIOR,
    PRE,
    BOARDS,
    log,
    sha,
    write,
    rerank,
    check as check_previous,
)
import msvcrt, os, sys, time, json
from pathlib import Path
import numpy as np

D = Path("tmp/round4")


def check():
    check_previous()
    if (D / "STOP").exists():
        sys.exit("stop requested")


def compare(rank, first, extra):
    runs = rerank(rank, first)
    combined = np.hstack([first, extra])
    assert combined.shape == (len(rank), 20) and np.isfinite(combined).all()
    order = np.argsort(-combined, axis=1, kind="stable")
    expanded = rank.copy()
    expanded[:, :20] = np.take_along_axis(rank[:, :20], order, axis=1)
    assert np.array_equal(np.sort(expanded[:, :20]), np.sort(rank[:, :20]))
    return dict(cross10=runs["cross"], cross20=expanded)


def main():
    check()
    lock = (D / "worker.lock").open("a+b")
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    (D / "pid").write_text(str(os.getpid()))
    log("waiting on round3", os.getpid())
    guards = []
    for folder in (PRIOR, PRE):
        guard = (folder / "worker.lock").open("a+b")
        while True:
            check()
            try:
                msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
                guards.append(guard)
                break
            except OSError:
                time.sleep(30)
    import subprocess

    for n in BOARDS:
        assert Path(f"docs/results/scope-round3-{n}-all.json").exists()
    for task in ("pairs", "ceiling"):
        subprocess.run(
            [".venv/Scripts/python.exe", f"scripts/scope_round3_{task}.py"], check=True
        )
    check()
    import torch
    from src.common import load_reranker_model
    from src.run_open_model_eval import score_candidates_with_reranker
    from scope_board_replay import data
    from scope_round2_eval import report, verify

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

    for tag in ("pilot", "all"):
        for n in BOARDS:
            check()
            folder = D / n
            folder.mkdir(exist_ok=True)
            ref = json.loads(
                Path(f"docs/results/scope-round3-{n}-{tag}.json").read_bytes()
            )
            path = PRE / n / "full.npz"
            assert ref["input_sha"] == sha(path) and ref["model"] == meta["sha"]
            rank = np.load(path)["rrf10_w1.0"]
            d, q = data(n)
            prior = np.load("tmp/round1/" + n + ".npz")
            assert list(prior["keys"]) == [x[0] for x in q] and list(prior["ids"]) == [
                x[0] for x in d
            ]
            ix = np.random.default_rng(ref["seed"]).permutation(len(q))[
                : ref["queries"]
            ]
            first, extra = [], []
            for start in range(0, len(ix), 16):
                batch = ix[start : start + 16]
                cached = folder / f"{start:05}.json"
                if not cached.exists():
                    rows = []
                    for i in batch:
                        check()
                        items = [
                            dict(
                                name=d[j][1] or "",
                                description=d[j][2] or "",
                                body=d[j][3] or "",
                            )
                            for j in rank[i, 10:20]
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
                    write(
                        cached,
                        dict(source=ref["input_sha"], model=meta["sha"], rows=rows),
                    )
                    log(
                        n,
                        start + len(batch),
                        len(ix),
                        "peakMiB",
                        round(torch.cuda.max_memory_allocated() / 2**20),
                    )
                for f, arr in [(PRIOR / n / cached.name, first), (cached, extra)]:
                    saved = json.loads(f.read_bytes())
                    assert (
                        saved["source"] == ref["input_sha"]
                        and saved["model"] == meta["sha"]
                        and [x[0] for x in saved["rows"]] == list(batch)
                    )
                    arr.extend(saved["rows"])
            runs = compare(
                rank[ix],
                np.array([x[1] for x in first]),
                np.array([x[1] for x in extra]),
            )
            ids = {x[0]: j for j, x in enumerate(d)}
            gold = [{ids[u] for u in q[i][2]} for i in ix]
            result = {
                k: ref[k]
                for k in ("model", "input_sha", "queries", "documents", "seed", "pilot")
            }
            result["metrics"] = {k: report(v, gold) for k, v in runs.items()}
            result["summed_seconds_p50_p95"] = np.percentile(
                [a[2] + b[2] for a, b in zip(first, extra)], [50, 95]
            ).tolist()
            assert np.isclose(
                result["metrics"]["cross10"]["ndcg10"],
                ref["metrics"]["cross"]["ndcg10"],
            )
            verify(n, runs, gold, result)
            write(Path(f"docs/results/scope-round4-{n}-{tag}.json"), result)
            log(n, tag, [v["ndcg10"] for v in result["metrics"].values()])
    log("finished")


if __name__ == "__main__":
    main()
