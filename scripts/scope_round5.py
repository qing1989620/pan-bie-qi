"""Crossed experiment: same scorer on each original vs fused top ten."""

from scope_round3 import BOARDS, PRE, D as FIRST, sha, write, log
from scope_round4 import D as SECOND, check as previous_check
import sys, os, msvcrt, time, json
from pathlib import Path
import numpy as np

PROTECT = "--protect" in sys.argv
CLAUSES = PROTECT or "--clauses" in sys.argv
MONO = "--mono" in sys.argv
LEARNED = MONO or "--learned" in sys.argv
DENSE20 = LEARNED or CLAUSES or "--dense20" in sys.argv
STAGE = 22 if MONO else 20 if LEARNED else 18 if PROTECT else 16 if CLAUSES else 11 if DENSE20 else 5
K = 20 if DENSE20 else 10
D = Path(f"tmp/round{STAGE}")


def reorder(rows, logits):
    assert logits.shape == (len(rows), K)
    result = rows.copy()
    result[:, :K] = np.take_along_axis(
        rows[:, :K], np.argsort(-logits, axis=1, kind="stable"), axis=1
    )
    return result


def check():
    if Path("STOP").exists() or Path("tmp/STOP").exists():
        sys.exit("STOP")
    previous_check()
    if any(Path(f"tmp/round{i}/STOP").exists() for i in range(5, STAGE + 1)):
        sys.exit("stop requested")


def read_part(folder, n, start, idx, ref):
    obj = json.loads((folder / n / f"{start:05}.json").read_bytes())
    assert obj["source"] == ref["input_sha"] and obj["model"] == ref["model"]
    assert [x[0] for x in obj["rows"]] == list(idx)
    return obj["rows"]


def main():
    check()
    lock = (D / "worker.lock").open("a+b")
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    (D / "pid").write_text(str(os.getpid()))
    log("waiting on round4", os.getpid())
    guards = []
    for folder in [Path(f"tmp/round{i}") for i in range(STAGE - 1, 1, -1)]:
        f = (folder / "worker.lock").open("a+b")
        while True:
            check()
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                guards.append(f)
                break
            except OSError:
                time.sleep(30)
    import torch
    from src.common import load_reranker_model
    from src.run_open_model_eval import score_candidates_with_reranker
    from scope_board_replay import data
    from scope_round2_eval import report, verify

    for n in BOARDS:
        assert Path(f"docs/results/scope-round4-{n}-all.json").exists()
    for fn, h in json.loads(Path("docs/results/scope-round1.json").read_bytes())[
        "inputs"
    ].items():
        assert sha(Path(fn)) == h
    if CLAUSES and not PROTECT:
        from scope_round16 import prepare
        prepare(D,check)
        torch.cuda.empty_cache()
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

    for n in ("SkillRet", "SRA", "R3") if DENSE20 else ("R3", "SkillRet", "SRA"):
        check()
        folder = D / n
        folder.mkdir(exist_ok=True)
        ref = json.loads(Path(f"docs/results/scope-round4-{n}-all.json").read_bytes())
        path = PRE / n / "full.npz"
        assert ref["input_sha"] == sha(path) and ref["model"] == meta["sha"]
        pool = np.load(path)
        base, rrf = pool["dense" if DENSE20 else "base"], pool["rrf10_w1.0"]
        if PROTECT or MONO:
            from scope_round2_eval import fuse
            cache_stage = 20 if MONO else 16
            old = Path(f"tmp/round{cache_stage}") / n
            prev = json.loads(Path(f"docs/results/scope-round{cache_stage}-{n}.json").read_bytes())
            assert prev["pool_sha"] == sha(old/"pool.npy")
            assert prev["rank_sha256"] == sha(old/"ranks.npz")
            assert prev["input_sha"] == ref["input_sha"] and prev["model"] == ref["model"]
            expanded = np.load(old/"pool.npy")
        if PROTECT:
            merged = fuse(rrf, expanded, 10, 1.0)
            base = np.asarray([list(dict.fromkeys([*r[:10], *m]))[:50]
                               for r,m in zip(rrf,merged,strict=True)])
            assert np.array_equal(base[:,:10],rrf[:,:10])
        if LEARNED:
            from scope_rank_fit import features
            model_path = Path(f"docs/results/scope-round{STAGE-1}-model.json")
            if MONO:
                assert sha(model_path)=="1bf63e957300274ed7c8fce105beb8bbbde28c46420fbbae51265b5adcebfa10"
            else:
                assert sha(model_path)=="c8363742a522799b6aad0a7acf22170b7448a1c5c569492a645929ef51aefe75"
            coef = np.asarray(json.loads(model_path.read_bytes())["coef"])
            def retrieve(a,b):
                candidates,x = features(a,b)
                return candidates[np.argsort(-(x@coef),kind="stable")[:50]]
            base = np.stack([retrieve(a,b) for a,b in zip(pool["dense"],pool["base"],strict=True)])
        if PROTECT or LEARNED:
            dest = folder/"pool.npy"
            if dest.exists():
                assert np.array_equal(np.load(dest),base)
            else:
                with dest.with_suffix(".part").open("wb") as handle:
                    np.save(handle,base)
                dest.with_suffix(".part").replace(dest)
        if CLAUSES:
            base = np.load(folder/"pool.npy")
        d, q = data(n)
        prior = np.load("tmp/round1/" + n + ".npz")
        assert list(prior["keys"]) == [x[0] for x in q] and list(prior["ids"]) == [
            x[0] for x in d
        ]
        ix = np.random.default_rng(ref["seed"]).permutation(len(q))
        if PROTECT or MONO:
            with np.load(old/"ranks.npz") as earlier:
                assert np.array_equal(earlier["ix"],ix)
                old_cross = earlier["base_cross"]
        scores, original = [], []
        calls = 0
        for start in range(0, len(ix), 16):
            batch = ix[start : start + 16]
            chunks = [read_part(p, n, start, batch, ref) for p in (FIRST, SECOND)]
            cached = folder / f"{start:05}.json"
            if not cached.exists():
                rows = []
                if PROTECT or MONO:
                    extra = read_part(old.parent,n,start,batch,ref)
                    assert np.array_equal(reorder(expanded[batch],np.asarray([e[1] for e in extra])),old_cross[start:start+len(batch)])
                for offset,(i,a,b) in enumerate(zip(batch,*chunks)):
                    check()
                    known = dict(zip(rrf[i, :20], a[1] + b[1], strict=True))
                    if PROTECT or MONO:
                        for j,value in zip(expanded[i,:20],extra[offset][1],strict=True):
                            known.setdefault(j,value)
                    missing = [j for j in base[i, :K] if j not in known]
                    if missing:
                        items = [
                            dict(
                                name=d[j][1] or "",
                                description=d[j][2] or "",
                                body=d[j][3] or "",
                            )
                            for j in missing
                        ]

                        def score(bs):
                            return score_candidates_with_reranker(
                                last, tok, q[i][1], items, "flat-full", 4096, bs, device
                            )

                        try:
                            res = score(5)
                        except torch.cuda.OutOfMemoryError:
                            torch.cuda.empty_cache()
                            res = score(1)
                        known.update(zip(missing, res, strict=True))
                    outputs = [known[j] for j in base[i, :K]]
                    assert np.isfinite(outputs).all()
                    rows.append([int(i), outputs, len(missing)])
                write(
                    cached, dict(source=ref["input_sha"], model=meta["sha"], rows=rows)
                )
            saved = read_part(D, n, start, batch, ref)
            scores.extend(x[1] for x in saved)
            original.extend((a[1] + b[1])[:K] for a, b in zip(*chunks, strict=True))
            calls += sum(x[2] for x in saved)
            log(n, len(scores), len(ix), "extra pairs", calls)
        runs = dict(
            base=base[ix],
            fusion=rrf[ix],
            base_cross=reorder(base[ix], np.array(scores)),
            fusion_cross=reorder(rrf[ix], np.array(original)),
        )
        if LEARNED:
            from scope_round6_fusion import ranks
            for key,vals in (("base",scores),("fusion",original)):
                reranked = runs[key].copy()
                reranked[:,:20] = ranks(reranked[:,:20],np.asarray(vals))["rrf"]
                runs[key+"_rrf"] = reranked
        ids = {x[0]: j for j, x in enumerate(d)}
        gold = [{ids[u] for u in q[i][2]} for i in ix]
        result = {
            k: ref[k] for k in ("model", "input_sha", "queries", "documents", "seed")
        }
        if CLAUSES:
            result["pool_sha"] = sha(folder/"pool.npy")
            result["base_method"] = "protected-top10-rrf" if PROTECT else "full-plus-max-clause"
            result["fusion_method"] = "full-only hybrid"
        if LEARNED:
            result.update(pool_sha=sha(folder/"pool.npy"), learned_sha=sha(model_path),
                          base_method="monotone" if MONO else "learned", fusion_method="rrf10")
        result["extra_pairs"] = calls
        result["metrics"] = {k: report(v, gold) for k, v in runs.items()}
        assert np.isclose(
            result["metrics"]["fusion_cross"]["ndcg10"],
            ref["metrics"][f"cross{K}"]["ndcg10"],
        )
        verify(n, runs, gold, result)
        np.savez_compressed(folder / "ranks.npz", ix=ix, **runs)
        result["rank_sha256"] = sha(folder / "ranks.npz")
        write(Path(f"docs/results/scope-round{STAGE}-{n}.json"), result)
        log(n, "done", [v["ndcg10"] for v in result["metrics"].values()])
    log("finished")


if __name__ == "__main__":
    main()
