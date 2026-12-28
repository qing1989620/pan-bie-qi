"""Audit whether the scoring suffix is clipped. Recompute only affected pairs."""

import sys, time, os, msvcrt, json, hashlib, importlib.util
from pathlib import Path
import numpy as np

D = Path("tmp/round7")
P = Path("tmp/pt-2026-reproduction")
B = Path("tmp/pt-benchmark/r3")


def check():
    if any(Path(f"tmp/round{i}/STOP").exists() for i in range(2, 8)):
        sys.exit("STOP")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def log(*args):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *args, flush=True)


def main():
    check()
    guards = []
    for i in range(7, 1, -1):
        f = Path(f"tmp/round{i}/worker.lock").open("a+b")
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        guards.append(f)
    (D / "pid").write_text(str(os.getpid()))
    log("start", os.getpid())
    import torch, sentence_transformers as st

    assert st.__version__ == "5.5.0"
    from evaluate_pt_r3_release import DATA_DIGESTS, verified_weights, load_rows

    assert all(digest(B / name) == h for name, h in DATA_DIGESTS.items())
    spec = importlib.util.spec_from_file_location("upstream", B / "reproduce.py")
    up = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(up)
    weights = verified_weights(P / "rerank", "rerank")
    cache = P / "r3-dense.npz"
    assert (
        digest(cache)
        == json.loads(Path("docs/results/scope-round1.json").read_bytes())["inputs"][
            cache.as_posix()
        ]
    )
    z = np.load(cache)
    docs = load_rows(B / "skills_test.jsonl")
    queries = load_rows(B / "test.jsonl")
    ids = [x["id"] for x in docs]
    assert ids == list(z["ordered_skill_ids"]) and len(queries) == len(z["scores"])
    candidates = np.argsort(-z["scores"], axis=1)[:, :20]
    log("verified", weights, torch.cuda.get_device_name())
    rr = st.CrossEncoder(
        str(P / "rerank"),
        device="cuda",
        local_files_only=True,
        trust_remote_code=False,
        model_kwargs={"dtype": torch.float16, "attn_implementation": "pt_chunked_sdpa"},
    )
    rr.max_length = 4096

    def reduce_logits(module, args, kwargs):
        kwargs["logits_to_keep"] = 1
        kwargs["use_cache"] = False
        return args, kwargs

    model = next(x for x in rr.modules() if type(x).__name__ == "Qwen3ForCausalLM")
    model.register_forward_pre_hook(reduce_logits, with_kwargs=True)
    log("loaded", model.dtype, model.config._attn_implementation)
    texts = [up.truncate_body(x["text"], rr.tokenizer, 4096) for x in docs]
    signature = digest(Path(__file__))

    ref = json.loads(Path("docs/results/scope-round6-R3.json").read_bytes())
    assert weights == ref["weights"] and ref["script"] == digest(
        Path("scripts/scope_round6.py")
    )
    tok = rr.tokenizer
    assert tok.truncation_side == "right"

    def tokens(pair):
        return rr.preprocess([pair], prompt=up.RR_INSTRUCT)["input_ids"][0].tolist()

    tail = tokens(("test", "sample"))[-8:]
    log("suffix", repr(tok.decode(tail)))
    assert tokens(("other", "different"))[-8:] == tail
    memo = {}

    def ensure(query, j):
        text = texts[j]
        original = tokens((query, text))
        if original[-8:] == tail:
            return None
        assert len(original) == 4096
        if j not in memo:
            memo[j] = tok.encode(text, add_special_tokens=False)
        cut = 4096 - len(tokens((query, ""))) - 8
        assert cut > 0
        doc = tok.decode(memo[j][:cut], skip_special_tokens=False)
        assert tokens((query, doc))[-8:] == tail
        return query, doc

    scores = []
    changed = []
    for start in range(0, len(queries), 8):
        check()
        name = f"{start:05}.npz"
        part = D / name
        ix = candidates[start : start + 8]
        with np.load(Path("tmp/round6") / name) as source:
            assert source["signature"].item() == ref["script"] and np.array_equal(
                source["indices"], ix
            )
            logits = source["scores"].copy()
        if not part.exists():
            pairs = []
            mask = np.zeros(ix.shape, bool)
            for row, items in enumerate(ix):
                query = queries[start + row]["query"]
                for col, j in enumerate(items):
                    pair = ensure(query, j)
                    if pair is not None:
                        mask[row, col] = True
                        pairs.append(pair)
            if pairs:
                logits[mask] = rr.predict(
                    pairs,
                    batch_size=1,
                    prompt=up.RR_INSTRUCT,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                ).reshape(-1)
            assert np.isfinite(logits).all()
            with part.with_suffix(".part").open("wb") as f:
                np.savez(
                    f, indices=ix, scores=logits, changed=mask, signature=signature
                )
            part.with_suffix(".part").replace(part)
            log(
                start + len(ix),
                "/",
                len(queries),
                "rescored",
                len(pairs),
                "peakMiB",
                round(torch.cuda.max_memory_allocated() / 2**20),
            )
        with np.load(part) as v:
            assert v["signature"].item() == signature and np.array_equal(
                v["indices"], ix
            )
            scores.append(v["scores"])
            changed.append(v["changed"])
    from scope_round6_fusion import ranks

    logits = np.vstack(scores)
    mask = np.vstack(changed)
    gold = [x["skill_ids"] for x in queries]
    results = dict(
        weights=weights,
        script=signature,
        queries=len(gold),
        changed_pairs=int(mask.sum()),
        affected_queries=int(mask.any(1).sum()),
        metrics={},
    )
    for key, order in dict(rerank=candidates, **ranks(candidates, logits)).items():
        full = np.full_like(z["scores"], -1e9)
        np.put_along_axis(
            full,
            order,
            logits if key == "rerank" else np.arange(20, 0, -1)[None, :],
            axis=1,
        )
        results["metrics"][key] = up.metrics(gold, full, ids)
    Path("docs/results/scope-round7-R3.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
    log("finished", results)


if __name__ == "__main__":
    main()
