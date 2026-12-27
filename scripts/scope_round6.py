"""Offline R3-Skill full rerank using the model's Sentence Transformers version."""

import sys, time, os, msvcrt, json, hashlib, importlib.util
from pathlib import Path
import numpy as np

D = Path("tmp/round6")
P = Path("tmp/pt-2026-reproduction")
B = Path("tmp/pt-benchmark/r3")


def check():
    if any(Path(f"tmp/round{i}/STOP").exists() for i in range(2, 7)):
        sys.exit("STOP")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def log(*args):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *args, flush=True)


def main():
    check()
    guards = []
    for i in range(6, 1, -1):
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
    outputs = []
    batch = 1
    for start in range(0, len(queries), 8):
        check()
        part = D / f"{start:05}.npz"
        ix = candidates[start : start + 8]
        if not part.exists():
            pairs = [
                (queries[start + i]["query"], texts[j])
                for i, row in enumerate(ix)
                for j in row
            ]
            before = time.monotonic()
            while True:
                try:
                    scores = rr.predict(
                        pairs,
                        batch_size=batch,
                        prompt=up.RR_INSTRUCT,
                        show_progress_bar=False,
                        convert_to_numpy=True,
                    ).reshape(ix.shape)
                    break
                except torch.cuda.OutOfMemoryError:
                    if batch == 1:
                        raise
                    torch.cuda.empty_cache()
                    batch = 1
            assert np.isfinite(scores).all()
            with part.with_suffix(".part").open("wb") as f:
                np.savez(
                    f,
                    indices=ix,
                    scores=scores.astype(np.float32),
                    signature=signature,
                    seconds=time.monotonic() - before,
                )
            part.with_suffix(".part").replace(part)
            log(
                start + len(ix),
                "/",
                len(queries),
                "batch",
                batch,
                "peakMiB",
                round(torch.cuda.max_memory_allocated() / 2**20),
            )
        with np.load(part) as v:
            assert v["signature"].item() == signature and np.array_equal(
                v["indices"], ix
            )
            outputs.append(v["scores"])
    full = np.full_like(z["scores"], -1e9)
    np.put_along_axis(full, candidates, np.vstack(outputs), axis=1)
    gold = [x["skill_ids"] for x in queries]
    result = dict(
        weights=weights,
        inputs=DATA_DIGESTS,
        script=signature,
        st=st.__version__,
        dtype="float16",
        queries=len(queries),
        embedding=up.metrics(gold, z["scores"], ids),
        rerank=up.metrics(gold, full, ids),
    )
    Path("docs/results/scope-round6-R3.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    log("finished", result)


if __name__ == "__main__":
    main()
