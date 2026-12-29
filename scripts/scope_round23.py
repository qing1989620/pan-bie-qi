"""Swap reranker packages on fixed top 20, preserving the R3 suffix."""

import sys, time, os, msvcrt, json, hashlib, importlib.util
from pathlib import Path
import numpy as np

D = Path("tmp/round23")
P = Path("tmp/pt-2026-reproduction")
B = Path("tmp/pt-benchmark/r3")


def check():
    if Path("STOP").exists() or Path("tmp/STOP").exists() or any(Path(f"tmp/round{i}/STOP").exists() for i in range(2, 24)):
        sys.exit("STOP")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def log(*args):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *args, flush=True)


def main():
    check()
    guards = []
    for i in range(23, 1, -1):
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
    from scope_board_replay import data
    from scope_round3 import write
    from scope_round2_eval import report,verify
    from scope_round6_fusion import ranks
    tok=rr.tokenizer
    assert tok.truncation_side=="right"
    def tokens(pair):
        return rr.preprocess([pair],prompt=up.RR_INSTRUCT)["input_ids"][0].tolist()
    tail=tokens(("test","sample"))[-8:]
    assert tail==tokens(("other","different"))[-8:]
    for path,h in json.loads(Path("docs/results/scope-round1.json").read_bytes())["inputs"].items():
        assert digest(Path(path))==h
    for n in ("SkillRet","SRA","R3"):
        check()
        folder=D/n
        folder.mkdir(exist_ok=True)
        docs,q=data(n)
        prior=np.load(f"tmp/round1/{n}.npz")
        assert list(prior["ids"])==[x[0] for x in docs] and list(prior["keys"])==[x[0] for x in q]
        ref=json.loads(Path(f"docs/results/scope-round11-{n}.json").read_bytes())
        path=Path(f"tmp/round11/{n}/ranks.npz")
        assert digest(path)==ref["rank_sha256"]
        z=np.load(path)
        ix=z["ix"]
        pool=z["fusion"]
        signature=digest(Path(__file__))+digest(path)
        texts={}
        def pair(i,j):
            if j not in texts:
                raw=" | ".join(s or "" for s in docs[j][1:])
                texts[j]=up.truncate_body(raw,tok,4096)
            query=q[i][1]
            doc=texts[j]
            if tokens((query,doc))[-8:]!=tail:
                query=tok.decode(tok.encode(query,add_special_tokens=False)[:2048],skip_special_tokens=False)
                cut=4096-len(tokens((query,"")))-8
                assert cut>0
                doc=tok.decode(tok.encode(doc,add_special_tokens=False)[:cut],skip_special_tokens=False)
                assert tokens((query,doc))[-8:]==tail
            return query,doc
        chunks=[]
        for start in range(0,len(ix),8):
            check()
            part=folder/f"{start:05}.npz"
            candidates=pool[start:start+8,:20]
            if not part.exists():
                pairs=[pair(i,j) for i,row in zip(ix[start:start+8],candidates,strict=True) for j in row]
                size=4
                while True:
                    try:
                        logits=rr.predict(pairs,batch_size=size,prompt=up.RR_INSTRUCT,show_progress_bar=False,convert_to_numpy=True).reshape(candidates.shape)
                        break
                    except torch.cuda.OutOfMemoryError:
                        if size==1:
                            raise
                        size//=2
                        torch.cuda.empty_cache()
                assert np.isfinite(logits).all()
                with part.with_suffix(".part").open("wb") as f:
                    np.savez(f,signature=signature,candidates=candidates,logits=logits)
                part.with_suffix(".part").replace(part)
                log(n,start+len(candidates),len(ix))
            with np.load(part) as cached:
                assert cached["signature"].item()==signature and np.array_equal(cached["candidates"],candidates)
                chunks.append(cached["logits"])
        logits=np.vstack(chunks)
        out={"raw":pool,"sr":z["fusion_cross"]}
        choices=ranks(pool[:,:20],logits)
        choices["r3"]=np.take_along_axis(pool[:,:20],np.argsort(-logits,axis=1,kind="stable"),1)
        for k,t in choices.items():
            out[k]=pool.copy()
            out[k][:,:20]=t
        ids={x[0]:i for i,x in enumerate(docs)}
        gold=[{ids[j] for j in q[i][2]} for i in ix]
        result=dict(documents=len(docs),queries=len(ix),weights=weights,signature=signature,metrics={k:report(v,gold) for k,v in out.items()})
        verify(n,out,gold,result)
        assert result["metrics"]["sr"]==ref["metrics"]["fusion_cross"]
        np.savez_compressed(folder/"ranks.npz",ix=ix,**out)
        result["rank_sha"]=digest(folder/"ranks.npz")
        write(Path(f"docs/results/scope-round23-{n}.json"),result)
        log(n,"done",[(k,m["ndcg10"]) for k,m in result["metrics"].items()])
    log("finished")

if __name__=="__main__":
    main()
