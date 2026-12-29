from scope_round3 import BOARDS,sha,Path,write
import scope_round5_pairs as paired
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
import json,numpy as np


def contrasts(v):
    return {k+"_minus_sr":v[k]-v["sr"] for k in ["r3","rrf","locked_rrf"]}


paired.effects=contrasts
for n in BOARDS:
    path=Path(f"docs/results/scope-round23-{n}.json")
    if not path.exists():
        continue
    ref=json.loads(path.read_bytes())
    rank_path=Path(f"tmp/round23/{n}/ranks.npz")
    assert sha(rank_path)==ref["rank_sha"]
    z=np.load(rank_path)
    src=np.load(f"tmp/round11/{n}/ranks.npz")
    assert np.array_equal(z["ix"],src["ix"]) and np.array_equal(z["sr"],src["fusion_cross"])
    rows=json.loads(Path(f"tmp/boards/{n}.json").read_bytes())
    old=np.load(f"tmp/round1/{n}.npz")
    assert list(old["keys"])==[r["key"] for r in rows]
    ids={j:i for i,j in enumerate(old["ids"])}
    g=[{ids[j] for j in rows[i]["gold"]} for i in z["ix"]]
    N=len(g)
    edges=[(i,N+j) for i,s in enumerate(g) for j in s]
    adj=csr_matrix((np.ones(len(edges)),tuple(zip(*edges))),shape=(N+len(ids),)*2)
    groups=connected_components(adj,directed=False)[1][:N]
    sizes=np.array(list(map(len,g)))
    w=1/np.log2(np.arange(2,12))
    results={"source":sha(path)}
    values={k:{} for k in ("ndcg10","fc10","recall10")}
    for k,m in ref["metrics"].items():
        assert np.array_equal(np.sort(z[k][:,:20]),np.sort(z["raw"][:,:20]))
        hits=np.array([[j in s for j in a[:10]] for s,a in zip(g,z[k],strict=True)])
        values["ndcg10"][k]=hits@w/w.cumsum()[np.minimum(sizes,10)-1]
        values["fc10"][k]=(hits.sum(1)==sizes).astype(float)
        values["recall10"][k]=hits.sum(1)/sizes
        for metric,v in values.items():
            assert np.isclose(m[metric],v[k].mean())
    for metric,v in values.items():
        results[metric]=paired.summarize(v,groups,metric)
    write(path.with_name(path.stem+"-paired.json"),results)
    print(n,results["ndcg10"]["contrasts"])
