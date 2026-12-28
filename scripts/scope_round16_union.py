from pathlib import Path
import json
import numpy as np
from scope_round3 import sha,write,BOARDS

for name in BOARDS:
    src=Path(f"docs/results/scope-round16-{name}.json")
    if not src.exists():
        continue
    ref=json.loads(src.read_bytes())
    f=Path(f"tmp/round16/{name}/ranks.npz")
    assert sha(f)==ref["rank_sha256"]
    z=np.load(f)
    old=np.load(f"tmp/round1/{name}.npz")
    rows=json.loads(Path(f"tmp/boards/{name}.json").read_bytes())
    assert list(old["keys"])==[r["key"] for r in rows]
    ids={s:i for i,s in enumerate(old["ids"])}
    out=dict(source=sha(src), diagnostic_only=True)
    for k in [10,20]:
        vals=[]
        for i,a,b in zip(z["ix"],z["fusion_cross"],z["base_cross"],strict=True):
            g={ids[x] for x in rows[i]["gold"]}
            aa,bb=set(a[:k]),set(b[:k])
            vals.append([len(g),len(aa|bb),g<=aa,g<=bb,g<=(aa|bb)])
        size,count,x,y,u=np.array(vals).T
        assert np.isclose(x.mean(),ref["metrics"]["fusion_cross"][f"fc{k}"])
        assert np.isclose(y.mean(),ref["metrics"]["base_cross"][f"fc{k}"])
        out[str(k)] = dict(whole=int(x.sum()),clause=int(y.sum()),both=int((x*y).sum()),
            whole_only=int((x>y).sum()),clause_only=int((y>x).sum()),
            only_when_combined=int(((u==1)&(x+y==0)).sum()),neither_even_combined=int((u==0).sum()),
            union_size_mean=float(count.mean()),union_full=int(u.sum()))
    print(name,out["20"])
    write(src.with_name(src.stem+"-union.json"),out)
