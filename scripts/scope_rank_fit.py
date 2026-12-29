"""Learn retrieval-channel weights on training queries only."""
import json
from pathlib import Path
import numpy as np


def features(a,b):
    first = {j:i for i,j in enumerate(a,1)}
    second = {j:i for i,j in enumerate(b,1)}
    union = np.array(list(dict.fromkeys([*a,*b])))
    x,y = np.array([[r.get(j,51) for j in union] for r in (first,second)])
    agreement = len(set(a[:10]) & set(b[:10]))/10
    u,v = np.log(51/x), np.log(51/y)
    return union,np.column_stack([u,v,x==51,y==51,u*v,u*agreement,v*agreement])


def rank(a,b,coef):
    ids,x=features(a,b)
    return ids[np.argsort(-(x@coef),kind="stable")[:20]]


def fit(mono=False):
    from sklearn.linear_model import LogisticRegression
    from scope_round3 import sha
    rows=list(map(json.loads,Path("tmp/boards/training.jsonl").read_bytes().splitlines()))
    ids={json.loads(t)["id"]:i for i,t in enumerate(Path("tmp/round8/skills.part").read_bytes().splitlines())}
    def gold(i):
        return {ids[j] for j in rows[i]["skill_ids"]}
    hold=Path("tmp/round21/split.json" if mono else "tmp/round19/split.json")
    if mono:
        assert sha(hold)=="5c0e01c7f367b992eb28a994054cfdbb8d7f1e4dd75fd1f018f8e354e8289dce"
    else:
        assert sha(hold)=="c75f7f3d78ca596bc10ce32807462f80a985c2e99879558959eb879f63a15d06"
    blocked=set().union(*(gold(i) for i in json.loads(hold.read_bytes())["indices"]))
    X,Y,used=[],[],set()
    sources={}
    for n in (9,10,12,13,14,15,17):
        f=Path(f"tmp/round{n}")
        ref=json.loads(Path(f"docs/results/scope-round{n}-transfer.json").read_bytes())
        assert sha(f/"split.json")==ref["split_sha"] and sha(f/"ranks.npz")==ref["rank_sha"]
        meta=json.loads((f/"split.json").read_bytes())
        for path,h in meta["sources"].items():
            assert sha(Path(path))==h
        z=np.load(f/"pools.npz")
        assert np.array_equal(z["hybrid"],np.load(f/"ranks.npz")["hybrid"])
        sources[str(n)]=sha(f/"pools.npz")
        for i,a,b in zip(meta["indices"],z["dense"],z["lexical"],strict=True):
            g=gold(i)
            if g & blocked or i in used:
                continue
            used.add(i)
            indices,x=features(a,b)
            keep=np.array([j not in blocked for j in indices])
            X.append(x[keep])
            Y.extend([int(j in g) for j in indices[keep]])
    clf=LogisticRegression(C=1,max_iter=500).fit(np.vstack(X),Y)
    assert clf.n_iter_[0]<500
    out=dict(queries=len(used),pairs=len(Y),positives=sum(Y),blocked=len(blocked),
             coef=clf.coef_[0].tolist(),bias=float(clf.intercept_[0]),sources=sources,hold=sha(hold))
    if mono:
        from scipy.optimize import minimize
        from scipy.special import expit
        x=np.vstack(X)
        y=np.asarray(Y)
        def objective(w):
            z=x@w[:7]+w[7]
            r=expit(z)-y
            return (np.logaddexp(0,z)-z*y).sum()+0.5*(w[:7]@w[:7]),np.r_[x.T@r+w[:7],r.sum()]
        # Positive log-rank slopes, nonpositive absence terms, no list-dependent slopes.
        opt=minimize(objective,np.zeros(8),jac=True,method="L-BFGS-B",
                     bounds=[(0,None)]*2+[(None,0)]*2+[(0,None),(0,0),(0,0),(None,None)])
        assert opt.success
        out.update(unconstrained=out["coef"],coef=opt.x[:7].tolist(),bias=float(opt.x[7]))
        Path("docs/results/scope-round21-model.json").write_text(json.dumps(out,indent=2)+"\n")
        print(out["queries"],out["pairs"],out["positives"],out["coef"])
        return
    print(out)
    Path("docs/results/scope-round19-model.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    import sys
    fit("--mono" in sys.argv)
