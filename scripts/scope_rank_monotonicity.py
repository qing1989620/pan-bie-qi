"""Counterfactual rank monotonicity audit, using synthetic IDs only."""
from pathlib import Path
import hashlib,json
import numpy as np
from scope_rank_fit import features

import sys
mono="--mono" in sys.argv
model=Path("docs/results/scope-round21-model.json" if mono else "docs/results/scope-round19-model.json")
source=hashlib.sha256(model.read_bytes()).hexdigest()
if not mono: assert source=="c8363742a522799b6aad0a7acf22170b7448a1c5c569492a645929ef51aefe75"
coef=np.asarray(json.loads(model.read_bytes())["coef"])
out={"model_sha":source,"tests":[]}
for reverse in (False, True):
    for agreement in range(11):
        # Fixed top ten overlap. Target is 11th in one list and climbs
        # from missing to 50th to 11th in the other; all top tens are unchanged.
        a=list(range(50))
        b=a[:agreement]+list(range(100,150-agreement))
        scores=[]
        ref=[]
        ranks=list(range(51,10,-1))
        for r in ranks:
            other=b.copy()
            if r<=50:
                other[r-1]=10
            ids,x=features(other,a) if reverse else features(a,other)
            scores.append(float(x[ids==10][0]@coef))
            ref.append(1/21+(1/(10+r) if r<=50 else 0))
        assert np.all(np.diff(ref)>0)
        out["tests"].append(dict(channel="dense" if reverse else "second",
            top10_overlap=agreement, absent_to_50_logit=scores[1]-scores[0],
            violations=int((np.diff(scores)<0).sum()),rrf_violations=int((np.diff(ref)<0).sum())))
print(len(out["tests"]),sum(t["violations"] for t in out["tests"]),min(t["absent_to_50_logit"] for t in out["tests"]),max(t["absent_to_50_logit"] for t in out["tests"]))
if mono: assert all(t["violations"]==0 for t in out["tests"])
Path("docs/results/scope-round21-monotonicity.json" if mono else "docs/results/scope-round20-monotonicity.json").write_text(json.dumps(out,indent=2)+"\n")
