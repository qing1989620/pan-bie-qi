import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

D = Path("docs/results")
out = {}
for p in sorted(D.glob("scope-blend-*.json")):
    rows = json.loads(p.read_bytes())
    for tag, sub in [("all", rows), ("multi", [x for x in rows if x[2] > 1])]:
        if not sub:
            continue
        a = np.array([x[3:7] for x in sub])
        diff = a[:, 3, 3] - a[:, 0, 3]
        w, l = int(sum(diff > 0)), int(sum(diff < 0))
        stats = dict(
            n=len(sub),
            means=(a.mean(0) * 100).round(3).tolist(),
            wins=w,
            losses=l,
            paired_p=binomtest(w, w + l).pvalue if w + l else 1,
            ms=np.percentile([x[-1] for x in sub], [50, 95], axis=0).round(3).tolist(),
        )
        out[p.stem + tag] = stats
        print(
            p.stem,
            tag,
            len(sub),
            w,
            l,
            stats["paired_p"],
            stats["means"][0],
            stats["means"][3],
        )
(D / "scope-transfer-summary.json").write_text(json.dumps(out, indent=1))
