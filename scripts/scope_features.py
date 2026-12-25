import numpy as np
from skill_discriminator.pt_retrieval import terms


def feats(query, row, v, lookup, F, H, B, idf):
    ix = sorted({v[t] for t in terms(query) if t in v})
    cols = [lookup[k] for k in row]
    out = []
    for mat in [F, H, B]:
        x = mat[ix][:, cols].toarray()
        for a in (x.sum(0), x.max(0), (x > 0).sum(0), (x * idf[ix, None]).sum(0)):
            out.extend([np.log1p(a), a / max(a.max(), 1e-8)])
    return np.stack(out, axis=1)
