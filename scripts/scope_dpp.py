import numpy as np


def select(q, X, lam, *, shifted=False):
    # Unit-normalized query then skill vectors. Incremental Cholesky MAP.
    u = X[0]
    E = X[1:]
    R = E - lam * (E @ u)[:, None] * u
    R /= np.maximum(1e-12, np.linalg.norm(R, axis=1, keepdims=True))
    sim = R @ R.T
    if shifted:  # DSR Eq. 8. Legacy ablations use unshifted cosine.
        sim = (1 + sim) / 2
    L = sim * np.outer(q, q)
    diag = L.diagonal().copy()
    C = np.zeros_like(L)
    out = []
    for i in range(len(q)):
        j = int(np.argmax(diag))
        if diag[j] < 1e-12:
            out.extend(k for k in np.argsort(-q, kind="stable") if k not in out)
            break
        out.append(j)
        C[i] = (L[j] - C[:i, j] @ C[:i]) / np.sqrt(diag[j])
        diag -= C[i] ** 2
        diag[out] = -np.inf
    assert sorted(out) == list(range(len(q)))
    return out
