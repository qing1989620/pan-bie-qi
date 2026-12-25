import numpy as np
from scope_dpp import select

rng = np.random.default_rng(13)
for _ in range(100):
    X = rng.normal(size=(11, 16))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    u = X[0]
    q = rng.uniform(0.1, 1, 10)
    r = X[1:] @ (np.eye(16) - 0.85 * np.outer(u, u))
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    L = np.diag(q) @ ((1 + r @ r.T) / 2) @ np.diag(q)
    order = []
    for i in range(10):
        order = max(
            [order + [j] for j in range(10) if j not in order],
            key=lambda ids: np.linalg.slogdet(L[np.ix_(ids, ids)])[1],
        )
    assert order == select(q, X, 0.85, shifted=True)
print("DSR greedy 100/100")
