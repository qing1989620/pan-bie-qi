"""Offline, no LLM. Signed Effectiveness uplift in percentage points."""

from pathlib import Path
import json
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from train_skill_assessment import (
    dataset,
    components,
    group_folds,
    parse_document,
    REVISION,
)
from skill_discriminator.ratings import rubric_evidence


def main():
    rows, paths, raw = dataset(Path("tmp/quality-baselines/nvidia"))
    groups = components(rows, [parse_document(x)[2] for x in raw])
    y = np.array([100 * r["scores"]["Effectiveness"]["lift"] for r in rows])
    docs = [x.decode("utf-8-sig") for x in raw]

    def feats(s):
        return {
            k: 25 * sum(l is not None for _, _, l in items)
            for k, items in rubric_evidence(s).items()
        }

    maps = [feats(s) for s in docs]
    keys = list(maps[0])
    X = np.array([list(a.values()) for a in maps])
    assert X.shape == (len(y), 4) and np.max(X) <= 100
    X2 = np.array(
        [
            list(feats(s.replace("\r\n", "\n").replace("\n", "\r\n")).values())
            for s in docs
        ]
    )
    names = ["median", "length", "equal", "four"] + ["drop_" + k for k in keys]
    features = [
        None,
        np.log1p(np.array([len(x) for x in docs]))[:, None],
        X.mean(1, keepdims=True),
        X,
    ] + [np.delete(X, j, 1) for j in range(4)]
    pred = np.zeros((len(names), len(y)))
    fold = np.zeros(len(y), int)
    for f, (train, test) in enumerate(group_folds(groups, 5)):
        assert set(groups[train]).isdisjoint(groups[test])
        fold[test] = f
        for j, x in enumerate(features):
            pred[j, test] = (
                np.median(y[train])
                if x is None
                else make_pipeline(StandardScaler(), Ridge(alpha=10))
                .fit(x[train], y[train])
                .predict(x[test])
            )
    err = abs(pred - y)
    ng, gi = np.unique(groups, return_inverse=True)
    ix = np.random.default_rng(42).integers(0, len(ng), (5000, len(ng)))

    def ci(z):
        values = np.bincount(gi, weights=z)[ix].sum(1) / np.bincount(gi)[ix].sum(1)
        return np.quantile(values, [0.025, 0.975]).tolist()

    report = dict(
        revision=REVISION,
        n=len(rows),
        groups=len(ng),
        line_endings_changed_rows=int(np.any(X != X2, axis=1).sum()),
        axis={
            k: dict(
                mean=x.mean(),
                unique=len(np.unique(x)),
                rho=float(spearmanr(x, y).statistic) if np.ptp(x) > 0 else None,
            )
            for k, x in zip(keys, X.T, strict=True)
        },
        mae_pp=dict(zip(names, err.mean(1).tolist(), strict=True)),
        four_minus_median_ci=ci(err[3] - err[0]),
        drop_minus_full_ci={k: ci(err[j + 4] - err[3]) for j, k in enumerate(keys)},
    )
    print(json.dumps(report))
    report["predictions"] = [
        dict(
            path=p,
            group=str(g),
            fold=int(f),
            scores=m,
            actual=t,
            predictions=dict(zip(names, v.tolist(), strict=True)),
        )
        for p, g, f, m, t, v in zip(paths, groups, fold, maps, y, pred.T, strict=True)
    ]
    Path("docs/results/validity-utility.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    main()
