"""Verify coverage with official SkillRouter scripts. Keep selection and scoring separate."""

from pathlib import Path
import json
import subprocess
import sys
import tempfile
import numpy as np
from skill_discriminator.route_fusion import fuse_routes
from src.metrics import recall_at_k, full_coverage_at_k

D = Path("docs/results")
P = Path("tmp/sr-data")


def read(p):
    return json.loads(p.read_bytes())


def ranks(name):
    return read(D / f"sr-{name}.json")["ranks"]


def compare(a, b, ts):
    delta = a - b
    # Group tasks sharing any core skill into one bootstrap unit.
    lab = np.arange(len(ts))
    for i, t in enumerate(ts):
        for j, u in enumerate(ts[:i]):
            if gold[t] & gold[u]:
                lab[lab == lab[j]] = lab[i]
    unit = np.unique(lab)
    weights = np.random.default_rng(26).multinomial(
        len(unit), np.full(len(unit), 1 / len(unit)), size=10000
    ) @ np.array([lab == j for j in unit])
    ci = np.percentile(
        100 * (weights @ delta) / weights.sum(1, keepdims=True), [2.5, 97.5], axis=0
    )
    return dict(
        delta=(100 * delta.mean(0)).tolist(),
        ci=ci.tolist(),
        win=[t for t, x in zip(ts, delta[:, 1]) if x > 0],
        loss=[t for t, x in zip(ts, delta[:, 1]) if x < 0],
    )


def score(r, k, ts):
    return np.asarray(
        [
            [recall_at_k(r[t], gold[t], k), full_coverage_at_k(r[t], gold[t], k)]
            for t in ts
        ]
    )


def validate(tier, all_runs):
    universe = set(read(P / "tiers.json")[tier])
    assert all(g <= universe for g in gold.values())
    reports = {}
    for method, r in all_runs.items():
        assert set(r) == set(gold)
        assert all(
            len(row) == len(set(row)) and set(row) <= universe for row in r.values()
        )
        with tempfile.TemporaryDirectory(dir="tmp") as tmp:
            f = Path(tmp) / "predictions.json"
            f.write_text(json.dumps(r))
            result = json.loads(
                subprocess.check_output(
                    [
                        sys.executable,
                        "-X",
                        "utf8",
                        "-m",
                        "src.evaluate_predictions",
                        "--tier",
                        tier,
                        "--data_root",
                        str(P),
                        "--predictions",
                        str(f),
                    ]
                )
            )
        for tag, ts in [("all", list(gold)), ("multi", multi)]:
            a = score(r, 10, ts).mean(0)
            assert result[tag]["count"] == len(ts)
            assert np.allclose(
                a, [result[tag]["Recall@10"], result[tag]["FullCoverage@10"]]
            )
        reports[method] = result
        print(tier, method, score(r, 10, list(gold)).mean(0), flush=True)
    return reports


if __name__ == "__main__":
    dense = {}
    for tier in ("hard", "easy"):
        d = {s: ranks(f"dense-{tier}{s}") for s in ("20", "50", "DSR")}
        d["retrieval"] = ranks("retrieve-" + tier)
        assert all(
            set(d["50"][t]) == set(d["DSR"][t]) == set(d["retrieval"][t][:50])
            for t in d["50"]
        )
        dense[tier] = d
    # Additional Hard experiment. No final Fabric predictions or benchmark labels.
    extra = ranks("fusion50")
    hard = dense["hard"]
    hybrid = {t: fuse_routes([hard["50"][t], extra[t]], limit=50) for t in extra}
    (D / "sr-two-route.json").write_text(json.dumps(hybrid, indent=1))
    hard["two-route"] = hybrid
    hard["fusion50"] = extra
    gold = {
        t: set(x["core_gt_ids"])
        for t, x in read(P / "relevance.json").items()
        if x["task_type"] != "generic_only"
    }
    multi = [t for t in gold if len(gold[t]) > 1]
    assert len(gold) == 75 and len(multi) == 51
    official = {tier: validate(tier, methods) for tier, methods in dense.items()}
    (D / "sr-dual-official.json").write_text(json.dumps(official, indent=1))
    stats = {}
    for tag, ts in [("all", list(gold)), ("multi", multi)]:
        for k in [5, 10, 20, 50]:
            x = {
                m: np.mean([score(v[m], k, ts) for v in dense.values()], 0)
                for m in ["20", "50", "DSR", "retrieval"]
            }
            assert k != 50 or np.array_equal(x["50"], x["DSR"])
            stats[tag + str(k)] = {
                "means": {m: (100 * z.mean(0)).tolist() for m, z in x.items()},
                "DSR_vs_50": compare(x["DSR"], x["50"], ts),
                "50_vs_20": compare(x["50"], x["20"], ts),
                "hard_hybrid_vs_50": compare(
                    score(hybrid, k, ts), score(hard["50"], k, ts), ts
                ),
            }
    (D / "sr-dual-paired.json").write_text(json.dumps(stats, indent=1))
