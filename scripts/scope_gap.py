"""Audit previously saved runs only. Label-aware diagnostics, never inference."""

import json
import csv
from pathlib import Path

base = Path("tmp/fabric")
out = Path("docs/results")
gold = json.loads((base / "data_skillrouter_bench_relevance.json").read_bytes())
ours = json.loads((out / "scope-oof.json").read_bytes())["residual"]
pool = json.loads((out / "scope-expand.json").read_bytes())["runs"]["pool200"]
assert len(ours) == 75
with (out / "scope-gap.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "K",
            "task",
            "stage",
            "missing",
            "missing_outside_200",
            "fabric_full_runs_of_3",
            "scope_recall",
            "fabric_mean_recall",
        ]
    )
    for k in (5, 10):
        runs = [
            {
                x["task_id"]: set(x["prediction_ids"])
                for x in map(json.loads, file.read_bytes().splitlines())
            }
            for file in sorted(base.glob(f"*_K{k}_run*metrics.jsonl"))
        ]
        assert len(runs) == 3 and all(r.keys() == ours.keys() for r in runs)
        for task, rank in ours.items():
            gt = set(gold[task]["core_gt_ids"])
            missing = gt - set(rank[:k])
            outside = gt - set(pool[task])
            status = (
                "complete"
                if not missing
                else "retrieval"
                if outside
                else "cut50"
                if gt - set(rank)
                else "selection"
            )
            writer.writerow(
                [
                    k,
                    task,
                    status,
                    "|".join(sorted(missing)),
                    "|".join(sorted(outside)),
                    sum(gt <= r[task] for r in runs),
                    1 - len(missing) / len(gt),
                    sum(len(gt & r[task]) for r in runs) / (3 * len(gt)),
                ]
            )
