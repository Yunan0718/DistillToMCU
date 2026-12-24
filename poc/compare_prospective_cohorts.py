#!/usr/bin/env python3
"""Compare run5 primary and run6 independent replication without pseudoreplication."""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

POC = Path(__file__).resolve().parent
OUT = POC / "output"
sys.path.insert(0, str(POC))

from statistics_tests import friedman_test, nemenyi_posthoc


def load_json(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def dataset_key(label):
    return label.split("_seed", 1)[0]


def method_summary(stats):
    methods = stats["baselines"]
    matrix = stats["ar_matrix_percent"]
    return {
        method: [float(row[index]) for row in matrix]
        for index, method in enumerate(methods)
    }


def dataset_clustered_statistics(stats):
    """Average four execution seeds per dataset, then repeat Friedman/Nemenyi."""
    methods = stats["baselines"]
    grouped = defaultdict(list)
    for label, row in zip(stats["datasets"], stats["ar_matrix_percent"]):
        grouped[dataset_key(label)].append(row)

    dataset_names = sorted(grouped)
    matrix = []
    for name in dataset_names:
        rows = grouped[name]
        if not rows:
            continue
        matrix.append([
            statistics.mean(float(row[index]) for row in rows)
            for index in range(len(methods))
        ])

    friedman = friedman_test(matrix, higher_is_better=True)
    nemenyi = nemenyi_posthoc(
        friedman["mean_ranks"], friedman["n_blocks"], methods
    )
    return {
        "n_datasets": len(matrix),
        "datasets": dataset_names,
        "dataset_mean_matrix_percent": [
            [round(value, 1) for value in row] for row in matrix
        ],
        "friedman_ar": friedman,
        "nemenyi_ar": nemenyi,
    }



def main():
    run5 = load_json("prospective_run5_statistics.json")
    run6 = load_json("prospective_run6_statistics.json")
    if run5["baselines"] != run6["baselines"]:
        raise RuntimeError("baseline order mismatch between run5 and run6")

    method5 = method_summary(run5)
    method6 = method_summary(run6)
    dataset5 = [dataset_key(label) for label in run5["datasets"]]
    dataset6 = [dataset_key(label) for label in run6["datasets"]]
    if sorted(set(dataset5)) != sorted(set(dataset6)):
        raise RuntimeError("dataset coverage mismatch between run5 and run6")

    method_rows = {}
    for method in run5["baselines"]:
        per_dataset = {}
        for key in sorted(set(dataset5)):
            vals5 = [v for d, v in zip(dataset5, method5[method]) if d == key]
            vals6 = [v for d, v in zip(dataset6, method6[method]) if d == key]
            per_dataset[key] = {
                "run5_mean": round(statistics.mean(vals5), 1),
                "run6_mean": round(statistics.mean(vals6), 1),
                "difference_run6_minus_run5": round(
                    statistics.mean(vals6) - statistics.mean(vals5), 1
                ),
            }
        diffs = [item["difference_run6_minus_run5"] for item in per_dataset.values()]
        mean5 = statistics.mean(method5[method])
        mean6 = statistics.mean(method6[method])
        method_rows[method] = {
            "run5_mean": round(mean5, 1),
            "run5_sample_sd": round(statistics.stdev(method5[method]), 1),
            "run6_mean": round(mean6, 1),
            "run6_sample_sd": round(statistics.stdev(method6[method]), 1),
            "difference_run6_minus_run5": round(mean6 - mean5, 1),
            "datasets_higher_in_run6": sum(d > 0 for d in diffs),
            "datasets_lower_in_run6": sum(d < 0 for d in diffs),
            "dataset_difference_mean": round(statistics.mean(diffs), 1),
            "dataset_difference_median": round(statistics.median(diffs), 1),
            "dataset_difference_range": [min(diffs), max(diffs)],
            "per_dataset": per_dataset,
        }

    payload = {
        "protocol": {
            "run5": run5["protocol"],
            "run6": run6["protocol"],
            "primary_cohort": "run5",
            "replication_cohort": "run6",
            "note": (
                "Cohorts are not pooled for a 72-block significance claim. "
                "The main statistics use 36 run-level blocks. As a conservative "
                "sensitivity analysis, four execution seeds are averaged within "
                "each dataset before repeating Friedman/Nemenyi (n=9 datasets)."
            ),
        },
        "methods": method_rows,
        "dataset_clustered": {
            "run5_primary": dataset_clustered_statistics(run5),
            "run6_replication": dataset_clustered_statistics(run6),
        },
    }
    path = OUT / "prospective_replication_comparison.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("method\trun5\trun6\tdiff\thigher\tdataset_diff_range")
    for method, row in method_rows.items():
        print(
            f"{method}\t{row['run5_mean']}\t{row['run6_mean']}\t"
            f"{row['difference_run6_minus_run5']}\t"
            f"{row['datasets_higher_in_run6']}/9\t"
            f"{row['dataset_difference_range']}"
        )
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
