#!/usr/bin/env python3
"""Aggregate prospective UCI runs across run5 and run6 cohorts."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
POC = ROOT / "poc"
OUT = POC / "output"


def load_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def summarize(values):
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(42)
    bootstrap = [
        float(np.mean(rng.choice(arr, size=len(arr), replace=True)))
        for _ in range(10000)
    ]
    return {
        "n": len(values),
        "mean": round(float(np.mean(arr)), 1),
        "sample_std": round(float(np.std(arr, ddof=1)), 2) if len(arr) > 1 else 0.0,
        "range": [round(float(np.min(arr)), 1), round(float(np.max(arr)), 1)],
        "bootstrap_95ci": [
            round(float(np.percentile(bootstrap, 2.5)), 2),
            round(float(np.percentile(bootstrap, 97.5)), 2),
        ],
    }


def parse_specs(spec):
    result = []
    for item in spec.split(";"):
        if not item.strip():
            continue
        run_tag, seeds_text = item.split(":", 1)
        result.append(
            (
                run_tag.strip(),
                [int(seed.strip()) for seed in seeds_text.split(",") if seed.strip()],
            )
        )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--specs",
        default="run5:42,123,999,777,2026,31415;run6:7,31,127,2027",
    )
    parser.add_argument("--output-name", default="prospective_uci_n10.json")
    args = parser.parse_args(argv)

    rows = []
    for run_tag, seeds in parse_specs(args.specs):
        for run_seed in seeds:
            block_dir = OUT / f"{run_tag}_uci_seed{run_seed}"
            metrics = load_jsonl(block_dir / "metrics.jsonl")
            traces = load_jsonl(block_dir / "traces.jsonl")
            if len(metrics) != 30 or len(traces) != 600:
                raise RuntimeError(
                    f"incomplete UCI block {block_dir.name}: "
                    f"metrics={len(metrics)} traces={len(traces)}"
                )
            by_day = {int(row.get("day", 0)): row for row in metrics}
            final_row = by_day[30]
            day21_row = by_day[21]
            local_all = final_row.get("local_calls", 0)
            total_all = final_row.get("total", final_row.get("total_interactions", 0))
            local_eval = local_all - day21_row.get("local_calls", 0)
            total_eval = total_all - day21_row.get(
                "total", day21_row.get("total_interactions", 0)
            )
            cloud_calls = sum(
                1
                for trace in traces
                if trace.get("execution", {}).get("mode") == "cloud"
            )
            rows.append(
                {
                    "cohort": run_tag,
                    "seed": run_seed,
                    "directory": block_dir.name,
                    "traces": len(traces),
                    "cloud_calls": cloud_calls,
                    "full_horizon_ar_pct": round(local_all / max(1, total_all) * 100, 1),
                    "held_out_ar_pct": round(local_eval / max(1, total_eval) * 100, 1),
                }
            )

    full_values = [row["full_horizon_ar_pct"] for row in rows]
    held_values = [row["held_out_ar_pct"] for row in rows]
    cohort_summaries = {}
    for run_tag, _seeds in parse_specs(args.specs):
        subset = [row for row in rows if row["cohort"] == run_tag]
        cohort_summaries[run_tag] = {
            "full_horizon": summarize([row["full_horizon_ar_pct"] for row in subset]),
            "held_out": summarize([row["held_out_ar_pct"] for row in subset]),
            "cloud_calls": sum(row["cloud_calls"] for row in subset),
        }

    payload = {
        "protocol": {
            "dataset": "UCI Occupancy Detection",
            "cohorts": args.specs,
            "bootstrap_replicates": 10000,
            "bootstrap_rng_seed": 42,
            "note": (
                "Run5 and run6 remain separately identified; the ten-seed summary "
                "is descriptive and spans two serving providers for the same "
                "declared DeepSeek-V4.1-Flash model family."
            ),
        },
        "rows": rows,
        "cohorts": cohort_summaries,
        "combined": {
            "full_horizon": summarize(full_values),
            "held_out": summarize(held_values),
            "cloud_calls": sum(row["cloud_calls"] for row in rows),
        },
        "full_horizon_ar_pct": full_values,
        "held_out_ar_pct": held_values,
    }
    output_path = OUT / args.output_name
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(payload["combined"], indent=2, ensure_ascii=False))
    print(json.dumps(payload["cohorts"], indent=2, ensure_ascii=False))
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())