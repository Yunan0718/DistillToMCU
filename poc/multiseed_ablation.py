#!/usr/bin/env python3
"""Three-seed repetition of the substantive COMIC ablations.

The existing single-seed ablations remain in `ablation_results_multidataset.json`.
This runner repeats the three trace-dependent ablations (distillation source,
rule generalization, and lifecycle) on nine datasets x three execution seeds
(42, 123, 999), then reports the mean and sample SD across the 27 runs.
"""
from __future__ import annotations

import contextlib
import io
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POC = ROOT / "poc"
OUT = POC / "output"
sys.path.insert(0, str(POC))

import ablation_runner as A  # noqa: E402

DATASETS = ["seed42", "seed123", "seed999", "seed777", "strands", "uci",
            "sml2010", "steel", "airquality"]
SEEDS = [42, 123, 999]


def _aggregate(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return {
        "n": len(values),
        "mean": round(statistics.mean(values), 1) if values else None,
        "sd": round(statistics.stdev(values), 1) if len(values) > 1 else 0.0,
    }


def _run_one(data_dir):
    traces = A.load_traces(str(data_dir))
    day_bounds = A.load_day_bounds(str(data_dir))
    warm, test = A.split_warm_test(traces, day_bounds, ratio=0.7)
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        source = A.ablation_distillation_sources(traces, warm, test)
        general = A.ablation_rule_generalization(traces, warm, test)
        lifecycle = A.ablation_rule_lifecycle(traces, warm, test)
    return {
        "1_distillation_sources": source,
        "2_rule_generalization": general,
        "3_rule_lifecycle": lifecycle,
    }


def main():
    per_run = {}
    for dataset in DATASETS:
        for seed in SEEDS:
            data_dir = OUT / f"run4b_{dataset}_seed{seed}"
            print(f"running {data_dir.name}", flush=True)
            per_run[data_dir.name] = _run_one(data_dir)

    source_names = ["L1 only", "L2 only", "L3 only", "Full (L1+L2+L3)"]
    source_summary = {}
    for name in source_names:
        vals = [row["1_distillation_sources"][name] for row in per_run.values()
                if name in row["1_distillation_sources"]]
        aggregate = _aggregate(vals, "ar")
        source_summary[name] = {
            "n": aggregate["n"],
            "ar_mean": aggregate["mean"],
            "ar_sd": aggregate["sd"],
            "agreement_mean": round(statistics.mean(v["agree"] for v in vals), 1),
            "agreement_sd": round(statistics.stdev(v["agree"] for v in vals), 1),
            "rules_mean": round(statistics.mean(v["rules"] for v in vals), 1),
        }

    gen_vals = [row["2_rule_generalization"] for row in per_run.values()]
    generalization = {
        "inclusive_interval_mean_ar": round(
            statistics.mean(v["heldout_inclusive_interval_ar"] for v in gen_vals), 1
        ),
        "inclusive_interval_sd_ar": round(
            statistics.stdev(v["heldout_inclusive_interval_ar"] for v in gen_vals), 1
        ),
        "exact_match_mean_ar": round(
            statistics.mean(v["heldout_exact_match_ar"] for v in gen_vals), 1
        ),
        "exact_match_sd_ar": round(
            statistics.stdev(v["heldout_exact_match_ar"] for v in gen_vals), 1
        ),
        "heldout_generalization_gain_pp_mean": round(
            statistics.mean(v["heldout_generalization_gain_pp"] for v in gen_vals), 1
        ),
        "heldout_generalization_gain_pp_sd": round(
            statistics.stdev(v["heldout_generalization_gain_pp"] for v in gen_vals), 1
        ),
    }

    lifecycle_names = [
        "None (permanent)", "Simple TTL (7d)",
        "Time-decay only", "Full lifecycle (ours)",
    ]
    lifecycle_summary = {}
    for name in lifecycle_names:
        vals = [row["3_rule_lifecycle"][name] for row in per_run.values()
                if name in row["3_rule_lifecycle"]]
        aggregate = _aggregate(vals, "ar")
        lifecycle_summary[name] = {
            "n": aggregate["n"],
            "ar_mean": aggregate["mean"],
            "ar_sd": aggregate["sd"],
        }

    payload = {
        "protocol": {
            "datasets": DATASETS,
            "execution_seeds": SEEDS,
            "n_runs": len(per_run),
            "split": "first 70% of days warm-up, last 30% days held-out",
            "note": "three trace-dependent ablations repeated across the available execution seeds",
            "no_api_calls": True,
        },
        "1_distillation_sources": source_summary,
        "2_rule_generalization": generalization,
        "3_rule_lifecycle": lifecycle_summary,
        "per_dataset": per_run,
    }
    output_path = OUT / "ablation_results_multiseed.json"
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "distillation_sources": source_summary,
        "generalization": generalization,
        "lifecycle": lifecycle_summary,
    }, indent=2, ensure_ascii=False))
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())