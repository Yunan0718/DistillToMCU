#!/usr/bin/env python3
"""Aggregate one prospective DistillToMCU cohort and repaired baselines."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POC = ROOT / "poc"
OUT = POC / "output"
sys.path.insert(0, str(POC))

# On this Python 3.14 environment, importing sentence-transformers first can
# leave a partial torch module in sys.modules, which breaks a fresh scipy import.
# Load the scientific stack first; this does not alter baseline behavior.
import scipy.stats  # noqa: F401
import sklearn.tree  # noqa: F401

import run_full_analysis as rfa
from run_5x import BACKEND_METADATA, build_tasks, validate_block

BASELINE_KEY = {
    "seed42": "seed42",
    "seed123": "seed123",
    "seed999": "seed999",
    "seed777": "seed777",
    "strands": "strands",
    "uci_v3": "uci",
    "sml2010": "sml2010",
    "steel": "steel",
    "airquality": "airquality",
}


def parse_seeds(value):
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-tag", default="run5")
    parser.add_argument("--run-version", default="run5_prospective_repaired")
    parser.add_argument("--seeds", default=None)
    parser.add_argument("--backend", default="deepseek-v4-flash")
    args = parser.parse_args(argv)

    seeds = parse_seeds(args.seeds) if args.seeds else None
    tasks = build_tasks(seeds=seeds, run_tag=args.run_tag)
    for task in tasks:
        task["backend"] = args.backend
        task["run_version"] = args.run_version

    all_results = {}
    ar_matrix = []
    ccr_matrix = []
    dataset_names = []
    method_names = None

    for task in tasks:
        ok, detail = validate_block(task)
        if not ok:
            raise RuntimeError(f"incomplete {task['label']}: {detail}")

        exp_dir = task["out"].name
        traces = rfa.load_traces(exp_dir)
        bounds = rfa.load_day_bounds(exp_dir)
        baselines = rfa.make_baselines(
            seed=42,
            dataset_key=BASELINE_KEY[task["key"]],
            oneshot_backend=args.backend,
        )
        result = rfa.run_baseline_comparison(
            traces,
            baselines,
            seed=42,
            train_ratio=0.7,
            day_bounds=bounds,
        )

        b4_name = "B4 LLM One-shot"
        if result[b4_name].get("display_name") != "LLM One-shot (LLM-gen)":
            raise RuntimeError(
                f"One-shot baseline did not use the configured LLM for "
                f"{task['label']}: {result[b4_name].get('display_name')}"
            )
        if method_names is None:
            method_names = list(baselines.keys())

        ours_eval = rfa.compute_ours_eval_window(traces, exp_dir, bounds)
        local = sum(
            1
            for trace in traces
            if trace.get("execution", {}).get("mode") == "local"
        )
        ar_row = [result[name]["autonomy_rate"] for name in method_names]
        ar_row.append(ours_eval["ar_eval_window"])
        ccr_row = [
            result[name].get("cloud_call_reduction", result[name]["autonomy_rate"])
            for name in method_names
        ]
        ccr_row.append(ours_eval["ar_eval_window"])
        ar_matrix.append(ar_row)
        ccr_matrix.append(ccr_row)
        dataset_names.append(task["label"])
        all_results[task["label"]] = {
            "dataset_key": task["key"],
            "dataset_seed": task["dataset_seed"],
            "run_seed": task["run_seed"],
            "teacher_backend": args.backend,
            "oneshot_backend": args.backend,
            "oneshot_rule_count": len(baselines[b4_name].rules),
            "traces": len(traces),
            "system_autonomy_rate_full": round(local / len(traces) * 100, 1),
            "system_autonomy_rate_eval_window": ours_eval["ar_eval_window"],
            "eval_window": ours_eval,
            "baselines": result,
        }
        print(
            f"[{len(dataset_names)}/{len(tasks)}] {task['label']} "
            f"Ours-heldout={ours_eval['ar_eval_window']}% "
            f"full={all_results[task['label']]['system_autonomy_rate_full']}% "
            f"traces={len(traces)}"
        )

    final_names = method_names + ["Ours"]
    friedman = rfa.friedman_test(ar_matrix, higher_is_better=True)
    nemenyi = rfa.nemenyi_posthoc(
        friedman["mean_ranks"], friedman["n_blocks"], final_names
    )
    friedman_ccr = rfa.friedman_test(ccr_matrix, higher_is_better=True)
    nemenyi_ccr = rfa.nemenyi_posthoc(
        friedman_ccr["mean_ranks"], friedman_ccr["n_blocks"], final_names
    )
    means = []
    sds = []
    for column, _name in enumerate(final_names):
        values = [row[column] for row in ar_matrix]
        means.append(round(statistics.mean(values), 1))
        sds.append(round(statistics.stdev(values), 1))

    backend_meta = BACKEND_METADATA.get(args.backend, {})
    stats = {
        "protocol": {
            "run_tag": args.run_tag,
            "run_version": args.run_version,
            "n_blocks": len(dataset_names),
            "days": 30,
            "train_ratio": 0.7,
            "evaluation_days": "22-30",
            "teacher_backend": args.backend,
            "teacher_provider": backend_meta.get("provider"),
            "requested_model": backend_meta.get("requested_model", args.backend),
            "seeds": seeds,
            "note": (
                "DistillToMCU Ours is a fresh online run with verified/active-only "
                "local execution, no-action pruning evidence, and the 0.50 quality "
                "gate. Baselines were replayed on the same new traces and windows."
            ),
        },
        "datasets": dataset_names,
        "baselines": final_names,
        "ar_matrix_percent": ar_matrix,
        "ccr_matrix_percent": ccr_matrix,
        "friedman_ar": friedman,
        "nemenyi_ar": nemenyi,
        "friedman_ccr": friedman_ccr,
        "nemenyi_ccr": nemenyi_ccr,
        "method_means": dict(zip(final_names, means)),
        "method_sample_sds": dict(zip(final_names, sds)),
    }

    out_base = OUT / f"prospective_{args.run_tag}_baseline_results.json"
    out_stats = OUT / f"prospective_{args.run_tag}_statistics.json"
    out_base.write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    out_stats.write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\nMEANS")
    for name, mean, sd in zip(final_names, means, sds):
        print(f"  {name:<26} {mean:5.1f} +/- {sd:4.1f}")
    print("Friedman", friedman)
    print("Nemenyi CD", nemenyi["critical_difference"])
    print("Saved", out_base, out_stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())