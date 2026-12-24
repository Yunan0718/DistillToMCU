#!/usr/bin/env python3
"""Recompute held-out autonomy for the repaired decision trees.

The original multi-seed table trained tree baselines with device-only labels
and forced `command=on`. This script reuses the saved traces and current
DecisionTreeBaseline/OnlineDailyRefitDecisionTreeBaseline to update only the
two tree columns, then recomputes the Friedman/Nemenyi tests.
"""
from __future__ import annotations
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
sys.path.insert(0, str(ROOT))
from baselines import DecisionTreeBaseline, OnlineDailyRefitDecisionTreeBaseline
from run_full_analysis import load_traces, load_day_bounds
from baselines import run_baseline_comparison
from statistics_tests import friedman_test, nemenyi_posthoc


def exp_dir_for(name: str) -> str:
    parts = name.split("_")
    rep = parts[-1]
    if not rep.startswith("s") or rep == "seed42":
        raise ValueError(name)
    repeat = rep[1:]
    if name.startswith("synthetic_"):
        dataset = parts[1]       # seed42, seed123, ...
    elif name.startswith("uci_v3_"):
        dataset = "uci"
    elif name.startswith("strands_"):
        dataset = "strands"
    else:
        dataset = parts[0]       # sml2010, steel, airquality
    return f"run4b_{dataset}_seed{repeat}"

stats_path = OUT / "statistics_4x_baselines.json"
raw_path = OUT / "baseline_results_4x.json"
stats = json.loads(stats_path.read_text(encoding="utf-8"))
raw = json.loads(raw_path.read_text(encoding="utf-8"))
names = stats["baselines"]
i_batch = names.index("B5 Decision Tree")
i_online = names.index("B5b Decision Tree (online refit)")
records = []
for row_idx, block in enumerate(stats["datasets"]):
    exp_dir = exp_dir_for(block)
    traces = load_traces(exp_dir)
    day_bounds = load_day_bounds(exp_dir)
    baselines = {
        "Decision Tree (batch)": DecisionTreeBaseline(seed=42),
        "Decision Tree (online refit)": OnlineDailyRefitDecisionTreeBaseline(seed=42),
    }
    res = run_baseline_comparison(traces, baselines, seed=42,
                                  train_ratio=0.7, day_bounds=day_bounds)
    ar_batch = res["Decision Tree (batch)"]["autonomy_rate"]
    ar_online = res["Decision Tree (online refit)"]["autonomy_rate"]
    stats["ar_matrix_percent"][row_idx][i_batch] = ar_batch
    stats["ar_matrix_percent"][row_idx][i_online] = ar_online
    stats["ccr_matrix_percent"][row_idx][i_batch] = ar_batch
    stats["ccr_matrix_percent"][row_idx][i_online] = ar_online
    if block in raw:
        raw[block]["baselines"]["B5 Decision Tree"] = res["Decision Tree (batch)"]
        raw[block]["baselines"]["B5b Decision Tree (online refit)"] = res["Decision Tree (online refit)"]
    records.append({"block": block, "exp_dir": exp_dir,
                    "batch_ar": ar_batch, "online_ar": ar_online})
    print(f"{block:28s} {exp_dir:28s} batch={ar_batch:5.1f} online={ar_online:5.1f}")

fr_ar = friedman_test(stats["ar_matrix_percent"], higher_is_better=True)
ne_ar = nemenyi_posthoc(fr_ar["mean_ranks"], fr_ar["n_blocks"], names)
stats["friedman_ar"] = fr_ar
stats["nemenyi_ar"] = ne_ar
stats["tree_ar_recomputation"] = {
    "script": "poc/recompute_tree_ar.py",
    "reason": "learn device-command actions and no-action; use only cloud teacher observations",
    "records": records,
    "batch_mean": round(statistics.mean(r["batch_ar"] for r in records), 1),
    "batch_sd": round(statistics.stdev(r["batch_ar"] for r in records), 1),
    "online_mean": round(statistics.mean(r["online_ar"] for r in records), 1),
    "online_sd": round(statistics.stdev(r["online_ar"] for r in records), 1),
}
if isinstance(raw.get("_note"), str):
    raw["_note"] += " Tree baselines were replayed with repaired device-command/no-action labels."
else:
    raw["_note"] = "Tree baselines were replayed with repaired device-command/no-action labels."
raw_path.write_text(json.dumps(raw, indent=1, ensure_ascii=False), encoding="utf-8")
stats_path.write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
print("saved", stats_path)
print("tree means", stats["tree_ar_recomputation"])