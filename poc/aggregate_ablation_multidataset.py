#!/usr/bin/env python3
"""Aggregate the nine per-dataset ablation runs into one report.

This makes the multi-dataset ablation table and Figure 8 reproducible from
`output/ablation_multidataset/*.json` without rerunning the experiments.
"""
from __future__ import annotations
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
SRC = OUT / "ablation_multidataset"
DIRS = [
    "run4b_airquality_seed42", "run4b_seed123_seed42",
    "run4b_seed42_seed42", "run4b_seed777_seed42",
    "run4b_seed999_seed42", "run4b_sml2010_seed42",
    "run4b_steel_seed42", "run4b_strands_seed42", "run4b_uci_seed42",
]

records = {d: json.loads((SRC / (d + ".json")).read_text(encoding="utf-8")) for d in DIRS}

def mean_sd(vals):
    return round(statistics.mean(vals), 1), round(statistics.stdev(vals) if len(vals) > 1 else 0.0, 1)

out = {
    "protocol": {
        "datasets": DIRS,
        "n_datasets": len(DIRS),
        "note": "ablations 1-3 per dataset, seed-42 run; 4-5 data-independent",
        "post_fix": "candidate gate enforced; no-action traces as negative evidence; rule-quality gate (precision>=0.50, min_sensors=1)",
        "aggregation_script": "poc/aggregate_ablation_multidataset.py",
    }
}

# Distillation sources and lifecycle: aggregate AR and pool action-agreement counts.
for sec, out_key in [("1_distillation_sources", "1_distillation_sources"),
                     ("3_rule_lifecycle", "3_rule_lifecycle")]:
    methods = next(iter(records.values()))[sec].keys()
    agg = {}
    for m in methods:
        vals = [records[d][sec][m].get("ar", 0.0) for d in DIRS]
        mu, sd = mean_sd(vals)
        row = {"n_datasets": len(DIRS), "ar_mean": mu, "ar_sd": sd}
        if sec == "1_distillation_sources":
            good = total = 0
            for d in DIRS:
                item = records[d][sec][m]
                n = int(item.get("agree_n", 0))
                total += n
                good += float(item.get("agree", 0.0)) * n / 100.0
            row["agree_pct_pooled"] = round(good / max(1, total) * 100, 1) if total else None
            row["agree_n_total"] = total
        agg[m] = row
    out[out_key] = agg

# Generalization: average held-out inclusive and exact AR across datasets.
inc, exact = [], []
for d in DIRS:
    g = records[d]["2_rule_generalization"]
    inc.append(float(g.get("heldout_inclusive_interval_ar", 0.0)))
    exact.append(float(g.get("heldout_exact_match_ar", 0.0)))
im, isd = mean_sd(inc); em, esd = mean_sd(exact)
out["2_rule_generalization"] = {
    "inclusive_interval_mean_ar": im,
    "inclusive_interval_sd": isd,
    "exact_match_mean_ar": em,
    "exact_match_sd": esd,
}
first = records[DIRS[0]]
out["4_pms_vs_alternatives"] = first.get("4_pms_vs_alternatives", {})
out["5_flash_strategy"] = first.get("5_flash_strategy", {})

# Preserve per-dataset source rows in the normalized report.
per = {}
for d in DIRS:
    r = records[d]
    per[d] = {
        "1_distillation_sources": {
            m: {
                "rules": r["1_distillation_sources"][m].get("rules", 0),
                "ar": r["1_distillation_sources"][m].get("ar", 0.0),
                "ar_in_sample": r["1_distillation_sources"][m].get("ar_in_sample", 0.0),
                "agree_pct": r["1_distillation_sources"][m].get("agree", 0.0),
                "agree_n": r["1_distillation_sources"][m].get("agree_n", 0),
            }
            for m in r["1_distillation_sources"]
        },
        "2_rule_generalization": {
            "inclusive_interval": r["2_rule_generalization"].get("inclusive_interval", {}),
            "exact_match": r["2_rule_generalization"].get("exact_match", {}),
            "heldout_inclusive_interval_ar": r["2_rule_generalization"].get("heldout_inclusive_interval_ar", 0.0),
            "heldout_exact_match_ar": r["2_rule_generalization"].get("heldout_exact_match_ar", 0.0),
        },
        "3_rule_lifecycle": {
            m: {
                "rules": r["3_rule_lifecycle"][m].get("rules", 0),
                "ar": r["3_rule_lifecycle"][m].get("ar", 0.0),
                "ar_in_sample": r["3_rule_lifecycle"][m].get("ar_in_sample", 0.0),
            }
            for m in r["3_rule_lifecycle"]
        },
    }
out["per_dataset"] = per
path = OUT / "ablation_results_multidataset.json"
path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(path)
print(json.dumps({k: out[k] for k in ("1_distillation_sources", "2_rule_generalization", "3_rule_lifecycle")}, indent=2))