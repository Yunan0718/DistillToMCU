#!/usr/bin/env python3
"""Matched-action-rate comparison on the pooled UCI replay (R1 follow-up).

On the pooled UCI replay DistillToMCU acts on 17.6% of snapshots, while the
repaired batch decision tree learns no-action and accepts 26.7%. Raw precision
therefore mixes two effects: how well accepted actions are ranked and how often
the method abstains. This script removes the confound.

For each replay seed it keeps the batch decision tree's own top-k most
confident snapshots, with k equal to the number of snapshots on which
DistillToMCU acted, and scores precision on that subset. It also records the
tree's full-coverage precision, the random-subset expectation, and a
precision-at-coverage curve for the tree.

Inputs are the saved teacher labels (llm_consistency_results_uci_480_*.json)
and the saved warm-up traces (run4b_uci_seed42). No LLM API calls are made.

Output: output/same_action_rate.json
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

# Load the scientific stack before modules that may import torch through
# sentence-transformers; this avoids a Python 3.14 partial-torch import bug.
import scipy.stats  # noqa: F401
import sklearn.tree  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from baselines import DecisionTreeBaseline, trace_day_labels
from run_full_analysis import load_day_bounds, load_traces
from teacher_replay import (
    TRAIN_RATIO,
    _action_key,
    _ours_engine_warm,
    _teacher_data,
)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
LABEL = "uci_v3"
COVERAGE_GRID = [5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100]


def _ours_action(eng, sensors):
    """(action_key, confidence) for the warm-up rule engine."""
    try:
        matches = eng.match(sensors)
        best = eng.resolve_conflict(matches)
    except Exception:
        return None, 0.0
    if not best:
        return None, 0.0
    act = (best.action.get("device", ""), best.action.get("command", "on"))
    return act, float(getattr(best, "confidence", 0.0) or 0.0)


def _dt_action(proba, classes):
    """(action_key, confidence) with multi-class device+command labels."""
    best = int(proba.argmax())
    conf = float(proba[best])
    if conf < 0.5:
        return None, conf
    label = str(classes[best])
    if label == "__NO_ACTION__" or "::" not in label:
        return None, conf
    dev, cmd = label.split("::", 1)
    return (dev, cmd), conf


def _precision(rows, act_field):
    """Precision over every snapshot on which the method acted."""
    n = 0
    ok = 0
    for r in rows:
        act = r[act_field]
        if act is None:
            continue
        n += 1
        if r["key"] is not None and act == r["key"]:
            ok += 1
    return n, ok


def run():
    multi = json.load(open(os.path.join(OUT, "uci_extended_replay_results_multiseed.json"),
                           encoding="utf-8"))
    seeds = multi.get("seeds", [42, 123, 999])

    per_seed = {}
    pooled = {"n_snapshots": 0, "ours_n": 0, "ours_ok": 0,
              "dt_n": 0, "dt_ok": 0, "dt_matched_n": 0, "dt_matched_ok": 0}

    for seed in seeds:
        cons = json.load(open(os.path.join(OUT, f"llm_consistency_results_uci_480_seed{seed}.json"),
                              encoding="utf-8"))
        snapshots = _teacher_data(cons["details"], LABEL)
        exp_dir = multi["results"][str(seed)]["exp_dir"]

        traces = load_traces(exp_dir)
        day_bounds = load_day_bounds(exp_dir)
        day_labels = trace_day_labels(len(traces), day_bounds)
        split_day = int(max(day_labels) * TRAIN_RATIO) + 1
        warm_cloud = [t for t, d in zip(traces, day_labels)
                      if d < split_day and (t.get("execution") or {}).get("mode") == "cloud"]

        eng_warm = _ours_engine_warm(traces, day_labels, split_day)
        dt = DecisionTreeBaseline(seed=42)
        dt.train(warm_cloud)
        feature_names = list(dt._feature_names)

        rows = []
        for s in snapshots:
            sensors = s.get("sensors", {})
            key = _action_key(s.get("majority"))
            oa, oc = _ours_action(eng_warm, sensors)
            feat = np.array([[sensors.get(f, 0) or 0 for f in feature_names]])
            proba = dt._tree.predict_proba(feat)[0]
            da, dc = _dt_action(proba, dt._tree.classes_)
            rows.append({"key": key, "ours": oa, "ours_conf": oc,
                         "dt": da, "dt_conf": dc})

        ours_n, ours_ok = _precision(rows, "ours")
        dt_n, dt_ok = _precision(rows, "dt")

        # Decision tree restricted to its own top-k *accepted* actions,
        # k = the number of snapshots on which DistillToMCU acted. Ranking
        # no-action predictions as if they were actions would make the
        # selective baseline invalid.
        ranked = sorted([r for r in rows if r["dt"] is not None],
                        key=lambda r: r["dt_conf"], reverse=True)
        matched = ranked[:ours_n]
        matched_n, matched_ok = _precision(matched, "dt")

        # Precision-at-coverage curve over the subset the tree accepts.
        n_snap = len(rows)
        curve = {}
        for pct in COVERAGE_GRID:
            k = max(1, int(round(n_snap * pct / 100.0)))
            if k > len(ranked):
                continue
            sub = ranked[:k]
            n_, ok_ = _precision(sub, "dt")
            curve[str(pct)] = {"n": n_, "precision_pct": round(ok_ / max(1, n_) * 100, 1)}

        per_seed[str(seed)] = {
            "n_snapshots": n_snap,
            "ours": {"n_local": ours_n, "n_correct": ours_ok,
                     "coverage_pct": round(ours_n / max(1, n_snap) * 100, 1),
                     "precision_pct": round(ours_ok / max(1, ours_n) * 100, 1)},
            "dt_full": {"n_local": dt_n, "n_correct": dt_ok,
                        "coverage_pct": round(dt_n / max(1, n_snap) * 100, 1),
                        "precision_pct": round(dt_ok / max(1, dt_n) * 100, 1)},
            "dt_matched_coverage": {"n_local": matched_n, "n_correct": matched_ok,
                                    "coverage_pct": round(ours_n / max(1, n_snap) * 100, 1),
                                    "precision_pct": round(matched_ok / max(1, matched_n) * 100, 1)},
            "dt_precision_at_coverage_pct": curve,
            "teacher_self_agreement_pct": multi["results"][str(seed)].get("teacher_self_agreement_pct"),
        }

        pooled["n_snapshots"] += n_snap
        pooled["ours_n"] += ours_n
        pooled["ours_ok"] += ours_ok
        pooled["dt_n"] += dt_n
        pooled["dt_ok"] += dt_ok
        pooled["dt_matched_n"] += matched_n
        pooled["dt_matched_ok"] += matched_ok

    n_snap = pooled["n_snapshots"]
    pooled_out = {
        "n_snapshots": n_snap,
        "ours": {
            "n_local": pooled["ours_n"], "n_correct": pooled["ours_ok"],
            "coverage_pct": round(pooled["ours_n"] / max(1, n_snap) * 100, 1),
            "precision_pct": round(pooled["ours_ok"] / max(1, pooled["ours_n"]) * 100, 1),
        },
        "dt_full": {
            "n_local": pooled["dt_n"], "n_correct": pooled["dt_ok"],
            "coverage_pct": round(pooled["dt_n"] / max(1, n_snap) * 100, 1),
            "precision_pct": round(pooled["dt_ok"] / max(1, pooled["dt_n"]) * 100, 1),
        },
        "dt_matched_coverage": {
            "n_local": pooled["dt_matched_n"], "n_correct": pooled["dt_matched_ok"],
            "coverage_pct": round(pooled["dt_matched_n"] / max(1, n_snap) * 100, 1),
            "precision_pct": round(pooled["dt_matched_ok"] / max(1, pooled["dt_matched_n"]) * 100, 1),
        },
    }

    out = {
        "protocol": {
            "dataset": "UCI Occupancy Detection (pooled 3-seed teacher replay)",
            "seeds": seeds,
            "n_snapshots_total": n_snap,
            "teacher_majority_reference": "majority of three T=0 repeats",
            "matched_coverage_rule": "decision tree restricted to its own top-k "
                                     "most confident snapshots, k = DistillToMCU n_local (per seed)",
            "dt_abstention": "max predict_proba < 0.5 falls back to cloud (as in _dt_action)",
            "no_api_calls": True,
        },
        "pooled": pooled_out,
        "per_seed": per_seed,
    }

    path = os.path.join(OUT, "same_action_rate.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[same-action-rate] wrote {path}")
    p = pooled_out
    print(f"  pooled n={n_snap}")
    print(f"  Ours             coverage {p['ours']['coverage_pct']:5.1f}%  "
          f"precision {p['ours']['precision_pct']:5.1f}%  ({p['ours']['n_correct']}/{p['ours']['n_local']})")
    print(f"  DT (full)        coverage {p['dt_full']['coverage_pct']:5.1f}%  "
          f"precision {p['dt_full']['precision_pct']:5.1f}%  ({p['dt_full']['n_correct']}/{p['dt_full']['n_local']})")
    print(f"  DT (matched cov) coverage {p['dt_matched_coverage']['coverage_pct']:5.1f}%  "
          f"precision {p['dt_matched_coverage']['precision_pct']:5.1f}%  "
          f"({p['dt_matched_coverage']['n_correct']}/{p['dt_matched_coverage']['n_local']})")
    return out


if __name__ == "__main__":
    run()
