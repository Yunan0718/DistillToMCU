#!/usr/bin/env python3
"""Day-by-day rule drift on the UCI replay (R1 follow-up).

The manuscript reports that the day-30 rule set (what a deployed device would
carry) reaches only 7.1% precision on the 60-snapshot teacher replay, against
50.0% for the warm-up rule set. Reviewer 1 read this as the rule lifecycle
degrading. This script traces the whole trajectory rather than only the two
endpoints and tests a simple mitigation: re-distilling from a sliding window
of recent cloud traces instead of the cumulative history.

No LLM API calls: everything is replayed from the saved traces.

Output: output/day30_rule_drift.json
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from baselines import trace_day_labels
from distiller import Distiller
from rule_engine import RuleEngine
from run_full_analysis import load_day_bounds, load_traces
from teacher_replay import _action_key, _engine_action, _teacher_data

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
EXP_DIR = "run4b_uci_seed42"
WINDOWS = [7, 14]


def _evaluate(engine, snapshots):
    n = ok = 0
    for s in snapshots:
        act = _engine_action(engine, s.get("sensors", {}))
        if act is None:
            continue
        n += 1
        key = _action_key(s.get("majority"))
        if key is not None and act == key:
            ok += 1
    return {"n_local": n, "n_correct": ok,
            "coverage_pct": round(n / max(1, len(snapshots)) * 100, 1),
            "precision_pct": round(ok / max(1, n) * 100, 1) if n else None}


def _distill(subset):
    eng = RuleEngine()
    Distiller(eng, llm_client=None).distill(subset)
    return eng


def run():
    traces = load_traces(EXP_DIR)
    day_bounds = load_day_bounds(EXP_DIR)
    day_labels = trace_day_labels(len(traces), day_bounds)
    n_days = max(day_labels)

    cons = json.load(open(os.path.join(OUT, "llm_consistency_results_uci_480_seed42.json"),
                          encoding="utf-8"))
    snapshots = _teacher_data(cons["details"], "uci_v3")

    per_day = {}
    for d in range(1, n_days + 1):
        up = [t for t, dd in zip(traces, day_labels) if dd <= d]
        eng = _distill(up)
        r = _evaluate(eng, snapshots)
        r["n_rules"] = len(eng.rules)
        cell = {"cumulative": r}
        for W in WINDOWS:
            lo = max(1, d - W + 1)
            sub = [t for t, dd in zip(traces, day_labels) if lo <= dd <= d]
            eng = _distill(sub)
            r = _evaluate(eng, snapshots)
            r["n_rules"] = len(eng.rules)
            cell[f"window_{W}"] = r
        per_day[str(d)] = cell

    last = per_day[str(n_days)]
    out = {
        "protocol": {
            "dataset": "UCI Occupancy Detection",
            "replay": "480-snapshot teacher replay (seed 42), teacher majority as ground truth",
            "exp_dir": EXP_DIR,
            "days": n_days,
            "mitigation": "re-distill from the cloud traces of the last W days instead of the cumulative history",
            "windows_days": WINDOWS,
            "no_api_calls": True,
        },
        "day30": last,
        "per_day": per_day,
    }
    p = os.path.join(OUT, "day30_rule_drift.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[day-drift] wrote {p}")
    print(f"  day {n_days} cumulative : {last['cumulative']}")
    for W in WINDOWS:
        print(f"  day {n_days} window {W:2d}d : {last[f'window_{W}']}")
    return out


if __name__ == "__main__":
    run()