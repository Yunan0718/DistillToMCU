#!/usr/bin/env python3
"""Sensitivity of the rule-quality gate on the UCI teacher replay (R1 follow-up).

Sweeps RULE_MIN_PRECISION (cloud-trace precision floor) and RULE_MIN_SENSORS
(minimum distinct sensor fields per rule) over the warm-up distilled engine and
evaluates on the held-out (days 22-30) teacher snapshots, pooled over 3 seeds.

Warm-up / held-out split: snapshots are mapped back to their trace day via
(sensors, user_input); the warm-up window is days 1-21 (336 snapshots/seed) and
the held-out window days 22-30 (144 snapshots/seed).

No LLM API calls. Output: output/threshold_sensitivity.json
"""
from __future__ import annotations
import json, sys

sys.path.insert(0, r"D:\fuyou1\poc")
import distiller as D
from teacher_replay import _teacher_data, _action_key, _ours_engine_warm, TRAIN_RATIO
from baselines import trace_day_labels
from run_full_analysis import load_traces, load_day_bounds

OUT = r"D:\fuyou1\poc\output"
EXP = "run4b_uci_seed42"
PREC_GRID = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
SENS_GRID = [1, 2, 3]

traces = load_traces(EXP)
dl = trace_day_labels(len(traces), load_day_bounds(EXP))
split = int(max(dl) * TRAIN_RATIO) + 1


def sig(s, u):
    return json.dumps(s, sort_keys=True, ensure_ascii=False) + "|" + (u or "")


idxs = {}
for i, t in enumerate(traces):
    idxs.setdefault(sig(t.get("sensors", {}), t.get("user_input", "")), []).append(i)

seeds = (42, 123, 999)
snaps_warm, snaps_held = [], []
for seed in seeds:
    cons = json.load(open(rf"{OUT}\llm_consistency_results_uci_480_seed{seed}.json", encoding="utf-8"))
    for s in _teacher_data(cons["details"], "uci_v3"):
        ii = idxs.get(sig(s.get("sensors", {}), s.get("user_input", "")), [])
        day = dl[ii[0]] if ii else None
        (snaps_warm if (day is not None and day < split) else snaps_held).append(s)

print("snapshots: warm", len(snaps_warm), "held", len(snaps_held))


def ev(eng, snaps):
    n = ok = 0
    for s in snaps:
        ms = eng.match(s.get("sensors", {}))
        b = eng.resolve_conflict(ms) if ms else None
        if b is None:
            continue
        n += 1
        k = _action_key(s.get("majority"))
        a = (b.action.get("device"), b.action.get("command"))
        if k is not None and a == k:
            ok += 1
    return {"n_local": n, "n_correct": ok,
            "coverage_pct": round(n / max(1, len(snaps)) * 100, 1),
            "precision_pct": round(ok / max(1, n) * 100, 1) if n else None}


res = {}
for sens in SENS_GRID:
    for prec in PREC_GRID:
        D.RULE_MIN_PRECISION = prec
        D.RULE_MIN_SENSORS = sens
        eng = _ours_engine_warm(traces, dl, split)
        row = {"n_rules": len(eng.rules), "held": ev(eng, snaps_held), "warm": ev(eng, snaps_warm)}
        res[f"prec{prec}_sens{sens}"] = row
        print(f"prec={prec} sens={sens} rules={len(eng.rules)} "
              f"held: cov={row['held']['coverage_pct']} prec={row['held']['precision_pct']} "
              f"| warm: cov={row['warm']['coverage_pct']} prec={row['warm']['precision_pct']}")

json.dump({"protocol": {"dataset": "UCI", "seeds": list(seeds), "warm_days": "1-21",
                        "held_days": "22-30", "n_warm": len(snaps_warm), "n_held": len(snaps_held)},
           "grid_precision": PREC_GRID, "grid_sensors": SENS_GRID, "results": res},
          open(rf"{OUT}\threshold_sensitivity.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("wrote", rf"{OUT}\threshold_sensitivity.json")