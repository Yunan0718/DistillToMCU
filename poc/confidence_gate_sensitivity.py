#!/usr/bin/env python3
"""Sensitivity of an explicit confidence floor on the UCI warm-up replay.

No API calls. The deployed state gate is already verified/active; this sweep
adds a separate rule-confidence floor to show the safe plateau around the
single retained UCI warm-up rule.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from run_full_analysis import load_traces, load_day_bounds
from baselines import trace_day_labels
from teacher_replay import TRAIN_RATIO, _action_key, _ours_engine_warm, _teacher_data
from rule_engine import wilson_score

OUT = ROOT / "output"
EXP = "run4b_uci_seed42"
GRID = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.92, 0.93, 0.94]

traces = load_traces(EXP)
days = trace_day_labels(len(traces), load_day_bounds(EXP))
split = int(max(days) * TRAIN_RATIO) + 1
idx = {}
for i, t in enumerate(traces):
    sig = json.dumps(t.get("sensors", {}), sort_keys=True, ensure_ascii=False) + "|" + (t.get("user_input", "") or "")
    idx.setdefault(sig, []).append(i)

warm_snaps, held_snaps = [], []
for seed in (42, 123, 999):
    p = OUT / f"llm_consistency_results_uci_480_seed{seed}.json"
    cons = json.loads(p.read_text(encoding="utf-8"))
    for s in _teacher_data(cons["details"], "uci_v3"):
        sig = json.dumps(s.get("sensors", {}), sort_keys=True, ensure_ascii=False) + "|" + (s.get("user_input", "") or "")
        ii = idx.get(sig, [])
        day = days[ii[0]] if ii else None
        (warm_snaps if day is not None and day < split else held_snaps).append(s)

eng = _ours_engine_warm(traces, days, split)

def evaluate(snaps, tau):
    n = ok = 0
    for s in snaps:
        ms = [r for r in eng.match(s.get("sensors", {})) if float(r.confidence) >= tau]
        best = eng.resolve_conflict(ms) if ms else None
        if best is None:
            continue
        n += 1
        key = _action_key(s.get("majority"))
        act = (best.action.get("device"), best.action.get("command", "on"))
        ok += int(key is not None and act == key)
    return {
        "n_local": n,
        "n_correct": ok,
        "coverage_pct": round(n / max(1, len(snaps)) * 100, 1),
        "precision_pct": round(ok / n * 100, 1) if n else None,
        "wilson_lower_pct": round(wilson_score(ok, n) * 100, 1) if n else None,
    }

results = {}
for tau in GRID:
    results[f"{tau:.2f}"] = {
        "warm": evaluate(warm_snaps, tau),
        "held": evaluate(held_snaps, tau),
    }

payload = {
    "protocol": {
        "dataset": "UCI Occupancy Detection",
        "replay_seeds": [42, 123, 999],
        "warm_split_snapshots": len(warm_snaps),
        "held_split_snapshots": len(held_snaps),
        "rule_set": "seed-42 warm-up engine",
        "state_gate": "verified or active only",
        "threshold_meaning": "additional rule-confidence floor",
        "no_api_calls": True,
    },
    "grid": GRID,
    "results": results,
}
path = OUT / "confidence_gate_sensitivity.json"
path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
print(path)
for tau in GRID:
    r = results[f"{tau:.2f}"]
    print(tau, r["warm"], r["held"])