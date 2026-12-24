#!/usr/bin/env python3
"""Coverage-cap sweep (exploratory, does not change the production config).

Drops warm-up rules whose coverage of the warm traces exceeds a cap and
measures held-out autonomy rate (days 22-30) across the 9 seed-42 datasets,
to check whether a "rule must not cover too much of the background"
regularizer would help or hurt.
"""
import sys
sys.path.insert(0, r"D:\fuyou1\poc")
from teacher_replay import _ours_engine_warm, TRAIN_RATIO
from baselines import trace_day_labels
from run_full_analysis import load_traces, load_day_bounds

dirs = ["run4b_seed42_seed42", "run4b_seed123_seed42", "run4b_seed999_seed42", "run4b_seed777_seed42",
        "run4b_uci_seed42", "run4b_strands_seed42", "run4b_sml2010_seed42", "run4b_steel_seed42",
        "run4b_airquality_seed42"]
caps = [0.3, 0.5, 0.7, 1.0]


def ar_of(engine, test):
    n = ok = 0
    for t in test:
        m = engine.match(t.get("sensors", {}))
        if m:
            b = engine.resolve_conflict(m)
            if b is not None:
                n += 1
    return round(n / max(1, len(test)) * 100, 1)


summary = {c: [] for c in caps}
for d in dirs:
    tr = load_traces(d); dl = trace_day_labels(len(tr), load_day_bounds(d))
    split = int(max(dl) * TRAIN_RATIO) + 1
    warm = [t for t, x in zip(tr, dl) if x < split]
    test = [t for t, x in zip(tr, dl) if x >= split]
    eng = _ours_engine_warm(tr, dl, split)
    cov = {}
    for rid, r in eng.rules.items():
        cov[rid] = sum(1 for t in warm if r.matches(t.get("sensors", {}))) / max(1, len(warm))
    row = {}
    for c in caps:
        e = _ours_engine_warm(tr, dl, split)
        for rid in list(e.rules):
            if cov[rid] > c:
                e.rules.pop(rid, None)
        row[c] = ar_of(e, test)
        summary[c].append(row[c])
    print(f"{d:26s} caps(0.3/0.5/0.7/1.0) AR=", [row[c] for c in caps])

print("\nmean AR per cap:")
for c in caps:
    vals = summary[c]
    print(f"  cap={c}: mean {sum(vals)/len(vals):.1f}%")