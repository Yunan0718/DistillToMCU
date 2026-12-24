#!/usr/bin/env python3
"""Component-level ablation for COMIC on the UCI teacher replay.

The three COMIC mechanisms are toggled while keeping the rest of the pipeline
fixed: split-conformal margins, the rule-quality gate, and lifecycle
enforcement.  Results are evaluated on the same 3 x 480-snapshot UCI teacher
replay used for the matched-coverage analysis, with a separate held-out
days 22--30 view.  No LLM API calls are made.
"""
from __future__ import annotations

import itertools
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POC = ROOT / "poc"
OUT = POC / "output"
sys.path.insert(0, str(POC))

from baselines import trace_day_labels
from distiller import Distiller
from rule_engine import RuleEngine
from run_full_analysis import load_day_bounds, load_traces
from teacher_replay import _action_key, _teacher_data

EXP_DIR = "run4b_uci_seed42"
REPLAY_SEEDS = (42, 123, 999)
TRAIN_RATIO = 0.7
MATCHED_COVERAGE = 0.176


def _snapshot_signature(sensors, user_input):
    return json.dumps(sensors, sort_keys=True, ensure_ascii=False) + "|" + (user_input or "")


def _load_replays():
    traces = load_traces(EXP_DIR)
    day_bounds = load_day_bounds(EXP_DIR)
    day_labels = trace_day_labels(len(traces), day_bounds)
    split_day = int(max(day_labels) * TRAIN_RATIO) + 1
    warm = [trace for trace, day in zip(traces, day_labels) if day < split_day]

    by_signature = {}
    for index, (trace, day) in enumerate(zip(traces, day_labels)):
        by_signature.setdefault(
            _snapshot_signature(trace.get("sensors", {}), trace.get("user_input", "")),
            (index, day),
        )

    replays = []
    for seed in REPLAY_SEEDS:
        payload = json.loads(
            (OUT / f"llm_consistency_results_uci_480_seed{seed}.json").read_text(encoding="utf-8")
        )
        snapshots = _teacher_data(payload["details"], "uci_v3")
        mapped = []
        for snapshot in snapshots:
            key = _snapshot_signature(snapshot.get("sensors", {}), snapshot.get("user_input", ""))
            if key not in by_signature:
                raise KeyError(f"UCI snapshot signature not found in {EXP_DIR}: seed={seed}")
            _, day = by_signature[key]
            mapped.append({"day": day, "snapshot": snapshot, "seed": seed})
        replays.append(mapped)
    return traces, day_labels, split_day, warm, replays


def _build_engine(warm, use_conformal, use_quality_gate, enforce_lifecycle):
    engine = RuleEngine(enforce_lifecycle=enforce_lifecycle)
    distiller = Distiller(
        engine,
        llm_client=None,
        use_quality_gate=use_quality_gate,
        use_conformal=use_conformal,
    )
    distiller.distill(warm)
    return engine


def _predictions(engine, rows):
    predictions = []
    for row in rows:
        snapshot = row["snapshot"]
        matches = engine.match(snapshot.get("sensors", {}))
        best = engine.resolve_conflict(matches) if matches else None
        if best is None:
            continue
        action = (best.action.get("device"), best.action.get("command", "on"))
        teacher_action = _action_key(snapshot.get("majority"))
        predictions.append(
            {
                "row": row,
                "action": action,
                "teacher_action": teacher_action,
                "correct": teacher_action is not None and action == teacher_action,
                "confidence": float(best.confidence),
                "rule_id": best.id,
            }
        )
    return predictions


def _natural_metrics(rows, predictions):
    teacher_actions = sum(_action_key(r["snapshot"].get("majority")) is not None for r in rows)
    local = len(predictions)
    correct = sum(row["correct"] for row in predictions)
    return {
        "n_snapshots": len(rows),
        "n_teacher_actions": teacher_actions,
        "n_local": local,
        "n_correct": correct,
        "coverage_pct": round(local / max(1, len(rows)) * 100, 1),
        "precision_pct": round(correct / max(1, local) * 100, 1) if local else None,
        "recall_pct": round(correct / max(1, teacher_actions) * 100, 1),
    }


def _matched_metrics(rows, predictions, target_coverage):
    teacher_actions = sum(_action_key(r["snapshot"].get("majority")) is not None for r in rows)
    ordered = sorted(
        predictions,
        key=lambda row: (
            -row["confidence"],
            row["row"]["seed"],
            row["row"]["day"],
            row["rule_id"],
        ),
    )
    n_keep = min(len(ordered), max(1, int(round(target_coverage * len(rows)))))
    kept = ordered[:n_keep]
    correct = sum(row["correct"] for row in kept)
    return {
        "target_coverage_pct": round(target_coverage * 100, 1),
        "achieved_coverage_pct": round(n_keep / max(1, len(rows)) * 100, 1),
        "n_local": n_keep,
        "n_correct": correct,
        "precision_pct": round(correct / max(1, n_keep) * 100, 1) if n_keep else None,
        "recall_pct": round(correct / max(1, teacher_actions) * 100, 1),
    }


def _aggregate_seed_metrics(metrics):
    fields = ("coverage_pct", "precision_pct", "recall_pct")
    out = {}
    for field in fields:
        vals = [m[field] for m in metrics if m[field] is not None]
        out[f"{field}_mean"] = round(statistics.mean(vals), 1) if vals else None
        out[f"{field}_sd"] = round(statistics.stdev(vals), 1) if len(vals) > 1 else 0.0
    return out


def main():
    traces, day_labels, split_day, warm, replays = _load_replays()
    del traces, day_labels
    combos = list(itertools.product((True, False), repeat=3))
    results = {}
    for use_conformal, use_quality_gate, enforce_lifecycle in combos:
        engine = _build_engine(
            warm,
            use_conformal=use_conformal,
            use_quality_gate=use_quality_gate,
            enforce_lifecycle=enforce_lifecycle,
        )
        name = (
            f"conformal_{int(use_conformal)}_"
            f"gate_{int(use_quality_gate)}_lifecycle_{int(enforce_lifecycle)}"
        )
        all_rows = [row for replay in replays for row in replay]
        all_pred = _predictions(engine, all_rows)
        seed_rows = []
        for replay in replays:
            rows = list(replay)
            pred = _predictions(engine, rows)
            held_rows = [r for r in rows if r["day"] >= split_day]
            held_pred = [p for p in pred if p["row"]["day"] >= split_day]
            seed_rows.append(
                {
                    "seed": rows[0]["seed"],
                    "all": _natural_metrics(rows, pred),
                    "matched_176": _matched_metrics(rows, pred, MATCHED_COVERAGE),
                    "held_out": _natural_metrics(held_rows, held_pred),
                }
            )
        held_all_rows = [row for row in all_rows if row["day"] >= split_day]
        held_all_pred = [p for p in all_pred if p["row"]["day"] >= split_day]
        results[name] = {
            "flags": {
                "use_conformal": use_conformal,
                "use_quality_gate": use_quality_gate,
                "enforce_lifecycle": enforce_lifecycle,
            },
            "n_rules": len(engine.rules),
            "n_executable_rules": (
                len(engine.rules)
                if not enforce_lifecycle
                else sum(r.state in ("verified", "active") for r in engine.rules.values())
            ),
            "all_replay": {
                "pooled": _natural_metrics(all_rows, all_pred),
                "seed_mean_sd": _aggregate_seed_metrics([r["all"] for r in seed_rows]),
                "matched_176": _matched_metrics(all_rows, all_pred, MATCHED_COVERAGE),
                "per_seed": [r["all"] for r in seed_rows],
            },
            "held_out_days_22_30": {
                "pooled": _natural_metrics(held_all_rows, held_all_pred),
                "seed_mean_sd": _aggregate_seed_metrics([r["held_out"] for r in seed_rows]),
                "matched_176": _matched_metrics(held_all_rows, held_all_pred, MATCHED_COVERAGE),
                "per_seed": [r["held_out"] for r in seed_rows],
            },
        }
        full = results[name]["all_replay"]["seed_mean_sd"]
        matched = results[name]["all_replay"]["matched_176"]
        print(
            f"{name}: rules={len(engine.rules)} "
            f"natural P/R/cov={full['precision_pct_mean']}/"
            f"{full['recall_pct_mean']}/{full['coverage_pct_mean']} "
            f"matched P={matched['precision_pct']} cov={matched['achieved_coverage_pct']}"
        )

    payload = {
        "protocol": {
            "dataset": "UCI Occupancy Detection",
            "trace_source": EXP_DIR,
            "warm_window": f"days 1-{split_day - 1}",
            "held_out_window": f"days {split_day}-30",
            "teacher_replay": "3 x 480 snapshots (seed 42/123/999), teacher T=0 majority",
            "matched_coverage_target_pct": round(MATCHED_COVERAGE * 100, 1),
            "matched_ranking": "rule confidence, deterministic tie-break",
            "scope": "component toggles isolate conformal margins, quality gate, and lifecycle enforcement; this is a UCI ablation, not a claim of universal superiority",
            "no_api_calls": True,
        },
        "combinations": results,
    }
    output_path = OUT / "component_ablation_uci.json"
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())