#!/usr/bin/env python3
"""Audit held-out sensor coverage for DistillToMCU warm-up rules.

For every prospective run, reconstruct the warm-up rule engine from days 1--21
and compare verified/active rules with held-out cloud traces from days 22--30.
A trace is eligible for a rule when the teacher's primary device-command action
matches the rule action. The script reports coordinate coverage, strict joint
coverage, and firmware-style joint matching. It is offline and uses no API.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POC = ROOT / "poc"
OUT = POC / "output"
sys.path.insert(0, str(POC))

# Match the scientific-stack import order used by the prospective analysis.
import scipy.stats  # noqa: F401
import sklearn.tree  # noqa: F401

import run_full_analysis as rfa
from baselines import extract_cloud_action, trace_day_labels
from run_5x import build_tasks
from teacher_replay import TRAIN_RATIO, _ours_engine_warm


NUMERIC_OPS = {"gte", "lte", "gt", "lt", "eq"}


def parse_seeds(value: str) -> list[int]:
    seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not seeds:
        raise ValueError("at least one seed is required")
    return seeds


def condition_holds(condition: dict, value: float) -> bool:
    op = condition.get("op")
    threshold = float(condition.get("value"))
    if op == "gte":
        return value >= threshold
    if op == "lte":
        return value <= threshold
    if op == "gt":
        return value > threshold
    if op == "lt":
        return value < threshold
    if op == "eq":
        return value == threshold
    raise ValueError(f"unsupported numeric operator: {op!r}")


def wilson_interval(hits: int, total: int, z: float = 1.96) -> list[float] | None:
    if total <= 0:
        return None
    p = hits / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return [
        round(100.0 * max(0.0, center - half), 1),
        round(100.0 * min(1.0, center + half), 1),
    ]


def pct(hits: int, total: int) -> float | None:
    return round(100.0 * hits / total, 1) if total else None


def audit_task(task: dict, split_ratio: float = TRAIN_RATIO) -> dict:
    traces = rfa.load_traces(task["out"].name)
    bounds = rfa.load_day_bounds(task["out"].name)
    day_labels = trace_day_labels(len(traces), bounds)
    split_day = int(max(day_labels) * split_ratio) + 1
    engine = _ours_engine_warm(traces, day_labels, split_day)
    released_rules = [
        rule for rule in engine.rules.values()
        if rule.state in ("verified", "active")
    ]

    heldout_cloud = []
    for trace, day in zip(traces, day_labels):
        if day < split_day:
            continue
        if trace.get("execution", {}).get("mode") != "cloud":
            continue
        action = extract_cloud_action(trace)
        if action:
            heldout_cloud.append((trace, action))

    coordinate_hits = coordinate_total = 0
    strict_joint_hits = strict_joint_total = 0
    engine_joint_hits = engine_joint_total = 0
    rule_rows = []

    for rule in released_rules:
        action = rule.action or {}
        device = action.get("device")
        command = action.get("command", "on")
        matches = [
            trace for trace, teacher_action in heldout_cloud
            if teacher_action.get("device") == device
            and teacher_action.get("command") == command
        ]
        if not matches:
            continue

        rule_coord_hits = rule_coord_total = 0
        rule_strict_hits = rule_engine_hits = 0
        for trace in matches:
            sensors = trace.get("sensors") or {}
            for condition in rule.conditions:
                sensor = condition.get("sensor")
                op = condition.get("op")
                raw = sensors.get(sensor) if sensor else None
                if not sensor or op not in NUMERIC_OPS or not isinstance(raw, (int, float)):
                    continue
                ok = condition_holds(condition, float(raw))
                coordinate_total += 1
                rule_coord_total += 1
                coordinate_hits += int(ok)
                rule_coord_hits += int(ok)

            sensor_conditions = [c for c in rule.conditions if c.get("sensor")]
            all_present = all(
                c.get("sensor") in sensors and sensors.get(c.get("sensor")) is not None
                for c in sensor_conditions
            )
            if all_present:
                strict_ok = all(
                    rule._check_condition(condition, sensors, None, None)
                    for condition in rule.conditions
                )
                strict_joint_total += 1
                rule_strict_hits += int(strict_ok)
                strict_joint_hits += int(strict_ok)

            engine_ok = rule.matches(sensors)
            engine_joint_total += 1
            rule_engine_hits += int(engine_ok)
            engine_joint_hits += int(engine_ok)

        rule_rows.append({
            "rule_id": rule.id,
            "action": f"{device}.{command}",
            "matched_action_snapshots": len(matches),
            "coordinate_hits": rule_coord_hits,
            "coordinate_checks": rule_coord_total,
            "coordinate_coverage_pct": pct(rule_coord_hits, rule_coord_total),
            "strict_joint_hits": rule_strict_hits,
            "strict_joint_checks": len(matches),
            "strict_joint_coverage_pct": pct(rule_strict_hits, len(matches)),
            "engine_joint_hits": rule_engine_hits,
            "engine_joint_coverage_pct": pct(rule_engine_hits, len(matches)),
        })

    return {
        "block": task["label"],
        "released_rules": len(released_rules),
        "eligible_rules": len(rule_rows),
        "action_snapshots": sum(row["matched_action_snapshots"] for row in rule_rows),
        "coordinate_hits": coordinate_hits,
        "coordinate_total": coordinate_total,
        "strict_joint_hits": strict_joint_hits,
        "strict_joint_total": strict_joint_total,
        "engine_joint_hits": engine_joint_hits,
        "engine_joint_total": engine_joint_total,
        "rules": rule_rows,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-tag", default="run5")
    parser.add_argument("--seeds", default="42,123,999,777")
    parser.add_argument("--output", default=str(OUT / "sensor_coverage_audit.json"))
    args = parser.parse_args(argv)

    tasks = build_tasks(seeds=parse_seeds(args.seeds), run_tag=args.run_tag)
    blocks = [audit_task(task) for task in tasks]
    fields = (
        "action_snapshots",
        "coordinate_hits",
        "coordinate_total",
        "strict_joint_hits",
        "strict_joint_total",
        "engine_joint_hits",
        "engine_joint_total",
    )
    summary = {field: sum(block[field] for block in blocks) for field in fields}
    summary["eligible_rule_count"] = sum(block["eligible_rules"] for block in blocks)
    summary["coordinate_coverage_pct"] = pct(
        summary["coordinate_hits"], summary["coordinate_total"]
    )
    summary["strict_joint_coverage_pct"] = pct(
        summary["strict_joint_hits"], summary["strict_joint_total"]
    )
    summary["engine_joint_coverage_pct"] = pct(
        summary["engine_joint_hits"], summary["engine_joint_total"]
    )
    summary["coordinate_coverage_wilson95_pct"] = wilson_interval(
        summary["coordinate_hits"], summary["coordinate_total"]
    )
    summary["strict_joint_coverage_wilson95_pct"] = wilson_interval(
        summary["strict_joint_hits"], summary["strict_joint_total"]
    )
    summary["engine_joint_coverage_wilson95_pct"] = wilson_interval(
        summary["engine_joint_hits"], summary["engine_joint_total"]
    )

    payload = {
        "protocol": {
            "run_tag": args.run_tag,
            "seeds": parse_seeds(args.seeds),
            "warmup_days": "1-21",
            "heldout_days": "22-30",
            "rule_states": ["verified", "active"],
            "eligible_action_definition": "teacher device+command matches rule action",
            "coordinate_denominator": "present numeric sensor values for numeric rule conditions",
            "strict_joint_definition": "all sensor conditions present and satisfied",
            "engine_joint_definition": "Rule.matches() with presence quorum and neutral missing fields",
            "no_api_calls": True,
        },
        "summary": summary,
        "blocks": blocks,
    }
    output = Path(args.output)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
