#!/usr/bin/env python3
"""Independent teacher audit of run5 local-rule executions.

Selects at most three unique chronologically spread local-executed snapshots per
retained rule, queries a fresh DashScope DeepSeek-V4.1-Flash 1214 teacher three
times at T=0 under each dataset's original prompt, and compares the local rule
action with teacher majority. Both the paper-consistent first-tool action and
the first control call after ignoring read_sensors are reported. This measures
teacher fidelity, not independent control correctness.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POC = ROOT / "poc"
OUT = POC / "output"
sys.path.insert(0, str(POC))

import llm_client
from llm_consistency_experiment import (
    AIRQUALITY_SYSTEM_PROMPT,
    SML2010_SYSTEM_PROMPT,
    STEEL_SYSTEM_PROMPT,
    STRANDS_SYSTEM_PROMPT,
    SYNTHETIC_SYSTEM_PROMPT,
    UCI_SYSTEM_PROMPT,
)

BACKEND = "dashscope-deepseek-v4.1-flash-1214"
REPEATS = 3
MAX_PER_RULE = 3
DATASETS = {
    "run5_seed42_seed42": SYNTHETIC_SYSTEM_PROMPT,
    "run5_seed123_seed42": SYNTHETIC_SYSTEM_PROMPT,
    "run5_seed999_seed42": SYNTHETIC_SYSTEM_PROMPT,
    "run5_seed777_seed42": SYNTHETIC_SYSTEM_PROMPT,
    "run5_strands_seed42": STRANDS_SYSTEM_PROMPT,
    "run5_uci_seed42": UCI_SYSTEM_PROMPT,
    "run5_sml2010_seed42": SML2010_SYSTEM_PROMPT,
    "run5_steel_seed42": STEEL_SYSTEM_PROMPT,
    "run5_airquality_seed42": AIRQUALITY_SYSTEM_PROMPT,
}


def load_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def extract_primary_action(tool_calls):
    if not tool_calls:
        return None
    func = tool_calls[0].get("function", {})
    raw_name = str(func.get("name") or "")
    if "_control" not in raw_name:
        return None
    device = raw_name.replace("_control", "")
    try:
        args = json.loads(func.get("arguments", "{}"))
    except json.JSONDecodeError:
        args = {}
    return device, args.get("command", "?")


def extract_control_action(tool_calls):
    for tool_call in tool_calls or []:
        func = tool_call.get("function", {})
        raw_name = str(func.get("name") or "")
        if "_control" not in raw_name:
            continue
        device = raw_name.replace("_control", "")
        try:
            args = json.loads(func.get("arguments", "{}"))
        except json.JSONDecodeError:
            args = {}
        return device, args.get("command", "on")
    return None


def normalize_action(action):
    if action is None or action[1] == "?":
        return None
    return action


def local_rule_action(rule):
    action = rule.get("action") or {}
    device = action.get("device")
    command = action.get("command", "on")
    return (device, command) if device else None


def select_unique_local_traces(traces, max_per_rule):
    by_rule = defaultdict(list)
    seen = set()
    for trace_index, trace in enumerate(traces):
        execution = trace.get("execution") or {}
        if execution.get("mode") != "local":
            continue
        rule_id = execution.get("rule_id")
        sensor_key = json.dumps(
            trace.get("sensors", {}), sort_keys=True, ensure_ascii=False
        )
        if not rule_id or (rule_id, sensor_key) in seen:
            continue
        seen.add((rule_id, sensor_key))
        by_rule[rule_id].append((trace_index, trace))
    selected = []
    for rule_id in sorted(by_rule):
        items = by_rule[rule_id]
        n = min(max_per_rule, len(items))
        positions = (
            [0]
            if n == 1
            else sorted({round(i * (len(items) - 1) / (n - 1)) for i in range(n)})
        )
        for position in positions:
            trace_index, trace = items[position]
            selected.append((rule_id, trace_index, trace))
    return selected


def query_teacher(system_prompt, user_input, sensors):
    sensor_text = "\n".join(
        f"  {key}: {value}"
        for key, value in sensors.items()
        if value is not None
    )
    response = llm_client.call_llm_with_backend(
        [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"Current sensors:\n{sensor_text}\n\n"
                    f"User says: \"{user_input}\"\n\n"
                    "Decide what action to take. Use the available tools "
                    "if device control is needed."
                ),
            },
        ],
        tools=llm_client.build_tools(),
        backend=BACKEND,
        temperature=0.0,
        max_tokens=1024,
    )
    tool_calls = response.get("tool_calls") or []
    primary = extract_primary_action(tool_calls)
    control = extract_control_action(tool_calls)
    return {
        "primary_action": list(primary) if primary else None,
        "control_action": list(control) if control else None,
        "model": response.get("model"),
        "finish_reason": response.get("finish_reason"),
        "latency_ms": response.get("latency_ms"),
        "retry_count": response.get("retry_count", 0),
        "error": response.get("error"),
    }


def majority(votes):
    normalized = [normalize_action(vote) for vote in votes]
    counts = Counter(normalized)
    top, count = counts.most_common(1)[0]
    return top if count >= 2 else None


def audit_snapshot(item):
    rule_id, trace_index, trace, snapshot = item
    responses = [
        query_teacher(
            snapshot["system_prompt"],
            trace.get("user_input", "") or "",
            trace.get("sensors", {}),
        )
        for _ in range(REPEATS)
    ]
    primary_votes = [
        tuple(response["primary_action"]) if response["primary_action"] else None
        for response in responses
    ]
    control_votes = [
        tuple(response["control_action"]) if response["control_action"] else None
        for response in responses
    ]
    primary_majority = majority(primary_votes)
    control_majority = majority(control_votes)
    local_action = (
        tuple(snapshot["local_action"]) if snapshot["local_action"] else None
    )
    return {
        "source": snapshot["source"],
        "rule_id": rule_id,
        "trace_index": trace_index,
        "final_state": snapshot["final_state"],
        "final_confidence": snapshot["final_confidence"],
        "local_action": snapshot["local_action"],
        "responses": responses,
        "primary_repeat_actions": [
            list(vote) if vote else None for vote in primary_votes
        ],
        "control_repeat_actions": [
            list(vote) if vote else None for vote in control_votes
        ],
        "primary_teacher_majority": list(primary_majority) if primary_majority else None,
        "control_teacher_majority": list(control_majority) if control_majority else None,
        "primary_teacher_self_consistent": len(set(primary_votes)) <= 1,
        "control_teacher_self_consistent": len(set(control_votes)) <= 1,
        "primary_confirmed": local_action is not None and local_action == primary_majority,
        "control_confirmed": local_action is not None and local_action == control_majority,
        "error_count": sum(
            1
            for response in responses
            if response.get("error")
            or str(response.get("finish_reason") or "").startswith("error")
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)

    items = []
    for run_dir, system_prompt in DATASETS.items():
        traces = load_jsonl(OUT / run_dir / "traces.jsonl")
        rules = json.loads(
            (OUT / run_dir / "rules_snapshot.json").read_text(encoding="utf-8")
        )
        rules_by_id = {rule.get("id"): rule for rule in rules}
        selected = select_unique_local_traces(traces, MAX_PER_RULE)
        for rule_id, trace_index, trace in selected:
            rule = rules_by_id.get(rule_id)
            if not rule:
                continue
            items.append(
                (
                    rule_id,
                    trace_index,
                    trace,
                    {
                        "source": run_dir,
                        "system_prompt": system_prompt,
                        "final_state": rule.get("state"),
                        "final_confidence": rule.get("confidence"),
                        "local_action": local_rule_action(rule),
                    },
                )
            )

    print(f"selected_snapshots={len(items)} teacher_calls={len(items) * REPEATS}")
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(audit_snapshot, item) for item in items]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            row = future.result()
            rows.append(row)
            print(
                f"[{index}/{len(items)}] {row['source']} {row['rule_id']} "
                f"conf={row['final_confidence']} "
                f"primary={row['primary_confirmed']} control={row['control_confirmed']}"
            )
    rows.sort(key=lambda row: (row["source"], row["rule_id"], row["trace_index"]))

    n = len(rows)
    metrics = {
        "primary_confirmed": sum(row["primary_confirmed"] for row in rows),
        "control_confirmed": sum(row["control_confirmed"] for row in rows),
        "primary_self_consistent": sum(
            row["primary_teacher_self_consistent"] for row in rows
        ),
        "control_self_consistent": sum(
            row["control_teacher_self_consistent"] for row in rows
        ),
    }
    action_distribution = Counter(
        tuple(row["primary_teacher_majority"])
        if row["primary_teacher_majority"]
        else None
        for row in rows
    )
    per_rule = defaultdict(
        lambda: {"n": 0, "primary_confirmed": 0, "control_confirmed": 0}
    )
    for row in rows:
        key = f"{row['source']}::{row['rule_id']}"
        per_rule[key]["n"] += 1
        per_rule[key]["primary_confirmed"] += int(row["primary_confirmed"])
        per_rule[key]["control_confirmed"] += int(row["control_confirmed"])
    confidence_by_rule = {
        f"{row['source']}::{row['rule_id']}": row["final_confidence"]
        for row in rows
    }

    payload = {
        "protocol": {
            "purpose": "independent teacher confirmation audit of local executions",
            "run_cohort": "run5",
            "backend": BACKEND,
            "datasets": list(DATASETS),
            "selection": "up to 3 unique chronologically spread local snapshots per retained rule",
            "repeats_per_snapshot": REPEATS,
            "temperature": 0.0,
            "majority_rule": "top action needs >=2 of 3 votes; ties -> no action",
            "primary_action_definition": "paper protocol: first tool call, device+command",
            "control_action_definition": "first controlling tool call after ignoring read_sensors",
            "scope_caveat": (
                "Teacher confirmation measures fidelity to the cloud teacher, not "
                "independent control correctness. Final saved confidence is used "
                "because per-execution confidence was not logged in run5 traces."
            ),
        },
        "summary": {
            "n_snapshots": n,
            "n_rules": len(per_rule),
            "teacher_calls": n * REPEATS,
            "primary_confirmed_n": metrics["primary_confirmed"],
            "primary_confirmed_pct": round(metrics["primary_confirmed"] / max(1, n) * 100, 1),
            "control_confirmed_n": metrics["control_confirmed"],
            "control_confirmed_pct": round(metrics["control_confirmed"] / max(1, n) * 100, 1),
            "primary_self_consistent_n": metrics["primary_self_consistent"],
            "primary_self_consistent_pct": round(metrics["primary_self_consistent"] / max(1, n) * 100, 1),
            "control_self_consistent_n": metrics["control_self_consistent"],
            "control_self_consistent_pct": round(metrics["control_self_consistent"] / max(1, n) * 100, 1),
            "error_count": sum(row["error_count"] for row in rows),
            "final_confidence": {
                "min": round(min(row["final_confidence"] for row in rows), 4),
                "median": round(statistics.median(row["final_confidence"] for row in rows), 4),
                "max": round(max(row["final_confidence"] for row in rows), 4),
            },
            "primary_teacher_majority_distribution": {
                ("None" if key is None else ".".join(key)): value
                for key, value in action_distribution.most_common()
            },
        },
        "per_rule": {
            key: {
                **value,
                "primary_confirmation_pct": round(value["primary_confirmed"] / max(1, value["n"]) * 100, 1),
                "control_confirmation_pct": round(value["control_confirmed"] / max(1, value["n"]) * 100, 1),
                "final_confidence": confidence_by_rule[key],
            }
            for key, value in sorted(per_rule.items())
        },
        "rows": rows,
    }
    output_path = OUT / "confidence_audit_run5.json"
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(payload["summary"], indent=2, ensure_ascii=False))
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())