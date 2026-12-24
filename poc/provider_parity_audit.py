#!/usr/bin/env python3
"""Controlled serving-provider consistency audit for DeepSeek-V4.1-Flash 1214.

The same 54 fixed run5 sensor snapshots are queried through the official
DeepSeek endpoint and Alibaba Model Studio's compatible endpoint. Each snapshot
gets three temperature-zero repeats per provider. We report both the paper's
primary first-tool-call action and the first actual control call after ignoring
read_sensors. This is a descriptive provider audit, not a replacement for
run5/run6.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POC = ROOT / "poc"
OUT = POC / "output"
sys.path.insert(0, str(POC))

import llm_client
from cross_llm_experiment import extract_action
from llm_consistency_experiment import SYNTHETIC_SYSTEM_PROMPT

BACKENDS = [
    "deepseek-v4-flash",
    "dashscope-deepseek-v4.1-flash-1214",
]
REPEATS = 3
PER_DATASET = 6
DATASETS = [
    "run5_seed42_seed42",
    "run5_seed123_seed42",
    "run5_seed999_seed42",
    "run5_seed777_seed42",
    "run5_strands_seed42",
    "run5_uci_seed42",
    "run5_sml2010_seed42",
    "run5_steel_seed42",
    "run5_airquality_seed42",
]


def load_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def extract_control_action(tool_calls):
    """Return the first controlling tool call, ignoring read_sensors."""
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


def select_snapshots(run_dir, count):
    traces = load_jsonl(OUT / run_dir / "traces.jsonl")
    cloud = [
        trace
        for trace in traces
        if trace.get("execution", {}).get("mode") == "cloud"
    ]
    if not cloud:
        return []
    positions = sorted(
        {
            round(i * (len(cloud) - 1) / max(1, count - 1))
            for i in range(min(count, len(cloud)))
        }
    )
    return [
        {
            "source": run_dir,
            "snapshot_index": int(position),
            "sensors": cloud[position].get("sensors", {}),
        }
        for position in positions
    ]


def query_once(backend, sensors):
    user_prompt = (
        "Current sensor readings:\n"
        + json.dumps(sensors, ensure_ascii=False, sort_keys=True)
        + "\n\nDecide what action to take."
    )
    response = llm_client.call_llm_with_backend(
        [
            {"role": "system", "content": SYNTHETIC_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        tools=llm_client.build_tools(),
        backend=backend,
        temperature=0.0,
        max_tokens=1024,
    )
    tool_calls = response.get("tool_calls") or []
    primary = extract_action(tool_calls)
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


def majority_action(responses, field):
    votes = [
        tuple(response[field]) if response[field] else None
        for response in responses
    ]
    counts = Counter(votes)
    if not counts:
        return None
    top_count = max(counts.values())
    leaders = [vote for vote, count in counts.items() if count == top_count]
    return leaders[0] if len(leaders) == 1 else None


def compare_majorities(actions, official, dashscope, device_only=False):
    left = actions[official]
    right = actions[dashscope]
    if device_only:
        return (left is None) == (right is None) and (
            left is None or left[0] == right[0]
        )
    return left == right


def audit_snapshot(item):
    results = {backend: [] for backend in BACKENDS}
    for backend in BACKENDS:
        for _ in range(REPEATS):
            results[backend].append(query_once(backend, item["sensors"]))

    official, dashscope = BACKENDS
    primary = {
        backend: majority_action(results[backend], "primary_action")
        for backend in BACKENDS
    }
    control = {
        backend: majority_action(results[backend], "control_action")
        for backend in BACKENDS
    }
    error_count = sum(
        1
        for backend in BACKENDS
        for response in results[backend]
        if response.get("error")
        or str(response.get("finish_reason") or "").startswith("error")
    )
    return {
        **item,
        "responses": results,
        "majority_primary_actions": {
            backend: list(primary[backend]) if primary[backend] else None
            for backend in BACKENDS
        },
        "majority_control_actions": {
            backend: list(control[backend]) if control[backend] else None
            for backend in BACKENDS
        },
        "primary_exact_action_agreement": compare_majorities(
            primary, official, dashscope
        ),
        "primary_device_action_agreement": compare_majorities(
            primary, official, dashscope, device_only=True
        ),
        "control_exact_action_agreement": compare_majorities(
            control, official, dashscope
        ),
        "control_device_action_agreement": compare_majorities(
            control, official, dashscope, device_only=True
        ),
        "error_count": error_count,
    }


def pct(numerator, denominator):
    return round(numerator / max(1, denominator) * 100, 1)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)

    snapshots = []
    for run_dir in DATASETS:
        selected = select_snapshots(run_dir, PER_DATASET)
        if len(selected) != PER_DATASET:
            raise RuntimeError(
                f"Expected {PER_DATASET} snapshots from {run_dir}, "
                f"got {len(selected)}"
            )
        snapshots.extend(selected)

    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(audit_snapshot, item) for item in snapshots]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            row = future.result()
            rows.append(row)
            print(
                f"[{index}/{len(snapshots)}] {row['source']} "
                f"primary={row['primary_exact_action_agreement']} "
                f"control={row['control_exact_action_agreement']} "
                f"errors={row['error_count']}"
            )

    rows.sort(key=lambda row: (row["source"], row["snapshot_index"]))
    n = len(rows)
    metrics = {
        "primary_exact_action_agreement": "primary_exact_action_agreement",
        "primary_device_action_agreement": "primary_device_action_agreement",
        "control_exact_action_agreement": "control_exact_action_agreement",
        "control_device_action_agreement": "control_device_action_agreement",
    }
    agreement_counts = {
        name: sum(bool(row[field]) for row in rows)
        for name, field in metrics.items()
    }
    observed_models = {
        backend: sorted(
            {
                response["model"]
                for row in rows
                for response in row["responses"][backend]
                if response.get("model")
            }
        )
        for backend in BACKENDS
    }
    latencies = {
        backend: [
            response["latency_ms"]
            for row in rows
            for response in row["responses"][backend]
            if isinstance(response.get("latency_ms"), (int, float))
        ]
        for backend in BACKENDS
    }
    payload = {
        "protocol": {
            "purpose": "controlled serving-provider consistency audit",
            "datasets": DATASETS,
            "snapshots_per_dataset": PER_DATASET,
            "n_snapshots": n,
            "repeats_per_provider": REPEATS,
            "temperature": 0.0,
            "backends": BACKENDS,
            "prompt_source": "llm_consistency_experiment.SYNTHETIC_SYSTEM_PROMPT",
            "tools_source": "llm_client.build_tools",
            "primary_action_definition": "paper protocol: first tool call, device+command",
            "control_action_definition": "first controlling tool call after ignoring read_sensors",
            "majority_rule": "unique plurality across three repeats; ties -> no action",
        },
        "summary": {
            "n_snapshots": n,
            "total_requests": n * REPEATS * len(BACKENDS),
            "agreement": {
                name: {
                    "n": count,
                    "pct": pct(count, n),
                }
                for name, count in agreement_counts.items()
            },
            "observed_models": observed_models,
            "error_count": sum(row["error_count"] for row in rows),
            "latency_ms": {
                backend: {
                    "n": len(values),
                    "mean": round(statistics.mean(values), 1) if values else None,
                    "median": round(statistics.median(values), 1) if values else None,
                }
                for backend, values in latencies.items()
            },
        },
        "rows": rows,
    }
    output_path = OUT / "provider_parity_audit.json"
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(payload["summary"], indent=2, ensure_ascii=False))
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())