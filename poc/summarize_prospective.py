#!/usr/bin/env python3
"""Audit runtime/call provenance for one completed prospective cohort."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POC = ROOT / "poc"
OUT = POC / "output"
sys.path.insert(0, str(POC))

from run_5x import BACKEND_METADATA, build_tasks, validate_block


def parse_seeds(value):
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def load_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def response_error(response):
    if not isinstance(response, dict):
        return True
    if response.get("error"):
        return True
    if str(response.get("finish_reason") or "").startswith("error"):
        return True
    if response.get("model") == "mock":
        return True
    return response.get("reasoning") is None and not response.get("tool_calls")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--run-version", required=True)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--backend", required=True)
    args = parser.parse_args(argv)

    tasks = build_tasks(
        seeds=parse_seeds(args.seeds),
        run_tag=args.run_tag,
    )
    per_block = []
    total_traces = total_local = total_cloud = 0
    latencies = []
    retry_counts = Counter()
    model_counts = Counter()
    error_count = 0

    for task in tasks:
        ok, detail = validate_block(task)
        if not ok:
            raise RuntimeError(f"incomplete block {task['label']}: {detail}")
        traces = load_jsonl(task["out"] / "traces.jsonl")
        local = [trace for trace in traces if trace.get("execution", {}).get("mode") == "local"]
        cloud = [trace for trace in traces if trace.get("execution", {}).get("mode") == "cloud"]
        block_latencies = []
        block_errors = 0
        block_retries = 0
        for trace in cloud:
            response = trace.get("llm_response") or {}
            if response_error(response):
                block_errors += 1
            latency = response.get("latency_ms")
            if isinstance(latency, (int, float)):
                block_latencies.append(float(latency))
                latencies.append(float(latency))
            retries = int(response.get("retry_count", 0) or 0)
            block_retries += retries
            retry_counts[str(retries)] += 1
            model_counts[str(response.get("model"))] += 1
        total_traces += len(traces)
        total_local += len(local)
        total_cloud += len(cloud)
        error_count += block_errors
        per_block.append(
            {
                "task": task["label"],
                "dataset_key": task["key"],
                "run_seed": task["run_seed"],
                "traces": len(traces),
                "local": len(local),
                "cloud": len(cloud),
                "full_horizon_ar_pct": round(len(local) / max(1, len(traces)) * 100, 1),
                "cloud_latency_ms": {
                    "n": len(block_latencies),
                    "mean": round(statistics.mean(block_latencies), 1) if block_latencies else None,
                    "median": round(statistics.median(block_latencies), 1) if block_latencies else None,
                },
                "retry_count": block_retries,
                "error_count": block_errors,
            }
        )

    backend_meta = BACKEND_METADATA.get(args.backend, {})
    payload = {
        "protocol": {
            "run_tag": args.run_tag,
            "run_version": args.run_version,
            "seeds": parse_seeds(args.seeds),
            "backend": args.backend,
            "provider": backend_meta.get("provider"),
            "requested_model": backend_meta.get("requested_model", args.backend),
            "blocks": len(tasks),
            "days_per_block": 30,
        },
        "summary": {
            "traces": total_traces,
            "local": total_local,
            "cloud": total_cloud,
            "errors": error_count,
            "observed_models": dict(model_counts),
            "retry_distribution": dict(sorted(retry_counts.items(), key=lambda item: int(item[0]))),
            "cloud_latency_ms": {
                "n": len(latencies),
                "mean": round(statistics.mean(latencies), 1) if latencies else None,
                "median": round(statistics.median(latencies), 1) if latencies else None,
            },
        },
        "blocks": per_block,
    }
    output_path = OUT / f"prospective_{args.run_tag}_runtime_summary.json"
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(payload["summary"], indent=2, ensure_ascii=False))
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())