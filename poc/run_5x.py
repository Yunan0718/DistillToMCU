#!/usr/bin/env python3
"""Prospective 30-day runner for DistillToMCU replication cohorts.

Defaults preserve the historical run5 layout and seeds. New cohorts use an
explicit `--run-tag` and pre-specified seeds so they never overwrite prior
results.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POC = ROOT / "poc"
OUT = POC / "output"
PYTHON = sys.executable

# dataset key -> (experiment script, output-name prefix, fixed real trace total)
DATASETS = {
    "seed42": ("experiment.py", "seed42", None),
    "seed123": ("experiment.py", "seed123", None),
    "seed999": ("experiment.py", "seed999", None),
    "seed777": ("experiment.py", "seed777", None),
    "strands": ("experiment_strands.py", "strands", 1440),
    "uci_v3": ("experiment_uci.py", "uci", 600),
    "sml2010": ("experiment_sml2010.py", "sml2010", 600),
    "steel": ("experiment_steel.py", "steel", 600),
    "airquality": ("experiment_airquality.py", "airquality", 600),
}
DEFAULT_SEEDS = [42, 123, 999, 777]
DEFAULT_RUN_TAG = "run5"
DEFAULT_RUN_VERSION = "run5_prospective_repaired"

BACKEND_METADATA = {
    "deepseek-v4-flash": {
        "provider": "DeepSeek",
        "endpoint": "https://api.deepseek.com",
        "requested_model": "deepseek-v4-flash",
    },
    "dashscope-deepseek-v4.1-flash-1214": {
        "provider": "Alibaba Model Studio / DashScope",
        "endpoint": "https://dashscope.aliyuncs.com/compatible-mode",
        "requested_model": "deepseek-v4.1-flash-1214",
    },
}

ACTIVE = {}
ACTIVE_LOCK = threading.Lock()


def build_tasks(dataset_keys=None, seeds=None, run_tag=DEFAULT_RUN_TAG):
    """Build task descriptors without writing anything."""
    tasks = []
    selected_datasets = dataset_keys or list(DATASETS)
    selected_seeds = seeds or DEFAULT_SEEDS
    for key in selected_datasets:
        if key not in DATASETS:
            raise ValueError(f"Unknown dataset key: {key}")
        script, output_prefix, expected_real_total = DATASETS[key]
        dataset_seed = int(key[4:]) if key.startswith("seed") else None
        for run_seed in selected_seeds:
            tasks.append(
                {
                    "key": key,
                    "script": POC / script,
                    "out": OUT / f"{run_tag}_{output_prefix}_seed{run_seed}",
                    "dataset_seed": dataset_seed,
                    "run_seed": run_seed,
                    "expected_real_total": expected_real_total,
                    "label": f"{key}_seed{run_seed}",
                    "run_tag": run_tag,
                }
            )
    return tasks


def read_jsonl(path):
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                return []
    return rows


def _cloud_response_is_error(response):
    if not isinstance(response, dict):
        return True
    if response.get("error"):
        return True
    finish_reason = str(response.get("finish_reason") or "")
    if finish_reason.startswith("error"):
        return True
    if response.get("model") == "mock":
        return True
    # A legitimate no-action response may carry an empty-string reasoning
    # field with no tool calls. Only a missing reasoning field is malformed.
    return response.get("reasoning") is None and not response.get("tool_calls")


def validate_block(task):
    out_dir = task["out"]
    metrics = read_jsonl(out_dir / "metrics.jsonl")
    if len(metrics) != 30:
        return False, f"metrics_rows={len(metrics)}"

    traces = read_jsonl(out_dir / "traces.jsonl")
    final_total = metrics[-1].get("total", metrics[-1].get("total_interactions"))
    if not traces or len(traces) != final_total:
        return False, f"trace_count={len(traces)} final_total={final_total}"

    expected = task.get("expected_real_total")
    if expected is not None and len(traces) != expected:
        return False, f"expected_total={expected} got={len(traces)}"
    if not (out_dir / "rules_snapshot.json").exists():
        return False, "rules_snapshot_missing"

    errors = 0
    for trace in traces:
        if trace.get("execution", {}).get("mode") != "cloud":
            continue
        if _cloud_response_is_error(trace.get("llm_response") or {}):
            errors += 1
    if errors:
        return False, f"error_like_cloud={errors}"
    return True, f"ok_traces={len(traces)}"


def safe_remove_block(out_dir, run_tag):
    resolved = out_dir.resolve()
    base = OUT.resolve()
    if base not in resolved.parents or not resolved.name.startswith(f"{run_tag}_"):
        raise RuntimeError(f"Refusing to remove unexpected path: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def _observed_models(out_dir):
    models = set()
    for trace in read_jsonl(out_dir / "traces.jsonl"):
        if trace.get("execution", {}).get("mode") != "cloud":
            continue
        model = (trace.get("llm_response") or {}).get("model")
        if model:
            models.add(str(model))
    return sorted(models)


def write_metadata(task, status):
    out_dir = task["out"]
    out_dir.mkdir(parents=True, exist_ok=True)
    backend_info = BACKEND_METADATA.get(task["backend"], {})
    metadata = {
        "run_tag": task["run_tag"],
        "run_version": task["run_version"],
        "dataset_key": task["key"],
        "output_dir": out_dir.name,
        "dataset_seed": task["dataset_seed"],
        "run_seed": task["run_seed"],
        "days": 30,
        "backend": task["backend"],
        "provider": backend_info.get("provider"),
        "endpoint": backend_info.get("endpoint"),
        "requested_model": backend_info.get("requested_model", task["backend"]),
        "observed_models": _observed_models(out_dir),
        "status": status,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "prospective_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def trace_line_count(path):
    if not path.exists():
        return 0
    count = 0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if line.strip():
                    count += 1
    except OSError:
        return count
    return count


def run_one(task, attempts, log_dir):
    ok, detail = validate_block(task)
    if ok:
        write_metadata(task, "complete_validated_block")
        return {
            "task": task["label"],
            "status": "SKIP",
            "detail": detail,
            "seconds": 0.0,
            "attempts": 0,
        }

    cmd = [
        PYTHON,
        str(task["script"]),
        "--seed",
        str(task["run_seed"]),
        "--days",
        "30",
        "--output-dir",
        str(task["out"]),
        "--backend",
        task["backend"],
    ]
    if task["dataset_seed"] is not None:
        cmd += ["--real", "--dataset-seed", str(task["dataset_seed"])]

    last = "not_started"
    for attempt in range(1, attempts + 1):
        if attempt > 1:
            safe_remove_block(task["out"], task["run_tag"])
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{task['label']}.attempt{attempt}.log"
        write_metadata(task, f"running_attempt_{attempt}")
        started = time.time()
        with ACTIVE_LOCK:
            ACTIVE[task["label"]] = {
                "out": task["out"],
                "attempt": attempt,
                "started": started,
            }
        try:
            with log_path.open("w", encoding="utf-8") as log:
                proc = subprocess.run(
                    cmd, cwd=POC, stdout=log, stderr=subprocess.STDOUT
                )
            elapsed = time.time() - started
            ok, detail = validate_block(task)
            if proc.returncode == 0 and ok:
                write_metadata(task, f"complete_attempt_{attempt}")
                return {
                    "task": task["label"],
                    "status": "OK",
                    "detail": detail,
                    "seconds": round(elapsed, 1),
                    "attempts": attempt,
                    "log": str(log_path),
                }
            last = f"exit={proc.returncode} validation={detail}"
        finally:
            with ACTIVE_LOCK:
                ACTIVE.pop(task["label"], None)
        time.sleep(min(10.0, 2.0 * attempt))
    write_metadata(task, f"failed:{last}")
    return {
        "task": task["label"],
        "status": "FAIL",
        "detail": last,
        "seconds": 0.0,
        "attempts": attempts,
    }


def parse_list(value):
    return [item.strip() for item in value.split(",") if item.strip()] if value else None


def main():
    parser = argparse.ArgumentParser(
        description="Run prospective DistillToMCU experiment cohorts"
    )
    parser.add_argument("--datasets", default=None)
    parser.add_argument("--seeds", default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument("--backend", default="deepseek-v4-flash")
    parser.add_argument("--run-tag", default=DEFAULT_RUN_TAG)
    parser.add_argument("--run-version", default=DEFAULT_RUN_VERSION)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    seed_list = [int(x) for x in parse_list(args.seeds)] if args.seeds else None
    tasks = build_tasks(parse_list(args.datasets), seed_list, args.run_tag)
    for task in tasks:
        task["backend"] = args.backend
        task["run_version"] = args.run_version

    if args.list:
        for task in tasks:
            ok, detail = validate_block(task)
            state = "COMPLETE" if ok else "MISSING"
            print(f"{task['label']:<22} {state:<8} {detail}")
        return 0

    cohort = args.run_tag[3:] if args.run_tag.startswith("run") else args.run_tag
    log_dir = OUT / f"rerun_logs_{cohort}x"
    print(
        f"{args.run_tag} tasks={len(tasks)} seeds={seed_list or DEFAULT_SEEDS} "
        f"workers={args.workers} attempts={args.attempts} backend={args.backend}",
        flush=True,
    )
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(run_one, task, args.attempts, log_dir): task
            for task in tasks
        }
        pending = set(futures)
        last_report = 0.0
        while pending:
            done, pending = concurrent.futures.wait(
                pending,
                timeout=5.0,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for future in done:
                task = futures[future]
                try:
                    result = future.result()
                except Exception as exc:
                    result = {
                        "task": task["label"],
                        "status": "FAIL",
                        "detail": repr(exc),
                        "seconds": 0.0,
                        "attempts": args.attempts,
                    }
                results.append(result)
                print(
                    f"[{len(results)}/{len(tasks)}] {result['task']} "
                    f"{result['status']} {result['detail']} "
                    f"({result.get('seconds', 0):.0f}s)",
                    flush=True,
                )
            now = time.time()
            if pending and now - last_report >= 30.0:
                last_report = now
                with ACTIVE_LOCK:
                    active = list(ACTIVE.items())
                bits = []
                for label, info in active:
                    count = trace_line_count(info["out"] / "traces.jsonl")
                    minutes = (now - info["started"]) / 60.0
                    bits.append(
                        f"{label}:t{info['attempt']} {count}tr {minutes:.1f}m"
                    )
                print(
                    f"active {len(bits)}/{len(pending)} | " + " | ".join(bits),
                    flush=True,
                )

    log_dir.mkdir(parents=True, exist_ok=True)
    summary_path = log_dir / f"{args.run_tag}_summary.json"
    summary_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    failed = [result for result in results if result["status"] == "FAIL"]
    print(
        f"OK={len(results) - len(failed)} FAIL={len(failed)} "
        f"summary={summary_path}",
        flush=True,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())