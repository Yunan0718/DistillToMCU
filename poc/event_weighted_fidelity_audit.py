#!/usr/bin/env python3
"""Event-weighted teacher-fidelity audit for run5 local executions.

Every locally executed snapshot in the nine-dataset seed-42 primary cohort is
audited in the held-out days 22--30 window.  Each unique local event is
replayed to a fresh DashScope DeepSeek-V4.1-Flash 1214 teacher three times at
temperature 0; the event counts toward confirmation only when the local action
matches the majority teacher action.  Existing stratified-audit rows are reused
as cache entries and only missing events are queried.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import sys
import threading
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POC = ROOT / "poc"
OUT = POC / "output"
sys.path.insert(0, str(POC))

os.environ.setdefault("LLM_MAX_RETRIES", "6")
os.environ.setdefault("LLM_RETRY_BASE_SECONDS", "0.5")

from confidence_audit import (  # noqa: E402
    BACKEND,
    DATASETS,
    extract_control_action,
    extract_primary_action,
    majority,
    normalize_action,
    query_teacher,
)
from llm_consistency_experiment import (  # noqa: E402
    AIRQUALITY_SYSTEM_PROMPT,
    SML2010_SYSTEM_PROMPT,
    STEEL_SYSTEM_PROMPT,
    STRANDS_SYSTEM_PROMPT,
    SYNTHETIC_SYSTEM_PROMPT,
    UCI_SYSTEM_PROMPT,
)

REPEATS = 3
EVAL_FIRST_DAY = 22
PROMPTS = {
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


def _load_jsonl(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _day_labels(run_dir, n_traces):
    metrics = _load_jsonl(OUT / run_dir / "metrics.jsonl")
    bounds = [
        int(row.get("total", row.get("total_interactions", 0)))
        for row in metrics
        if int(row.get("total", row.get("total_interactions", 0))) > 0
    ]
    labels = []
    for index in range(n_traces):
        day = next((day for day, end in enumerate(bounds, 1) if index < end), None)
        if day is None:
            raise ValueError(f"Could not map trace {index} to a day in {run_dir}")
        labels.append(day)
    return labels


def _local_action(trace):
    tool_calls = (trace.get("llm_response") or {}).get("tool_calls") or []
    action = extract_primary_action(tool_calls)
    return list(action) if action else None


def _event_key(source, trace_index):
    return f"{source}::{trace_index}"


def _seed_cache_from_stratified_audit(cache):
    path = OUT / "confidence_audit_run5.json"
    if not path.exists():
        return 0
    payload = json.loads(path.read_text(encoding="utf-8"))
    added = 0
    for row in payload.get("rows", []):
        source = row.get("source")
        index = row.get("trace_index")
        if source not in PROMPTS or index is None:
            continue
        key = _event_key(source, index)
        if key in cache or int(row.get("error_count", 0)) > 0:
            continue
        cache[key] = {
            "source": source,
            "trace_index": index,
            "rule_id": row.get("rule_id"),
            "responses": row.get("responses", []),
            "primary_repeat_actions": row.get("primary_repeat_actions", []),
            "control_repeat_actions": row.get("control_repeat_actions", []),
            "reused_from": "confidence_audit_run5.json",
            "error_count": row.get("error_count", 0),
        }
        added += 1
    return added


def _load_cache(path):
    cache = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row.get("error_count", 0)) == 0 and len(row.get("primary_repeat_actions", [])) == REPEATS:
                cache[_event_key(row["source"], row["trace_index"])] = row
    return cache


def _query_event(item):
    source, trace_index, trace, rule_id = item
    prompt = PROMPTS[source]
    responses = [
        query_teacher(
            prompt,
            trace.get("user_input", "") or "",
            trace.get("sensors", {}),
        )
        for _ in range(REPEATS)
    ]
    return {
        "source": source,
        "trace_index": trace_index,
        "rule_id": rule_id,
        "responses": responses,
        "primary_repeat_actions": [
            row.get("primary_action") for row in responses
        ],
        "control_repeat_actions": [
            row.get("control_action") for row in responses
        ],
        "reused_from": "fresh_event_query",
        "error_count": sum(
            1
            for row in responses
            if row.get("error")
            or str(row.get("finish_reason") or "").startswith("error")
        ),
    }


def _wilson95(successes, total):
    if total == 0:
        return [None, None]
    z = 1.959963984540054
    p = successes / total
    den = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / den
    half = z * ((p * (1.0 - p) / total + z * z / (4.0 * total * total)) ** 0.5) / den
    return [round(max(0.0, center - half) * 100, 1), round(min(1.0, center + half) * 100, 1)]


def _bootstrap_cis(rows, rng, draws=5000):
    # Event bootstrap, treating each audited event as the sampling unit.
    values = [int(row["primary_confirmed"]) for row in rows]
    n = len(values)
    estimates = sorted(
        sum(values[rng.randrange(n)] for _ in range(n)) / max(1, n) * 100
        for _ in range(draws)
    )
    event_ci = [round(estimates[int(0.025 * (draws - 1))], 1),
                round(estimates[int(0.975 * (draws - 1))], 1)]

    # Cluster bootstrap by (dataset, rule) to respect repeated executions.
    clusters = defaultdict(list)
    for row in rows:
        clusters[(row["source"], row["rule_id"])].append(row)
    cluster_list = list(clusters.values())
    cluster_estimates = []
    for _ in range(draws):
        selected = [rng.randrange(len(cluster_list)) for _ in cluster_list]
        numerator = sum(
            row["primary_confirmed"]
            for index in selected
            for row in cluster_list[index]
        )
        denominator = sum(len(cluster_list[index]) for index in selected)
        cluster_estimates.append(numerator / max(1, denominator) * 100)
    cluster_estimates.sort()
    cluster_ci = [round(cluster_estimates[int(0.025 * (draws - 1))], 1),
                  round(cluster_estimates[int(0.975 * (draws - 1))], 1)]
    return event_ci, cluster_ci


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-tag", default="run5_seed42")
    args = parser.parse_args(argv)

    cache_path = OUT / "event_weighted_fidelity_cache.jsonl"
    cache = _load_cache(cache_path)
    reused = _seed_cache_from_stratified_audit(cache)

    events = []
    for source in DATASETS:
        traces = _load_jsonl(OUT / source / "traces.jsonl")
        days = _day_labels(source, len(traces))
        for trace_index, (trace, day) in enumerate(zip(traces, days)):
            execution = trace.get("execution") or {}
            if day < EVAL_FIRST_DAY or execution.get("mode") != "local":
                continue
            events.append(
                {
                    "source": source,
                    "trace_index": trace_index,
                    "rule_id": execution.get("rule_id"),
                    "day": day,
                    "trace": trace,
                }
            )

    missing = []
    for event in events:
        key = _event_key(event["source"], event["trace_index"])
        if key not in cache:
            missing.append(
                (
                    event["source"],
                    event["trace_index"],
                    event["trace"],
                    event["rule_id"],
                )
            )

    print(
        f"local_eval_events={len(events)} cached={len(events) - len(missing)} "
        f"missing={len(missing)} teacher_calls_needed={len(missing) * REPEATS} "
        f"seed_reused={reused}",
        flush=True,
    )
    if args.dry_run:
        return 0

    cache_lock = threading.Lock()
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    def persist(row):
        if int(row.get("error_count", 0)) > 0:
            error_path = OUT / "event_weighted_fidelity_errors.jsonl"
            with cache_lock:
                with error_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            return False
        with cache_lock:
            with cache_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            cache[_event_key(row["source"], row["trace_index"])] = row
        return True

    failed = 0
    if missing:
        completed = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_query_event, item): item for item in missing}
            for future in concurrent.futures.as_completed(futures):
                row = future.result()
                if not persist(row):
                    failed += 1
                completed += 1
                if completed % 25 == 0 or completed == len(missing):
                    print(f"completed={completed}/{len(missing)} failed={failed}", flush=True)
    if failed:
        raise RuntimeError(
            f"{failed} events still failed after retries; rerun to resume from the successful cache"
        )

    rows = []
    for event in sorted(
        events,
        key=lambda item: (
            item["source"],
            item["day"],
            item["trace_index"],
        ),
    ):
        cached = cache[_event_key(event["source"], event["trace_index"])]
        primary_votes = [
            tuple(vote) if vote else None
            for vote in cached.get("primary_repeat_actions", [])
        ]
        control_votes = [
            tuple(vote) if vote else None
            for vote in cached.get("control_repeat_actions", [])
        ]
        primary_majority = majority(primary_votes)
        control_majority = majority(control_votes)
        local_action = tuple(_local_action(event["trace"])) if _local_action(event["trace"]) else None
        local_normalized = normalize_action(local_action)
        rows.append(
            {
                "source": event["source"],
                "day": event["day"],
                "trace_index": event["trace_index"],
                "rule_id": event["rule_id"],
                "weight": 1,
                "local_action": list(local_normalized) if local_normalized else None,
                "primary_teacher_majority": (
                    list(primary_majority) if primary_majority else None
                ),
                "control_teacher_majority": (
                    list(control_majority) if control_majority else None
                ),
                "primary_confirmed": (
                    local_normalized is not None
                    and local_normalized == primary_majority
                ),
                "control_confirmed": (
                    local_normalized is not None
                    and local_normalized == control_majority
                ),
                "teacher_self_consistent": len(set(primary_votes)) <= 1,
                "fresh_query_errors": int(cached.get("error_count", 0)),
                "reused_from": cached.get("reused_from"),
                "primary_votes": [
                    list(vote) if vote else None for vote in primary_votes
                ],
            }
        )

    n = len(rows)
    confirmed = sum(row["primary_confirmed"] for row in rows)
    control_confirmed = sum(row["control_confirmed"] for row in rows)
    self_consistent = sum(row["teacher_self_consistent"] for row in rows)
    error_count = sum(row["fresh_query_errors"] for row in rows)

    import random

    event_ci, cluster_ci = _bootstrap_cis(rows, random.Random(42))

    per_dataset = {}
    by_dataset = defaultdict(list)
    for row in rows:
        by_dataset[row["source"]].append(row)
    for source, subset in sorted(by_dataset.items()):
        ok = sum(row["primary_confirmed"] for row in subset)
        per_dataset[source] = {
            "n_events": len(subset),
            "n_confirmed": ok,
            "precision_pct": round(ok / max(1, len(subset)) * 100, 1),
            "wilson95_pct": _wilson95(ok, len(subset)),
            "teacher_self_consistent_pct": round(
                sum(row["teacher_self_consistent"] for row in subset)
                / max(1, len(subset)) * 100,
                1,
            ),
        }

    per_rule = {}
    by_rule = defaultdict(list)
    for row in rows:
        by_rule[f"{row['source']}::{row['rule_id']}"].append(row)
    for key, subset in sorted(by_rule.items()):
        ok = sum(row["primary_confirmed"] for row in subset)
        per_rule[key] = {
            "n_events": len(subset),
            "n_confirmed": ok,
            "precision_pct": round(ok / max(1, len(subset)) * 100, 1),
        }

    majority_distribution = Counter(
        tuple(row["primary_teacher_majority"])
        if row["primary_teacher_majority"]
        else None
        for row in rows
    )
    payload = {
        "protocol": {
            "purpose": "event-weighted fresh-teacher fidelity audit",
            "cohort": args.output_tag,
            "datasets": list(DATASETS),
            "evaluation_window": f"days {EVAL_FIRST_DAY}-30",
            "backend": BACKEND,
            "repeats_per_event": REPEATS,
            "temperature": 0.0,
            "majority_rule": "top action needs >=2 of 3 votes; ties -> no action",
            "event_population": "every local execution in the nine-dataset seed-42 primary cohort",
            "metric": "local action equals fresh teacher majority; no-action is a valid teacher vote",
            "scope_caveat": (
                "This estimates fidelity to a stochastic cloud teacher, not "
                "independent control correctness."
            ),
            "cache_reused_from_stratified_audit": reused,
            "fresh_teacher_calls_this_run": len(missing) * REPEATS,
            "logical_teacher_calls_total": n * REPEATS,
        },
        "summary": {
            "n_events": n,
            "n_unique_events": n,
            "n_rules": len(per_rule),
            "n_datasets": len(per_dataset),
            "primary_confirmed_n": confirmed,
            "primary_precision_pct": round(confirmed / max(1, n) * 100, 1),
            "primary_wilson95_pct": _wilson95(confirmed, n),
            "primary_event_bootstrap95_pct": event_ci,
            "primary_cluster_bootstrap95_pct": cluster_ci,
            "control_confirmed_n": control_confirmed,
            "control_precision_pct": round(control_confirmed / max(1, n) * 100, 1),
            "teacher_self_consistent_n": self_consistent,
            "teacher_self_consistent_pct": round(self_consistent / max(1, n) * 100, 1),
            "fresh_query_error_count": error_count,
            "primary_teacher_majority_distribution": {
                ("None" if key is None else ".".join(key)): value
                for key, value in majority_distribution.most_common()
            },
        },
        "per_dataset": per_dataset,
        "per_rule": per_rule,
        "rows": rows,
    }
    output_path = OUT / f"event_weighted_fidelity_audit_{args.output_tag}.json"
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2, ensure_ascii=False))
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())