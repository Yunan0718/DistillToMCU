#!/usr/bin/env python3
"""Controlled drift-recovery simulation for the lifecycle mechanism.

A single sensor state that matches a real UCI warm-up rule is held fixed while
the teacher's preferred action changes after a stable phase.  This is a
controlled mechanism test, not an empirical claim about the recorded UCI stream:
frozen permanent rules cannot react, whereas lifecycle updates accept the
correction, degrade the stale rule, invoke cloud fallback, and allow a freshly
distilled rule to take over after the drift period.
"""
from __future__ import annotations

import copy
import json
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


def _make_cloud_trace(template, action):
    trace = copy.deepcopy(template)
    trace["execution"] = {"mode": "cloud", "rule_id": None, "result": "success"}
    if action is None:
        calls = []
    else:
        device, command = action
        arguments = {"command": command}
        if device == "fan" and command == "set":
            arguments["speed"] = 2
        calls = [
            {
                "function": {
                    "name": f"{device}_control",
                    "arguments": json.dumps(arguments),
                }
            }
        ]
    trace["llm_response"] = {"tool_calls": calls}
    return trace


def _local_action(engine, sensors):
    matches = engine.match(sensors)
    best = engine.resolve_conflict(matches) if matches else None
    if best is None:
        return None, None
    return (best.action.get("device"), best.action.get("command")), best


def _run_arm(warm_traces, base_trace, action_before, action_after,
             stable_events, drift_events, recovery_events, enforce_lifecycle):
    engine = RuleEngine(enforce_lifecycle=enforce_lifecycle)
    Distiller(engine, llm_client=None).distill(warm_traces)
    rules_after_warm = len(engine.rules)

    def choose():
        return _local_action(engine, base_trace["sensors"])

    def record_cloud(target_action, bank):
        bank.append(_make_cloud_trace(base_trace, target_action))

    def measure(expected, n, bank=None, update_feedback=False):
        correct = local = fallback = 0
        first_wrong_rule = None
        for _ in range(n):
            action, rule = choose()
            if action is None:
                fallback += 1
                if bank is not None:
                    record_cloud(expected, bank)
                continue
            local += 1
            if action == expected:
                correct += 1
                if update_feedback and enforce_lifecycle:
                    engine.update_on_execution(rule.id, "accepted")
            elif enforce_lifecycle and rule is not None:
                if first_wrong_rule is None:
                    first_wrong_rule = rule.id
                engine.update_on_execution(rule.id, "corrected")
                if bank is not None:
                    record_cloud(expected, bank)
        return {
            "events": n,
            "local_events": local,
            "correct_local": correct,
            "cloud_fallbacks": fallback,
            "local_coverage_pct": round(local / max(1, n) * 100, 1),
            "precision_pct": round(correct / max(1, local) * 100, 1) if local else None,
            "false_local_rate_pct": round((local - correct) / max(1, n) * 100, 1),
            "first_corrected_rule": first_wrong_rule,
        }

    stable = measure(action_before, stable_events, bank=None, update_feedback=True)
    drift_trace_bank = []
    drift = measure(action_after, drift_events, bank=drift_trace_bank,
                    update_feedback=False)
    redistilled_rules = 0
    if enforce_lifecycle:
        before = rules_after_warm
        Distiller(engine, llm_client=None).distill(warm_traces + drift_trace_bank)
        redistilled_rules = len(engine.rules) - before
    recovery = measure(action_after, recovery_events, bank=None,
                       update_feedback=False)
    return {
        "enforce_lifecycle": enforce_lifecycle,
        "rules_after_warm": rules_after_warm,
        "rules_after_redistill": len(engine.rules),
        "redistilled_rule_gain": redistilled_rules,
        "stable": stable,
        "drift": drift,
        "recovery": recovery,
        "final_rule_states": {
            rule.id: {
                "state": rule.state,
                "action": rule.action,
                "confidence": round(rule.confidence, 4),
                "evidence_count": rule.evidence_count,
            }
            for rule in engine.rules.values()
        },
    }


def main():
    traces = load_traces("run5_uci_seed42")
    day_labels = trace_day_labels(len(traces), load_day_bounds("run5_uci_seed42"))
    warm = [trace for trace, day in zip(traces, day_labels) if day <= 21]

    warm_engine = RuleEngine()
    Distiller(warm_engine, llm_client=None).distill(warm)
    base_trace = None
    rule_action_before = None
    for trace in warm:
        matches = warm_engine.match(trace.get("sensors", {}))
        best = warm_engine.resolve_conflict(matches) if matches else None
        if best is None or len(matches) != 1:
            continue
        action = (best.action.get("device"), best.action.get("command"))
        if action == ("fan", "set"):
            base_trace = trace
            rule_action_before = action
            break
    if base_trace is None:
        raise RuntimeError("No UCI warm-up state matches the controlled fan.set rule.")

    # The drift changes only the teacher policy on the held sensor state.
    action_after = ("curtain", "set")
    arms = {
        "permanent_rules": _run_arm(
            warm, base_trace, rule_action_before, action_after,
            stable_events=20, drift_events=30, recovery_events=20,
            enforce_lifecycle=False,
        ),
        "lifecycle_redistill": _run_arm(
            warm, base_trace, rule_action_before, action_after,
            stable_events=20, drift_events=30, recovery_events=20,
            enforce_lifecycle=True,
        ),
    }
    payload = {
        "protocol": {
            "trace_source": "run5_uci_seed42 days 1-21",
            "controlled_variable": "teacher preference on one held UCI sensor state",
            "action_before": list(rule_action_before),
            "action_after": list(action_after),
            "phase_lengths": {"stable": 20, "drift": 30, "recovery": 20},
            "scope": (
                "controlled mechanism simulation; not an estimate of empirical "
                "online precision and not additional field evidence"
            ),
            "no_api_calls": True,
            "held_sensor_state": base_trace["sensors"],
        },
        "arms": arms,
        "delta_recovery_precision_pp": round(
            (arms["lifecycle_redistill"]["recovery"]["precision_pct"] or 0)
            - (arms["permanent_rules"]["recovery"]["precision_pct"] or 0),
            1,
        ),
    }
    output_path = OUT / "drift_recovery_simulation.json"
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(
        {name: {
            "stable_p": arm["stable"]["precision_pct"],
            "drift_p": arm["drift"]["precision_pct"],
            "drift_fallbacks": arm["drift"]["cloud_fallbacks"],
            "recovery_p": arm["recovery"]["precision_pct"],
        } for name, arm in arms.items()},
        indent=2,
    ))
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())