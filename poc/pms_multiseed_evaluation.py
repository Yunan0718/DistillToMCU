#!/usr/bin/env python3
"""Paired multi-seed evaluation of PMS against MCU-selector alternatives.

All selectors see the same matching sets and Bernoulli reward draws for each
seed, so regret differences are paired rather than order-dependent.  Ten seeds
are evaluated in stationary and drifting environments; final regrets are
summarized with mean, sample standard deviation, bootstrap 95% CI, and win
counts.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POC = ROOT / "poc"
OUT = POC / "output"
sys.path.insert(0, str(POC))

from bandit_selector import (  # noqa: E402
    EpsilonGreedySelector,
    ExactTSSelector,
    GreedySelector,
    PMSSelector,
)

INITIAL_PROBS = [0.85, 0.80, 0.75, 0.40, 0.35, 0.30, 0.25, 0.20]
SEEDS = [42, 123, 999, 777, 7, 31, 127, 2027, 2026, 31415]
METHOD_ORDER = ["PMS (ours)", "Exact TS", "ε-Greedy(0.1)", "Greedy"]
DEFAULT_ROUNDS = 3000
DEFAULT_MATCHING = 3
DEFAULT_SWITCH = 500


def _bootstrap_ci(values, rng, draws=10000):
    n = len(values)
    samples = sorted(
        statistics.mean(values[rng.randrange(n)] for _ in range(n))
        for _ in range(draws)
    )
    return [
        round(samples[int(0.025 * (draws - 1))], 3),
        round(samples[int(0.975 * (draws - 1))], 3),
    ]


def _selectors(seed):
    return {
        "PMS (ours)": PMSSelector(seed=seed),
        "Exact TS": ExactTSSelector(seed=seed),
        "ε-Greedy(0.1)": EpsilonGreedySelector(epsilon=0.1, seed=seed),
        "Greedy": GreedySelector(),
    }


def _run_paired_seed(seed, regime, n_rounds, matching_size, switching_interval):
    probs = list(INITIAL_PROBS)
    reward_rng = random.Random(seed + 100_003)
    matching_rng = random.Random(seed + 200_003)
    selectors = _selectors(seed)
    cumulative = {name: 0.0 for name in METHOD_ORDER}
    selections = {name: defaultdict(int) for name in METHOD_ORDER}
    optimal_hits = {name: 0 for name in METHOD_ORDER}

    for round_index in range(1, n_rounds + 1):
        if switching_interval and round_index % switching_interval == 0:
            random.Random(round_index + 1).shuffle(probs)
        optimal_arm = probs.index(max(probs))
        optimal_prob = max(probs)
        matching = sorted(
            matching_rng.sample(range(len(probs)), min(matching_size, len(probs)))
        )
        rewards = [reward_rng.random() < p for p in probs]

        for name in METHOD_ORDER:
            selector = selectors[name]
            choice = selector.select(matching)
            if choice is None:
                continue
            accepted = bool(rewards[choice])
            selector.update(choice, accepted)
            selections[name][choice] += 1
            if choice == optimal_arm:
                optimal_hits[name] += 1
            cumulative[name] += optimal_prob - probs[choice]

    reward_events = n_rounds
    return {
        name: {
            "final_regret": round(cumulative[name], 4),
            "optimal_rate_pct": round(
                optimal_hits[name] / max(1, reward_events) * 100, 1
            ),
        }
        for name in METHOD_ORDER
    }


def _summarize(values, rng):
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return {
        "mean": round(mean, 2),
        "sd": round(sd, 2),
        "bootstrap95_ci": _bootstrap_ci(values, rng),
        "min": round(min(values), 2),
        "max": round(max(values), 2),
    }


def run(seeds, n_rounds, matching_size, switching_interval):
    runs = {"stationary": [], "nonstationary": []}
    for seed in seeds:
        runs["stationary"].append(
            {
                "seed": seed,
                **_run_paired_seed(
                    seed, "stationary", n_rounds, matching_size, None
                ),
            }
        )
        runs["nonstationary"].append(
            {
                "seed": seed,
                **_run_paired_seed(
                    seed, "nonstationary", n_rounds, matching_size, switching_interval
                ),
            }
        )

    summary = {}
    paired = {}
    rng = random.Random(20261224)
    for regime in ("stationary", "nonstationary"):
        summary[regime] = {}
        method_values = {
            name: [row[name]["final_regret"] for row in runs[regime]]
            for name in METHOD_ORDER
        }
        optimal_values = {
            name: [row[name]["optimal_rate_pct"] for row in runs[regime]]
            for name in METHOD_ORDER
        }
        for name in METHOD_ORDER:
            item = _summarize(method_values[name], rng)
            item["optimal_rate_pct_mean"] = round(statistics.mean(optimal_values[name]), 1)
            item["optimal_rate_pct_sd"] = round(statistics.stdev(optimal_values[name]), 1)
            item["wins_lowest_regret"] = sum(
                method_values[name][i] == min(method_values[m][i] for m in METHOD_ORDER)
                for i in range(len(seeds))
            )
            summary[regime][name] = item

        pms = method_values["PMS (ours)"]
        paired[regime] = {}
        for other in METHOD_ORDER[1:]:
            diff = [pms[i] - method_values[other][i] for i in range(len(seeds))]
            paired[regime][other] = {
                "pms_minus_other_regret_mean": round(statistics.mean(diff), 2),
                "sd": round(statistics.stdev(diff), 2),
                "bootstrap95_ci": _bootstrap_ci(diff, rng),
                "pms_lower_in_n_seeds": sum(value < 0 for value in diff),
            }
    return runs, summary, paired


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--matching-size", type=int, default=DEFAULT_MATCHING)
    parser.add_argument("--switching-interval", type=int, default=DEFAULT_SWITCH)
    args = parser.parse_args(argv)

    runs, summary, paired = run(
        SEEDS, args.rounds, args.matching_size, args.switching_interval
    )
    payload = {
        "protocol": {
            "purpose": "paired multi-seed PMS selector comparison",
            "seeds": SEEDS,
            "rounds": args.rounds,
            "n_arms": len(INITIAL_PROBS),
            "matching_size": args.matching_size,
            "switching_interval_rounds": args.switching_interval,
            "stationary_probs": INITIAL_PROBS,
            "paired_design": "identical matching sets and Bernoulli reward draws across selectors",
            "memory_note": "2B/rule is the MCU uint8 counter representation; Python prototype overhead is not reported as hardware memory",
            "pms_status": "FTPL-family approximation; not claimed as Thompson Sampling",
        },
        "summary": summary,
        "paired_differences": paired,
        "per_seed": runs,
    }
    output_path = OUT / "pms_regret_multiseed.json"
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    for regime in ("stationary", "nonstationary"):
        print(regime)
        for name in METHOD_ORDER:
            item = summary[regime][name]
            print(
                f"  {name}: {item['mean']:.1f} ± {item['sd']:.1f}, "
                f"95CI {item['bootstrap95_ci'][0]:.1f}..{item['bootstrap95_ci'][1]:.1f}, "
                f"wins={item['wins_lowest_regret']}/{len(SEEDS)}"
            )
        print("  paired differences:", paired[regime])
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())