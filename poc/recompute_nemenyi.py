#!/usr/bin/env python3
"""Refresh stored Nemenyi summaries after the CD formula correction.

The corrected critical difference is q_alpha(k) * sqrt(k(k+1)/(6 n)).
Earlier archives used a denominator of 12 n, making the CD too small by a
factor of sqrt(2). This script updates only the derived Nemenyi fields from
stored matrices/Friedman mean ranks; raw experiment records are untouched.
"""

from __future__ import annotations

import json
from pathlib import Path

from statistics_tests import nemenyi_posthoc


OUT = Path(__file__).resolve().parent / "output"


def load(name: str) -> dict:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def save(name: str, payload: dict) -> None:
    (OUT / name).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def refresh_named_treatments(payload: dict, specs: list[tuple[str, str]]) -> None:
    names = payload["baselines"]
    for friedman_key, nemenyi_key in specs:
        friedman = payload[friedman_key]
        payload[nemenyi_key] = nemenyi_posthoc(
            friedman["mean_ranks"], friedman["n_blocks"], names
        )


def main() -> int:
    for filename, specs in {
        "prospective_run5_statistics.json": [
            ("friedman_ar", "nemenyi_ar"),
            ("friedman_ccr", "nemenyi_ccr"),
        ],
        "prospective_run6_statistics.json": [
            ("friedman_ar", "nemenyi_ar"),
            ("friedman_ccr", "nemenyi_ccr"),
        ],
        "statistics_4x_baselines.json": [
            ("friedman_ar", "nemenyi_ar"),
            ("friedman_ccr", "nemenyi_ccr"),
            ("friedman_decision_agreement", "nemenyi_decision_agreement"),
        ],
        "statistics_results.json": [
            ("friedman_ar", "nemenyi_ar"),
            ("friedman_ccr", "nemenyi_ccr"),
            ("friedman_decision_agreement", "nemenyi_decision_agreement"),
        ],
    }.items():
        payload = load(filename)
        refresh_named_treatments(payload, specs)
        save(filename, payload)

    payload = load("statistics_4x.json")
    friedman = payload["friedman_across_seeds"]
    payload["nemenyi_across_seeds"] = nemenyi_posthoc(
        friedman["mean_ranks"],
        friedman["n_blocks"],
        ["42", "123", "999", "777"],
    )
    save("statistics_4x.json", payload)
    print("updated stored Nemenyi summaries with corrected CD formula")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
