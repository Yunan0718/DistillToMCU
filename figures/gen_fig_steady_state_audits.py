#!/usr/bin/env python3
"""Generate Supplementary Fig. S5: event-weighted fidelity and component audits."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = Path(__file__).resolve().parent
OUT = FIG_DIR.parent / "poc" / "output"


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def main():
    fidelity = load("event_weighted_fidelity_audit_run5_seed42.json")
    component = load("component_ablation_uci.json")
    drift = load("drift_recovery_simulation.json")

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "legend.fontsize": 7.2,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.16,
        "grid.linestyle": "-",
    })

    colors = {
        "blue": "#3B82A0",
        "orange": "#D97706",
        "green": "#168F78",
        "gray": "#7A7A7A",
        "red": "#B94A48",
    }
    label_order = [
        ("run5_seed42_seed42", "Synthetic 42"),
        ("run5_seed123_seed42", "Synthetic 123"),
        ("run5_seed999_seed42", "Synthetic 999"),
        ("run5_seed777_seed42", "Synthetic 777"),
        ("run5_strands_seed42", "STRANDS"),
        ("run5_uci_seed42", "UCI"),
        ("run5_sml2010_seed42", "SML2010"),
        ("run5_steel_seed42", "Steel"),
        ("run5_airquality_seed42", "Air Quality"),
    ]

    fig = plt.figure(figsize=(12.4, 8.2), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.0, 1.0])
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])

    # (a) Event-weighted steady-state fidelity by dataset.
    labels = [label for _, label in label_order]
    precision = []
    lower = []
    upper = []
    n_events = []
    for key, _ in label_order:
        row = fidelity["per_dataset"][key]
        precision.append(row["precision_pct"])
        lower.append(row["precision_pct"] - row["wilson95_pct"][0])
        upper.append(row["wilson95_pct"][1] - row["precision_pct"])
        n_events.append(row["n_events"])
    y = np.arange(len(labels))
    ax_a.barh(y, precision, color=colors["blue"], alpha=0.88, height=0.68)
    ax_a.errorbar(precision, y, xerr=np.asarray([lower, upper]), fmt="none",
                  ecolor="black", elinewidth=0.8, capsize=2.2)
    overall = fidelity["summary"]["primary_precision_pct"]
    ax_a.axvline(overall, color=colors["orange"], lw=1.5, ls="--")
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([f"{name} (n={n})" for name, n in zip(labels, n_events)], fontsize=7.2)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 100)
    ax_a.set_xlabel("Fresh-teacher event-weighted precision (%)")
    ax_a.set_title(f"(a) Held-out steady-state fidelity (overall {overall:.1f}%)")
    for yi, value in zip(y, precision):
        if value >= 10:
            ax_a.text(2.0, yi, f"{value:.1f}", va="center", ha="left",
                      fontsize=6.8, color="white")
        else:
            ax_a.text(value + 2.0, yi, f"{value:.1f}", va="center", fontsize=6.8)

    # (b) UCI component ablation at matched 17.6% coverage.
    combos = [
        ("Full COMIC", "conformal_1_gate_1_lifecycle_1", colors["orange"]),
        ("No lifecycle", "conformal_1_gate_1_lifecycle_0", colors["gray"]),
        ("No conformal", "conformal_0_gate_1_lifecycle_1", colors["blue"]),
        ("No quality gate", "conformal_1_gate_0_lifecycle_1", colors["green"]),
    ]
    names = [row[0] for row in combos]
    vals = [component["combinations"][key]["all_replay"]["matched_176"]["precision_pct"]
            for _, key, _ in combos]
    cols = [row[2] for row in combos]
    x = np.arange(len(names))
    ax_b.bar(x, vals, color=cols, width=0.68)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(names, rotation=20, ha="right", fontsize=7.2)
    ax_b.set_ylim(0, 80)
    ax_b.set_ylabel("Precision at 17.6% coverage (%)")
    ax_b.set_title("(b) UCI component ablation (3 x 480 replay)")
    for xi, value in zip(x, vals):
        ax_b.text(xi, value + 2, f"{value:.1f}", ha="center", fontsize=7.0)
    ax_b.text(0.02, 0.95, "Natural coverage: full 17.6%, no gate 20.4%",
              transform=ax_b.transAxes, fontsize=6.4, va="top", color="#555555")

    # (c) Controlled drift-recovery simulation.
    phases = ["Stable", "Drift", "Recovery"]
    permanent = drift["arms"]["permanent_rules"]
    lifecycle = drift["arms"]["lifecycle_redistill"]
    perm_vals = [permanent[p]["precision_pct"] for p in ("stable", "drift", "recovery")]
    life_vals = [lifecycle[p]["precision_pct"] for p in ("stable", "drift", "recovery")]
    x = np.arange(len(phases))
    width = 0.34
    ax_c.bar(x - width / 2, perm_vals, width, color=colors["red"], label="Permanent rules")
    ax_c.bar(x + width / 2, life_vals, width, color=colors["blue"], label="Lifecycle + re-distill")
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(phases)
    ax_c.set_ylim(0, 108)
    ax_c.set_ylabel("Precision on injected policy (%)")
    ax_c.set_title("(c) Controlled drift-recovery mechanism test")
    ax_c.legend(loc="upper center", ncol=2, frameon=False)
    for xi, vp, vl in zip(x, perm_vals, life_vals):
        ax_c.text(xi - width / 2, vp + 2, f"{vp:.0f}", ha="center", fontsize=7)
        ax_c.text(xi + width / 2, vl + 2, f"{vl:.0f}", ha="center", fontsize=7)
    ax_c.text(1.0, 30.0,
              "1 corrected event\n29 cloud fallbacks\nthen 100% recovery",
              ha="center", va="center", fontsize=6.5, color="#555555")

    # (d) Teacher self-consistency by dataset.
    consistency = [fidelity["per_dataset"][key]["teacher_self_consistent_pct"]
                   for key, _ in label_order]
    ax_d.barh(y, consistency, color=colors["green"], alpha=0.88, height=0.68)
    overall_consistency = fidelity["summary"]["teacher_self_consistent_pct"]
    ax_d.axvline(overall_consistency, color=colors["orange"], lw=1.5, ls="--")
    ax_d.set_yticks(y)
    ax_d.set_yticklabels(labels, fontsize=7.2)
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, 100)
    ax_d.set_xlabel("Teacher three-call self-consistency (%)")
    ax_d.set_title(f"(d) Fresh teacher self-consistency (overall {overall_consistency:.1f}%)")
    for yi, value in zip(y, consistency):
        ax_d.text(min(98, value + 2.0), yi, f"{value:.1f}", va="center", fontsize=6.8)

    output_pdf = FIG_DIR / "fig_steady_state_component_audits.pdf"
    output_png = FIG_DIR / "fig_steady_state_component_audits.png"
    fig.savefig(output_pdf)
    fig.savefig(output_png)
    print(output_pdf)
    print(output_png)


if __name__ == "__main__":
    main()