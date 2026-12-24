#!/usr/bin/env python3
"""Generate the replication, provider-parity, and confidence-audit figure."""
from __future__ import annotations

import json
import os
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
    stats5 = load("prospective_run5_statistics.json")
    stats6 = load("prospective_run6_statistics.json")
    uci = load("prospective_uci_n10.json")
    provider = load("provider_parity_audit.json")
    confidence = load("confidence_audit_run5.json")
    coverage = load("sensor_coverage_audit.json")

    plt.rcParams.update(
        {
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
        }
    )

    fig = plt.figure(figsize=(12.0, 6.7), constrained_layout=True)
    grid = fig.add_gridspec(
        2,
        3,
        height_ratios=[1.25, 0.75],
        width_ratios=[1.55, 0.9, 1.15],
        wspace=0.42,
        hspace=0.38,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[0, 2])
    ax_d = fig.add_subplot(grid[1, :])

    label_map = {
        "B1 Pure Cloud": "Pure Cloud",
        "B2 Exact Cache": "Exact Cache",
        "B3 User-defined Rules": "User rules",
        "B5 Decision Tree": "Decision Tree",
        "B5b Decision Tree (online refit)": "DT online",
        "B6 ESP-Claw-style": "ESP-Claw-style",
        "B4 LLM One-shot": "LLM One-shot",
        "Ours": "DistillToMCU",
    }
    methods = stats5["baselines"]
    labels = [label_map[name] for name in methods]
    means5 = np.array([stats5["method_means"][name] for name in methods], dtype=float)
    sds5 = np.array([stats5["method_sample_sds"][name] for name in methods], dtype=float)
    means6 = np.array([stats6["method_means"][name] for name in methods], dtype=float)
    sds6 = np.array([stats6["method_sample_sds"][name] for name in methods], dtype=float)

    y = np.arange(len(methods))
    height = 0.34
    blue = "#0072B2"
    vermillion = "#D55E00"
    ax_a.barh(
        y - height / 2,
        means5,
        height,
        xerr=sds5,
        color=blue,
        alpha=0.88,
        capsize=1.8,
        label="Primary cohort (official endpoint)",
    )
    ax_a.barh(
        y + height / 2,
        means6,
        height,
        xerr=sds6,
        color=vermillion,
        alpha=0.84,
        capsize=1.8,
        label="Replication cohort (Model Studio)",
    )
    for index, (m5, s5, m6, s6) in enumerate(zip(means5, sds5, means6, sds6)):
        ax_a.text(min(121, m5 + s5 + 2.5), index - height / 2, f"{m5:.1f}", va="center", fontsize=6.4)
        ax_a.text(min(121, m6 + s6 + 2.5), index + height / 2, f"{m6:.1f}", va="center", fontsize=6.4)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(labels, fontsize=7.2)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 126)
    ax_a.set_xlabel("Held-out local handling (%)")
    ax_a.set_title("(a) Primary and cross-provider replication")
    ax_a.legend(loc="upper right", frameon=False)

    rows = uci["rows"]
    run5_values = [r["full_horizon_ar_pct"] for r in rows if r["cohort"] == "run5"]
    run6_values = [r["full_horizon_ar_pct"] for r in rows if r["cohort"] == "run6"]
    for xpos, values, color in [(0, run5_values, blue), (1, run6_values, vermillion)]:
        jitter = np.linspace(-0.15, 0.15, len(values))
        ax_b.scatter(
            xpos + jitter,
            values,
            s=36,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
        mean = float(np.mean(values))
        sd = float(np.std(values, ddof=1))
        ax_b.errorbar(
            xpos,
            mean,
            yerr=sd,
            fmt="D",
            color="black",
            mfc="white",
            ms=5.2,
            capsize=4,
            lw=1.1,
            zorder=4,
        )
        ax_b.text(xpos + 0.19, mean, f"{mean:.1f}%", va="center", fontsize=7.3)
    combined = uci["combined"]["full_horizon"]
    ax_b.axhspan(combined["bootstrap_95ci"][0], combined["bootstrap_95ci"][1], color="#999999", alpha=0.12, zorder=0)
    ax_b.axhline(combined["mean"], color="#555555", ls="--", lw=1.0, label=f"All 10: {combined['mean']:.1f}%")
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels(["Primary\n(n=6)", "Replication\n(n=4)"])
    ax_b.set_xlim(-0.48, 1.48)
    ax_b.set_ylim(0, 11)
    ax_b.set_ylabel("UCI full-horizon local handling (%)")
    ax_b.set_title("(b) UCI across ten seeds")
    ax_b.legend(loc="upper right", frameon=False)

    psum = provider["summary"]["agreement"]
    csum = confidence["summary"]
    audit_labels = [
        "Provider: primary\naction",
        "Provider: first\ncontrol action",
        "Teacher confirms\nlocal action",
        "Teacher three-call\nself-consistency",
    ]
    audit_values = [
        psum["primary_exact_action_agreement"]["pct"],
        psum["control_exact_action_agreement"]["pct"],
        csum["primary_confirmed_pct"],
        csum["primary_self_consistent_pct"],
    ]
    audit_colors = ["#56B4E9", "#56B4E9", "#009E73", "#999999"]
    audit_y = np.arange(len(audit_labels))
    bars = ax_c.barh(audit_y, audit_values, color=audit_colors, height=0.58, alpha=0.88)
    for bar, value in zip(bars, audit_values):
        ax_c.text(value + 1.8, bar.get_y() + bar.get_height() / 2, f"{value:.1f}%", va="center", fontsize=7.1)
    ax_c.set_yticks(audit_y)
    ax_c.set_yticklabels(audit_labels, fontsize=6.8)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 100)
    ax_c.set_xlabel("Agreement / consistency (%)")
    ax_c.set_title("(c) Provider and teacher audits")
    ax_c.text(
        1.0,
        -0.23,
        f"Wilson score median 0.963; independent teacher confirmation {csum['primary_confirmed_pct']:.1f}%.",
        transform=ax_c.transAxes,
        ha="right",
        va="top",
        fontsize=6.25,
        color="#555555",
    )

    csum_cov = coverage["summary"]
    cov_labels = [
        "Class-conditional coordinate",
        "Strict joint (all sensors present)",
        "Engine joint (quorum + neutral missing)",
    ]
    cov_values = np.array([
        csum_cov["coordinate_coverage_pct"],
        csum_cov["strict_joint_coverage_pct"],
        csum_cov["engine_joint_coverage_pct"],
    ])
    cov_bounds = [
        csum_cov["coordinate_coverage_wilson95_pct"],
        csum_cov["strict_joint_coverage_wilson95_pct"],
        csum_cov["engine_joint_coverage_wilson95_pct"],
    ]
    cov_lo = np.array([cov_values[i] - cov_bounds[i][0] for i in range(3)])
    cov_hi = np.array([cov_bounds[i][1] - cov_values[i] for i in range(3)])
    cov_y = np.arange(len(cov_labels))
    cov_colors = ["#009E73", "#56B4E9", "#999999"]
    cov_bars = ax_d.barh(cov_y, cov_values, xerr=np.vstack([cov_lo, cov_hi]),
                         color=cov_colors, height=0.52, capsize=3, alpha=0.88)
    for bar, value, upper in zip(cov_bars, cov_values, [bound[1] for bound in cov_bounds]):
        ax_d.text(min(99.0, upper + 1.8), bar.get_y() + bar.get_height() / 2,
                  f"{value:.1f}%", va="center", fontsize=7.2)
    ax_d.axvline(85.0, color="#555555", ls="--", lw=1.0,
                 label="Nominal 85% coordinate target")
    ax_d.set_yticks(cov_y)
    ax_d.set_yticklabels(cov_labels, fontsize=7.4)
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, 100)
    ax_d.set_xlabel("Coverage (%)")
    ax_d.set_title("(d) Held-out interval coverage for warm-up rules")
    ax_d.legend(loc="lower right", frameon=False)
    ax_d.text(
        0.99,
        -0.34,
        f"Coordinate audit: {csum_cov['coordinate_hits']}/{csum_cov['coordinate_total']} present-value checks; "
        f"strict joint: {csum_cov['strict_joint_hits']}/{csum_cov['strict_joint_total']}; "
        f"engine joint: {csum_cov['engine_joint_hits']}/{csum_cov['engine_joint_total']} rule-action matches. "
        "Intervals are Wilson 95%.",
        transform=ax_d.transAxes,
        ha="right",
        va="top",
        fontsize=6.4,
        color="#555555",
    )

    fig.text(
        0.5,
        -0.025,
        "Error bars in (a,b) show one sample standard deviation across blocks or seeds. "
        "Provider audit: 54 fixed snapshots x 3 repeats/provider. Teacher audit: 76 local snapshots x 3 repeats. "
        "Coverage uses warm-up rules on held-out teacher-action matches.",
        ha="center",
        va="top",
        fontsize=6.45,
        color="#555555",
    )

    pdf_path = FIG_DIR / "fig_replication_audits.pdf"
    png_path = FIG_DIR / "fig_replication_audits.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(pdf_path)
    print(png_path)


if __name__ == "__main__":
    main()
