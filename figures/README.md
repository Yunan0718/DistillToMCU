# Figures

`gen_all.py` regenerates the manuscript figures at publication quality (vector
PDF plus 300 DPI PNG). The audit figures use dedicated scripts:

```bash
python figures/gen_all.py
python figures/gen_fig_replication_audits.py
python figures/gen_fig_steady_state_audits.py
python figures/make_graphical_abstract.py
```

The scripts read result files produced by the pipeline in `poc/`. Run the
experiments first, then regenerate the figures.

## Figure list

| File | Content | Manuscript |
|---|---|---|
| fig_architecture | System architecture | Figure 1 |
| fig_rule_lifecycle | Five-state rule lifecycle | Figure 2 |
| fig_ar_learning | Daily local-handling curves | Figure 3 |
| fig_baselines | Held-out local handling across baselines | Figure 4 |
| fig_risk_coverage | UCI coverage-risk operating points | Figure 5 |
| fig_precision_recall | Teacher-replay precision and recall | Figure 6 |
| fig_cross_llm | Cross-teacher agreement and transfer | Figure 7 |
| fig_ablations | Multi-seed ablations and paired PMS comparison | Figure 8 |
| fig_latency | On-device match latency versus cloud round trip | Figure 9 |
| fig_nemenyi_cd | Friedman/Nemenyi critical-difference diagram | Supplementary S1 |
| fig_oracle_vs_online | Online learning versus full-batch replay | Supplementary S2 |
| fig_rules_size | Rule-store growth | Supplementary S3 |
| fig_replication_audits | Replication, provider, and coverage audits | Supplementary S4 |
| fig_steady_state_component_audits | Event-weighted fidelity, component ablation, and drift recovery | Supplementary S5 |

`make_graphical_abstract.py` produces the graphical abstract (PDF, PNG, TIFF).