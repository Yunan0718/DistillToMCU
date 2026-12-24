# DistillToMCU

DistillToMCU distills observed cloud-LLM control behavior into interval rules
with per-rule empirical confidence scores and conformal-style sensor bounds.
On locally matched states an ESP32-S3 executes without invoking an LLM;
unmatched or low-confidence states fall back to the cloud.

This is the open-source companion repository for the manuscript. It contains
the sanitized Python pipeline, ESP32-S3 firmware, analysis scripts, and
pre-generated figures. Experimental trace logs and aggregate result tables are
not redistributed and are available from the author upon reasonable request.

## Key ideas

- **COMIC** — interval distillation from cloud-LLM behavioral traces using
  bounded empirical quantile summaries, Welford variance, background filtering,
  split-conformal-style margins, harmful-condition pruning, and a five-state
  lifecycle. The separate repository MDL consolidation helper is optional and
  is not counted as an executed step for the reported rules.
- **PMS** — a memory-efficient Follow-the-Perturbed-Leader rule selector
  (2 bytes/rule, uint8 alpha/beta) evaluated in both stationary and drifting
  environments.
- **Hardware-in-the-loop validation** — ESP32-S3 firmware (ESP-IDF v5.2.6) with
  trace-driven replay, persistence, and on-device match latency (p50 ≈ 1.48 ms).
- **Reporting and audits** — the primary run5 cohort and independent
  cross-provider run6 replication each contain 36 blocks. Reported protocols
  total 33,770 real cloud calls, including teacher replay, provider parity,
  rule-stratified and event-weighted teacher audits, and held-out
  sensor-coverage audits. The aggregate ledger is in
  `docs/call_accounting.json`.

## Datasets

Nine datasets are evaluated in two 36-block cohorts: run5 uses execution seeds
42, 123, 999, and 777, while the cross-provider replication run6 uses 7, 31,
127, and 2027:

| Dataset | Domain | Notes |
|---|---|---|
| 4 synthetic streams (per seed) | controlled | temperature/humidity/light/motion, 30-day sinusoidal structure |
| CASAS Aruba-1 (STRANDS redistribution) | smart home | real activity/location annotations; numeric sensors synthetically completed |
| UCI Occupancy Detection | office | physical temperature/humidity/light/CO2/occupancy, CC BY 4.0 |
| SML2010 | domotic house | indoor climate, ~4,137 readings at 15-minute intervals |
| Steel Industry Energy Consumption | industrial | energy usage, reactive power, power factor, CO2 |
| Air Quality | urban | CO, NOx, NO2, temperature, humidity; missing entries as absent fields |

All datasets are public; see the DOIs and licenses cited in the paper's
data-availability statement. No third-party dataset files are redistributed
here.

## Repository layout

- `poc/` — Python pipeline: distillation, baselines, experiments, teacher
  replay, and statistics.
- `main/` — ESP32-S3 firmware (ESP-IDF v5.2.6): rule engine, lifecycle state
  machine, actuator control, trace logger, and serial CLI.
- `figures/` — publication-quality figure scripts (`gen_all.py`) and outputs.
- `spiffs_data/` — preloaded firmware rule sets.
- `docs/` — architecture and setup guides.

## Reproducing the experiments

Use Python 3.11 or newer with `pip install -r requirements.txt`. Dataset files
must be obtained from the public sources listed in the manuscript, and
experimental trace logs/aggregate result tables are available on reasonable
request because they are not redistributed in this repository. The SHA-256
manifest for the run6 code snapshot is included at
`docs/run6_code_manifest.json`; text files use LF line endings so those hashes
remain stable across platforms.

```bash
python poc/run_5x.py --run-tag run5 --backend deepseek-v4-flash
python poc/run_5x.py --run-tag run6 --run-version run6_cross_provider_replication \
  --seeds 7,31,127,2027 --backend dashscope-deepseek-v4.1-flash-1214
python poc/analyze_prospective.py --run-tag run5 --backend deepseek-v4-flash
python poc/analyze_prospective.py --run-tag run6 \
  --seeds 7,31,127,2027 --backend dashscope-deepseek-v4.1-flash-1214
python poc/teacher_replay.py
python poc/same_action_rate.py
python poc/compare_prospective_cohorts.py
python poc/recompute_nemenyi.py
python poc/sensor_coverage_audit.py
python poc/event_weighted_fidelity_audit.py --workers 20
python poc/component_ablation_uci.py
python poc/drift_recovery_simulation.py
python poc/pms_multiseed_evaluation.py
python poc/multiseed_ablation.py
python figures/build_data_5x.py
python figures/gen_all.py
python figures/gen_fig_replication_audits.py
python figures/gen_fig_steady_state_audits.py
python figures/make_graphical_abstract.py
```

Set `DEEPSEEK_API_KEY` and `DASHSCOPE_API_KEY` before running the corresponding
online cohorts. The event-weighted audit additionally requires the local run5
traces and `DASHSCOPE_API_KEY`. No API key is embedded in the repository.
Pre-generated figure files under `figures/` can be inspected without rerunning
the experiments.

## Firmware (ESP32-S3)

```bash
idf.py set-target esp32s3
idf.py build
idf.py -p COMx flash monitor
```

Hardware target: ESP32-S3-DevKitC-1 (N16R8, 16 MB flash / 8 MB PSRAM). Sensors
are injected over USB serial (trace-driven hardware-in-the-loop); no external
sensor board is required. See `docs/setup_guide.md` and `docs/ARCHITECTURE.md`.

## Citation

If you use this work, please cite the companion paper.

## License

Code in this repository is released under the MIT License. The manuscript and
figures are the author's own work. Dataset files retain their original
licenses; see the paper's data-availability statement for details.
