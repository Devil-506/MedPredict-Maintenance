# MedPredict Maintenance

Synthetic equipment fleet degradation, remaining-useful-life regression and anomaly detection.

[![Tests](https://github.com/Devil-506/MedPredict-Maintenance/actions/workflows/tests.yml/badge.svg)](https://github.com/Devil-506/MedPredict-Maintenance/actions/workflows/tests.yml)

## Can a remaining-life model generalize to unseen devices?

Holding out entire simulated devices avoids placing the same machine in both training and evaluation. Across three fleets, mean absolute error ranged from 5.90 to 7.40 time steps. A constant prediction produced 26.60 to 27.38 steps of error. The separate hydraulic benchmark studies pump condition.

[Validation results](docs/validation.json) · [Experiment code](validation.py) · [Core implementation](main.py)

![Predicted and actual remaining life for a held-out simulated device](docs/dashboard.png)

## Run the dashboard

From the repository root, use Python 3.11 or 3.12 in a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dashboard.txt
python -m streamlit run dashboard.py
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. Open the local URL printed by Streamlit and select **Train and evaluate fleet**. The dashboard uses synthetic inputs and needs no credentials.

## How it works

```mermaid
flowchart LR
    N0["Synthetic fleet"]
    N1["Device-level split"]
    N2["RUL and anomaly models"]
    N3["Error and sensor analysis"]
    N0 --> N1 --> N2 --> N3
```

Simulated fleet → time, vibration, temperature and current → random forest RUL regression. Entire devices held out. Isolation forest trained on early-life observations. MAE compared with constant baseline. Simulation does not establish real maintenance accuracy.

## Compare your run with the published results

Open **Engineering evidence** to inspect the saved measurements. Select **Run extended validation** to calculate a fresh set under the same conditions. The table shows both runs and their signed differences. Select **Export measurements CSV** to save the comparison. Measurements may vary by machine and library version.

## Reproduce the validation

Evaluate three synthetic fleets, holding out complete, randomly selected devices. Report MAE, RMSE, per-device error, a constant baseline, feature importance and anomaly fractions without conflating those fractions with real failure-detection accuracy.

```bash
python -m unittest -v
python -m unittest dashboard_checks -v
python validation.py
```

The [saved report](docs/validation.json) comes from a local run with Python 3.12.14 on x86-64 Linux. Results can vary with hardware and library versions. The screenshot shows the interactive demo, which can use different settings from the validation script.

## Public dataset benchmark: UCI hydraulic test-rig condition monitoring

Helwig, Pignanelli & Schütze, Condition monitoring of hydraulic systems, UCI, https://doi.org/10.24432/C5CW21 (CC BY 4.0). 2,205 measured cycles from an experimental test rig; seven sensor streams summarized by cycle, chronological train/test with 20-cycle gap. This is pump-condition classification, not RUL estimation or hospital-device validation. The original synthetic RUL demonstration remains separate.

```bash
python -m pip install -r requirements-public.txt
python public_benchmark.py
```

The separate [public benchmark workflow](https://github.com/Devil-506/MedPredict-Maintenance/actions/workflows/public-benchmark.yml) downloads public data as needed and publishes only aggregate metrics and dependency versions. The interactive dashboard still uses synthetic data. Raw datasets remain outside version control.

## Sensor contribution and age-only baselines

Three seeded synthetic fleets, 30 training and 10 independent test devices per fleet. The ablation compares sensor-only, age-only and combined random forests against constant and empirical lifetime baselines. Errors are averaged per device before aggregation.

| Model | Mean device MAE (time steps) |
|---|---:|
| constant | 25.38 |
| age_baseline | 13.98 |
| age_only_rf | 13.63 |
| sensors_only_rf | 8.26 |
| all_features_rf | 6.41 |

[Full per-device report](docs/ablation-2026-12-18.json) · [Successful run](https://github.com/Devil-506/MedPredict-Maintenance/actions/runs/50277627187). Reproduce using `python ablation.py`. Simulator results only; no hospital field validation.

## Scope and development

This educational prototype was developed with AI assistance. It has no clinical validation and should never guide patient care or safety-critical decisions. See the [security notes](SECURITY.md).

To run the dashboard in Docker, build with `docker build -f Dockerfile.dashboard -t medtech-dashboard .` and start with `docker run --rm -p 127.0.0.1:8501:8501 medtech-dashboard`. Open http://127.0.0.1:8501.
