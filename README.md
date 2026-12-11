# MedPredict Maintenance

Synthetic equipment fleet degradation, remaining-useful-life regression and anomaly detection.

**Status:** Educational engineering prototype with a synthetic interactive demo and a separate public-dataset benchmark. AI-assisted implementation; review before claiming independent authorship. Not clinically validated or suitable for patient care or safety-critical deployment.

## Quick start

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python main.py
python -m unittest -v
```

## Architecture and methods

Simulated fleet → time, vibration, temperature and current → random forest RUL regression. Entire devices held out. Isolation forest trained on early-life observations. MAE compared with constant baseline. Simulation does not establish real maintenance accuracy.

## Validation

Automated checks in test_main.py; CI uses Python 3.11. Synthetic experiments are not evidence of clinical performance.

## Next steps

Validate on appropriately licensed real-world data or hardware, document failure modes and verify security and performance. Never commit patient data or secrets.


## Interactive dashboard — Predictive maintenance analytics

Train and evaluate a Random Forest on a synthetic fleet, hold out complete devices, compare with a constant baseline and inspect anomaly flags and remaining useful life predictions.

```bash
python -m pip install -r requirements-dashboard.txt
python -m streamlit run dashboard.py
```

Open the local URL printed by Streamlit (normally http://127.0.0.1:8501). Light/dark themes are available in Streamlit settings. No credentials or patient data are required. The dashboard uses the same computational functions as the CLI or a documented extension of them.

Run dashboard checks with `python -m unittest dashboard_checks -v`. CI runs both core and dashboard tests. No hosted deployment or clinical validation is claimed.

[![Tests](https://github.com/Devil-506/MedPredict-Maintenance/actions/workflows/tests.yml/badge.svg)](https://github.com/Devil-506/MedPredict-Maintenance/actions/workflows/tests.yml)


## V3 — Reproducible engineering evidence

Evaluate three synthetic fleets, holding out complete, randomly selected devices. Report MAE, RMSE, per-device error, a constant baseline, feature importance and anomaly fractions without conflating those fractions with real failure-detection accuracy.

Run `python validation.py` after installing the core requirements. The Tests workflow also uploads the generated JSON and installed dependency versions as the **engineering-evidence** artifact. Results are computed, not hard-coded; artifacts expire after 30 days.

### Local dashboard container

```bash
docker build -f Dockerfile.dashboard -t medtech-dashboard .
docker run --rm -p 127.0.0.1:8501:8501 medtech-dashboard
```

Open http://127.0.0.1:8501. A manually triggered container smoke-test workflow is included. No public deployment is implied. See [security notes](SECURITY.md).


## V4 — Equipment reliability analytics

Generate equipment fleet → train and test → inspect held-out predictions

```mermaid
flowchart LR
    N0["Synthetic fleet"]
    N1["Device-level split"]
    N2["RUL and anomaly models"]
    N3["Error and sensor analysis"]
    N0 --> N1 --> N2 --> N3
```

Project-specific accent, native light/dark mode, interactive engineering evidence and JSON export. The [Browser demonstration workflow](https://github.com/Devil-506/MedPredict-Maintenance/actions/workflows/browser.yml) generates real desktop and mobile screenshots by executing the main demo. Download the application-screenshots artifact from a successful run. Browser smoke checks are not a full usability audit.


## V5 — Public dataset benchmark: UCI hydraulic test-rig condition monitoring

Helwig, Pignanelli & Schütze, Condition monitoring of hydraulic systems, UCI, https://doi.org/10.24432/C5CW21 (CC BY 4.0). 2,205 measured cycles from an experimental test rig; seven sensor streams summarized by cycle, chronological train/test with 20-cycle gap. This is pump-condition classification, not RUL estimation or hospital-device validation. The original synthetic RUL demonstration remains separate.

```bash
python -m pip install -r requirements-public.txt
python public_benchmark.py
```

The separate [public benchmark workflow](https://github.com/Devil-506/MedPredict-Maintenance/actions/workflows/public-benchmark.yml) downloads public data as needed and publishes only aggregate metrics and dependency versions. The interactive dashboard still uses synthetic data. No results are asserted until the workflow has actually completed. Raw datasets remain outside version control.
