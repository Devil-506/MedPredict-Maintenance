# MedPredict Maintenance

Synthetic equipment fleet degradation, remaining-useful-life regression and anomaly detection.

**Status:** Educational engineering prototype using synthetic data only. AI-assisted implementation; review before claiming independent authorship. Not clinically validated or suitable for patient care or safety-critical deployment.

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
