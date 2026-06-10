---
title: Breast Cancer Prediction App
emoji: 🩺
colorFrom: purple
colorTo: pink
sdk: gradio
sdk_version: "4.44.0"
app_file: app.py
pinned: false
---

# Breast Cancer Prediction — OncoPLUS

An interactive ML-powered diagnostic tool that predicts tumor malignancy from 14 clinical measurements.

## Stack

- **Gradio 4.44** — web UI
- **Scikit-learn** — Logistic Regression model
- **Joblib** — model serialization

## Files required

| File | Description |
|---|---|
| `best_model_LR.pkl` | Trained Logistic Regression model |
| `scaler.pkl` | StandardScaler fitted on training data |
| `assets/features.json` | List of 14 selected feature names |

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

App will be available at `http://localhost:7860`.

## Disclaimer

This tool is for educational/research purposes only. Always consult a qualified medical professional for diagnosis.
