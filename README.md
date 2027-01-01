# HomeVal ML — House Price Prediction

An end-to-end Machine Learning web application that predicts house prices from 13 property, neighborhood, school, and location attributes. Built with **Python, Flask, Scikit-learn, Chart.js**, and a responsive, theme-aware web interface.

---

## What Was Fixed & Upgraded

- **Reproducible ML Pipeline (`train.py`)**: Replaced the removed `sklearn.datasets.load_boston()` call with a cached local dataset (`data/boston_housing.csv`) plus automatic online fallbacks.
- **Missing Artifacts Restored**: Added `regmodel.pkl`, `scaling.pkl`, and `models/model_metadata.json` — and `application.py` automatically runs `train.py` if artifacts are missing on first launch.
- **Upgraded Model Accuracy**: Trained and compared 5 regression algorithms with leak-free 5-fold cross-validation (`Pipeline`), improving test **R² from 0.7112 → 0.8879** and reducing **RMSE from \$4.64k → \$2.89k**.
- **Hardened Flask Backend (`application.py`)**: Added explicit feature ordering, strict input validation, structured JSON errors, confidence intervals (±RMSE), market tiers, directional valuation drivers, `/health`, and `/api/metadata`. Preserves backward compatibility for both `/predict` and `/predict_api`.
- **Modern Web UI (`templates/home.html`, `static/`)**: Built a clean, responsive dashboard featuring synced sliders + numeric inputs, quick property presets, light/dark mode, recent estimates history (`localStorage`), interactive Chart.js model insights, and live API docs.
- **Repo Hygiene**: Added `requirements.txt` and `.gitignore`, and removed committed `.ipynb_checkpoints/`.

---

## Model Benchmark Results

Evaluated on the historical **Boston Housing dataset** (506 records, 13 features) using the same 70/30 split (`random_state=42`) as `HOUSE_PRICE_PREDICT.ipynb`:

| Model | Test R² | Adj. R² | RMSE (\$k) | MAE (\$k) | 5-Fold CV R² |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting (Best)** | **0.8879** | **0.8774** | **2.890** | **2.019** | **0.9037** |
| Random Forest | 0.8709 | 0.8588 | 3.101 | 2.101 | 0.8701 |
| Decision Tree | 0.8483 | 0.8340 | 3.362 | 2.447 | 0.7728 |
| Linear Regression (Original) | 0.7112 | 0.6840 | 4.639 | 3.163 | 0.7152 |
| Ridge Regression | 0.7108 | 0.6836 | 4.642 | 3.161 | 0.7152 |

> **Dataset note:** The Boston Housing dataset contains historical 1970s median owner-occupied home values scaled in \$1,000s. It is retained here for compatibility with the original notebook (`HOUSE_PRICE_PREDICT.ipynb`).

---

## Project Structure

```text
HousePricePrediction/
├── application.py              # Flask web app & REST API
├── train.py                    # Reproducible training & model comparison pipeline
├── requirements.txt            # Python dependencies
├── .gitignore                  # Ignores caches, venvs, and .ipynb_checkpoints
├── data/
│   └── boston_housing.csv      # Cached dataset (506 x 14)
├── models/
│   └── model_metadata.json     # Metrics, feature stats, importances & chart data
├── regmodel.pkl                # Best trained model (Gradient Boosting)
├── scaling.pkl                 # Fitted StandardScaler
├── templates/
│   └── home.html               # Modern responsive UI (Estimator / Insights / API Docs)
├── static/
│   ├── css/style.css           # Light/Dark design system & responsive layout
│   └── js/app.js               # Interactive sliders, presets, history & Chart.js visuals
├── HOUSE_PRICE_PREDICT.ipynb   # Original exploratory notebook
└── license                     # Apache License 2.0
```

---

## Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/Abhi-1840/HousePricePrediction.git
cd HousePricePrediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. (Optional) Re-run training
Pre-trained artifacts are included. To retrain from scratch:
```bash
python train.py
```

### 4. Start the web app
```bash
python application.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Health check and active model name |
| `GET` | `/api/metadata` | Model metrics, feature stats, presets & scatter points |
| `POST` | `/predict_api` | JSON prediction endpoint (accepts `{"data": {...}}` or direct object) |
| `POST` | `/predict` | HTML form submission endpoint |

### Example Request (`POST /predict_api`)

```bash
curl -X POST http://127.0.0.1:5000/predict_api \
  -H "Content-Type: application/json" \
  -d '{
    "data": {
      "CRIM": 0.08, "ZN": 22, "INDUS": 5.8, "CHAS": 0,
      "NOX": 0.45, "RM": 6.6, "AGE": 42, "DIS": 5.1,
      "RAD": 4, "TAX": 270, "PTRATIO": 16.5, "B": 392, "LSTAT": 6.8
    }
  }'
```

---

## License

Licensed under the [Apache License 2.0](license).
