"""
Flask web application & REST API for House Price Prediction.

Upgrades over the original application.py:
- Automatically loads `regmodel.pkl`, `scaling.pkl`, and `models/model_metadata.json`
  (and auto-runs `train.py` if artifacts are missing on first launch).
- Validates & orders inputs explicitly by feature name (no fragile dict ordering).
- Formats predicted values cleanly (USD + raw MEDV × $1,000 units), clamps negative
  edge-case outputs, estimates a confidence interval from test RMSE, assigns a
  market tier, and computes per-feature directional drivers.
- Preserves backward compatibility for both `/predict` (HTML form) and
  `/predict_api` (`{"data": {...}}` or direct JSON object).
"""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from train import (
    FEATURE_ORDER,
    METADATA_PATH,
    MODEL_PATH,
    SCALER_PATH,
    train_and_save,
)

app = Flask(__name__)

# Global artifacts loaded at startup
regmodel: Any = None
scaler: Any = None
metadata: dict[str, Any] = {}


def load_artifacts() -> None:
    """Load trained model, scaler, and metadata; train if missing."""
    global regmodel, scaler, metadata
    if not (MODEL_PATH.exists() and SCALER_PATH.exists() and METADATA_PATH.exists()):
        print("Model artifacts missing — running training pipeline...")
        metadata = train_and_save()
    with open(MODEL_PATH, "rb") as f:
        regmodel = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)


def parse_features(payload: dict[str, Any]) -> tuple[dict[str, float], list[str]]:
    """Parse and validate all 13 housing features from a mapping."""
    # Support case-insensitive keys
    normalized = {str(k).strip().upper(): v for k, v in payload.items()}
    parsed: dict[str, float] = {}
    errors: list[str] = []

    for key in FEATURE_ORDER:
        if key not in normalized or normalized[key] in (None, ""):
            errors.append(f"Missing required feature: {key}")
            continue
        try:
            value = float(normalized[key])
        except (TypeError, ValueError):
            errors.append(f"Invalid numeric value for {key}: {normalized[key]!r}")
            continue
        if not np.isfinite(value):
            errors.append(f"Value for {key} must be a finite number.")
            continue
        if key == "CHAS" and value not in (0.0, 1.0):
            errors.append("CHAS (Charles Riverfront) must be 0 or 1.")
            continue
        if key in ("CRIM", "ZN", "INDUS", "NOX", "RM", "AGE", "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT") and value < 0:
            errors.append(f"{key} cannot be negative.")
            continue
        parsed[key] = value

    return parsed, errors


def classify_tier(price_k: float) -> dict[str, str]:
    """Assign a human-friendly market tier based on dataset quartiles."""
    stats = metadata.get("target_stats", {})
    p25 = float(stats.get("p25", 17.0))
    median = float(stats.get("median", 21.2))
    p75 = float(stats.get("p75", 25.0))

    if price_k < p25:
        return {"label": "Budget Tier", "slug": "budget"}
    if price_k < median:
        return {"label": "Entry Mid-Market", "slug": "entry"}
    if price_k < p75:
        return {"label": "Upper Mid-Market", "slug": "upper"}
    return {"label": "Premium Tier", "slug": "premium"}


def compute_drivers(values: dict[str, float]) -> list[dict[str, Any]]:
    """Estimate top per-feature contributions vs dataset mean using standardized linear weights."""
    features_meta = metadata.get("features", {})
    coefs = metadata.get("linear_coefficients", {})
    drivers = []

    for key in FEATURE_ORDER:
        fmeta = features_meta.get(key, {})
        mean = float(fmeta.get("mean", 0.0))
        std = float(fmeta.get("std", 1.0)) or 1.0
        coef = float(coefs.get(key, 0.0))
        z_score = (values[key] - mean) / std
        impact_k = z_score * coef
        drivers.append(
            {
                "feature": key,
                "label": fmeta.get("label", key),
                "value": round(values[key], 3),
                "mean": round(mean, 3),
                "impact_k": round(impact_k, 2),
                "direction": "up" if impact_k >= 0 else "down",
            }
        )

    drivers.sort(key=lambda d: abs(d["impact_k"]), reverse=True)
    return drivers[:6]


def build_prediction_response(values: dict[str, float]) -> dict[str, Any]:
    """Run inference and return a rich, JSON-serializable prediction payload."""
    row_df = pd.DataFrame([[values[k] for k in FEATURE_ORDER]], columns=FEATURE_ORDER)
    scaled = scaler.transform(row_df)
    raw_output = float(regmodel.predict(scaled)[0])

    # Clamp negative edge cases while preserving raw model output
    clamped_output = max(raw_output, 0.0)
    price_usd = clamped_output * 1000.0

    rmse = float(metadata.get("best_model", {}).get("rmse", 4.0))
    low_k = max(clamped_output - rmse, 0.0)
    high_k = clamped_output + rmse

    target_stats = metadata.get("target_stats", {})
    t_min = float(target_stats.get("min", 5.0))
    t_max = float(target_stats.get("max", 50.0))
    percentile_pos = max(0.0, min(100.0, ((clamped_output - t_min) / (t_max - t_min)) * 100.0))

    return {
        "prediction": round(clamped_output, 2),
        "raw_prediction": round(raw_output, 4),
        "price_usd": round(price_usd, 2),
        "formatted_price": f"${price_usd:,.0f}",
        "low_estimate": round(low_k, 2),
        "high_estimate": round(high_k, 2),
        "formatted_range": f"${low_k * 1000:,.0f} – ${high_k * 1000:,.0f}",
        "tier": classify_tier(clamped_output),
        "market_position_pct": round(percentile_pos, 1),
        "was_clamped": raw_output < 0.0,
        "model_name": metadata.get("best_model", {}).get("name", "Model"),
        "drivers": compute_drivers(values),
        "inputs": values,
    }


@app.route("/")
def home() -> str:
    return render_template("home.html", metadata=metadata)


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "model_loaded": regmodel is not None,
            "best_model": metadata.get("best_model", {}).get("name"),
        }
    )


@app.route("/api/metadata", methods=["GET"])
def api_metadata():
    return jsonify(metadata)


@app.route("/predict_api", methods=["POST"])
def predict_api():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "Request body must be valid JSON."}), 400

    # Accept both original {"data": {...}} format and direct {...} payload
    raw_data = body["data"] if isinstance(body.get("data"), dict) else body
    values, errors = parse_features(raw_data)
    if errors:
        return jsonify({"error": "Validation failed", "details": errors}), 400

    result = build_prediction_response(values)
    return jsonify(result)


@app.route("/predict", methods=["POST"])
def predict():
    values, errors = parse_features(request.form.to_dict())
    if errors:
        return (
            render_template(
                "home.html",
                metadata=metadata,
                error_messages=errors,
            ),
            400,
        )

    result = build_prediction_response(values)
    return render_template(
        "home.html",
        metadata=metadata,
        prediction=result,
        prediction_text=f"Estimated Property Value: {result['formatted_price']} ({result['prediction']:.2f}k)",
    )


load_artifacts()

if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
