"""
Reproducible ML training pipeline for the House Price Prediction project.

Fixes the deprecated sklearn `load_boston()` dependency by loading and caching
the historical Boston Housing dataset (506 records, 13 features) to
`data/boston_housing.csv`, trains and compares 5 regression models, saves the
best-performing model (`regmodel.pkl`) and scaler (`scaling.pkl`) at the repo
root for backward compatibility, and exports evaluation metrics, feature
statistics, and chart data to `models/model_metadata.json`.
"""

from __future__ import annotations

import json
import os
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "boston_housing.csv"
MODELS_DIR = BASE_DIR / "models"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
MODEL_PATH = BASE_DIR / "regmodel.pkl"
SCALER_PATH = BASE_DIR / "scaling.pkl"

FEATURE_ORDER = [
    "CRIM",
    "ZN",
    "INDUS",
    "CHAS",
    "NOX",
    "RM",
    "AGE",
    "DIS",
    "RAD",
    "TAX",
    "PTRATIO",
    "B",
    "LSTAT",
]

FEATURE_INFO: dict[str, dict[str, Any]] = {
    "RM": {
        "label": "Average Rooms",
        "group": "property",
        "unit": "rooms",
        "step": 0.1,
        "description": "Average number of rooms per dwelling.",
        "impact_hint": "higher",
    },
    "AGE": {
        "label": "Older Homes Share",
        "group": "property",
        "unit": "%",
        "step": 0.5,
        "description": "Proportion of owner-occupied units built prior to 1940.",
        "impact_hint": "lower",
    },
    "CHAS": {
        "label": "Charles Riverfront",
        "group": "property",
        "unit": "binary",
        "step": 1,
        "description": "1 if the tract borders the Charles River, 0 otherwise.",
        "impact_hint": "higher",
    },
    "CRIM": {
        "label": "Crime Rate",
        "group": "neighborhood",
        "unit": "per capita",
        "step": 0.05,
        "description": "Per capita crime rate by town.",
        "impact_hint": "lower",
    },
    "LSTAT": {
        "label": "Lower-Status Population",
        "group": "neighborhood",
        "unit": "%",
        "step": 0.1,
        "description": "Percentage of lower-status population in the tract.",
        "impact_hint": "lower",
    },
    "ZN": {
        "label": "Residential Zoning",
        "group": "neighborhood",
        "unit": "%",
        "step": 1.0,
        "description": "Proportion of residential land zoned for lots over 25,000 sq.ft.",
        "impact_hint": "higher",
    },
    "INDUS": {
        "label": "Industrial Area",
        "group": "neighborhood",
        "unit": "%",
        "step": 0.1,
        "description": "Proportion of non-retail business acres per town.",
        "impact_hint": "lower",
    },
    "PTRATIO": {
        "label": "Pupil-Teacher Ratio",
        "group": "location",
        "unit": "ratio",
        "step": 0.1,
        "description": "Student-to-teacher ratio by town (lower typically signals better schools).",
        "impact_hint": "lower",
    },
    "DIS": {
        "label": "Distance to Job Centers",
        "group": "location",
        "unit": "mi (weighted)",
        "step": 0.1,
        "description": "Weighted distances to five Boston employment centres.",
        "impact_hint": "mixed",
    },
    "RAD": {
        "label": "Highway Accessibility",
        "group": "location",
        "unit": "index",
        "step": 1,
        "description": "Index of accessibility to radial highways (1–24).",
        "impact_hint": "mixed",
    },
    "NOX": {
        "label": "Air Pollution (NOx)",
        "group": "location",
        "unit": "ppm/10",
        "step": 0.005,
        "description": "Nitric oxides concentration (parts per 10 million).",
        "impact_hint": "lower",
    },
    "TAX": {
        "label": "Property Tax Rate",
        "group": "finance",
        "unit": "per $10k",
        "step": 1,
        "description": "Full-value property tax rate per $10,000.",
        "impact_hint": "lower",
    },
    "B": {
        "label": "Demographic Index (B)",
        "group": "finance",
        "unit": "index",
        "step": 1,
        "description": "Historical 1970s census index 1000(Bk − 0.63)², retained strictly for compatibility with the original notebook.",
        "impact_hint": "mixed",
    },
}

# Curated realistic example profiles from the historical dataset ranges
PRESET_PROFILES = [
    {
        "id": "suburban",
        "name": "Suburban Family Home",
        "subtitle": "Balanced neighborhood, good schools",
        "values": {
            "CRIM": 0.08,
            "ZN": 22.0,
            "INDUS": 5.8,
            "CHAS": 0.0,
            "NOX": 0.45,
            "RM": 6.6,
            "AGE": 42.0,
            "DIS": 5.1,
            "RAD": 4.0,
            "TAX": 270.0,
            "PTRATIO": 16.5,
            "B": 392.0,
            "LSTAT": 6.8,
        },
    },
    {
        "id": "luxury",
        "name": "Riverfront Luxury",
        "subtitle": "Spacious home, Charles River view",
        "values": {
            "CRIM": 0.04,
            "ZN": 30.0,
            "INDUS": 3.4,
            "CHAS": 1.0,
            "NOX": 0.42,
            "RM": 7.8,
            "AGE": 28.0,
            "DIS": 4.4,
            "RAD": 3.0,
            "TAX": 240.0,
            "PTRATIO": 14.2,
            "B": 395.0,
            "LSTAT": 3.6,
        },
    },
    {
        "id": "starter",
        "name": "Starter Urban Home",
        "subtitle": "Compact city tract, higher density",
        "values": {
            "CRIM": 2.8,
            "ZN": 0.0,
            "INDUS": 18.1,
            "CHAS": 0.0,
            "NOX": 0.62,
            "RM": 5.8,
            "AGE": 85.0,
            "DIS": 2.3,
            "RAD": 12.0,
            "TAX": 480.0,
            "PTRATIO": 20.2,
            "B": 360.0,
            "LSTAT": 17.5,
        },
    },
]


def _normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names to uppercase FEATURE_ORDER + 'Price'."""
    renamed = {c: c.strip().upper() for c in df.columns}
    df = df.rename(columns=renamed)
    if "MEDV" in df.columns and "PRICE" not in df.columns:
        df = df.rename(columns={"MEDV": "PRICE"})
    if "TARGET" in df.columns and "PRICE" not in df.columns:
        df = df.rename(columns={"TARGET": "PRICE"})
    if "PRICE" not in df.columns:
        raise ValueError(f"Could not find target column in columns: {list(df.columns)}")
    missing = [c for c in FEATURE_ORDER if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    clean = df[FEATURE_ORDER + ["PRICE"]].copy()
    clean = clean.rename(columns={"PRICE": "Price"})
    for col in clean.columns:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
    clean = clean.dropna().reset_index(drop=True)
    return clean


def _load_from_cmu_statlib() -> pd.DataFrame:
    url = "http://lib.stat.cmu.edu/datasets/boston"
    raw_df = pd.read_csv(url, sep=r"\s+", skiprows=22, header=None)
    data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
    target = raw_df.values[1::2, 2]
    df = pd.DataFrame(data, columns=FEATURE_ORDER)
    df["Price"] = target
    return df


def load_dataset(save_cache: bool = True) -> pd.DataFrame:
    """Load Boston Housing dataset from local cache or reliable online mirrors."""
    if DATA_PATH.exists():
        return _normalize_dataframe(pd.read_csv(DATA_PATH))

    errors: list[str] = []

    # 1) Clean CSV mirror
    try:
        df = pd.read_csv("https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv")
        df = _normalize_dataframe(df)
        if save_cache:
            DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(DATA_PATH, index=False)
        return df
    except Exception as exc:
        errors.append(f"GitHub CSV mirror: {exc}")

    # 2) Original CMU StatLib source
    try:
        df = _load_from_cmu_statlib()
        if save_cache:
            DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(DATA_PATH, index=False)
        return df
    except Exception as exc:
        errors.append(f"CMU StatLib: {exc}")

    # 3) OpenML fallback
    try:
        from sklearn.datasets import fetch_openml

        openml = fetch_openml(name="boston", version=1, as_frame=True, parser="auto")
        df = openml.data.copy()
        df["Price"] = openml.target.astype(float)
        df = _normalize_dataframe(df)
        if save_cache:
            DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(DATA_PATH, index=False)
        return df
    except Exception as exc:
        errors.append(f"OpenML: {exc}")

    raise RuntimeError(
        "Failed to load Boston Housing dataset from local cache or remote sources:\n"
        + "\n".join(f" - {e}" for e in errors)
    )


def _compute_feature_importances(model: Any, feature_names: list[str]) -> list[dict[str, Any]]:
    if hasattr(model, "feature_importances_"):
        raw = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        raw = np.abs(np.asarray(model.coef_, dtype=float).ravel())
    else:
        raw = np.ones(len(feature_names), dtype=float)

    total = float(raw.sum()) or 1.0
    items = []
    for name, val in zip(feature_names, raw):
        items.append(
            {
                "feature": name,
                "label": FEATURE_INFO[name]["label"],
                "importance": round(float(val / total) * 100.0, 2),
            }
        )
    items.sort(key=lambda x: x["importance"], reverse=True)
    return items


def train_and_save() -> dict[str, Any]:
    """Train candidate models, evaluate, persist best model & metadata."""
    print("Loading Boston Housing dataset...")
    df = load_dataset(save_cache=True)
    print(f"Dataset loaded: {df.shape[0]} rows x {df.shape[1]} columns")

    X = df[FEATURE_ORDER]
    y = df["Price"].astype(float)

    # Match original notebook split for direct baseline comparison
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    candidates = [
        ("Linear Regression", LinearRegression()),
        ("Ridge Regression", Ridge(alpha=1.0)),
        ("Decision Tree", DecisionTreeRegressor(max_depth=6, min_samples_leaf=3, random_state=42)),
        (
            "Random Forest",
            RandomForestRegressor(
                n_estimators=250,
                max_depth=None,
                min_samples_leaf=1,
                random_state=42,
                n_jobs=-1,
            ),
        ),
        (
            "Gradient Boosting",
            GradientBoostingRegressor(
                n_estimators=250,
                learning_rate=0.06,
                max_depth=3,
                subsample=0.9,
                random_state=42,
            ),
        ),
    ]

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    results: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}
    predictions_map: dict[str, np.ndarray] = {}

    n_test = len(y_test)
    k_features = X_test.shape[1]

    for name, model in candidates:
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        fitted_models[name] = model
        predictions_map[name] = preds

        mae = float(mean_absolute_error(y_test, preds))
        mse = float(mean_squared_error(y_test, preds))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_test, preds))
        adj_r2 = float(1.0 - (1.0 - r2) * (n_test - 1) / (n_test - k_features - 1))

        # Leak-free 5-fold CV using Pipeline
        pipe = Pipeline([("scaler", StandardScaler()), ("model", type(model)(**model.get_params()))])
        cv_scores = cross_val_score(pipe, X, y, cv=cv, scoring="r2", n_jobs=-1)

        results.append(
            {
                "name": name,
                "r2": round(r2, 4),
                "adjusted_r2": round(adj_r2, 4),
                "rmse": round(rmse, 4),
                "mae": round(mae, 4),
                "mse": round(mse, 4),
                "cv_r2_mean": round(float(cv_scores.mean()), 4),
                "cv_r2_std": round(float(cv_scores.std()), 4),
            }
        )
        print(
            f"  {name:<20} | R2={r2:.4f} | Adj R2={adj_r2:.4f} | "
            f"RMSE={rmse:.3f} | MAE={mae:.3f} | CV R2={cv_scores.mean():.4f}"
        )

    results.sort(key=lambda item: item["r2"], reverse=True)
    best_result = results[0]
    best_name = best_result["name"]
    best_model = fitted_models[best_name]
    best_preds = predictions_map[best_name]

    # Save linear coefficients for directional factor impact explanation
    lr_model = fitted_models["Linear Regression"]
    linear_coefficients = {
        feat: round(float(coef), 4)
        for feat, coef in zip(FEATURE_ORDER, lr_model.coef_)
    }

    # Build feature metadata with real dataset statistics
    features_meta: dict[str, dict[str, Any]] = {}
    for feat in FEATURE_ORDER:
        col = df[feat].astype(float)
        meta = dict(FEATURE_INFO[feat])
        meta.update(
            {
                "key": feat,
                "min": round(float(col.min()), 4),
                "max": round(float(col.max()), 4),
                "mean": round(float(col.mean()), 4),
                "median": round(float(col.median()), 4),
                "std": round(float(col.std()), 4),
                "default": round(float(col.median()), 2) if feat != "CHAS" else 0,
            }
        )
        features_meta[feat] = meta

    # Keep test set points for scatter plot visualization
    scatter_points = [
        {"actual": round(float(a), 2), "predicted": round(float(p), 2)}
        for a, p in zip(y_test.values, best_preds)
    ]

    metadata = {
        "dataset": {
            "name": "Boston Housing Dataset",
            "rows": int(df.shape[0]),
            "features_count": len(FEATURE_ORDER),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "target_unit": "USD × 1,000 (1970s median home value)",
            "note": (
                "Historical benchmark dataset retained for compatibility with the original "
                "notebook. Values represent 1970s median owner-occupied home prices in $1,000s."
            ),
        },
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "best_model": best_result,
        "models": results,
        "feature_order": FEATURE_ORDER,
        "features": features_meta,
        "feature_importances": _compute_feature_importances(best_model, FEATURE_ORDER),
        "linear_coefficients": linear_coefficients,
        "target_stats": {
            "min": round(float(y.min()), 2),
            "max": round(float(y.max()), 2),
            "mean": round(float(y.mean()), 2),
            "median": round(float(y.median()), 2),
            "p25": round(float(y.quantile(0.25)), 2),
            "p75": round(float(y.quantile(0.75)), 2),
            "std": round(float(y.std()), 2),
        },
        "actual_vs_predicted": scatter_points,
        "presets": PRESET_PROFILES,
    }

    # Save artifacts
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(best_model, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nBest model selected: {best_name} (R2={best_result['r2']:.4f}, RMSE={best_result['rmse']:.3f})")
    print(f"Saved: {MODEL_PATH.name}, {SCALER_PATH.name}, models/{METADATA_PATH.name}")
    return metadata


if __name__ == "__main__":
    train_and_save()
