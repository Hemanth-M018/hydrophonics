"""Transparent next-observation forecasting baselines."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)

from .models import build_classification_models, build_regression_models
from .preprocessing import prepare_one_step_forecast, split_indices
from .validation import detect_schema


def evaluate_forecast(
    frame: pd.DataFrame,
    target: str,
    *,
    random_seed: int = 42,
    interval_coverage: float = 0.9,
    distance_quantile: float = 0.99,
) -> dict[str, Any]:
    """Evaluate persistence, linear and random forest baselines on held-out data."""
    if not 0 < interval_coverage < 1:
        raise ValueError("Prediction interval coverage must be between 0 and 1.")
    features, y, groups, preparation = prepare_one_step_forecast(frame, target)
    feature_times = preparation["feature_timestamps"]
    target_times = preparation["target_timestamps"]
    train_idx, val_idx, test_idx, split_method = split_indices(groups, feature_times, target_times)
    methods = build_regression_models(random_seed)
    results: list[dict[str, Any]] = []
    fitted_models = {}
    y_array = y.to_numpy(dtype=float)
    for name, model in methods.items():
        model.fit(features.iloc[train_idx], y_array[train_idx])
        validation_prediction = model.predict(features.iloc[val_idx])
        test_prediction = model.predict(features.iloc[test_idx])
        residuals = np.abs(y_array[val_idx] - validation_prediction)
        radius = float(np.quantile(residuals, interval_coverage, method="higher"))
        in_interval = (y_array[test_idx] >= test_prediction - radius) & (y_array[test_idx] <= test_prediction + radius)
        imputer = model.named_steps["simpleimputer"]
        train_values = imputer.transform(features.iloc[train_idx])
        test_values = imputer.transform(features.iloc[test_idx])
        center = np.mean(train_values, axis=0)
        scale = np.std(train_values, axis=0)
        scale[~np.isfinite(scale) | (scale == 0)] = 1.0
        train_distances = np.sqrt(np.mean(((train_values - center) / scale) ** 2, axis=1))
        distance = np.sqrt(np.mean(((test_values - center) / scale) ** 2, axis=1))
        support_limit = float(np.nanquantile(train_distances, distance_quantile)) if len(train_distances) else float("inf")
        abstain = ~np.isfinite(distance) | (distance > support_limit)
        mae = float(mean_absolute_error(y_array[test_idx], test_prediction))
        rmse = float(np.sqrt(mean_squared_error(y_array[test_idx], test_prediction)))
        accepted = ~abstain
        accepted_mae = float(mean_absolute_error(y_array[test_idx][accepted], test_prediction[accepted])) if accepted.any() else None
        accepted_rmse = float(np.sqrt(mean_squared_error(y_array[test_idx][accepted], test_prediction[accepted]))) if accepted.any() else None
        results.append({
            "model": name,
            "mae": mae,
            "rmse": rmse,
            "test_samples": int(len(test_idx)),
            "validation_samples": int(len(val_idx)),
            "train_samples": int(len(train_idx)),
            "split_method": split_method,
            "interval_nominal_coverage": interval_coverage,
            "interval_empirical_coverage": float(np.mean(in_interval)),
            "interval_mean_width": float(2 * radius),
            "interval_radius": radius,
            "abstained_test_predictions": int(abstain.sum()),
            "accepted_test_samples": int(accepted.sum()),
            "accepted_mae": accepted_mae,
            "accepted_rmse": accepted_rmse,
            "abstention_rule": f"abstain when standardized-scale distance proxy exceeds training {distance_quantile:.0%} quantile",
            "test_predictions": test_prediction,
            "test_actual": y_array[test_idx],
            "test_interval_low": test_prediction - radius,
            "test_interval_high": test_prediction + radius,
            "test_abstain": abstain,
        })
        fitted_models[name] = model
    persistence_predictions = features.iloc[test_idx][f"{target}__current"].to_numpy(dtype=float)
    persistence_residual = np.abs(y_array[val_idx] - features.iloc[val_idx][f"{target}__current"].to_numpy(dtype=float))
    persistence_radius = float(np.quantile(persistence_residual, interval_coverage, method="higher"))
    persistence_in_interval = (
        (y_array[test_idx] >= persistence_predictions - persistence_radius)
        & (y_array[test_idx] <= persistence_predictions + persistence_radius)
    )
    results.insert(0, {
        "model": "Persistence (last observed value)",
        "mae": float(mean_absolute_error(y_array[test_idx], persistence_predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_array[test_idx], persistence_predictions))),
        "train_samples": int(len(train_idx)),
        "validation_samples": int(len(val_idx)),
        "test_samples": int(len(test_idx)),
        "split_method": split_method,
        "interval_nominal_coverage": interval_coverage,
        "interval_empirical_coverage": float(np.mean(persistence_in_interval)),
        "interval_mean_width": float(2 * persistence_radius),
        "interval_radius": persistence_radius,
        "abstained_test_predictions": 0,
        "accepted_test_samples": int(len(test_idx)),
        "accepted_mae": float(mean_absolute_error(y_array[test_idx], persistence_predictions)),
        "accepted_rmse": float(np.sqrt(mean_squared_error(y_array[test_idx], persistence_predictions))),
        "abstention_rule": "none: baseline comparison only",
        "test_predictions": persistence_predictions,
        "test_actual": y_array[test_idx],
        "test_interval_low": persistence_predictions - persistence_radius,
        "test_interval_high": persistence_predictions + persistence_radius,
        "test_abstain": np.zeros(len(test_idx), dtype=bool),
    })
    return {
        "target": target,
        "preparation": preparation,
        "split_method": split_method,
        "split_counts": {"train": int(len(train_idx)), "validation": int(len(val_idx)), "test": int(len(test_idx))},
        "results": results,
        "models": fitted_models,
        "test_group_ids": groups.iloc[test_idx].to_numpy(),
        "test_timestamps": feature_times.iloc[test_idx].reset_index(drop=True),
        "test_target_timestamps": target_times.iloc[test_idx].reset_index(drop=True),
        "test_feature_rows": features.iloc[test_idx].reset_index(drop=True),
        "train_feature_medians": features.iloc[train_idx].median(numeric_only=True).to_dict(),
        "versions": _package_versions(),
        "random_seed": random_seed,
        "interval_method": f"absolute validation residual quantile ({interval_coverage:.0%} nominal coverage); empirical coverage is reported on test data",
        "decision_log": preparation["preprocessing_decisions"],
    }


def evaluate_classification(
    frame: pd.DataFrame,
    label: str,
    *,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Evaluate native categorical labels with time/group-aware held-out baselines."""
    schema = detect_schema(frame)
    timestamp_column = schema["timestamp"]
    group_column = schema["plant_id"] or schema["cycle_id"]
    if not timestamp_column or not group_column:
        raise ValueError("Classification requires timestamp and plant_id or cycle_id columns.")
    if label not in frame.columns:
        raise ValueError(f"Classification label '{label}' is not present in the input.")
    feature_columns = schema["sensor_columns"]
    if not feature_columns:
        raise ValueError("Classification requires at least one numeric sensor variable.")
    data = frame[[timestamp_column, *[column for column in (schema["plant_id"], schema["cycle_id"]) if column], label, *feature_columns]].copy()
    input_rows = len(data)
    data[timestamp_column] = pd.to_datetime(data[timestamp_column], errors="coerce")
    data = data.dropna(subset=[timestamp_column, group_column, label]).reset_index(drop=True)
    y = data[label].astype(str)
    if y.nunique() < 2:
        raise ValueError("The selected label has fewer than two observed classes; classification is unsupported.")
    group_columns = [column for column in (schema["plant_id"], schema["cycle_id"]) if column]
    group_ids = data[group_columns].astype(str).apply(lambda row: json.dumps(row.tolist()), axis=1)
    train_idx, val_idx, test_idx, split_method = split_indices(
        group_ids, data[timestamp_column], data[timestamp_column]
    )
    model_train_idx = np.concatenate([train_idx, val_idx])
    if y.iloc[model_train_idx].nunique() < 2:
        raise ValueError("The training period contains fewer than two label classes; no classifier was fit.")
    x = data[feature_columns]
    models = {
        "Majority-class baseline": DummyClassifier(strategy="most_frequent"),
        **build_classification_models(random_seed),
    }
    results = []
    fitted_models = {}
    for name, model in models.items():
        model.fit(x.iloc[model_train_idx], y.iloc[model_train_idx])
        predicted = model.predict(x.iloc[test_idx])
        results.append({
            "model": name,
            "precision_macro": float(precision_score(y.iloc[test_idx], predicted, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y.iloc[test_idx], predicted, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y.iloc[test_idx], predicted, average="macro", zero_division=0)),
            "train_samples": int(len(model_train_idx)),
            "fit_samples": int(len(model_train_idx)),
            "training_period_samples": int(len(train_idx)),
            "validation_samples": int(len(val_idx)),
            "test_samples": int(len(test_idx)),
            "split_method": split_method,
            "test_actual": y.iloc[test_idx].to_numpy(),
            "test_predictions": predicted,
        })
        fitted_models[name] = model
    return {
        "label": label,
        "classes": sorted(y.unique().tolist()),
        "split_method": split_method,
        "split_counts": {"train_and_validation": int(len(model_train_idx)), "test": int(len(test_idx))},
        "results": results,
        "models": fitted_models,
        "feature_columns": feature_columns,
        "rows_dropped_missing_label_or_identifier_or_timestamp": int(input_rows - len(data)),
        "preprocessing_decisions": [
            f"Drop {input_rows - len(data)} rows missing a timestamp, grouping identifier, or native label.",
            "Median-impute numeric sensor features using training-period values only.",
            "Use only sensor features from the label timestamp; no future row features are used.",
        ],
        "random_seed": random_seed,
        "versions": _package_versions(),
    }


def _package_versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version
    versions = {}
    for package in ("pandas", "numpy", "scikit-learn", "Pillow", "streamlit", "openpyxl"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not installed"
    return versions
