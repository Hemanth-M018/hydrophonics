"""Leakage-aware temporal feature construction and data splitting."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from .validation import detect_schema


def prepare_one_step_forecast(
    frame: pd.DataFrame, target: str
) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict[str, Any]]:
    """Predict each group's next observed target from current/past values only."""
    schema = detect_schema(frame)
    timestamp_column = schema["timestamp"]
    group_columns = [column for column in (schema["plant_id"], schema["cycle_id"]) if column]
    if not timestamp_column or not group_columns:
        raise ValueError("Forecasting requires timestamp and plant_id or cycle_id columns.")
    if target not in frame.columns or not pd.api.types.is_numeric_dtype(frame[target]):
        raise ValueError(f"Forecast target '{target}' must be an existing numeric column.")
    numeric_columns = [
        column for column in frame.select_dtypes(include="number").columns
        if column != target and column not in schema["growth_columns"]
    ]
    ordered = frame.copy()
    ordered[timestamp_column] = pd.to_datetime(ordered[timestamp_column], errors="coerce")
    ordered = ordered.dropna(subset=[timestamp_column, *group_columns]).sort_values([*group_columns, timestamp_column])
    rows_missing_time_or_group = int(len(frame) - len(ordered))
    duplicate_keys = [*group_columns, timestamp_column]
    if ordered.duplicated(duplicate_keys).any():
        raise ValueError(
            "Duplicate timestamps within the same plant/cycle make the next observation ambiguous. "
            "Resolve these records explicitly before forecasting."
        )
    groups = ordered.groupby(group_columns, sort=False, dropna=True)
    current_target = groups[target].shift(0)
    next_target = groups[target].shift(-1)
    features = ordered[numeric_columns].copy()
    features[f"{target}__current"] = current_target
    valid = next_target.notna() & current_target.notna()
    if not features.shape[1]:
        raise ValueError("No current numeric measurements are available as forecast features.")
    return (
        features.loc[valid].reset_index(drop=True),
        next_target.loc[valid].reset_index(drop=True),
        ordered.loc[valid, group_columns].astype(str).apply(
            lambda row: json.dumps(row.tolist()), axis=1
        ).reset_index(drop=True),
        {
            "group_column": " + ".join(group_columns),
            "timestamp_column": timestamp_column,
            "feature_time": "current row",
            "target_time": "next observed row for the same plant/cycle",
            "rows_without_next_target_dropped": int((~valid).sum()),
            "rows_missing_time_or_group_dropped": rows_missing_time_or_group,
            "feature_timestamps": ordered.loc[valid, timestamp_column].reset_index(drop=True),
            "target_timestamps": groups[timestamp_column].shift(-1).loc[valid].reset_index(drop=True),
            "preprocessing_decisions": [
                f"Sort by {', '.join(group_columns)} and {timestamp_column}; forecast the next observed target within each group.",
                f"Drop {rows_missing_time_or_group} rows without a valid timestamp or group identifier.",
                f"Drop {int((~valid).sum())} rows with a missing current target or no subsequent observed target in their group.",
                "Use only current-row sensor values and the current target as features; no future target values are features.",
                "Fit median imputation separately inside each training model pipeline.",
                "No normalization or feature selection is applied.",
            ],
        },
    )


def split_indices(
    groups: pd.Series,
    feature_timestamps: pd.Series | None = None,
    target_timestamps: pd.Series | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Split by prediction time and exclude labels not yet observed at each cutoff."""
    groups = groups.reset_index(drop=True)
    indices = np.arange(len(groups))
    if feature_timestamps is None:
        raise ValueError("Feature timestamps are required for chronological evaluation.")
    feature_times = pd.to_datetime(feature_timestamps, errors="coerce").reset_index(drop=True)
    target_times = (
        pd.to_datetime(target_timestamps, errors="coerce").reset_index(drop=True)
        if target_timestamps is not None else feature_times
    )
    if len(groups) != len(feature_times) or len(groups) != len(target_times):
        raise ValueError("Group identifiers and timestamps must have the same number of rows.")
    grouped = pd.DataFrame({
        "group": groups,
        "feature_time": feature_times,
        "target_time": target_times,
    }).dropna(subset=["group", "feature_time", "target_time"])
    ranges = grouped.groupby("group", sort=False).agg(
        feature_min=("feature_time", "min"),
        feature_max=("feature_time", "max"),
        target_max=("target_time", "max"),
    ).sort_values("feature_min")
    if len(ranges) >= 3:
        group_ranges_do_not_overlap = bool(
            (ranges["target_max"].iloc[:-1].to_numpy() < ranges["feature_min"].iloc[1:].to_numpy()).all()
        )
        if group_ranges_do_not_overlap:
            ordered_groups = ranges.index.to_numpy()
            train_end = max(1, int(len(ordered_groups) * 0.6))
            validation_end = max(train_end + 1, int(len(ordered_groups) * 0.8))
            validation_end = min(validation_end, len(ordered_groups) - 1)
            train_groups = ordered_groups[:train_end]
            validation_groups = ordered_groups[train_end:validation_end]
            test_groups = ordered_groups[validation_end:]
            train = np.flatnonzero(groups.isin(train_groups).to_numpy())
            validation = np.flatnonzero(groups.isin(validation_groups).to_numpy())
            test = np.flatnonzero(groups.isin(test_groups).to_numpy())
            if len(train) and len(validation) and len(test):
                return train, validation, test, "chronological full-group holdout (non-overlapping plant/cycle time ranges)"
    valid_times = feature_times.dropna().sort_values().drop_duplicates().reset_index(drop=True)
    if len(valid_times) < 3:
        raise ValueError("At least three distinct feature timestamps are required for chronological train/validation/test splits.")
    train_end = max(1, int(len(valid_times) * 0.6))
    test_start = max(train_end + 1, int(len(valid_times) * 0.8))
    test_start = min(test_start, len(valid_times) - 1)
    validation_start_time = valid_times.iloc[train_end]
    test_start_time = valid_times.iloc[test_start]
    train = np.flatnonzero(((feature_times < validation_start_time) & (target_times < validation_start_time)).to_numpy())
    validation = np.flatnonzero((
        (feature_times >= validation_start_time)
        & (feature_times < test_start_time)
        & (target_times < test_start_time)
    ).to_numpy())
    test = np.flatnonzero((feature_times >= test_start_time).to_numpy())
    if not len(train) or not len(validation) or not len(test):
        raise ValueError("Insufficient timestamp coverage for non-empty chronological train, validation, and test splits.")
    return train, validation, test, "global chronological 60/20/20 time cutoffs; tied timestamps stay together (groups may overlap)"


def prepare_test_measurements(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, str, int]:
    """Create time-safe train/test sensor rows for fault simulations without growth targets."""
    schema = detect_schema(frame)
    timestamp_column = schema["timestamp"]
    group_columns = [column for column in (schema["plant_id"], schema["cycle_id"]) if column]
    if not timestamp_column or not group_columns:
        raise ValueError("Fault experiments require timestamp and plant_id or cycle_id columns.")
    ordered = frame.copy()
    ordered[timestamp_column] = pd.to_datetime(ordered[timestamp_column], errors="coerce")
    ordered = ordered.dropna(subset=[timestamp_column, *group_columns]).reset_index(drop=True)
    rows_dropped_missing_time_or_group = int(len(frame) - len(ordered))
    groups = ordered[group_columns].astype(str).apply(
        lambda row: json.dumps(row.tolist()), axis=1
    )
    train_idx, _, test_idx, split_method = split_indices(groups, ordered[timestamp_column])
    train_rows = ordered.iloc[train_idx].reset_index(drop=True)
    test_rows = ordered.iloc[test_idx].copy()
    group_ids = groups.iloc[test_idx]
    sort_columns = [*group_columns, timestamp_column]
    order = test_rows.sort_values(sort_columns).index
    test_rows = test_rows.loc[order].reset_index(drop=True)
    group_ids = group_ids.loc[order].reset_index(drop=True)
    return train_rows, test_rows, group_ids, split_method, rows_dropped_missing_time_or_group
