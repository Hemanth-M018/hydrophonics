"""Explicit, reproducible fault injection and rule-based sensor checks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def inject_fault(
    frame: pd.DataFrame,
    *,
    variable: str,
    fault_type: str,
    start_index: int,
    duration: int,
    severity: float,
    random_seed: int = 42,
    timestamps: pd.Series | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply one simulated fault to a copy; never modify the original inputs."""
    if variable not in frame or not pd.api.types.is_numeric_dtype(frame[variable]):
        raise ValueError(f"Fault variable '{variable}' must be an existing numeric column.")
    if fault_type not in {"dropout", "stuck", "spike", "drift"}:
        raise ValueError("Fault type must be dropout, stuck, spike, or drift.")
    if duration < 1 or start_index < 0 or start_index >= len(frame):
        raise ValueError("Fault start/duration must overlap at least one input row.")
    stop = min(start_index + duration, len(frame))
    output = frame.copy(deep=True)
    original = output[variable].to_numpy(dtype=float, copy=True)
    finite = original[np.isfinite(original)]
    if not len(finite):
        raise ValueError(f"Cannot inject a fault into '{variable}': it has no finite values.")
    rng = np.random.default_rng(random_seed)
    if fault_type == "dropout":
        output.loc[output.index[start_index:stop], variable] = np.nan
    elif fault_type == "stuck":
        value = float(original[max(0, start_index - 1)]) if np.isfinite(original[max(0, start_index - 1)]) else float(np.nanmedian(finite))
        output.loc[output.index[start_index:stop], variable] = value
    elif fault_type == "spike":
        scale = float(np.nanstd(finite))
        if scale == 0:
            raise ValueError("Cannot scale a spike: the selected variable has zero variance.")
        row = start_index
        output.loc[output.index[row], variable] = original[row] + float(severity) * scale * rng.choice([-1, 1])
        stop = row + 1
    else:
        scale = float(np.nanstd(finite))
        if scale == 0:
            raise ValueError("Cannot scale drift: the selected variable has zero variance.")
        offsets = np.linspace(0.0, float(severity) * scale, stop - start_index, endpoint=True)
        output.loc[output.index[start_index:stop], variable] = original[start_index:stop] + offsets
    return output, {
        "simulated": True,
        "fault_type": fault_type,
        "variable": variable,
        "start_row_index": int(start_index),
        "end_row_index_exclusive": int(stop),
        "start_time": _series_time(timestamps, start_index) or _row_time(frame, start_index),
        "end_time": _series_time(timestamps, stop - 1) or _row_time(frame, stop - 1),
        "severity": float(severity),
        "seed": int(random_seed),
        "note": "Fault injected into a copy of supplied data; not a naturally observed fault.",
    }


def rule_based_checks(
    frame: pd.DataFrame,
    variables: list[str],
    *,
    abrupt_spike_zscore: float = 4.0,
    stuck_minimum_repeats: int = 5,
    bounds: dict[str, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Flag missing, constant runs, configured range violations and large jumps."""
    flags: list[dict[str, Any]] = []
    bounds = bounds or {}
    for variable in variables:
        if variable not in frame or not pd.api.types.is_numeric_dtype(frame[variable]):
            continue
        values = pd.to_numeric(frame[variable], errors="coerce")
        for index in values[values.isna()].index:
            flags.append({"row_index": int(frame.index.get_loc(index)), "variable": variable, "check": "missing", "value": None})
        if variable in bounds:
            low, high = bounds[variable]
            for index in values[(values < low) | (values > high)].index:
                flags.append({"row_index": int(frame.index.get_loc(index)), "variable": variable, "check": "out_of_range", "value": float(values.loc[index])})
        median = values.median()
        scale = float((values - median).abs().median() * 1.4826)
        if not np.isfinite(scale) or scale == 0:
            scale = float(values.std())
        if np.isfinite(scale) and scale > 0:
            jumps = values.diff().abs() > abrupt_spike_zscore * scale
            for index in values[jumps.fillna(False)].index:
                flags.append({"row_index": int(frame.index.get_loc(index)), "variable": variable, "check": "abrupt_spike", "value": float(values.loc[index])})
        equal = values.eq(values.shift())
        runs = (equal != equal.shift()).cumsum()
        for _, run in values.groupby(runs):
            if len(run) >= stuck_minimum_repeats and run.notna().all() and run.nunique() == 1:
                for index in run.index:
                    flags.append({"row_index": int(frame.index.get_loc(index)), "variable": variable, "check": "stuck_run_candidate", "value": float(run.iloc[0])})
    return pd.DataFrame(flags, columns=["row_index", "variable", "check", "value"])


def _row_time(frame: pd.DataFrame, index: int) -> str | None:
    for column in frame.columns:
        if str(column).strip().lower() in {"timestamp", "datetime", "date_time", "time", "date"}:
            value = pd.to_datetime(frame.iloc[index][column], errors="coerce")
            return value.isoformat() if pd.notna(value) else None
    return None


def _series_time(timestamps: pd.Series | None, index: int) -> str | None:
    if timestamps is None or index >= len(timestamps):
        return None
    value = pd.to_datetime(timestamps.iloc[index], errors="coerce")
    return value.isoformat() if pd.notna(value) else None


def causal_median_filter(
    values: pd.Series,
    *,
    window: int = 3,
    initial_value: float | None = None,
) -> pd.Series:
    """Apply a trailing median filter without looking at future observations."""
    if window < 1:
        raise ValueError("Filter window must be at least one observation.")
    filtered = values.rolling(window=window, min_periods=1).median()
    return filtered.fillna(initial_value)
