"""Image-derived canopy proxy and transparent cross-modal review flags."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError


def extract_image_features(
    image_records: pd.DataFrame,
    *,
    max_images: int = 5000,
) -> pd.DataFrame:
    """Calculate a basic green-pixel fraction; this is not calibrated leaf area."""
    records: list[dict[str, Any]] = []
    for record in image_records.head(max_images).to_dict("records"):
        path = Path(str(record["image_path"]))
        try:
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
                red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
                mask = (green > red * 1.08) & (green > blue * 1.03) & (green > 35)
                fraction = float(mask.mean())
        except (OSError, UnidentifiedImageError) as error:
            records.append({
                **record,
                "green_pixel_fraction": np.nan,
                "image_error": str(error),
            })
            continue
        records.append({
            **record,
            "green_pixel_fraction": fraction,
            "image_error": None,
        })
    return pd.DataFrame(records)


def cross_modal_flags(
    sensors: pd.DataFrame,
    image_features: pd.DataFrame,
    *,
    timestamp_column: str,
    plant_column: str,
    sensor_columns: list[str],
    growth_target: str,
    tolerance_hours: float = 24,
    change_threshold: float = 0.5,
) -> pd.DataFrame:
    """Compare normalized changes at matched plant/time points; flags are review leads."""
    required = {timestamp_column, plant_column, growth_target}
    if not required.issubset(sensors.columns):
        raise ValueError("Cross-modal comparison requires timestamp, plant, and numeric growth target columns.")
    if not {"timestamp", "plant_id", "green_pixel_fraction"}.issubset(image_features.columns):
        raise ValueError("Image records need parsed plant IDs and timestamps.")
    left = sensors.copy()
    left[timestamp_column] = pd.to_datetime(left[timestamp_column], errors="coerce")
    image = image_features.copy()
    image["timestamp"] = pd.to_datetime(image["timestamp"], errors="coerce")
    left = left.dropna(subset=[timestamp_column, plant_column, growth_target])
    image = image.dropna(subset=["timestamp", "plant_id", "green_pixel_fraction"])
    rows = []
    tolerance = pd.Timedelta(hours=tolerance_hours)
    for plant, plant_sensors in left.groupby(plant_column):
        plant_images = image[image["plant_id"].astype(str) == str(plant)].sort_values("timestamp")
        if plant_images.empty:
            continue
        combined = pd.merge_asof(
            plant_sensors.sort_values(timestamp_column),
            plant_images,
            left_on=timestamp_column,
            right_on="timestamp",
            direction="nearest",
            tolerance=tolerance,
        )
        combined = combined.dropna(subset=["green_pixel_fraction"])
        if len(combined) < 2:
            continue
        image_change = combined["green_pixel_fraction"].pct_change()
        growth_change = pd.to_numeric(combined[growth_target], errors="coerce").pct_change()
        sensor_change = pd.Series(0.0, index=combined.index)
        for column in sensor_columns:
            if column not in combined or not pd.api.types.is_numeric_dtype(combined[column]):
                continue
            change = pd.to_numeric(combined[column], errors="coerce").pct_change().replace([np.inf, -np.inf], np.nan)
            scale = change.abs().median()
            normalized = change / (scale if scale and np.isfinite(scale) else 1.0)
            sensor_change = pd.concat([sensor_change, normalized.abs()], axis=1).max(axis=1)
        for index in combined.index[1:]:
            sensor_signal = float(sensor_change.loc[index]) if pd.notna(sensor_change.loc[index]) else 0.0
            image_signal = float(image_change.loc[index]) if pd.notna(image_change.loc[index]) else 0.0
            growth_signal = float(growth_change.loc[index]) if pd.notna(growth_change.loc[index]) else 0.0
            if sensor_signal >= change_threshold and abs(image_signal) < change_threshold and abs(growth_signal) < change_threshold:
                flag = "sensor change without image/growth change"
                evidence = min(1.0, sensor_signal / max(change_threshold * 2, 1e-9))
            elif abs(image_signal) >= change_threshold and sensor_signal < change_threshold:
                flag = "image-derived change without sensor change"
                evidence = min(1.0, abs(image_signal) / max(change_threshold * 2, 1e-9))
            else:
                continue
            rows.append({
                "plant_id": str(plant),
                "timestamp": combined.loc[index, timestamp_column],
                "flag": flag,
                "sensor_relative_change_score": sensor_signal,
                "image_green_fraction_relative_change": image_signal,
                "growth_target_relative_change": growth_signal,
                "heuristic_evidence_score": float(evidence),
                "evidence_note": "Heuristic change score only; not calibrated confidence and not proof of fault or stress.",
            })
    return pd.DataFrame(rows)
