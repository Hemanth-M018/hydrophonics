"""Dataset schema inspection and research-readiness assessment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

TIMESTAMP_NAMES = {"timestamp", "datetime", "date_time", "time", "date"}
PLANT_NAMES = {"plant_id", "plant", "plantid"}
CYCLE_NAMES = {"cycle_id", "cycle", "cultivation_cycle", "batch_id"}
GROWTH_NAME_HINTS = ("growth", "height", "biomass", "leaf_area", "canopy", "yield", "weight")
STRESS_NAME_HINTS = ("stress", "disease", "event", "condition", "treatment")
FAULT_NAME_HINTS = ("fault", "sensor_error", "anomaly_label", "failure")


def _column_by_alias(columns: list[Any], aliases: set[str]) -> str | None:
    for column in columns:
        if str(column).strip().lower() in aliases:
            return str(column)
    return None


def detect_schema(frame: pd.DataFrame) -> dict[str, Any]:
    """Infer likely identifiers and targets from names, not from invented labels."""
    columns = [str(column) for column in frame.columns]
    timestamp = _column_by_alias(columns, TIMESTAMP_NAMES)
    plant = _column_by_alias(columns, PLANT_NAMES)
    cycle = _column_by_alias(columns, CYCLE_NAMES)
    numeric = frame.select_dtypes(include="number").columns.astype(str).tolist()
    growth = [column for column in columns if any(hint in column.lower() for hint in GROWTH_NAME_HINTS)]
    stresses = [column for column in columns if any(hint in column.lower() for hint in STRESS_NAME_HINTS)]
    faults = [column for column in columns if any(hint in column.lower() for hint in FAULT_NAME_HINTS)]
    excluded = {timestamp, plant, cycle, *growth, *stresses, *faults}
    sensors = [column for column in numeric if column not in excluded]
    return {
        "timestamp": timestamp,
        "plant_id": plant,
        "cycle_id": cycle,
        "numeric_columns": numeric,
        "growth_columns": growth,
        "stress_columns": stresses,
        "fault_columns": faults,
        "sensor_columns": sensors,
    }


def audit_dataset(
    frame: pd.DataFrame,
    *,
    source_name: str,
    image_records: pd.DataFrame | None = None,
    image_alignment_tolerance_hours: float = 24,
) -> dict[str, Any]:
    """Summarize supplied records and state which research questions they support."""
    images = image_records if image_records is not None else pd.DataFrame()
    schema = detect_schema(frame)
    timestamp_column = schema["timestamp"]
    timestamps = pd.to_datetime(frame[timestamp_column], errors="coerce") if timestamp_column else pd.Series(dtype="datetime64[ns]")
    valid_times = timestamps.dropna()
    group_columns = [column for column in (schema["plant_id"], schema["cycle_id"]) if column]
    group_column = " + ".join(group_columns) if group_columns else None
    duplicate_keys = [*group_columns, timestamp_column] if timestamp_column else []
    if duplicate_keys:
        duplicate_mask = frame.assign(**{timestamp_column: timestamps}).duplicated(duplicate_keys, keep=False)
        duplicate_count = int((duplicate_mask & timestamps.notna()).sum())
    else:
        duplicate_count = 0
    group_count = int(frame[group_columns].dropna().drop_duplicates().shape[0]) if group_columns else 0
    image_count = len(images)
    usable_images = int(images["timestamp"].notna().sum()) if "timestamp" in images.columns else 0
    image_plant_ids = set(images["plant_id"].dropna().astype(str)) if "plant_id" in images.columns else set()
    sensor_plant_ids = set(frame[schema["plant_id"]].dropna().astype(str)) if schema["plant_id"] else set()
    image_plants = len(image_plant_ids)
    shared_plant_ids = image_plant_ids.intersection(sensor_plant_ids)
    has_target = any(
        column in frame.columns and pd.api.types.is_numeric_dtype(frame[column])
        for column in schema["growth_columns"]
    )
    fault_labels_available = any(
        column in frame and frame[column].notna().any()
        for column in schema["fault_columns"]
    )
    stress_labels_available = any(
        column in frame and frame[column].notna().any()
        for column in schema["stress_columns"]
    )
    classification_label_candidates = [
        column for column in [*schema["fault_columns"], *schema["stress_columns"]]
        if column in frame and frame[column].dropna().nunique() >= 2
    ]
    classification_supported = bool(
        timestamp_column and group_column and schema["sensor_columns"] and classification_label_candidates
    )
    image_file_records = []
    for record in images.to_dict("records"):
        stamp = record.get("timestamp")
        image_file_records.append({
            "image_path": str(record.get("image_path", "")),
            "plant_id": str(record.get("plant_id")) if pd.notna(record.get("plant_id")) else None,
            "timestamp": stamp.isoformat() if hasattr(stamp, "isoformat") and pd.notna(stamp) else None,
            "filename_timestamp_parsed": bool(record.get("filename_timestamp_parsed", False)),
        })
    image_growth_alignment_possible = bool(
        image_count and usable_images and schema["plant_id"] and shared_plant_ids and has_target
    )
    sensor_image_alignment_possible = False
    if image_growth_alignment_possible and timestamp_column and valid_times.size and shared_plant_ids:
        sensor_times = pd.DataFrame({
            "plant_id": frame[schema["plant_id"]].astype(str),
            "timestamp": timestamps,
        }).dropna(subset=["timestamp"])
        image_times = pd.DataFrame({
            "plant_id": images["plant_id"].astype(str),
            "timestamp": pd.to_datetime(images["timestamp"], errors="coerce"),
        }).dropna(subset=["timestamp"])
        for plant_id in shared_plant_ids:
            left = sensor_times[sensor_times["plant_id"] == plant_id].sort_values("timestamp")
            right = image_times[image_times["plant_id"] == plant_id].sort_values("timestamp")
            if left.empty or right.empty:
                continue
            nearest = pd.merge_asof(
                left, right, on="timestamp", direction="nearest",
                tolerance=pd.Timedelta(hours=image_alignment_tolerance_hours), suffixes=("_sensor", "_image"),
            )
            if nearest["plant_id_image"].notna().any():
                sensor_image_alignment_possible = True
                break
    missing = {str(column): int(count) for column, count in frame.isna().sum().items()}
    dtypes = {str(column): str(dtype) for column, dtype in frame.dtypes.items()}
    data_profiles = []
    for column in frame.columns:
        if pd.api.types.is_numeric_dtype(frame[column]):
            data_profiles.append({
                "column": str(column),
                "dtype": dtypes[str(column)],
                "missing": missing[str(column)],
                "unique_values": int(frame[column].nunique(dropna=True)),
                "minimum": float(frame[column].min()) if frame[column].notna().any() else None,
                "maximum": float(frame[column].max()) if frame[column].notna().any() else None,
            })
        else:
            data_profiles.append({
                "column": str(column),
                "dtype": dtypes[str(column)],
                "missing": missing[str(column)],
                "unique_values": int(frame[column].nunique(dropna=True)),
            })
    split_support = (
        "chronological group holdout when group time ranges do not overlap; otherwise global chronological timestamp holdout"
        if group_count else "not supported: plant/cycle ID missing"
    )
    forecasting_supported = bool(
        timestamp_column and group_column and schema["sensor_columns"] and has_target and not duplicate_count
    )
    reasons = []
    if not timestamp_column:
        reasons.append("A timestamp column is required for temporal alignment and forecasting.")
    if not group_column:
        reasons.append("A plant_id or cycle_id column is required to avoid adjacent-row leakage.")
    if not schema["sensor_columns"]:
        reasons.append("No numeric sensor columns were identified.")
    if not has_target:
        reasons.append("No numeric growth/measurement target was identified by column name.")
    if duplicate_count:
        reasons.append("Duplicate timestamps within a plant/cycle must be explicitly resolved before forecasting.")
    if group_count < 3:
        reasons.append("Fewer than three distinct groups: this dataset cannot assess generalization to entirely unseen plants/cycles.")
    return {
        "source_name": source_name,
        "rows": int(len(frame)),
        "columns": [str(column) for column in frame.columns],
        "column_profiles": data_profiles,
        "missing_values": missing,
        "duplicate_timestamp_rows": duplicate_count,
        "timestamp_column": timestamp_column,
        "timestamp_valid_rows": int(valid_times.size),
        "timestamp_min": valid_times.min().isoformat() if valid_times.size else None,
        "timestamp_max": valid_times.max().isoformat() if valid_times.size else None,
        "plant_id_column": schema["plant_id"],
        "cycle_id_column": schema["cycle_id"],
        "plant_count": int(frame[schema["plant_id"]].nunique(dropna=True)) if schema["plant_id"] else 0,
        "cycle_count": int(frame[schema["cycle_id"]].nunique(dropna=True)) if schema["cycle_id"] else 0,
        "group_count_for_split": group_count,
        "group_column_for_split": group_column,
        "sensor_variables": schema["sensor_columns"],
        "numeric_variables": schema["numeric_columns"],
        "growth_target_candidates": schema["growth_columns"],
        "stress_label_candidates": schema["stress_columns"],
        "fault_label_candidates": schema["fault_columns"],
        "images_found": image_count,
        "images_with_timestamp": usable_images,
        "images_with_plant_id": int(image_plants),
        "image_file_records": image_file_records,
        "sensor_image_growth_alignment_possible": sensor_image_alignment_possible,
        "image_growth_module_enabled": image_growth_alignment_possible,
        "faults_naturally_labeled": fault_labels_available,
        "stress_events_labeled": stress_labels_available,
        "classification_label_candidates": classification_label_candidates,
        "classification_supported": classification_supported,
        "fault_classification_supported": bool(
            classification_supported
            and any(column in classification_label_candidates for column in schema["fault_columns"])
        ),
        "forecasting_supported": forecasting_supported,
        "forecasting_blocked_by_duplicate_timestamps": bool(duplicate_count),
        "split_method_recommendation": split_support,
        "analysis_scope": (
            "forecasting, native-label classification and exploratory analysis"
            if forecasting_supported and classification_supported else
            "forecasting and exploratory analysis" if forecasting_supported else
            "native-label classification and exploratory analysis" if classification_supported else
            "exploratory analysis only"
        ),
        "limitations": reasons,
        "source_exists": Path(source_name).exists() if source_name and source_name != "uploaded file" else True,
    }


def audit_report_markdown(report: dict[str, Any]) -> str:
    """Render a concise, exportable report from the current data audit."""
    lines = [
        "# Hydroponic Sensor–Crop Consistency Monitor: Data Audit",
        "",
        f"- **Source:** {report['source_name']}",
        f"- **Rows / columns:** {report['rows']} / {len(report['columns'])}",
        f"- **Time range:** {report['timestamp_min'] or 'not available'} to {report['timestamp_max'] or 'not available'}",
        f"- **Duplicate timestamp rows:** {report['duplicate_timestamp_rows']}",
        f"- **Group split:** {report['split_method_recommendation']}",
        f"- **Sensors:** {', '.join(report['sensor_variables']) or 'none identified'}",
        f"- **Growth target candidates:** {', '.join(report['growth_target_candidates']) or 'none identified'}",
        f"- **Stress label candidates:** {', '.join(report['stress_label_candidates']) or 'none identified'}",
        f"- **Natural fault labels found:** {'yes' if report['faults_naturally_labeled'] else 'no'}",
        f"- **Labeled stress events found:** {'yes' if report['stress_events_labeled'] else 'no'}",
        f"- **Image files found / timestamped:** {report['images_found']} / {report['images_with_timestamp']}",
        f"- **Sensor/image timestamp and plant alignment possible:** {'yes' if report['sensor_image_growth_alignment_possible'] else 'no'}",
        f"- **Image-growth module:** {'eligible for exploratory analysis' if report['image_growth_module_enabled'] else 'disabled: valid image/plant/time/growth data are incomplete'}",
        f"- **Forecasting:** {'candidate task; confirm adequate independent groups and observations' if report['forecasting_supported'] else 'blocked by duplicate group timestamps' if report['forecasting_blocked_by_duplicate_timestamps'] else 'not supported by detected schema'}",
        f"- **Native-label classification:** {'candidate task; label semantics and temporal coverage need review' if report['classification_label_candidates'] else 'not supported: no candidate label with two observed classes'}",
        f"- **Task scope:** {report['analysis_scope']}",
        "",
        "## Column profile",
        "",
        "| Column | Type | Missing | Unique |",
        "|---|---|---:|---:|",
    ]
    for item in report["column_profiles"]:
        lines.append(f"| {item['column']} | {item['dtype']} | {item['missing']} | {item['unique_values']} |")
    if report["image_file_records"]:
        lines.extend(["", "## Image file inventory", "", "| Path | Plant ID | Timestamp |", "|---|---|---|"])
        lines.extend(
            f"| {item['image_path']} | {item['plant_id'] or 'not parsed'} | {item['timestamp'] or 'not parsed'} |"
            for item in report["image_file_records"]
        )
    lines.extend(["", "## Limitations and required checks", ""])
    if report["limitations"]:
        lines.extend(f"- {reason}" for reason in report["limitations"])
    else:
        lines.append("- Schema checks passed; this does not establish scientific validity or causal effects.")
    lines.extend([
        "",
        "Sensor faults without native labels must be simulated on copied held-out inputs and reported separately. "
        "A consistency flag is a prompt for review, not proof of sensor failure or plant stress.",
    ])
    return "\n".join(lines)
