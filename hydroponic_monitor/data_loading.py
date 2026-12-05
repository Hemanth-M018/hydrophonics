"""Input readers for tabular measurements and image folders."""

from __future__ import annotations

import re
from pathlib import Path
from typing import BinaryIO

import pandas as pd

SUPPORTED_TABLES = {".csv", ".xlsx", ".xls"}
SUPPORTED_IMAGES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
IMAGE_NAME_PATTERN = re.compile(
    r"(?P<plant>.+?)__(?P<timestamp>\d{4}-\d{2}-\d{2}[T _]\d{2}[-:]\d{2}[-:]\d{2})",
    re.IGNORECASE,
)


def read_table(source: str | Path | BinaryIO) -> pd.DataFrame:
    """Read CSV or Excel input, reporting unsupported formats clearly."""
    suffix = Path(getattr(source, "name", source)).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(source)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(source)
    raise ValueError("Choose a CSV, XLSX, or XLS measurements file.")


def inspect_image_folder(folder: str | Path | None) -> pd.DataFrame:
    """List images and parse IDs/timestamps only from documented filenames."""
    columns = ["image_path", "plant_id", "timestamp", "filename_timestamp_parsed"]
    if folder is None or not str(folder).strip():
        return pd.DataFrame(columns=columns)
    root = Path(folder).expanduser()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Image folder does not exist or is not a directory: {root}")
    records: list[dict[str, object]] = []
    for path in sorted(item for item in root.rglob("*") if item.is_file() and item.suffix.lower() in SUPPORTED_IMAGES):
        match = IMAGE_NAME_PATTERN.search(path.stem)
        timestamp = pd.NaT
        if match:
            stamp = match.group("timestamp").replace(" ", "T")
            if re.match(r"\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}$", stamp):
                stamp = stamp[:13] + ":" + stamp[14:16] + ":" + stamp[17:19]
            timestamp = pd.to_datetime(stamp, errors="coerce")
        records.append({
            "image_path": str(path.resolve()),
            "plant_id": match.group("plant") if match else None,
            "timestamp": timestamp,
            "filename_timestamp_parsed": bool(match and pd.notna(timestamp)),
        })
    return pd.DataFrame(records, columns=columns)


def load_image_manifest(source: str | Path | BinaryIO) -> pd.DataFrame:
    """Read a CSV/XLSX manifest containing image_path and optional IDs/times."""
    manifest = read_table(source)
    lowered = {str(column).strip().lower(): column for column in manifest.columns}
    path_column = lowered.get("image_path") or lowered.get("path")
    if path_column is None:
        raise ValueError("Image manifest needs an image_path (or path) column.")
    records = manifest.rename(columns={path_column: "image_path"}).copy()
    if "plant_id" not in records.columns and "plant" in lowered:
        records = records.rename(columns={lowered["plant"]: "plant_id"})
    if "timestamp" in lowered:
        records = records.rename(columns={lowered["timestamp"]: "timestamp"})
    if "plant_id" not in records.columns:
        records["plant_id"] = None
    records["timestamp"] = pd.to_datetime(records.get("timestamp"), errors="coerce")
    records["filename_timestamp_parsed"] = False
    return records[["image_path", "plant_id", "timestamp", "filename_timestamp_parsed"]]
