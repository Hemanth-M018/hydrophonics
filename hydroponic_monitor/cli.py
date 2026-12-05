"""Command-line data audit entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from .data_loading import inspect_image_folder, read_table
from .validation import audit_dataset, audit_report_markdown


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit supplied hydroponic measurements without fitting a model.")
    parser.add_argument("--data", required=True, help="Path to CSV, XLSX, or XLS measurements.")
    parser.add_argument("--images", help="Optional image folder with plant_id__YYYY-MM-DDTHH-MM-SS filenames.")
    parser.add_argument("--report", help="Optional Markdown output path; defaults to stdout.")
    args = parser.parse_args()
    frame = read_table(args.data)
    images = inspect_image_folder(args.images)
    report = audit_report_markdown(audit_dataset(frame, source_name=str(Path(args.data)), image_records=images))
    if args.report:
        Path(args.report).write_text(report, encoding="utf-8")
        print(f"Audit report written to {args.report}")
    else:
        print(report)


if __name__ == "__main__":
    main()
