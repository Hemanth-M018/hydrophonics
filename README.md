# Hydroponic Sensor–Crop Consistency Monitor

A software-only research prototype for auditing supplied hydroponic measurements, comparing transparent forecasting baselines, exploring explicitly simulated sensor faults, and reviewing sensor/image changes. It makes no claim of novelty, scientific validation, or causal diagnosis. No demo data or fabricated results are included.

## Setup and launch

Use Python 3.10 or newer on Windows. Install the dependencies once:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Run the desktop application

```powershell
python launch_desktop.py
```

This opens a native desktop window backed by a loopback-only Streamlit server. Closing the window stops the server. Windows WebView2 Runtime must be installed. If the desktop window cannot start, inspect `%LOCALAPPDATA%\HydroponicMonitor\logs\desktop-app.log` and `streamlit-server.log`.

### Build a distributable Windows app

```powershell
.\build_desktop.ps1
```

The self-contained application folder is `dist\HydroponicMonitor`; distribute the entire folder and start `HydroponicMonitor.exe`. A packaged build requires Windows and the WebView2 Runtime on the target machine.

Or run a data audit from PowerShell without launching the dashboard:

```powershell
python -m hydroponic_monitor.cli --data "C:\data\measurements.csv" --images "C:\data\plant_images" --report audit.md
```

The desktop application accepts an uploaded CSV/XLSX or a local path to CSV/XLSX/XLS. Set an optional local image-folder path in the sidebar. The audit runs before any model can be evaluated; evaluation only runs after the user requests it and the detected schema is suitable. For development, the dashboard can also be started in a browser with `streamlit run app.py`.

## Dataset schema

One row per sensor/growth observation is expected. Column names are case-insensitive for the recognized identifiers:

| Field | Required for forecasting | Notes |
|---|---:|---|
| `timestamp` (or `datetime`, `date_time`, `time`, `date`) | Yes | Parsable observation time |
| `plant_id` or `cycle_id` | Yes | Required for group-aware or within-group chronological splits |
| Numeric sensor columns (for example `ph`, `ec`, `temperature`) | Yes | Sensor-like numeric columns not identified as growth/label/ID fields |
| Numeric growth target (name includes `growth`, `height`, `biomass`, `leaf_area`, `canopy`, `yield`, or `weight`) | Yes | Used only when present; no target is invented |
| Fault/stress label columns | No | Recognized from names containing fault/error/anomaly/failure or stress/disease/event/condition/treatment; verify label semantics manually |

Images are discovered recursively in a directory (`jpg`, `jpeg`, `png`, `tif`, `tiff`, `bmp`). Timestamp and plant ID can be parsed from names formatted `plant_id__YYYY-MM-DDTHH-MM-SS.jpg`. The image reader does not guess IDs or times from image contents. A green-pixel fraction is offered only as an uncalibrated image proxy, not leaf area. Image-growth comparisons require image timestamps/plant IDs and numeric growth measurements.

## What the prototype does

- Audits columns, dtypes, missingness, timestamp ranges and duplicates, plant/cycle identifiers, image inventory, candidate labels, and task limitations.
- Forecasts the next observed numeric target within each plant/cycle combination using persistence, linear regression, and random forest baselines. Uses a chronological full-group holdout if plant/cycle time ranges do not overlap; otherwise, global chronological 60/20/20 timestamp cutoffs keep tied timestamps together. In either case, later records do not train past-time predictions. Overlapping group ranges require a time split and do not estimate generalization to entirely unseen plants.
- If supplied fault/stress label columns have at least two observed classes, offers native-label majority-class, logistic regression, and random forest classifiers with macro precision/recall/F1. Labels are detected from column-name candidates and must be checked for meaning before use.
- Fits median imputation within each model's training pipeline only. Validation residual quantiles produce empirical prediction intervals; a training-support distance heuristic can abstain on some model predictions. Both methods are approximate, and intervals require enough held-out data to be informative.
- Provides missing, repeated-value, abrupt-change, and explicitly configured range checks. It does not infer physical operating limits.
- Allows fault injection on a copy of time-safe held-out sensor rows, including when no growth target exists. When a forecast is available it compares held-out prediction error before injection, after injection, and after causal median filtering; otherwise it reports input changes and rule flags only. Fault type, affected column, row/time interval, severity, split, filter, and random seed are retained as simulation metadata. Simulated cases must not be reported as natural fault-detection performance.
- Treats cross-modal disagreement as a review cue. Its heuristic evidence score is not calibrated confidence and cannot establish sensor failure or plant stress.
- Exports audit reports and available review/prediction tables as files.

## Configuration and reproducibility

`config.json` stores the random seed, image matching tolerance, interval coverage, abstention support quantile, change threshold, filter window, and rule-check settings. Optional physical range checks can be set as `"sensor_ranges": {"ph": [low, high]}`; no ranges are assumed by default. Evaluation results include package versions, split method, sample counts, and preprocessing decisions. No preprocessing statistics are fitted on validation/test rows.

## Limitations

The workspace may contain no dataset; in that case, the dashboard waits for user-supplied data and cannot make research findings. Forecast feasibility is based on schema heuristics and sufficient aligned groups/observations still need to be verified. Small or unrepresentative datasets cannot establish generalization. Filename metadata, sensor units, target meaning, physical limits, image capture conditions, and naturally observed event labels require domain review. No supplied dataset means there are currently no measured results, validated fault-detection claims, or evidence that cross-modal flags predict plant outcomes.

## Project layout

- `app.py`: Streamlit dashboard
- `launch_desktop.py`: native desktop-window launcher and local server lifecycle
- `HydroponicMonitor.spec`: Windows PyInstaller packaging configuration
- `build_desktop.ps1`: reproducible packaging command
- `hydroponic_monitor/data_loading.py`: CSV/XLSX and image-folder readers
- `hydroponic_monitor/validation.py`: schema inspection and audit report
- `hydroponic_monitor/preprocessing.py`: temporal features and group/time splits
- `hydroponic_monitor/models.py`: transparent regression model definitions
- `hydroponic_monitor/evaluation.py`: baseline metrics and uncertainty evaluation
- `hydroponic_monitor/fault_simulation.py`: rule checks and fault injection
- `hydroponic_monitor/features.py`: image proxy and cross-modal review flags
- `hydroponic_monitor/cli.py`: command-line audit
- `config.json`: separate experiment settings
