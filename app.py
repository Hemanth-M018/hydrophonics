"""Streamlit research dashboard. No model is fit until a user requests evaluation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from hydroponic_monitor.data_loading import inspect_image_folder, read_table
from hydroponic_monitor.fault_simulation import causal_median_filter, inject_fault, rule_based_checks
from hydroponic_monitor.features import cross_modal_flags, extract_image_features
from hydroponic_monitor.evaluation import evaluate_classification, evaluate_forecast
from hydroponic_monitor.preprocessing import prepare_test_measurements
from hydroponic_monitor.validation import audit_dataset, audit_report_markdown, detect_schema

st.set_page_config(page_title="Hydroponic Sensor–Crop Consistency Monitor", layout="wide")
st.title("Hydroponic Sensor–Crop Consistency Monitor")
st.caption("Software-only exploratory research prototype. It does not diagnose plant stress or certify sensor failures.")
st.warning("Simulated sensor faults are marked as simulations. Predictions and consistency flags are research leads, not validated findings.")

config_path = Path(__file__).with_name("config.json")
config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}

with st.sidebar:
    st.header("Input data")
    uploaded = st.file_uploader("Measurements CSV or XLSX", type=["csv", "xlsx", "xls"])
    local_path = st.text_input("Or local measurements file path")
    image_folder = st.text_input("Optional image folder path")
    st.caption("Image filenames may encode plant and time as plant_id__YYYY-MM-DDTHH-MM-SS.jpg.")

frame = None
source_name = ""
try:
    if uploaded is not None:
        frame = read_table(uploaded)
        source_name = uploaded.name
    elif local_path.strip():
        frame = read_table(local_path.strip())
        source_name = local_path.strip()
    images = inspect_image_folder(image_folder.strip() or None)
except (OSError, ValueError, ImportError) as error:
    st.error(f"Could not load the supplied input: {error}")
    st.stop()

if frame is None:
    st.info("Upload a measurements table or enter its local path to begin a data audit. No example data or results are supplied.")
    st.stop()
if frame.empty:
    st.error("The selected measurements file contains no records. No model can be evaluated.")
    st.stop()

data_fingerprint = hashlib.sha256(frame.to_csv(index=False).encode("utf-8")).hexdigest()
image_file_state = []
for image_path in images.get("image_path", pd.Series(dtype=str)).astype(str):
    try:
        image_file_state.append((image_path, Path(image_path).stat().st_mtime_ns))
    except OSError:
        image_file_state.append((image_path, None))
image_fingerprint = hashlib.sha256(json.dumps(image_file_state).encode("utf-8")).hexdigest()
if st.session_state.get("data_fingerprint") != data_fingerprint:
    st.session_state.pop("evaluation", None)
    st.session_state.pop("classification_evaluation", None)
    st.session_state.pop("fault_experiment", None)
    st.session_state.pop("sensor_only_fault_experiment", None)
    st.session_state["data_fingerprint"] = data_fingerprint
if st.session_state.get("image_fingerprint") != image_fingerprint:
    st.session_state.pop("image_features", None)
    st.session_state["image_fingerprint"] = image_fingerprint

report = audit_dataset(
    frame,
    source_name=source_name,
    image_records=images,
    image_alignment_tolerance_hours=float(config.get("image_alignment_tolerance_hours", 24)),
)
schema = detect_schema(frame)
st.header("1. Data audit")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Measurement rows", report["rows"])
c2.metric("Timestamp range", f"{report['timestamp_min'] or '—'} → {report['timestamp_max'] or '—'}")
c3.metric("Plant / cycle IDs", f"{report['plant_count']} / {report['cycle_count']}")
c4.metric("Images found", report["images_found"])
st.write(f"**Detected sensors:** {', '.join(report['sensor_variables']) or 'none'}")
st.write(f"**Growth target candidates:** {', '.join(report['growth_target_candidates']) or 'none'}")
st.write(f"**Natural fault-label candidates:** {', '.join(report['fault_label_candidates']) or 'none detected'} · **Stress-label candidates:** {', '.join(report['stress_label_candidates']) or 'none detected'} (verify semantics)")
st.write(f"**Recommended split:** {report['split_method_recommendation']} · **Scope:** {report['analysis_scope']}")
st.dataframe(pd.DataFrame(report["column_profiles"]), use_container_width=True)
if not images.empty:
    with st.expander("Image file inventory"):
        st.dataframe(images, use_container_width=True)
with st.expander("Audit limitations and decision checks", expanded=bool(report["limitations"])):
    for limitation in report["limitations"]:
        st.warning(limitation)
    if not report["limitations"]:
        st.info("Schema checks passed; this does not establish scientific validity or causal effects.")
st.download_button("Download audit report (Markdown)", audit_report_markdown(report), "hydroponic_data_audit.md", "text/markdown")

st.header("2. Sensor timeline")
if schema["timestamp"]:
    chart_frame = frame.copy()
    chart_frame[schema["timestamp"]] = pd.to_datetime(chart_frame[schema["timestamp"]], errors="coerce")
    chart_variables = st.multiselect("Numeric measurements to plot", report["numeric_variables"], default=report["sensor_variables"][:3])
    if chart_variables:
        chart_frame = chart_frame.dropna(subset=[schema["timestamp"]]).set_index(schema["timestamp"])
        st.line_chart(chart_frame[chart_variables].sort_index())
else:
    st.info("Timeline disabled: no recognizable timestamp column.")
image_features = st.session_state.get("image_features")
if not images.empty:
    with st.expander("Image-derived timeline"):
        if st.button("Extract image features", key="extract_image_features"):
            try:
                st.session_state["image_features"] = extract_image_features(images)
                image_features = st.session_state["image_features"]
            except (OSError, ValueError) as error:
                st.error(f"Could not extract image features: {error}")
        if image_features is None:
            st.info("Extract image features to display the image timeline. The green-pixel fraction is an uncalibrated proxy.")
        elif image_features["green_pixel_fraction"].notna().any():
            valid_image_features = image_features.dropna(subset=["timestamp", "green_pixel_fraction"])
            if not valid_image_features.empty:
                st.line_chart(
                    valid_image_features,
                    x="timestamp",
                    y="green_pixel_fraction",
                    color="plant_id",
                )
            st.caption("Green-pixel fraction is not calibrated canopy area or a validated growth measurement.")
        else:
            st.warning("No valid timestamped image features could be plotted.")
st.subheader("Missing values")
st.dataframe(pd.DataFrame([{"column": name, "missing": count} for name, count in report["missing_values"].items()]), use_container_width=True)

st.header("3. Rule checks and fault-injection experiment")
selected_sensors = st.multiselect("Sensor variables for rule-based checks", report["sensor_variables"], default=report["sensor_variables"][:3])
if selected_sensors:
    checks = rule_based_checks(
        frame, selected_sensors,
        abrupt_spike_zscore=float(config.get("fault_rules", {}).get("abrupt_spike_zscore", 4)),
        stuck_minimum_repeats=int(config.get("fault_rules", {}).get("stuck_minimum_repeats", 5)),
        bounds={name: tuple(limits) for name, limits in config.get("sensor_ranges", {}).items()},
    )
    st.caption("Unconfigured physical ranges are not guessed. Rule checks only flag missingness, repeated values and abrupt changes.")
    st.dataframe(checks, use_container_width=True)
    if not checks.empty:
        st.download_button("Export rule-check flags", checks.to_csv(index=False), "sensor_rule_checks.csv", "text/csv")
if not report["faults_naturally_labeled"]:
    st.info("No natural fault labels were detected. Any injection experiment below is simulated and must not be reported as real-world fault performance.")
numeric_sensors = report["sensor_variables"]
if (
    numeric_sensors
    and "evaluation" in st.session_state
    and st.session_state.get("forecast_target", st.session_state["evaluation"]["target"]) == st.session_state["evaluation"]["target"]
):
    with st.expander("Configure one simulated fault on a copy of these records"):
        evaluation_for_faults = st.session_state["evaluation"]
        test_group_ids = pd.Series(evaluation_for_faults["test_group_ids"])
        group_choices = sorted(test_group_ids.unique().tolist())
        selected_group = st.selectbox("Held-out plant/cycle group", group_choices)
        group_mask = test_group_ids.eq(selected_group).to_numpy()
        test_features = evaluation_for_faults["test_feature_rows"].loc[group_mask].reset_index(drop=True)
        test_timestamps = evaluation_for_faults["test_timestamps"].loc[group_mask].reset_index(drop=True)
        fault_variables = [column for column in numeric_sensors if column in test_features]
        if not fault_variables:
            st.info("The held-out forecast features contain no sensor columns that can be fault-injected.")
        else:
            fault_variable = st.selectbox("Variable", fault_variables)
            fault_type = st.selectbox("Fault type", ["dropout", "stuck", "spike", "drift"])
            start = st.number_input("Start test row index", 0, max(0, len(test_features) - 1), 0)
            duration = st.number_input("Duration (test rows)", 1, max(1, len(test_features)), min(5, len(test_features)))
            severity = st.number_input("Severity (spike/drift standard-deviation multiples)", min_value=0.1, value=2.0)
            model_name = st.selectbox("Model for scenario comparison", list(evaluation_for_faults["models"]))
            if st.button("Inject fault into held-out test copy"):
                try:
                    faulty, metadata = inject_fault(
                        test_features, variable=fault_variable, fault_type=fault_type, start_index=int(start),
                        duration=int(duration), severity=float(severity), random_seed=int(config.get("random_seed", 42)),
                        timestamps=test_timestamps,
                    )
                    baseline_result = next(item for item in evaluation_for_faults["results"] if item["model"] == model_name)
                    model = evaluation_for_faults["models"].get(model_name)
                    if model is None:
                        st.error("Scenario comparison needs a fitted regression model; persistence is available as a baseline only.")
                    else:
                        metadata["plant_cycle_group"] = str(selected_group)
                        filtered = faulty.copy()
                        filter_window = int(config.get("fault_filter_window", 3))
                        initial_value = evaluation_for_faults["train_feature_medians"].get(fault_variable)
                        if pd.isna(initial_value):
                            raise ValueError("The chosen sensor has no finite training median for initializing the filter.")
                        filtered[fault_variable] = causal_median_filter(
                            filtered[fault_variable],
                            window=filter_window,
                            initial_value=float(initial_value),
                        )
                        actual = baseline_result["test_actual"][group_mask]
                        baseline_prediction = baseline_result["test_predictions"][group_mask]
                        faulty_prediction = model.predict(faulty)
                        filtered_prediction = model.predict(filtered)
                        scenario = pd.DataFrame([
                            {"input": "unmodified held-out test", "MAE": float((actual - baseline_prediction).__abs__().mean())},
                            {"input": "fault-injected held-out test", "MAE": float((actual - faulty_prediction).__abs__().mean())},
                            {"input": "faulty test after causal median filtering", "MAE": float((actual - filtered_prediction).__abs__().mean())},
                        ])
                        metadata["filter_method"] = "causal trailing median"
                        metadata["filter_window_rows"] = filter_window
                        metadata["filter_initial_value"] = float(initial_value)
                        st.session_state["fault_experiment"] = (faulty, metadata, scenario, model_name)
                except ValueError as error:
                    st.error(str(error))
            if (
                "fault_experiment" in st.session_state
                and st.session_state["fault_experiment"][1].get("plant_cycle_group") == str(selected_group)
            ):
                faulty, metadata, scenario, scenario_model = st.session_state["fault_experiment"]
                st.json(metadata)
                st.dataframe(scenario, use_container_width=True)
                st.caption(f"Prediction comparison for {scenario_model}; a trailing {metadata.get('filter_window_rows')} row median is used, initialized from the training median when needed. Simulated inputs are not real-world fault performance.")
                original_flags = rule_based_checks(test_features, [metadata["variable"]])
                faulty_flags = rule_based_checks(faulty, [metadata["variable"]])
                st.write(f"Rule flags before injection: {len(original_flags)} · after injection: {len(faulty_flags)}")
                st.dataframe(faulty_flags, use_container_width=True)
                st.download_button("Export faulty held-out copy", faulty.to_csv(index=False), "simulated_fault_test_copy.csv", "text/csv")
                st.download_button("Export simulation metadata", json.dumps(metadata, indent=2), "simulated_fault_metadata.json", "application/json")
                st.caption("Rule flags are heuristic; injection scenarios are simulated, and no simulated performance is presented as natural fault-detection performance.")
else:
    if not numeric_sensors:
        st.info("Fault injection is unavailable until at least one numeric sensor variable is identified.")
    else:
        try:
            train_measurements, test_measurements, test_groups, fault_split_method, dropped_rows = prepare_test_measurements(frame)
        except ValueError as error:
            st.info(f"Sensor-only fault injection is unavailable: {error}")
        else:
            st.info(f"No matching forecast evaluation is active. A time-safe sensor-only test split is available ({fault_split_method}); this supports simulation and rule review, not predictive performance metrics.")
            with st.expander("Run simulated sensor fault experiment on held-out sensor rows"):
                selected_group = st.selectbox("Held-out plant/cycle group", sorted(test_groups.unique().tolist()), key="sensor_only_group")
                group_mask = test_groups.eq(selected_group).to_numpy()
                test_rows = test_measurements.loc[group_mask].reset_index(drop=True)
                fault_variable = st.selectbox("Sensor variable", [name for name in numeric_sensors if name in test_rows], key="sensor_only_variable")
                fault_type = st.selectbox("Fault type", ["dropout", "stuck", "spike", "drift"], key="sensor_only_type")
                start = st.number_input("Start test row index", 0, max(0, len(test_rows) - 1), 0, key="sensor_only_start")
                duration = st.number_input("Duration (test rows)", 1, max(1, len(test_rows)), min(5, len(test_rows)), key="sensor_only_duration")
                severity = st.number_input("Severity (spike/drift standard-deviation multiples)", min_value=0.1, value=2.0, key="sensor_only_severity")
                if st.button("Inject fault into sensor-only test copy"):
                    try:
                        faulty, metadata = inject_fault(
                            test_rows,
                            variable=fault_variable,
                            fault_type=fault_type,
                            start_index=int(start),
                            duration=int(duration),
                            severity=float(severity),
                            random_seed=int(config.get("random_seed", 42)),
                        )
                        initial_value = pd.to_numeric(train_measurements[fault_variable], errors="coerce").median()
                        if pd.isna(initial_value):
                            raise ValueError("The chosen sensor has no finite training values for initializing the filter.")
                        filter_window = int(config.get("fault_filter_window", 3))
                        filtered = faulty.copy()
                        filtered[fault_variable] = causal_median_filter(
                            filtered[fault_variable], window=filter_window, initial_value=float(initial_value)
                        )
                        metadata.update({
                            "plant_cycle_group": str(selected_group),
                            "split_method": fault_split_method,
                            "rows_dropped_missing_time_or_group": dropped_rows,
                            "filter_method": "causal trailing median",
                            "filter_window_rows": filter_window,
                            "filter_initial_training_median": float(initial_value),
                        })
                        original_values = pd.to_numeric(test_rows[fault_variable], errors="coerce")
                        scenario_rows = []
                        for label, candidate in (
                            ("unmodified held-out test", test_rows),
                            ("fault-injected held-out test", faulty),
                            ("faulty test after causal median filtering", filtered),
                        ):
                            candidate_values = pd.to_numeric(candidate[fault_variable], errors="coerce")
                            delta = (candidate_values - original_values).abs()
                            scenario_rows.append({
                                "input": label,
                                "rows": len(candidate),
                                "missing sensor values": int(candidate_values.isna().sum()),
                                "rule flags": len(rule_based_checks(candidate, [fault_variable])),
                                "mean absolute change from unmodified": float(delta.mean()) if delta.notna().any() else None,
                            })
                        st.session_state["sensor_only_fault_experiment"] = (
                            faulty, filtered, metadata, pd.DataFrame(scenario_rows)
                        )
                    except ValueError as error:
                        st.error(str(error))
                experiment = st.session_state.get("sensor_only_fault_experiment")
                if experiment and experiment[2].get("plant_cycle_group") == str(selected_group):
                    faulty, filtered, metadata, comparison = experiment
                    st.json(metadata)
                    st.dataframe(comparison, use_container_width=True)
                    st.caption("Simulated scenario statistics and rule flags only; no natural fault-detection performance is inferred.")
                    st.dataframe(rule_based_checks(faulty, [metadata["variable"]]), use_container_width=True)
                    st.download_button("Export faulty sensor-only test copy", faulty.to_csv(index=False), "simulated_sensor_only_fault.csv", "text/csv")
                    st.download_button("Export filtered sensor-only test copy", filtered.to_csv(index=False), "filtered_sensor_only_fault.csv", "text/csv")
                    st.download_button("Export simulation metadata", json.dumps(metadata, indent=2), "simulated_fault_metadata.json", "application/json")

st.header("4. Baseline forecast evaluation")
if report["forecasting_supported"]:
    candidates = [
        name for name in report["growth_target_candidates"]
        if name in frame and pd.api.types.is_numeric_dtype(frame[name])
    ]
    target = st.selectbox("Numeric growth/measurement target", candidates, key="forecast_target")
    st.caption("One-step-ahead target per plant/cycle. Entire groups are held out when their time ranges do not overlap; otherwise global chronological cutoffs prevent future rows from training past-time predictions. Median imputation is fitted inside training pipelines only.")
    if st.button("Run baseline evaluation"):
        try:
            st.session_state["evaluation"] = evaluate_forecast(
                frame, target,
                random_seed=int(config.get("random_seed", 42)),
                interval_coverage=float(config.get("prediction_interval_coverage", 0.9)),
                distance_quantile=float(config.get("abstention_distance_quantile", 0.99)),
            )
        except (ValueError, KeyError) as error:
            st.error(f"Evaluation stopped: {error}")
    if "evaluation" in st.session_state and st.session_state["evaluation"]["target"] == target:
        evaluation = st.session_state["evaluation"]
        display_rows = [{
            "model": item["model"], "MAE": item["mae"], "RMSE": item["rmse"],
            "train n": item["train_samples"], "validation n": item["validation_samples"], "test n": item["test_samples"],
            "split": item["split_method"], "accepted test n": item["accepted_test_samples"],
            "MAE (accepted)": item["accepted_mae"], "interval coverage (test)": item["interval_empirical_coverage"],
            "interval width": item["interval_mean_width"], "abstained test": item["abstained_test_predictions"],
        } for item in evaluation["results"]]
        st.dataframe(pd.DataFrame(display_rows), use_container_width=True)
        st.write(f"**Interval method:** {evaluation['interval_method']}")
        st.write(f"**Versions:** {json.dumps(evaluation['versions'], sort_keys=True)}")
        with st.expander("Preprocessing and experiment settings"):
            st.json({"seed": evaluation["random_seed"], "split": evaluation["split_method"], "counts": evaluation["split_counts"], "decisions": evaluation["decision_log"]})
        selected_model = st.selectbox("Forecast model", [item["model"] for item in evaluation["results"]])
        selected_result = next(item for item in evaluation["results"] if item["model"] == selected_model)
        reported_prediction = selected_result["test_predictions"].copy()
        reported_low = selected_result["test_interval_low"].copy()
        reported_high = selected_result["test_interval_high"].copy()
        reported_prediction[selected_result["test_abstain"]] = float("nan")
        reported_low[selected_result["test_abstain"]] = float("nan")
        reported_high[selected_result["test_abstain"]] = float("nan")
        predictions = pd.DataFrame({
            "actual_next_target": selected_result["test_actual"],
            "prediction": reported_prediction,
            "interval_low": reported_low,
            "interval_high": reported_high,
            "abstain_low_support": selected_result["test_abstain"],
            "plant_or_cycle": evaluation["test_group_ids"],
        })
        st.dataframe(predictions, use_container_width=True)
        st.download_button("Export held-out predictions", predictions.to_csv(index=False), "held_out_forecasts.csv", "text/csv")
else:
    st.info("Forecast evaluation is disabled: a timestamp, plant/cycle ID, numeric sensor variables, and numeric growth target are required. No labels are inferred or fabricated.")

st.header("5. Native-label classification")
if report["classification_label_candidates"]:
    label_column = st.selectbox("Observed label column", report["classification_label_candidates"])
    st.caption("Native labels only; no simulated fault labels are used here. Label semantics and collection procedures still require domain verification.")
    if st.button("Evaluate native-label classifier"):
        try:
            st.session_state["classification_evaluation"] = evaluate_classification(
                frame, label_column, random_seed=int(config.get("random_seed", 42))
            )
        except ValueError as error:
            st.error(f"Classification stopped: {error}")
    classification = st.session_state.get("classification_evaluation")
    if classification and classification["label"] == label_column:
        classification_model = st.selectbox(
            "Classifier for test predictions",
            [item["model"] for item in classification["results"]],
        )
        selected_classification = next(
            item for item in classification["results"] if item["model"] == classification_model
        )
        st.dataframe(pd.DataFrame([{
            "model": item["model"], "macro precision": item["precision_macro"],
            "macro recall": item["recall_macro"], "macro F1": item["f1_macro"],
            "fit n": item["fit_samples"], "validation n": item["validation_samples"],
            "test n": item["test_samples"], "split": item["split_method"],
        } for item in classification["results"]]), use_container_width=True)
        st.write(f"**Observed classes:** {', '.join(classification['classes'])} · **Features:** {', '.join(classification['feature_columns'])}")
        with st.expander("Classification preprocessing decisions"):
            st.json(classification["preprocessing_decisions"])
        st.download_button(
            "Export native-label test predictions",
            pd.DataFrame({
                "actual_label": selected_classification["test_actual"],
                "predicted_label": selected_classification["test_predictions"],
            }).to_csv(index=False),
            "native_label_test_predictions.csv",
            "text/csv",
        )
else:
    st.info("No label columns with at least two observed values were detected. Classification is disabled; labels are never generated.")

st.header("6. Cross-modal consistency review")
if report["image_growth_module_enabled"] and report["sensor_image_alignment_possible"]:
    with st.expander("Compute exploratory image features and possible inconsistencies"):
        st.caption("The green-pixel fraction is a basic image proxy, not calibrated canopy area. The evidence score is heuristic and not calibrated confidence.")
        if image_features is None:
            st.info("Extract image features in the image timeline section before computing cross-modal flags.")
        else:
            st.write(f"Images processed: {len(image_features)} · valid image features: {int(image_features['green_pixel_fraction'].notna().sum())}")
        if image_features is not None and image_features["image_error"].notna().any():
            st.dataframe(image_features.loc[image_features["image_error"].notna(), ["image_path", "image_error"]], use_container_width=True)
        if image_features is not None and image_features["green_pixel_fraction"].notna().sum() >= 2:
            numeric_growth_targets = [
                name for name in report["growth_target_candidates"]
                if name in frame and pd.api.types.is_numeric_dtype(frame[name])
            ]
            growth_target = st.selectbox("Growth measurement for comparison", numeric_growth_targets, key="cross_modal_target")
            try:
                flags = cross_modal_flags(
                    frame, image_features,
                    timestamp_column=schema["timestamp"],
                    plant_column=schema["plant_id"],
                    sensor_columns=report["sensor_variables"],
                    growth_target=growth_target,
                    tolerance_hours=float(config.get("image_alignment_tolerance_hours", 24)),
                    change_threshold=float(config.get("consistency_change_threshold", 0.5)),
                )
                st.dataframe(flags, use_container_width=True)
                if not flags.empty:
                    st.download_button("Export consistency review flags", flags.to_csv(index=False), "cross_modal_review_flags.csv", "text/csv")
                else:
                    st.info("No windows met the configured heuristic thresholds. This is not evidence that the modalities are consistent.")
            except ValueError as error:
                st.warning(str(error))
        elif image_features is not None:
            st.warning("Too few valid images were available to compare changes; cross-modal flags are not computed.")
else:
    st.info("Cross-modal module disabled: requires valid image files with plant IDs/timestamps, matching sensor identifiers/timestamps, and numeric growth measurements.")

st.caption("Research prototype only. Results depend on supplied data, split size, measurement quality and assumptions; no scientific or causal claim is made.")
