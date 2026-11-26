from pathlib import Path
import json

import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# 1. LOCATE THE PERSISTENT DATA ARCHIVE
# ============================================================

candidate_roots = [
    Path("/content/drive/MyDrive/Phuket_Similan_Data"),
    Path("/content/gdrive2/MyDrive/Phuket_Similan_Data"),
    Path("/content/gdrive/MyDrive/Phuket_Similan_Data"),
]

required_relative_files = [
    Path("Analysis_Data/corridor_chlorophyll_response_series_2003_2025.nc"),
    Path("Analysis_Data/mhw_corridor_event_catalogue_1985_2025.csv"),
    Path("Results/Tables/Table_5_Event_Specific_Phytoplankton_Resilience_Indicators.csv"),
    Path("Results/Tables/Table_5_Coverage_Threshold_Sensitivity.csv"),
    Path("Results/Tables/Table_5_Indicator_Summary.csv"),
    Path("Results/Tables/Step_8_Indicator_Definitions.json"),
]

available_roots = [
    root
    for root in candidate_roots
    if root.exists()
    and all((root / relative).exists() for relative in required_relative_files)
]

if not available_roots:
    checked = "\n".join(str(root) for root in candidate_roots)
    raise FileNotFoundError(
        "No mounted Phuket_Similan_Data archive contains every required "
        f"Step 8 file. Checked:\n{checked}"
    )

data_root = available_roots[0]
analysis_folder = data_root / "Analysis_Data"
tables_folder = data_root / "Results" / "Tables"

series_file = analysis_folder / "corridor_chlorophyll_response_series_2003_2025.nc"
event_file = analysis_folder / "mhw_corridor_event_catalogue_1985_2025.csv"
primary_file = tables_folder / "Table_5_Event_Specific_Phytoplankton_Resilience_Indicators.csv"
sensitivity_file = tables_folder / "Table_5_Coverage_Threshold_Sensitivity.csv"
summary_file = tables_folder / "Table_5_Indicator_Summary.csv"
definitions_file = tables_folder / "Step_8_Indicator_Definitions.json"
validation_file = tables_folder / "Step_8A_Validation_Report.json"

print("Using data root:", data_root)


# ============================================================
# 2. LOAD ONLY THE ARCHIVED STEP 8 OUTPUTS AND EVENT CATALOGUE
# ============================================================

with xr.open_dataset(series_file) as source:
    response = source.load()

events = pd.read_csv(
    event_file,
    parse_dates=["start_date", "end_date", "peak_date"],
)
reported_primary = pd.read_csv(primary_file)
reported_sensitivity = pd.read_csv(sensitivity_file)
reported_summary = pd.read_csv(summary_file)

with open(definitions_file, "r", encoding="utf-8") as stream:
    definitions = json.load(stream)

analysis_start = pd.Timestamp("2003-01-01")
analysis_end = pd.Timestamp("2025-12-31")
coverage_thresholds = [0.25, 0.50, 0.75]
recovery_lower_ratio = 0.80
recovery_upper_ratio = 1.20
recovery_window_days = 60
maximum_recovery_gap_days = 24

required_series_variables = [
    "corridor_chlorophyll_ratio",
    "corridor_log_chlorophyll_anomaly",
    "corridor_observed_area_fraction",
    "primary_quality_mask",
]
missing_series_variables = [
    name for name in required_series_variables if name not in response
]
if missing_series_variables:
    raise KeyError(
        "Missing response-series variables: " + ", ".join(missing_series_variables)
    )

composite_time = pd.DatetimeIndex(response["composite_time"].values)
composite_start = pd.DatetimeIndex(response["composite_start"].values).normalize()
composite_end = pd.DatetimeIndex(response["composite_end"].values).normalize()
ratio = response["corridor_chlorophyll_ratio"].values.astype(float)
log_anomaly = response["corridor_log_chlorophyll_anomaly"].values.astype(float)
coverage = response["corridor_observed_area_fraction"].values.astype(float)
stored_primary_mask = response["primary_quality_mask"].values.astype(bool)

events = events[
    (events["end_date"] >= analysis_start)
    & (events["start_date"] <= analysis_end)
].sort_values("start_date").reset_index(drop=True)


# ============================================================
# 3. INDEPENDENT INDICATOR RECONSTRUCTION
# ============================================================

def overlap_days(start_a, end_a, start_b, end_b):
    start = max(pd.Timestamp(start_a), pd.Timestamp(start_b))
    end = min(pd.Timestamp(end_a), pd.Timestamp(end_b))
    return max(0, (end - start).days + 1)


def classify_response(values, durations):
    departures = values - 1.0
    enhancement = float(np.sum(np.maximum(departures, 0.0) * durations))
    suppression = float(np.sum(np.maximum(-departures, 0.0) * durations))
    absolute_response = enhancement + suppression
    signed_response = enhancement - suppression

    if absolute_response == 0:
        return "No departure"
    if (
        enhancement > 0
        and suppression > 0
        and abs(signed_response) <= 0.20 * absolute_response
    ):
        return "Mixed"
    return "Enhancement" if signed_response > 0 else "Suppression"


def reconstruct_event(event_position, coverage_threshold):
    event = events.iloc[event_position]
    event_start = max(pd.Timestamp(event["start_date"]), analysis_start)
    event_end = min(pd.Timestamp(event["end_date"]), analysis_end)

    next_start = None
    if event_position + 1 < len(events):
        next_start = pd.Timestamp(events.iloc[event_position + 1]["start_date"])

    nominal_recovery_end = event_end + pd.Timedelta(days=recovery_window_days)
    response_window_end = min(nominal_recovery_end, analysis_end)
    truncated_by_next_event = False
    if next_start is not None and next_start <= response_window_end:
        response_window_end = next_start - pd.Timedelta(days=1)
        truncated_by_next_event = True

    quality = np.isfinite(ratio) & (coverage >= coverage_threshold)
    overlaps_event = (
        (composite_end >= event_start) & (composite_start <= event_end)
    )
    overlaps_window = (
        (composite_end >= event_start)
        & (composite_start <= response_window_end)
    )

    event_indices = np.flatnonzero(quality & overlaps_event)
    window_indices = np.flatnonzero(quality & overlaps_window)

    row = {
        "corridor_event_id": int(event["corridor_event_id"]),
        "start_date": event_start.date().isoformat(),
        "end_date": event_end.date().isoformat(),
        "peak_date": pd.Timestamp(event["peak_date"]).date().isoformat(),
        "duration_days": int(event["duration_days"]),
        "maximum_intensity_degC": float(event["maximum_intensity_degC"]),
        "cumulative_intensity_degC_days": float(
            event["cumulative_intensity_degC_days"]
        ),
        "maximum_category_name": str(event["maximum_category_name"]),
        "coverage_threshold_pct": 100.0 * coverage_threshold,
        "response_window_end": response_window_end.date().isoformat(),
        "window_truncated_by_next_event": truncated_by_next_event,
        "usable_event_composites": int(len(event_indices)),
        "usable_window_composites": int(len(window_indices)),
    }

    indicator_columns = [
        "chlorophyll_retention_ratio",
        "maximum_suppression_pct",
        "cumulative_deficit_baseline_relative_days",
        "signed_cumulative_response_baseline_relative_days",
        "response_lag_days",
        "post_event_overshoot_pct",
        "sustained_recovery_time_days",
        "incomplete_recovery",
    ]

    eligible = len(event_indices) >= 1 and len(window_indices) >= 2
    row["indicator_eligible"] = eligible
    if not eligible:
        row.update({column: np.nan for column in indicator_columns})
        row["response_direction"] = "Insufficient data"
        row["recovery_status"] = "Insufficient data"
        return row

    values = ratio[window_indices]
    durations = np.asarray(
        [
            overlap_days(
                composite_start[index],
                composite_end[index],
                event_start,
                response_window_end,
            )
            for index in window_indices
        ],
        dtype=float,
    )

    minimum_ratio = float(np.min(values))
    row["chlorophyll_retention_ratio"] = min(1.0, minimum_ratio)
    row["maximum_suppression_pct"] = 100.0 * max(0.0, 1.0 - minimum_ratio)
    row["cumulative_deficit_baseline_relative_days"] = float(
        np.sum(np.maximum(0.0, 1.0 - values) * durations)
    )
    row["signed_cumulative_response_baseline_relative_days"] = float(
        np.sum((values - 1.0) * durations)
    )
    row["response_direction"] = classify_response(values, durations)

    largest_departure_position = int(np.argmax(np.abs(values - 1.0)))
    response_index = window_indices[largest_departure_position]
    response_date = composite_time[response_index].normalize()
    row["response_date"] = response_date.date().isoformat()
    row["response_lag_days"] = int(
        (response_date - pd.Timestamp(event["peak_date"]).normalize()).days
    )

    post_event_indices = window_indices[
        composite_time[window_indices].normalize() > event_end
    ]
    if len(post_event_indices):
        row["post_event_overshoot_pct"] = 100.0 * max(
            0.0, float(np.max(ratio[post_event_indices]) - 1.0)
        )
    else:
        row["post_event_overshoot_pct"] = np.nan

    recovery_date = None
    for first, second in zip(post_event_indices[:-1], post_event_indices[1:]):
        first_inside = recovery_lower_ratio <= ratio[first] <= recovery_upper_ratio
        second_inside = recovery_lower_ratio <= ratio[second] <= recovery_upper_ratio
        midpoint_gap = (composite_time[second] - composite_time[first]).days
        if (
            first_inside
            and second_inside
            and midpoint_gap <= maximum_recovery_gap_days
        ):
            recovery_date = composite_time[first].normalize()
            break

    if recovery_date is not None:
        row["sustained_recovery_time_days"] = max(
            0, (recovery_date - event_end).days
        )
        row["incomplete_recovery"] = 0
        row["recovery_status"] = "Recovered"
    else:
        row["sustained_recovery_time_days"] = np.nan
        if response_window_end < nominal_recovery_end and response_window_end == analysis_end:
            row["incomplete_recovery"] = np.nan
            row["recovery_status"] = "Right-censored at study end"
        elif truncated_by_next_event:
            row["incomplete_recovery"] = 1
            row["recovery_status"] = "Not recovered before next MHW"
        elif response_window_end >= nominal_recovery_end:
            row["incomplete_recovery"] = 1
            row["recovery_status"] = "Not recovered within 60 days"
        else:
            row["incomplete_recovery"] = np.nan
            row["recovery_status"] = "Right-censored"

    return row


reconstructed_rows = []
for threshold in coverage_thresholds:
    for event_position in range(len(events)):
        reconstructed_rows.append(
            reconstruct_event(event_position, threshold)
        )

reconstructed_sensitivity = pd.DataFrame(reconstructed_rows)
reconstructed_primary = reconstructed_sensitivity[
    np.isclose(reconstructed_sensitivity["coverage_threshold_pct"], 50.0)
].copy()


# ============================================================
# 4. RECONSTRUCT THE SUMMARY TABLE
# ============================================================

summary_rows = []
for threshold in coverage_thresholds:
    selected = reconstructed_sensitivity[
        np.isclose(
            reconstructed_sensitivity["coverage_threshold_pct"],
            100.0 * threshold,
        )
    ]
    eligible = selected[selected["indicator_eligible"].astype(bool)]
    recovered = eligible[eligible["recovery_status"] == "Recovered"]

    summary_rows.append(
        {
            "coverage_threshold_pct": 100.0 * threshold,
            "total_events": len(selected),
            "eligible_events": int(selected["indicator_eligible"].sum()),
            "eligible_events_pct": 100.0 * float(
                selected["indicator_eligible"].mean()
            ),
            "suppression_events": int(
                (eligible["response_direction"] == "Suppression").sum()
            ),
            "enhancement_events": int(
                (eligible["response_direction"] == "Enhancement").sum()
            ),
            "mixed_events": int(
                (eligible["response_direction"] == "Mixed").sum()
            ),
            "median_retention_ratio": float(
                eligible["chlorophyll_retention_ratio"].median()
            ),
            "median_maximum_suppression_pct": float(
                eligible["maximum_suppression_pct"].median()
            ),
            "median_cumulative_deficit_days": float(
                eligible["cumulative_deficit_baseline_relative_days"].median()
            ),
            "median_signed_cumulative_response_days": float(
                eligible[
                    "signed_cumulative_response_baseline_relative_days"
                ].median()
            ),
            "median_response_lag_days": float(
                eligible["response_lag_days"].median()
            ),
            "recovered_events": len(recovered),
            "median_recovery_time_days": float(
                recovered["sustained_recovery_time_days"].median()
            ),
            "incomplete_recovery_events": int(
                (eligible["incomplete_recovery"] == 1).sum()
            ),
            "right_censored_events": int(
                eligible["recovery_status"]
                .str.contains("Right-censored", na=False)
                .sum()
            ),
        }
    )

reconstructed_summary = pd.DataFrame(summary_rows)


# ============================================================
# 5. COLUMN-BY-COLUMN COMPARISON
# ============================================================

key_columns = ["coverage_threshold_pct", "corridor_event_id"]
numeric_tolerance = 5e-5


def normalize_boolean(series):
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    return series.astype(str).str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    )


def compare_tables(reconstructed, reported, keys, table_name):
    reconstructed = reconstructed.sort_values(keys).reset_index(drop=True)
    reported = reported.sort_values(keys).reset_index(drop=True)

    missing_columns = sorted(set(reconstructed.columns) - set(reported.columns))
    extra_columns = sorted(set(reported.columns) - set(reconstructed.columns))
    results = {}
    maximum_differences = {}

    results[f"{table_name}_row_count"] = len(reconstructed) == len(reported)
    results[f"{table_name}_missing_columns"] = len(missing_columns) == 0
    results[f"{table_name}_extra_columns"] = len(extra_columns) == 0

    if len(reconstructed) != len(reported) or missing_columns:
        return results, maximum_differences, missing_columns, extra_columns

    for column in reconstructed.columns:
        expected = reconstructed[column]
        observed = reported[column]

        if pd.api.types.is_numeric_dtype(expected):
            expected_values = pd.to_numeric(expected, errors="coerce").to_numpy(float)
            observed_values = pd.to_numeric(observed, errors="coerce").to_numpy(float)
            same_missing = np.array_equal(
                np.isnan(expected_values), np.isnan(observed_values)
            )
            finite = np.isfinite(expected_values) & np.isfinite(observed_values)
            difference = (
                float(np.max(np.abs(expected_values[finite] - observed_values[finite])))
                if finite.any()
                else 0.0
            )
            passed = same_missing and difference <= numeric_tolerance
            maximum_differences[column] = difference
        elif column in {"indicator_eligible", "window_truncated_by_next_event"}:
            expected_values = normalize_boolean(expected)
            observed_values = normalize_boolean(observed)
            passed = bool(expected_values.equals(observed_values))
        else:
            expected_values = expected.fillna("<NA>").astype(str)
            observed_values = observed.fillna("<NA>").astype(str)
            passed = bool(expected_values.equals(observed_values))

        results[f"{table_name}_{column}"] = passed

    return results, maximum_differences, missing_columns, extra_columns


primary_results, primary_differences, primary_missing, primary_extra = compare_tables(
    reconstructed_primary,
    reported_primary,
    key_columns,
    "primary",
)
sensitivity_results, sensitivity_differences, sensitivity_missing, sensitivity_extra = compare_tables(
    reconstructed_sensitivity,
    reported_sensitivity,
    key_columns,
    "sensitivity",
)
summary_results, summary_differences, summary_missing, summary_extra = compare_tables(
    reconstructed_summary,
    reported_summary,
    ["coverage_threshold_pct"],
    "summary",
)


# ============================================================
# 6. STRUCTURAL, SERIES, AND DEFINITION CHECKS
# ============================================================

reconstructed_primary_mask = np.isfinite(ratio) & (coverage >= 0.50)
series_checks = {
    "1058_response_composites": len(composite_time) == 1058,
    "87_ecological_period_events": len(events) == 87,
    "ratio_log_anomaly_agreement": bool(
        np.allclose(
            np.log(ratio[np.isfinite(ratio)]),
            log_anomaly[np.isfinite(ratio)],
            rtol=0,
            atol=5e-6,
        )
    ),
    "primary_quality_mask_reconstructed": bool(
        np.array_equal(stored_primary_mask, reconstructed_primary_mask)
    ),
    "coverage_within_zero_one": bool(
        np.nanmin(coverage) >= 0 and np.nanmax(coverage) <= 1
    ),
    "positive_finite_ratios": bool(
        (ratio[np.isfinite(ratio)] > 0).all()
    ),
    "87_primary_rows": len(reconstructed_primary) == 87,
    "261_sensitivity_rows": len(reconstructed_sensitivity) == 261,
    "70_primary_eligible_events": int(
        reconstructed_primary["indicator_eligible"].sum()
    ) == 70,
}

definition_checks = {
    "definition_primary_threshold": np.isclose(
        definitions.get("primary_coverage_threshold", np.nan), 0.50
    ),
    "definition_sensitivity_thresholds": definitions.get(
        "sensitivity_coverage_thresholds"
    ) == coverage_thresholds,
    "definition_recovery_rule_present": "two consecutive" in str(
        definitions.get("recovery", "")
    ).lower(),
    "definition_mixed_rule_present": "20%" in str(
        definitions.get("mixed_response", "")
    ),
}

all_checks = {
    **series_checks,
    **definition_checks,
    **primary_results,
    **sensitivity_results,
    **summary_results,
}


# ============================================================
# 7. REPORT AND STOP ON ANY DISCREPANCY
# ============================================================

print("STEP 8A INDEPENDENT RECONSTRUCTION VALIDATION")
print("-" * 78)

failed_checks = []
for name, passed in all_checks.items():
    passed = bool(np.asarray(passed).all())
    print(name, "—", "PASS" if passed else "FAIL")
    if not passed:
        failed_checks.append(name)

print("\nMAXIMUM NUMERIC RECONSTRUCTION DIFFERENCES")
print("-" * 78)
for table_name, differences in [
    ("Primary Table 5", primary_differences),
    ("Sensitivity table", sensitivity_differences),
    ("Indicator summary", summary_differences),
]:
    print(table_name)
    for column, difference in differences.items():
        print(f"  {column}: {difference:.10f}")

eligible = reconstructed_primary[
    reconstructed_primary["indicator_eligible"].astype(bool)
]

print("\nPRIMARY RESULT RECONSTRUCTION")
print("-" * 78)
print("Events:", len(reconstructed_primary))
print("Eligible events:", len(eligible))
print(
    "Response classes:",
    eligible["response_direction"].value_counts().to_dict(),
)
print(
    "Recovered events:",
    int((eligible["recovery_status"] == "Recovered").sum()),
)
print(
    "Incomplete recovery events:",
    int((eligible["incomplete_recovery"] == 1).sum()),
)

validation_report = {
    "status": "PASS" if not failed_checks else "FAIL",
    "data_root": str(data_root),
    "numeric_tolerance": numeric_tolerance,
    "number_of_checks": len(all_checks),
    "failed_checks": failed_checks,
    "maximum_numeric_differences": {
        "primary": primary_differences,
        "sensitivity": sensitivity_differences,
        "summary": summary_differences,
    },
    "column_diagnostics": {
        "primary_missing": primary_missing,
        "primary_extra": primary_extra,
        "sensitivity_missing": sensitivity_missing,
        "sensitivity_extra": sensitivity_extra,
        "summary_missing": summary_missing,
        "summary_extra": summary_extra,
    },
}

with open(validation_file, "w", encoding="utf-8") as stream:
    json.dump(validation_report, stream, indent=2)

print("\nValidation report:", validation_file)

if failed_checks:
    raise ValueError(
        "Step 8A validation failed. Do not interpret or plot the resilience "
        f"indicators. Failed checks: {failed_checks}"
    )

print(
    "\nSTEP 8A PASSED: every event-specific indicator, coverage-threshold "
    "sensitivity result, and summary statistic was independently reconstructed "
    "from the archived corridor response series."
)
