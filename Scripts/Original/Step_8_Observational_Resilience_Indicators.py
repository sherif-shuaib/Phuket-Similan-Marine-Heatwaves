from pathlib import Path
import json

import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# 1. PATHS AND PRE-SPECIFIED RULES
# ============================================================

# Support the Google Drive mount locations used in this project. Select a
# mount only when it contains the required Step 8 forcing dataset; a stale
# local directory must not take precedence over the active Drive mount.
candidate_roots = [
    Path("/content/drive/MyDrive/Phuket_Similan_Data"),
    Path("/content/gdrive2/MyDrive/Phuket_Similan_Data"),
    Path("/content/gdrive/MyDrive/Phuket_Similan_Data"),
]
required_relative_file = Path(
    "Analysis_Data/ode_forcing_observations_2003_2025.nc"
)
available_roots = [
    root
    for root in candidate_roots
    if root.exists()
    and (root / required_relative_file).exists()
]
if not available_roots:
    raise FileNotFoundError(
        "No mounted Phuket_Similan_Data folder contains "
        f"{required_relative_file}. Mount Google Drive and confirm that "
        "the forcing dataset is present before running Step 8."
    )
data_root = available_roots[0]
print("Using data root:", data_root)

analysis_folder = data_root / "Analysis_Data"
results_folder = data_root / "Results"
tables_folder = results_folder / "Tables"
tables_folder.mkdir(parents=True, exist_ok=True)

forcing_file = analysis_folder / "ode_forcing_observations_2003_2025.nc"
event_file = analysis_folder / "mhw_corridor_event_catalogue_1985_2025.csv"

table_5_file = tables_folder / "Table_5_Event_Specific_Phytoplankton_Resilience_Indicators.csv"
sensitivity_file = tables_folder / "Table_5_Coverage_Threshold_Sensitivity.csv"
summary_file = tables_folder / "Table_5_Indicator_Summary.csv"
series_file = analysis_folder / "corridor_chlorophyll_response_series_2003_2025.nc"
metadata_file = tables_folder / "Step_8_Indicator_Definitions.json"

analysis_start = pd.Timestamp("2003-01-01")
analysis_end = pd.Timestamp("2025-12-31")
primary_coverage_threshold = 0.50
sensitivity_thresholds = [0.25, 0.50, 0.75]
recovery_lower_ratio = 0.80
recovery_upper_ratio = 1.20
maximum_recovery_window_days = 60
maximum_gap_between_recovery_composites = 24


# ============================================================
# 2. LOAD INPUTS
# ============================================================

for file in [forcing_file, event_file]:
    if not file.exists():
        raise FileNotFoundError(file)

with xr.open_dataset(forcing_file) as source:
    ds = source.load()

events = pd.read_csv(
    event_file,
    parse_dates=["start_date", "end_date", "peak_date"],
)

required_variables = [
    "observed_log_chlorophyll_anomaly",
    "observation_weight",
    "ecological_analysis_mask",
    "ocean_area",
    "corridor_observed_area_fraction",
]
missing_variables = [name for name in required_variables if name not in ds]
if missing_variables:
    raise KeyError("Missing variables: " + ", ".join(missing_variables))

required_event_columns = [
    "corridor_event_id", "start_date", "end_date", "peak_date",
    "duration_days", "maximum_intensity_degC",
    "cumulative_intensity_degC_days", "maximum_category_name",
]
missing_event_columns = [name for name in required_event_columns if name not in events]
if missing_event_columns:
    raise KeyError("Missing event columns: " + ", ".join(missing_event_columns))


# ============================================================
# 3. CONSTRUCT CORRIDOR-SCALE OBSERVED RESPONSE
# ============================================================

composite_time = pd.DatetimeIndex(ds["composite_time"].values)
composite_start = pd.DatetimeIndex(ds["composite_start"].values).normalize()
composite_end = pd.DatetimeIndex(ds["composite_end"].values).normalize()

log_anomaly = ds["observed_log_chlorophyll_anomaly"].values.astype(float)
observation_weight = ds["observation_weight"].values.astype(float)
ecological_mask = ds["ecological_analysis_mask"].values.astype(bool)
ocean_area = ds["ocean_area"].values.astype(float)
reported_coverage = ds["corridor_observed_area_fraction"].values.astype(float)

# Convert log anomalies to an interpretable baseline ratio before aggregation.
cell_ratio = np.exp(log_anomaly)
spatial_weights = observation_weight * ocean_area[None, :, :]
valid = (
    np.isfinite(cell_ratio)
    & np.isfinite(spatial_weights)
    & (spatial_weights > 0)
    & ecological_mask[None, :, :]
)

numerator = np.nansum(np.where(valid, cell_ratio * spatial_weights, 0.0), axis=(1, 2))
denominator = np.nansum(np.where(valid, spatial_weights, 0.0), axis=(1, 2))
corridor_ratio = np.divide(
    numerator,
    denominator,
    out=np.full(len(composite_time), np.nan),
    where=denominator > 0,
)
corridor_log_anomaly = np.log(corridor_ratio)

# Use the archived coverage field as the reproducible quality criterion.
coverage = reported_coverage

if len(composite_time) != 1058:
    raise ValueError("Expected 1058 MODIS composites.")


# ============================================================
# 4. SELECT ECOLOGICAL-PERIOD CORRIDOR EVENTS
# ============================================================

events = events[
    (events["end_date"] >= analysis_start)
    & (events["start_date"] <= analysis_end)
].copy()
events = events.sort_values("start_date").reset_index(drop=True)

if len(events) != 87:
    raise ValueError(f"Expected 87 corridor events in 2003-2025; found {len(events)}.")


# ============================================================
# 5. INDICATOR CALCULATION HELPERS
# ============================================================

def interval_overlap_days(start_a, end_a, start_b, end_b):
    start = max(pd.Timestamp(start_a), pd.Timestamp(start_b))
    end = min(pd.Timestamp(end_a), pd.Timestamp(end_b))
    return max(0, (end - start).days + 1)


def response_classification(ratios, durations):
    proportional = ratios - 1.0
    positive = float(np.sum(np.maximum(proportional, 0.0) * durations))
    negative = float(np.sum(np.maximum(-proportional, 0.0) * durations))
    total_absolute = positive + negative
    signed = positive - negative

    if total_absolute == 0:
        return "No departure"
    if positive > 0 and negative > 0 and abs(signed) <= 0.20 * total_absolute:
        return "Mixed"
    return "Enhancement" if signed > 0 else "Suppression"


def calculate_event_indicators(event_index, coverage_threshold):
    event = events.iloc[event_index]
    event_start = max(pd.Timestamp(event["start_date"]), analysis_start)
    event_end = min(pd.Timestamp(event["end_date"]), analysis_end)

    next_start = (
        pd.Timestamp(events.iloc[event_index + 1]["start_date"])
        if event_index + 1 < len(events)
        else None
    )

    nominal_recovery_end = event_end + pd.Timedelta(days=maximum_recovery_window_days)
    window_end = min(nominal_recovery_end, analysis_end)
    ended_by_next_event = False
    if next_start is not None and next_start <= window_end:
        window_end = next_start - pd.Timedelta(days=1)
        ended_by_next_event = True

    overlaps_window = (composite_end >= event_start) & (composite_start <= window_end)
    overlaps_event = (composite_end >= event_start) & (composite_start <= event_end)
    quality = np.isfinite(corridor_ratio) & (coverage >= coverage_threshold)
    usable_window = overlaps_window & quality
    usable_event = overlaps_event & quality

    window_indices = np.where(usable_window)[0]
    event_indices = np.where(usable_event)[0]

    row = {
        "corridor_event_id": int(event["corridor_event_id"]),
        "start_date": event_start.date().isoformat(),
        "end_date": event_end.date().isoformat(),
        "peak_date": pd.Timestamp(event["peak_date"]).date().isoformat(),
        "duration_days": int(event["duration_days"]),
        "maximum_intensity_degC": float(event["maximum_intensity_degC"]),
        "cumulative_intensity_degC_days": float(event["cumulative_intensity_degC_days"]),
        "maximum_category_name": str(event["maximum_category_name"]),
        "coverage_threshold_pct": 100.0 * coverage_threshold,
        "response_window_end": window_end.date().isoformat(),
        "window_truncated_by_next_event": ended_by_next_event,
        "usable_event_composites": int(len(event_indices)),
        "usable_window_composites": int(len(window_indices)),
    }

    eligible = len(event_indices) >= 1 and len(window_indices) >= 2
    row["indicator_eligible"] = eligible

    indicator_names = [
        "chlorophyll_retention_ratio", "maximum_suppression_pct",
        "cumulative_deficit_baseline_relative_days",
        "signed_cumulative_response_baseline_relative_days",
        "response_lag_days", "post_event_overshoot_pct",
        "sustained_recovery_time_days", "incomplete_recovery",
    ]

    if not eligible:
        row.update({name: np.nan for name in indicator_names})
        row["response_direction"] = "Insufficient data"
        row["recovery_status"] = "Insufficient data"
        return row

    ratios = corridor_ratio[window_indices]
    durations = np.array([
        interval_overlap_days(
            composite_start[k], composite_end[k], event_start, window_end
        )
        for k in window_indices
    ], dtype=float)

    minimum_ratio = float(np.min(ratios))
    row["chlorophyll_retention_ratio"] = min(1.0, minimum_ratio)
    row["maximum_suppression_pct"] = 100.0 * max(0.0, 1.0 - minimum_ratio)
    row["cumulative_deficit_baseline_relative_days"] = float(
        np.sum(np.maximum(0.0, 1.0 - ratios) * durations)
    )
    row["signed_cumulative_response_baseline_relative_days"] = float(
        np.sum((ratios - 1.0) * durations)
    )
    row["response_direction"] = response_classification(ratios, durations)

    departure = np.abs(ratios - 1.0)
    response_index = window_indices[int(np.argmax(departure))]
    response_date = composite_time[response_index].normalize()
    row["response_date"] = response_date.date().isoformat()
    row["response_lag_days"] = int(
        (response_date - pd.Timestamp(event["peak_date"]).normalize()).days
    )

    post_event = window_indices[composite_time[window_indices].normalize() > event_end]
    if len(post_event):
        row["post_event_overshoot_pct"] = 100.0 * max(
            0.0, float(np.max(corridor_ratio[post_event]) - 1.0)
        )
    else:
        row["post_event_overshoot_pct"] = np.nan

    recovery_date = None
    if len(post_event) >= 2:
        for first, second in zip(post_event[:-1], post_event[1:]):
            first_ratio = corridor_ratio[first]
            second_ratio = corridor_ratio[second]
            gap = (composite_time[second] - composite_time[first]).days
            first_inside = recovery_lower_ratio <= first_ratio <= recovery_upper_ratio
            second_inside = recovery_lower_ratio <= second_ratio <= recovery_upper_ratio
            if first_inside and second_inside and gap <= maximum_gap_between_recovery_composites:
                recovery_date = composite_time[first].normalize()
                break

    if recovery_date is not None:
        row["sustained_recovery_time_days"] = max(0, (recovery_date - event_end).days)
        row["incomplete_recovery"] = 0
        row["recovery_status"] = "Recovered"
    else:
        row["sustained_recovery_time_days"] = np.nan
        if window_end < nominal_recovery_end and window_end == analysis_end:
            row["incomplete_recovery"] = np.nan
            row["recovery_status"] = "Right-censored at study end"
        elif ended_by_next_event:
            row["incomplete_recovery"] = 1
            row["recovery_status"] = "Not recovered before next MHW"
        elif window_end >= nominal_recovery_end:
            row["incomplete_recovery"] = 1
            row["recovery_status"] = "Not recovered within 60 days"
        else:
            row["incomplete_recovery"] = np.nan
            row["recovery_status"] = "Right-censored"

    return row


# ============================================================
# 6. CALCULATE PRIMARY AND SENSITIVITY RESULTS
# ============================================================

all_results = []
for threshold in sensitivity_thresholds:
    for event_index in range(len(events)):
        all_results.append(calculate_event_indicators(event_index, threshold))

sensitivity = pd.DataFrame(all_results)
primary = sensitivity[
    np.isclose(sensitivity["coverage_threshold_pct"], 100 * primary_coverage_threshold)
].copy()

primary.to_csv(table_5_file, index=False)
sensitivity.to_csv(sensitivity_file, index=False)


# ============================================================
# 7. CREATE INDICATOR SUMMARY
# ============================================================

summary_rows = []
for threshold in sensitivity_thresholds:
    selected = sensitivity[
        np.isclose(sensitivity["coverage_threshold_pct"], 100 * threshold)
    ]
    eligible = selected[selected["indicator_eligible"]]
    recovered = eligible[eligible["recovery_status"] == "Recovered"]

    summary_rows.append({
        "coverage_threshold_pct": 100 * threshold,
        "total_events": len(selected),
        "eligible_events": int(selected["indicator_eligible"].sum()),
        "eligible_events_pct": 100 * float(selected["indicator_eligible"].mean()),
        "suppression_events": int((eligible["response_direction"] == "Suppression").sum()),
        "enhancement_events": int((eligible["response_direction"] == "Enhancement").sum()),
        "mixed_events": int((eligible["response_direction"] == "Mixed").sum()),
        "median_retention_ratio": float(eligible["chlorophyll_retention_ratio"].median()),
        "median_maximum_suppression_pct": float(eligible["maximum_suppression_pct"].median()),
        "median_cumulative_deficit_days": float(
            eligible["cumulative_deficit_baseline_relative_days"].median()
        ),
        "median_signed_cumulative_response_days": float(
            eligible["signed_cumulative_response_baseline_relative_days"].median()
        ),
        "median_response_lag_days": float(eligible["response_lag_days"].median()),
        "recovered_events": len(recovered),
        "median_recovery_time_days": float(recovered["sustained_recovery_time_days"].median()),
        "incomplete_recovery_events": int((eligible["incomplete_recovery"] == 1).sum()),
        "right_censored_events": int(
            eligible["recovery_status"].str.contains("Right-censored", na=False).sum()
        ),
    })

summary = pd.DataFrame(summary_rows)
summary.to_csv(summary_file, index=False)


# ============================================================
# 8. SAVE CORRIDOR RESPONSE SERIES AND DEFINITIONS
# ============================================================

series_ds = xr.Dataset(
    data_vars={
        "corridor_chlorophyll_ratio": ("composite_time", corridor_ratio.astype(np.float32)),
        "corridor_log_chlorophyll_anomaly": (
            "composite_time", corridor_log_anomaly.astype(np.float32)
        ),
        "corridor_observed_area_fraction": ("composite_time", coverage.astype(np.float32)),
        "primary_quality_mask": (
            "composite_time",
            (np.isfinite(corridor_ratio) & (coverage >= primary_coverage_threshold)).astype(np.uint8),
        ),
    },
    coords={
        "composite_time": composite_time,
        "composite_start": ("composite_time", composite_start),
        "composite_end": ("composite_time", composite_end),
    },
    attrs={
        "title": "Corridor-scale observed Chlorophyll-a response series",
        "ratio_definition": "Area- and retrieval-weighted mean of exp(cell log anomaly)",
        "primary_coverage_threshold": primary_coverage_threshold,
        "temporal_coverage": "2003-01-01 to 2025-12-31",
    },
)
series_ds["corridor_chlorophyll_ratio"].attrs["units"] = "1"
series_ds["corridor_log_chlorophyll_anomaly"].attrs["units"] = "1"
series_ds["corridor_observed_area_fraction"].attrs["units"] = "1"
series_ds.to_netcdf(series_file)

definitions = {
    "primary_coverage_threshold": primary_coverage_threshold,
    "sensitivity_coverage_thresholds": sensitivity_thresholds,
    "event_response_window": "Event start to earliest of event end plus 60 days, next MHW minus one day, or 2025-12-31",
    "minimum_data": "At least one usable event-overlapping composite and at least two usable response-window composites",
    "chlorophyll_retention": "min(1, minimum observed Chlorophyll-a/baseline ratio)",
    "maximum_suppression_pct": "100*max(0, 1-minimum ratio)",
    "cumulative_deficit": "sum(max(0,1-ratio)*overlap days)",
    "signed_cumulative_response": "sum((ratio-1)*overlap days)",
    "response_lag": "Date of maximum absolute proportional departure minus event peak-heat date",
    "recovery": "First of two consecutive usable post-event composites with ratios in [0.8,1.2] and midpoint gap <=24 days",
    "overshoot": "100*max(0, maximum post-event ratio-1)",
    "mixed_response": "Both positive and negative responses present and absolute signed integral <=20% of total absolute integral",
}
with open(metadata_file, "w", encoding="utf-8") as stream:
    json.dump(definitions, stream, indent=2)


# ============================================================
# 9. VALIDATION
# ============================================================

eligible_primary = primary[primary["indicator_eligible"]]
checks = {
    "87_primary_event_rows": len(primary) == 87,
    "261_sensitivity_rows": len(sensitivity) == 87 * 3,
    "one_row_per_primary_event": primary["corridor_event_id"].is_unique,
    "all_thresholds_present": set(sensitivity["coverage_threshold_pct"].unique()) == {25.0, 50.0, 75.0},
    "retention_in_zero_one": bool(
        eligible_primary["chlorophyll_retention_ratio"].between(0, 1).all()
    ),
    "suppression_nonnegative": bool(
        (eligible_primary["maximum_suppression_pct"] >= 0).all()
    ),
    "deficit_nonnegative": bool(
        (eligible_primary["cumulative_deficit_baseline_relative_days"] >= 0).all()
    ),
    "incomplete_recovery_valid": bool(
        eligible_primary["incomplete_recovery"].dropna().isin([0, 1]).all()
    ),
    "all_outputs_created": all(
        file.exists()
        for file in [table_5_file, sensitivity_file, summary_file, series_file, metadata_file]
    ),
}

print("STEP 8 VALIDATION")
print("-" * 72)
for name, passed in checks.items():
    print(name, "—", "PASS" if bool(passed) else "FAIL")

print("\nPRIMARY 50% COVERAGE RESULTS")
print("-" * 72)
print("Total MHW events:", len(primary))
print("Indicator-eligible events:", len(eligible_primary))
print("Suppression responses:", int((eligible_primary["response_direction"] == "Suppression").sum()))
print("Enhancement responses:", int((eligible_primary["response_direction"] == "Enhancement").sum()))
print("Mixed responses:", int((eligible_primary["response_direction"] == "Mixed").sum()))
print("Median retention ratio:", round(float(eligible_primary["chlorophyll_retention_ratio"].median()), 4))
print("Median maximum suppression:", round(float(eligible_primary["maximum_suppression_pct"].median()), 2), "%")
print("Median cumulative deficit:", round(float(eligible_primary["cumulative_deficit_baseline_relative_days"].median()), 3), "baseline-relative days")
print("Median signed response:", round(float(eligible_primary["signed_cumulative_response_baseline_relative_days"].median()), 3), "baseline-relative days")
print("Median response lag:", round(float(eligible_primary["response_lag_days"].median()), 2), "days")
print("Recovered events:", int((eligible_primary["recovery_status"] == "Recovered").sum()))
print("Incomplete recovery events:", int((eligible_primary["incomplete_recovery"] == 1).sum()))
print("Right-censored events:", int(eligible_primary["recovery_status"].str.contains("Right-censored", na=False).sum()))

print("\nCOVERAGE-THRESHOLD SENSITIVITY")
print("-" * 72)
print(summary.to_string(index=False))

print("\nSaved outputs")
print("Table 5:", table_5_file)
print("Sensitivity table:", sensitivity_file)
print("Indicator summary:", summary_file)
print("Response series:", series_file)
print("Definitions:", metadata_file)

if not all(bool(value) for value in checks.values()):
    raise ValueError("Step 8 validation failed.")

print(
    "\nSTEP 8 PASSED: event-specific observational resilience indicators "
    "were calculated with explicit coverage, censoring and sensitivity rules."
)
