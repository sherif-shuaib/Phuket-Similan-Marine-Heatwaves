from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

data_root = Path("/content/drive/MyDrive/Phuket_Similan_Data")
analysis_folder = data_root / "Analysis_Data"
tables_folder = data_root / "Results" / "Tables"
tables_folder.mkdir(parents=True, exist_ok=True)

forcing_file = analysis_folder / "ode_forcing_observations_2003_2025.nc"
model_summary_file = tables_folder / "ODE_Candidate_Model_Cross_Validation_Summary.csv"
performance_file = tables_folder / "ODE_Selected_Model_Performance.csv"

table_5_file = tables_folder / "Table_5_ODE_Failure_Diagnostics.csv"
table_6_file = tables_folder / "Table_6_Spatial_Exposure_Response_Diagnostics.csv"
benchmark_file = tables_folder / "Step_7A_Distributed_Lag_Benchmark.csv"
decision_file = tables_folder / "Step_7A_Diagnostic_Decision.json"

development_years = range(2003, 2021)
validation_years = range(2021, 2026)
minimum_correlation_n = 20
minimum_cell_n = 50


# ============================================================
# 2. LOAD AND VALIDATE INPUTS
# ============================================================

if not forcing_file.exists():
    raise FileNotFoundError(forcing_file)

with xr.open_dataset(forcing_file) as source:
    ds = source.load()

required = [
    "observed_log_chlorophyll_anomaly",
    "observation_weight",
    "ecological_analysis_mask",
    "ocean_area",
    "composite_cumulative_mhw_exposure",
    "lag1_cumulative_mhw_exposure",
    "lag2_cumulative_mhw_exposure",
    "composite_mean_standardized_wind_anomaly",
    "lag1_standardized_wind_anomaly",
    "lag2_standardized_wind_anomaly",
    "corridor_observed_area_fraction",
    "development_period",
    "independent_validation_period",
]

missing = [name for name in required if name not in ds]
if missing:
    raise KeyError("Missing required variables: " + ", ".join(missing))

time = pd.DatetimeIndex(ds["composite_time"].values)
years = time.year.to_numpy()
months = time.month.to_numpy()

ecological_mask = ds["ecological_analysis_mask"].values.astype(bool)
area = ds["ocean_area"].values.astype(float)
area = np.where(ecological_mask, area, np.nan)

response = ds["observed_log_chlorophyll_anomaly"].values.astype(float)
observation_weight = ds["observation_weight"].values.astype(float)

development_flag = ds["development_period"].values.astype(bool)
validation_flag = ds["independent_validation_period"].values.astype(bool)

predictor_names = {
    "exposure_current": "composite_cumulative_mhw_exposure",
    "exposure_lag1": "lag1_cumulative_mhw_exposure",
    "exposure_lag2": "lag2_cumulative_mhw_exposure",
    "wind_current": "composite_mean_standardized_wind_anomaly",
    "wind_lag1": "lag1_standardized_wind_anomaly",
    "wind_lag2": "lag2_standardized_wind_anomaly",
}

predictor_fields = {
    short_name: ds[variable].values.astype(float)
    for short_name, variable in predictor_names.items()
}

print("Required Step 7A inputs found.")
print("Composites:", len(time))
print("Ecological cells:", int(ecological_mask.sum()))


# ============================================================
# 3. AREA-WEIGHTED CORRIDOR SERIES
# ============================================================

def weighted_spatial_mean(values, weights):
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    numerator = np.nansum(np.where(valid, values * weights, 0.0), axis=(1, 2))
    denominator = np.nansum(np.where(valid, weights, 0.0), axis=(1, 2))
    return np.divide(
        numerator,
        denominator,
        out=np.full(values.shape[0], np.nan, dtype=float),
        where=denominator > 0,
    )


response_weights = observation_weight * area[None, :, :]
corridor_response = weighted_spatial_mean(response, response_weights)

forcing_weights = np.where(ecological_mask, area, np.nan)[None, :, :]
corridor_predictors = {
    name: weighted_spatial_mean(values, np.broadcast_to(forcing_weights, values.shape))
    for name, values in predictor_fields.items()
}

coverage = ds["corridor_observed_area_fraction"].values.astype(float)

season = np.full(len(time), "Transition", dtype=object)
season[np.isin(months, [11, 12, 1, 2])] = "Northeast monsoon"
season[np.isin(months, [3, 4])] = "Pre-monsoon"
season[np.isin(months, [5, 6, 7, 8, 9])] = "Southwest monsoon"

corridor = pd.DataFrame({
    "time": time,
    "year": years,
    "month": months,
    "season": season,
    "response": corridor_response,
    "coverage": coverage,
    **corridor_predictors,
})


# ============================================================
# 4. CORRELATION HELPERS
# ============================================================

def safe_correlations(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    x_valid = np.asarray(x)[valid]
    y_valid = np.asarray(y)[valid]
    n = len(x_valid)

    result = {
        "n": n,
        "pearson_r": np.nan,
        "pearson_p": np.nan,
        "spearman_rho": np.nan,
        "spearman_p": np.nan,
    }

    if n < minimum_correlation_n:
        return result
    if np.nanstd(x_valid) == 0 or np.nanstd(y_valid) == 0:
        return result

    pearson = stats.pearsonr(x_valid, y_valid)
    spearman = stats.spearmanr(x_valid, y_valid)
    result.update({
        "pearson_r": float(pearson.statistic),
        "pearson_p": float(pearson.pvalue),
        "spearman_rho": float(spearman.statistic),
        "spearman_p": float(spearman.pvalue),
    })
    return result


def period_mask(period_name):
    if period_name == "Development 2003-2020":
        return development_flag
    if period_name == "Independent validation 2021-2025":
        return validation_flag
    if period_name == "Validation excluding 2024":
        return validation_flag & (years != 2024)
    return np.ones(len(time), dtype=bool)


# ============================================================
# 5. TABLE 5: CORRIDOR DIAGNOSTICS
# ============================================================

diagnostic_rows = []
periods = [
    "All years 2003-2025",
    "Development 2003-2020",
    "Independent validation 2021-2025",
    "Validation excluding 2024",
]

diagnostic_predictors = list(corridor_predictors) + ["coverage"]

for period in periods:
    base_mask = period_mask(period)

    for predictor in diagnostic_predictors:
        correlation = safe_correlations(
            corridor.loc[base_mask, predictor].to_numpy(),
            corridor.loc[base_mask, "response"].to_numpy(),
        )
        diagnostic_rows.append({
            "analysis": "Overall association",
            "period": period,
            "season": "All seasons",
            "predictor": predictor,
            **correlation,
        })

    for season_name in [
        "Northeast monsoon",
        "Pre-monsoon",
        "Southwest monsoon",
        "Transition",
    ]:
        selected = base_mask & (season == season_name)
        for predictor in diagnostic_predictors:
            correlation = safe_correlations(
                corridor.loc[selected, predictor].to_numpy(),
                corridor.loc[selected, "response"].to_numpy(),
            )
            diagnostic_rows.append({
                "analysis": "Season-stratified association",
                "period": period,
                "season": season_name,
                "predictor": predictor,
                **correlation,
            })

table_5 = pd.DataFrame(diagnostic_rows)
table_5["significant_0_05"] = table_5["spearman_p"] < 0.05
table_5.to_csv(table_5_file, index=False)


# ============================================================
# 6. TABLE 6: CELL-LEVEL SPATIAL DIAGNOSTICS
# ============================================================

spatial_rows = []

for cell_id, (i, j) in enumerate(np.argwhere(ecological_mask), start=1):
    y = response[:, i, j]
    row = {
        "cell_id": cell_id,
        "lat_index": int(i),
        "lon_index": int(j),
        "latitude": float(ds["lat"].values[i]),
        "longitude": float(ds["lon"].values[j]),
        "n_observed": int(np.isfinite(y).sum()),
    }

    for period_label, selected_period in [
        ("development", development_flag),
        ("validation", validation_flag),
    ]:
        y_period = y[selected_period]
        row[f"n_{period_label}"] = int(np.isfinite(y_period).sum())

        for predictor_name in [
            "exposure_current",
            "exposure_lag1",
            "exposure_lag2",
            "wind_current",
        ]:
            x_period = predictor_fields[predictor_name][selected_period, i, j]
            valid = np.isfinite(x_period) & np.isfinite(y_period)

            if valid.sum() >= minimum_cell_n and np.std(x_period[valid]) > 0:
                correlation = stats.spearmanr(x_period[valid], y_period[valid])
                rho = float(correlation.statistic)
                p_value = float(correlation.pvalue)
            else:
                rho = np.nan
                p_value = np.nan

            row[f"{period_label}_{predictor_name}_rho"] = rho
            row[f"{period_label}_{predictor_name}_p"] = p_value

        exposure = predictor_fields["exposure_current"][selected_period, i, j]
        valid = np.isfinite(exposure) & np.isfinite(y_period)
        exposed = valid & (exposure > 0)
        unexposed = valid & (exposure == 0)
        row[f"{period_label}_n_exposed"] = int(exposed.sum())
        row[f"{period_label}_mean_response_exposed"] = (
            float(np.mean(y_period[exposed])) if exposed.sum() else np.nan
        )
        row[f"{period_label}_mean_response_unexposed"] = (
            float(np.mean(y_period[unexposed])) if unexposed.sum() else np.nan
        )
        row[f"{period_label}_exposed_minus_unexposed"] = (
            row[f"{period_label}_mean_response_exposed"]
            - row[f"{period_label}_mean_response_unexposed"]
        )

    spatial_rows.append(row)

table_6 = pd.DataFrame(spatial_rows)
table_6.to_csv(table_6_file, index=False)


# ============================================================
# 7. BLOCKED DISTRIBUTED-LAG BENCHMARK
# ============================================================

candidate_models = {
    "D0_intercept_only": [],
    "D1_current_exposure": ["exposure_current"],
    "D2_distributed_exposure": [
        "exposure_current", "exposure_lag1", "exposure_lag2"
    ],
    "D3_exposure_and_wind": [
        "exposure_current", "exposure_lag1", "exposure_lag2",
        "wind_current", "wind_lag1", "wind_lag2",
    ],
}


def fit_linear_model(frame, predictors, training_mask, prediction_mask):
    columns = ["response"] + predictors
    train = frame.loc[training_mask, columns].dropna()
    predict = frame.loc[prediction_mask, columns].dropna()

    if len(train) < 30 or len(predict) == 0:
        return None

    y_train = train["response"].to_numpy(float)
    y_test = predict["response"].to_numpy(float)

    if predictors:
        X_train_raw = train[predictors].to_numpy(float)
        X_test_raw = predict[predictors].to_numpy(float)
        centre = X_train_raw.mean(axis=0)
        scale = X_train_raw.std(axis=0)
        scale[scale == 0] = 1.0
        X_train = np.column_stack([
            np.ones(len(X_train_raw)), (X_train_raw - centre) / scale
        ])
        X_test = np.column_stack([
            np.ones(len(X_test_raw)), (X_test_raw - centre) / scale
        ])
    else:
        X_train = np.ones((len(train), 1))
        X_test = np.ones((len(predict), 1))

    coefficients, _, _, _ = np.linalg.lstsq(X_train, y_train, rcond=None)
    predicted = X_test @ coefficients
    residual = y_test - predicted
    rmse = float(np.sqrt(np.mean(residual**2)))
    mae = float(np.mean(np.abs(residual)))
    bias = float(np.mean(predicted - y_test))
    denominator = float(np.sum((y_test - np.mean(y_test)) ** 2))
    r_squared = (
        float(1 - np.sum(residual**2) / denominator)
        if denominator > 0 else np.nan
    )
    correlation = (
        float(np.corrcoef(y_test, predicted)[0, 1])
        if np.std(y_test) > 0 and np.std(predicted) > 0 else np.nan
    )

    return {
        "n_train": len(train),
        "n_test": len(predict),
        "rmse": rmse,
        "mae": mae,
        "bias": bias,
        "correlation": correlation,
        "r_squared": r_squared,
    }


benchmark_rows = []

# Leave-one-year-out development-period evaluation.
for model_name, predictors in candidate_models.items():
    for held_out_year in development_years:
        train_mask = development_flag & (years != held_out_year)
        test_mask = development_flag & (years == held_out_year)
        result = fit_linear_model(corridor, predictors, train_mask, test_mask)
        if result:
            benchmark_rows.append({
                "evaluation": "Development leave-one-year-out",
                "model": model_name,
                "held_out_year": held_out_year,
                **result,
            })

# Untouched 2021-2025 validation evaluation.
for model_name, predictors in candidate_models.items():
    for label, test_mask in [
        ("Independent validation 2021-2025", validation_flag),
        ("Validation excluding 2024", validation_flag & (years != 2024)),
    ]:
        result = fit_linear_model(corridor, predictors, development_flag, test_mask)
        if result:
            benchmark_rows.append({
                "evaluation": label,
                "model": model_name,
                "held_out_year": np.nan,
                **result,
            })

benchmark = pd.DataFrame(benchmark_rows)
benchmark.to_csv(benchmark_file, index=False)


# ============================================================
# 8. EVIDENCE-BASED DECISION SUMMARY
# ============================================================

validation_benchmark = benchmark[
    benchmark["evaluation"] == "Independent validation 2021-2025"
].copy()

baseline_row = validation_benchmark[
    validation_benchmark["model"] == "D0_intercept_only"
].iloc[0]

predictive_rows = validation_benchmark[
    validation_benchmark["model"] != "D0_intercept_only"
].copy()
predictive_rows["rmse_improvement_over_intercept_pct"] = (
    100 * (baseline_row["rmse"] - predictive_rows["rmse"]) / baseline_row["rmse"]
)
best_predictive = predictive_rows.sort_values("rmse").iloc[0]

development_overall = table_5[
    (table_5["analysis"] == "Overall association")
    & (table_5["period"] == "Development 2003-2020")
    & (table_5["predictor"].str.startswith("exposure"))
]

validation_overall = table_5[
    (table_5["analysis"] == "Overall association")
    & (table_5["period"] == "Independent validation 2021-2025")
    & (table_5["predictor"].str.startswith("exposure"))
]

same_direction = False
for predictor in ["exposure_current", "exposure_lag1", "exposure_lag2"]:
    dev = development_overall[development_overall["predictor"] == predictor]
    val = validation_overall[validation_overall["predictor"] == predictor]
    if len(dev) and len(val):
        dev_rho = float(dev.iloc[0]["spearman_rho"])
        val_rho = float(val.iloc[0]["spearman_rho"])
        if np.isfinite(dev_rho) and np.isfinite(val_rho) and dev_rho * val_rho > 0:
            same_direction = True

recommend_revision = bool(
    best_predictive["rmse_improvement_over_intercept_pct"] >= 5
    and best_predictive["r_squared"] > 0
    and same_direction
)

decision = {
    "benchmark_model": "M0 recovery-only ODE",
    "best_diagnostic_regression": str(best_predictive["model"]),
    "best_validation_rmse": float(best_predictive["rmse"]),
    "intercept_only_validation_rmse": float(baseline_row["rmse"]),
    "rmse_improvement_over_intercept_pct": float(
        best_predictive["rmse_improvement_over_intercept_pct"]
    ),
    "best_validation_r_squared": float(best_predictive["r_squared"]),
    "exposure_direction_reproduced_between_periods": same_direction,
    "diagnostically_justified_ode_revision": recommend_revision,
    "decision_rule": (
        "Permit one ODE revision only if validation RMSE improves by at least "
        "5%, validation R-squared is positive, and at least one exposure lag "
        "has the same association direction in development and validation."
    ),
}

with open(decision_file, "w", encoding="utf-8") as stream:
    json.dump(decision, stream, indent=2)


# ============================================================
# 9. FINAL VALIDATION AND PRINTED SUMMARY
# ============================================================

checks = {
    "1058_composites": len(time) == 1058,
    "248_ecological_cells": int(ecological_mask.sum()) == 248,
    "table_5_created": table_5_file.exists() and len(table_5) > 0,
    "table_6_created": table_6_file.exists() and len(table_6) == 248,
    "benchmark_created": benchmark_file.exists() and len(benchmark) > 0,
    "decision_record_created": decision_file.exists(),
    "all_development_folds_present": (
        len(benchmark[benchmark["evaluation"] == "Development leave-one-year-out"])
        == 18 * len(candidate_models)
    ),
    "all_validation_models_present": len(validation_benchmark) == len(candidate_models),
}

print("\nSTEP 7A DIAGNOSTIC VALIDATION")
print("-" * 72)
for name, passed in checks.items():
    print(name, "—", "PASS" if bool(passed) else "FAIL")

print("\nCORRIDOR EXPOSURE ASSOCIATIONS")
print("-" * 72)
display_columns = [
    "period", "predictor", "n", "spearman_rho", "spearman_p"
]
print(
    table_5[
        (table_5["analysis"] == "Overall association")
        & (table_5["predictor"].str.startswith("exposure"))
    ][display_columns].to_string(index=False)
)

print("\nDISTRIBUTED-LAG VALIDATION BENCHMARK")
print("-" * 72)
print(
    validation_benchmark[
        ["model", "n_test", "rmse", "mae", "correlation", "r_squared"]
    ].to_string(index=False)
)

print("\nDIAGNOSTIC DECISION")
print("-" * 72)
for key, value in decision.items():
    print(f"{key}: {value}")

print("\nSaved outputs")
print("Table 5:", table_5_file)
print("Table 6:", table_6_file)
print("Benchmark:", benchmark_file)
print("Decision record:", decision_file)

if not all(bool(value) for value in checks.values()):
    raise ValueError("Step 7A structural validation failed.")

print(
    "\nSTEP 7A PASSED: the failure of the original thermal ODE has been "
    "diagnosed without altering the original M0 model-selection result."
)
