from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

try:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
except ImportError as error:
    raise ImportError(
        "statsmodels is required. In Colab, run: !pip install -q statsmodels"
    ) from error


# ============================================================
# 1. PATHS AND PRE-SPECIFIED ANALYSIS RULES
# ============================================================

candidate_roots = [
    Path("/content/drive/MyDrive/Phuket_Similan_Data"),
    Path("/content/gdrive2/MyDrive/Phuket_Similan_Data"),
    Path("/content/gdrive/MyDrive/Phuket_Similan_Data"),
]

required_relative_files = [
    Path("Analysis_Data/ode_forcing_observations_2003_2025.nc"),
    Path("Analysis_Data/mhw_corridor_event_catalogue_1985_2025.csv"),
    Path("Results/Tables/Table_5_Coverage_Threshold_Sensitivity.csv"),
    Path("Harmonized_Data/era5_wind_common_grid_2003_2025.nc"),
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
        "No mounted data archive contains every Step 8B input. Checked:\n"
        + checked
    )

data_root = available_roots[0]
analysis_folder = data_root / "Analysis_Data"
tables_folder = data_root / "Results" / "Tables"
tables_folder.mkdir(parents=True, exist_ok=True)

forcing_file = analysis_folder / "ode_forcing_observations_2003_2025.nc"
event_file = analysis_folder / "mhw_corridor_event_catalogue_1985_2025.csv"
indicator_file = tables_folder / "Table_5_Coverage_Threshold_Sensitivity.csv"
wind_file = data_root / "Harmonized_Data" / "era5_wind_common_grid_2003_2025.nc"

event_dataset_file = tables_folder / "Step_8B_Event_Level_Analysis_Dataset.csv"
correlation_file = tables_folder / "Step_8B_Predictor_Correlation_Diagnostics.csv"
table_6_file = tables_folder / "Table_6_Resilience_Indicator_Associations.csv"
table_7_file = tables_folder / "Table_7_Incomplete_Recovery_Logistic_Models.csv"
eligibility_file = tables_folder / "Step_8B_Eligibility_Diagnostics.csv"
sensitivity_output_file = tables_folder / "Step_8B_Association_Sensitivity_Analysis.csv"
decision_file = tables_folder / "Step_8B_Analysis_Record.json"

analysis_start = pd.Timestamp("2003-01-01")
analysis_end = pd.Timestamp("2025-12-31")
primary_threshold = 50.0
bootstrap_replicates = 2000
random_seed = 8122026
collinearity_threshold = 0.70

# Operational seasonal strata for analysis. They are used as adjustment
# categories, not as mechanistic claims about nutrient or circulation regimes.
season_by_month = {
    12: "Northeast monsoon",
    1: "Northeast monsoon",
    2: "Northeast monsoon",
    3: "Pre-monsoon transition",
    4: "Pre-monsoon transition",
    5: "Pre-monsoon transition",
    6: "Southwest monsoon",
    7: "Southwest monsoon",
    8: "Southwest monsoon",
    9: "Southwest monsoon",
    10: "Post-monsoon transition",
    11: "Post-monsoon transition",
}
season_order = [
    "Northeast monsoon",
    "Pre-monsoon transition",
    "Southwest monsoon",
    "Post-monsoon transition",
]

print("Using data root:", data_root)


# ============================================================
# 2. LOAD AND VALIDATE INPUTS
# ============================================================

with xr.open_dataset(forcing_file) as source:
    forcing = source.load()
with xr.open_dataset(wind_file) as source:
    wind = source.load()

events = pd.read_csv(
    event_file,
    parse_dates=["start_date", "end_date", "peak_date"],
)
indicators = pd.read_csv(
    indicator_file,
    parse_dates=["start_date", "end_date", "peak_date", "response_window_end"],
)

required_forcing = [
    "daily_standardized_wind_anomaly",
    "daily_wind_baseline",
    "wind_residual_sd",
    "ecological_analysis_mask",
    "ocean_area",
]
required_wind = ["wind_speed", "wind_speed_boundary_nearest"]
required_event_columns = [
    "corridor_event_id",
    "start_date",
    "end_date",
    "duration_days",
    "maximum_intensity_degC",
    "cumulative_intensity_degC_days",
    "maximum_cell_mhw_area_coverage_pct",
]

missing_forcing = [name for name in required_forcing if name not in forcing]
missing_wind = [name for name in required_wind if name not in wind]
missing_events = [name for name in required_event_columns if name not in events]
if missing_forcing:
    raise KeyError("Missing forcing variables: " + ", ".join(missing_forcing))
if missing_wind:
    raise KeyError("Missing wind variables: " + ", ".join(missing_wind))
if missing_events:
    raise KeyError("Missing event columns: " + ", ".join(missing_events))

events = events[
    (events["end_date"] >= analysis_start)
    & (events["start_date"] <= analysis_end)
].copy()
events = events.sort_values("start_date").reset_index(drop=True)
if len(events) != 87:
    raise ValueError(f"Expected 87 ecological-period events; found {len(events)}.")


# ============================================================
# 3. CONSTRUCT CORRIDOR DAILY WIND ANOMALIES
# ============================================================

daily_time = pd.DatetimeIndex(forcing["daily_time"].values).normalize()
wind_time_name = "time" if "time" in wind.coords else "daily_time"
wind_time = pd.DatetimeIndex(wind[wind_time_name].values).normalize()
if not daily_time.equals(wind_time):
    raise ValueError("Forcing and harmonized-wind daily dates do not agree.")

ecological_mask = forcing["ecological_analysis_mask"].values.astype(bool)
ocean_area = forcing["ocean_area"].values.astype(float)
area_weights = np.where(ecological_mask, ocean_area, 0.0)
area_weights = area_weights / np.sum(area_weights)


def weighted_daily_mean(values):
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values) & ecological_mask[None, :, :]
    numerator = np.nansum(
        np.where(valid, values * area_weights[None, :, :], 0.0),
        axis=(1, 2),
    )
    denominator = np.nansum(
        np.where(valid, area_weights[None, :, :], 0.0),
        axis=(1, 2),
    )
    return np.divide(
        numerator,
        denominator,
        out=np.full(values.shape[0], np.nan),
        where=denominator > 0,
    )


primary_cell_z = forcing["daily_standardized_wind_anomaly"].values.astype(float)
primary_corridor_z = weighted_daily_mean(primary_cell_z)

# Boundary-nearest sensitivity uses the same cell-specific seasonal baseline
# and residual scale as the primary wind series, changing only the boundary
# interpolation values.
boundary_speed = wind["wind_speed_boundary_nearest"].transpose(
    wind_time_name, "lat", "lon"
).values.astype(float)
wind_baseline = forcing["daily_wind_baseline"].values.astype(float)
wind_residual_sd = forcing["wind_residual_sd"].values.astype(float)
boundary_cell_z = np.divide(
    boundary_speed - wind_baseline,
    wind_residual_sd[None, :, :],
    out=np.full_like(boundary_speed, np.nan),
    where=np.isfinite(wind_residual_sd[None, :, :])
    & (wind_residual_sd[None, :, :] > 0),
)
boundary_corridor_z = weighted_daily_mean(boundary_cell_z)


def summarize_event_wind(start_date, end_date, daily_series):
    selected = (daily_time >= start_date) & (daily_time <= end_date)
    values = daily_series[selected]
    if len(values) == 0 or not np.isfinite(values).any():
        return np.nan, np.nan, np.nan
    return (
        float(np.nanmean(values)),
        float(np.nansum(np.maximum(-values, 0.0))),
        float(np.nansum(np.maximum(values, 0.0))),
    )


wind_rows = []
for event in events.itertuples(index=False):
    start = max(pd.Timestamp(event.start_date), analysis_start)
    end = min(pd.Timestamp(event.end_date), analysis_end)
    primary_mean, primary_weak, primary_strong = summarize_event_wind(
        start, end, primary_corridor_z
    )
    boundary_mean, boundary_weak, boundary_strong = summarize_event_wind(
        start, end, boundary_corridor_z
    )
    wind_rows.append(
        {
            "corridor_event_id": int(event.corridor_event_id),
            "mean_standardized_wind_anomaly": primary_mean,
            "cumulative_weak_wind_anomaly_days": primary_weak,
            "cumulative_strong_wind_anomaly_days": primary_strong,
            "boundary_mean_standardized_wind_anomaly": boundary_mean,
            "boundary_cumulative_weak_wind_anomaly_days": boundary_weak,
            "boundary_cumulative_strong_wind_anomaly_days": boundary_strong,
        }
    )

wind_summary = pd.DataFrame(wind_rows)


# ============================================================
# 4. BUILD THE EVENT-LEVEL ANALYSIS DATASET
# ============================================================

event_predictors = events[required_event_columns].copy()
event_predictors = event_predictors.merge(
    wind_summary, on="corridor_event_id", how="left", validate="one_to_one"
)
event_predictors["event_year"] = event_predictors["start_date"].dt.year
event_predictors["event_month"] = event_predictors["start_date"].dt.month
event_predictors["season"] = event_predictors["event_month"].map(season_by_month)
event_predictors["season"] = pd.Categorical(
    event_predictors["season"], categories=season_order, ordered=True
)

analysis_data = indicators.merge(
    event_predictors.drop(columns=["start_date", "end_date"]),
    on="corridor_event_id",
    how="left",
    validate="many_to_one",
    suffixes=("", "_catalogue"),
)
analysis_data.to_csv(event_dataset_file, index=False)

primary = analysis_data[
    np.isclose(analysis_data["coverage_threshold_pct"], primary_threshold)
].copy()
eligible = primary[primary["indicator_eligible"].astype(bool)].copy()


# ============================================================
# 5. PREDICTOR COLLINEARITY DIAGNOSTICS
# ============================================================

predictor_labels = {
    "duration_days": "MHW duration",
    "maximum_intensity_degC": "Maximum MHW intensity",
    "cumulative_intensity_degC_days": "Cumulative MHW intensity",
    "maximum_cell_mhw_area_coverage_pct": "Maximum affected-area coverage",
    "event_year": "Event year",
    "mean_standardized_wind_anomaly": "Mean standardized wind anomaly",
    "cumulative_weak_wind_anomaly_days": "Cumulative weak-wind anomaly",
    "cumulative_strong_wind_anomaly_days": "Cumulative strong-wind anomaly",
}
predictors = list(predictor_labels)

correlation_rows = []
for first_position, first in enumerate(predictors):
    for second in predictors[first_position + 1 :]:
        pair = eligible[[first, second]].dropna()
        rho, p_value = stats.spearmanr(pair[first], pair[second])
        correlation_rows.append(
            {
                "predictor_1": first,
                "predictor_1_label": predictor_labels[first],
                "predictor_2": second,
                "predictor_2_label": predictor_labels[second],
                "n_events": len(pair),
                "spearman_rho": float(rho),
                "spearman_p_value": float(p_value),
                "absolute_rho_at_least_0_70": bool(
                    abs(rho) >= collinearity_threshold
                ),
            }
        )

predictor_correlations = pd.DataFrame(correlation_rows)
predictor_correlations.to_csv(correlation_file, index=False)


# ============================================================
# 6. PRIMARY SPEARMAN ASSOCIATIONS WITH BOOTSTRAP INTERVALS
# ============================================================

outcome_labels = {
    "chlorophyll_retention_ratio": "Chlorophyll-a retention ratio",
    "cumulative_deficit_baseline_relative_days": "Cumulative Chlorophyll-a deficit",
    "signed_cumulative_response_baseline_relative_days": "Signed cumulative response",
    "response_lag_days": "Response lag",
}
outcomes = list(outcome_labels)


def benjamini_hochberg(p_values):
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(values), np.nan)
    valid = np.isfinite(values)
    if not valid.any():
        return adjusted
    valid_values = values[valid]
    order = np.argsort(valid_values)
    ranked = valid_values[order]
    m = len(ranked)
    corrected = ranked * m / np.arange(1, m + 1)
    corrected = np.minimum.accumulate(corrected[::-1])[::-1]
    corrected = np.clip(corrected, 0.0, 1.0)
    restored = np.empty(m)
    restored[order] = corrected
    adjusted[np.where(valid)[0]] = restored
    return adjusted


def bootstrap_spearman(x, y, replicates, seed):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(replicates):
        indices = rng.integers(0, len(x), len(x))
        sampled_x = x[indices]
        sampled_y = y[indices]
        if np.unique(sampled_x).size < 2 or np.unique(sampled_y).size < 2:
            continue
        estimate = stats.spearmanr(sampled_x, sampled_y).statistic
        if np.isfinite(estimate):
            estimates.append(float(estimate))
    if len(estimates) < int(0.90 * replicates):
        return np.nan, np.nan, len(estimates)
    return (
        float(np.quantile(estimates, 0.025)),
        float(np.quantile(estimates, 0.975)),
        len(estimates),
    )


def leave_one_out_direction(x, y, full_rho):
    estimates = []
    for excluded in range(len(x)):
        retained = np.arange(len(x)) != excluded
        rho = stats.spearmanr(x[retained], y[retained]).statistic
        if np.isfinite(rho):
            estimates.append(float(rho))
    if not estimates:
        return np.nan, np.nan, False
    direction_consistent = all(
        np.sign(value) == np.sign(full_rho) or value == 0
        for value in estimates
    )
    return min(estimates), max(estimates), direction_consistent


association_rows = []
test_number = 0
for outcome in outcomes:
    for predictor in predictors:
        pair = eligible[[outcome, predictor]].dropna()
        x = pair[predictor].to_numpy(float)
        y = pair[outcome].to_numpy(float)
        rho_result = stats.spearmanr(x, y)
        rho = float(rho_result.statistic)
        p_value = float(rho_result.pvalue)
        lower, upper, successful_bootstraps = bootstrap_spearman(
            x, y, bootstrap_replicates, random_seed + test_number
        )
        loo_min, loo_max, loo_direction = leave_one_out_direction(x, y, rho)
        association_rows.append(
            {
                "analysis": "Primary 50% coverage",
                "outcome": outcome,
                "outcome_label": outcome_labels[outcome],
                "predictor": predictor,
                "predictor_label": predictor_labels[predictor],
                "n_events": len(pair),
                "spearman_rho": rho,
                "bootstrap_lower_95": lower,
                "bootstrap_upper_95": upper,
                "spearman_p_value": p_value,
                "successful_bootstrap_replicates": successful_bootstraps,
                "leave_one_out_minimum_rho": loo_min,
                "leave_one_out_maximum_rho": loo_max,
                "leave_one_out_direction_consistent": loo_direction,
            }
        )
        test_number += 1

table_6 = pd.DataFrame(association_rows)
table_6["spearman_p_fdr"] = benjamini_hochberg(
    table_6["spearman_p_value"]
)
table_6["significant_fdr_0_05"] = table_6["spearman_p_fdr"] < 0.05
table_6.to_csv(table_6_file, index=False)


# ============================================================
# 7. INCOMPLETE-RECOVERY LOGISTIC MODELS
# ============================================================

logistic_predictors = [
    "duration_days",
    "maximum_intensity_degC",
    "cumulative_intensity_degC_days",
    "maximum_cell_mhw_area_coverage_pct",
]

logistic_data = eligible[
    eligible["incomplete_recovery"].notna()
].copy()
logistic_data["incomplete_recovery"] = logistic_data[
    "incomplete_recovery"
].astype(int)

# Standardize continuous predictors so odds ratios are interpretable per 1 SD.
standardized_columns = logistic_predictors + [
    "mean_standardized_wind_anomaly"
]
for column in standardized_columns:
    mean = logistic_data[column].mean()
    standard_deviation = logistic_data[column].std(ddof=1)
    if not np.isfinite(standard_deviation) or standard_deviation <= 0:
        raise ValueError(f"Cannot standardize logistic predictor {column}.")
    logistic_data[f"z_{column}"] = (
        logistic_data[column] - mean
    ) / standard_deviation

logistic_rows = []
focal_p_values = []
for model_number, focal_predictor in enumerate(logistic_predictors, start=1):
    formula = (
        "incomplete_recovery ~ "
        f"z_{focal_predictor} + z_mean_standardized_wind_anomaly "
        "+ C(season)"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = smf.glm(
            formula=formula,
            data=logistic_data,
            family=sm.families.Binomial(),
        ).fit(cov_type="HC3")

    focal_term = f"z_{focal_predictor}"
    for term in fitted.params.index:
        estimate = float(fitted.params[term])
        standard_error = float(fitted.bse[term])
        p_value = float(fitted.pvalues[term])
        logistic_rows.append(
            {
                "model": f"L{model_number}",
                "focal_mhw_predictor": focal_predictor,
                "formula": formula,
                "n_events": int(fitted.nobs),
                "term": term,
                "is_focal_mhw_term": term == focal_term,
                "log_odds_coefficient": estimate,
                "robust_standard_error": standard_error,
                "odds_ratio": float(np.exp(estimate)),
                "odds_ratio_lower_95": float(
                    np.exp(estimate - 1.96 * standard_error)
                ),
                "odds_ratio_upper_95": float(
                    np.exp(estimate + 1.96 * standard_error)
                ),
                "p_value": p_value,
                "aic": float(fitted.aic),
                "converged": bool(fitted.converged),
            }
        )
        if term == focal_term:
            focal_p_values.append(p_value)

table_7 = pd.DataFrame(logistic_rows)
focal_adjusted = benjamini_hochberg(focal_p_values)
table_7["focal_term_p_fdr"] = np.nan
for model_number, adjusted_p in enumerate(focal_adjusted, start=1):
    selected = (table_7["model"] == f"L{model_number}") & table_7[
        "is_focal_mhw_term"
    ]
    table_7.loc[selected, "focal_term_p_fdr"] = adjusted_p
table_7["focal_term_significant_fdr_0_05"] = (
    table_7["focal_term_p_fdr"] < 0.05
)
table_7.to_csv(table_7_file, index=False)


# ============================================================
# 8. ELIGIBILITY AND SENSITIVITY ANALYSES
# ============================================================

eligibility_rows = []
for predictor in predictors:
    eligible_values = primary.loc[
        primary["indicator_eligible"].astype(bool), predictor
    ].dropna()
    ineligible_values = primary.loc[
        ~primary["indicator_eligible"].astype(bool), predictor
    ].dropna()
    test = stats.mannwhitneyu(
        eligible_values, ineligible_values, alternative="two-sided"
    )
    eligibility_rows.append(
        {
            "predictor": predictor,
            "predictor_label": predictor_labels[predictor],
            "eligible_n": len(eligible_values),
            "ineligible_n": len(ineligible_values),
            "eligible_median": float(eligible_values.median()),
            "ineligible_median": float(ineligible_values.median()),
            "mann_whitney_u": float(test.statistic),
            "p_value": float(test.pvalue),
        }
    )
eligibility_diagnostics = pd.DataFrame(eligibility_rows)
eligibility_diagnostics["p_fdr"] = benjamini_hochberg(
    eligibility_diagnostics["p_value"]
)
eligibility_diagnostics.to_csv(eligibility_file, index=False)


def sensitivity_associations(data, analysis_label, wind_predictor):
    rows = []
    selected = data[data["indicator_eligible"].astype(bool)].copy()
    sensitivity_predictors = [
        "duration_days",
        "maximum_intensity_degC",
        "cumulative_intensity_degC_days",
        "maximum_cell_mhw_area_coverage_pct",
        wind_predictor,
    ]
    for outcome in outcomes:
        for predictor in sensitivity_predictors:
            pair = selected[[outcome, predictor]].dropna()
            result = stats.spearmanr(pair[predictor], pair[outcome])
            rows.append(
                {
                    "analysis": analysis_label,
                    "outcome": outcome,
                    "predictor": predictor,
                    "n_events": len(pair),
                    "spearman_rho": float(result.statistic),
                    "spearman_p_value": float(result.pvalue),
                }
            )
    return rows


sensitivity_rows = []
for threshold in [25.0, 50.0, 75.0]:
    selected = analysis_data[
        np.isclose(analysis_data["coverage_threshold_pct"], threshold)
    ]
    sensitivity_rows.extend(
        sensitivity_associations(
            selected,
            f"Coverage threshold {threshold:.0f}%",
            "mean_standardized_wind_anomaly",
        )
    )

sensitivity_rows.extend(
    sensitivity_associations(
        primary[primary["event_year"] != 2024],
        "Primary threshold excluding 2024",
        "mean_standardized_wind_anomaly",
    )
)
sensitivity_rows.extend(
    sensitivity_associations(
        primary[~primary["window_truncated_by_next_event"].astype(bool)],
        "Primary threshold excluding truncated response windows",
        "mean_standardized_wind_anomaly",
    )
)
sensitivity_rows.extend(
    sensitivity_associations(
        primary,
        "Boundary-nearest wind interpolation",
        "boundary_mean_standardized_wind_anomaly",
    )
)

sensitivity_table = pd.DataFrame(sensitivity_rows)
sensitivity_table["spearman_p_fdr_within_analysis"] = np.nan
for analysis_label, group in sensitivity_table.groupby("analysis"):
    adjusted = benjamini_hochberg(group["spearman_p_value"])
    sensitivity_table.loc[group.index, "spearman_p_fdr_within_analysis"] = adjusted
sensitivity_table.to_csv(sensitivity_output_file, index=False)


# ============================================================
# 9. VALIDATION AND REPORTING
# ============================================================

checks = {
    "87_event_predictor_rows": len(event_predictors) == 87,
    "261_joined_indicator_rows": len(analysis_data) == 261,
    "87_primary_rows": len(primary) == 87,
    "70_primary_eligible_events": len(eligible) == 70,
    "all_events_have_wind_summaries": bool(
        event_predictors[
            [
                "mean_standardized_wind_anomaly",
                "boundary_mean_standardized_wind_anomaly",
            ]
        ].notna().all().all()
    ),
    "all_events_have_seasons": bool(event_predictors["season"].notna().all()),
    "predictor_correlation_rows_complete": len(predictor_correlations)
    == len(predictors) * (len(predictors) - 1) // 2,
    "table_6_complete": len(table_6) == len(outcomes) * len(predictors),
    "table_6_bootstraps_complete": bool(
        (table_6["successful_bootstrap_replicates"] >= 0.90 * bootstrap_replicates).all()
    ),
    "table_7_four_models": table_7["model"].nunique() == 4,
    "table_7_models_converged": bool(table_7["converged"].all()),
    "logistic_outcomes_include_both_classes": logistic_data[
        "incomplete_recovery"
    ].nunique()
    == 2,
    "sensitivity_analyses_complete": sensitivity_table["analysis"].nunique() == 6,
    "all_outputs_created": all(
        file.exists()
        for file in [
            event_dataset_file,
            correlation_file,
            table_6_file,
            table_7_file,
            eligibility_file,
            sensitivity_output_file,
        ]
    ),
}

failed_checks = [name for name, passed in checks.items() if not bool(passed)]

record = {
    "analysis": "Step 8B observational resilience-indicator associations",
    "primary_coverage_threshold_pct": primary_threshold,
    "eligible_events": len(eligible),
    "bootstrap_replicates": bootstrap_replicates,
    "random_seed": random_seed,
    "collinearity_threshold_absolute_spearman_rho": collinearity_threshold,
    "season_definitions": {
        season: [month for month, label in season_by_month.items() if label == season]
        for season in season_order
    },
    "interpretation_rule": "Associational, not causal",
    "validation_checks": {name: bool(value) for name, value in checks.items()},
    "failed_checks": failed_checks,
}
with open(decision_file, "w", encoding="utf-8") as stream:
    json.dump(record, stream, indent=2)

print("STEP 8B VALIDATION")
print("-" * 78)
for name, passed in checks.items():
    print(name, "—", "PASS" if bool(passed) else "FAIL")

print("\nPREDICTOR COLLINEARITY |rho| >= 0.70")
print("-" * 78)
high_correlation = predictor_correlations[
    predictor_correlations["absolute_rho_at_least_0_70"]
]
if high_correlation.empty:
    print("None")
else:
    print(
        high_correlation[
            ["predictor_1_label", "predictor_2_label", "spearman_rho"]
        ].to_string(index=False)
    )

print("\nPRIMARY ASSOCIATIONS SIGNIFICANT AFTER FDR CORRECTION")
print("-" * 78)
significant = table_6[table_6["significant_fdr_0_05"]]
if significant.empty:
    print("None")
else:
    print(
        significant[
            [
                "outcome_label",
                "predictor_label",
                "n_events",
                "spearman_rho",
                "bootstrap_lower_95",
                "bootstrap_upper_95",
                "spearman_p_fdr",
                "leave_one_out_direction_consistent",
            ]
        ].to_string(index=False)
    )

print("\nFOCAL LOGISTIC-REGRESSION TERMS")
print("-" * 78)
print(
    table_7[table_7["is_focal_mhw_term"]][
        [
            "model",
            "focal_mhw_predictor",
            "n_events",
            "odds_ratio",
            "odds_ratio_lower_95",
            "odds_ratio_upper_95",
            "p_value",
            "focal_term_p_fdr",
        ]
    ].to_string(index=False)
)

print("\nSaved outputs")
for file in [
    event_dataset_file,
    correlation_file,
    table_6_file,
    table_7_file,
    eligibility_file,
    sensitivity_output_file,
    decision_file,
]:
    print(file)

if failed_checks:
    raise ValueError(
        "Step 8B validation failed. Do not interpret the association results. "
        f"Failed checks: {failed_checks}"
    )

print(
    "\nSTEP 8B PASSED: the validated resilience indicators were joined to "
    "event-scale MHW and wind characteristics, and the prespecified "
    "association, logistic-regression, eligibility and sensitivity analyses "
    "were completed."
)
