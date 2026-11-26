from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from scipy import stats

try:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
except ImportError as error:
    raise ImportError(
        "statsmodels is required. In Colab, run: !pip install -q statsmodels"
    ) from error


# ============================================================
# 1. LOCATE STEP 8B OUTPUTS
# ============================================================

candidate_roots = [
    Path("/content/drive/MyDrive/Phuket_Similan_Data"),
    Path("/content/gdrive2/MyDrive/Phuket_Similan_Data"),
    Path("/content/gdrive/MyDrive/Phuket_Similan_Data"),
]

required_names = [
    "Step_8B_Event_Level_Analysis_Dataset.csv",
    "Step_8B_Predictor_Correlation_Diagnostics.csv",
    "Table_6_Resilience_Indicator_Associations.csv",
    "Table_7_Incomplete_Recovery_Logistic_Models.csv",
    "Step_8B_Eligibility_Diagnostics.csv",
    "Step_8B_Association_Sensitivity_Analysis.csv",
    "Step_8B_Analysis_Record.json",
]

available_roots = []
for root in candidate_roots:
    table_folder = root / "Results" / "Tables"
    if root.exists() and all((table_folder / name).exists() for name in required_names):
        available_roots.append(root)

if not available_roots:
    raise FileNotFoundError(
        "No mounted Phuket_Similan_Data archive contains every Step 8B output."
    )

data_root = available_roots[0]
tables_folder = data_root / "Results" / "Tables"
event_dataset_file = tables_folder / required_names[0]
correlation_file = tables_folder / required_names[1]
table_6_file = tables_folder / required_names[2]
table_7_file = tables_folder / required_names[3]
eligibility_file = tables_folder / required_names[4]
sensitivity_file = tables_folder / required_names[5]
record_file = tables_folder / required_names[6]
validation_file = tables_folder / "Step_8C_Association_Validation_Report.json"

print("Using data root:", data_root)


# ============================================================
# 2. LOAD THE SAVED EVENT DATASET AND REPORTED RESULTS
# ============================================================

data = pd.read_csv(
    event_dataset_file,
    parse_dates=["start_date", "end_date", "peak_date", "response_window_end"],
)
reported_correlations = pd.read_csv(correlation_file)
reported_table_6 = pd.read_csv(table_6_file)
reported_table_7 = pd.read_csv(table_7_file)
reported_eligibility = pd.read_csv(eligibility_file)
reported_sensitivity = pd.read_csv(sensitivity_file)
with open(record_file, "r", encoding="utf-8") as stream:
    analysis_record = json.load(stream)

season_order = [
    "Northeast monsoon",
    "Pre-monsoon transition",
    "Southwest monsoon",
    "Post-monsoon transition",
]
data["season"] = pd.Categorical(
    data["season"], categories=season_order, ordered=True
)

bootstrap_replicates = int(analysis_record["bootstrap_replicates"])
random_seed = int(analysis_record["random_seed"])
collinearity_threshold = float(
    analysis_record["collinearity_threshold_absolute_spearman_rho"]
)
numeric_tolerance = 5e-7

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

outcome_labels = {
    "chlorophyll_retention_ratio": "Chlorophyll-a retention ratio",
    "cumulative_deficit_baseline_relative_days": "Cumulative Chlorophyll-a deficit",
    "signed_cumulative_response_baseline_relative_days": "Signed cumulative response",
    "response_lag_days": "Response lag",
}
outcomes = list(outcome_labels)

primary = data[np.isclose(data["coverage_threshold_pct"], 50.0)].copy()
primary_eligible = primary[primary["indicator_eligible"].astype(bool)].copy()


# ============================================================
# 3. INDEPENDENT STATISTICAL HELPERS
# ============================================================

def benjamini_hochberg(p_values):
    values = np.asarray(p_values, dtype=float)
    output = np.full(values.shape, np.nan)
    valid_positions = np.flatnonzero(np.isfinite(values))
    if len(valid_positions) == 0:
        return output
    valid_values = values[valid_positions]
    sorted_positions = np.argsort(valid_values)
    sorted_values = valid_values[sorted_positions]
    number = len(sorted_values)
    adjusted_sorted = sorted_values * number / np.arange(1, number + 1)
    adjusted_sorted = np.minimum.accumulate(adjusted_sorted[::-1])[::-1]
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)
    adjusted_valid = np.empty(number)
    adjusted_valid[sorted_positions] = adjusted_sorted
    output[valid_positions] = adjusted_valid
    return output


def bootstrap_interval(x, y, replicates, seed):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    generator = np.random.default_rng(seed)
    coefficients = []
    for _ in range(replicates):
        positions = generator.integers(0, len(x), size=len(x))
        sampled_x = x[positions]
        sampled_y = y[positions]
        if np.unique(sampled_x).size < 2 or np.unique(sampled_y).size < 2:
            continue
        coefficient = stats.spearmanr(sampled_x, sampled_y).statistic
        if np.isfinite(coefficient):
            coefficients.append(float(coefficient))
    if len(coefficients) < int(0.90 * replicates):
        return np.nan, np.nan, len(coefficients)
    return (
        float(np.quantile(coefficients, 0.025)),
        float(np.quantile(coefficients, 0.975)),
        len(coefficients),
    )


def leave_one_out_summary(x, y, complete_coefficient):
    coefficients = []
    for omitted in range(len(x)):
        retained = np.ones(len(x), dtype=bool)
        retained[omitted] = False
        coefficient = stats.spearmanr(x[retained], y[retained]).statistic
        if np.isfinite(coefficient):
            coefficients.append(float(coefficient))
    direction_consistent = all(
        np.sign(value) == np.sign(complete_coefficient) or value == 0
        for value in coefficients
    )
    return min(coefficients), max(coefficients), direction_consistent


def normalize_boolean(series):
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    return series.astype(str).str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    )


def compare_tables(expected, observed, keys, name):
    expected = expected.sort_values(keys).reset_index(drop=True)
    observed = observed.sort_values(keys).reset_index(drop=True)
    checks = {
        f"{name}_row_count": len(expected) == len(observed),
        f"{name}_columns": set(expected.columns) == set(observed.columns),
    }
    differences = {}
    if len(expected) != len(observed) or set(expected.columns) != set(observed.columns):
        return checks, differences

    observed = observed[expected.columns]
    boolean_columns = {
        "absolute_rho_at_least_0_70",
        "leave_one_out_direction_consistent",
        "significant_fdr_0_05",
        "is_focal_mhw_term",
        "converged",
        "focal_term_significant_fdr_0_05",
    }

    for column in expected.columns:
        expected_column = expected[column]
        observed_column = observed[column]
        if column in boolean_columns:
            passed = normalize_boolean(expected_column).equals(
                normalize_boolean(observed_column)
            )
        elif pd.api.types.is_numeric_dtype(expected_column):
            expected_values = pd.to_numeric(expected_column, errors="coerce").to_numpy(float)
            observed_values = pd.to_numeric(observed_column, errors="coerce").to_numpy(float)
            same_missing = np.array_equal(
                np.isnan(expected_values), np.isnan(observed_values)
            )
            finite = np.isfinite(expected_values) & np.isfinite(observed_values)
            maximum_difference = (
                float(np.max(np.abs(expected_values[finite] - observed_values[finite])))
                if finite.any()
                else 0.0
            )
            passed = same_missing and maximum_difference <= numeric_tolerance
            differences[column] = maximum_difference
        else:
            passed = expected_column.fillna("<NA>").astype(str).equals(
                observed_column.fillna("<NA>").astype(str)
            )
        checks[f"{name}_{column}"] = bool(passed)
    return checks, differences


# ============================================================
# 4. RECONSTRUCT PREDICTOR CORRELATIONS
# ============================================================

correlation_rows = []
for first_position, first in enumerate(predictors):
    for second in predictors[first_position + 1 :]:
        pair = primary_eligible[[first, second]].dropna()
        result = stats.spearmanr(pair[first], pair[second])
        correlation_rows.append(
            {
                "predictor_1": first,
                "predictor_1_label": predictor_labels[first],
                "predictor_2": second,
                "predictor_2_label": predictor_labels[second],
                "n_events": len(pair),
                "spearman_rho": float(result.statistic),
                "spearman_p_value": float(result.pvalue),
                "absolute_rho_at_least_0_70": bool(
                    abs(result.statistic) >= collinearity_threshold
                ),
            }
        )
reconstructed_correlations = pd.DataFrame(correlation_rows)


# ============================================================
# 5. RECONSTRUCT TABLE 6
# ============================================================

table_6_rows = []
test_number = 0
for outcome in outcomes:
    for predictor in predictors:
        pair = primary_eligible[[outcome, predictor]].dropna()
        x = pair[predictor].to_numpy(float)
        y = pair[outcome].to_numpy(float)
        result = stats.spearmanr(x, y)
        coefficient = float(result.statistic)
        lower, upper, successful = bootstrap_interval(
            x, y, bootstrap_replicates, random_seed + test_number
        )
        loo_minimum, loo_maximum, loo_consistent = leave_one_out_summary(
            x, y, coefficient
        )
        table_6_rows.append(
            {
                "analysis": "Primary 50% coverage",
                "outcome": outcome,
                "outcome_label": outcome_labels[outcome],
                "predictor": predictor,
                "predictor_label": predictor_labels[predictor],
                "n_events": len(pair),
                "spearman_rho": coefficient,
                "bootstrap_lower_95": lower,
                "bootstrap_upper_95": upper,
                "spearman_p_value": float(result.pvalue),
                "successful_bootstrap_replicates": successful,
                "leave_one_out_minimum_rho": loo_minimum,
                "leave_one_out_maximum_rho": loo_maximum,
                "leave_one_out_direction_consistent": loo_consistent,
            }
        )
        test_number += 1

reconstructed_table_6 = pd.DataFrame(table_6_rows)
reconstructed_table_6["spearman_p_fdr"] = benjamini_hochberg(
    reconstructed_table_6["spearman_p_value"]
)
reconstructed_table_6["significant_fdr_0_05"] = (
    reconstructed_table_6["spearman_p_fdr"] < 0.05
)


# ============================================================
# 6. RECONSTRUCT TABLE 7
# ============================================================

logistic_predictors = [
    "duration_days",
    "maximum_intensity_degC",
    "cumulative_intensity_degC_days",
    "maximum_cell_mhw_area_coverage_pct",
]
logistic_data = primary_eligible[
    primary_eligible["incomplete_recovery"].notna()
].copy()
logistic_data["incomplete_recovery"] = logistic_data[
    "incomplete_recovery"
].astype(int)

for column in logistic_predictors + ["mean_standardized_wind_anomaly"]:
    logistic_data[f"z_{column}"] = (
        logistic_data[column] - logistic_data[column].mean()
    ) / logistic_data[column].std(ddof=1)

table_7_rows = []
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
        table_7_rows.append(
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
                "odds_ratio_lower_95": float(np.exp(estimate - 1.96 * standard_error)),
                "odds_ratio_upper_95": float(np.exp(estimate + 1.96 * standard_error)),
                "p_value": p_value,
                "aic": float(fitted.aic),
                "converged": bool(fitted.converged),
            }
        )
        if term == focal_term:
            focal_p_values.append(p_value)

reconstructed_table_7 = pd.DataFrame(table_7_rows)
reconstructed_table_7["focal_term_p_fdr"] = np.nan
for model_number, adjusted in enumerate(
    benjamini_hochberg(focal_p_values), start=1
):
    selected = (
        (reconstructed_table_7["model"] == f"L{model_number}")
        & reconstructed_table_7["is_focal_mhw_term"]
    )
    reconstructed_table_7.loc[selected, "focal_term_p_fdr"] = adjusted
reconstructed_table_7["focal_term_significant_fdr_0_05"] = (
    reconstructed_table_7["focal_term_p_fdr"] < 0.05
)


# ============================================================
# 7. RECONSTRUCT ELIGIBILITY AND SENSITIVITY RESULTS
# ============================================================

eligibility_rows = []
for predictor in predictors:
    eligible_values = primary.loc[
        primary["indicator_eligible"].astype(bool), predictor
    ].dropna()
    excluded_values = primary.loc[
        ~primary["indicator_eligible"].astype(bool), predictor
    ].dropna()
    result = stats.mannwhitneyu(
        eligible_values, excluded_values, alternative="two-sided"
    )
    eligibility_rows.append(
        {
            "predictor": predictor,
            "predictor_label": predictor_labels[predictor],
            "eligible_n": len(eligible_values),
            "ineligible_n": len(excluded_values),
            "eligible_median": float(eligible_values.median()),
            "ineligible_median": float(excluded_values.median()),
            "mann_whitney_u": float(result.statistic),
            "p_value": float(result.pvalue),
        }
    )
reconstructed_eligibility = pd.DataFrame(eligibility_rows)
reconstructed_eligibility["p_fdr"] = benjamini_hochberg(
    reconstructed_eligibility["p_value"]
)


def calculate_sensitivity_subset(subset, label, wind_predictor):
    rows = []
    subset = subset[subset["indicator_eligible"].astype(bool)]
    subset_predictors = [
        "duration_days",
        "maximum_intensity_degC",
        "cumulative_intensity_degC_days",
        "maximum_cell_mhw_area_coverage_pct",
        wind_predictor,
    ]
    for outcome in outcomes:
        for predictor in subset_predictors:
            pair = subset[[outcome, predictor]].dropna()
            result = stats.spearmanr(pair[predictor], pair[outcome])
            rows.append(
                {
                    "analysis": label,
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
    sensitivity_rows.extend(
        calculate_sensitivity_subset(
            data[np.isclose(data["coverage_threshold_pct"], threshold)],
            f"Coverage threshold {threshold:.0f}%",
            "mean_standardized_wind_anomaly",
        )
    )
sensitivity_rows.extend(
    calculate_sensitivity_subset(
        primary[primary["event_year"] != 2024],
        "Primary threshold excluding 2024",
        "mean_standardized_wind_anomaly",
    )
)
sensitivity_rows.extend(
    calculate_sensitivity_subset(
        primary[~primary["window_truncated_by_next_event"].astype(bool)],
        "Primary threshold excluding truncated response windows",
        "mean_standardized_wind_anomaly",
    )
)
sensitivity_rows.extend(
    calculate_sensitivity_subset(
        primary,
        "Boundary-nearest wind interpolation",
        "boundary_mean_standardized_wind_anomaly",
    )
)
reconstructed_sensitivity = pd.DataFrame(sensitivity_rows)
reconstructed_sensitivity["spearman_p_fdr_within_analysis"] = np.nan
for label, group in reconstructed_sensitivity.groupby("analysis"):
    reconstructed_sensitivity.loc[
        group.index, "spearman_p_fdr_within_analysis"
    ] = benjamini_hochberg(group["spearman_p_value"])


# ============================================================
# 8. TABLE COMPARISONS AND SCIENTIFIC DIAGNOSTICS
# ============================================================

correlation_checks, correlation_differences = compare_tables(
    reconstructed_correlations,
    reported_correlations,
    ["predictor_1", "predictor_2"],
    "predictor_correlations",
)
table_6_checks, table_6_differences = compare_tables(
    reconstructed_table_6,
    reported_table_6,
    ["outcome", "predictor"],
    "table_6",
)
table_7_checks, table_7_differences = compare_tables(
    reconstructed_table_7,
    reported_table_7,
    ["model", "term"],
    "table_7",
)
eligibility_checks, eligibility_differences = compare_tables(
    reconstructed_eligibility,
    reported_eligibility,
    ["predictor"],
    "eligibility",
)
sensitivity_checks, sensitivity_differences = compare_tables(
    reconstructed_sensitivity,
    reported_sensitivity,
    ["analysis", "outcome", "predictor"],
    "sensitivity",
)

eligible_seasons = pd.crosstab(
    primary["season"], primary["indicator_eligible"].astype(bool)
)
if eligible_seasons.shape[1] == 2:
    # Exact permutation test for the season-by-eligibility table. This avoids
    # relying on asymptotic chi-square inference when some seasonal counts are
    # small and generalizes the exact logic beyond a 2x2 table.
    observed_chi_square = stats.chi2_contingency(
        eligible_seasons.to_numpy(), correction=False
    ).statistic
    season_values = primary["season"].astype(str).to_numpy()
    eligibility_values = primary["indicator_eligible"].astype(bool).to_numpy()
    generator = np.random.default_rng(random_seed + 9000)
    permutation_statistics = []
    for _ in range(9999):
        permuted = generator.permutation(eligibility_values)
        permuted_table = pd.crosstab(season_values, permuted).to_numpy()
        statistic = stats.chi2_contingency(
            permuted_table, correction=False
        ).statistic
        permutation_statistics.append(float(statistic))
    season_p_value = (
        1.0
        + np.sum(np.asarray(permutation_statistics) >= observed_chi_square)
    ) / 10000.0
else:
    season_p_value = np.nan

significant_eligibility = reconstructed_eligibility[
    reconstructed_eligibility["p_fdr"] < 0.05
]
significant_primary = reconstructed_table_6[
    reconstructed_table_6["significant_fdr_0_05"]
]
significant_logistic = reconstructed_table_7[
    reconstructed_table_7["focal_term_significant_fdr_0_05"]
]

structural_checks = {
    "261_event_threshold_rows": len(data) == 261,
    "87_primary_rows": len(primary) == 87,
    "70_eligible_primary_events": len(primary_eligible) == 70,
    "17_ineligible_primary_events": int(
        (~primary["indicator_eligible"].astype(bool)).sum()
    )
    == 17,
    "32_primary_association_rows": len(reconstructed_table_6) == 32,
    "four_logistic_models": reconstructed_table_7["model"].nunique() == 4,
    "all_logistic_models_converged": bool(
        reconstructed_table_7["converged"].all()
    ),
    "six_sensitivity_analyses": reconstructed_sensitivity["analysis"].nunique()
    == 6,
    "no_primary_fdr_significant_associations": len(significant_primary) == 0,
    "no_focal_logistic_fdr_significance": len(significant_logistic) == 0,
}

all_checks = {
    **structural_checks,
    **correlation_checks,
    **table_6_checks,
    **table_7_checks,
    **eligibility_checks,
    **sensitivity_checks,
}
failed_checks = [name for name, passed in all_checks.items() if not bool(passed)]


# ============================================================
# 9. REPORT AND SAVE AUDIT RECORD
# ============================================================

print("STEP 8C INDEPENDENT STATISTICAL VALIDATION")
print("-" * 78)
for name, passed in all_checks.items():
    print(name, "—", "PASS" if bool(passed) else "FAIL")

print("\nMAXIMUM RECONSTRUCTION DIFFERENCES")
print("-" * 78)
for name, differences in [
    ("Predictor correlations", correlation_differences),
    ("Table 6", table_6_differences),
    ("Table 7", table_7_differences),
    ("Eligibility diagnostics", eligibility_differences),
    ("Sensitivity analyses", sensitivity_differences),
]:
    maximum = max(differences.values()) if differences else np.nan
    print(name, "—", maximum)

print("\nELIGIBILITY-BIAS DIAGNOSTICS")
print("-" * 78)
print("Eligible events:", len(primary_eligible))
print("Ineligible events:", 87 - len(primary_eligible))
print("Season Fisher exact p-value:", season_p_value)
if significant_eligibility.empty:
    print("No continuous event characteristic differed after FDR correction.")
else:
    print(
        significant_eligibility[
            [
                "predictor_label",
                "eligible_median",
                "ineligible_median",
                "p_fdr",
            ]
        ].to_string(index=False)
    )

print("\nCONFIRMED PRIMARY INFERENCE")
print("-" * 78)
print("FDR-significant continuous associations:", len(significant_primary))
print("FDR-significant focal logistic terms:", len(significant_logistic))

validation_record = {
    "status": "PASS" if not failed_checks else "FAIL",
    "numeric_tolerance": numeric_tolerance,
    "failed_checks": failed_checks,
    "eligible_events": len(primary_eligible),
    "ineligible_events": 87 - len(primary_eligible),
    "eligibility_season_fisher_p_value": season_p_value,
    "eligibility_predictors_significant_after_fdr": significant_eligibility[
        "predictor"
    ].tolist(),
    "primary_associations_significant_after_fdr": len(significant_primary),
    "focal_logistic_terms_significant_after_fdr": len(significant_logistic),
    "maximum_reconstruction_differences": {
        "predictor_correlations": correlation_differences,
        "table_6": table_6_differences,
        "table_7": table_7_differences,
        "eligibility": eligibility_differences,
        "sensitivity": sensitivity_differences,
    },
}
with open(validation_file, "w", encoding="utf-8") as stream:
    json.dump(validation_record, stream, indent=2)

print("\nValidation report:", validation_file)

if failed_checks:
    raise ValueError(
        "Step 8C validation failed. Do not report the Step 8B associations. "
        f"Failed checks: {failed_checks}"
    )

print(
    "\nSTEP 8C PASSED: predictor correlations, primary associations, "
    "bootstrap intervals, FDR adjustments, logistic models, eligibility "
    "diagnostics and sensitivity analyses were independently reconstructed."
)
