from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import stats


# ============================================================
# 1. LOCATE VALIDATED STEP 8 INPUTS
# ============================================================

candidate_roots = [
    Path("/content/drive/MyDrive/Phuket_Similan_Data"),
    Path("/content/gdrive2/MyDrive/Phuket_Similan_Data"),
    Path("/content/gdrive/MyDrive/Phuket_Similan_Data"),
]

required_names = [
    "Step_8B_Event_Level_Analysis_Dataset.csv",
    "Table_6_Resilience_Indicator_Associations.csv",
    "Step_8C_Association_Validation_Report.json",
]

available_roots = []
for root in candidate_roots:
    folder = root / "Results" / "Tables"
    if root.exists() and all((folder / name).exists() for name in required_names):
        available_roots.append(root)

if not available_roots:
    raise FileNotFoundError(
        "No mounted Phuket_Similan_Data archive contains the validated Step 8 inputs."
    )

data_root = available_roots[0]
tables_folder = data_root / "Results" / "Tables"

event_file = tables_folder / "Step_8B_Event_Level_Analysis_Dataset.csv"
primary_association_file = tables_folder / "Table_6_Resilience_Indicator_Associations.csv"
step_8c_file = tables_folder / "Step_8C_Association_Validation_Report.json"

eligibility_output = tables_folder / "Step_8D_Seasonal_Eligibility_Diagnostics.csv"
stratified_output = tables_folder / "Step_8D_Season_Stratified_Associations.csv"
weighted_output = tables_folder / "Step_8D_IPW_Association_Sensitivity.csv"
report_output = tables_folder / "Step_8D_Seasonal_Bias_Analysis_Record.json"

season_order = [
    "Northeast monsoon",
    "Pre-monsoon transition",
    "Southwest monsoon",
    "Post-monsoon transition",
]
primary_threshold = 50.0
minimum_events_per_stratum = 10
permutation_replicates = 9999
random_seed = 8222026

print("Using data root:", data_root)


# ============================================================
# 2. LOAD AND VERIFY THE VALIDATED EVENT DATASET
# ============================================================

data = pd.read_csv(
    event_file,
    parse_dates=["start_date", "end_date", "peak_date", "response_window_end"],
)
primary_associations = pd.read_csv(primary_association_file)
with open(step_8c_file, "r", encoding="utf-8") as stream:
    step_8c = json.load(stream)

if step_8c.get("status") != "PASS":
    raise ValueError("Step 8C did not pass. Step 8D must not proceed.")

data["season"] = pd.Categorical(
    data["season"], categories=season_order, ordered=True
)
primary = data[np.isclose(data["coverage_threshold_pct"], primary_threshold)].copy()
primary["indicator_eligible"] = primary["indicator_eligible"].astype(bool)
eligible = primary[primary["indicator_eligible"]].copy()

if len(primary) != 87 or len(eligible) != 70:
    raise ValueError(
        f"Expected 87 primary events and 70 eligible events; found "
        f"{len(primary)} and {len(eligible)}."
    )

outcome_labels = {
    "chlorophyll_retention_ratio": "Chlorophyll-a retention ratio",
    "cumulative_deficit_baseline_relative_days": "Cumulative Chlorophyll-a deficit",
    "signed_cumulative_response_baseline_relative_days": "Signed cumulative response",
    "response_lag_days": "Response lag",
}
outcomes = list(outcome_labels)

predictor_labels = {
    "duration_days": "MHW duration",
    "maximum_intensity_degC": "Maximum MHW intensity",
    "cumulative_intensity_degC_days": "Cumulative MHW intensity",
    "maximum_cell_mhw_area_coverage_pct": "Maximum affected-area coverage",
    "mean_standardized_wind_anomaly": "Mean standardized wind anomaly",
}
predictors = list(predictor_labels)


# ============================================================
# 3. SEASONAL ELIGIBILITY DIAGNOSTICS
# ============================================================

overall_eligibility_probability = float(primary["indicator_eligible"].mean())
eligibility_rows = []

for season in season_order:
    subset = primary[primary["season"] == season]
    total = len(subset)
    number_eligible = int(subset["indicator_eligible"].sum())
    number_ineligible = total - number_eligible
    probability = number_eligible / total if total else np.nan
    stabilized_weight = (
        overall_eligibility_probability / probability
        if np.isfinite(probability) and probability > 0
        else np.nan
    )
    eligibility_rows.append(
        {
            "season": season,
            "total_mhw_events": total,
            "indicator_eligible_events": number_eligible,
            "indicator_ineligible_events": number_ineligible,
            "eligibility_percentage": 100.0 * probability,
            "season_share_of_all_events_pct": 100.0 * total / len(primary),
            "season_share_of_eligible_events_pct": (
                100.0 * number_eligible / len(eligible)
            ),
            "stabilized_inverse_eligibility_weight": stabilized_weight,
        }
    )

eligibility_table = pd.DataFrame(eligibility_rows)
eligibility_table.to_csv(eligibility_output, index=False)

# Exact conditional permutation test for the complete season-by-eligibility table.
observed_table = pd.crosstab(primary["season"], primary["indicator_eligible"])
observed_statistic = float(
    stats.chi2_contingency(observed_table.to_numpy(), correction=False).statistic
)
generator = np.random.default_rng(random_seed)
permutation_statistics = np.empty(permutation_replicates, dtype=float)
season_values = primary["season"].astype(str).to_numpy()
eligibility_values = primary["indicator_eligible"].to_numpy(bool)

for replicate in range(permutation_replicates):
    permuted = generator.permutation(eligibility_values)
    table = pd.crosstab(season_values, permuted).to_numpy()
    permutation_statistics[replicate] = stats.chi2_contingency(
        table, correction=False
    ).statistic

season_permutation_p = float(
    (1 + np.sum(permutation_statistics >= observed_statistic))
    / (permutation_replicates + 1)
)


# ============================================================
# 4. SEASON-STRATIFIED ASSOCIATIONS
# ============================================================

def benjamini_hochberg(p_values):
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(values.shape, np.nan)
    valid_positions = np.flatnonzero(np.isfinite(values))
    if len(valid_positions) == 0:
        return adjusted
    valid_values = values[valid_positions]
    order = np.argsort(valid_values)
    sorted_values = valid_values[order]
    number = len(sorted_values)
    sorted_adjusted = sorted_values * number / np.arange(1, number + 1)
    sorted_adjusted = np.minimum.accumulate(sorted_adjusted[::-1])[::-1]
    sorted_adjusted = np.clip(sorted_adjusted, 0.0, 1.0)
    restored = np.empty(number)
    restored[order] = sorted_adjusted
    adjusted[valid_positions] = restored
    return adjusted


stratified_rows = []
for season in season_order:
    subset = eligible[eligible["season"] == season]
    for outcome in outcomes:
        for predictor in predictors:
            pair = subset[[outcome, predictor]].dropna()
            estimable = (
                len(pair) >= minimum_events_per_stratum
                and pair[outcome].nunique() >= 2
                and pair[predictor].nunique() >= 2
            )
            if estimable:
                result = stats.spearmanr(pair[predictor], pair[outcome])
                rho = float(result.statistic)
                p_value = float(result.pvalue)
            else:
                rho = np.nan
                p_value = np.nan
            stratified_rows.append(
                {
                    "season": season,
                    "outcome": outcome,
                    "outcome_label": outcome_labels[outcome],
                    "predictor": predictor,
                    "predictor_label": predictor_labels[predictor],
                    "n_events": len(pair),
                    "minimum_sample_requirement": minimum_events_per_stratum,
                    "estimable": estimable,
                    "spearman_rho": rho,
                    "spearman_p_value": p_value,
                }
            )

stratified_table = pd.DataFrame(stratified_rows)
stratified_table["spearman_p_fdr_within_season"] = np.nan
for season, group in stratified_table.groupby("season", observed=False):
    stratified_table.loc[
        group.index, "spearman_p_fdr_within_season"
    ] = benjamini_hochberg(group["spearman_p_value"])
stratified_table["significant_fdr_0_05"] = (
    stratified_table["spearman_p_fdr_within_season"] < 0.05
)
stratified_table.to_csv(stratified_output, index=False)


# ============================================================
# 5. STABILIZED INVERSE-ELIGIBILITY-WEIGHTED SENSITIVITY
# ============================================================

probability_by_season = eligibility_table.set_index("season")[
    "eligibility_percentage"
] / 100.0
eligible["eligibility_probability"] = (
    eligible["season"].astype(str).map(probability_by_season).astype(float)
)
eligible["stabilized_ipw"] = (
    overall_eligibility_probability / eligible["eligibility_probability"]
)


def weighted_correlation(x, y, weights):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    weights = np.asarray(weights, dtype=float)
    weight_sum = np.sum(weights)
    mean_x = np.sum(weights * x) / weight_sum
    mean_y = np.sum(weights * y) / weight_sum
    centered_x = x - mean_x
    centered_y = y - mean_y
    covariance = np.sum(weights * centered_x * centered_y) / weight_sum
    variance_x = np.sum(weights * centered_x**2) / weight_sum
    variance_y = np.sum(weights * centered_y**2) / weight_sum
    if variance_x <= 0 or variance_y <= 0:
        return np.nan
    return float(covariance / np.sqrt(variance_x * variance_y))


def weighted_spearman(x, y, weights):
    ranked_x = stats.rankdata(np.asarray(x, dtype=float), method="average")
    ranked_y = stats.rankdata(np.asarray(y, dtype=float), method="average")
    return weighted_correlation(ranked_x, ranked_y, weights)


def stratified_permutation_p_value(frame, outcome, predictor, observed_rho, seed):
    local_generator = np.random.default_rng(seed)
    x = frame[predictor].to_numpy(float)
    y = frame[outcome].to_numpy(float)
    weights = frame["stabilized_ipw"].to_numpy(float)
    seasons = frame["season"].astype(str).to_numpy()
    statistics = np.empty(permutation_replicates, dtype=float)
    season_positions = {
        season: np.flatnonzero(seasons == season) for season in np.unique(seasons)
    }
    for replicate in range(permutation_replicates):
        permuted_y = y.copy()
        for positions in season_positions.values():
            permuted_y[positions] = local_generator.permutation(y[positions])
        statistics[replicate] = weighted_spearman(x, permuted_y, weights)
    return float(
        (1 + np.sum(np.abs(statistics) >= abs(observed_rho)))
        / (permutation_replicates + 1)
    )


primary_lookup = primary_associations.set_index(["outcome", "predictor"])
weighted_rows = []
analysis_number = 0

for outcome in outcomes:
    for predictor in predictors:
        frame = eligible[
            [outcome, predictor, "stabilized_ipw", "season"]
        ].dropna().copy()
        x = frame[predictor].to_numpy(float)
        y = frame[outcome].to_numpy(float)
        weights = frame["stabilized_ipw"].to_numpy(float)
        weighted_rho = weighted_spearman(x, y, weights)
        p_value = stratified_permutation_p_value(
            frame,
            outcome,
            predictor,
            weighted_rho,
            random_seed + 100 + analysis_number,
        )
        unweighted_rho = float(
            primary_lookup.loc[(outcome, predictor), "spearman_rho"]
        )
        effective_sample_size = float(
            np.sum(weights) ** 2 / np.sum(weights**2)
        )
        direction_consistent = (
            np.sign(weighted_rho) == np.sign(unweighted_rho)
            or weighted_rho == 0
            or unweighted_rho == 0
        )
        weighted_rows.append(
            {
                "outcome": outcome,
                "outcome_label": outcome_labels[outcome],
                "predictor": predictor,
                "predictor_label": predictor_labels[predictor],
                "n_eligible_events": len(frame),
                "effective_sample_size": effective_sample_size,
                "unweighted_spearman_rho": unweighted_rho,
                "ipw_weighted_spearman_rho": weighted_rho,
                "absolute_change_in_rho": abs(weighted_rho - unweighted_rho),
                "direction_consistent_with_primary": direction_consistent,
                "season_stratified_permutation_p_value": p_value,
            }
        )
        analysis_number += 1

weighted_table = pd.DataFrame(weighted_rows)
weighted_table["permutation_p_fdr"] = benjamini_hochberg(
    weighted_table["season_stratified_permutation_p_value"]
)
weighted_table["significant_fdr_0_05"] = (
    weighted_table["permutation_p_fdr"] < 0.05
)
weighted_table.to_csv(weighted_output, index=False)


# ============================================================
# 6. VALIDATION, DIAGNOSTICS, AND AUDIT RECORD
# ============================================================

maximum_weight = float(eligible["stabilized_ipw"].max())
minimum_weight = float(eligible["stabilized_ipw"].min())
overall_effective_sample_size = float(
    eligible["stabilized_ipw"].sum() ** 2
    / np.sum(eligible["stabilized_ipw"] ** 2)
)

checks = {
    "step_8c_passed": step_8c.get("status") == "PASS",
    "87_primary_events": len(primary) == 87,
    "70_eligible_events": len(eligible) == 70,
    "17_ineligible_events": int((~primary["indicator_eligible"]).sum()) == 17,
    "four_seasons_present": primary["season"].nunique() == 4,
    "eligibility_counts_sum_to_87": int(eligibility_table["total_mhw_events"].sum())
    == 87,
    "eligible_counts_sum_to_70": int(
        eligibility_table["indicator_eligible_events"].sum()
    )
    == 70,
    "all_season_probabilities_positive": bool(
        (eligibility_table["eligibility_percentage"] > 0).all()
    ),
    "finite_inverse_probability_weights": bool(
        np.isfinite(eligible["stabilized_ipw"]).all()
    ),
    "weights_not_extreme": maximum_weight < 5.0,
    "80_stratified_rows": len(stratified_table) == 80,
    "20_weighted_rows": len(weighted_table) == 20,
    "valid_weighted_correlations": bool(
        weighted_table["ipw_weighted_spearman_rho"].between(-1, 1).all()
    ),
    "valid_permutation_p_values": bool(
        weighted_table["season_stratified_permutation_p_value"].between(0, 1).all()
    ),
    "all_outputs_created": all(
        file.exists()
        for file in [eligibility_output, stratified_output, weighted_output]
    ),
}

failed_checks = [name for name, passed in checks.items() if not bool(passed)]
significant_stratified = stratified_table[
    stratified_table["significant_fdr_0_05"]
]
significant_weighted = weighted_table[weighted_table["significant_fdr_0_05"]]
direction_changes = weighted_table[
    ~weighted_table["direction_consistent_with_primary"]
]

analysis_record = {
    "analysis": "Step 8D seasonal observation-bias characterization",
    "status": "PASS" if not failed_checks else "FAIL",
    "season_eligibility_permutation_test": {
        "method": "9999-permutation chi-square test",
        "chi_square_statistic": observed_statistic,
        "p_value": season_permutation_p,
    },
    "weighting_method": "Stabilized inverse season-specific eligibility probability",
    "weighting_assumption": (
        "Indicator availability is conditionally independent of the unobserved "
        "indicator value within the four operational season strata."
    ),
    "minimum_weight": minimum_weight,
    "maximum_weight": maximum_weight,
    "overall_effective_sample_size": overall_effective_sample_size,
    "minimum_events_for_season_stratified_test": minimum_events_per_stratum,
    "permutation_replicates": permutation_replicates,
    "random_seed": random_seed,
    "significant_stratified_associations_after_fdr": len(significant_stratified),
    "significant_ipw_associations_after_fdr": len(significant_weighted),
    "ipw_direction_changes_from_primary": len(direction_changes),
    "validation_checks": {name: bool(value) for name, value in checks.items()},
    "failed_checks": failed_checks,
}
with open(report_output, "w", encoding="utf-8") as stream:
    json.dump(analysis_record, stream, indent=2)

print("STEP 8D VALIDATION")
print("-" * 78)
for name, passed in checks.items():
    print(name, "—", "PASS" if bool(passed) else "FAIL")

print("\nSEASONAL ELIGIBILITY")
print("-" * 78)
print(eligibility_table.to_string(index=False))
print("Season-by-eligibility permutation p-value:", season_permutation_p)

print("\nWEIGHT DIAGNOSTICS")
print("-" * 78)
print("Minimum stabilized weight:", round(minimum_weight, 4))
print("Maximum stabilized weight:", round(maximum_weight, 4))
print("Effective sample size:", round(overall_effective_sample_size, 2))

print("\nSEASON-STRATIFIED RESULTS")
print("-" * 78)
print("Estimable associations:", int(stratified_table["estimable"].sum()))
print("FDR-significant associations:", len(significant_stratified))
if not significant_stratified.empty:
    print(
        significant_stratified[
            [
                "season",
                "outcome_label",
                "predictor_label",
                "n_events",
                "spearman_rho",
                "spearman_p_fdr_within_season",
            ]
        ].to_string(index=False)
    )

print("\nINVERSE-ELIGIBILITY-WEIGHTED RESULTS")
print("-" * 78)
print("FDR-significant associations:", len(significant_weighted))
print("Direction changes from primary analysis:", len(direction_changes))
if not significant_weighted.empty:
    print(
        significant_weighted[
            [
                "outcome_label",
                "predictor_label",
                "ipw_weighted_spearman_rho",
                "permutation_p_fdr",
            ]
        ].to_string(index=False)
    )

print("\nSaved outputs")
for file in [eligibility_output, stratified_output, weighted_output, report_output]:
    print(file)

if failed_checks:
    raise ValueError(
        "Step 8D validation failed. Do not use the seasonal-bias sensitivity "
        f"results. Failed checks: {failed_checks}"
    )

print(
    "\nSTEP 8D PASSED: seasonal eligibility imbalance was quantified, "
    "season-stratified associations were evaluated where estimable, and "
    "stabilized inverse-eligibility-weighted sensitivity analyses were completed."
)
