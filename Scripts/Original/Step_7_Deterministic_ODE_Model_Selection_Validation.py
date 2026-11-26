from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import lsq_linear, minimize
from scipy.signal import lfilter


# ============================================================
# 1. FILE PATHS AND ANALYSIS SETTINGS
# ============================================================

DATA_ROOT = Path(
    "/content/drive/MyDrive/Phuket_Similan_Data"
)

ANALYSIS_FOLDER = DATA_ROOT / "Analysis_Data"
TABLES_FOLDER = DATA_ROOT / "Results" / "Tables"

INPUT_FILE = (
    ANALYSIS_FOLDER
    / "ode_forcing_observations_2003_2025.nc"
)

OUTPUT_FILE = (
    ANALYSIS_FOLDER
    / "deterministic_ode_predictions_2003_2025.nc"
)

CV_FOLD_FILE = (
    TABLES_FOLDER
    / "ODE_Candidate_Model_Cross_Validation_Folds.csv"
)

CV_SUMMARY_FILE = (
    TABLES_FOLDER
    / "ODE_Candidate_Model_Cross_Validation_Summary.csv"
)

PARAMETER_FILE = (
    TABLES_FOLDER
    / "ODE_Selected_Model_Cell_Parameters.csv"
)

PERFORMANCE_FILE = (
    TABLES_FOLDER
    / "ODE_Selected_Model_Performance.csv"
)

SELECTION_FILE = (
    TABLES_FOLDER
    / "ODE_Selected_Model.json"
)

FAILURE_FILE = (
    TABLES_FOLDER
    / "ODE_Fitting_Failures.csv"
)

DEVELOPMENT_START = 2003
DEVELOPMENT_END = 2020
VALIDATION_START = 2021
VALIDATION_END = 2025

# Six contiguous, non-overlapping three-year blocks. Only development-period
# responses are used during model selection.
CV_YEAR_BLOCKS = [
    (2003, 2005),
    (2006, 2008),
    (2009, 2011),
    (2012, 2014),
    (2015, 2017),
    (2018, 2020),
]

MODEL_ORDER = ["M0", "M1", "M2", "M3"]

MODEL_DESCRIPTIONS = {
    "M0": "Recovery only",
    "M1": "Linear MHW exposure",
    "M2": "Nonlinear MHW exposure",
    "M3": "Nonlinear MHW exposure plus wind anomaly",
}

# Recovery half-life bounds imply strictly positive lambda.
MINIMUM_HALF_LIFE_DAYS = 1.5
MAXIMUM_HALF_LIFE_DAYS = 730.0

LOG_LAMBDA_LOWER = np.log(
    np.log(2.0) / MAXIMUM_HALF_LIFE_DAYS
)
LOG_LAMBDA_UPPER = np.log(
    np.log(2.0) / MINIMUM_HALF_LIFE_DAYS
)

P_LOWER = 0.5
P_UPPER = 3.0

# Generous numerical bounds for the linear coefficients. These prevent
# unstable extrapolation while allowing both suppression and enhancement.
INITIAL_ANOMALY_BOUNDS = (-6.0, 6.0)
THERMAL_COEFFICIENT_BOUNDS = (-2.0, 2.0)
WIND_COEFFICIENT_BOUNDS = (-2.0, 2.0)

MINIMUM_TRAINING_OBSERVATIONS = 80
MINIMUM_HOLDOUT_OBSERVATIONS = 20

CV_MULTISTARTS = 4
FINAL_MULTISTARTS = 8
OPTIMIZER_MAX_ITERATIONS = 150
OPTIMIZER_FTOL = 1e-10

# A common corridor-wide model is chosen by the one-standard-error rule.
MODEL_SELECTION_RULE = "one_standard_error"

# All 248 eligible ecological cells are expected to fit successfully.
REQUIRE_ALL_FINAL_CELL_FITS = True

RANDOM_SEED = 20260827


# ============================================================
# 2. INPUT VALIDATION AND ARRAY HELPERS
# ============================================================

REQUIRED_VARIABLES = [
    "daily_mhw_thermal_exposure",
    "daily_standardized_wind_anomaly",
    "observed_chlor_a",
    "seasonal_baseline_chlor_a",
    "observed_log_chlorophyll_anomaly",
    "observation_weight",
    "observation_quality_mask",
    "composite_mhw_days",
    "development_period",
    "independent_validation_period",
    "daily_start_index",
    "daily_end_index",
    "composite_day_count",
    "ecological_analysis_mask",
    "ocean_area",
]


def validate_input_dataset(dataset: xr.Dataset) -> None:
    """Fail early if the Step 6C contract is not satisfied."""

    missing = [
        name for name in REQUIRED_VARIABLES
        if name not in dataset.variables
    ]

    if missing:
        raise KeyError(
            "Step 7 input is missing required variables: "
            + ", ".join(missing)
        )

    expected_sizes = {
        "daily_time": 8401,
        "composite_time": 1058,
        "lat": 15,
        "lon": 19,
    }

    for dimension, expected_size in expected_sizes.items():
        actual_size = dataset.sizes.get(dimension)
        if actual_size != expected_size:
            raise ValueError(
                f"{dimension} has size {actual_size}; "
                f"expected {expected_size}."
            )

    ecological_mask = np.asarray(
        dataset["ecological_analysis_mask"].values
    ).astype(bool)

    if int(ecological_mask.sum()) != 248:
        raise ValueError(
            "Expected 248 eligible ecological cells."
        )

    response = np.asarray(
        dataset["observed_log_chlorophyll_anomaly"].values,
        dtype=float,
    )
    weight = np.asarray(
        dataset["observation_weight"].values,
        dtype=float,
    )

    if not np.array_equal(
        np.isfinite(response),
        weight > 0,
    ):
        raise ValueError(
            "Finite responses and positive observation weights disagree."
        )

    if not bool(
        np.isfinite(weight).all()
        and (weight >= 0).all()
        and (weight <= 1).all()
    ):
        raise ValueError(
            "Observation weights must be finite and between zero and one."
        )

    development_flag = np.asarray(
        dataset["development_period"].values
    ).astype(bool)
    validation_flag = np.asarray(
        dataset["independent_validation_period"].values
    ).astype(bool)

    if int(development_flag.sum()) != 828:
        raise ValueError(
            "Expected 828 development composites."
        )

    if int(validation_flag.sum()) != 230:
        raise ValueError(
            "Expected 230 independent-validation composites."
        )

    if bool((development_flag & validation_flag).any()):
        raise ValueError(
            "Development and validation periods overlap."
        )

    if not bool((development_flag | validation_flag).all()):
        raise ValueError(
            "Some composites are assigned to neither analysis period."
        )

    start_index = np.asarray(
        dataset["daily_start_index"].values,
        dtype=int,
    )
    end_index = np.asarray(
        dataset["daily_end_index"].values,
        dtype=int,
    )
    day_count = np.asarray(
        dataset["composite_day_count"].values,
        dtype=int,
    )

    if not bool(
        start_index[0] == 0
        and end_index[-1] == 8400
        and np.array_equal(
            start_index[1:],
            end_index[:-1] + 1,
        )
        and np.array_equal(
            end_index - start_index + 1,
            day_count,
        )
    ):
        raise ValueError(
            "Composite-to-daily index mapping is invalid."
        )

    exposure = np.asarray(
        dataset["daily_mhw_thermal_exposure"].values,
        dtype=float,
    )
    wind = np.asarray(
        dataset["daily_standardized_wind_anomaly"].values,
        dtype=float,
    )

    if not bool(
        np.isfinite(exposure[:, ecological_mask]).all()
        and (exposure[:, ecological_mask] >= 0).all()
    ):
        raise ValueError(
            "Daily MHW exposure is incomplete or negative."
        )

    if not bool(
        np.isfinite(wind[:, ecological_mask]).all()
    ):
        raise ValueError(
            "Daily standardized wind anomaly is incomplete."
        )


def flatten_ecological_cells(
    values: np.ndarray,
    ecological_flat_indices: np.ndarray,
) -> np.ndarray:
    """Convert (..., lat, lon) fields to (..., ecological_cell)."""

    leading_shape = values.shape[:-2]
    spatial_size = values.shape[-2] * values.shape[-1]
    reshaped = values.reshape(*leading_shape, spatial_size)
    return reshaped[..., ecological_flat_indices]


def composite_average(
    daily_values: np.ndarray,
    start_index: np.ndarray,
    end_index: np.ndarray,
) -> np.ndarray:
    """Average a complete daily series over exact composite intervals."""

    cumulative = np.concatenate(
        ([0.0], np.cumsum(daily_values, dtype=float))
    )
    totals = (
        cumulative[end_index + 1]
        - cumulative[start_index]
    )
    counts = end_index - start_index + 1
    return totals / counts


# ============================================================
# 3. EXACT DAILY ODE PROPAGATION
# ============================================================

def recovery_components(
    lambda_value: float,
    number_days: int,
) -> tuple[float, float, np.ndarray]:
    """Return exact daily decay, forcing gain, and initial-state basis."""

    decay = float(np.exp(-lambda_value))
    gain = float(-np.expm1(-lambda_value) / lambda_value)
    initial_basis = np.power(
        decay,
        np.arange(1, number_days + 1, dtype=float),
    )
    return decay, gain, initial_basis


def forced_daily_basis(
    forcing: np.ndarray,
    decay: float,
    gain: float,
) -> np.ndarray:
    """Exact response to a unit coefficient under daily constant forcing."""

    return lfilter(
        [gain],
        [1.0, -decay],
        forcing,
    )


def coefficient_bounds(
    model_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    lower = [INITIAL_ANOMALY_BOUNDS[0]]
    upper = [INITIAL_ANOMALY_BOUNDS[1]]

    if model_name in {"M1", "M2", "M3"}:
        lower.append(THERMAL_COEFFICIENT_BOUNDS[0])
        upper.append(THERMAL_COEFFICIENT_BOUNDS[1])

    if model_name == "M3":
        lower.append(WIND_COEFFICIENT_BOUNDS[0])
        upper.append(WIND_COEFFICIENT_BOUNDS[1])

    return np.asarray(lower), np.asarray(upper)


def build_model_bases(
    model_name: str,
    lambda_value: float,
    p_value: float,
    daily_exposure: np.ndarray,
    daily_wind: np.ndarray,
    start_index: np.ndarray,
    end_index: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build daily and composite design matrices for a candidate model."""

    decay, gain, initial_basis = recovery_components(
        lambda_value,
        len(daily_exposure),
    )

    daily_columns = [initial_basis]

    if model_name in {"M1", "M2", "M3"}:
        thermal_forcing = np.power(
            daily_exposure,
            p_value,
        )
        thermal_basis = forced_daily_basis(
            thermal_forcing,
            decay,
            gain,
        )
        daily_columns.append(thermal_basis)

    if model_name == "M3":
        wind_basis = forced_daily_basis(
            daily_wind,
            decay,
            gain,
        )
        daily_columns.append(wind_basis)

    daily_design = np.column_stack(daily_columns)

    composite_columns = [
        composite_average(
            daily_design[:, column],
            start_index,
            end_index,
        )
        for column in range(daily_design.shape[1])
    ]
    composite_design = np.column_stack(composite_columns)

    return daily_design, composite_design


# ============================================================
# 4. PROFILED PARAMETER ESTIMATION
# ============================================================

def unpack_nonlinear_parameters(
    model_name: str,
    nonlinear_parameters: np.ndarray,
) -> tuple[float, float]:
    lambda_value = float(
        np.exp(nonlinear_parameters[0])
    )

    if model_name in {"M2", "M3"}:
        p_value = float(nonlinear_parameters[1])
    else:
        p_value = 1.0

    return lambda_value, p_value


def profiled_linear_fit(
    model_name: str,
    nonlinear_parameters: np.ndarray,
    daily_exposure: np.ndarray,
    daily_wind: np.ndarray,
    response: np.ndarray,
    weight: np.ndarray,
    fit_mask: np.ndarray,
    start_index: np.ndarray,
    end_index: np.ndarray,
    return_predictions: bool = False,
) -> dict:
    """Fit linear coefficients conditional on lambda and p."""

    lambda_value, p_value = unpack_nonlinear_parameters(
        model_name,
        nonlinear_parameters,
    )

    daily_design, composite_design = build_model_bases(
        model_name,
        lambda_value,
        p_value,
        daily_exposure,
        daily_wind,
        start_index,
        end_index,
    )

    valid_fit = (
        fit_mask
        & np.isfinite(response)
        & np.isfinite(weight)
        & (weight > 0)
    )

    if int(valid_fit.sum()) < composite_design.shape[1] + 2:
        return {
            "success": False,
            "objective": np.inf,
            "message": "Insufficient observations for the linear profile.",
        }

    square_root_weight = np.sqrt(weight[valid_fit])
    weighted_design = (
        composite_design[valid_fit]
        * square_root_weight[:, None]
    )
    weighted_response = (
        response[valid_fit]
        * square_root_weight
    )

    lower_bounds, upper_bounds = coefficient_bounds(model_name)

    linear_result = lsq_linear(
        weighted_design,
        weighted_response,
        bounds=(lower_bounds, upper_bounds),
        # The design has only one to three columns. BVLS is materially
        # faster than an iterative sparse solver for this small dense problem.
        method="bvls",
        max_iter=50,
    )

    if not linear_result.success:
        return {
            "success": False,
            "objective": np.inf,
            "message": linear_result.message,
        }

    coefficients = linear_result.x
    fitted_values = composite_design[valid_fit] @ coefficients
    residuals = response[valid_fit] - fitted_values
    weight_sum = float(weight[valid_fit].sum())
    weighted_sse = float(
        np.sum(weight[valid_fit] * residuals**2)
    )
    objective = weighted_sse / weight_sum

    result = {
        "success": np.isfinite(objective),
        "objective": objective,
        "weighted_sse": weighted_sse,
        "weight_sum": weight_sum,
        "coefficients": coefficients,
        "lambda": lambda_value,
        "p": p_value,
        "message": linear_result.message,
    }

    if return_predictions:
        result["daily_prediction"] = daily_design @ coefficients
        result["composite_prediction"] = (
            composite_design @ coefficients
        )

    return result


def nonlinear_starting_values(
    model_name: str,
    number_starts: int,
) -> list[np.ndarray]:
    """Deterministic, dispersed starting values for nonlinear optimization."""

    half_life_starts = np.geomspace(
        3.0,
        365.0,
        number_starts,
    )
    log_lambda_starts = np.log(
        np.log(2.0) / half_life_starts
    )

    if model_name in {"M2", "M3"}:
        p_starts = np.linspace(
            P_LOWER + 0.15,
            P_UPPER - 0.15,
            number_starts,
        )
        return [
            np.asarray([log_lambda, p_value], dtype=float)
            for log_lambda, p_value
            in zip(log_lambda_starts, p_starts)
        ]

    return [
        np.asarray([log_lambda], dtype=float)
        for log_lambda in log_lambda_starts
    ]


def fit_cell_model(
    model_name: str,
    daily_exposure: np.ndarray,
    daily_wind: np.ndarray,
    response: np.ndarray,
    weight: np.ndarray,
    fit_mask: np.ndarray,
    start_index: np.ndarray,
    end_index: np.ndarray,
    number_starts: int,
) -> dict:
    """Fit one candidate model to one ecological grid cell."""

    valid_fit = (
        fit_mask
        & np.isfinite(response)
        & np.isfinite(weight)
        & (weight > 0)
    )

    if int(valid_fit.sum()) < MINIMUM_TRAINING_OBSERVATIONS:
        return {
            "success": False,
            "message": (
                "Fewer than the minimum number of training observations."
            ),
        }

    if model_name in {"M2", "M3"}:
        nonlinear_bounds = [
            (LOG_LAMBDA_LOWER, LOG_LAMBDA_UPPER),
            (P_LOWER, P_UPPER),
        ]
    else:
        nonlinear_bounds = [
            (LOG_LAMBDA_LOWER, LOG_LAMBDA_UPPER),
        ]

    def objective(parameters: np.ndarray) -> float:
        profile = profiled_linear_fit(
            model_name=model_name,
            nonlinear_parameters=parameters,
            daily_exposure=daily_exposure,
            daily_wind=daily_wind,
            response=response,
            weight=weight,
            fit_mask=fit_mask,
            start_index=start_index,
            end_index=end_index,
            return_predictions=False,
        )
        return float(profile["objective"])

    best_parameters = None
    best_objective = np.inf
    optimizer_messages = []

    for starting_value in nonlinear_starting_values(
        model_name,
        number_starts,
    ):
        optimization = minimize(
            objective,
            x0=starting_value,
            method="L-BFGS-B",
            bounds=nonlinear_bounds,
            options={
                "maxiter": OPTIMIZER_MAX_ITERATIONS,
                "ftol": OPTIMIZER_FTOL,
                "maxls": 40,
            },
        )

        candidate_objective = float(optimization.fun)
        optimizer_messages.append(str(optimization.message))

        if (
            np.isfinite(candidate_objective)
            and candidate_objective < best_objective
        ):
            best_objective = candidate_objective
            best_parameters = np.asarray(
                optimization.x,
                dtype=float,
            )

    if best_parameters is None:
        return {
            "success": False,
            "message": "All nonlinear optimization starts failed.",
            "optimizer_messages": optimizer_messages,
        }

    final_profile = profiled_linear_fit(
        model_name=model_name,
        nonlinear_parameters=best_parameters,
        daily_exposure=daily_exposure,
        daily_wind=daily_wind,
        response=response,
        weight=weight,
        fit_mask=fit_mask,
        start_index=start_index,
        end_index=end_index,
        return_predictions=True,
    )

    if not final_profile["success"]:
        return final_profile

    coefficients = final_profile["coefficients"]
    coefficient_position = 0

    initial_anomaly = float(coefficients[coefficient_position])
    coefficient_position += 1

    gamma = 0.0
    eta = 0.0

    if model_name in {"M1", "M2", "M3"}:
        gamma = float(coefficients[coefficient_position])
        coefficient_position += 1

    if model_name == "M3":
        eta = float(coefficients[coefficient_position])

    final_profile.update({
        "success": True,
        "model": model_name,
        "x_initial": initial_anomaly,
        "gamma": gamma,
        "eta": eta,
        "recovery_half_life_days": (
            np.log(2.0) / final_profile["lambda"]
        ),
        "number_fit_observations": int(valid_fit.sum()),
        "optimizer_messages": optimizer_messages,
    })

    return final_profile


# ============================================================
# 5. PERFORMANCE METRICS
# ============================================================

def weighted_performance(
    observed: np.ndarray,
    predicted: np.ndarray,
    weight: np.ndarray,
    selection_mask: np.ndarray,
) -> dict:
    """Calculate weighted predictive metrics without filling missing data."""

    valid = (
        selection_mask
        & np.isfinite(observed)
        & np.isfinite(predicted)
        & np.isfinite(weight)
        & (weight > 0)
    )

    number_observations = int(valid.sum())

    if number_observations == 0:
        return {
            "n_observations": 0,
            "weight_sum": 0.0,
            "rmse": np.nan,
            "mae": np.nan,
            "bias": np.nan,
            "correlation": np.nan,
            "r_squared": np.nan,
        }

    y = observed[valid]
    y_hat = predicted[valid]
    w = weight[valid]
    residual = y - y_hat
    weight_sum = float(w.sum())

    rmse = float(
        np.sqrt(np.sum(w * residual**2) / weight_sum)
    )
    mae = float(
        np.sum(w * np.abs(residual)) / weight_sum
    )
    bias = float(
        np.sum(w * (y_hat - y)) / weight_sum
    )

    observed_mean = float(np.sum(w * y) / weight_sum)
    predicted_mean = float(np.sum(w * y_hat) / weight_sum)

    observed_centered = y - observed_mean
    predicted_centered = y_hat - predicted_mean

    observed_ss = float(
        np.sum(w * observed_centered**2)
    )
    predicted_ss = float(
        np.sum(w * predicted_centered**2)
    )
    covariance = float(
        np.sum(w * observed_centered * predicted_centered)
    )

    if observed_ss > 0 and predicted_ss > 0:
        correlation = covariance / np.sqrt(
            observed_ss * predicted_ss
        )
    else:
        correlation = np.nan

    if observed_ss > 0:
        r_squared = 1.0 - (
            np.sum(w * residual**2) / observed_ss
        )
    else:
        r_squared = np.nan

    return {
        "n_observations": number_observations,
        "weight_sum": weight_sum,
        "rmse": rmse,
        "mae": mae,
        "bias": bias,
        "correlation": float(correlation),
        "r_squared": float(r_squared),
    }


def pooled_error_accumulator() -> dict:
    return {
        "weighted_squared_error": 0.0,
        "weighted_absolute_error": 0.0,
        "weighted_signed_error": 0.0,
        "weight_sum": 0.0,
        "n_observations": 0,
        "n_cells": 0,
        "n_failed_cells": 0,
    }


def add_holdout_errors(
    accumulator: dict,
    observed: np.ndarray,
    predicted: np.ndarray,
    weight: np.ndarray,
    holdout_mask: np.ndarray,
) -> None:
    valid = (
        holdout_mask
        & np.isfinite(observed)
        & np.isfinite(predicted)
        & np.isfinite(weight)
        & (weight > 0)
    )

    if int(valid.sum()) == 0:
        return

    residual = predicted[valid] - observed[valid]
    selected_weight = weight[valid]

    accumulator["weighted_squared_error"] += float(
        np.sum(selected_weight * residual**2)
    )
    accumulator["weighted_absolute_error"] += float(
        np.sum(selected_weight * np.abs(residual))
    )
    accumulator["weighted_signed_error"] += float(
        np.sum(selected_weight * residual)
    )
    accumulator["weight_sum"] += float(selected_weight.sum())
    accumulator["n_observations"] += int(valid.sum())
    accumulator["n_cells"] += 1


# ============================================================
# 6. TEMPORALLY BLOCKED MODEL SELECTION
# ============================================================

def run_blocked_cross_validation(
    daily_exposure: np.ndarray,
    daily_wind: np.ndarray,
    response: np.ndarray,
    weight: np.ndarray,
    composite_years: np.ndarray,
    development_flag: np.ndarray,
    start_index: np.ndarray,
    end_index: np.ndarray,
    cell_latitudes: np.ndarray,
    cell_longitudes: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, str, float]:
    fold_rows = []
    number_cells = response.shape[1]

    print("\nTEMPORALLY BLOCKED MODEL SELECTION")
    print("-" * 72)

    for model_name in MODEL_ORDER:
        print(
            f"\n{model_name}: {MODEL_DESCRIPTIONS[model_name]}"
        )

        for fold_number, (holdout_start, holdout_end) in enumerate(
            CV_YEAR_BLOCKS,
            start=1,
        ):
            holdout_mask = (
                development_flag
                & (composite_years >= holdout_start)
                & (composite_years <= holdout_end)
            )
            training_mask = development_flag & ~holdout_mask

            accumulator = pooled_error_accumulator()

            for cell_index in range(number_cells):
                cell_response = response[:, cell_index]
                cell_weight = weight[:, cell_index]

                valid_training_count = int(
                    (
                        training_mask
                        & np.isfinite(cell_response)
                        & (cell_weight > 0)
                    ).sum()
                )
                valid_holdout_count = int(
                    (
                        holdout_mask
                        & np.isfinite(cell_response)
                        & (cell_weight > 0)
                    ).sum()
                )

                if (
                    valid_training_count
                    < MINIMUM_TRAINING_OBSERVATIONS
                    or valid_holdout_count
                    < MINIMUM_HOLDOUT_OBSERVATIONS
                ):
                    accumulator["n_failed_cells"] += 1
                    continue

                fit = fit_cell_model(
                    model_name=model_name,
                    daily_exposure=daily_exposure[:, cell_index],
                    daily_wind=daily_wind[:, cell_index],
                    response=cell_response,
                    weight=cell_weight,
                    fit_mask=training_mask,
                    start_index=start_index,
                    end_index=end_index,
                    number_starts=CV_MULTISTARTS,
                )

                if not fit["success"]:
                    accumulator["n_failed_cells"] += 1
                    continue

                add_holdout_errors(
                    accumulator=accumulator,
                    observed=cell_response,
                    predicted=fit["composite_prediction"],
                    weight=cell_weight,
                    holdout_mask=holdout_mask,
                )

                if (
                    (cell_index + 1) % 50 == 0
                    or cell_index + 1 == number_cells
                ):
                    print(
                        f"  Fold {fold_number}/"
                        f"{len(CV_YEAR_BLOCKS)}, cells "
                        f"{cell_index + 1}/{number_cells}"
                    )

            if accumulator["weight_sum"] <= 0:
                fold_rmse = np.nan
                fold_mae = np.nan
                fold_bias = np.nan
            else:
                fold_rmse = np.sqrt(
                    accumulator["weighted_squared_error"]
                    / accumulator["weight_sum"]
                )
                fold_mae = (
                    accumulator["weighted_absolute_error"]
                    / accumulator["weight_sum"]
                )
                fold_bias = (
                    accumulator["weighted_signed_error"]
                    / accumulator["weight_sum"]
                )

            fold_rows.append({
                "model": model_name,
                "description": MODEL_DESCRIPTIONS[model_name],
                "fold": fold_number,
                "holdout_start_year": holdout_start,
                "holdout_end_year": holdout_end,
                "rmse": float(fold_rmse),
                "mae": float(fold_mae),
                "bias": float(fold_bias),
                "n_observations": accumulator["n_observations"],
                "weight_sum": accumulator["weight_sum"],
                "n_cells": accumulator["n_cells"],
                "n_failed_or_ineligible_cells": (
                    accumulator["n_failed_cells"]
                ),
            })

            print(
                f"  Fold {fold_number}: {holdout_start}–{holdout_end}; "
                f"RMSE={fold_rmse:.5f}; "
                f"MAE={fold_mae:.5f}; "
                f"cells={accumulator['n_cells']}; "
                f"failed/ineligible="
                f"{accumulator['n_failed_cells']}"
            )

    fold_table = pd.DataFrame(fold_rows)

    summary_rows = []

    for model_name in MODEL_ORDER:
        selected = fold_table.loc[
            fold_table["model"] == model_name
        ].copy()
        finite_rmse = selected["rmse"].dropna()

        if len(finite_rmse) == 0:
            mean_rmse = np.nan
            sd_rmse = np.nan
            se_rmse = np.nan
        else:
            mean_rmse = float(finite_rmse.mean())
            sd_rmse = float(finite_rmse.std(ddof=1))
            se_rmse = float(
                sd_rmse / np.sqrt(len(finite_rmse))
            )

        total_weight = float(selected["weight_sum"].sum())
        pooled_rmse = float(
            np.sqrt(
                np.sum(
                    selected["rmse"]**2
                    * selected["weight_sum"]
                )
                / total_weight
            )
        )
        pooled_mae = float(
            np.sum(
                selected["mae"]
                * selected["weight_sum"]
            )
            / total_weight
        )
        pooled_bias = float(
            np.sum(
                selected["bias"]
                * selected["weight_sum"]
            )
            / total_weight
        )

        summary_rows.append({
            "model": model_name,
            "description": MODEL_DESCRIPTIONS[model_name],
            "complexity_rank": MODEL_ORDER.index(model_name),
            "mean_fold_rmse": mean_rmse,
            "sd_fold_rmse": sd_rmse,
            "se_fold_rmse": se_rmse,
            "pooled_rmse": pooled_rmse,
            "pooled_mae": pooled_mae,
            "pooled_bias": pooled_bias,
            "folds_completed": int(finite_rmse.size),
            "total_holdout_observations": int(
                selected["n_observations"].sum()
            ),
        })

    summary_table = pd.DataFrame(summary_rows)

    eligible_summary = summary_table.loc[
        np.isfinite(summary_table["mean_fold_rmse"])
        & (summary_table["folds_completed"] == len(CV_YEAR_BLOCKS))
    ].copy()

    if eligible_summary.empty:
        raise ValueError(
            "No candidate model completed all cross-validation folds."
        )

    best_row = eligible_summary.loc[
        eligible_summary["mean_fold_rmse"].idxmin()
    ]
    selection_threshold = float(
        best_row["mean_fold_rmse"]
        + best_row["se_fold_rmse"]
    )

    comparable_models = eligible_summary.loc[
        eligible_summary["mean_fold_rmse"]
        <= selection_threshold
    ].sort_values("complexity_rank")

    selected_model = str(
        comparable_models.iloc[0]["model"]
    )

    summary_table["best_mean_rmse_model"] = (
        summary_table["model"] == best_row["model"]
    )
    summary_table["within_one_standard_error"] = (
        summary_table["mean_fold_rmse"]
        <= selection_threshold
    )
    summary_table["selected_model"] = (
        summary_table["model"] == selected_model
    )

    return (
        fold_table,
        summary_table,
        selected_model,
        selection_threshold,
    )


# ============================================================
# 7. DEVELOPMENT REFIT AND INDEPENDENT VALIDATION
# ============================================================

def refit_selected_model(
    selected_model: str,
    daily_exposure: np.ndarray,
    daily_wind: np.ndarray,
    response: np.ndarray,
    weight: np.ndarray,
    composite_mhw_days: np.ndarray,
    development_flag: np.ndarray,
    validation_flag: np.ndarray,
    start_index: np.ndarray,
    end_index: np.ndarray,
    cell_latitudes: np.ndarray,
    cell_longitudes: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    number_days, number_cells = daily_exposure.shape
    number_composites = response.shape[0]

    daily_prediction = np.full(
        (number_days, number_cells),
        np.nan,
        dtype=float,
    )
    composite_prediction = np.full(
        (number_composites, number_cells),
        np.nan,
        dtype=float,
    )

    parameter_rows = []
    performance_rows = []
    failure_rows = []

    print("\nDEVELOPMENT-PERIOD REFIT")
    print("-" * 72)
    print(
        f"Selected corridor-wide model: {selected_model} — "
        f"{MODEL_DESCRIPTIONS[selected_model]}"
    )

    for cell_index in range(number_cells):
        fit = fit_cell_model(
            model_name=selected_model,
            daily_exposure=daily_exposure[:, cell_index],
            daily_wind=daily_wind[:, cell_index],
            response=response[:, cell_index],
            weight=weight[:, cell_index],
            fit_mask=development_flag,
            start_index=start_index,
            end_index=end_index,
            number_starts=FINAL_MULTISTARTS,
        )

        latitude = float(cell_latitudes[cell_index])
        longitude = float(cell_longitudes[cell_index])

        if not fit["success"]:
            failure_rows.append({
                "cell_index": cell_index,
                "latitude": latitude,
                "longitude": longitude,
                "model": selected_model,
                "stage": "development_refit",
                "message": fit.get("message", "Unknown fitting failure"),
            })
            continue

        daily_prediction[:, cell_index] = fit["daily_prediction"]
        composite_prediction[:, cell_index] = (
            fit["composite_prediction"]
        )

        parameter_rows.append({
            "cell_index": cell_index,
            "latitude": latitude,
            "longitude": longitude,
            "model": selected_model,
            "lambda_per_day": float(fit["lambda"]),
            "recovery_half_life_days": float(
                fit["recovery_half_life_days"]
            ),
            "gamma": float(fit["gamma"]),
            "p": float(fit["p"]),
            "eta": float(fit["eta"]),
            "initial_log_anomaly": float(fit["x_initial"]),
            "development_objective": float(fit["objective"]),
            "development_observations": int(
                fit["number_fit_observations"]
            ),
        })

        for period_name, period_mask in [
            ("Development 2003-2020", development_flag),
            ("Independent validation 2021-2025", validation_flag),
        ]:
            cell_mhw_mask = (
                composite_mhw_days[:, cell_index] > 0
            )

            for condition, condition_mask in [
                ("All composites", np.ones_like(period_mask, dtype=bool)),
                ("MHW composites", cell_mhw_mask),
                ("Non-MHW composites", ~cell_mhw_mask),
            ]:
                metrics = weighted_performance(
                    observed=response[:, cell_index],
                    predicted=composite_prediction[:, cell_index],
                    weight=weight[:, cell_index],
                    selection_mask=period_mask & condition_mask,
                )

                performance_rows.append({
                    "spatial_level": "Grid cell",
                    "cell_index": cell_index,
                    "latitude": latitude,
                    "longitude": longitude,
                    "model": selected_model,
                    "period": period_name,
                    "condition": condition,
                    **metrics,
                })

        if (
            (cell_index + 1) % 25 == 0
            or cell_index + 1 == number_cells
        ):
            print(
                f"Fitted cells: {cell_index + 1}/{number_cells}"
            )

    # Corridor-pooled performance is evaluated only after all cell fits.
    for period_name, period_mask in [
        ("Development 2003-2020", development_flag),
        ("Independent validation 2021-2025", validation_flag),
    ]:
        expanded_period_mask = np.broadcast_to(
            period_mask[:, None],
            response.shape,
        )

        for condition, condition_mask in [
            (
                "All composites",
                np.ones_like(composite_mhw_days, dtype=bool),
            ),
            ("MHW composites", composite_mhw_days > 0),
            ("Non-MHW composites", composite_mhw_days == 0),
        ]:
            metrics = weighted_performance(
                observed=response,
                predicted=composite_prediction,
                weight=weight,
                selection_mask=(
                    expanded_period_mask & condition_mask
                ),
            )
            performance_rows.append({
                "spatial_level": "Corridor pooled",
                "cell_index": np.nan,
                "latitude": np.nan,
                "longitude": np.nan,
                "model": selected_model,
                "period": period_name,
                "condition": condition,
                **metrics,
            })

    return (
        daily_prediction,
        composite_prediction,
        pd.DataFrame(parameter_rows),
        pd.DataFrame(performance_rows),
        pd.DataFrame(failure_rows),
    )


# ============================================================
# 8. OUTPUT CONSTRUCTION
# ============================================================

def restore_spatial_array(
    flattened_values: np.ndarray,
    ecological_flat_indices: np.ndarray,
    latitude_count: int,
    longitude_count: int,
    fill_value: float = np.nan,
) -> np.ndarray:
    leading_shape = flattened_values.shape[:-1]
    restored = np.full(
        (*leading_shape, latitude_count * longitude_count),
        fill_value,
        dtype=float,
    )
    restored[..., ecological_flat_indices] = flattened_values
    return restored.reshape(
        *leading_shape,
        latitude_count,
        longitude_count,
    )


def build_output_dataset(
    source_dataset: xr.Dataset,
    selected_model: str,
    selection_threshold: float,
    daily_prediction_flat: np.ndarray,
    composite_prediction_flat: np.ndarray,
    parameter_table: pd.DataFrame,
    ecological_flat_indices: np.ndarray,
) -> xr.Dataset:
    latitude_count = source_dataset.sizes["lat"]
    longitude_count = source_dataset.sizes["lon"]

    daily_prediction = restore_spatial_array(
        daily_prediction_flat,
        ecological_flat_indices,
        latitude_count,
        longitude_count,
    )
    composite_prediction = restore_spatial_array(
        composite_prediction_flat,
        ecological_flat_indices,
        latitude_count,
        longitude_count,
    )

    baseline_chlorophyll = np.asarray(
        source_dataset["seasonal_baseline_chlor_a"].values,
        dtype=float,
    )
    observed_anomaly = np.asarray(
        source_dataset[
            "observed_log_chlorophyll_anomaly"
        ].values,
        dtype=float,
    )

    predicted_chlorophyll = (
        baseline_chlorophyll
        * np.exp(np.clip(composite_prediction, -20.0, 20.0))
    )

    residual = np.where(
        np.isfinite(observed_anomaly),
        observed_anomaly - composite_prediction,
        np.nan,
    )

    grid_shape = (latitude_count, longitude_count)
    parameter_fields = {
        "lambda_per_day": np.full(grid_shape, np.nan),
        "recovery_half_life_days": np.full(grid_shape, np.nan),
        "gamma": np.full(grid_shape, np.nan),
        "p": np.full(grid_shape, np.nan),
        "eta": np.full(grid_shape, np.nan),
        "initial_log_anomaly": np.full(grid_shape, np.nan),
        "development_objective": np.full(grid_shape, np.nan),
        "development_observations": np.zeros(
            grid_shape,
            dtype=np.int16,
        ),
        "fit_success": np.zeros(grid_shape, dtype=np.uint8),
    }

    for row in parameter_table.itertuples(index=False):
        cell_index = int(row.cell_index)
        flat_spatial_index = int(
            ecological_flat_indices[cell_index]
        )
        lat_index, lon_index = np.unravel_index(
            flat_spatial_index,
            grid_shape,
        )

        for field in [
            "lambda_per_day",
            "recovery_half_life_days",
            "gamma",
            "p",
            "eta",
            "initial_log_anomaly",
            "development_objective",
        ]:
            parameter_fields[field][lat_index, lon_index] = float(
                getattr(row, field)
            )

        parameter_fields["development_observations"][
            lat_index,
            lon_index,
        ] = int(row.development_observations)
        parameter_fields["fit_success"][
            lat_index,
            lon_index,
        ] = 1

    output_dataset = xr.Dataset(
        data_vars={
            "predicted_daily_log_chlorophyll_anomaly": (
                ("daily_time", "lat", "lon"),
                daily_prediction.astype(np.float32),
            ),
            "predicted_composite_log_chlorophyll_anomaly": (
                ("composite_time", "lat", "lon"),
                composite_prediction.astype(np.float32),
            ),
            "predicted_composite_chlor_a": (
                ("composite_time", "lat", "lon"),
                predicted_chlorophyll.astype(np.float32),
            ),
            "observed_log_chlorophyll_anomaly": (
                ("composite_time", "lat", "lon"),
                observed_anomaly.astype(np.float32),
            ),
            "observed_chlor_a": source_dataset[
                "observed_chlor_a"
            ],
            "seasonal_baseline_chlor_a": source_dataset[
                "seasonal_baseline_chlor_a"
            ],
            "log_anomaly_residual_observed_minus_predicted": (
                ("composite_time", "lat", "lon"),
                residual.astype(np.float32),
            ),
            "observation_weight": source_dataset[
                "observation_weight"
            ],
            "daily_mhw_thermal_exposure": source_dataset[
                "daily_mhw_thermal_exposure"
            ],
            "daily_standardized_wind_anomaly": source_dataset[
                "daily_standardized_wind_anomaly"
            ],
            "composite_mhw_days": source_dataset[
                "composite_mhw_days"
            ],
            "development_period": source_dataset[
                "development_period"
            ],
            "independent_validation_period": source_dataset[
                "independent_validation_period"
            ],
            "ecological_analysis_mask": source_dataset[
                "ecological_analysis_mask"
            ],
            "ocean_area": source_dataset["ocean_area"],
            "lambda_per_day": (
                ("lat", "lon"),
                parameter_fields["lambda_per_day"].astype(np.float32),
            ),
            "recovery_half_life_days": (
                ("lat", "lon"),
                parameter_fields[
                    "recovery_half_life_days"
                ].astype(np.float32),
            ),
            "gamma": (
                ("lat", "lon"),
                parameter_fields["gamma"].astype(np.float32),
            ),
            "p": (
                ("lat", "lon"),
                parameter_fields["p"].astype(np.float32),
            ),
            "eta": (
                ("lat", "lon"),
                parameter_fields["eta"].astype(np.float32),
            ),
            "initial_log_anomaly": (
                ("lat", "lon"),
                parameter_fields[
                    "initial_log_anomaly"
                ].astype(np.float32),
            ),
            "development_objective": (
                ("lat", "lon"),
                parameter_fields[
                    "development_objective"
                ].astype(np.float32),
            ),
            "development_observations": (
                ("lat", "lon"),
                parameter_fields["development_observations"],
            ),
            "fit_success": (
                ("lat", "lon"),
                parameter_fields["fit_success"],
            ),
        },
        coords={
            "daily_time": source_dataset["daily_time"],
            "composite_time": source_dataset["composite_time"],
            "composite_start": source_dataset["composite_start"],
            "composite_end": source_dataset["composite_end"],
            "lat": source_dataset["lat"],
            "lon": source_dataset["lon"],
        },
        attrs={
            "title": (
                "Selected deterministic Chlorophyll-a anomaly ODE "
                "for the Phuket-Similan corridor"
            ),
            "selected_model": selected_model,
            "selected_model_description": (
                MODEL_DESCRIPTIONS[selected_model]
            ),
            "selection_rule": MODEL_SELECTION_RULE,
            "one_standard_error_threshold": selection_threshold,
            "development_period": "2003-01-01 to 2020-12-31",
            "independent_validation_period": (
                "2021-01-01 to 2025-12-31"
            ),
            "validation_data_used_for_fitting": "No",
            "daily_update": (
                "Exact analytical update under piecewise-constant "
                "daily forcing"
            ),
            "observation_alignment": (
                "Daily predicted log anomalies averaged over exact "
                "MODIS composite start and end dates"
            ),
            "missing_observation_policy": (
                "Missing MODIS observations retained as missing and "
                "excluded from the objective"
            ),
            "objective": (
                "Coverage-weighted mean squared log-anomaly error"
            ),
            "random_seed": RANDOM_SEED,
        },
    )

    output_dataset[
        "predicted_daily_log_chlorophyll_anomaly"
    ].attrs["units"] = "1"
    output_dataset[
        "predicted_composite_log_chlorophyll_anomaly"
    ].attrs["units"] = "1"
    output_dataset[
        "predicted_composite_chlor_a"
    ].attrs["units"] = "mg m-3"
    output_dataset["lambda_per_day"].attrs["units"] = "day-1"
    output_dataset[
        "recovery_half_life_days"
    ].attrs["units"] = "days"
    output_dataset["gamma"].attrs["units"] = (
        "day-1 (degrees_Celsius)^(-p)"
    )
    output_dataset["p"].attrs["units"] = "1"
    output_dataset["eta"].attrs["units"] = "day-1"

    return output_dataset


# ============================================================
# 9. FINAL VALIDATION
# ============================================================

def validate_outputs(
    output_dataset: xr.Dataset,
    selected_model: str,
    fold_table: pd.DataFrame,
    summary_table: pd.DataFrame,
    parameter_table: pd.DataFrame,
    performance_table: pd.DataFrame,
    failure_table: pd.DataFrame,
) -> dict:
    ecological_mask = np.asarray(
        output_dataset["ecological_analysis_mask"].values
    ).astype(bool)
    fit_success = np.asarray(
        output_dataset["fit_success"].values
    ).astype(bool)
    daily_prediction = np.asarray(
        output_dataset[
            "predicted_daily_log_chlorophyll_anomaly"
        ].values,
        dtype=float,
    )
    composite_prediction = np.asarray(
        output_dataset[
            "predicted_composite_log_chlorophyll_anomaly"
        ].values,
        dtype=float,
    )
    observed = np.asarray(
        output_dataset["observed_log_chlorophyll_anomaly"].values,
        dtype=float,
    )
    residual = np.asarray(
        output_dataset[
            "log_anomaly_residual_observed_minus_predicted"
        ].values,
        dtype=float,
    )

    fitted_cells = int((fit_success & ecological_mask).sum())

    checks = {
        "selected_model_is_valid": selected_model in MODEL_ORDER,
        "all_cv_folds_present": len(fold_table)
        == len(MODEL_ORDER) * len(CV_YEAR_BLOCKS),
        "one_summary_row_per_candidate": len(summary_table)
        == len(MODEL_ORDER),
        "one_selected_model": int(
            summary_table["selected_model"].sum()
        ) == 1,
        "all_ecological_cells_fitted": fitted_cells == 248,
        "parameter_rows_match_fitted_cells": (
            len(parameter_table) == fitted_cells
        ),
        "daily_predictions_finite_for_fitted_cells": bool(
            np.isfinite(daily_prediction[:, fit_success]).all()
        ),
        "composite_predictions_finite_for_fitted_cells": bool(
            np.isfinite(composite_prediction[:, fit_success]).all()
        ),
        "missing_observations_remain_missing_in_residuals": (
            np.array_equal(
                np.isfinite(residual),
                np.isfinite(observed) & np.isfinite(composite_prediction),
            )
        ),
        "validation_metrics_reported": bool(
            (
                performance_table["period"]
                == "Independent validation 2021-2025"
            ).any()
        ),
        "no_recorded_final_fit_failures": failure_table.empty,
    }

    return checks


# ============================================================
# 10. MAIN WORKFLOW
# ============================================================

def main() -> None:
    np.random.seed(RANDOM_SEED)

    ANALYSIS_FOLDER.mkdir(parents=True, exist_ok=True)
    TABLES_FOLDER.mkdir(parents=True, exist_ok=True)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Required Step 6C dataset not found: {INPUT_FILE}"
        )

    print("Loading Step 6C ODE-ready dataset...")
    with xr.open_dataset(INPUT_FILE) as source:
        dataset = source.load()

    validate_input_dataset(dataset)

    print("\nSTEP 7 INPUT VALIDATION — PASS")
    print("-" * 72)
    print("Daily records:", dataset.sizes["daily_time"])
    print("MODIS composites:", dataset.sizes["composite_time"])
    print(
        "Development composites:",
        int(dataset["development_period"].sum()),
    )
    print(
        "Independent-validation composites:",
        int(dataset["independent_validation_period"].sum()),
    )

    ecological_mask = np.asarray(
        dataset["ecological_analysis_mask"].values
    ).astype(bool)
    ecological_flat_indices = np.flatnonzero(
        ecological_mask.ravel()
    )

    latitude_grid, longitude_grid = np.meshgrid(
        np.asarray(dataset["lat"].values, dtype=float),
        np.asarray(dataset["lon"].values, dtype=float),
        indexing="ij",
    )
    cell_latitudes = latitude_grid.ravel()[
        ecological_flat_indices
    ]
    cell_longitudes = longitude_grid.ravel()[
        ecological_flat_indices
    ]

    daily_exposure = flatten_ecological_cells(
        np.asarray(
            dataset["daily_mhw_thermal_exposure"].values,
            dtype=float,
        ),
        ecological_flat_indices,
    )
    daily_wind = flatten_ecological_cells(
        np.asarray(
            dataset[
                "daily_standardized_wind_anomaly"
            ].values,
            dtype=float,
        ),
        ecological_flat_indices,
    )
    response = flatten_ecological_cells(
        np.asarray(
            dataset[
                "observed_log_chlorophyll_anomaly"
            ].values,
            dtype=float,
        ),
        ecological_flat_indices,
    )
    weight = flatten_ecological_cells(
        np.asarray(
            dataset["observation_weight"].values,
            dtype=float,
        ),
        ecological_flat_indices,
    )
    composite_mhw_days = flatten_ecological_cells(
        np.asarray(
            dataset["composite_mhw_days"].values,
            dtype=int,
        ),
        ecological_flat_indices,
    )

    start_index = np.asarray(
        dataset["daily_start_index"].values,
        dtype=int,
    )
    end_index = np.asarray(
        dataset["daily_end_index"].values,
        dtype=int,
    )
    development_flag = np.asarray(
        dataset["development_period"].values
    ).astype(bool)
    validation_flag = np.asarray(
        dataset["independent_validation_period"].values
    ).astype(bool)
    composite_time = pd.DatetimeIndex(
        dataset["composite_time"].values
    )
    composite_years = composite_time.year.to_numpy()

    (
        fold_table,
        summary_table,
        selected_model,
        selection_threshold,
    ) = run_blocked_cross_validation(
        daily_exposure=daily_exposure,
        daily_wind=daily_wind,
        response=response,
        weight=weight,
        composite_years=composite_years,
        development_flag=development_flag,
        start_index=start_index,
        end_index=end_index,
        cell_latitudes=cell_latitudes,
        cell_longitudes=cell_longitudes,
    )

    fold_table.to_csv(CV_FOLD_FILE, index=False)
    summary_table.to_csv(CV_SUMMARY_FILE, index=False)

    print("\nMODEL-SELECTION RESULT")
    print("-" * 72)
    print(
        summary_table[
            [
                "model",
                "mean_fold_rmse",
                "se_fold_rmse",
                "within_one_standard_error",
                "selected_model",
            ]
        ].to_string(index=False)
    )
    print(
        f"\nSelected model: {selected_model} — "
        f"{MODEL_DESCRIPTIONS[selected_model]}"
    )
    print(
        "One-standard-error threshold:",
        round(selection_threshold, 6),
    )

    (
        daily_prediction,
        composite_prediction,
        parameter_table,
        performance_table,
        failure_table,
    ) = refit_selected_model(
        selected_model=selected_model,
        daily_exposure=daily_exposure,
        daily_wind=daily_wind,
        response=response,
        weight=weight,
        composite_mhw_days=composite_mhw_days,
        development_flag=development_flag,
        validation_flag=validation_flag,
        start_index=start_index,
        end_index=end_index,
        cell_latitudes=cell_latitudes,
        cell_longitudes=cell_longitudes,
    )

    parameter_table.to_csv(PARAMETER_FILE, index=False)
    performance_table.to_csv(PERFORMANCE_FILE, index=False)
    failure_table.to_csv(FAILURE_FILE, index=False)

    if REQUIRE_ALL_FINAL_CELL_FITS and not failure_table.empty:
        failed_coordinates = "; ".join(
            f"({row.latitude:.3f}, {row.longitude:.3f})"
            for row in failure_table.head(10).itertuples(index=False)
        )
        raise ValueError(
            f"{len(failure_table)} final cell fits failed. "
            f"First failed coordinates: {failed_coordinates}. "
            f"Details saved to {FAILURE_FILE}."
        )

    output_dataset = build_output_dataset(
        source_dataset=dataset,
        selected_model=selected_model,
        selection_threshold=selection_threshold,
        daily_prediction_flat=daily_prediction,
        composite_prediction_flat=composite_prediction,
        parameter_table=parameter_table,
        ecological_flat_indices=ecological_flat_indices,
    )

    validation_checks = validate_outputs(
        output_dataset=output_dataset,
        selected_model=selected_model,
        fold_table=fold_table,
        summary_table=summary_table,
        parameter_table=parameter_table,
        performance_table=performance_table,
        failure_table=failure_table,
    )

    print("\nSTEP 7 VALIDATION")
    print("-" * 72)
    for check_name, passed in validation_checks.items():
        print(
            check_name,
            "—",
            "PASS" if bool(passed) else "FAIL",
        )

    failed_checks = [
        check_name
        for check_name, passed in validation_checks.items()
        if not bool(passed)
    ]

    if failed_checks:
        raise ValueError(
            "Step 7 validation failed for: "
            + ", ".join(failed_checks)
        )

    encoding = {}
    for variable in output_dataset.data_vars:
        if np.issubdtype(
            output_dataset[variable].dtype,
            np.floating,
        ):
            encoding[variable] = {
                "zlib": True,
                "complevel": 4,
                "shuffle": True,
            }

    output_dataset.to_netcdf(
        OUTPUT_FILE,
        encoding=encoding,
    )

    corridor_performance = performance_table.loc[
        performance_table["spatial_level"]
        == "Corridor pooled"
    ].copy()

    selection_record = {
        "selected_model": selected_model,
        "description": MODEL_DESCRIPTIONS[selected_model],
        "selection_rule": MODEL_SELECTION_RULE,
        "one_standard_error_threshold": selection_threshold,
        "development_period": "2003-01-01 to 2020-12-31",
        "independent_validation_period": (
            "2021-01-01 to 2025-12-31"
        ),
        "validation_used_during_selection_or_fitting": False,
        "cv_year_blocks": [
            [start_year, end_year]
            for start_year, end_year in CV_YEAR_BLOCKS
        ],
        "corridor_performance": corridor_performance.to_dict(
            orient="records"
        ),
        "output_file": str(OUTPUT_FILE),
    }

    with SELECTION_FILE.open("w", encoding="utf-8") as file:
        json.dump(selection_record, file, indent=2)

    print("\nSTEP 7 COMPLETED")
    print("-" * 72)
    print("Selected model:", selected_model)
    print("Prediction dataset:", OUTPUT_FILE)
    print("Cross-validation folds:", CV_FOLD_FILE)
    print("Cross-validation summary:", CV_SUMMARY_FILE)
    print("Cell parameters:", PARAMETER_FILE)
    print("Performance metrics:", PERFORMANCE_FILE)
    print("Selection record:", SELECTION_FILE)

    print("\nCORRIDOR PERFORMANCE")
    print("-" * 72)
    print(
        corridor_performance[
            [
                "period",
                "condition",
                "n_observations",
                "rmse",
                "mae",
                "bias",
                "correlation",
                "r_squared",
            ]
        ].to_string(index=False)
    )

    print(
        "\nSTEP 7 PASSED: model structure was selected using "
        "development-period blocked cross-validation, cell-specific "
        "parameters were fitted using 2003-2020 only, and 2021-2025 "
        "was evaluated independently."
    )


if __name__ == "__main__":
    main()
