from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# 1. FILE PATHS AND SETTINGS
# ============================================================

data_root = Path(
    "/content/drive/MyDrive/Phuket_Similan_Data"
)

analysis_folder = (
    data_root / "Analysis_Data"
)

harmonized_folder = (
    data_root / "Harmonized_Data"
)

tables_folder = (
    data_root
    / "Results"
    / "Tables"
)

analysis_folder.mkdir(
    parents=True,
    exist_ok=True
)

tables_folder.mkdir(
    parents=True,
    exist_ok=True
)

chlorophyll_file = (
    analysis_folder
    / "chlorophyll_seasonal_baseline_anomalies_2003_2025.nc"
)

mhw_daily_file = (
    analysis_folder
    / "mhw_daily_fields_1985_2025.nc"
)

wind_file = (
    harmonized_folder
    / "era5_wind_common_grid_2003_2025.nc"
)

output_file = (
    analysis_folder
    / "ode_forcing_observations_2003_2025.nc"
)

summary_file = (
    tables_folder
    / "ODE_Forcing_Dataset_Annual_Summary.csv"
)

development_start = 2003
development_end = 2020

validation_start = 2021
validation_end = 2025

wind_harmonics = 2


# ============================================================
# 2. CONFIRM REQUIRED FILES
# ============================================================

required_files = [
    chlorophyll_file,
    mhw_daily_file,
    wind_file
]

for file in required_files:

    if not file.exists():
        raise FileNotFoundError(file)

print("Required input files found.")


# ============================================================
# 3. LOAD INPUT DATA
# ============================================================

with xr.open_dataset(
    chlorophyll_file
) as source:
    chl_ds = source.load()

with xr.open_dataset(
    mhw_daily_file
) as source:
    mhw_ds = source.load()

with xr.open_dataset(
    wind_file
) as source:
    wind_ds = source.load()

print("\nCell-level MHW variables:")
print(list(mhw_ds.data_vars))

print("\nWind variables:")
print(list(wind_ds.data_vars))


# ============================================================
# 4. EXACT MHW VARIABLE NAMES
# ============================================================

climatology_name = (
    "seasonal_climatology"
)

threshold_name = (
    "threshold_90"
)

intensity_name = (
    "intensity_climatology"
)

threshold_exceedance_name = (
    "threshold_exceedance"
)

threshold_exceedance_mask_name = (
    "threshold_exceedance_mask"
)

cell_event_mask_name = (
    "mhw_event_mask"
)

cell_event_id_name = (
    "mhw_event_id"
)

cell_category_name = (
    "mhw_category"
)

required_mhw_variables = [
    climatology_name,
    threshold_name,
    intensity_name,
    threshold_exceedance_name,
    threshold_exceedance_mask_name,
    cell_event_mask_name,
    cell_event_id_name,
    cell_category_name,
    "common_ocean_mask"
]

missing_mhw_variables = [
    variable
    for variable in required_mhw_variables
    if variable not in mhw_ds.data_vars
]

if missing_mhw_variables:

    raise KeyError(
        "Required MHW variables are missing: "
        + ", ".join(
            missing_mhw_variables
        )
    )

print("\nMHW variables selected")
print("-" * 70)
print(
    "Seasonal climatology:",
    climatology_name
)
print(
    "90th-percentile threshold:",
    threshold_name
)
print(
    "Intensity above climatology:",
    intensity_name
)
print(
    "Threshold exceedance:",
    threshold_exceedance_name
)
print(
    "Cell MHW event mask:",
    cell_event_mask_name
)
print(
    "Cell MHW event identifier:",
    cell_event_id_name
)
print(
    "Cell MHW category:",
    cell_category_name
)


# ============================================================
# 5. EXTRACT COMMON SPATIAL INFORMATION
# ============================================================

lat = np.asarray(
    chl_ds["lat"].values
)

lon = np.asarray(
    chl_ds["lon"].values
)

common_mask = np.asarray(
    chl_ds[
        "common_ocean_mask"
    ].values
).astype(bool)

ecological_mask = np.asarray(
    chl_ds[
        "ecological_analysis_mask"
    ].values
).astype(bool)

excluded_mask = np.asarray(
    chl_ds[
        "data_insufficient_mask"
    ].values
).astype(bool)

ocean_area = np.asarray(
    chl_ds[
        "ocean_area"
    ].values,
    dtype=float
)

if int(common_mask.sum()) != 251:

    raise ValueError(
        "Expected 251 geographic ocean cells."
    )

if int(ecological_mask.sum()) != 248:

    raise ValueError(
        "Expected 248 ecological cells."
    )

if int(excluded_mask.sum()) != 3:

    raise ValueError(
        "Expected three excluded cells."
    )

if not np.array_equal(
    (
        ecological_mask
        |
        excluded_mask
    ),
    common_mask
):

    raise ValueError(
        "Ecological and excluded masks do not "
        "reconstruct the common ocean mask."
    )


# ============================================================
# 6. EXTRACT DAILY MHW FIELDS FOR 2003–2025
# ============================================================

if "time" not in mhw_ds.coords:

    raise KeyError(
        "The MHW dataset has no time coordinate."
    )

mhw_selected = mhw_ds.sel(
    time=slice(
        "2003-01-01",
        "2025-12-31"
    )
)

daily_time = pd.DatetimeIndex(
    mhw_selected[
        "time"
    ].values
)

expected_daily_time = pd.date_range(
    "2003-01-01",
    "2025-12-31",
    freq="D"
)

if not daily_time.equals(
    expected_daily_time
):

    raise ValueError(
        "The daily MHW record is not continuous "
        "from 2003 through 2025."
    )

sst_climatology = np.asarray(
    mhw_selected[
        climatology_name
    ].values,
    dtype=float
)

sst_threshold = np.asarray(
    mhw_selected[
        threshold_name
    ].values,
    dtype=float
)

intensity_climatology = np.asarray(
    mhw_selected[
        intensity_name
    ].values,
    dtype=float
)

stored_threshold_exceedance = (
    np.asarray(
        mhw_selected[
            threshold_exceedance_name
        ].values,
        dtype=float
    )
)

stored_threshold_exceedance_mask = (
    np.asarray(
        mhw_selected[
            threshold_exceedance_mask_name
        ].values
    ).astype(bool)
)

cell_mhw_mask = np.asarray(
    mhw_selected[
        cell_event_mask_name
    ].values
).astype(bool)

cell_mhw_event_id = np.asarray(
    mhw_selected[
        cell_event_id_name
    ].values
).astype(np.int32)

cell_mhw_category = np.asarray(
    mhw_selected[
        cell_category_name
    ].values
).astype(np.int8)

mhw_common_mask = np.asarray(
    mhw_selected[
        "common_ocean_mask"
    ].values
).astype(bool)


# ============================================================
# 7. RECONSTRUCT DAILY SST AND THRESHOLD DEPARTURES
# ============================================================

# The MHW file stores intensity relative to the seasonal
# climatology, so daily SST can be reconstructed exactly as:
#
# SST = seasonal_climatology + intensity_climatology
sst = (
    sst_climatology
    +
    intensity_climatology
)

# The stored threshold_exceedance field is signed:
#
# signed_threshold_departure = SST - threshold_90
#
# It is negative when SST is below the threshold and positive
# when SST exceeds the threshold.
signed_threshold_departure = (
    sst
    -
    sst_threshold
)

# The ecological ODE requires a nonnegative thermal forcing:
#
# E(t) = max(0, SST - threshold_90)
positive_threshold_exposure = (
    np.maximum(
        signed_threshold_departure,
        0.0
    )
)

reconstructed_exceedance_mask = (
    signed_threshold_departure > 0
)

# Validate the signed field against the stored field.
signed_departure_difference = np.nanmax(
    np.abs(
        signed_threshold_departure[
            :,
            mhw_common_mask
        ]
        -
        stored_threshold_exceedance[
            :,
            mhw_common_mask
        ]
    )
)

# Independently validate the positive-only exposure.
positive_exposure_difference = np.nanmax(
    np.abs(
        positive_threshold_exposure[
            :,
            mhw_common_mask
        ]
        -
        np.maximum(
            stored_threshold_exceedance[
                :,
                mhw_common_mask
            ],
            0.0
        )
    )
)

mask_disagreement = int(
    (
        reconstructed_exceedance_mask[
            :,
            mhw_common_mask
        ]
        !=
        stored_threshold_exceedance_mask[
            :,
            mhw_common_mask
        ]
    ).sum()
)

print("\nSST AND THERMAL-EXPOSURE VALIDATION")
print("-" * 70)
print(
    "Reconstructed SST range:",
    round(
        float(
            np.nanmin(
                sst[
                    :,
                    mhw_common_mask
                ]
            )
        ),
        4
    ),
    "to",
    round(
        float(
            np.nanmax(
                sst[
                    :,
                    mhw_common_mask
                ]
            )
        ),
        4
    ),
    "°C"
)
print(
    "Stored signed threshold-departure range:",
    round(
        float(
            np.nanmin(
                stored_threshold_exceedance[
                    :,
                    mhw_common_mask
                ]
            )
        ),
        4
    ),
    "to",
    round(
        float(
            np.nanmax(
                stored_threshold_exceedance[
                    :,
                    mhw_common_mask
                ]
            )
        ),
        4
    ),
    "°C"
)
print(
    "Positive-only thermal-exposure range:",
    round(
        float(
            np.nanmin(
                positive_threshold_exposure[
                    :,
                    mhw_common_mask
                ]
            )
        ),
        4
    ),
    "to",
    round(
        float(
            np.nanmax(
                positive_threshold_exposure[
                    :,
                    mhw_common_mask
                ]
            )
        ),
        4
    ),
    "°C"
)
print(
    "Maximum signed-departure difference:",
    signed_departure_difference
)
print(
    "Maximum positive-exposure difference:",
    positive_exposure_difference
)
print(
    "Threshold-exceedance mask disagreements:",
    mask_disagreement
)

if signed_departure_difference > 1e-5:

    raise ValueError(
        "Reconstructed signed threshold departure "
        "does not agree with the stored field."
    )

if positive_exposure_difference > 1e-5:

    raise ValueError(
        "Reconstructed positive thermal exposure "
        "does not agree with the positive part of "
        "the stored signed field."
    )

if mask_disagreement != 0:

    raise ValueError(
        "Reconstructed threshold-exceedance "
        "mask does not agree with the stored mask."
    )

print(
    "Daily SST and thermal-exposure "
    "reconstruction — PASS"
)


# ============================================================
# 8. DAILY THERMAL FORCING
# ============================================================

thermal_anomaly = (
    sst
    -
    sst_climatology
)

thermal_exceedance = (
    positive_threshold_exposure
)

# The event-qualified exposure is positive only
# during a validated cell-level MHW.
mhw_thermal_exposure = np.where(
    cell_mhw_mask,
    thermal_exceedance,
    0.0
)


# ============================================================
# 9. EXTRACT AND ALIGN DAILY ERA5 WIND
# ============================================================

wind_time_name = (
    "time"
    if "time" in wind_ds.coords
    else "daily_time"
)

wind_selected = wind_ds.sel(
    {
        wind_time_name: slice(
            "2003-01-01",
            "2025-12-31"
        )
    }
)

wind_time = pd.DatetimeIndex(
    wind_selected[
        wind_time_name
    ].values
)

if not wind_time.equals(
    daily_time
):

    raise ValueError(
        "The ERA5 and MHW daily time "
        "coordinates do not agree."
    )

required_wind_variables = [
    "u10",
    "v10",
    "wind_speed"
]

missing_wind_variables = [
    variable
    for variable in required_wind_variables
    if variable not in wind_selected.data_vars
]

if missing_wind_variables:

    raise KeyError(
        "Required wind variables are missing: "
        + ", ".join(
            missing_wind_variables
        )
    )

u10 = np.asarray(
    wind_selected[
        "u10"
    ].values,
    dtype=float
)

v10 = np.asarray(
    wind_selected[
        "v10"
    ].values,
    dtype=float
)

wind_speed = np.asarray(
    wind_selected[
        "wind_speed"
    ].values,
    dtype=float
)


# ============================================================
# 10. VALIDATE DAILY DIMENSIONS
# ============================================================

expected_daily_shape = (
    8401,
    15,
    19
)

daily_arrays = {
    "sst":
        sst,

    "sst_climatology":
        sst_climatology,

    "sst_threshold":
        sst_threshold,

    "thermal_anomaly":
        thermal_anomaly,

    "thermal_exceedance":
        thermal_exceedance,

    "mhw_thermal_exposure":
        mhw_thermal_exposure,

    "cell_mhw_mask":
        cell_mhw_mask,

    "cell_mhw_event_id":
        cell_mhw_event_id,

    "cell_mhw_category":
        cell_mhw_category,

    "u10":
        u10,

    "v10":
        v10,

    "wind_speed":
        wind_speed
}

for name, values in daily_arrays.items():

    if values.shape != expected_daily_shape:

        raise ValueError(
            f"{name} has shape {values.shape}; "
            f"expected {expected_daily_shape}."
        )


# ============================================================
# 11. APPLY THE ECOLOGICAL ANALYSIS MASK
# ============================================================

daily_float_arrays = [
    sst,
    sst_climatology,
    sst_threshold,
    thermal_anomaly,
    thermal_exceedance,
    mhw_thermal_exposure,
    u10,
    v10,
    wind_speed
]

for array in daily_float_arrays:

    array[
        :,
        ~ecological_mask
    ] = np.nan

cell_mhw_mask[
    :,
    ~ecological_mask
] = False

cell_mhw_event_id[
    :,
    ~ecological_mask
] = 0

cell_mhw_category[
    :,
    ~ecological_mask
] = 0


# ============================================================
# 12. FIT THE DAILY WIND SEASONAL BASELINE
# ============================================================

daily_years = (
    daily_time.year.to_numpy()
)

wind_development_mask = (
    (daily_years >= development_start)
    &
    (daily_years <= development_end)
)

daily_day_of_year = (
    daily_time.dayofyear.to_numpy(
        dtype=float
    )
)

days_in_year = np.where(
    daily_time.is_leap_year,
    366.0,
    365.0
)

daily_phase = (
    2.0
    * np.pi
    * (
        daily_day_of_year - 0.5
    )
    / days_in_year
)


def harmonic_design(
    phase,
    harmonics
):

    columns = [
        np.ones(
            len(phase),
            dtype=float
        )
    ]

    for harmonic in range(
        1,
        harmonics + 1
    ):

        columns.append(
            np.sin(
                harmonic
                * phase
            )
        )

        columns.append(
            np.cos(
                harmonic
                * phase
            )
        )

    return np.column_stack(
        columns
    )


wind_design = harmonic_design(
    daily_phase,
    wind_harmonics
)

wind_baseline = np.full(
    wind_speed.shape,
    np.nan,
    dtype=float
)

wind_anomaly = np.full(
    wind_speed.shape,
    np.nan,
    dtype=float
)

standardized_wind_anomaly = np.full(
    wind_speed.shape,
    np.nan,
    dtype=float
)

wind_residual_sd = np.full(
    (
        len(lat),
        len(lon)
    ),
    np.nan,
    dtype=float
)

ecological_indices = np.argwhere(
    ecological_mask
)

print("\nFITTING WIND SEASONAL BASELINES")
print("-" * 70)

for cell_number, (
    lat_index,
    lon_index
) in enumerate(
    ecological_indices,
    start=1
):

    response = wind_speed[
        :,
        lat_index,
        lon_index
    ]

    valid_training = (
        wind_development_mask
        &
        np.isfinite(
            response
        )
    )

    X = wind_design[
        valid_training
    ]

    y = response[
        valid_training
    ]

    coefficients, _, rank, _ = (
        np.linalg.lstsq(
            X,
            y,
            rcond=None
        )
    )

    if rank < X.shape[1]:

        raise ValueError(
            "Wind seasonal model was rank "
            f"deficient at {lat_index}, "
            f"{lon_index}."
        )

    fitted_baseline = (
        wind_design
        @ coefficients
    )

    residuals = (
        y
        -
        fitted_baseline[
            valid_training
        ]
    )

    degrees_freedom = (
        len(y)
        - X.shape[1]
    )

    residual_sd = np.sqrt(
        np.sum(
            residuals**2
        )
        /
        degrees_freedom
    )

    if (
        not np.isfinite(
            residual_sd
        )
        or
        residual_sd <= 0
    ):

        raise ValueError(
            "Invalid wind residual standard "
            f"deviation at {lat_index}, "
            f"{lon_index}."
        )

    wind_baseline[
        :,
        lat_index,
        lon_index
    ] = fitted_baseline

    wind_anomaly[
        :,
        lat_index,
        lon_index
    ] = (
        response
        -
        fitted_baseline
    )

    standardized_wind_anomaly[
        :,
        lat_index,
        lon_index
    ] = (
        response
        -
        fitted_baseline
    ) / residual_sd

    wind_residual_sd[
        lat_index,
        lon_index
    ] = residual_sd

    if (
        cell_number % 50 == 0
        or
        cell_number
        == len(ecological_indices)
    ):

        print(
            f"Processed cells: "
            f"{cell_number}/"
            f"{len(ecological_indices)}"
        )


# ============================================================
# 13. EXTRACT MODIS COMPOSITE OBSERVATIONS
# ============================================================

composite_time = pd.DatetimeIndex(
    chl_ds["time"].values
)

composite_start = pd.DatetimeIndex(
    chl_ds[
        "composite_start"
    ].values
)

composite_end = pd.DatetimeIndex(
    chl_ds[
        "composite_end"
    ].values
)

observed_chl = np.asarray(
    chl_ds[
        "chlor_a_observed"
    ].values,
    dtype=float
)

baseline_chl = np.asarray(
    chl_ds[
        "seasonal_baseline_chlor_a"
    ].values,
    dtype=float
)

log_chl_anomaly = np.asarray(
    chl_ds[
        "log_chlorophyll_anomaly"
    ].values,
    dtype=float
)

valid_overlap_fraction = np.asarray(
    chl_ds[
        "valid_overlap_fraction"
    ].values,
    dtype=float
)

observation_quality_mask = np.asarray(
    chl_ds[
        "observation_quality_mask"
    ].values
).astype(bool)

corridor_observed_area_fraction = (
    np.asarray(
        chl_ds[
            "corridor_observed_area_fraction"
        ].values,
        dtype=float
    )
)

n_composites = len(
    composite_time
)

if n_composites != 1058:

    raise ValueError(
        "Expected 1058 MODIS composites."
    )


# ============================================================
# 14. ALLOCATE COMPOSITE ARRAYS
# ============================================================

composite_shape = (
    n_composites,
    len(lat),
    len(lon)
)


def empty_composite_array():

    return np.full(
        composite_shape,
        np.nan,
        dtype=float
    )


mean_sst = empty_composite_array()

maximum_sst = empty_composite_array()

mean_sst_anomaly = empty_composite_array()

mean_threshold_exceedance = (
    empty_composite_array()
)

cumulative_threshold_exceedance = (
    empty_composite_array()
)

mean_mhw_exposure = (
    empty_composite_array()
)

cumulative_mhw_exposure = (
    empty_composite_array()
)

mhw_day_fraction = (
    empty_composite_array()
)

mean_wind_speed = (
    empty_composite_array()
)

mean_wind_anomaly = (
    empty_composite_array()
)

mean_standardized_wind_anomaly = (
    empty_composite_array()
)

mean_u10 = (
    empty_composite_array()
)

mean_v10 = (
    empty_composite_array()
)

mhw_days = np.zeros(
    composite_shape,
    dtype=np.int8
)

maximum_mhw_category = np.zeros(
    composite_shape,
    dtype=np.int8
)

composite_day_count = np.zeros(
    n_composites,
    dtype=np.int8
)

daily_start_index = np.zeros(
    n_composites,
    dtype=np.int16
)

daily_end_index = np.zeros(
    n_composites,
    dtype=np.int16
)


# ============================================================
# 15. AGGREGATE DAILY FORCING TO EACH COMPOSITE
# ============================================================

print("\nAGGREGATING DAILY FORCING")
print("-" * 70)

for composite_index in range(
    n_composites
):

    start_date = (
        composite_start[
            composite_index
        ].normalize()
    )

    end_date = (
        composite_end[
            composite_index
        ].normalize()
    )

    selected_daily = (
        (daily_time >= start_date)
        &
        (daily_time <= end_date)
    )

    daily_indices = np.where(
        selected_daily
    )[0]

    if len(daily_indices) == 0:

        raise ValueError(
            "No daily forcing was found for "
            f"composite {composite_index}."
        )

    start_index = int(
        daily_indices[0]
    )

    end_index = int(
        daily_indices[-1]
    )

    day_count = int(
        len(daily_indices)
    )

    daily_start_index[
        composite_index
    ] = start_index

    daily_end_index[
        composite_index
    ] = end_index

    composite_day_count[
        composite_index
    ] = day_count

    mean_sst[
        composite_index
    ] = np.nanmean(
        sst[
            selected_daily
        ],
        axis=0
    )

    maximum_sst[
        composite_index
    ] = np.nanmax(
        sst[
            selected_daily
        ],
        axis=0
    )

    mean_sst_anomaly[
        composite_index
    ] = np.nanmean(
        thermal_anomaly[
            selected_daily
        ],
        axis=0
    )

    mean_threshold_exceedance[
        composite_index
    ] = np.nanmean(
        thermal_exceedance[
            selected_daily
        ],
        axis=0
    )

    cumulative_threshold_exceedance[
        composite_index
    ] = np.nansum(
        thermal_exceedance[
            selected_daily
        ],
        axis=0
    )

    mean_mhw_exposure[
        composite_index
    ] = np.nanmean(
        mhw_thermal_exposure[
            selected_daily
        ],
        axis=0
    )

    cumulative_mhw_exposure[
        composite_index
    ] = np.nansum(
        mhw_thermal_exposure[
            selected_daily
        ],
        axis=0
    )

    mhw_day_values = np.sum(
        cell_mhw_mask[
            selected_daily
        ],
        axis=0
    )

    mhw_days[
        composite_index
    ] = mhw_day_values.astype(
        np.int8
    )

    mhw_day_fraction[
        composite_index
    ] = (
        mhw_day_values
        / day_count
    )

    maximum_mhw_category[
        composite_index
    ] = np.max(
        cell_mhw_category[
            selected_daily
        ],
        axis=0
    ).astype(
        np.int8
    )

    mean_wind_speed[
        composite_index
    ] = np.nanmean(
        wind_speed[
            selected_daily
        ],
        axis=0
    )

    mean_wind_anomaly[
        composite_index
    ] = np.nanmean(
        wind_anomaly[
            selected_daily
        ],
        axis=0
    )

    mean_standardized_wind_anomaly[
        composite_index
    ] = np.nanmean(
        standardized_wind_anomaly[
            selected_daily
        ],
        axis=0
    )

    mean_u10[
        composite_index
    ] = np.nanmean(
        u10[
            selected_daily
        ],
        axis=0
    )

    mean_v10[
        composite_index
    ] = np.nanmean(
        v10[
            selected_daily
        ],
        axis=0
    )

    if (
        (composite_index + 1)
        % 100
        == 0
        or
        composite_index + 1
        == n_composites
    ):

        print(
            f"Processed composites: "
            f"{composite_index + 1}/"
            f"{n_composites}"
        )


# ============================================================
# 16. APPLY ECOLOGICAL MASK TO COMPOSITE FIELDS
# ============================================================

composite_float_arrays = [
    mean_sst,
    maximum_sst,
    mean_sst_anomaly,
    mean_threshold_exceedance,
    cumulative_threshold_exceedance,
    mean_mhw_exposure,
    cumulative_mhw_exposure,
    mhw_day_fraction,
    mean_wind_speed,
    mean_wind_anomaly,
    mean_standardized_wind_anomaly,
    mean_u10,
    mean_v10
]

for array in composite_float_arrays:

    array[
        :,
        ~ecological_mask
    ] = np.nan

mhw_days[
    :,
    ~ecological_mask
] = 0

maximum_mhw_category[
    :,
    ~ecological_mask
] = 0


# ============================================================
# 17. CREATE LAGGED COMPOSITE FORCING
# ============================================================

def lag_array(
    values,
    number_lags
):

    lagged = np.full_like(
        values,
        np.nan,
        dtype=float
    )

    lagged[
        number_lags:
    ] = values[
        :-number_lags
    ]

    return lagged


lag1_cumulative_mhw_exposure = (
    lag_array(
        cumulative_mhw_exposure,
        1
    )
)

lag2_cumulative_mhw_exposure = (
    lag_array(
        cumulative_mhw_exposure,
        2
    )
)

lag1_standardized_wind_anomaly = (
    lag_array(
        mean_standardized_wind_anomaly,
        1
    )
)

lag2_standardized_wind_anomaly = (
    lag_array(
        mean_standardized_wind_anomaly,
        2
    )
)


# ============================================================
# 18. OBSERVATION WEIGHTS AND PERIOD FLAGS
# ============================================================

observation_weight = np.where(
    np.isfinite(
        log_chl_anomaly
    )
    &
    observation_quality_mask
    &
    ecological_mask[
        None,
        :,
        :
    ],
    valid_overlap_fraction,
    0.0
)

composite_years = (
    composite_time.year.to_numpy()
)

development_flag = (
    (composite_years >= development_start)
    &
    (composite_years <= development_end)
)

validation_flag = (
    (composite_years >= validation_start)
    &
    (composite_years <= validation_end)
)


# ============================================================
# 19. CREATE OUTPUT DATASET
# ============================================================

output_ds = xr.Dataset(
    data_vars={
        # Daily thermal forcing
        "daily_sst": (
            (
                "daily_time",
                "lat",
                "lon"
            ),
            sst.astype(
                np.float32
            )
        ),

        "daily_sst_climatology": (
            (
                "daily_time",
                "lat",
                "lon"
            ),
            sst_climatology.astype(
                np.float32
            )
        ),

        "daily_sst_threshold_90": (
            (
                "daily_time",
                "lat",
                "lon"
            ),
            sst_threshold.astype(
                np.float32
            )
        ),

        "daily_sst_anomaly": (
            (
                "daily_time",
                "lat",
                "lon"
            ),
            thermal_anomaly.astype(
                np.float32
            )
        ),

        "daily_threshold_exceedance": (
            (
                "daily_time",
                "lat",
                "lon"
            ),
            thermal_exceedance.astype(
                np.float32
            )
        ),

        "daily_mhw_thermal_exposure": (
            (
                "daily_time",
                "lat",
                "lon"
            ),
            mhw_thermal_exposure.astype(
                np.float32
            )
        ),

        "daily_cell_mhw_mask": (
            (
                "daily_time",
                "lat",
                "lon"
            ),
            cell_mhw_mask.astype(
                np.uint8
            )
        ),

        "daily_cell_mhw_event_id": (
            (
                "daily_time",
                "lat",
                "lon"
            ),
            cell_mhw_event_id.astype(
                np.int32
            )
        ),

        "daily_cell_mhw_category": (
            (
                "daily_time",
                "lat",
                "lon"
            ),
            cell_mhw_category.astype(
                np.int8
            )
        ),

        # Daily wind forcing
        "daily_u10": (
            (
                "daily_time",
                "lat",
                "lon"
            ),
            u10.astype(
                np.float32
            )
        ),

        "daily_v10": (
            (
                "daily_time",
                "lat",
                "lon"
            ),
            v10.astype(
                np.float32
            )
        ),

        "daily_wind_speed": (
            (
                "daily_time",
                "lat",
                "lon"
            ),
            wind_speed.astype(
                np.float32
            )
        ),

        "daily_wind_baseline": (
            (
                "daily_time",
                "lat",
                "lon"
            ),
            wind_baseline.astype(
                np.float32
            )
        ),

        "daily_wind_anomaly": (
            (
                "daily_time",
                "lat",
                "lon"
            ),
            wind_anomaly.astype(
                np.float32
            )
        ),

        "daily_standardized_wind_anomaly": (
            (
                "daily_time",
                "lat",
                "lon"
            ),
            standardized_wind_anomaly.astype(
                np.float32
            )
        ),

        # MODIS response
        "observed_chlor_a": (
            (
                "composite_time",
                "lat",
                "lon"
            ),
            observed_chl.astype(
                np.float32
            )
        ),

        "seasonal_baseline_chlor_a": (
            (
                "composite_time",
                "lat",
                "lon"
            ),
            baseline_chl.astype(
                np.float32
            )
        ),

        "observed_log_chlorophyll_anomaly": (
            (
                "composite_time",
                "lat",
                "lon"
            ),
            log_chl_anomaly.astype(
                np.float32
            )
        ),

        "observation_quality_mask": (
            (
                "composite_time",
                "lat",
                "lon"
            ),
            observation_quality_mask.astype(
                np.uint8
            )
        ),

        "observation_weight": (
            (
                "composite_time",
                "lat",
                "lon"
            ),
            observation_weight.astype(
                np.float32
            )
        ),

        # Composite thermal forcing
        "composite_mean_sst": (
            (
                "composite_time",
                "lat",
                "lon"
            ),
            mean_sst.astype(
                np.float32
            )
        ),

        "composite_maximum_sst": (
            (
                "composite_time",
                "lat",
                "lon"
            ),
            maximum_sst.astype(
                np.float32
            )
        ),

        "composite_mean_sst_anomaly": (
            (
                "composite_time",
                "lat",
                "lon"
            ),
            mean_sst_anomaly.astype(
                np.float32
            )
        ),

        "composite_mean_threshold_exceedance": (
            (
                "composite_time",
                "lat",
                "lon"
            ),
            mean_threshold_exceedance.astype(
                np.float32
            )
        ),

        "composite_cumulative_threshold_exceedance": (
            (
                "composite_time",
                "lat",
                "lon"
            ),
            cumulative_threshold_exceedance.astype(
                np.float32
            )
        ),

        "composite_mean_mhw_exposure": (
            (
                "composite_time",
                "lat",
                "lon"
            ),
            mean_mhw_exposure.astype(
                np.float32
            )
        ),

        "composite_cumulative_mhw_exposure": (
            (
                "composite_time",
                "lat",
                "lon"
            ),
            cumulative_mhw_exposure.astype(
                np.float32
            )
        ),

        "composite_mhw_days": (
            (
                "composite_time",
                "lat",
                "lon"
            ),
            mhw_days
        ),

        "composite_mhw_day_fraction": (
            (
                "composite_time",
                "lat",
                "lon"
            ),
            mhw_day_fraction.astype(
                np.float32
            )
        ),

        "composite_maximum_mhw_category": (
            (
                "composite_time",
                "lat",
                "lon"
            ),
            maximum_mhw_category
        ),

        # Composite wind forcing
        "composite_mean_wind_speed": (
            (
                "composite_time",
                "lat",
                "lon"
            ),
            mean_wind_speed.astype(
                np.float32
            )
        ),

        "composite_mean_wind_anomaly": (
            (
                "composite_time",
                "lat",
                "lon"
            ),
            mean_wind_anomaly.astype(
                np.float32
            )
        ),

        "composite_mean_standardized_wind_anomaly": (
            (
                "composite_time",
                "lat",
                "lon"
            ),
            mean_standardized_wind_anomaly.astype(
                np.float32
            )
        ),

        "composite_mean_u10": (
            (
                "composite_time",
                "lat",
                "lon"
            ),
            mean_u10.astype(
                np.float32
            )
        ),

        "composite_mean_v10": (
            (
                "composite_time",
                "lat",
                "lon"
            ),
            mean_v10.astype(
                np.float32
            )
        ),

        # Lagged forcing
        "lag1_cumulative_mhw_exposure": (
            (
                "composite_time",
                "lat",
                "lon"
            ),
            lag1_cumulative_mhw_exposure.astype(
                np.float32
            )
        ),

        "lag2_cumulative_mhw_exposure": (
            (
                "composite_time",
                "lat",
                "lon"
            ),
            lag2_cumulative_mhw_exposure.astype(
                np.float32
            )
        ),

        "lag1_standardized_wind_anomaly": (
            (
                "composite_time",
                "lat",
                "lon"
            ),
            lag1_standardized_wind_anomaly.astype(
                np.float32
            )
        ),

        "lag2_standardized_wind_anomaly": (
            (
                "composite_time",
                "lat",
                "lon"
            ),
            lag2_standardized_wind_anomaly.astype(
                np.float32
            )
        ),

        # Temporal mapping
        "composite_day_count": (
            "composite_time",
            composite_day_count
        ),

        "daily_start_index": (
            "composite_time",
            daily_start_index
        ),

        "daily_end_index": (
            "composite_time",
            daily_end_index
        ),

        "development_period": (
            "composite_time",
            development_flag.astype(
                np.uint8
            )
        ),

        "independent_validation_period": (
            "composite_time",
            validation_flag.astype(
                np.uint8
            )
        ),

        "corridor_observed_area_fraction": (
            "composite_time",
            corridor_observed_area_fraction.astype(
                np.float32
            )
        ),

        # Spatial information
        "ecological_analysis_mask": (
            (
                "lat",
                "lon"
            ),
            ecological_mask.astype(
                np.uint8
            )
        ),

        "data_insufficient_mask": (
            (
                "lat",
                "lon"
            ),
            excluded_mask.astype(
                np.uint8
            )
        ),

        "ocean_area": (
            (
                "lat",
                "lon"
            ),
            ocean_area.astype(
                np.float64
            )
        ),

        "wind_residual_sd": (
            (
                "lat",
                "lon"
            ),
            wind_residual_sd.astype(
                np.float32
            )
        )
    },

    coords={
        "daily_time":
            daily_time,

        "composite_time":
            composite_time,

        "composite_start": (
            "composite_time",
            composite_start
        ),

        "composite_end": (
            "composite_time",
            composite_end
        ),

        "lat":
            chl_ds["lat"],

        "lon":
            chl_ds["lon"]
    },

    attrs={
        "title":
            "ODE-ready phytoplankton response and "
            "environmental forcing dataset for the "
            "Phuket-Similan corridor",

        "daily_temporal_coverage":
            "2003-01-01 to 2025-12-31",

        "composite_temporal_coverage":
            "2003-01-01 to 2025-12-31",

        "daily_records":
            8401,

        "modis_composites":
            1058,

        "geographic_ocean_cells":
            251,

        "ecological_analysis_cells":
            248,

        "data_insufficient_cells":
            3,

        "development_period":
            "2003-01-01 to 2020-12-31",

        "independent_validation_period":
            "2021-01-01 to 2025-12-31",

        "sst_reconstruction":
            "SST = seasonal_climatology + "
            "intensity_climatology",

        "thermal_exceedance_definition":
            "max(SST - local seasonally varying "
            "90th-percentile threshold, 0)",

        "mhw_thermal_exposure_definition":
            "Threshold exceedance retained only during "
            "validated cell-level MHW event days",

        "wind_baseline_method":
            "Cell-specific two-harmonic seasonal "
            "regression fitted to 2003-2020 daily "
            "wind speed",

        "standardized_wind_anomaly_definition":
            "(observed wind speed - seasonal baseline) "
            "/ development residual standard deviation",

        "observation_weight_definition":
            "Valid MODIS source-overlap fraction; zero "
            "where the response is unavailable",

        "ode_observation_alignment":
            "Daily ODE predictions must be averaged "
            "over composite_start through composite_end "
            "before comparison with MODIS",

        "missing_data_policy":
            "No temporal or spatial interpolation of "
            "Chlorophyll-a observations",

        "spatial_domain":
            "8.00-8.75 N, 97.45-98.40 E"
    }
)


# ============================================================
# 20. VARIABLE UNITS
# ============================================================

variable_units = {
    "daily_sst":
        "degrees_Celsius",

    "daily_sst_climatology":
        "degrees_Celsius",

    "daily_sst_threshold_90":
        "degrees_Celsius",

    "daily_sst_anomaly":
        "degrees_Celsius",

    "daily_threshold_exceedance":
        "degrees_Celsius",

    "daily_mhw_thermal_exposure":
        "degrees_Celsius",

    "daily_u10":
        "m s-1",

    "daily_v10":
        "m s-1",

    "daily_wind_speed":
        "m s-1",

    "daily_wind_baseline":
        "m s-1",

    "daily_wind_anomaly":
        "m s-1",

    "daily_standardized_wind_anomaly":
        "1",

    "observed_chlor_a":
        "mg m-3",

    "seasonal_baseline_chlor_a":
        "mg m-3",

    "observed_log_chlorophyll_anomaly":
        "1",

    "observation_weight":
        "1",

    "composite_mean_sst":
        "degrees_Celsius",

    "composite_maximum_sst":
        "degrees_Celsius",

    "composite_mean_sst_anomaly":
        "degrees_Celsius",

    "composite_mean_threshold_exceedance":
        "degrees_Celsius",

    "composite_cumulative_threshold_exceedance":
        "degrees_Celsius days",

    "composite_mean_mhw_exposure":
        "degrees_Celsius",

    "composite_cumulative_mhw_exposure":
        "degrees_Celsius days",

    "composite_mhw_day_fraction":
        "1",

    "composite_mean_wind_speed":
        "m s-1",

    "composite_mean_wind_anomaly":
        "m s-1",

    "composite_mean_standardized_wind_anomaly":
        "1",

    "lag1_cumulative_mhw_exposure":
        "degrees_Celsius days",

    "lag2_cumulative_mhw_exposure":
        "degrees_Celsius days",

    "lag1_standardized_wind_anomaly":
        "1",

    "lag2_standardized_wind_anomaly":
        "1",

    "corridor_observed_area_fraction":
        "1",

    "ocean_area":
        "m2",

    "wind_residual_sd":
        "m s-1"
}

for variable, units in (
    variable_units.items()
):

    output_ds[
        variable
    ].attrs["units"] = units


# ============================================================
# 21. SAVE OUTPUT DATASET
# ============================================================

encoding = {}

for variable in output_ds.data_vars:

    if np.issubdtype(
        output_ds[
            variable
        ].dtype,
        np.floating
    ):

        encoding[
            variable
        ] = {
            "zlib": True,
            "complevel": 4,
            "shuffle": True
        }

output_ds.to_netcdf(
    output_file,
    encoding=encoding
)

print("\nSTEP 6C PROCESSING COMPLETED")
print("-" * 70)
print("Saved:", output_file)
print(
    "File size:",
    round(
        output_file.stat().st_size
        / (1024**2),
        2
    ),
    "MB"
)


# ============================================================
# 22. CREATE ANNUAL SUMMARY
# ============================================================

summary_rows = []

for year in range(
    2003,
    2026
):

    selected_composites = (
        composite_years == year
    )

    selected_days = (
        daily_years == year
    )

    available_responses = int(
        np.isfinite(
            log_chl_anomaly[
                selected_composites
            ][
                :,
                ecological_mask
            ]
        ).sum()
    )

    possible_responses = int(
        selected_composites.sum()
        * ecological_mask.sum()
    )

    summary_rows.append({
        "year":
            year,

        "analysis_period":
            (
                "Development"
                if year <= 2020
                else
                "Independent validation"
            ),

        "daily_records":
            int(
                selected_days.sum()
            ),

        "modis_composites":
            int(
                selected_composites.sum()
            ),

        "available_cell_composite_responses":
            available_responses,

        "possible_cell_composite_responses":
            possible_responses,

        "response_availability_pct":
            (
                100.0
                * available_responses
                / possible_responses
            ),

        "mean_corridor_observed_area_pct":
            (
                100.0
                * float(
                    np.mean(
                        corridor_observed_area_fraction[
                            selected_composites
                        ]
                    )
                )
            ),

        "mean_daily_sst_degC":
            float(
                np.nanmean(
                    sst[
                        selected_days
                    ][
                        :,
                        ecological_mask
                    ]
                )
            ),

        "mean_daily_wind_speed_m_s":
            float(
                np.nanmean(
                    wind_speed[
                        selected_days
                    ][
                        :,
                        ecological_mask
                    ]
                )
            ),

        "cell_mhw_days":
            int(
                cell_mhw_mask[
                    selected_days
                ][
                    :,
                    ecological_mask
                ].sum()
            ),

        "cumulative_cell_mhw_exposure_degC_days":
            float(
                np.nansum(
                    mhw_thermal_exposure[
                        selected_days
                    ][
                        :,
                        ecological_mask
                    ]
                )
            )
    })

annual_summary = pd.DataFrame(
    summary_rows
)

annual_summary.to_csv(
    summary_file,
    index=False
)

print("Annual summary:", summary_file)


# ============================================================
# 23. FINAL VALIDATION
# ============================================================

with xr.open_dataset(
    output_file
) as validation_ds:

    saved_ecological_mask = np.asarray(
        validation_ds[
            "ecological_analysis_mask"
        ].values
    ).astype(bool)

    saved_response = np.asarray(
        validation_ds[
            "observed_log_chlorophyll_anomaly"
        ].values
    )

    saved_weight = np.asarray(
        validation_ds[
            "observation_weight"
        ].values
    )

    saved_daily_sst = np.asarray(
        validation_ds[
            "daily_sst"
        ].values
    )

    saved_daily_wind = np.asarray(
        validation_ds[
            "daily_wind_speed"
        ].values
    )

    saved_daily_exposure = np.asarray(
        validation_ds[
            "daily_mhw_thermal_exposure"
        ].values
    )

    saved_composite_exposure = np.asarray(
        validation_ds[
            "composite_cumulative_mhw_exposure"
        ].values
    )

    saved_lag1_exposure = np.asarray(
        validation_ds[
            "lag1_cumulative_mhw_exposure"
        ].values
    )

    saved_lag2_exposure = np.asarray(
        validation_ds[
            "lag2_cumulative_mhw_exposure"
        ].values
    )

    saved_day_count = np.asarray(
        validation_ds[
            "composite_day_count"
        ].values
    )

    saved_start_index = np.asarray(
        validation_ds[
            "daily_start_index"
        ].values
    )

    saved_end_index = np.asarray(
        validation_ds[
            "daily_end_index"
        ].values
    )

    validation_checks = {
        "8401_daily_records":
            validation_ds.sizes[
                "daily_time"
            ] == 8401,

        "1058_composites":
            validation_ds.sizes[
                "composite_time"
            ] == 1058,

        "target_grid":
            (
                validation_ds.sizes[
                    "lat"
                ] == 15
                and
                validation_ds.sizes[
                    "lon"
                ] == 19
            ),

        "248_ecological_cells":
            int(
                saved_ecological_mask.sum()
            ) == 248,

        "continuous_daily_time":
            pd.DatetimeIndex(
                validation_ds[
                    "daily_time"
                ].values
            ).equals(
                expected_daily_time
            ),

        "composite_days_between_five_and_eight":
            bool(
                (
                    saved_day_count >= 5
                ).all()
                and
                (
                    saved_day_count <= 8
                ).all()
            ),

        "composites_cover_all_daily_records":
            int(
                saved_day_count.sum()
            ) == 8401,

        "first_composite_starts_at_zero":
            int(
                saved_start_index[0]
            ) == 0,

        "last_composite_ends_at_final_day":
            int(
                saved_end_index[-1]
            ) == 8400,

        "consecutive_composite_intervals":
            bool(
                (
                    saved_start_index[
                        1:
                    ]
                    ==
                    saved_end_index[
                        :-1
                    ]
                    + 1
                ).all()
            ),

        "response_weight_agreement":
            np.array_equal(
                np.isfinite(
                    saved_response
                ),
                saved_weight > 0
            ),

        "weights_between_zero_and_one":
            bool(
                (
                    saved_weight >= 0
                ).all()
                and
                (
                    saved_weight <= 1
                ).all()
            ),

        "daily_sst_complete":
            bool(
                np.isfinite(
                    saved_daily_sst[
                        :,
                        saved_ecological_mask
                    ]
                ).all()
            ),

        "daily_wind_complete":
            bool(
                np.isfinite(
                    saved_daily_wind[
                        :,
                        saved_ecological_mask
                    ]
                ).all()
            ),

        "event_exposure_nonnegative":
            bool(
                (
                    saved_daily_exposure[
                        :,
                        saved_ecological_mask
                    ]
                    >= 0
                ).all()
            ),

        "lag1_relationship":
            bool(
                np.allclose(
                    saved_lag1_exposure[
                        1:,
                        saved_ecological_mask
                    ],
                    saved_composite_exposure[
                        :-1,
                        saved_ecological_mask
                    ],
                    equal_nan=True,
                    atol=1e-6
                )
            ),

        "lag2_relationship":
            bool(
                np.allclose(
                    saved_lag2_exposure[
                        2:,
                        saved_ecological_mask
                    ],
                    saved_composite_exposure[
                        :-2,
                        saved_ecological_mask
                    ],
                    equal_nan=True,
                    atol=1e-6
                )
            ),

        "development_composites":
            int(
                validation_ds[
                    "development_period"
                ].sum()
            ) == 828,

        "validation_composites":
            int(
                validation_ds[
                    "independent_validation_period"
                ].sum()
            ) == 230,

        "annual_summary_rows":
            len(
                pd.read_csv(
                    summary_file
                )
            ) == 23
    }

    maximum_aggregation_difference = 0.0

    for composite_index in range(
        1058
    ):

        start_index = int(
            saved_start_index[
                composite_index
            ]
        )

        end_index = int(
            saved_end_index[
                composite_index
            ]
        )

        reconstructed_exposure = np.nansum(
            saved_daily_exposure[
                start_index:
                end_index + 1
            ],
            axis=0
        )

        difference = np.nanmax(
            np.abs(
                reconstructed_exposure[
                    saved_ecological_mask
                ]
                -
                saved_composite_exposure[
                    composite_index
                ][
                    saved_ecological_mask
                ]
            )
        )

        maximum_aggregation_difference = max(
            maximum_aggregation_difference,
            float(
                difference
            )
        )

    validation_checks[
        "composite_exposure_reconstruction"
    ] = (
        maximum_aggregation_difference
        < 1e-5
    )

    print("\nSTEP 6C VALIDATION")
    print("-" * 70)

    for name, passed in (
        validation_checks.items()
    ):

        print(
            name,
            "—",
            "PASS"
            if bool(passed)
            else "FAIL"
        )

    available_response_count = int(
        np.isfinite(
            saved_response[
                :,
                saved_ecological_mask
            ]
        ).sum()
    )

    possible_response_count = int(
        1058
        * saved_ecological_mask.sum()
    )

    print("\nODE-ready dataset diagnostics")
    print(
        "Development composites:",
        int(
            validation_ds[
                "development_period"
            ].sum()
        )
    )
    print(
        "Independent-validation composites:",
        int(
            validation_ds[
                "independent_validation_period"
            ].sum()
        )
    )
    print(
        "Available cell-composite responses:",
        available_response_count
    )
    print(
        "Possible cell-composite responses:",
        possible_response_count
    )
    print(
        "Response availability:",
        round(
            100.0
            * available_response_count
            / possible_response_count,
            2
        ),
        "%"
    )
    print(
        "Daily MHW exposure range:",
        round(
            float(
                np.nanmin(
                    saved_daily_exposure[
                        :,
                        saved_ecological_mask
                    ]
                )
            ),
            4
        ),
        "to",
        round(
            float(
                np.nanmax(
                    saved_daily_exposure[
                        :,
                        saved_ecological_mask
                    ]
                )
            ),
            4
        ),
        "°C"
    )
    print(
        "Composite cumulative MHW exposure range:",
        round(
            float(
                np.nanmin(
                    saved_composite_exposure[
                        :,
                        saved_ecological_mask
                    ]
                )
            ),
            4
        ),
        "to",
        round(
            float(
                np.nanmax(
                    saved_composite_exposure[
                        :,
                        saved_ecological_mask
                    ]
                )
            ),
            4
        ),
        "°C days"
    )
    print(
        "Maximum aggregation difference:",
        maximum_aggregation_difference
    )

    if not all(
        bool(value)
        for value
        in validation_checks.values()
    ):

        raise ValueError(
            "Step 6C validation failed."
        )

print(
    "\nSTEP 6C PASSED: daily forcing, MODIS "
    "observations, composite exposure and lagged "
    "predictors are aligned and ready for "
    "deterministic ODE fitting."
)
