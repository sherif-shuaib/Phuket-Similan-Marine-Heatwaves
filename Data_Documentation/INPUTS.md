# Data inputs

Original archive expected at `MyDrive/Phuket_Similan_Data/`. It is not included in full in this package.

| Source | Coverage / role | Access |
|---|---|---|
| NOAA Coral Reef Watch CoralTemp v3.1 | Daily SST, 1985–2025 | https://coralreefwatch.noaa.gov/ ; regional downloader in Scripts/Original |
| NASA MODIS-Aqua ocean colour | Chlorophyll-a, 2003–2025 | https://oceancolor.gsfc.nasa.gov/ ; acquisition cells in original notebook |
| Copernicus ERA5 | Wind, 2003–2025 | https://cds.climate.copernicus.eu/ ; acquisition cells in original notebook |
| GEBCO | Bathymetry; regional 2026 grid referenced in notebook | https://www.gebco.net/ ; regional file supplied interactively |

Key original derived inputs referenced by standalone revision scripts:

- `Analysis_Data/corridor_chlorophyll_response_series_2003_2025.nc`
- `Analysis_Data/ode_forcing_observations_2003_2025.nc`
- `Harmonized_Data/phuket_similan_common_grid.nc`
- `Results/Tables/Table_5_Event_Specific_Phytoplankton_Resilience_Indicators.csv`
- `Results/Tables/Table_5_Coverage_Threshold_Sensitivity.csv`
- `Results/Tables/Step_8B_Event_Level_Analysis_Dataset.csv`
- `Results/Tables/Table_6_Resilience_Indicator_Associations.csv`
- `Results/Tables/Table_7_Incomplete_Recovery_Logistic_Models.csv`

Other original notebook cells require additional archived files (including baseline, MHW, wind, ODE and checksum records). This is a minimum list for standalone revision scripts, not an exhaustive notebook manifest. Revision validation JSON records contain input hashes that can be compared with the original archive. Confirm data versions and redistribution permissions before publishing.
