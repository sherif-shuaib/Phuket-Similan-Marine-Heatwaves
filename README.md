# Phuket–Similan marine heatwaves

Research code and archived revision outputs for **Satellite-derived indicators of chlorophyll-a response and recovery during marine heatwaves in the Phuket–Similan corridor, Andaman Sea** (Journal of Hazardous Materials Advances; manuscript HAZADV-D-26-02847R1).

**Preparation status:** staging package, not yet approved for public release. The scientific analyses have not been rerun during repository preparation. The original input archive is not included in full; both historical ODE scripts are now included. Dependency versions, redistribution permissions and correspondence with the accepted manuscript require final verification.

## Contents

- `Notebooks/Original_Analysis.ipynb`: historical acquisition, preprocessing, thermal event detection, baseline and ecological analyses.
- `Scripts/Original/`: original standalone scripts. Step 8B–8E preserve the initial statistical workflow, not the final dependence-aware inference.
- `Notebooks/Revision_Analysis.ipynb` and `Scripts/Revision/`: peer-review revisions, including recovery observation adequacy, alternative baselines, model diagnostics, dependence-aware statistics and depth-zone comparisons.
- `Revision_Archive/`: saved revision tables, figures, derived datasets and validation records. These are historical outputs, not newly generated results.
- `Data_Documentation/`: input requirements and execution guidance.

## Environment and execution

The notebooks were developed in Google Colab. Install the inferred dependencies with `pip install -r requirements.txt` in an appropriate Python environment; exact historical package versions have not yet been established. Colab-specific APIs require Colab or manual adaptation. Use secure interactive NASA Earthdata and Copernicus CDS authentication; never commit credentials.

Follow [execution guidance](Data_Documentation/EXECUTION.md) and [input inventory](Data_Documentation/INPUTS.md). Work on copies of the data and revision archive: some original cells write or overwrite outputs. Do not run all notebook cells blindly. Historical recovery classifications and Figure 6 are superseded by the revision workflow.

## Citation and permissions

Final bibliographic details, code license and dataset redistribution terms are pending confirmation. No license is implied by this staging package.
