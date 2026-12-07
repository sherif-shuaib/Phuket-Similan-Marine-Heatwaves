# Phuket–Similan marine heatwaves

Research code and archived revision outputs for **Satellite-derived indicators of chlorophyll-a response and recovery during marine heatwaves in the Phuket–Similan corridor, Andaman Sea** (Journal of Hazardous Materials Advances).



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

Shuaib, S. E., & Riyapan, P. (2026). Satellite-derived indicators of chlorophyll-a response and recovery during marine heatwaves in the Phuket–Similan corridor, Andaman Sea. Journal of Hazardous Materials Advances, 101811.
