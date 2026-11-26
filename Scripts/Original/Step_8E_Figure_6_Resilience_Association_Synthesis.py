from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch


# ============================================================
# 1. LOCATE VALIDATED TABLES
# ============================================================

candidate_roots = [
    Path("/content/drive/MyDrive/Phuket_Similan_Data"),
    Path("/content/gdrive2/MyDrive/Phuket_Similan_Data"),
    Path("/content/gdrive/MyDrive/Phuket_Similan_Data"),
]

required_names = [
    "Table_6_Resilience_Indicator_Associations.csv",
    "Table_7_Incomplete_Recovery_Logistic_Models.csv",
    "Step_8D_Seasonal_Eligibility_Diagnostics.csv",
    "Step_8D_Seasonal_Bias_Analysis_Record.json",
]

available_roots = []
for root in candidate_roots:
    folder = root / "Results" / "Tables"
    if root.exists() and all((folder / name).exists() for name in required_names):
        available_roots.append(root)

if not available_roots:
    raise FileNotFoundError(
        "No mounted Phuket_Similan_Data archive contains every validated Figure 6 input."
    )

data_root = available_roots[0]
tables_folder = data_root / "Results" / "Tables"
figures_folder = data_root / "Results" / "Figures"
figures_folder.mkdir(parents=True, exist_ok=True)

table_6_file = tables_folder / required_names[0]
table_7_file = tables_folder / required_names[1]
eligibility_file = tables_folder / required_names[2]

pdf_file = figures_folder / "Figure_6_Resilience_Association_Synthesis.pdf"
png_file = figures_folder / "Figure_6_Resilience_Association_Synthesis.png"
caption_file = figures_folder / "Figure_6_Resilience_Association_Synthesis_Caption.tex"

print("Using data root:", data_root)


# ============================================================
# 2. LOAD AND SELECT THE PRE-SPECIFIED RESULTS
# ============================================================

associations = pd.read_csv(table_6_file)
logistic = pd.read_csv(table_7_file)
eligibility = pd.read_csv(eligibility_file)

predictor_order = [
    "duration_days",
    "maximum_intensity_degC",
    "cumulative_intensity_degC_days",
    "maximum_cell_mhw_area_coverage_pct",
    "mean_standardized_wind_anomaly",
]
predictor_labels = {
    "duration_days": "Duration",
    "maximum_intensity_degC": "Maximum intensity",
    "cumulative_intensity_degC_days": "Cumulative intensity",
    "maximum_cell_mhw_area_coverage_pct": "Maximum affected area",
    "mean_standardized_wind_anomaly": "Mean wind anomaly",
}

outcome_order = [
    "chlorophyll_retention_ratio",
    "cumulative_deficit_baseline_relative_days",
    "signed_cumulative_response_baseline_relative_days",
    "response_lag_days",
]
outcome_labels = {
    "chlorophyll_retention_ratio": "Retention ratio",
    "cumulative_deficit_baseline_relative_days": "Cumulative deficit",
    "signed_cumulative_response_baseline_relative_days": "Signed response",
    "response_lag_days": "Response lag",
}

heatmap_data = associations[
    associations["predictor"].isin(predictor_order)
    & associations["outcome"].isin(outcome_order)
].copy()

rho_matrix = (
    heatmap_data.pivot(index="outcome", columns="predictor", values="spearman_rho")
    .reindex(index=outcome_order, columns=predictor_order)
)
fdr_matrix = (
    heatmap_data.pivot(index="outcome", columns="predictor", values="spearman_p_fdr")
    .reindex(index=outcome_order, columns=predictor_order)
)

focal_logistic = logistic[logistic["is_focal_mhw_term"].astype(bool)].copy()
focal_logistic = focal_logistic.set_index("focal_mhw_predictor").reindex(
    predictor_order[:4]
).reset_index()

season_order = [
    "Northeast monsoon",
    "Pre-monsoon transition",
    "Southwest monsoon",
    "Post-monsoon transition",
]
short_season_labels = [
    "Northeast\nmonsoon",
    "Pre-monsoon\ntransition",
    "Southwest\nmonsoon",
    "Post-monsoon\ntransition",
]
eligibility = eligibility.set_index("season").reindex(season_order).reset_index()


# ============================================================
# 3. PUBLICATION GRAPHICS SETTINGS
# ============================================================

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.titlesize": 12.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)

blue = "#2B6F9E"
orange = "#E69F00"
dark = "#262626"
grid_colour = "#D9D9D9"

figure = plt.figure(figsize=(11.4, 9.3), constrained_layout=False)
grid = figure.add_gridspec(
    2,
    2,
    height_ratios=[1.08, 1.0],
    width_ratios=[1.05, 1.0],
    hspace=0.36,
    wspace=0.42,
)


# ============================================================
# 4. PANEL A — ASSOCIATION HEATMAP
# ============================================================

ax_a = figure.add_subplot(grid[0, :])
matrix_values = rho_matrix.to_numpy(float)
colour_limit = max(0.35, float(np.nanmax(np.abs(matrix_values))))
normalization = TwoSlopeNorm(vmin=-colour_limit, vcenter=0.0, vmax=colour_limit)
image = ax_a.imshow(
    matrix_values,
    cmap="RdBu_r",
    norm=normalization,
    aspect="auto",
    interpolation="nearest",
)

ax_a.set_xticks(np.arange(len(predictor_order)))
ax_a.set_xticklabels(
    [predictor_labels[name] for name in predictor_order], rotation=0
)
ax_a.set_yticks(np.arange(len(outcome_order)))
ax_a.set_yticklabels([outcome_labels[name] for name in outcome_order])
ax_a.set_title(
    "(a) Rank associations between MHW characteristics and resilience indicators",
    loc="left",
    pad=12,
)

for row in range(len(outcome_order)):
    for column in range(len(predictor_order)):
        rho = matrix_values[row, column]
        adjusted_p = float(fdr_matrix.iloc[row, column])
        text_colour = "white" if abs(rho) > 0.56 * colour_limit else dark
        significance = "*" if adjusted_p < 0.05 else ""
        ax_a.text(
            column,
            row,
            f"{rho:+.2f}{significance}",
            ha="center",
            va="center",
            color=text_colour,
            fontsize=10.0,
            fontweight="bold" if adjusted_p < 0.05 else "normal",
        )

ax_a.set_xticks(np.arange(-0.5, len(predictor_order), 1), minor=True)
ax_a.set_yticks(np.arange(-0.5, len(outcome_order), 1), minor=True)
ax_a.grid(which="minor", color="white", linewidth=1.6)
ax_a.tick_params(which="minor", bottom=False, left=False)

colourbar = figure.colorbar(image, ax=ax_a, orientation="horizontal", pad=0.13, fraction=0.08)
colourbar.set_label("Spearman rank correlation, $\\rho_s$")
colourbar.outline.set_linewidth(0.7)
ax_a.text(
    1.0,
    -0.43,
    "* FDR-adjusted $p<0.05$; no cells met this criterion",
    transform=ax_a.transAxes,
    ha="right",
    va="top",
    fontsize=8.8,
    color="#555555",
)


# ============================================================
# 5. PANEL B — INCOMPLETE-RECOVERY ODDS RATIOS
# ============================================================

ax_b = figure.add_subplot(grid[1, 0])
y_positions = np.arange(len(focal_logistic))[::-1]
odds_ratios = focal_logistic["odds_ratio"].to_numpy(float)
lower = focal_logistic["odds_ratio_lower_95"].to_numpy(float)
upper = focal_logistic["odds_ratio_upper_95"].to_numpy(float)

ax_b.errorbar(
    odds_ratios,
    y_positions,
    xerr=np.vstack([odds_ratios - lower, upper - odds_ratios]),
    fmt="o",
    markersize=7,
    markerfacecolor=orange,
    markeredgecolor=dark,
    markeredgewidth=0.8,
    ecolor=dark,
    elinewidth=1.4,
    capsize=3.5,
    zorder=3,
)
ax_b.axvline(1.0, color="#777777", linestyle="--", linewidth=1.1, zorder=1)
ax_b.set_xscale("log")
ax_b.set_xlim(0.5, 3.0)
ax_b.set_xticks([0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
ax_b.get_xaxis().set_major_formatter(mpl.ticker.FormatStrFormatter("%.2g"))
ax_b.xaxis.set_minor_locator(mpl.ticker.NullLocator())
ax_b.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
ax_b.set_yticks(y_positions)
ax_b.set_yticklabels(
    [predictor_labels[name] for name in focal_logistic["focal_mhw_predictor"]]
)
ax_b.set_xlabel("Odds ratio per 1-SD increase (95% CI)")
ax_b.set_title(
    "(b) Adjusted odds of incomplete recovery",
    loc="left",
    pad=10,
)
ax_b.grid(axis="x", color=grid_colour, linewidth=0.7, alpha=0.8)
ax_b.set_axisbelow(True)

for y, odds_ratio, adjusted_p in zip(
    y_positions,
    odds_ratios,
    focal_logistic["focal_term_p_fdr"].to_numpy(float),
):
    ax_b.text(
        2.92,
        y,
        f"OR {odds_ratio:.2f}\n$q={adjusted_p:.2f}$",
        ha="right",
        va="center",
        fontsize=8.2,
        color="#444444",
    )

ax_b.text(
    0.0,
    -0.24,
    "Each model additionally adjusted for mean wind anomaly and season.",
    transform=ax_b.transAxes,
    fontsize=8.6,
    color="#555555",
    ha="left",
)


# ============================================================
# 6. PANEL C — SEASONAL OBSERVATION ELIGIBILITY
# ============================================================

ax_c = figure.add_subplot(grid[1, 1])
x_positions = np.arange(len(season_order))
eligible_counts = eligibility["indicator_eligible_events"].to_numpy(int)
ineligible_counts = eligibility["indicator_ineligible_events"].to_numpy(int)
totals = eligibility["total_mhw_events"].to_numpy(int)
percentages = eligibility["eligibility_percentage"].to_numpy(float)

ax_c.bar(
    x_positions,
    eligible_counts,
    width=0.68,
    color=blue,
    edgecolor="white",
    linewidth=0.8,
    label="Indicator eligible",
)
ax_c.bar(
    x_positions,
    ineligible_counts,
    width=0.68,
    bottom=eligible_counts,
    color="#BDBDBD",
    edgecolor="white",
    linewidth=0.8,
    label="Indicator ineligible",
)

for x, eligible_count, total, percentage in zip(
    x_positions, eligible_counts, totals, percentages
):
    ax_c.text(
        x,
        total + 0.8,
        f"{eligible_count}/{total}\n({percentage:.1f}%)",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color=dark,
    )

ax_c.set_xticks(x_positions)
ax_c.set_xticklabels(short_season_labels)
ax_c.set_ylabel("Number of corridor-scale MHW events")
ax_c.set_ylim(0, max(totals) + 8)
ax_c.set_title(
    "(c) Seasonal availability of resilience indicators",
    loc="left",
    pad=10,
)
ax_c.grid(axis="y", color=grid_colour, linewidth=0.7, alpha=0.8)
ax_c.set_axisbelow(True)
ax_c.legend(
    handles=[
        Patch(facecolor=blue, label="Indicator eligible"),
        Patch(facecolor="#BDBDBD", label="Indicator ineligible"),
    ],
    loc="upper left",
    frameon=True,
    framealpha=0.96,
    edgecolor="#BBBBBB",
)
ax_c.text(
    1.0,
    -0.24,
    "Season-by-eligibility permutation $p=0.0001$",
    transform=ax_c.transAxes,
    fontsize=8.6,
    color="#555555",
    ha="right",
)


# ============================================================
# 7. SAVE FIGURE AND LATEX CAPTION
# ============================================================

figure.subplots_adjust(left=0.17, right=0.975, top=0.97, bottom=0.09)
figure.savefig(pdf_file)
figure.savefig(png_file, dpi=600)
plt.close(figure)

caption = r"""\caption{\textbf{Associations between marine-heatwave characteristics and observational indicators of phytoplankton resilience.} (a) Spearman rank correlations between five event-scale predictors and four Chlorophyll-$a$ resilience indicators among the 70 marine-heatwave (MHW) events satisfying the primary 50\% spatial-coverage criterion. No association remained significant after false-discovery-rate correction. (b) Odds ratios and robust 95\% confidence intervals for incomplete recovery from four separate logistic-regression models. Each odds ratio represents a one-standard-deviation increase in the indicated MHW characteristic; every model additionally adjusted for mean standardized wind anomaly and operational season. All confidence intervals crossed unity. (c) Numbers of indicator-eligible and indicator-ineligible events across the four operational seasonal strata. Sixteen of the 17 ineligible events occurred during the southwest monsoon, producing a significant season-by-eligibility imbalance ($p=0.0001$, 9,999-permutation chi-square test). Associations are observational and should not be interpreted causally.} \label{fig:resilience_association_synthesis}
"""
caption_file.write_text(caption, encoding="utf-8")


# ============================================================
# 8. OUTPUT VALIDATION
# ============================================================

checks = {
    "20_heatmap_cells": heatmap_data.shape[0] == 20,
    "complete_rho_matrix": bool(np.isfinite(rho_matrix.to_numpy(float)).all()),
    "complete_fdr_matrix": bool(np.isfinite(fdr_matrix.to_numpy(float)).all()),
    "no_fdr_significant_heatmap_cells": bool(
        (fdr_matrix.to_numpy(float) >= 0.05).all()
    ),
    "four_focal_logistic_models": len(focal_logistic) == 4,
    "all_odds_ratios_positive": bool((odds_ratios > 0).all()),
    "all_logistic_intervals_cross_one": bool(
        ((lower < 1.0) & (upper > 1.0)).all()
    ),
    "four_seasons": len(eligibility) == 4,
    "87_seasonal_events": int(totals.sum()) == 87,
    "70_eligible_events": int(eligible_counts.sum()) == 70,
    "17_ineligible_events": int(ineligible_counts.sum()) == 17,
    "16_southwest_ineligible_events": int(ineligible_counts[2]) == 16,
    "pdf_created": pdf_file.exists() and pdf_file.stat().st_size > 10000,
    "png_created": png_file.exists() and png_file.stat().st_size > 10000,
    "caption_created": caption_file.exists() and caption_file.stat().st_size > 100,
}

print("FIGURE 6 OUTPUT VALIDATION")
print("-" * 78)
for name, passed in checks.items():
    print(name, "—", "PASS" if bool(passed) else "FAIL")

print("\nFigure outputs")
print("PDF:", pdf_file)
print("PNG:", png_file)
print("Caption:", caption_file)
print("PNG resolution: 600 dpi")

if not all(bool(value) for value in checks.values()):
    failed = [name for name, passed in checks.items() if not bool(passed)]
    raise ValueError(
        "Figure 6 validation failed. Do not use the figure. "
        f"Failed checks: {failed}"
    )

print(
    "\nFIGURE 6 PASSED: the association heatmap, incomplete-recovery forest "
    "plot and seasonal eligibility panel accurately reproduce the validated "
    "Step 8B--8D results."
)
