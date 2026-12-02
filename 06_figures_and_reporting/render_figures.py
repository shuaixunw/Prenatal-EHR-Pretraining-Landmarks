"""Render manuscript figures from the distributed aggregate source CSVs."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter


COLORS = {
    "A0": "#747982", "A1": "#B96523", "A2": "#7B5292", "A3": "#126584",
    "A4": "#27846C", "Summary-LR": "#697684", "Summary-XGBoost": "#A84532",
    "Clinical-Risk-LR": "#7555A1", "A3-frozen-LR": "#126584",
}
MARKERS = {"A0": "x", "A1": "s", "A2": "D", "A3": "o", "A4": "^",
           "Summary-LR": "v", "Summary-XGBoost": "P", "Clinical-Risk-LR": "d",
           "A3-frozen-LR": "o"}
ENDPOINTS = ("GDM", "SGA", "LGA")
FRACTIONS = (1, 5, 10, 25, 100)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
    "axes.titlesize": 10, "axes.titleweight": "semibold", "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#53606B",
    "grid.color": "#E1E5E9", "grid.linewidth": .6, "axes.axisbelow": True,
    "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42,
    "svg.hashsalt": "v025-jamia",
})


def records(directory, name):
    with (directory / f"{name}.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def save(fig, output, name):
    fig.savefig(output / f"{name}.svg", metadata={"Date": None}, bbox_inches="tight", pad_inches=.10)
    fig.savefig(output / f"{name}.png", dpi=360, bbox_inches="tight", pad_inches=.10,
                facecolor="white")
    fig.savefig(output / f"{name}.tif", dpi=600, bbox_inches="tight", pad_inches=.10,
                facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def panel(ax, letter, title):
    ax.set_title(f"{letter}   {title}", loc="left", pad=10)
    ax.grid(axis="y")


def label_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(FRACTIONS, [f"{fraction}%" for fraction in FRACTIONS])
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.set_xlabel("Development labels used")


def line(ax, model, x, y, *, label=None, linestyle="-"):
    return ax.plot(x, y, color=COLORS[model], marker=MARKERS[model], label=label or model,
                   markersize=4.2, linewidth=1.6, linestyle=linestyle)


def schematic(output):
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    cards = [
        (.02, .62, .29, .30, "01   Development",
         "2019–2021\nRoutine prenatal records\nShared encoder architecture\nMatched training schedule"),
        (.355, .62, .29, .30, "02   Validation",
         "2022\nMother-level tuning split\nFreeze model settings\nFix referral thresholds"),
        (.69, .62, .29, .30, "03   Temporal evaluation",
         "2023\nOne locked evaluation\nPaired mother bootstrap\n19 confirmatory Holm tests"),
        (.02, .10, .29, .33, "Prediction inputs",
         "Sample and report before cutoff\n14, 20, 24, and 28 weeks\nOutcome-specific risk sets"),
        (.355, .10, .29, .33, "Matched encoder arms",
         "A0 random   A1 masked\nA2 delivery-age supervision\nA3 forecast   A4 next event"),
        (.69, .10, .29, .33, "Downstream comparisons",
         "Frozen probes, 1–100% labels\nSummary LR and XGBoost\nClinical and trajectory baselines"),
    ]
    for x, y, width, height, title, detail in cards:
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=.009",
                                    facecolor="#F2F7F9", edgecolor="#A8BEC8", linewidth=1.1))
        ax.text(x + .012, y + height - .065, title, va="top", fontsize=9.7,
                fontweight="semibold", color="#12364A")
        ax.text(x + .012, y + height - .125, detail, va="top", fontsize=8.0,
                linespacing=1.5, color="#222E37")
    for y in (.77, .265):
        for x in (.31, .645):
            ax.annotate("", xy=(x + .037, y), xytext=(x + .009, y),
                        arrowprops={"arrowstyle": "->", "color": "#5A7480", "lw": 1.3})
    ax.text(.02, .52, "All models use the information available before the prediction landmark",
            va="center", fontsize=10, color="#12364A", fontweight="semibold")
    save(fig, output, "Fig1_design")


def objectives(data, output):
    rows = records(data, "Fig2_pretraining")
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.55), sharey=True, layout="constrained")
    models = ("A1", "A2", "A3", "A4")
    low = min(float(row["lower95"]) for row in rows)
    high = max(float(row["upper95"]) for row in rows)
    for i, (ax, outcome) in enumerate(zip(axes, ENDPOINTS)):
        panel(ax, "ABC"[i], outcome)
        ax.axhline(0, linestyle="--", linewidth=.9, color="#53606B")
        for j, model in enumerate(models):
            subset = sorted((row for row in rows if row["endpoint"] == outcome and row["model"] == model),
                            key=lambda row: float(row["fraction"]))
            y = [float(row["difference"]) for row in subset]
            x = [100 * float(row["fraction"]) * (1.11 ** (j - 1.5)) for row in subset]
            err = [[value - float(row["lower95"]) for value, row in zip(y, subset)],
                   [float(row["upper95"]) - value for value, row in zip(y, subset)]]
            ax.errorbar(x, y, yerr=err, fmt=MARKERS[model], color=COLORS[model], label=model,
                        markersize=4.4, capsize=2, linewidth=1.1)
        label_axis(ax)
        ax.set_ylim(low - .009, high + .012)
    axes[0].set_ylabel("AUROC difference vs random encoder")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    save(fig, output, "Fig2_pretraining")


def label_curves(data, output):
    rows = records(data, "Fig3_labels")
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.5), sharey=True, layout="constrained")
    for i, (ax, outcome) in enumerate(zip(axes, ENDPOINTS)):
        panel(ax, "ABC"[i], outcome)
        for model in ("A0", "A1", "A3", "Summary-LR", "Summary-XGBoost"):
            subset = sorted((row for row in rows if row["endpoint"] == outcome and row["model"] == model),
                            key=lambda row: float(row["fraction"]))
            line(ax, model, [100 * float(row["fraction"]) for row in subset],
                 [float(row["AUROC"]) for row in subset], linestyle="--" if model == "A0" else "-")
        label_axis(ax)
    axes[0].set_ylabel("Mean AUROC across fits")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=5)
    save(fig, output, "Fig3_labels")


def landmarks(data, output):
    rows = records(data, "Fig4_landmarks")
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.55), layout="constrained")
    for i, (ax, outcome) in enumerate(zip(axes[:2], ("SGA", "LGA"))):
        panel(ax, "AB"[i], outcome)
        for model in ("A3", "Summary-LR", "Summary-XGBoost"):
            subset = sorted((row for row in rows if row["endpoint"] == outcome and row["model"] == model),
                            key=lambda row: int(row["landmark"]))
            line(ax, model, [int(row["landmark"]) for row in subset],
                 [float(row["AUROC"]) for row in subset])
        ax.set_ylim(.49, .74)
    axes[0].set_ylabel("Mean AUROC across fits")
    ax = axes[2]
    panel(ax, "C", "H5 contrast")
    for outcome, color, marker in (("SGA", "#126584", "o"), ("LGA", "#7555A1", "s")):
        subset = sorted((row for row in rows if row["endpoint"] == outcome and row["model"] == "A3"),
                        key=lambda row: int(row["landmark"]))
        ax.plot([int(row["landmark"]) for row in subset],
                [float(row["H5_A3_minus_Summary_LR"]) for row in subset],
                color=color, marker=marker, markersize=4, label=outcome)
    ax.legend(loc="best", fontsize=8)
    ax.set_ylabel("AUROC gain vs Summary-LR")
    for ax in axes:
        ax.set_xticks((14, 20, 24, 28))
        ax.set_xlabel("Gestational landmark (weeks)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(fig, output, "Fig4_landmarks")


def trajectory(data, output):
    rows = records(data, "Fig5_H1")
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.25), sharey=True, layout="constrained")
    order = ("population_spline", "mixed_effects", "last_value", "GRU")
    units = (("Hb", "Hemoglobin", "g/L"), ("TG", "Triglycerides", "mmol/L"),
             ("AC", "Abdominal circumference", "mm"))
    for i, (ax, (endpoint, label, unit)) in enumerate(zip(axes, units)):
        panel(ax, "ABC"[i], label)
        ax.grid(visible=False)
        ax.grid(axis="x")
        subset = {row["comparator"]: row for row in rows if row["endpoint"] == endpoint}
        for y, comparator in enumerate(order):
            row = subset[comparator]
            point, lower, upper = (float(row[k]) for k in ("difference", "lower95", "upper95"))
            ax.errorbar(point, y, xerr=[[point - lower], [upper - point]], fmt="o",
                        color=COLORS["A3"], markersize=5, capsize=3)
        ax.axvline(0, color="#53606B", linestyle="--", linewidth=.8)
        ax.set_yticks(range(4), ("Population spline", "Mixed effects", "Last value", "GRU"))
        ax.set_xlabel(f"MAE reduction ({unit})")
    axes[0].invert_yaxis()
    save(fig, output, "Fig5_H1")


def decomposition(data, output):
    rows = records(data, "Fig6_protocol")
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6), sharey=True, layout="constrained")
    settings = ("D1", "D2", "D3", "D4", "D5")
    for i, (ax, fraction) in enumerate(zip(axes, (.1, 1.0))):
        panel(ax, "AB"[i], f"{fraction:.0%} of labels")
        for j, model in enumerate(("A3-frozen-LR", "Summary-LR", "Summary-XGBoost")):
            subset = {row["setting"]: row for row in rows
                      if float(row["fraction"]) == fraction and row["model"] == model}
            ax.plot([k + (j - 1) * .14 for k in range(len(settings))],
                    [float(subset[setting]["AUROC"]) for setting in settings], color=COLORS[model],
                    marker=MARKERS[model], markersize=6, linestyle="none",
                    label="A3" if model == "A3-frozen-LR" else model)
        ax.axvspan(3.57, 4.43, color="#E8F1F3", zorder=-1)
        ax.set_xticks(range(len(settings)), settings)
        ax.set_xlabel("Temporal protocol setting")
        ax.set_xlim(-.45, 4.45)
    axes[0].set_ylabel("Mean AUROC across fits")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(fig, output, "Fig6_protocol")


def decisions(data, output):
    rows = records(data, "FigS1_decision")
    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(8.8, 3.45), layout="constrained")
    models = ("A3", "Summary-XGBoost", "Summary-LR", "Clinical-Risk-LR")
    for i, (current, name) in enumerate(((ax, "Full scale"), (zoom, "Model detail"))):
        panel(current, "AB"[i], name)
        for model in models:
            subset = [row for row in rows if row["model"] == model]
            current.plot([float(row["threshold"]) for row in subset],
                         [float(row["net_benefit"]) for row in subset], color=COLORS[model],
                         linewidth=1.7, label=model)
        a3 = [row for row in rows if row["model"] == "A3"]
        current.plot([float(row["threshold"]) for row in a3], [float(row["treat_all"]) for row in a3],
                     linestyle="--", color="#6D747C", label="Refer all")
        current.axhline(0, color="#30343B", linewidth=.8, linestyle=":", label="Refer none")
        current.set(xlabel="Risk threshold", xlim=(.01, .20))
    zoom.set_ylim(-.02, .095)
    ax.set_ylabel("Mean decision net benefit")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(fig, output, "FigS1_decision")


def calibration(data, output):
    rows = records(data, "FigS2_calibration")
    labels = {
        "35plus": "≥35", "below35": "<35", "ART": "ART", "nonART": "No ART",
        "nulliparous": "Nulliparous", "parous": "Parous", "under18.5": "<18.5",
        "18.5to24": "18.5–<24", "24to28": "24–<28", "28plus": "≥28",
        "unknown": "Unknown",
    }
    strata = (
        ("age", "Age (years)", ["below35", "35plus", "unknown"]),
        ("parity", "Parity", ["nulliparous", "parous", "unknown"]),
        ("ART", "Assisted reproduction", ["nonART", "ART", "unknown"]),
        ("BMI", "Pre-pregnancy BMI", ["under18.5", "18.5to24", "24to28", "28plus", "unknown"]),
    )
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.8), sharey="row", layout="constrained")
    for col, (variable, title, order) in enumerate(strata):
        for i, (metric, target) in enumerate((("calibration_intercept", 0), ("calibration_slope", 1))):
            ax = axes[i, col]
            if i == 0:
                panel(ax, "ABCD"[col], title)
            ax.axhline(target, color="#53606B", linestyle=":", linewidth=.9)
            ax.set_yscale("symlog", linthresh=2)
            for j, model in enumerate(("A3", "Summary-LR", "Summary-XGBoost", "Clinical-Risk-LR")):
                values = {row["stratum"]: float(row[metric]) for row in rows
                          if row["stratifier"].casefold() == variable.casefold()
                          and row["model"] == model and row[metric]}
                if not values:
                    raise ValueError(f"Missing source data for {variable} / {model} / {metric}")
                line(ax, model, [k + (j - 1.5) * .13 for k, key in enumerate(order) if key in values],
                     [values[key] for key in order if key in values], linestyle="none")
            ax.set_xticks(range(len(order)), [labels[key] for key in order], rotation=35, ha="right")
            if col == 0:
                ax.set_ylabel(metric.replace("_", " ").capitalize() + "\n(symmetric log scale)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    save(fig, output, "FigS2_calibration")


def information(data, output):
    rows = records(data, "FigS3_H3")
    fig, ax = plt.subplots(figsize=(6.7, 3.55), layout="constrained")
    for i, row in enumerate(reversed(rows)):
        point, lower, upper = (float(row[k]) for k in ("ratio", "ratio_lower95", "ratio_upper95"))
        color = COLORS["A3"] if float(row["fraction"]) == .1 else COLORS["A2"]
        ax.errorbar(point, i, xerr=[[point - lower], [upper - point]], fmt="o", color=color,
                    markersize=5, capsize=3)
    ax.axvline(0, linestyle="--", linewidth=.9, color="#53606B")
    ax.set_yticks(range(len(rows)), [f"{row['endpoint']}, {float(row['fraction']):.0%} labels"
                                   for row in reversed(rows)])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_xlabel("Fraction of A3 AUROC advantage recovered by six forecasts")
    ax.grid(axis="x")
    save(fig, output, "FigS3_H3")


def data_volume(data, output):
    rows = records(data, "FigS4_data_volume")
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.45), sharey=True, layout="constrained")
    for i, (ax, outcome) in enumerate(zip(axes, ENDPOINTS)):
        panel(ax, "ABC"[i], outcome)
        for arm in ("A1", "A3"):
            subset = sorted((row for row in rows if row["endpoint"] == outcome
                             and row["arm"] == arm and float(row["label_fraction"]) == .1),
                            key=lambda row: float(row["pretraining_fraction"]))
            ax.plot([100 * float(row["pretraining_fraction"]) for row in subset],
                    [float(row["AUROC"]) for row in subset], marker=MARKERS[arm], markersize=4.2,
                    color=COLORS[arm], label=arm)
        ax.set_xticks((10, 25, 50, 100), ("10%", "25%", "50%", "100%"))
        ax.set_xlabel("Pretraining data used")
    axes[0].set_ylabel("Mean AUROC, 2022 validation")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(fig, output, "FigS4_data_volume")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent / "figure_data")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    schematic(args.output)
    for render in (objectives, label_curves, landmarks, trajectory, decomposition, decisions,
                   calibration, information, data_volume):
        render(args.source, args.output)
    print("Rendered 6 main figures and 4 supplemental figures.")


if __name__ == "__main__":
    main()
