"""Redraw figures after restructuring the manuscript around two routes.

Main figures changed:  Fig1_design (text), Fig4_landmarks (panels A-B only),
                       Fig5_protocol (new: fixed 20-week landmark vs last pre-delivery measurement).
Supplement figures added: FigS6_landmark_trend (former Fig4C).
Moved (file rename only): Fig5_H1 -> FigS5_forecast, Fig6_protocol -> FigS7_protocols.
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import render_figures as rf

_parser = argparse.ArgumentParser(description="Render restructured two-route manuscript and supplementary figures.")
_parser.add_argument("--data", type=Path, default=Path("figure_data"), help="Directory containing figure CSV inputs.")
_parser.add_argument("--fit-means", type=Path, default=Path("aggregate_data/fit_means.csv"), help="Path to fit_means.csv.")
_parser.add_argument("--output", type=Path, default=Path("figures"), help="Output directory for rendered figures.")
_args, _ = _parser.parse_known_args()

FIG = _args.output
DATA = _args.data
FIT_MEANS = _args.fit_means
ARCHIVE = FIG / "_archive_before_route_restructure"

NAMES = {"A3": "Trajectory-Encoder", "A3-frozen-LR": "Trajectory-Encoder",
         "Summary-LR": "Summary-LR", "Summary-XGBoost": "Summary-XGBoost"}


def archive_and_move():
    ARCHIVE.mkdir(exist_ok=True)
    for stem in ("Fig1_design", "Fig3_labels", "Fig4_landmarks", "Fig5_H1", "Fig6_protocol"):
        for ext in ("svg", "png", "tif"):
            src = FIG / f"{stem}.{ext}"
            if src.exists() and not (ARCHIVE / src.name).exists():
                shutil.copy2(src, ARCHIVE / src.name)
    for old, new in (("Fig5_H1", "FigS5_forecast"), ("Fig6_protocol", "FigS7_protocols")):
        for ext in ("svg", "png", "tif"):
            src = ARCHIVE / f"{old}.{ext}"
            shutil.copy2(src, FIG / f"{new}.{ext}")
            stale = FIG / f"{old}.{ext}"
            if stale.exists():
                stale.unlink()   # superseded: archived copy is kept in ARCHIVE


def design():
    fig = plt.figure(figsize=(516.6 / 72.0, 269.424 / 72.0), facecolor="#ffffff")
    ax = fig.add_axes([7.2 / 516.6, 7.2 / 269.424, 502.2 / 516.6, 255.024 / 269.424])
    ax.set_xlim(7.2, 509.4)
    ax.set_ylim(262.224, 7.2)
    ax.axis("off")
    top = [
        (12.7242, "01   Development", ["2019–2021 (n = 49,533)", "Routine prenatal records",
                                       "Shared encoder architecture", "Matched training schedule"]),
        (180.9612, "02   Tuning & validation", ["2022 (n = 17,824)", "Mother-level tuning split",
                                                "Freeze model settings", "Fix referral thresholds"]),
        (349.1982, "03   Temporal evaluation", ["2023 (n = 17,454)", "One locked evaluation",
                                                "Paired mother bootstrap", "19 confirmatory Holm tests"]),
    ]
    bottom = [
        (12.7242, "Prediction inputs", ["Sample and report before cutoff", "14, 20, 24, and 28 weeks",
                                        "Outcome-specific risk sets", "Fixed vs retrospective timing"]),
        (180.9612, "Matched encoder arms", ["Random-Encoder (untrained)", "Masked- & NextEvent-Encoder",
                                            "DeliveryGA-Encoder", "Trajectory-Encoder"]),
        (349.1982, "Downstream comparisons", ["Frozen probes, 1–100% labels", "Summary-LR, Summary-XGBoost",
                                              "Clinical-Risk-LR and Static-LR", "4 trajectory forecast baselines"]),
    ]
    for row, (y, h, ty, ys, fs) in ((top, (25.3067, 81.0976, 48.0, [64.5, 76.5, 88.5, 100.5], 8.0)),
                                    (bottom, (150.2685, 88.7483, 173.0, [189.0, 201.0, 213.0, 225.0], 7.9))):
        for x, title, bullets in row:
            ax.add_patch(FancyBboxPatch((x + 4.5, y + 2.3), 154.6776 - 9.0, h - 4.6,
                                        boxstyle="round,pad=2.3,rounding_size=4.0",
                                        facecolor="#f2f7f9", edgecolor="#a8bec8", linewidth=1.1))
            ax.text(x + 9.2, ty, title, fontsize=9.3, fontweight="bold", color="#12364a", va="baseline")
            for by, text in zip(ys, bullets):
                ax.text(x + 9.2, by, text, fontsize=fs, color="#222e37", va="baseline")
    ax.text(17.244, 132.2, "All models use the information available before the prediction landmark",
            fontsize=9.8, fontweight="bold", color="#12364a", va="baseline")
    from matplotlib.patches import FancyArrowPatch
    for x0, x1, y0 in [(169.4, 178.5, 65.86), (337.6, 346.7, 65.86), (169.4, 178.5, 194.64), (337.6, 346.7, 194.64)]:
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y0), arrowstyle="->,head_width=2.5,head_length=3.5",
                                     color="#5a7480", linewidth=1.3))
    rf.save(fig, FIG, "Fig1_design")


def landmarks_two_panel():
    rows = rf.records(DATA, "Fig4_landmarks")
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.55), sharey=True, layout="constrained")
    for i, (ax, outcome) in enumerate(zip(axes, ("SGA", "LGA"))):
        rf.panel(ax, "AB"[i], outcome)
        for model in ("A3", "Summary-LR", "Summary-XGBoost"):
            subset = sorted((r for r in rows if r["endpoint"] == outcome and r["model"] == model),
                            key=lambda r: int(r["landmark"]))
            rf.line(ax, model, [int(r["landmark"]) for r in subset], [float(r["AUROC"]) for r in subset],
                    label=NAMES[model])
        ax.set_ylim(.49, .74)
        ax.set_xticks((14, 20, 24, 28))
        ax.set_xlabel("Gestational landmark (weeks)")
    axes[0].set_ylabel("Mean AUROC across fits")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    rf.save(fig, FIG, "Fig4_landmarks")


def landmark_trend():
    rows = rf.records(DATA, "Fig4_landmarks")
    fig, ax = plt.subplots(figsize=(4.6, 3.5), layout="constrained")
    for outcome, color, marker in (("SGA", "#126584", "o"), ("LGA", "#7555A1", "s")):
        subset = sorted((r for r in rows if r["endpoint"] == outcome and r["model"] == "A3"),
                        key=lambda r: int(r["landmark"]))
        ax.plot([int(r["landmark"]) for r in subset], [float(r["H5_A3_minus_Summary_LR"]) for r in subset],
                color=color, marker=marker, markersize=4.2, linewidth=1.6, label=outcome)
    ax.axhline(0, linestyle="--", linewidth=.9, color="#53606B")
    ax.grid(axis="y")
    ax.set_xticks((14, 20, 24, 28))
    ax.set_xlabel("Gestational landmark (weeks)")
    ax.set_ylabel("AUROC difference:\nTrajectory-Encoder minus Summary-LR")
    ax.legend(loc="best")
    rf.save(fig, FIG, "FigS6_landmark_trend")


def protocol_two():
    rows = rf.records(DATA, "Fig6_protocol")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.7), sharey=True, layout="constrained")
    cats = (("D1", "Last pre-delivery\nmeasurement"), ("D2", "Fixed 20-week\nlandmark"))
    keys = {"A3-frozen-LR": "A3", "Summary-LR": "Summary-LR", "Summary-XGBoost": "Summary-XGBoost"}
    offset = {"A3-frozen-LR": -.07, "Summary-LR": 0.0, "Summary-XGBoost": .07}
    for i, (ax, fraction) in enumerate(zip(axes, (.1, 1.0))):
        rf.panel(ax, "AB"[i], f"{fraction:.0%} of labels")
        for model in ("A3-frozen-LR", "Summary-LR", "Summary-XGBoost"):
            color = rf.COLORS[keys[model]]
            marker = rf.MARKERS[keys[model]]
            y = []
            for setting, _ in cats:
                row = next(r for r in rows if r["setting"] == setting and r["model"] == model
                           and float(r["fraction"]) == fraction)
                y.append(float(row["AUROC"]))
            x = [k + offset[model] for k in range(2)]
            ax.plot(x, y, color=color, marker=marker, markersize=6, linewidth=1.2, alpha=.95,
                    label=NAMES[model])
        ax.set_xticks(range(2), [c[1] for c in cats])
        ax.set_xlim(-.4, 1.4)
        ax.set_ylim(.5, 1.02)
    axes[0].set_ylabel("Mean AUROC across fits\n(all-cause preterm birth)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    rf.save(fig, FIG, "Fig5_protocol")


def labels_all_models():
    """Figure 3 with all four pretraining objectives (adds NextEvent- and DeliveryGA-Encoder)."""
    import csv
    src = DATA / "Fig3_labels.csv"
    fit_means = FIT_MEANS
    rows = rf.records(DATA, "Fig3_labels")
    if not any(r["model"] == "A2" for r in rows):
        backup = DATA / "Fig3_labels_before_NextEvent_DeliveryGA.csv"
        if not backup.exists():
            shutil.copy2(src, backup)
        with fit_means.open(encoding="utf-8", newline="") as fh:
            extra = [r for r in csv.DictReader(fh)
                     if r["family"] == "MAIN" and r["landmark"] == "14" and r["model"] in ("A2", "A4")
                     and r["endpoint"] in rf.ENDPOINTS]
        fields = list(rows[0].keys())
        with src.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
            w.writerows({k: r[k] for k in fields} for r in extra)
        rows = rf.records(DATA, "Fig3_labels")
    order = ("A0", "A1", "A4", "A3", "A2", "Summary-LR", "Summary-XGBoost")
    names = {"A0": "Random-Encoder", "A1": "Masked-Encoder", "A4": "NextEvent-Encoder",
             "A3": "Trajectory-Encoder", "A2": "DeliveryGA-Encoder",
             "Summary-LR": "Summary-LR", "Summary-XGBoost": "Summary-XGBoost"}
    styles = {"A0": "--", "A2": "-."}
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.8), sharey=True, layout="constrained")
    for i, (ax, outcome) in enumerate(zip(axes, rf.ENDPOINTS)):
        rf.panel(ax, "ABC"[i], outcome)
        for model in order:
            subset = sorted((r for r in rows if r["endpoint"] == outcome and r["model"] == model),
                            key=lambda r: float(r["fraction"]))
            rf.line(ax, model, [100 * float(r["fraction"]) for r in subset],
                    [float(r["AUROC"]) for r in subset], label=names[model], linestyle=styles.get(model, "-"))
        rf.label_axis(ax)
    axes[0].set_ylabel("Mean AUROC across fits")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    rf.save(fig, FIG, "Fig3_labels")


if __name__ == "__main__":
    archive_and_move()
    labels_all_models()
    design()
    landmarks_two_panel()
    landmark_trend()
    protocol_two()
    print("done")
