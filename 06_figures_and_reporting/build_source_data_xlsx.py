"""Rebuild jamia_submission/source_data.xlsx from curated aggregate Results and Manuscript tables."""

import argparse
import csv
import re
from pathlib import Path
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

MODEL_MAP = {
    "A0": "Random-Encoder",
    "A1": "Masked-Encoder",
    "A2": "DeliveryGA-Encoder",
    "A3": "Trajectory-Encoder",
    "A3+": "Trajectory-OGTT-Encoder",
    "A4": "NextEvent-Encoder",
    "A3-frozen-LR": "Trajectory-Encoder",
    "A3_seed1101": "Trajectory-Encoder (seed 1101)",
    "A3_vs_A1": "Trajectory-Encoder vs Masked-Encoder",
    "A3_vs_A4": "Trajectory-Encoder vs NextEvent-Encoder",
    "A3_vs_Clinical-Risk-LR": "Trajectory-Encoder vs Clinical-Risk-LR",
    "A3_vs_GRU": "Trajectory-Encoder vs GRU",
    "A3_vs_last_value": "Trajectory-Encoder vs Last-value",
    "A3_vs_mixed_effects": "Trajectory-Encoder vs Mixed-effects",
    "A3_vs_population_spline": "Trajectory-Encoder vs Population-spline",
    "population_spline": "Population-spline",
    "mixed_effects": "Mixed-effects",
    "last_value": "Last-value",
}

PROTOCOL_MAP = {
    "D1": "P1",
    "D2": "P2",
    "D3": "P3",
    "D4": "P4",
    "D5": "P5",
}

HEADER_RENAME = {
    "A3_MAE": "Trajectory_Encoder_MAE",
    "A3_AUROC": "Trajectory_Encoder_AUROC",
    "H5_A3_minus_Summary_LR": "H5_Trajectory_Encoder_minus_Summary_LR",
}


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def map_token(col_name: str, value: str) -> str:
    if col_name in {"model", "arm", "target", "reference", "comparator"}:
        return MODEL_MAP.get(value, value)
    if col_name in {"setting", "left", "right"}:
        return PROTOCOL_MAP.get(value, value)
    return value


def parse_cell(col_name: str, raw: str, text_cols: set[str]):
    if raw == "" or raw is None:
        return None
    if col_name in text_cols:
        return map_token(col_name, raw)
    stripped = raw.replace(",", "")
    if re.fullmatch(r"-?\d+", stripped):
        return int(stripped)
    if re.fullmatch(r"-?\d+\.\d+(?:[eE][+-]?\d+)?", stripped):
        return float(stripped)
    return map_token(col_name, raw)


def pretty_profile(value: str) -> str:
    value = value.replace("%)", ")").replace(",", "")
    if value.isdecimal():
        return f"{int(value):,}"
    value = re.sub(r"^(\d+)(?= \()", lambda m: f"{int(m[1]):,}", value)
    return re.sub(r"(?<=\d)-(?=\d)", "–", value)


def build_main_tables_from_results(cohort_dir: Path, eval_dir: Path) -> list[list[list]]:

    t1_src = {r["characteristic"]: r for r in read_csv_dicts(cohort_dir / "table1_cohort.csv")}
    cols_t1 = ("Development 2019-2021", "Validation 2022", "Temporal validation 2023")
    spec_t1 = [
        ("Pregnancies, n", "Pregnancies, n"),
        ("Mothers, n", "Mothers, n"),
        ("Age, years, median (IQR)", "Maternal age, years, median (IQR)"),
        ("Nulliparous, n (%)", "Nulliparous, n (%)"),
        ("Assisted reproduction, n (%)", "Assisted reproduction, n (%)"),
        ("Prepregnancy BMI, kg/m², median (IQR)", "Pre-pregnancy BMI, kg/m2, median (IQR)"),
        ("Prepregnancy BMI missing, n (%)", "Pre-pregnancy BMI missing, n (%)"),
        ("Retrospective gestational clock, n (%)", "Gestational clock level 3 (retrospective), n (%)"),
    ]
    table1 = [["Characteristic", "Development 2019–2021", "Tuning and validation 2022", "Temporal evaluation 2023"]]
    for label, src_key in spec_t1:
        table1.append([label] + [pretty_profile(t1_src[src_key][c]) for c in cols_t1])

    rs_rows = read_csv_dicts(cohort_dir / "table2_risksets_all.csv")
    table2 = [["Outcome", "Development n (events)", "Tuning and validation n (events)", "Temporal evaluation n (events)"]]
    for ep in ("GDM", "SGA", "LGA"):
        r = next(x for x in rs_rows if x["endpoint"] == ep and x["landmark_weeks"] == "14")
        table2.append([
            ep,
            f"{r['development_n']} ({r['development_events']})",
            f"{r['validation_n']} ({r['validation_events']})",
            f"{r['temporal_validation_n']} ({r['temporal_validation_events']})",
        ])

    fm = read_csv_dicts(eval_dir / "fit_means.csv")
    fm_idx = {
        (r["family"], r["endpoint"], int(r["landmark"]), float(r["fraction"]), r["model"], r["setting"]): r
        for r in fm
    }
    table3 = [["Outcome", "Labels", "Random-Encoder", "Masked-Encoder", "Trajectory-Encoder", "Summary-LR", "Summary-XGBoost"]]
    for ep in ("GDM", "SGA", "LGA"):
        for frac_num, frac_lbl in ((0.1, "10%"), (1.0, "100%")):
            table3.append([ep, frac_lbl] + [
                round(float(fm_idx[("MAIN", ep, 14, frac_num, m, "")]["AUROC"]), 3)
                for m in ("A0", "A1", "A3", "Summary-LR", "Summary-XGBoost")
            ])

    table4 = [["Model", "Cases covered at 10% ranked referral", "Referral at frozen threshold", "Cases covered at frozen threshold"]]
    for code, label in (
        ("A3", "Trajectory-Encoder"),
        ("Clinical-Risk-LR", "Clinical-Risk-LR"),
        ("Clinical-Risk-Glycemia-LR", "Clinical-Risk-Glycemia-LR"),
        ("Summary-XGBoost", "Summary-XGBoost"),
    ):
        src = fm_idx[("MAIN", "GDM", 14, 0.1, code, "")]
        table4.append([
            label,
            f"{100 * float(src['top10_case_coverage']):.1f}%",
            f"{100 * float(src['fixed_threshold_referral']):.1f}%",
            f"{100 * float(src['fixed_threshold_case_coverage']):.1f}%",
        ])

    return [table1, table2, table3, table4]


def build_sheets(data_root: Path) -> dict[str, list[list]]:
    notes = [
        ["Sheet or field", "Meaning"],
        ["Source", "Locked 2023 temporal evaluation aggregates (n=17,454; total 5-year cohort n=84,811). FigS4 is 2022 validation only."],
        ["Nomenclature", "Model and protocol columns use manuscript names (Random-Encoder, Masked-Encoder, DeliveryGA-Encoder, Trajectory-Encoder, Trajectory-OGTT-Encoder, NextEvent-Encoder; P1–P5); task_id preserves exact frozen registry identifiers."],
        ["Fit means", "Arithmetic means across eligible individual fits. Fractions are proportions of development fitting labels."],
        ["Confidence intervals", "Paired mother-cluster bootstrap 95% intervals (2,000 replicates, seed 6203). Confirmatory 19 tests report Holm-adjusted P values."],
        ["Landmark trend", "Trajectory-Encoder minus Summary-LR across 14–28 weeks for SGA and LGA at 10% development labels."],
        ["Full diagnostics", "See Results/04_locked_2023_evaluation/results/ and Results/05_diagnostics_drift_and_compute/results/ for complete fit-level, subgroup, drift, and compute tables."],
        ["Privacy scope", "All workbook values are aggregate statistics or study design metadata; no individual-level patient records are included."],
    ]
    design = [
        ["Stage", "Years or scope", "Key elements"],
        ["Development", "2019–2021 (n=49,533; 49,076 mothers)", "Routine prenatal records; 5 encoder arms trained on unlabeled sequences and downstream fits across 1%–100% labels."],
        ["Tuning and validation", "2022 (n=17,824; 17,824 mothers)", "1:1 mother-level split into tuning and validation; freeze hyperparameters and GDM referral thresholds."],
        ["Temporal evaluation", "2023 (n=17,454; 17,454 mothers)", "Single locked temporal evaluation; 2,000 paired mother-cluster bootstrap replicates and 19 Holm-adjusted confirmatory tests."],
        ["Prediction inputs", "Landmarks 14, 20, 24, and 28 weeks", "Strict measurement and report availability before landmark cutoff; 27 static and 52 longitudinal features."],
        ["Encoder arms", "Shared 8-layer Transformer (27.2M parameters)", "Random-Encoder, Masked-Encoder, DeliveryGA-Encoder, Trajectory-Encoder, and NextEvent-Encoder (plus Trajectory-OGTT-Encoder sensitivity arm)."],
        ["Comparators", "Outcome-specific risk sets", "Static-LR, Summary-LR, Summary-XGBoost, Clinical-Risk-LR, Clinical-Risk-Glycemia-LR, population spline, last-value, mixed-effects, and GRU."],
    ]

    text_cols = {
        "family", "endpoint", "model", "task_id", "target", "reference", "status",
        "comparator", "setting", "size", "stratifier", "stratum", "arm", "left", "right",
        "paired", "nominal_validation_only", "characteristic", "subset", "metric",
    }

    fig_dir = data_root / "figure_data"
    eval_dir = data_root
    cohort_dir = data_root
    diag_dir = data_root

    csv_sheets = [
        ("Fig2 Objectives", fig_dir / "Fig2_pretraining.csv"),
        ("Fig3 Label efficiency", fig_dir / "Fig3_labels.csv"),
        ("Fig4 and FigS6 Landmarks", fig_dir / "Fig4_landmarks.csv"),
        ("FigS5 Forecasts", fig_dir / "Fig5_H1.csv"),
        ("Fig5 and FigS7 Protocols", fig_dir / "Fig6_protocol.csv"),
        ("FigS1 Decision curves", fig_dir / "FigS1_decision.csv"),
        ("FigS2 Calibration", fig_dir / "FigS2_calibration.csv"),
        ("FigS3 H3", fig_dir / "FigS3_H3.csv"),
        ("FigS4 Data volume", fig_dir / "FigS4_data_volume.csv"),
        ("Confirmatory 19", eval_dir / "confirmatory_19.csv"),
        ("P3 Intersections", eval_dir / "p3_intersections.csv"),
        ("Registry coverage", eval_dir / "coverage.csv"),
    ]

    sheets: dict[str, list[list]] = {"Read me": notes, "Fig1 Study design": design}
    for sheet_name, path in csv_sheets:
        rows = read_csv_dicts(path)
        orig_headers = list(rows[0].keys())
        renamed_headers = [HEADER_RENAME.get(h, h) for h in orig_headers]
        body = [[parse_cell(h, r[h], text_cols) for h in orig_headers] for r in rows]
        sheets[sheet_name] = [renamed_headers] + body

    ms_tables = build_main_tables_from_results(cohort_dir, eval_dir)
    for idx, (title, tbl) in enumerate(
        zip(("Cohort", "Risk sets", "Mean AUROC", "Referral"), ms_tables, strict=True), 1
    ):
        sheets[f"Table {idx} {title}"] = tbl

    extra_csvs = [
        ("Full cohort profile", cohort_dir / "table1_cohort.csv"),
        ("All risk sets", cohort_dir / "table2_risksets_all.csv"),
        ("Forecast target counts", cohort_dir / "trajectory_target_counts.csv"),
        ("Fit and tuning labels", cohort_dir / "l14_development_and_tuning_labels.csv"),
        ("Logistic baseline audit", diag_dir / "summary_lr_existing_metrics.csv"),
        ("Feature distribution audit", diag_dir / "summary_lr_feature_tail_audit.csv"),
        ("P1 Anchor timing", diag_dir / "d1_anchor_timing.csv"),
    ]
    for sheet_name, path in extra_csvs:
        rows = read_csv_dicts(path)
        orig_headers = list(rows[0].keys())
        body = [[parse_cell(h, r[h], text_cols) for h in orig_headers] for r in rows]
        sheets[sheet_name] = [orig_headers] + body

    return sheets


def write_styled_workbook(sheets: dict[str, list[list]], out_path: Path) -> None:
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    header_fill = PatternFill(start_color="17455C", end_color="17455C", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10.5, bold=False, color="000000")

    for name, rows in sheets.items():
        ws = wb.create_sheet(title=name)
        ws.views.sheetView[0].showGridLines = False
        ws.freeze_panes = "A2"

        width_cols = len(rows[0])
        for r_idx, row in enumerate(rows, start=1):
            ws.append(row)
            if r_idx == 1:
                ws.row_dimensions[1].height = 25
                for c_idx in range(1, width_cols + 1):
                    cell = ws.cell(row=1, column=c_idx)
                    cell.fill = header_fill
                    cell.font = header_font
                    cell.alignment = Alignment(vertical="center", horizontal="left")
            else:
                if name == "Read me" or name.startswith("Fig1"):
                    ws.row_dimensions[r_idx].height = 32
                for c_idx in range(1, width_cols + 1):
                    cell = ws.cell(row=r_idx, column=c_idx)
                    cell.font = body_font
                    if name == "Read me" or name.startswith("Fig1"):
                        cell.alignment = Alignment(vertical="center", wrap_text=True)

        for c_idx in range(1, width_cols + 1):
            field = str(rows[0][c_idx - 1])
            col_vals = [rows[r][c_idx - 1] for r in range(1, len(rows)) if rows[r][c_idx - 1] is not None]
            str_lengths = [len(field)] + [len(str(v)) for v in col_vals if isinstance(v, str)]
            max_w = 75 if (name == "Read me" or name.startswith("Fig1")) else 44
            ws.column_dimensions[get_column_letter(c_idx)].width = min(max_w, max(14, max(str_lengths) + 2))

            if col_vals and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in col_vals):
                if "fraction" in field:
                    num_fmt = "0%"
                elif all(isinstance(v, int) or (isinstance(v, float) and v.is_integer()) for v in col_vals):
                    num_fmt = "0"
                elif name == "Table 3 Mean AUROC":
                    num_fmt = "0.000"
                else:
                    num_fmt = "0.000000"
                for r in range(2, len(rows) + 1):
                    cell = ws.cell(row=r, column=c_idx)
                    if isinstance(cell.value, (int, float)):
                        cell.number_format = num_fmt

    wb.save(str(out_path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build formatted source_data.xlsx from aggregate CSV exports.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing aggregate and figure CSV exports.")
    parser.add_argument("--output", type=Path, default=Path("source_data.xlsx"), help="Output Excel workbook path.")
    args = parser.parse_args()
    sheets = build_sheets(args.data_dir)
    write_styled_workbook(sheets, args.output)
    print(f"Wrote {len(sheets)} sheets to {args.output} ({args.output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
