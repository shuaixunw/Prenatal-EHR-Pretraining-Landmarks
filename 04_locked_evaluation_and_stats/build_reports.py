"""Build audit and supplement tables from the reviewed aggregate data."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean


HERE = Path(__file__).resolve().parent
DATA = HERE / "aggregate_data"
FIG = DATA / "figure_data"
SUBMISSION = HERE / "jamia_submission"
REPORTS = HERE / "reports"
P4 = HERE.parent / "p4_s5_review_v2" / "evidence"
MANUSCRIPT = HERE.parents[2] / "manuscript"
ENDPOINTS = ("GDM", "SGA", "LGA")
MODS = {
    "A3": "Trajectory forecasting", "A1": "Masked reconstruction",
    "A4": "Next-event prediction", "population_spline": "Population spline",
    "mixed_effects": "Mixed effects", "last_value": "Last value", "GRU": "GRU",
}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, *parts):
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def md_table(header, rows):
    return "\n".join(
        ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
        + ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    )


def number(x, digits=4):
    return f"{float(x):.{digits}f}".replace("-", "−")


def interval(low, high, digits=4):
    return f"{number(low, digits)} to {number(high, digits)}"


def s7():
    rows = read(FIG / "FigS3_H3.csv")
    table = md_table(
        ("Outcome", "Labels", "Summary-LR", "LR + forecasts", "A3", "Ratio recovered",
         "Nominal 95% CI"),
        [(r["endpoint"], f"{float(r['fraction']):.0%}", number(r["summary_LR_AUROC"]),
          number(r["augmented_LR_AUROC"]), number(r["A3_AUROC"]),
          f"{100 * float(r['ratio']):.2f}%",
          interval(100 * float(r["ratio_lower95"]), 100 * float(r["ratio_upper95"]), 2) + " pp")
         for r in sorted(rows, key=lambda row: (ENDPOINTS.index(row["endpoint"]), float(row["fraction"])))],
    )
    details = (
        "At L14, Summary-LR received six additional fixed forecast medians from A3. The six inputs were "
        "hemoglobin, triglycerides, and fetal abdominal circumference at 28 and 36 weeks. The ratio "
        "divides the AUROC increase from augmenting Summary-LR by the AUROC difference between A3 and "
        "Summary-LR. Each bootstrap replicate used paired mothers and computed model metrics before "
        "forming the ratio. The rule marks the ratio undefined if the denominator is nonpositive or its "
        "interval includes zero. All six denominators were positive with intervals above zero. All six "
        "ratios had 2,000 valid replicates using seed 6203."
    )
    interpretation = (
        "Point estimates range from 0.42% to 9.45%. The full-label GDM interval includes zero. The "
        "fractions describe how much AUROC advantage was recovered by these six explicit predictions under "
        "the chosen logistic model. They do not establish a mechanism or estimate causal mediation. "
        "The approved D-04 scope retained H3 as exploratory and canceled the remaining S7 analyses. "
        "The six comparisons are outside the confirmatory Holm family."
    )
    write(REPORTS / "S7_H3_EXPLORATORY_REPORT.md", "# S7 exploratory H3 report", details, table,
          interpretation, "Source data are in `aggregate_data/figure_data/FigS3_H3.csv`. "
          "The 54 diagnostic fit receipts are in `aggregate_data/fit_diagnostics.csv`.")
    return "\n\n".join(["## S7. Exploratory H3 information decomposition", details,
                         "**Supplementary Table S1. Exploratory H3 in 2023.**", table, interpretation])


def p3_table():
    rows = read(DATA / "p3_intersections.csv")
    return md_table(
        ("Model", "Labels", "Step", "Left AUROC", "Right AUROC", "Paired difference (95% CI)"),
        [(r["model"], f"{float(r['fraction']):.0%}", f"{r['left']} → {r['right']}",
          number(r["left_mean_AUROC"]), number(r["right_mean_AUROC"]),
          (f"{number(r['difference'], 6)} ({interval(r['lower95'], r['upper95'], 6)})"
           if r["paired"] == "True" else "Descriptive only"))
         for r in sorted(rows, key=lambda row: (float(row["fraction"]), row["model"], row["left"]))],
    )


def s8():
    routes = {
        "R01": "Strict source-time availability for all static features",
        "R02": "Clock tiers 1–2, early-known subset, and unredated tier 1",
        "R03": "Documented GDM and alternate OGTT timing windows",
        "R04": "Text-supported spontaneous birth and exclusion of indicated competing births",
        "R05": "INTERGROWTH-21st birth-weight reference",
        "R06": "Phenotype evidence and concordance strata",
        "R07": "Ascertainment propensity strata and inverse-probability weights",
        "R08": "Mask, development gestational-week median, and forward LOCF",
        "R09": "Grouped ±3/±7 gestational-day jitter, five seeds per magnitude",
        "R10": "Calibration by age, parity, assisted reproduction, BMI, and unknown groups",
        "R11": "Six core laboratories available at L14",
        "R12": "A3+ versus A3 (OGTT targets included versus excluded)",
    }
    coverage = defaultdict(dict)
    for row in read(DATA / "coverage.csv"):
        coverage[row["family"]][row["status"]] = int(row["tasks"])
    coverage_table = md_table(
        ("Route", "Locked scope", "Registered", "Computed", "Unavailable"),
        [(route, description, sum(coverage[route].values()), coverage[route]["PASS"],
          sum(coverage[route].values()) - coverage[route]["PASS"])
         for route, description in routes.items()],
    )
    rows = read(DATA / "sensitivity_means.csv")
    gdm = [row for row in rows if row["model"] == "A3" and row["endpoint"] == "GDM"
           and row["fraction"] == "0.1" and row["landmark"] == "14"]
    selected = [r for r in gdm if r["family"] in {"R01", "R02", "R03", "R06", "R07", "R08", "R11"}
                and r["variant"] != "propensity_strata"]
    panel = md_table(
        ("Route", "Variant", "Scope", "AUROC", "AUPRC", "Brier", "Intercept", "Slope"),
        [(r["family"], r["variant"], r["scope"], *(number(r[k]) for k in
          ("AUROC", "AUPRC", "Brier", "calibration_intercept", "calibration_slope"))) for r in selected],
    )
    h1 = read(DATA / "trajectory_sensitivity.csv")
    trajectory_rows = []
    for route in ("R08", "R09"):
        for variant in ("mask", "gestweek_median", "forward_LOCF") if route == "R08" else ("jitter3", "jitter7"):
            values = [
                fmean(float(r["value"]) for r in h1 if r["family"] == route and r["variant"].startswith(variant)
                      and r["model"] == "A3" and r["endpoint"] == endpoint and r["target_week"] == "36"
                      and r["metric"] == "MAE")
                for endpoint in ("Hb", "TG", "AC")
            ]
            trajectory_rows.append((route, variant, *(number(v, 3) for v in values)))
    trajectory_table = md_table(("Route", "Variant", "Hb (g/L)", "TG (mmol/L)", "AC (mm)"), trajectory_rows)
    exact = [r for r in gdm if r["family"] == "R09"]
    jitter = {d: [float(r["AUROC"]) for r in exact if r["variant"].startswith(f"jitter{d}")]
              for d in (3, 7)}
    r12 = [r for r in read(DATA / "auroc_contrasts.csv") if r["family"] == "R12" and r["status"] == "PASS"]
    assert len(r12) == 915
    context = (
        "R01–R12 used the accepted 2023 fixed scoring outputs. R07 has 30 routes where the ascertainment "
        "indicator was constant. The registered weights are one and stratification is unavailable. R12 has "
        "30 prespecified unavailable comparisons due to absent development fits. Some R06 evidence strata "
        "cannot support two-class scoring. Their metrics are suppressed and the fit-level tables retain the "
        "status. The registry counts tasks rather than pregnancies or independent comparisons."
    )
    findings = (
        "For the 14-week 10%-label GDM A3 probe, strict static timing changed the fit-mean AUROC from "
        "0.6882 to 0.6798. The clock-restricted and alternate-phenotype estimates are conditional on their "
        "respective eligibility and outcomes. Laboratory–documentation concordant and discordant strata had "
        "AUROCs of 0.6862 and 0.6367. The propensity-weighted GDM AUROC was 0.7017. This is a sensitivity "
        "estimate under a development-fitted ascertainment model, and cannot rule out unmeasured testing "
        "selection. The six-core-lab estimate was 0.6960 in a restricted population.\n\n"
        f"Across the five perturbation seeds, A3's fit-mean AUROC ranged from {number(min(jitter[3]))} "
        f"to {number(max(jitter[3]))} at ±3 days and from {number(min(jitter[7]))} "
        f"to {number(max(jitter[7]))} at ±7 days. Grouped shifts preserved the report-minus-measurement "
        "lag. OGTT components and related original same-day documentation shared offsets under the frozen "
        "group definitions. Sensitivity models and thresholds stayed fixed. R08 gestational-week median "
        "uses development-only references and LOCF uses history strictly available before a grid day. "
        "Trajectory MAE changes can include a different set of measured eligible targets.\n\n"
        "R10 shows variation in raw-risk calibration, including extreme coefficients in some unknown "
        "or restricted subgroups. Figure S2 shows a representative GDM slice. All calculable coefficients "
        "and decision curves are retained in the aggregate tables. The subgroups were not recalibrated. "
        f"For R12, nominal intervals favored A3+ in {sum(float(r['lower95']) > 0 for r in r12)} of "
        f"915 estimable fit pairs and A3 in {sum(float(r['upper95']) < 0 for r in r12)}. The remaining "
        "intervals included zero. These are descriptive counts over correlated pairs and endpoints."
    )
    interpretation = (
        "Same-risk paired differences are interpreted only where the binding supports them. Alternate "
        "phenotypes, timing anchors, and restricted subgroups change the target or population. R13 was "
        "omitted by D-02. The approved 2022 versus 2023 comparison is descriptive. No subgroup estimate "
        "or sensitivity analysis was added based on the formal results."
    )
    write(REPORTS / "S8_SENSITIVITY_REPORT.md", "# S8 sensitivity and protocol report",
          "## R01–R12 coverage", coverage_table, context, "## Selected results",
          findings, "**L14 GDM, A3, 10% labels.**", panel,
          "**A3 36-week MAE under the missingness and timing routes.** "
          "Means across applicable fitted seeds, and perturbation seeds for R09.", trajectory_table,
          "## Temporal protocol decomposition", p3_table(), interpretation,
          "Full diagnostic outputs are in `fit_diagnostics.csv`, `decision_curves.csv`, "
          "`trajectory_sensitivity.csv`, `sensitivity_means.csv`, and `auroc_contrasts.csv` "
          "under `aggregate_data`.")
    return "\n\n".join(["## S8. Sensitivity analysis", "**Supplementary Table S2. Registered sensitivity routes.**",
                         coverage_table, context, findings,
                         "**Supplementary Table S3. Example probability diagnostics.**", panel,
                         "**Supplementary Table S4. A3 mean 36-week error by sensitivity route.**",
                         trajectory_table, interpretation])


def supplementary_tables():
    confirmatory = read(DATA / "confirmatory_19.csv")
    confirm = md_table(
        ("Hypothesis", "Outcome", "Comparator", "Difference (95% CI)", "Holm P"),
        [(r["family"].split("_")[0], r["endpoint"], MODS.get(r["model"].removeprefix("A3_vs_"),
          r["model"].removeprefix("A3_vs_")),
          f"{number(r['difference'])} ({interval(r['CI95_lower'], r['CI95_upper'])})",
          number(r["Holm_p"])) for r in confirmatory],
    )
    validation_values = (0.030386, 0.015342, 0.032270, 0.030906, 0.029617, 0.025937)
    val_h5 = json_file(P4 / "H5__H5_validation_result.json")
    test_h5 = json_file(DATA / "H4_H5.json")["H5"]
    rows = []
    for r, value in zip((r for r in confirmatory if r["family"] == "H2_MAIN_19"), validation_values, strict=True):
        rows.append((f"H2 {r['endpoint']}, {r['model'].replace('_vs_', ' vs ')}",
                     number(value), number(r["difference"])))
    rows.append(("H5 combined slope", number(val_h5["point_slope_per_week"], 6),
                 number(test_h5["point_slope_per_week"], 6)))
    validation = md_table(("Contrast", "2022 val_cal", "2023 temporal"), rows)
    risk_sets = read(MANUSCRIPT / "table2_risksets.csv")
    risk_table = md_table(("Outcome", "Landmark (weeks)", "Development n (events)", "2022 n (events)"),
                          [(r["endpoint"], r["landmark_weeks"],
                            f"{r['development_n']} ({r['development_events']})",
                            f"{r['validation_n']} ({r['validation_events']})") for r in risk_sets])
    comp = [r for r in read(DATA / "auroc_contrasts.csv") if r["family"] == "P2_SECONDARY"
            and r["target"] == "Full-FT" and r["status"] == "PASS"]
    ft = md_table(("Outcome", "Labels", "Comparator", "AUROC difference", "Nominal 95% CI"),
                  [(r["endpoint"], f"{float(r['fraction']):.0%}", r["reference"], number(r["difference"]),
                    interval(r["lower95"], r["upper95"])) for r in comp])
    return "\n\n".join([
        "## S9. Temporal and validation comparisons",
        "**Supplementary Table S5. Descriptive temporal comparison with 2022.**", validation,
        "H2 contrasts are AUROC differences at L14 with 10% labels. The H5 slope is AUROC difference "
        "per gestational week. The 2022 combined H5 interval was "
        f"{interval(*val_h5['CI95_percentile'], 6)}. The 2023 interval was "
        f"{interval(*test_h5['CI95_percentile'], 6)}. No test of a year-by-model interaction was registered.",
        "**Supplementary Table S6. P3 intersection comparisons in 2023.**", p3_table(),
        "Differences are right minus left. D2→D3 and D3→D4 use the same eligible rows and outcome. "
        "The other steps change the prediction anchor or target and are descriptive. D0 is a separate "
        "validation diagnostic. Figure 6 shows means of the 90 temporal fits grouped by model, setting, and labels.",
        "**Supplementary Table S7. All 19 confirmatory tests.**", confirm,
        "H1 differences are comparator minus A3 MAE in g/L (Hb), mmol/L (TG), or mm (AC). H2 is A3 minus "
        "comparator AUROC. H4 is the case-coverage proportion difference at a ranked 10% referral budget.",
        "**Supplementary Table S8. Development and 2022 risk-set denominators.**", risk_table,
        "**Supplementary Table S9. Temporal fine-tuning comparisons.**", ft,
        "The fine-tuning intervals are conditional on the single pretrained seed and selected models. "
        "The full model-size, A0, P2, and R12 tables are provided as aggregate CSVs. The D-01 table provides "
        "all 120 validation label-efficiency points. The volume extension did not enter the 2023 test.",
    ])


def main():
    REPORTS.mkdir(exist_ok=True)
    h3 = s7()
    sensitivity = s8()
    tables = supplementary_tables()
    methods = (SUBMISSION / "Supplementary_Methods.md").read_text(encoding="utf-8")
    start, legends = methods.split("## Supplementary figure legends", 1)
    write(SUBMISSION / "JAMIA_Supplement.md", start.rstrip(), h3, sensitivity, tables,
          "## Supplementary figure legends" + legends.rstrip())
    print("Wrote S7, S8, and the consolidated JAMIA supplement.")


if __name__ == "__main__":
    main()
