"""Prepare reporting inputs from the accepted Step 11 aggregate export."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean


HERE = Path(__file__).resolve().parent
CHECKLIST = HERE.parent
RELEASE = CHECKLIST / "s6_preparation_v1" / "step11_release_v1"
SOURCE = RELEASE / "s6b_completion_review_v1"
DATA = HERE / "aggregate_data"
FIGURES = DATA / "figure_data"
ENDPOINTS = ("GDM", "SGA", "LGA")
METRICS = (
    "AUROC", "AUPRC", "Brier", "calibration_intercept", "calibration_slope",
    "top10_case_coverage", "fixed_threshold_referral",
    "fixed_threshold_case_coverage", "tune_threshold",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        writer.writerows(rows)


def mean_metrics(rows):
    values = {}
    for metric in METRICS:
        observed = [row[metric] for row in rows if row.get(metric) is not None]
        if observed:
            values[metric] = fmean(observed)
    return values


def effect(value, ci_field="CI95"):
    lower, upper = value.get(ci_field) or (None, None)
    return {
        "difference": value.get("difference"), "lower95": lower, "upper95": upper,
        "paired_p": value.get("paired_p"), "status": value["status"],
    }


def location(row):
    return {key: row[key] for key in ("family", "endpoint", "landmark", "fraction", "model")}


def variant(task_id):
    if "__" in task_id:
        return task_id.split("__", 2)[1]
    stem = task_id.split("_H1_", 1)[-1]
    for delimiter in ("_A3_", "_GRU_", "_last_value_", "_mixed_effects_", "_population_spline_"):
        if delimiter in stem:
            return stem.split(delimiter, 1)[0]
    raise ValueError(task_id)


def export_diagnostics(rows, bindings):
    metrics, curves, trajectory = [], [], []
    for row in rows:
        if row["family"] not in {"MAIN", "P3", "FT", "H3"} and not row["family"].startswith("R"):
            continue
        base = {"task_id": row["task_id"], **location(row)}
        family = row["family"]
        if family.startswith("R"):
            base["variant"] = variant(row["task_id"])
        aggregate = row["aggregate"]
        metrics.append({**base, "status": aggregate["status"]})
        if aggregate.get("strata_diagnostics"):
            scopes = aggregate["strata_diagnostics"].items()
        elif aggregate.get("AUROC") is not None:
            scopes = [("overall", aggregate)]
            metrics.pop()
        else:
            scopes = []
        for scope, diagnostic in scopes:
            if diagnostic.get("all_metrics_suppressed"):
                metrics.append({**base, "scope": scope, "status": diagnostic["status"]})
                continue
            clean = {key: diagnostic[key] for key in METRICS if key in diagnostic}
            comparison = diagnostic.get("paired_reference")
            if comparison:
                clean.update({f"reference_{key}": val for key, val in effect(comparison).items()})
            metrics.append({**base, "scope": scope, "status": diagnostic["status"], **clean})
            dca = diagnostic.get("DCA", [])
            if dca:
                assert [round(item["threshold"], 2) for item in dca] == [
                    i / 100 for i in range(1, 21)
                ]
            curves.extend({**base, "scope": scope, **{
                key: item[key] for key in ("threshold", "net_benefit", "treat_all", "treat_none")
            }} for item in dca)
        for name, metric in aggregate.get("metrics", {}).items():
            low, high = metric.get("CI95") or (None, None)
            trajectory.append({**base, "target_week": int(row["task_id"].rsplit("_", 1)[-1]),
                               "metric": name, "value": metric.get("point"), "lower95": low,
                               "upper95": high, "status": aggregate["status"]})
        for name in aggregate.get("structural_NA", []):
            trajectory.append({**base, "target_week": int(row["task_id"].rsplit("_", 1)[-1]),
                               "metric": name, "status": "STRUCTURAL_NA"})
        if family == "R12":
            metrics[-1].update(effect(aggregate))
            assert row["task_id"] in bindings["R12_registered_pairs"]
    write_csv(DATA / "fit_diagnostics.csv", metrics)
    write_csv(DATA / "decision_curves.csv", curves)
    write_csv(DATA / "trajectory_sensitivity.csv", trajectory)
    return metrics, curves, trajectory


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    receipt = read_json(SOURCE / "S6B_COMPLETION_RECEIPT.json")
    used = ("coverage.json", "results_aggregate.json", "results_summary.csv",
            "locked_supplemental_aggregates.json")
    for name in used:
        if sha256(SOURCE / name) != receipt["aggregate_hashes"][name]:
            raise ValueError(f"Accepted Step 11 digest mismatch for {name}")
    coverage = read_json(SOURCE / "coverage.json")
    rows = read_json(SOURCE / "results_aggregate.json")["results"]
    index = {row["task_id"]: row for row in rows}
    task_counts = Counter((row["family"], row["aggregate"]["status"]) for row in rows)
    assert len(rows) == len(index) == coverage["task_count"] == 13343
    assert task_counts == {(item["family"], item["status"]): item["tasks"]
                           for item in coverage["by_family_and_status"]}
    write_csv(DATA / "coverage.csv", coverage["by_family_and_status"])
    bindings = read_json(RELEASE / "config" / "AUROC_PANEL_BINDINGS.json")
    supplement = read_json(SOURCE / "locked_supplemental_aggregates.json")
    metrics, curves, trajectory = export_diagnostics(rows, bindings)

    fit_groups = defaultdict(list)
    for row in rows:
        if row["family"] in {"MAIN", "FT", "P3"} and row["aggregate"]["status"] == "PASS":
            setting = row["task_id"].split("__p3__")[1].split("_")[0] if row["family"] == "P3" else ""
            fit_groups[(*location(row).values(), setting)].append(row["aggregate"])
    means = [{"family": family, "endpoint": endpoint, "landmark": int(landmark),
              "fraction": float(fraction), "model": model, "setting": setting,
              "fits": len(fits), **mean_metrics(fits)}
             for (family, endpoint, landmark, fraction, model, setting), fits in sorted(fit_groups.items())]
    write_csv(DATA / "fit_means.csv", means)

    confirmatory = read_csv(SOURCE / "results_summary.csv")
    assert len(confirmatory) == 19
    h1, h2 = [], []
    for row in confirmatory:
        official = index[row["task_id"]]["aggregate"]
        for key in ("difference", "paired_p", "Holm_p"):
            assert float(row[key]) == official[key]
        assert [float(row[key]) for key in ("CI95_lower", "CI95_upper")] == official["CI95"]
        if row["family"] == "H1_MAIN_19":
            h1.append({"endpoint": row["endpoint"], "comparator": row["model"].removeprefix("A3_vs_"),
                       "A3_MAE": official["a3_MAE"], "comparator_MAE": official["comparator_MAE"],
                       "Holm_p": official["Holm_p"], **effect(official)})
        elif row["family"] == "H2_MAIN_19":
            h2.append({"endpoint": row["endpoint"], "comparator": row["model"].removeprefix("A3_vs_"),
                       "Holm_p": official["Holm_p"], **effect(official)})
    write_csv(DATA / "confirmatory_19.csv", confirmatory)
    write_csv(FIGURES / "Fig5_H1.csv", h1)

    size_bindings = {r["task_id"]: r for r in read_json(
        RELEASE / "config" / "SIZE_FROZEN_MODEL_BINDINGS.json")["comparisons"]}
    contrasts = []
    for row in rows:
        if row["family"] not in {"A0_SECONDARY", "P2_SECONDARY", "MODEL_SIZE", "H2_MAIN_19", "R12"}:
            continue
        binding = bindings["bindings"].get(row["task_id"], size_bindings.get(row["task_id"], {}))
        contrasts.append({"task_id": row["task_id"], **location(row),
                          "target": binding.get("target", "A3+" if row["family"] == "R12" else row["model"]),
                          "reference": binding.get("reference", "A3" if row["family"] == "R12" else ""),
                          "size": binding.get("size", ""),
                          **effect(row["aggregate"])})
    write_csv(DATA / "auroc_contrasts.csv", contrasts)
    write_csv(FIGURES / "Fig2_pretraining.csv", [row for row in contrasts
              if row["family"] == "A0_SECONDARY" and row["landmark"] == "14"
              and row["endpoint"] in ENDPOINTS and row["status"] == "PASS"])
    write_csv(FIGURES / "Fig3_labels.csv", [row for row in means
              if row["family"] == "MAIN" and row["landmark"] == 14 and row["endpoint"] in ENDPOINTS
              and row["model"] in {"A0", "A1", "A3", "Summary-LR", "Summary-XGBoost"}])
    h5 = index["H5_landmark_gain_slope"]["aggregate"]
    for panel in bindings["H5_slope_panels"]:
        reference = panel.get("summary_lr", panel.get("summary"))
        if not reference:
            reference = next(v for v in panel.values()
                             if isinstance(v, list) and v and "Summary-LR" in v[0])
        assert all("Summary-LR" in task for task in reference)
    landmark_rows = [row for row in means if row["family"] == "MAIN" and row["fraction"] == .1
                     and row["endpoint"] in {"SGA", "LGA"}
                     and row["model"] in {"A3", "Summary-LR", "Summary-XGBoost"}]
    for row in landmark_rows:
        row["H5_A3_minus_Summary_LR"] = h5["separate_endpoint_delta_by_week"][
            row["endpoint"]][str(row["landmark"])]
    write_csv(FIGURES / "Fig4_landmarks.csv", landmark_rows)

    p3 = []
    for row in supplement["P3_intersections"]:
        result = row["paired"]
        p3.append({key: row[key] for key in ("model", "fraction", "left", "right",
                                            "left_mean_AUROC", "right_mean_AUROC")} | {
            "paired": result is not None,
            "difference": row["right_mean_AUROC"] - row["left_mean_AUROC"],
            "lower95": result["CI95"][0] if result else None,
            "upper95": result["CI95"][1] if result else None,
        })
    write_csv(DATA / "p3_intersections.csv", p3)
    write_csv(FIGURES / "Fig6_protocol.csv", [row for row in means if row["family"] == "P3"])
    h3 = []
    for row in supplement["H3"]:
        augmented, baseline, a3 = row["mean_individual_AUROCs"]
        h3.append({"endpoint": row["endpoint"], "fraction": row["fraction"],
                   "augmented_LR_AUROC": augmented, "summary_LR_AUROC": baseline, "A3_AUROC": a3,
                   "numerator": row["numerator"], "denominator": row["denominator"],
                   "denominator_lower95": row["denominator_CI95"][0],
                   "denominator_upper95": row["denominator_CI95"][1],
                   "ratio": row["ratio"], "ratio_lower95": row["ratio_CI95"][0],
                   "ratio_upper95": row["ratio_CI95"][1], "status": row["status"]})
    write_csv(FIGURES / "FigS3_H3.csv", h3)

    dca_groups = defaultdict(list)
    dca_models = ("A3", "Summary-LR", "Summary-XGBoost", "Clinical-Risk-LR")
    for row in curves:
        if (row["family"], row["endpoint"], row["landmark"], row["fraction"]) == ("MAIN", "GDM", "14", "0.1"):
            if row["model"] in dca_models:
                dca_groups[(row["model"], round(row["threshold"], 2))].append(row)
    dca = [{"model": model, "threshold": threshold, **{
        key: fmean(row[key] for row in fit_rows) for key in ("net_benefit", "treat_all", "treat_none")
    }} for (model, threshold), fit_rows in sorted(dca_groups.items())]
    write_csv(FIGURES / "FigS1_decision.csv", dca)
    subgroup = defaultdict(list)
    for row in metrics:
        if (row["family"], row["endpoint"], row["landmark"], row["fraction"], row["status"]) == (
            "R10", "GDM", "14", "0.1", "PASS"
        ) and row.get("scope") and row["model"] in dca_models:
            subgroup[(row["model"], row["variant"], row["scope"])].append(row)
    calibration = [{"model": model, "stratifier": variable, "stratum": stratum,
                    "fits": len(fits), **mean_metrics(fits)}
                   for (model, variable, stratum), fits in sorted(subgroup.items())]
    write_csv(FIGURES / "FigS2_calibration.csv", calibration)

    d01 = read_csv(CHECKLIST / "data_amount_extension_run_v8" / "reports" / "final" /
                   "LABEL_DATA_EFFICIENCY_CURVES.csv")
    write_csv(FIGURES / "FigS4_data_volume.csv", d01)
    drift = CHECKLIST / "drift_cost_tables_v1"
    write_csv(DATA / "development_drift_features.csv", read_csv(drift / "DRIFT_FEATURE_COVERAGE.csv"))
    write_csv(DATA / "development_drift_core.csv", read_csv(drift / "DRIFT_CORE_AND_SEQUENCE_COVERAGE.csv"))
    write_csv(DATA / "development_compute_costs.csv", read_csv(drift / "COMPUTE_COST_SUMMARY.csv"))

    sensitivity = defaultdict(list)
    for row in metrics:
        if row["family"].startswith("R") and row.get("AUROC") is not None:
            key = tuple(row[k] for k in ("family", "variant", "scope", "endpoint", "landmark",
                                         "fraction", "model"))
            sensitivity[key].append(row)
    sensitivity_means = []
    for key, fits in sorted(sensitivity.items()):
        differences = [row["reference_difference"] for row in fits
                       if row.get("reference_difference") is not None]
        sensitivity_means.append(dict(zip(
            ("family", "variant", "scope", "endpoint", "landmark", "fraction", "model"), key),
            fits=len(fits), **mean_metrics(fits),
            mean_reference_difference=fmean(differences) if differences else None))
    write_csv(DATA / "sensitivity_means.csv", sensitivity_means)

    protocol = HERE.parents[2] / "stages" / "S2" / "protocol_v2.md"
    protocol_sha = sha256(protocol)
    assert protocol_sha.startswith("ec4f6e51b7f8")
    provenance = {
        "formal_scope": "2023 single locked temporal evaluation",
        "protocol_sha256": protocol_sha,
        "frozen_execution_sha256": coverage["frozen_execution_sha256"],
        "accepted_source_hashes": {name: receipt["aggregate_hashes"][name] for name in used},
        "classification_reporting": "Mean of individual fit metrics. No ensembling or recalibration.",
        "H5_display_correction": "Step 11 display metadata said Summary-XGBoost. The frozen H5 slope panels and scorer use Summary-LR. Only presentation is corrected.",
        "tasks": len(rows), "registered_exclusions": coverage["exclusions"],
        "task_status_counts": dict(Counter(row["aggregate"]["status"] for row in rows)),
        "fixed_GPU_jobs_recovered": receipt["fixed_L4_jobs_recovered"],
        "cumulative_conservative_CU": receipt["cumulative_CU_conservative"],
        "production_conservative_CU": receipt["production_CU_conservative"],
        "local_wall_hours": receipt["local_wall_hours"],
        "2023_approved_feature_rows": read_json(
            RELEASE / "reports" / "S6B_EXACT_INPUT_ROW_BINDING_APPROVAL.json")["exact_rows"],
    }
    (DATA / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    (DATA / "H4_H5.json").write_text(json.dumps({
        "H4": index["H4_GDM_top10"]["aggregate"],
        "H5": {"reference": "Summary-LR", **h5},
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"tasks": len(rows), "confirmatory": len(confirmatory), "H3": len(h3),
                      "P3": len(p3), "diagnostic_rows": len(metrics), "DCA_points": len(curves),
                      "trajectory_metrics": len(trajectory)}))


if __name__ == "__main__":
    main()
