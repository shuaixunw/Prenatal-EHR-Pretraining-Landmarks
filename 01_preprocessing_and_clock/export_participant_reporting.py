"""Read the accepted transaction to export disclosure-controlled counts only."""

import ast
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
CHECKLIST = HERE.parent
STAGES = HERE.parents[2]
PREP = CHECKLIST / "s6_preparation_v1"
RELEASE = PREP / "step11_release_v1"
WORK = RELEASE / "private" / "production_transaction_v1"
CANDIDATE = RELEASE / "private" / "input_candidate_v1"
SOURCE = CHECKLIST / "step12_v1" / "aggregate_data"
OUT = HERE / "revised_data"
PHENOTYPES = {
    "GDM": "gdm_main_24_28", "SGA": "sga_china2021", "LGA": "lga_china2021",
    "sPTB37": "sptb_37", "sPTB34": "sptb_34", "HDP": "hdp_documented",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def frozen_function(path, name, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def verify_sources():
    base = read_json(SOURCE / "provenance.json")
    receipt = read_json(RELEASE / "s6b_completion_review_v1" / "S6B_COMPLETION_RECEIPT.json")
    approval = read_json(RELEASE / "S6_B_BUDGET_AND_INPUT_APPROVAL.json")
    transaction = read_json(WORK / "TRANSACTION_ORIGIN.json")
    archive = CANDIDATE / "s6b_2023_inference_features_v1.zip"
    assert archive.stat().st_size == approval["test_input_bytes"]
    assert sha(archive) == approval["test_input_binding_sha256"] == transaction["test_input_sha256"]
    assert receipt["completed_one_locked_evaluation"]
    assert receipt["frozen_execution_sha256"] == base["frozen_execution_sha256"]
    task = "S6_B_LOCAL_OUTCOME_BUILD"
    key = hashlib.sha256(task.encode()).hexdigest()
    accepted = read_json(WORK / "tasks" / f"{key}.accepted.json")
    assert accepted["task_id"] == task and accepted["status"] == "COMPLETE"
    assert accepted["freeze_sha256"] == transaction["freeze_sha256"]
    expected = {Path(row["path"]).name: row for row in accepted["artifacts"]}
    for name in ("private_2023_outcomes.parquet", "private_2023_s1_outcomes.parquet"):
        path = WORK / name
        assert sha(path) == expected[name]["sha256"]
    return archive, base


def exposed_tables(archive):
    columns = ["pregnancy_seq", "year", "mother_seq", "anchor_level"]
    sealed = STAGES / "stages" / "S1" / "local" / "sealed_test_pack" / "cohort_metadata.parquet"
    cohort = pd.read_parquet(sealed, columns=columns, filters=[("year", "==", 2023)])
    cohort = cohort.sort_values("pregnancy_seq").reset_index(drop=True)
    label_cols = ["pregnancy_seq", "year", "delivery_ga_day", "birth_weight_g",
                  "gdm_documented", "gdm_documented_document_ga_day",
                  "ogtt_any_first_abnormal_available_ga_day", "hdp_documented_document_ga_day",
                  *PHENOTYPES.values()]
    labels = pd.read_parquet(WORK / "private_2023_outcomes.parquet", columns=label_cols)
    mapping = pd.read_parquet(CANDIDATE / "local_only_evaluation_row_mapping.parquet",
                              columns=["evaluation_row", "pregnancy_seq"])
    with ZipFile(archive) as zip_file:
        cloud = pd.read_parquet(io.BytesIO(zip_file.read("cohort.parquet")),
                                columns=["evaluation_row", "year"])
        dictionary = json.loads(zip_file.read("feature_dictionary.json"))
        static = pd.read_parquet(io.BytesIO(zip_file.read("static.parquet")),
                                 columns=["evaluation_row", "feature_index", "value"])
        dynamic_ids = [row["feature_id"] for row in dictionary["dynamic"]["features"]]
        indicators = [dynamic_ids.index(name) for name in ("L1_hb", "L1_triglycerides", "L1_ac")]
        dynamic = pd.read_parquet(io.BytesIO(zip_file.read("dynamic.parquet")),
                                  columns=["evaluation_row", "feature_index", "measurement_ga_day", "value"],
                                  filters=[("feature_index", "in", indicators)])
    n = len(cohort)
    ordinals = np.arange(n)
    assert n == len(cloud) == len(mapping) == len(labels) == 17472
    assert cohort.pregnancy_seq.is_unique and cohort.mother_seq.notna().all()
    assert all(table.year.eq(2023).all() for table in (cohort, cloud, labels))
    assert np.array_equal(cloud.evaluation_row, ordinals) and np.array_equal(mapping.evaluation_row, ordinals)
    assert np.array_equal(labels.pregnancy_seq, cohort.pregnancy_seq)
    assert np.array_equal(mapping.pregnancy_seq, cohort.pregnancy_seq)
    assert static.evaluation_row.isin(ordinals).all() and dynamic.evaluation_row.isin(ordinals).all()
    return cohort, labels, static, dynamic, dictionary, dynamic_ids


def count(n):
    return "<5" if n < 5 else f"{n:,}"


def proportion(mask, observed):
    n = int(observed.sum())
    k = int((mask & observed).sum())
    missing = len(observed) - n
    if k < 5:
        return "<5"
    if n - k < 5 or 0 < missing < 5:
        return "Suppressed"
    return f"{k:,} ({k / n:.1%})"


def med_iqr(values, digits=1):
    values = values.replace([np.inf, -np.inf], np.nan).dropna()
    if len(values) < 5:
        return "<5 observed"
    lower, median, upper = values.quantile([.25, .5, .75])
    return f"{median:.{digits}f} ({lower:.{digits}f}–{upper:.{digits}f})"


def cohort_table(cohort, labels, static, dictionary):
    wide = static.pivot(index="evaluation_row", columns="feature_index", values="value")
    wide = wide.rename(columns=dict(enumerate(dictionary["static"]))).reindex(range(len(cohort)))
    all_rows = pd.Series(True, index=wide.index)
    assert len(wide) == len(cohort)
    for name in ("age", "parity", "art", "prepreg_bmi"):
        assert name in wide.columns and not np.isinf(wide[name]).any()
    binary = (
        ("Age 35 years or older, n (%)", "age", 35),
        ("Nulliparous, n (%)", "parity", 0),
        ("Assisted reproduction, n (%)", "art", 1),
        ("Chronic hypertension history, n (%)", "chronic_hypertension", 1),
        ("Family history of diabetes, n (%)", "diabetes_family_history", 1),
        ("Prior preterm birth, n (%)", "has_prior_preterm", 1),
        ("Prior cesarean delivery, n (%)", "cesarean_history", 1),
    )
    values = {
        "Pregnancies, n": count(len(cohort)),
        "Mothers, n": count(cohort.mother_seq.nunique()),
        "Maternal age, years, median (IQR)": med_iqr(wide.age),
        "Pre-pregnancy BMI, kg/m2, median (IQR)": med_iqr(wide.prepreg_bmi),
        "Pre-pregnancy BMI missing, n (%)": proportion(wide.prepreg_bmi.isna(), all_rows),
        "Gestational age at delivery, weeks, median (IQR)": med_iqr(labels.delivery_ga_day / 7),
        "Delivery before 37 weeks (any cause), n (%)": proportion(labels.delivery_ga_day.lt(259), all_rows),
        "Birth weight, g, median (IQR)": med_iqr(labels.birth_weight_g, 0),
    }
    for label, name, target in binary:
        column = wide[name]
        positive = column.ge(target) if name == "age" else column.eq(target)
        values[label] = proportion(positive, column.notna())
    for level, suffix in ((1, ""), (2, ""), (3, " (retrospective)")):
        values[f"Gestational clock level {level}{suffix}, n (%)"] = proportion(
            cohort.anchor_level.eq(level), all_rows)
    original = read_csv(STAGES / "manuscript" / "table1_dev_val.csv")
    assert set(values) == {row["characteristic"] for row in original}
    return [{**row, "Temporal validation 2023": values[row["characteristic"]]} for row in original]


def dca_references():
    prevalence = {}
    with (SOURCE / "decision_curves.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["family"], row["model"], row["fraction"], row["threshold"]) == (
                    "MAIN", "Summary-XGBoost", "0.1", "0.01"):
                cell = (row["endpoint"], int(row["landmark"]))
                number = float(row["treat_all"])
                if cell in prevalence:
                    assert np.isclose(prevalence[cell], number, atol=1e-12)
                prevalence[cell] = number
    return prevalence


def risk_tables(cohort, labels, names):
    population = frozen_function(PREP / "science" / "analysis_core.py", "population", {"np": np})
    official = read_csv(STAGES / "manuscript" / "table2_risksets.csv")
    seen = {(row["endpoint"], int(row["landmark"])) for row in read_csv(SOURCE / "fit_means.csv")
            if row["family"] == "MAIN"}
    assert seen == {(row["endpoint"], int(row["landmark_weeks"])) for row in official}
    refs = dca_references()
    assert seen == set(refs)
    results = []
    for row in official:
        endpoint, week = row["endpoint"], int(row["landmark_weeks"])
        risk, y, _, _ = population(cohort, labels, None, endpoint, 7 * week, "MAIN", "main", names)
        n = int(risk.sum())
        events = int(y[risk].sum())
        mothers = int(cohort.loc[risk, "mother_seq"].nunique())
        p = events / n
        assert np.isclose(p - (1 - p) * .01 / .99, refs[endpoint, week], atol=1e-12)
        safe_events = count(events) if n - events >= 5 else "Suppressed"
        results.append({**row, "temporal_validation_n": count(n),
                        "temporal_validation_events": safe_events,
                        "temporal_validation_mothers": count(mothers),
                        "temporal_validation_prevalence": f"{p:.1%}" if min(events, n - events) >= 5 else ""})
    return results


def trajectory_counts(cohort, dynamic, names):
    target_function = frozen_function(
        STAGES / "stages" / "S3" / "supplement_cpu_v1" / "scripts" / "common.py", "targets", {})
    events = dynamic.rename(columns={"evaluation_row": "pregnancy_seq"})
    events = events[np.isfinite(events.value.to_numpy(dtype=float, na_value=np.nan))]
    targets = []
    for label, name in (("Hemoglobin", "L1_hb"), ("Triglycerides", "L1_triglycerides"),
                        ("Fetal abdominal circumference", "L1_ac")):
        selected = target_function(events, names.index(name), 36)
        assert selected.pregnancy_seq.is_unique
        mothers = cohort.iloc[selected.pregnancy_seq.to_numpy()].mother_seq.nunique()
        targets.append({"target": label, "forecast_from_week": 14, "target_week": 36,
                        "pregnancies_with_finite_target": count(len(selected)),
                        "mothers_with_finite_target": count(mothers)})
    return targets


def main():
    archive, provenance = verify_sources()
    cohort, labels, static, dynamic, dictionary, names = exposed_tables(archive)
    descriptive = cohort_table(cohort, labels, static, dictionary)
    risks = risk_tables(cohort, labels, names)
    trajectories = trajectory_counts(cohort, dynamic, names)
    write_csv("table1_cohort.csv", descriptive)
    write_csv("table2_risksets_all.csv", risks)
    write_csv("trajectory_target_counts.csv", trajectories)
    audit = {"status": "PASS", "frozen_execution_sha256": provenance["frozen_execution_sha256"],
             "locked_outcome_and_input_integrity": "PASS", "cohort_year": 2023,
             "row_binding": "Exact ordered agreement of accepted evaluation ordinals, cohort, and outcomes",
             "risksets_cross_checked_against_locked_decision_curve_prevalence": len(risks),
             "cohort_characteristics": len(descriptive), "trajectory_target_counts": len(trajectories),
             "suppression": "Counts below 5 are masked, with complementary suppression where needed",
             "predictions_recomputed": False, "test_rescored": False}
    (OUT / "participant_reporting_QA.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"coverage": audit, "primary_risk_sets": [
        row for row in risks if row["landmark_weeks"] == "14"], "trajectory_targets": trajectories},
        ensure_ascii=False))


if __name__ == "__main__":
    main()
