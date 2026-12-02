"""Inspect frozen fit records and unlabelled feature distributions for reporting."""

import io
import json
import warnings
from collections import defaultdict
from statistics import fmean
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning

from export_participant_reporting import (
    CANDIDATE, OUT, RELEASE, SOURCE, STAGES, frozen_function, read_csv, read_json, sha, write_csv,
)


S5 = STAGES / "stages" / "S5"
ENDPOINTS = ("GDM", "SGA", "LGA")
MODELS = ("Summary-LR", "Summary-XGBoost")
ROOT = STAGES.parent


def fit_notes(model, endpoint, fraction):
    draws = range(4101, 4106) if fraction < 1 else (4101,)
    return [read_json(S5 / "outputs" / "classical_jobs" /
                      f"{model}_{endpoint}_L14_f{fraction:g}_s{seed}.json") for seed in draws]


def format_range(values):
    low, high = min(values), max(values)
    if low < 5:
        return "<5" if high < 5 else "Suppressed"
    return f"{low:,}" if low == high else f"{low:,}–{high:,}"


def label_budget():
    samples = read_csv(S5 / "outputs" / "label_subsamples.csv")
    risks = read_csv(S5 / "outputs" / "risk_sets.csv")
    rows = []
    for endpoint in ENDPOINTS:
        tuning = next(r for r in risks if (r["endpoint"], r["landmark"], r["partition"]) ==
                      (endpoint, "14", "val_tune"))
        for fraction in (.01, .05, .10, .25, 1.0):
            entries = [r for r in samples if r["endpoint"] == endpoint and r["landmark"] == "14"
                       and float(r["fraction"]) == fraction]
            assert len(entries) == 5
            rows.append({"endpoint": endpoint, "development_fit_fraction": fraction,
                         "fit_labels": format_range([int(r["n"]) for r in entries]),
                         "fit_events": format_range([int(r["events"]) for r in entries]),
                         "tuning_labels": tuning["n"], "tuning_events": tuning["events"]})
    return rows


def metrics_and_bundles():
    rows = []
    lr_bundles = []
    tests = {(r["endpoint"], r["model"], float(r["fraction"])): r for r in read_csv(SOURCE / "fit_means.csv")
             if r["family"] == "MAIN" and r["landmark"] == "14"}
    bindings = read_json(RELEASE / "config" / "MAIN_FT_FROZEN_MODEL_BINDINGS.json")["bindings"]
    replay = read_json(RELEASE / "reports" / "FROZEN_PREDICTION_REPLAY_2022.json")
    for check in ("classical_lr", "classical_xgb"):
        assert replay["checks"][check]["max_probability_difference"] == 0
    for endpoint in ENDPOINTS:
        for fraction in (.1, 1.):
            fit_rows = {model: fit_notes(model, endpoint, fraction) for model in MODELS}
            for lr, xgb in zip(fit_rows["Summary-LR"], fit_rows["Summary-XGBoost"], strict=True):
                assert lr["subset_sha256"] == xgb["subset_sha256"]
                assert lr["val_tune_n"] == xgb["val_tune_n"] and lr["val_cal_n"] == xgb["val_cal_n"]
                loaded = {}
                for item in (lr, xgb):
                    assert item["status"] == "COMPLETE"
                    binding = bindings[f"REFERENCE__main__{item['key']}"]
                    model_file = binding["model_artifact"]
                    path = (ROOT / model_file["path"]).resolve(strict=True)
                    assert path.is_relative_to((S5 / "local" / "classical_models").resolve())
                    assert sha(path) == model_file["sha256"]
                    with warnings.catch_warnings():
                        warnings.filterwarnings("error", category=InconsistentVersionWarning)
                        loaded[item["model"]] = joblib.load(path)
                bundle = loaded["Summary-LR"]
                assert bundle["columns"] == loaded["Summary-XGBoost"]["columns"]
                assert len(bundle["columns"]) == 807 and loaded["Summary-XGBoost"]["preprocessor"] is None
                classifier = bundle["classifier"]
                chosen = next(a for a in lr["attempts"] if a["params"] == lr["selected_params"])
                assert classifier.C == lr["selected_params"]["C"] and classifier.solver == "lbfgs"
                assert classifier.n_iter_.max() == chosen["iterations"]
                assert np.isfinite(classifier.coef_).all()
                subset = S5 / "local" / f"subset_{endpoint}_L14_f{fraction:g}_s{lr['draw_seed']}.npy"
                assert sha(subset) == lr["subset_sha256"]
                take = np.load(subset, allow_pickle=False)
                assert len(take) == lr["train_n"]
                numeric_pipeline = bundle["preprocessor"].named_transformers_["numeric"]
                assert list(numeric_pipeline.named_steps) == ["simpleimputer", "standardscaler"]
                imputer = numeric_pipeline["simpleimputer"]
                scaler = numeric_pipeline["standardscaler"]
                assert imputer.strategy == "median" and imputer.add_indicator
                numeric_names = next(cols for name, _, cols in bundle["preprocessor"].transformers_ if name == "numeric")
                lr_bundles.append((take, numeric_names, imputer, scaler, chosen, classifier.C))
            for model, fits in fit_rows.items():
                match = tests[endpoint, model, fraction]
                assert len(fits) == int(match["fits"])
                rows.append({"endpoint": endpoint, "development_fit_fraction": fraction, "model": model,
                             "fits": len(fits), **{
                    f"{metric}_{year}": fmean(float(row[metric]) for row in fits) if year == 2022
                    else float(match[metric])
                    for metric in ("AUROC", "Brier", "calibration_slope") for year in (2022, 2023)
                }})
    return rows, lr_bundles


def temporal_summary_features(columns):
    # Column values only. The accepted inference package contains no outcome fields.
    approval = read_json(RELEASE / "S6_B_BUDGET_AND_INPUT_APPROVAL.json")
    path = CANDIDATE / "s6b_2023_inference_features_v1.zip"
    assert sha(path) == approval["test_input_binding_sha256"]
    with ZipFile(path) as source:
        cohort = pd.read_parquet(io.BytesIO(source.read("cohort.parquet")))
        static_names = json.loads(source.read("feature_dictionary.json"))["static"]
        dynamic = pd.read_parquet(io.BytesIO(source.read("dynamic.parquet")),
                                  columns=["evaluation_row", "feature_index", "measurement_ga_day",
                                           "available_ga_day", "value"],
                                  filters=[("measurement_ga_day", "<", 98), ("available_ga_day", "<", 98)])
        static = pd.read_parquet(io.BytesIO(source.read("static.parquet")),
                                 columns=["evaluation_row", "feature_index", "available_ga_day", "value"],
                                 filters=[("available_ga_day", "<", 98)])
    assert cohort.year.eq(2023).all() and np.array_equal(cohort.evaluation_row, np.arange(len(cohort)))
    cohort, dynamic, static = [
        frame.rename(columns={"evaluation_row": "pregnancy_seq"}) for frame in (cohort, dynamic, static)
    ]
    feature_matrix = frozen_function(S5 / "scripts" / "prepare_development.py", "feature_matrix",
                                      {"pd": pd, "np": np})
    blocks = []
    for start in range(0, len(cohort), 2048):
        group = cohort.iloc[start:start + 2048]
        ids = group.pregnancy_seq
        features = feature_matrix(group, dynamic[dynamic.pregnancy_seq.isin(ids)],
                                  static[static.pregnancy_seq.isin(ids)], static_names, 98)
        blocks.append(features[columns].to_numpy(dtype=np.float64, na_value=np.nan))
    return np.concatenate(blocks, axis=0)


def summarize_tails(fits):
    columns = [name for name in fits[0][1] if name.endswith(("_std", "_ols_slope"))]
    assert len(columns) == 104
    features = pd.read_parquet(S5 / "local" / "features_L14.parquet", columns=columns)
    training = features.to_numpy(dtype=np.float64, na_value=np.nan)
    temporal = temporal_summary_features(columns)
    tail = defaultdict(list)
    converged = 0
    for rows, names, imputer, scaler, selected, c_value in fits:
        converged += bool(selected["converged"])
        index = [names.index(name) for name in columns]
        train = training[rows]
        assert not np.isinf(train).any()
        observed = np.isfinite(train).mean(axis=0)
        imputed = np.where(np.isfinite(train), train, imputer.statistics_[index])
        mean, var = scaler.mean_[index], scaler.var_[index]
        assert np.allclose(imputed.mean(axis=0), mean, rtol=1e-8, atol=1e-9)
        assert np.allclose(imputed.var(axis=0), var, rtol=1e-7, atol=1e-9)
        supported = (observed >= .10) & (var > 0)
        test_observed = np.isfinite(temporal).sum(axis=0)
        for j in np.flatnonzero(supported):
            feature_group = "ols_slope" if columns[j].endswith("_ols_slope") else "standard_deviation"
            squared = (imputed[:, j] - mean[j]) ** 2
            # Top one percent of training rows by squared distance from the fitted mean.
            size = int(np.ceil(len(rows) * .01))
            fraction = np.partition(squared, -size)[-size:].sum() / squared.sum()
            if test_observed[j] >= 100:
                # Counts of feature/fit combinations only. No individual extremum is exported.
                far_test = int(np.sum(np.abs(temporal[:, j] - mean[j]) > 8 * np.sqrt(var[j])))
                far_train = int(np.sum(np.abs(train[:, j] - mean[j]) > 8 * np.sqrt(var[j])))
                train_rate = far_train / np.isfinite(train[:, j]).sum()
                test_rate = far_test / test_observed[j]
                rise = far_test >= 5 and test_rate - train_rate >= .01
            else:
                rise = None
            tail[feature_group].append((fraction >= .5, fraction >= .9, rise))
    rows = []
    for group, flags in sorted(tail.items()):
        temporal_flags = [value[2] for value in flags if value[2] is not None]
        rows.append({"summary_type": group, "supported_feature_fit_pairs": len(flags),
                     "half_variance_in_top_1pct": int(sum(value[0] for value in flags)),
                     "90pct_variance_in_top_1pct": int(sum(value[1] for value in flags)),
                     "pairs_with_at_least_100_temporal_observations": len(temporal_flags),
                     "temporal_extreme_rate_up_by_at_least_one_point": int(sum(temporal_flags))})
    return rows, converged


def main():
    metrics, lr_bundles = metrics_and_bundles()
    write_csv("summary_lr_existing_metrics.csv", metrics)
    write_csv("l14_development_and_tuning_labels.csv", label_budget())
    tails, converged = summarize_tails(lr_bundles)
    write_csv("summary_lr_feature_tail_audit.csv", tails)
    audit = {"status": "PASS", "summary_lr_fits_inspected": len(lr_bundles),
             "converged_selected_fits": converged,
             "selected_C_values": sorted({fit[-1] for fit in lr_bundles}),
             "matched_development_subsets_and_807_columns": True,
             "development_scaler_moments_match_saved_values": True,
             "existing_2022_classical_replay_max_abs_probability_difference": 0,
             "post_evaluation_descriptive_diagnostic": True, "temporal_labels_read_by_diagnostic": False,
             "new_predictions_or_scoring": False, "refitting": False}
    (OUT / "summary_lr_audit_QA.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"audit": audit, "tails": tails}))


if __name__ == "__main__":
    main()
