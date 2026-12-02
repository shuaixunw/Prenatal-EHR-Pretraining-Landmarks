"""Evaluate a frozen probability panel on aligned external-site outcomes locally."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from fixed_predict import ENDPOINTS, LANDMARKS, digest, read_csv


def load_panel(path):
    with np.load(path, allow_pickle=False) as source:
        if set(source.files) != {"probability", "fit_id", "threshold", "endpoint", "landmark"}:
            raise ValueError("Unexpected prediction archive schema")
        p, ids, thresholds = source["probability"], source["fit_id"], source["threshold"]
        endpoint, landmark = source["endpoint"].item(), source["landmark"].item()
    if (p.ndim != 2 or not p.shape[0] or not p.shape[1]
            or ids.shape != (p.shape[1],) or ids.dtype.kind != "U" or len(set(ids)) != len(ids)
            or thresholds.shape != ids.shape or not np.isfinite(p).all()
            or not np.isfinite(thresholds).all() or np.any((p < 0) | (p > 1))
            or np.any((thresholds < 0) | (thresholds > 1))
            or endpoint not in ENDPOINTS or landmark not in LANDMARKS):
        raise ValueError("Invalid fixed predictions, thresholds, or task")
    return p, ids, thresholds, endpoint, landmark


def outcome_rows(path, count, endpoint, landmark):
    fields = ("evaluation_row", "mother_key", "endpoint", "landmark", "eligible", "outcome")
    rows = read_csv(path, fields)
    if [int(r["evaluation_row"]) for r in rows] != list(range(count)):
        raise ValueError("Outcomes do not match the ordered prediction row universe")
    if any(r["endpoint"] != endpoint or int(r["landmark"]) != landmark
           or r["eligible"] not in {"0", "1"} or not r["mother_key"]
           or r["outcome"] not in ({"0", "1"} if r["eligible"] == "1" else {""})
           for r in rows):
        raise ValueError("Unexpected eligibility, endpoint, or outcome coding")
    eligible = np.array([r["eligible"] == "1" for r in rows])
    label = np.array([int(r["outcome"]) for r in rows if r["eligible"] == "1"], dtype=np.int8)
    mothers = np.array([r["mother_key"] for r in rows if r["eligible"] == "1"])
    return eligible, label, mothers


def diagnostics(y, p, mother, threshold, tie):
    positives = int(y.sum())
    ranked = np.lexsort((tie, -p))[: math.ceil(len(y) * .1)]
    referred = p >= threshold
    data = {
        "AUROC": float(roc_auc_score(y, p)),
        "AUPRC": float(average_precision_score(y, p)),
        "Brier": float(np.mean((y - p) ** 2)),
        "top10_case_coverage": float(y[ranked].sum() / positives),
        "fixed_threshold_referral": float(referred.mean()),
        "fixed_threshold_case_coverage": float(y[referred].sum() / positives),
        "calibration_intercept": None,
        "calibration_slope": None,
        "DCA": [],
    }
    if len(set(mother)) >= 100 and min(positives, len(y) - positives) >= 20:
        q = np.clip(p, 1e-7, 1 - 1e-7)
        logit = np.log(q / (1 - q))
        calibration = LogisticRegression(penalty=None, max_iter=5000).fit(logit[:, None], y)
        data.update(calibration_intercept=float(calibration.intercept_[0]),
                    calibration_slope=float(calibration.coef_[0, 0]))
    for t in np.arange(.01, .201, .01):
        positive = p >= t
        tp = int(y[positive].sum())
        fp = int(positive.sum()) - tp
        data["DCA"].append({
            "threshold": t, "net_benefit": (tp - fp * t / (1 - t)) / len(y),
            "refer_all": (positives - (len(y) - positives) * t / (1 - t)) / len(y),
            "refer_none": 0.0,
        })
    return data


def paired_auc(y, target, reference, mothers, replicates=2000):
    universe, cluster = np.unique(mothers, return_inverse=True)
    rng = np.random.default_rng(6203)

    def difference(weights):
        return fmean(roc_auc_score(y, a, sample_weight=weights)
                     - roc_auc_score(y, b, sample_weight=weights)
                     for a, b in zip(target.T, reference.T, strict=True))

    point = difference(None)
    differences = []
    for _ in range(replicates):
        counts = np.bincount(rng.integers(0, len(universe), len(universe)), minlength=len(universe))
        weights = counts[cluster]
        if weights[y == 1].sum() and weights[y == 0].sum():
            differences.append(difference(weights))
    return {
        "difference": point, "nominal_CI95": np.quantile(differences, [.025, .975]).tolist()
        if differences else [None, None],
        "valid_replicates": len(differences), "requested_replicates": replicates, "seed": 6203,
    }


def score(path, outcomes, output, reference=None):
    if output.exists() or output.suffix.lower() != ".json":
        raise ValueError("Choose a new aggregate .json output path")
    p, ids, thresholds, endpoint, landmark = load_panel(path)
    eligible, y, mothers = outcome_rows(outcomes, len(p), endpoint, landmark)
    events, nonevents = int(y.sum()), len(y) - int(y.sum())
    result = {"endpoint": endpoint, "landmark": landmark, "prediction_sha256": digest(path)}
    mother_count = len(set(mothers))
    if min(events, nonevents, mother_count) < 5:
        result.update(status="SUPPRESSED", smallest_reportable_count="<5")
    else:
        tie = np.random.default_rng(6204).permutation(len(y))
        result.update(status="PASS", pregnancies=len(y), events=events, mothers=mother_count,
                      fits=[{"fit_id": str(fit), **diagnostics(y, p[eligible, j], mothers, t, tie)}
                            for j, (fit, t) in enumerate(zip(ids, thresholds, strict=True))])
        if reference is not None:
            q, other_ids, _, other_endpoint, other_landmark = load_panel(reference)
            if (q.shape != p.shape or not np.array_equal(ids, other_ids)
                    or (other_endpoint, other_landmark) != (endpoint, landmark)):
                raise ValueError("Reference must use the identical row and matched-fit keys")
            result["reference_sha256"] = digest(reference)
            result["paired_AUROC"] = paired_auc(y, p[eligible], q[eligible], mothers)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps({"status": result["status"], "endpoint": endpoint, "landmark": landmark}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--outcomes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    score(args.predictions, args.outcomes, args.output, args.reference)


if __name__ == "__main__":
    main()
