"""Independently verify reported multiplicity, coverage, and aggregate figure data."""

import argparse
import csv
import json
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import fmean


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def compare(actual, expected):
    assert isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=1e-12), (actual, expected)


def verify(data):
    fig = data / "figure_data"
    rows = read_csv(data / "confirmatory_19.csv")
    assert len({r["task_id"] for r in rows}) == len(rows) == 19
    family_counts = Counter(row["family"] for row in rows)
    assert family_counts == {"H1_MAIN_19": 12, "H2_MAIN_19": 6, "H4_MAIN_19": 1}
    ordered = sorted(rows, key=lambda r: float(r["paired_p"]))
    holm = 0.
    for rank, row in enumerate(ordered):
        holm = max(holm, min(1., (len(rows) - rank) * float(row["paired_p"])))
        compare(holm, row["Holm_p"])
        assert float(row["CI95_lower"]) > 0 and holm < .05

    status_counts = Counter()
    for row in read_csv(data / "coverage.csv"):
        status_counts[row["status"]] += int(row["tasks"])
    provenance = json.loads((data / "provenance.json").read_text(encoding="utf-8"))
    assert status_counts == provenance["task_status_counts"]
    assert status_counts.total() == provenance["tasks"] == 13343
    assert provenance["registered_exclusions"] == 23
    assert provenance["protocol_sha256"].startswith("ec4f6e51b7f8")
    for row in read_csv(fig / "Fig5_H1.csv"):
        compare(float(row["comparator_MAE"]) - float(row["A3_MAE"]), row["difference"])
    h3 = read_csv(fig / "FigS3_H3.csv")
    assert len(h3) == 6
    for row in h3:
        numerator = float(row["augmented_LR_AUROC"]) - float(row["summary_LR_AUROC"])
        denominator = float(row["A3_AUROC"]) - float(row["summary_LR_AUROC"])
        compare(numerator, row["numerator"])
        compare(denominator, row["denominator"])
        compare(numerator / denominator, row["ratio"])
        assert float(row["denominator_lower95"]) > 0

    h45 = json.loads((data / "H4_H5.json").read_text(encoding="utf-8"))
    h4, h5 = h45["H4"], h45["H5"]
    compare(h4["a3_top10_case_coverage"] - h4["clinical_top10_case_coverage"], h4["difference"])
    assert h5["reference"] == "Summary-LR" and h5["pass"] is False
    landmark = {(r["endpoint"], int(r["landmark"]), r["model"]): float(r["AUROC"])
                for r in read_csv(fig / "Fig4_landmarks.csv")}
    for endpoint, points in h5["separate_endpoint_delta_by_week"].items():
        for week, value in points.items():
            compare(landmark[endpoint, int(week), "A3"] - landmark[endpoint, int(week), "Summary-LR"],
                    value)
    weeks = [int(week) for week in h5["delta_by_week"]]
    values = list(h5["delta_by_week"].values())
    slope = sum((week - fmean(weeks)) * (value - fmean(values))
                for week, value in zip(weeks, values, strict=True)) / sum(
                    (week - fmean(weeks)) ** 2 for week in weeks)
    compare(slope, h5["point_slope_per_week"])
    p3 = read_csv(data / "p3_intersections.csv")
    assert len(p3) == 24 and sum(r["paired"] == "True" for r in p3) == 12
    assert all((r["left"], r["right"]) in {("D2", "D3"), ("D3", "D4")}
               for r in p3 if r["paired"] == "True")
    curve_rows = 0
    thresholds = {}
    with (data / "decision_curves.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["task_id"], row["scope"])
            thresholds.setdefault(key, set()).add(round(float(row["threshold"]), 2))
            curve_rows += 1
    expected = {i / 100 for i in range(1, 21)}
    assert all(value == expected for value in thresholds.values())
    assert curve_rows == len(thresholds) * 20
    return {"registered_tasks": status_counts.total(), "Holm_tests_verified": len(rows),
            "H3_ratios_verified": len(h3), "P3_intersections_verified": len(p3),
            "decision_curve_points_verified": curve_rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "aggregate_data")
    args = parser.parse_args()
    print(json.dumps(verify(args.data), indent=2))


if __name__ == "__main__":
    main()
