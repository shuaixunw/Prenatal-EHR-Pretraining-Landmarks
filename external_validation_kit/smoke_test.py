"""Exercise the frozen prediction interface with dynamically generated synthetic features and outcomes."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fixed_predict import batch_inputs, digest, predict, read_site
from score_site import load_panel, paired_auc, score


HERE = Path(__file__).resolve().parent


def synthetic_scaler():
    with (HERE / "feature_catalog.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {"fit_years": [2019, 2020, 2021], **{
        kind: [{"feature_index": int(r["feature_index"]), field: r["feature_id"], "mean": 0., "sd": 1.}
               for r in rows if r["kind"] == kind]
        for kind, field in (("dynamic", "feature_id"), ("static", "feature"))
    }}


def _write_csv(path: Path, header: tuple, rows: list[tuple]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def create_synthetic_site(site: Path) -> None:
    site.mkdir(parents=True, exist_ok=True)
    _write_csv(site / "cohort.csv", ("evaluation_row",), [(i,) for i in range(12)])
    _write_csv(
        site / "dynamic.csv",
        ("evaluation_row", "feature_index", "measurement_ga_day", "available_ga_day", "value"),
        [(0, 0, 90, 97, 100), (0, 0, 91, 98, 120), (0, 0, 98, 99, 130)]
        + [(i, 0, 90, 95, 100 + i) for i in range(1, 11)],
    )
    _write_csv(
        site / "static.csv",
        ("evaluation_row", "feature_index", "available_ga_day", "value"),
        [(i, 0, 75, 28 + i % 5) for i in range(11)],
    )
    _write_csv(
        site / "outcomes.csv",
        ("evaluation_row", "mother_key", "endpoint", "landmark", "eligible", "outcome"),
        [(i, f"synthetic_mother_{i // 2}", "GDM", 14, 1, i % 2) for i in range(12)],
    )


def main():
    with TemporaryDirectory(prefix="v025_synthetic_") as location:
        path = Path(location)
        site = path / "synthetic_site"
        create_synthetic_site(site)

        n, dynamic, static = read_site(site)
        unit = {"dynamic": (np.zeros(52), np.ones(52)), "static": (np.zeros(27), np.ones(27))}
        token, values, measurement, available, valid = batch_inputs(range(n), dynamic, static, 98, unit)
        assert (available[valid & (token >= 5)] < 98).all()
        assert (measurement[valid & (token >= 5)] < 98).all()
        assert list(token[0, :30])[-2:] == [32, 0]
        assert values[0, 28] == 100.
        assert not np.any(token[-1, 1:] >= 5)

        scaler = path / "scaler.json"
        scaler.write_text(json.dumps(synthetic_scaler()), encoding="utf-8")
        probes = path / "probe.npz"
        params = np.zeros((1, 3, 1024), dtype=np.float64)
        params[0, 1] = 1.
        params[0, 2, :16] = .1
        np.savez(probes, parameters=params, intercept=np.array([0.]),
                 fit_id=np.array(["synthetic_fit"]), threshold=np.array([.5]))
        config = path / "manifest.json"
        config.write_text(json.dumps({
            "schema": "v025_external_main_probe_v1", "architecture": "large", "arm": "A0",
            "seed": 1101, "endpoint": "GDM", "landmark": 14, "checkpoint": None,
            "standardization": {"file": scaler.name, "sha256": digest(scaler)},
            "probe_panel": {"file": probes.name, "sha256": digest(probes)},
        }), encoding="utf-8")
        prediction = path / "prediction.npz"
        predict(site, config, prediction, "cpu")
        probabilities, ids, _, endpoint, landmark = load_panel(prediction)
        assert probabilities.shape == (n, 1) and (endpoint, landmark) == ("GDM", 14)
        assert list(ids) == ["synthetic_fit"]
        result = score(prediction, site / "outcomes.csv", path / "aggregate.json")
        assert result["status"] == "PASS" and result["events"] == 6 and len(result["fits"][0]["DCA"]) == 20
        assert result["fits"][0]["calibration_slope"] is None
        y = np.array([0, 1] * 6)
        constant = np.full((len(y), 1), .5)
        paired = paired_auc(y, y[:, None], constant, np.arange(len(y)) // 2, replicates=20)
        assert paired["difference"] == .5 and paired["nominal_CI95"] == [.5, .5]
        outcome_text = (site / "outcomes.csv").read_text(encoding="utf-8")
        bad = path / "one_class.csv"
        bad.write_text(outcome_text.replace(",1,1\n", ",1,0\n"), encoding="utf-8")
        suppressed = score(prediction, bad, path / "suppressed.json")
        assert suppressed["status"] == "SUPPRESSED" and "events" not in suppressed
    print("Synthetic clock, inference, outcome alignment, DCA, pairing, and suppression checks passed.")


if __name__ == "__main__":
    main()
