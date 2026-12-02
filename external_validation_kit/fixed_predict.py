"""Score landmark features with one authorized frozen encoder and numeric probes."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

LANDMARKS = (14, 20, 24, 28)
ENDPOINTS = ("GDM", "SGA", "LGA", "sPTB37", "sPTB34", "HDP")
SCHEMAS = {
    "cohort.csv": ("evaluation_row",),
    "dynamic.csv": ("evaluation_row", "feature_index", "measurement_ga_day", "available_ga_day", "value"),
    "static.csv": ("evaluation_row", "feature_index", "available_ga_day", "value"),
}


def read_csv(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != fields:
            raise ValueError(f"Unexpected column schema in {path.name}")
        rows = list(reader)
        if any(None in row or any(value is None for value in row.values()) for row in rows):
            raise ValueError(f"Malformed row in {path.name}")
        return rows


def read_site(site):
    cohort = read_csv(site / "cohort.csv", SCHEMAS["cohort.csv"])
    if not cohort or [int(row["evaluation_row"]) for row in cohort] != list(range(len(cohort))):
        raise ValueError("Cohort ordinals must be consecutive and ordered from zero")
    tables = {}
    for kind, width in (("dynamic", 52), ("static", 27)):
        filename = f"{kind}.csv"
        data = defaultdict(list)
        seen = set()
        for row in read_csv(site / filename, SCHEMAS[filename]):
            ordinal, fid = int(row["evaluation_row"]), int(row["feature_index"])
            if not (0 <= ordinal < len(cohort) and 0 <= fid < width):
                raise ValueError(f"Out-of-range row or feature in {filename}")
            known, value = float(row["available_ga_day"]), float(row["value"])
            measure = float(row["measurement_ga_day"]) if kind == "dynamic" else known
            if not all(map(math.isfinite, (known, value, measure))) or known < measure:
                raise ValueError(f"Nonfinite value or invalid clock in {filename}")
            key = (ordinal, fid, measure) if kind == "dynamic" else (ordinal, fid)
            if key in seen:
                raise ValueError(f"Duplicate feature clock in {filename}")
            seen.add(key)
            data[ordinal].append((fid, measure, known, value))
        tables[kind] = data
    return len(cohort), tables["dynamic"], tables["static"]


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def resolve_asset(root, entry):
    path = (root / entry["file"]).resolve(strict=True)
    if not path.is_file() or not path.is_relative_to(root) or digest(path) != entry["sha256"]:
        raise ValueError("Frozen asset path or digest mismatch")
    return path


def scaling(path):
    stats = json.loads(path.read_text(encoding="utf-8"))
    if stats["fit_years"] != [2019, 2020, 2021]:
        raise ValueError("Expected the frozen development scaler")
    with (Path(__file__).resolve().parent / "feature_catalog.csv").open(encoding="utf-8", newline="") as stream:
        catalog = list(csv.DictReader(stream))
    result = {}
    for kind, width, field in (("dynamic", 52, "feature_id"), ("static", 27, "feature")):
        names = [r["feature_id"] for r in catalog if r["kind"] == kind]
        entries = sorted(stats[kind], key=lambda row: row["feature_index"])
        if ([r["feature_index"] for r in entries] != list(range(width))
                or [r[field] for r in entries] != names):
            raise ValueError("Frozen scaler does not match the feature catalog")
        means = np.asarray([r["mean"] for r in entries], dtype=np.float64)
        scales = np.asarray([r["sd"] for r in entries], dtype=np.float64)
        if not np.isfinite(means).all() or not np.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError("Invalid development scaler")
        result[kind] = (means, scales)
    return result


def batch_inputs(ids, dynamic, static, cut, scale):
    histories = [
        sorted((row for row in dynamic.get(i, ()) if row[1] < cut and row[2] < cut),
               key=lambda row: (row[2], row[0]))[-292:]
        for i in ids
    ]
    longest = max(map(len, histories))
    width = next(n for n in (64, 128, 192, 256, 320) if n >= 28 + longest)
    shape = (len(ids), width)
    tokens = np.zeros(shape, dtype=np.int64)
    value = np.zeros(shape, dtype=np.float32)
    measure = np.zeros_like(value)
    known = np.zeros_like(value)
    tokens[:, 0] = 1
    tokens[:, 1:28] = 4
    smu, ssd = scale["static"]
    dmu, dsd = scale["dynamic"]
    for pos, (i, history) in enumerate(zip(ids, histories)):
        for fid, _, available, raw in static.get(i, ()):
            if available < cut:
                tokens[pos, fid + 1] = fid + 5
                value[pos, fid + 1] = (raw - smu[fid]) / ssd[fid]
                measure[pos, fid + 1] = known[pos, fid + 1] = available
        for j, (fid, sample, available, raw) in enumerate(history, 28):
            tokens[pos, j] = fid + 32
            value[pos, j] = (raw - dmu[fid]) / dsd[fid]
            measure[pos, j], known[pos, j] = sample, available
    if not all(np.isfinite(arr).all() for arr in (value, measure, known)):
        raise ValueError("Feature or clock overflow in the frozen representation")
    return tokens, value, measure, known, tokens != 0


def encode(model, batch):
    import torch

    tokens, values, measure, available, valid = batch
    x = model.token(tokens) + model.value(values[..., None]) + model.time(
        torch.stack((measure, available), -1) / 280
    )
    for layer in model.blocks:
        x = layer(x, measure, valid)
    x = model.norm(x)
    history = valid & (tokens >= 5)
    mean = (x * history[..., None]).sum(1) / history.sum(1).clamp_min(1)[..., None]
    return torch.cat((x[:, 0], mean), -1)


def probability(representations, params, intercept):
    from scipy.special import expit

    x = np.asarray(representations, dtype=np.float64)
    if (x.ndim != 2 or params.shape != (len(intercept), 3, x.shape[1])
            or not len(intercept) or not all(np.isfinite(v).all() for v in (x, params, intercept))
            or (params[:, 1] <= 0).any()):
        raise ValueError("Invalid representation or numeric probe parameters")
    return np.column_stack([expit(((x - mu) / sd) @ coef + b)
                            for (mu, sd, coef), b in zip(params, intercept, strict=True)])


def predict(site, manifest_path, output, device):
    import torch
    from a3_model import EngineeringA3

    if output.suffix.lower() != ".npz" or output.exists():
        raise ValueError("Choose a new private .npz output path")
    root = manifest_path.resolve().parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest["schema"] != "v025_external_main_probe_v1" or manifest["architecture"] != "large"
            or manifest["endpoint"] not in ENDPOINTS or manifest["landmark"] not in LANDMARKS
            or manifest["arm"] not in {"A0", "A1", "A2", "A3", "A4"}
            or manifest["seed"] not in {1101, 2202, 3303}):
        raise ValueError("Unknown fixed model or task specification")
    scale = scaling(resolve_asset(root, manifest["standardization"]))
    with np.load(resolve_asset(root, manifest["probe_panel"]), allow_pickle=False) as asset:
        if set(asset.files) != {"parameters", "intercept", "fit_id", "threshold"}:
            raise ValueError("Invalid numeric head archive schema")
        params, intercept = asset["parameters"], asset["intercept"]
        fit_ids, thresholds = asset["fit_id"], asset["threshold"]
    if (params.shape != (len(fit_ids), 3, 1024) or intercept.shape != (len(fit_ids),)
            or fit_ids.dtype.kind != "U" or fit_ids.ndim != 1 or len(set(fit_ids)) != len(fit_ids)
            or thresholds.shape != (len(fit_ids),)
            or not np.isfinite(thresholds).all() or (thresholds < 0).any() or (thresholds > 1).any()):
        raise ValueError("Invalid numeric head binding")
    n, dynamic, static = read_site(site)
    torch.set_num_threads(1)
    torch.manual_seed(manifest["seed"])
    model = EngineeringA3()
    if manifest["arm"] != "A0":
        path = resolve_asset(root, manifest["checkpoint"])
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"], strict=True)
    elif manifest.get("checkpoint") is not None:
        raise ValueError("A0 requires seed-bound random initialization")
    torch.backends.cuda.matmul.allow_tf32 = device == "cuda"
    model = model.to(device).eval().requires_grad_(False)
    risks = np.empty((n, len(fit_ids)), dtype=np.float64)
    with torch.inference_mode():
        for lower in range(0, n, 64):
            upper = min(lower + 64, n)
            batch = batch_inputs(range(lower, upper), dynamic, static, manifest["landmark"] * 7, scale)
            encoded = encode(model, tuple(torch.as_tensor(array, device=device) for array in batch))
            risks[lower:upper] = probability(encoded.cpu().numpy(), params, intercept)
    with output.open("xb") as stream:
        np.savez_compressed(stream, probability=risks, fit_id=fit_ids, threshold=thresholds,
                            endpoint=manifest["endpoint"], landmark=manifest["landmark"])
    print(json.dumps({"status": "FIXED_PREDICTIONS_SAVED_LOCALLY", "fits": len(fit_ids)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    predict(args.site, args.manifest, args.output, args.device)


if __name__ == "__main__":
    main()
