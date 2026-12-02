import argparse
import json
import os
import sys
import types
from pathlib import Path
import numpy as np
import pandas as pd

_orig_series_to_numpy = pd.Series.to_numpy
def _writable_to_numpy(self, dtype=None, copy=True, na_value=pd.api.extensions.no_default, **kwargs):
    arr = _orig_series_to_numpy(self, dtype=dtype, copy=copy, na_value=na_value, **kwargs)
    return arr.copy() if not arr.flags.writeable else arr
pd.Series.to_numpy = _writable_to_numpy

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

parser = argparse.ArgumentParser(description="Compute paired mother-cluster bootstrap contrasts for Clinical-Risk-Glycemia-LR on locked 2023 predictions.")
parser.add_argument("--workspace-root", type=Path, required=True, help="Path to authorized local evaluation workspace.")
parser.add_argument("--locked-h4-json", type=Path, required=True, help="Path to locked H4_H5.json for exact parity verification.")
parser.add_argument("--output", type=Path, required=True, help="Output path for exploratory_glycemia_contrast.json.")
args = parser.parse_args()

supp = args.workspace_root
s6_scripts = supp / "nc_stages" / "plans" / "jamia_checklist_v1" / "s6_preparation_v1" / "scripts"
s5_scripts = supp / "nc_stages" / "stages" / "S5" / "scripts"
s1_scripts = supp / "nc_stages" / "stages" / "S1" / "scripts"
s2_scripts = supp / "nc_stages" / "stages" / "S3" / "runs" / "l4_resume_20261021" / "scripts"

sys.path[:0] = [str(s6_scripts), str(s5_scripts), str(s1_scripts), str(s2_scripts)]

from local_common import C, R, ROOT, S5, read
from s6b_inference_views import inputs as inference_inputs
from s6b_local_views import LocalViews
from s6b_p3_views import functions
from s6b_probability_store import FrozenProbabilityStore
from s6b_scoring_inputs import ScoringInputs
from s6b_trajectory import FrozenTrajectory
from s6b_aligned_scoring import risk_rows, align_probabilities
from s6_confirmatory_metrics import h4_rank_budget, cluster_index, panel, mother_weights, inference

def general_rank_budget(y, left_probs, right_probs, mothers, universe, anonymous_tie_key):
    y = np.asarray(y)
    i, n = cluster_index(mothers, universe, len(y))
    tie = np.asarray(anonymous_tie_key)
    a, b = panel(left_probs, len(y)), panel(right_probs, len(y))
    order_a = np.array([np.lexsort((tie, -p)) for p in a])
    order_b = np.array([np.lexsort((tie, -p)) for p in b])
    def cover(order, w, k, positive):
        sorted_w = w[order]
        prior = np.cumsum(sorted_w, axis=1) - sorted_w
        used = np.minimum(sorted_w, np.maximum(k - prior, 0))
        return float(np.mean(np.sum(used * y[order], axis=1) / positive))
    def estimate(multiplicity):
        w = multiplicity[i]; positive = int(w @ y); total = int(w.sum())
        if not 0 < positive < total:
            return np.nan, np.nan
        budget = (total + 9) // 10
        return cover(order_a, w, budget, positive), cover(order_b, w, budget, positive)
    pa, pb = estimate(np.ones(n, dtype=int))
    draws = [aa - bb for aa, bb in (estimate(w) for w in mother_weights(n))]
    res = inference(pa - pb, draws)
    res.update(left_top10_case_coverage=pa, right_top10_case_coverage=pb,
               replicates=2000, seed=6203, tie_seed=6204)
    return res
from locked_scoring_executor import mean_auc_contrast
from frozen_labels import BLOBS

release = R / "step11_release_v1"
approval = read(release / "S6B_FINAL_PRODUCTION_LOCK.json")
scope = read(release / "S6_B_BUDGET_AND_INPUT_APPROVAL.json")
candidate = release / "private/input_candidate_v1"
archive = candidate / "s6b_2023_inference_features_v1.zip"
work = release / "private/production_transaction_v1"

cloud = read(work / "fixed_predictions/ACCEPTED_ALL_FIXED_PREDICTIONS.json")
dataset = inference_inputs(archive)
recovered = FrozenProbabilityStore(
    work / "fixed_predictions",
    approval["L4_jobs"],
    cloud["receipts"],
    len(dataset[0]),
    scope["test_input_binding_sha256"],
)

s1root = ROOT / "nc_stages/stages/S1"
rules = types.ModuleType("frozen_s2")
exec(compile(BLOBS["label_rules_s2_v1.py"], "frozen_s2", "exec"), rules.__dict__)

derived = pd.read_parquet(work / "private_2023_outcomes.parquet")
cohort = (
    pd.read_parquet(s1root / "local/sealed_test_pack/cohort_metadata.parquet", filters=[("year", "==", 2023)])
    .sort_values("pregnancy_seq")
    .reset_index(drop=True)
)
stage1 = pd.read_parquet(work / "private_2023_s1_outcomes.parquet")
row_mapping = pd.read_parquet(candidate / "local_only_evaluation_row_mapping.parquet")
feature_matrix = functions(S5 / "scripts/prepare_development.py", ("feature_matrix",), {"np": np, "pd": pd})["feature_matrix"]
names = [item["feature_id"] for item in dataset[3]["dynamic"]["features"]]

views = LocalViews(
    dataset, cohort, stage1, derived, row_mapping, feature_matrix,
    rules.refine, FrozenTrajectory(ROOT / "nc_stages/stages/S3", names),
)

config = release / "config"
registry = read(C / "s7s8_reduced_rehearsal_v1/config/FINAL_ANALYSIS_REGISTRY_UNCHANGED.json")["tasks"]
tasks = {row["task_id"]: row for row in registry}
size = read(config / "SIZE_FROZEN_MODEL_BINDINGS.json")
bindings = {
    "main_ft": read(config / "MAIN_FT_FROZEN_MODEL_BINDINGS.json")["bindings"],
    "paired": read(config / "AUROC_PANEL_BINDINGS.json"),
    "sensitivity": read(config / "SENSITIVITY_FROZEN_ROUTES.json")["bindings"],
    "p3": {row["task_id"]: row for row in read(config / "P3_FROZEN_MODEL_BINDINGS.json")["bindings"]},
    "size": {row["task_id"]: row for row in size["comparisons"]},
    "size_index": size,
}
propensity = read(R / "reports/PROPENSITY_PARAMETERS_COMPLETE.json")["cells"]

scoring_inputs = ScoringInputs(ROOT, R, views, recovered, tasks, bindings, None, None, propensity)
universe = np.unique(views.cohort.mother_seq)
ordinals = np.arange(len(views.cohort))
rows, y = risk_rows(views.cohort, scoring_inputs.labels("main"), None, "GDM", 14, "H4_MAIN_19", "main", names)
mothers_r = views.cohort.mother_seq.to_numpy()[rows]
tie = np.random.default_rng(6204).permutation(len(rows))

h4_panel = bindings["paired"]["H4_rank_budget_panel"]
print("H4 panel keys:", h4_panel)

def probs_for_keys(keys):
    return [align_probabilities(ordinals, ordinals, scoring_inputs.probability(k))[rows] for k in keys]

# 1. Sanity check: reproduce locked H4 exactly
a3_10_keys = h4_panel["a3"]
clin_10_keys = h4_panel["clinical"]
h4_repro = h4_rank_budget(y[rows], probs_for_keys(a3_10_keys), probs_for_keys(clin_10_keys), mothers_r, universe, tie)

locked_h4 = json.loads(args.locked_h4_json.read_text(encoding="utf-8"))["H4"]
print("Reproduced H4:", h4_repro)
print("Locked H4    :", locked_h4)
assert np.isclose(h4_repro["difference"], locked_h4["difference"], atol=1e-15), "H4 diff mismatch!"
assert np.allclose(h4_repro["CI95"], locked_h4["CI95"], atol=1e-15), "H4 CI95 mismatch!"
print("EXACT 15-DECIMAL MATCH ON H4 CONFIRMED!")

# 2. Find Clinical-Risk-Glycemia-LR keys in main_ft bindings
gly_10_keys = [f"REFERENCE__main__Clinical-Risk-Glycemia-LR_GDM_L14_f0.1_s{s}" for s in range(4101, 4106)]
for k in gly_10_keys:
    assert k in bindings["main_ft"], f"Missing key {k}"

# Exploratory H4-style top-10% coverage contrast: A3 vs Clinical-Risk-Glycemia-LR (10% labels) — uses exact h4_rank_budget (15 vs 5)!
a3_vs_gly_cov_10 = h4_rank_budget(y[rows], probs_for_keys(a3_10_keys), probs_for_keys(gly_10_keys), mothers_r, universe, tie)
# Also Clinical-Risk-Glycemia-LR vs Clinical-Risk-LR (10% labels — 5 vs 5)
gly_vs_clin_cov_10 = general_rank_budget(y[rows], probs_for_keys(gly_10_keys), probs_for_keys(clin_10_keys), mothers_r, universe, tie)

# Exploratory AUROC contrast: A3 vs Clinical-Risk-Glycemia-LR (10% labels — 15 matched pairs: 3 encoder seeds x 5 subsample seeds)
a3_10_paired = []
gly_10_paired = []
for s_enc in (1101, 2202, 3303):
    for s_sub in range(4101, 4106):
        ak = next(k for k in a3_10_keys if str(s_enc) in k and f"s{s_sub}" in k)
        gk = f"REFERENCE__main__Clinical-Risk-Glycemia-LR_GDM_L14_f0.1_s{s_sub}"
        a3_10_paired.append(align_probabilities(ordinals, ordinals, scoring_inputs.probability(ak))[rows])
        gly_10_paired.append(align_probabilities(ordinals, ordinals, scoring_inputs.probability(gk))[rows])

a3_vs_gly_auc_10 = mean_auc_contrast(y[rows], a3_10_paired, gly_10_paired, mothers_r, universe)

# Also check 100% labels (f1 — 3 A3 fits vs 1 Glycemia fit)
a3_100_keys = sorted([k for k in bindings["main_ft"] if "A3" in k and "GDM" in k and "L14" in k and "_f1_" in k and "A3+" not in k])
gly_100_keys = ["REFERENCE__main__Clinical-Risk-Glycemia-LR_GDM_L14_f1_s4101"]
print("100% keys:", a3_100_keys, gly_100_keys)
a3_vs_gly_cov_100 = general_rank_budget(y[rows], probs_for_keys(a3_100_keys), probs_for_keys(gly_100_keys), mothers_r, universe, tie)
a3_vs_gly_auc_100 = mean_auc_contrast(
    y[rows],
    probs_for_keys(a3_100_keys),
    probs_for_keys(gly_100_keys * len(a3_100_keys)),
    mothers_r,
    universe,
)

out_data = {
    "sanity_check_H4_exact_match": True,
    "risk_set_n": int(len(rows)),
    "risk_set_events": int(y[rows].sum()),
    "mother_universe_n": int(len(universe)),
    "bootstrap_seed": 6203,
    "tie_seed": 6204,
    "replicates": 2000,
    "f0.1_top10_coverage_A3_vs_GlycemiaLR": a3_vs_gly_cov_10,
    "f0.1_top10_coverage_GlycemiaLR_vs_ClinicalLR": gly_vs_clin_cov_10,
    "f0.1_AUROC_A3_vs_GlycemiaLR": a3_vs_gly_auc_10,
    "f1.0_top10_coverage_A3_vs_GlycemiaLR": a3_vs_gly_cov_100,
    "f1.0_AUROC_A3_vs_GlycemiaLR": a3_vs_gly_auc_100,
}

out_path = args.output
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(out_data, indent=2) + "\n", encoding="utf-8")
print("=== RESULTS ===")
print(json.dumps(out_data, indent=2))
scoring_inputs.close()
