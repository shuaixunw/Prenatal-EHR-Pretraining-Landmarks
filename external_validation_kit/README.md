# External validation kit

This package prepares a new site to evaluate fixed main-grid encoder probes on its own records. It includes the feature catalog, original encoder architecture, fixed prediction and local scoring commands, and an entirely synthetic example. It provides a defined path for evaluating A0–A4 large-encoder probes at the registered landmarks. Classical or other model panels can enter the local scoring command when produced under the same locked row and fit bindings. Reproducing the full source study additionally requires controlled access to the training data, full preprocessing, model assets, and original task register.

## Site protocol

1. Obtain the local approvals and the frozen assets from their authorized custodians. Use consecutive eligible singleton pregnancies, document the collection interval and patient flow, and separate independent-site evaluation from any local tuning.
2. Agree on the estimands before accessing performance. The suggested initial locked panel is L14 GDM, SGA, and LGA at 10% labels using the original A3, A0, and summary XGBoost fits. Fix the model and matched fit IDs, thresholds, site eligibility, outcomes, confidence intervals, and subgroup report. Predefine how site-specific unmappable fields will be documented.
3. Complete `site_mapping_template.csv` for all 79 predictors. The local clinical and engineering leads must verify units, exact meaning of binary variables, provenance of LMP/CRL, report versus measurement availability, same-day collapse, and whether a measurement was observable when predicting. The template omits original institution-specific source paths and clinical records.
4. Use the same clock priority and landmark definition as the Supplementary Methods. For the main dynamic view, collapse each site pregnancy/indicator/measurement-day group to the median of eligible raw values. Use the latest constituent report clock. Preserve canonical units, and do not manufacture a report time or clip values to the audit ranges. The fixed predictor uses events with both clocks before the cutoff and the most recent 292 eligible observations.
5. Build the outcome-specific risk mask independently of inference. Retain ineligible rows as ordinal placeholders without binary outcome. GDM requires same-day complete OGTT with the fixed timing window, prior-diagnosis exclusion, and overt-diabetes rule. SGA/LGA use the original sex- and week-specific Chinese birth-weight reference in the primary analysis. Any alternate local standard is a separately labeled sensitivity analysis. Match the original phenotypes for sPTB and HDP if included. Clinicians should review the mapping and uncertainty in the site's coding.
6. Bind `cohort.csv` and the outcome file to one locally stored ordinal map before prediction. Keep mother and pregnancy linkage, site files, and predictions in authorized local storage. Check alignment against the same local map before running the score command. Ordinals are generated for the task and must never be derived from a clinical identifier. Use a separate anonymized mother key for clustered uncertainty.
7. Report eligibility, missingness, coverage, prevalence, discrimination, calibration, decision curves, and threshold transfer. Keep ranked 10% referral separate from actual referral at a frozen threshold. Apply the site's complementary suppression review before releasing any aggregate across overlapping groups. A site adaptation or recalibration requires a separately declared design and evaluation cohort.

## Run locally

Use Python 3.12 with `requirements.txt`. CUDA is optional. The CPU smoke check verifies the pipeline on synthetic rows. Confirm numerical parity at the intended site/device before a clinical run. GPU arithmetic may differ slightly from CPU.

```sh
python -B smoke_test.py
python -B fixed_predict.py --site /path/to/private/features --manifest /path/to/approved_assets/manifest.json --output /path/to/private/predictions.npz --device cpu
python -B score_site.py --predictions /path/to/private/predictions.npz --outcomes /path/to/private/outcomes.csv --output /path/to/review/aggregate.json
```

To compare two locked panels, add `--reference /path/to/private/reference.npz` to scoring. The arrays must have the same cohort order, endpoint, landmark, and matched fit keys. The scorer resamples mothers 2,000 times with seed 6203, computes fit-level AUROC differences, and returns the mean paired difference and nominal interval. It uses a fixed tie seed for ranking. Calibration diagnostics are calculated when at least 100 mothers and 20 pregnancies in each class support fitting. Subgroups can be run with independently frozen eligibility masks and require disclosure review across outputs.

## Files and required authorizations

| File | Contract |
|---|---|
| `cohort.csv` | One column, `evaluation_row`. Contiguous integers from zero in the frozen order. |
| `dynamic.csv` | `evaluation_row,feature_index,measurement_ga_day,available_ga_day,value`. Finite canonical values, at most one value per ordinal, feature, and measurement day. |
| `static.csv` | `evaluation_row,feature_index,available_ga_day,value`. At most one entry per ordinal and feature. Leave unknown or unmappable values absent. |
| `outcomes.csv` | `evaluation_row,mother_key,endpoint,landmark,eligible,outcome`. Held locally and used only by the scorer. One row for each original ordinal. `outcome` is empty when `eligible=0`. |
| `manifest.json` | Use the supplied manifest schema. Paths are relative to the authorized assets directory, with SHA-256 for each referenced file. Use the original checkpoint for A1–A4 or the original seed and software stack for A0. The investigators supply the frozen standardization and numerical probes. |
| Numeric probe NPZ | `parameters` shape `(fits,3,1024)`, ordered as development mean, development scale, coefficient. Also `intercept`, Unicode `fit_id`, and val_tune `threshold`, each length `fits`. Obtain them under approved model access. |
| Prediction NPZ | Float probabilities in original cohort and matched-fit order, Unicode fit IDs, thresholds, endpoint, and landmark. External comparator adapters can produce the same schema. It remains a local row-level file. |

The package includes only synthetic rows and aggregate outputs. Weight access, frozen asset redistribution, local source mapping, and any clinical use require the corresponding approvals.
