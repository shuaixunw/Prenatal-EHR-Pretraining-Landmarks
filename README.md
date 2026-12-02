# Learning from Sparse Early Histories: Pretraining Objectives, Tabular Baselines, and Evaluation Landmarks for Prenatal Risk Prediction

Official analysis codebase and external validation specification for the study:

> **Learning from sparse early histories: pretraining objectives, tabular baselines, and evaluation landmarks for prenatal risk prediction**

---

## Overview

Routine prenatal care relies on low-frequency laboratory and ultrasound measurements collected across scheduled visits, leaving early-pregnancy clinical histories sparse. This repository provides the complete analytical pipeline comparing two routes around sparse early histories:

1. **Self-supervised pretraining at fixed early landmarks**: Comparing four self-supervised or auxiliary objectives (`Masked-Encoder`, `DeliveryGA-Encoder`, `Trajectory-Encoder`, and `NextEvent-Encoder`) within a shared 8-layer Transformer backbone (27.2M parameters) against a seed-matched `Random-Encoder` and tuned classical baselines (`Static-LR`, `Summary-LR`, `Summary-XGBoost`, `Clinical-Risk-LR`, and `Clinical-Risk-Glycemia-LR`) across 1%–100% of downstream fitting labels.
2. **Prediction timing and evaluation protocols**: Quantifying how discrimination evolves across fixed gestational landmarks (14, 20, 24, and 28 weeks) under strict measurement- and report-time availability rules, and decomposing the difference between fixed early-pregnancy landmarks and retrospective pre-delivery evaluations (`Protocols P1–P5`).

### Data Privacy Notice

In accordance with institutional ethics regulations and patient privacy protections, **no individual-level clinical records, patient identifiers, or cohort empirical tables are included in this repository**. De-identified aggregate results and figure source tables accompany the manuscript and Supplementary Material. The `external_validation_kit/` directory provides the canonical 79-predictor catalog, site-mapping template, frozen inference/scoring scripts, and a standalone synthetic-data verification suite.

---

## Repository Structure

```text
.
├── 01_preprocessing_and_clock/        # Stage 1: Hierarchical gestational clock, unit harmonization & cohort assembly
│   ├── apply_clinical_clock.py        # 3-tier prenatal LMP / CRL / admission gestational dating hierarchy
│   ├── clock_review.py                # Gestational dating consistency and redating threshold checks
│   ├── cleaning_rules_v2.py           # Quantitative laboratory and ultrasound cleaning rules
│   ├── static_unit_rules.py           # Anthropometric and static maternal unit harmonization
│   ├── text_rules_s1.py               # Structured/text diagnosis extraction for obstetric phenotypes
│   ├── label_rules_s1_v3.py           # Stage 1 baseline outcome derivation rules
│   ├── build_development_static.py    # 27 static maternal feature construction with source-time tracking
│   ├── build_development_dynamic_v2.py# 52 longitudinal indicator construction (same-day median + latest report clock)
│   ├── build_development_labels_v3.py # Outcome label table builder
│   ├── build_train_pack_v2.py         # Development/validation feature pack assembly & standardization
│   ├── validate_train_pack.py         # Schema, temporal boundary, and leakage checks on training packs
│   ├── seal_test_pack_isolated.py     # Isolated temporal evaluation feature-pack preparation
│   ├── export_participant_reporting.py# Cohort baseline & landmark risk-set denominator extraction
│   └── s1_common.py                   # Shared Stage 1 utilities
│
├── 02_phenotypes_and_protocol/        # Stage 2: Endpoint definitions, birth-weight references & protocol checks
│   ├── label_rules_s2_v1.py           # Primary & sensitivity GDM (24+0–28+0w OGTT), sPTB, and HDP definitions
│   ├── growth_rules_s2_v1.py          # Sex- and week-specific SGA/LGA rules (Chinese & INTERGROWTH-21st standards)
│   ├── frozen_labels.py               # SHA-256 verified wrapper linking Stage 2 phenotype and growth rules
│   ├── build_growth_labels.py         # Birth-weight percentile outcome builder
│   ├── analyze_development.py         # Development-only indicator coverage and phenotype concordance checks
│   ├── build_protocol_v2.py           # Preregistered statistical analysis plan generator
│   ├── validate_protocol_v2.py        # Pre-freeze protocol completeness and task-registry validator
│   └── s2_common.py                   # Shared Stage 2 utilities
│
├── 03_pretraining_and_baselines/      # Stages 3–5: Shared Transformer, 5 encoder arms, fine-tuning & baselines
│   ├── a3_model.py                    # Shared 8-layer Transformer architecture & quantile forecast head
│   ├── arm_models.py                  # Masked, DeliveryGA, Trajectory, Trajectory-OGTT, and NextEvent heads
│   ├── full_stream.py                 # Gestational prefix sampling (days 56–252) and token stream builder
│   ├── gpu_pipeline.py                # Mixed-precision training loop, time-decay attention & batching
│   ├── real_pipeline.py               # Longitudinal pack loader and future indicator-day query sampler
│   ├── train_arm.py                   # Matched 30-epoch (23,220-step) pretraining driver across seeds
│   ├── cache_representations_cloud.py # Frozen 1,024-d (summary + history mean) representation extractor
│   ├── size_worker.py                 # Model-size scaling (4-layer/256-d and 6-layer/384-d backbones)
│   ├── s6b_size_model.py              # Inference wrapper for smaller encoder backbones
│   ├── exact_encoder.py               # Deterministic encoder forward-pass utilities
│   ├── optim_math.py                  # AdamW cosine-decay warmup scheduler specification
│   ├── scientific_step.py             # Objective-specific loss computation step
│   ├── finetune_original.py           # Mother-stratified subsampling & end-to-end fine-tuning helpers
│   ├── finetune_s5.py                 # Full-FT vs Scratch-FT training and validation selection
│   ├── prepare_development.py         # 807 longitudinal summary feature engineering & matched label draws
│   ├── classical_s5.py                # Static-LR, Summary-LR, Summary-XGBoost, Clinical-Risk(-Glycemia)-LR
│   ├── frozen_probes_s5.py            # L2-regularized logistic probes on frozen encoder representations
│   ├── fit_library.py                 # Downstream model fitting & threshold selection routines
│   ├── fit_propensity.py              # Development-fitted OGTT ascertainment propensity weighting (R07)
│   ├── fit_worker.py                  # Parallel downstream fit execution worker
│   ├── population_baselines.py        # Natural cubic quantile splines & EM linear mixed-effects forecasts
│   ├── classical_probes.py            # Stage 3 pilot trajectory comparison probes
│   ├── repair_mixed.py                # Mixed-effects boundary & fallback solver checks
│   └── infer_ac_cpu.py                # Fetal abdominal circumference trajectory inference helper
│
├── 04_locked_evaluation_and_stats/    # Stage 6: Locked 2023 temporal evaluation & bootstrap inference
│   ├── analysis_core.py               # Core AUROC, AUPRC, Brier, calibration, DCA & suppression engine
│   ├── paired_statistics.py           # Mother-cluster bootstrap (2,000 replicates, seed 6203) & slope estimators
│   ├── s6_confirmatory_metrics.py     # 19 confirmatory tests (H1 MAE, H2 AUROC, H4 top-decile GDM coverage) & Holm P
│   ├── evaluate_h5_route.py           # Secondary 14–28-week landmark-trend slope evaluation (H5)
│   ├── locked_scoring_executor.py     # Single-pass locked 2023 task-registry scoring executor
│   ├── locked_transaction.py          # SHA-256 input-binding and write-once transaction guard
│   ├── score_s6b_locked_production.py # Production locked temporal evaluation driver
│   ├── s6b_registered_scoring.py      # Registered main, secondary, fine-tuning, and sensitivity task dispatch
│   ├── s6b_trajectory.py              # 20-, 28-, and 36-week trajectory MAE evaluation
│   ├── s6b_p3_views.py                # Preterm birth evaluation protocol views (Protocols P1–P5)
│   ├── s6b_subgroups.py               # Subgroup calibration diagnostics (R10)
│   ├── r09_panel_adapter.py           # Grouped ±3/±7 gestational-day perturbation adapter (R09)
│   ├── s8_kernels.py                  # Sensitivity kernels for R01–R12 routes
│   ├── compute_glycemia_ci.py         # Exploratory paired bootstrap contrasts vs Clinical-Risk-Glycemia-LR
│   ├── build_aggregates.py            # Aggregate export builder from locked evaluation outputs
│   └── build_reports.py               # Automated supplementary report and table formatter
│
├── 05_posthoc_audits_and_drift/       # Post-evaluation diagnostics, predictor drift & compute accounting
│   ├── audit_summary_lr.py            # Summary-LR convergence & OLS slope heavy-tail variance audit
│   ├── build_drift_cost_v1.py         # Year-by-landmark predictor availability drift & wall-time summaries
│   └── supplement_ft_report_v1.py     # Fine-tuning diagnostic summary exporter
│
├── 06_figures_and_reporting/          # Visualization, release verification & workbook formatting
│   ├── render_figures.py              # Publication figure renderer (SVG, 360-DPI PNG, 600-DPI LZW TIFF)
│   ├── render_route_figures.py        # Two-route manuscript figure layout renderer
│   ├── build_source_data_xlsx.py      # Multi-sheet source_data.xlsx workbook formatter
│   └── verify_release.py              # Mathematical consistency & Holm-adjustment verifier on aggregate exports
│
├── external_validation_kit/           # Standalone external-site validation specification & synthetic test kit
│   ├── README.md                      # Step-by-step external site data contract and execution guide
│   ├── feature_catalog.csv            # Canonical 79-feature index, names, units, and data types (27 static + 52 dynamic)
│   ├── site_mapping_template.csv      # Blank local-to-canonical mapping checklist for external hospitals
│   ├── manifest_example.json          # SHA-256 model & standardization manifest schema
│   ├── a3_model.py                    # Standalone shared Transformer architecture definition
│   ├── fixed_predict.py               # Landmark-censored frozen representation & probability generator
│   ├── score_site.py                  # Paired mother-cluster bootstrap scorer with small-cell suppression
│   └── smoke_test.py                  # End-to-end synthetic verification test (runs on CPU without clinical data)
│
└── tests/
    └── verify_code_repository.py      # Repository integrity test (syntax compilation, data-free check & smoke test)
```

---

## Nomenclature Mapping (Manuscript vs. Internal Registry Codes)

To preserve exact cryptographic provenance against the frozen pre-evaluation task registry, internal task identifiers (`A0–A4`, `H1–H5`, `D1–D5`) map 1-to-1 to the descriptive names used in the manuscript:

| Manuscript Name | Internal Code | Description |
| --- | --- | --- |
| `Random-Encoder` | `A0` | Shared 8-layer Transformer with frozen random weights + L2 logistic probe |
| `Masked-Encoder` | `A1` | Masked value and indicator reconstruction (15% dynamic tokens) |
| `DeliveryGA-Encoder` | `A2` | Masked reconstruction + auxiliary regression of gestational age at delivery |
| `Trajectory-Encoder` | `A3` | Future trajectory quantile forecasting (10th, 50th, 90th percentiles across 16 queries; OGTT excluded) |
| `Trajectory-OGTT-Encoder` | `A3+` | Sensitivity variant of `Trajectory-Encoder` including OGTT glucose targets (`R12`) |
| `NextEvent-Encoder` | `A4` | Autoregressive prediction of next indicator identity, value, and log time gap |
| `Protocols P1–P5` | `D1–D5` | Preterm birth evaluation protocols: `P1` retrospective last pre-delivery measurement; `P2` fixed 20-week landmark; `P3` + report-time cutoff; `P4` + main static-feature timing; `P5` algorithmic sPTB |

---

## Quickstart & Synthetic Verification

Install dependencies (Python 3.10+):

```bash
pip install -r requirements.txt
```

Run the standalone external-validation synthetic smoke test (dynamically generates synthetic longitudinal records in a temporary directory and verifies landmark cutoff filtering, Transformer inference, DCA net benefit, paired mother-cluster bootstrap, and small-cell suppression):

```bash
python external_validation_kit/smoke_test.py
```

Run the full repository integrity check (verifies syntax compilation across all Python modules, confirms zero clinical data files or local path leaks, and executes the synthetic smoke test):

```bash
python tests/verify_code_repository.py
```

For external hospital validation instructions using local EHR extracts, see [`external_validation_kit/README.md`](external_validation_kit/README.md).

---

## License

This code repository is released under the [MIT License](LICENSE).
