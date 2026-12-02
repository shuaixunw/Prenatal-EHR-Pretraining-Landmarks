"""Frozen R06/R07/R10 aggregate scoring, including local-only propensity."""
import numpy as np

from analysis_core import strata
from locked_scoring_executor import classification, mother_weights
from paired_statistics import RankedAUC
from s6b_aligned_scoring import risk_rows
from s6b_fixed_inference import align_probabilities


def propensity_values(receipt, model, features):
    status = receipt['status']
    if status == 'CONSTANT_O_WEIGHTS_ONE_STRATA_NA':
        return np.ones(len(features)), None
    if status == 'NA_POSITIVITY':
        return None, None
    if status != 'COMPLETE' or model is None:
        raise ValueError('FROZEN_PROPENSITY_ASSET_REQUIRED')
    raw = model.predict_proba(features.loc[:, receipt['columns']])[:, 1]
    if not np.isfinite(raw).all() or not ((raw >= 0) & (raw <= 1)).all():
        raise ValueError('INVALID_FROZEN_PROPENSITY_PROBABILITY')
    weights = receipt['observed_prevalence_development'] / np.clip(raw, *receipt['probability_clip'])
    return np.clip(weights, *receipt['weight_limits']), np.digitize(raw, receipt['quintile_boundaries'])


def score_subgroups(cohort, labels, features, task, fids, ordinals, probability, threshold,
                    mother_universe, propensity=None):
    family, variant = task['family'], task['variant']
    if family not in ('R06', 'R07', 'R10'):
        raise ValueError('UNREGISTERED_SUBGROUP_FAMILY')
    endpoint, week = task['endpoint'], task['landmark']
    ids, y = risk_rows(cohort, labels, None, endpoint, week, family, variant, fids)
    y = y[ids]
    mothers = cohort.mother_seq.to_numpy()[ids]
    p = align_probabilities(np.arange(len(cohort)), ordinals, probability)[ids]
    if family == 'R07':
        weights, groups = propensity
        if weights is None:
            return {'status': 'NA_POSITIVITY'}
        if variant == 'IPW':
            weights = weights[ids]
            result = classification(y, p, mothers, threshold, weights)
            if result['status'] == 'PASS':
                mi = np.searchsorted(mother_universe, mothers)
                if (mi >= len(mother_universe)).any() or not np.array_equal(mother_universe[mi], mothers):
                    raise ValueError('R07_MOTHER_OUTSIDE_FROZEN_UNIVERSE')
                auc = RankedAUC(y, p, np.arange(len(y)))
                draws = np.asarray([auc(weights * w[mi]) for w in mother_weights(len(mother_universe))])
                valid = draws[np.isfinite(draws)]
                result['IPW_AUROC_bootstrap'] = {
                    'replicates': 2000, 'seed': 6203,
                    'CI95': np.quantile(valid, [.025, .975]).tolist() if len(valid) else [None, None],
                    'valid_replicates': int(len(valid)),
                }
            return result
        if variant != 'propensity_strata':
            raise ValueError('UNREGISTERED_PROPENSITY_VARIANT')
        if groups is None:
            return {'status': 'CONSTANT_O_WEIGHTS_ONE_STRATA_NA'}
    else:
        groups = strata(cohort, labels, features, endpoint, variant, week * 7)
    groups = groups[ids]
    result = {}
    for group in np.unique(groups):
        mask = groups == group
        result[str(group)] = classification(y[mask], p[mask], mothers[mask], threshold)
    return {'status': 'PASS' if result else 'NA_EMPTY_EVALUATION',
            'strata_diagnostics': result, 'subgroup_calibration_not_applied': True}
