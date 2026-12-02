"""Bind frozen S3 observed targets and trajectory controls to aligned forecasts."""
import ast
import json

import numpy as np
from patsy import dmatrix

from locked_scoring_executor import evaluate_mother_draws
from s6_confirmatory_metrics import cluster_index, h1_mae


LABS = {'Hb': 'L1_hb', 'TG': 'L1_triglycerides', 'AC': 'L1_ac'}
WEEKS = (20, 28, 36)


def frozen_function(path, name, scope):
    source = ast.parse(path.read_text(encoding='utf-8'))
    node = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), scope)
    return scope[name]


class FrozenTrajectory:
    def __init__(self, s3, feature_ids):
        original = s3 / 'runs/l4_resume_20261021'
        supplement = s3 / 'supplement_cpu_v1'
        self.sources = {
            'basis': original / 'scripts/population_baselines.py',
            'targets': supplement / 'scripts/common.py',
            'predict': supplement / 'scripts/repair_mixed.py',
            'population_parameters': original / 'outputs/population_baselines.json',
            'mixed_parameters': supplement / 'outputs/mixed_repaired_models.json',
        }
        scope = {'np': np, 'dmatrix': dmatrix}
        self.basis = frozen_function(self.sources['basis'], 'basis', scope)
        self.targets = frozen_function(self.sources['targets'], 'targets', {})
        self.predict = frozen_function(self.sources['predict'], 'predict', scope)
        self.population = json.loads(self.sources['population_parameters'].read_text(encoding='utf-8'))['models']
        self.mixed = json.loads(self.sources['mixed_parameters'].read_text(encoding='utf-8'))['models']
        self.fids = {lab: feature_ids.index(name) for lab, name in LABS.items()}

    def target_controls(self, cohort, dynamic, indicator, week, history_override=None, *, quantiles=False):
        if week not in WEEKS or not cohort.pregnancy_seq.is_unique:
            raise ValueError('INVALID_FROZEN_TRAJECTORY_COHORT_OR_WEEK')
        fid = self.fids[indicator]
        events = dynamic.loc[dynamic.feature_index.eq(fid)]
        if not events.pregnancy_seq.isin(cohort.pregnancy_seq).all():
            raise ValueError('TRAJECTORY_EVENT_OUTSIDE_EVALUATION_COHORT')
        observed = events[np.isfinite(events.value.to_numpy(dtype=float, na_value=np.nan))]
        target = self.targets(observed, fid, week)
        rows = cohort.set_index('pregnancy_seq').index.get_indexer(target.pregnancy_seq)
        history = events[events.available_ga_day.lt(98) & events.measurement_ga_day.lt(98)]
        if history_override is not None:
            history = history_override[history_override.feature_index.eq(fid)]
            if not (history.available_ga_day.lt(98) & history.measurement_ga_day.lt(98)).all():
                raise ValueError('TRAJECTORY_HISTORY_OVERRIDE_CROSSES_L14')
        history = history[np.isfinite(history.value.to_numpy(dtype=float, na_value=np.nan))]
        params = self.population[indicator]
        basis = self.basis([week * 7])[0]
        curve = np.array([basis @ np.asarray(params['quantiles'][name]['coef']) for name in ('0.1', '0.5', '0.9')])
        median = curve[1]
        mixed, _ = self.predict(target, history, self.mixed.get(indicator, params['mixed']), week * 7)
        latest = history.sort_values(['available_ga_day', 'feature_index']).drop_duplicates('pregnancy_seq', keep='last')
        last = latest.set_index('pregnancy_seq').value.reindex(target.pregnancy_seq, fill_value=median)
        predictions = {
            'population_spline': np.full(len(rows), median),
            'mixed_effects': mixed,
            'last_value': last.to_numpy(float),
        }
        if quantiles:
            predictions = {name: np.c_[np.full(len(rows), np.nan), values, np.full(len(rows), np.nan)]
                           for name, values in predictions.items()}
            predictions['population_spline'] = np.broadcast_to(curve, (len(rows), 3))
        return rows, target.value.to_numpy(float), predictions

    def confirmatory(self, cohort, dynamic, forecast_ordinals, a3, gru, universe):
        """Forecasts must be raw-unit N x 9 x 3 arrays on the exact cohort."""
        ordinals = np.asarray(forecast_ordinals)
        order = np.argsort(ordinals, kind='stable')
        if not np.array_equal(ordinals[order], np.arange(len(cohort))):
            raise ValueError('TRAJECTORY_FORECAST_ORDINAL_MISMATCH')
        a3, gru = map(np.asarray, (a3, gru))
        if any(panel.shape != (3, len(cohort), 9, 3) for panel in (a3, gru)):
            raise ValueError('THREE_FROZEN_FORECASTS_PER_MODEL_REQUIRED')
        results = {}
        for lab_index, indicator in enumerate(LABS):
            rows, y, controls = self.target_controls(cohort, dynamic, indicator, 36)
            query = lab_index * len(WEEKS) + WEEKS.index(36)
            matched_a3 = a3[:, order[rows], query, 1]
            matched_controls = {name: value[None, :] for name, value in controls.items()}
            matched_controls['GRU'] = gru[:, order[rows], query, 1]
            mothers = cohort.mother_seq.to_numpy()[rows]
            for name, control in matched_controls.items():
                results[f'H1_{indicator}_vs_{name}'] = h1_mae(y, matched_a3, control, mothers, universe)
        return results


def trajectory_summary(y, quantiles, mothers, universe, sd):
    if len(y) < 5 or len(np.unique(mothers)) < 5:
        return {'status': 'NA_SMALL_CELL', 'metrics_suppressed': True}
    quantiles = np.asarray(quantiles)
    if quantiles.shape != (len(y), 3) or not np.isfinite(y).all() or not np.isfinite(quantiles[:, 1]).all() or sd <= 0:
        raise ValueError('INVALID_FROZEN_TRAJECTORY_METRIC_INPUT')
    point = np.abs(y - quantiles[:, 1])
    metrics = {'MAE': point, 'standardized_MAE': point / sd}
    structural_na = ['pinball', 'interval80_coverage', 'interval80_width']
    if np.isfinite(quantiles).all():
        low, _, high = quantiles.T
        e = y[:, None] - quantiles
        tau = np.array([.1, .5, .9])
        metrics.update(pinball=np.maximum(tau * e, (tau - 1) * e).mean(1),
                       interval80_coverage=(y >= low) & (y <= high), interval80_width=high-low)
        structural_na.clear()
    elif not np.isnan(quantiles[:, [0, 2]]).all():
        raise ValueError('PARTIALLY_MISSING_TRAJECTORY_INTERVAL')
    index, n = cluster_index(mothers, universe, len(y))
    mass = np.bincount(index, minlength=n)
    sums = np.stack([np.bincount(index, weights=v, minlength=n) for v in metrics.values()], axis=1)
    def draw(weights):
        count = weights @ mass
        return weights @ sums / count if count else np.full(len(metrics), np.nan)

    draws = np.asarray(evaluate_mother_draws(draw, n))
    summary = {}
    for i, (name, values) in enumerate(metrics.items()):
        valid = draws[np.isfinite(draws[:, i]), i]
        summary[name] = {'point': float(values.mean()),
                         'CI95': np.quantile(valid, [.025, .975]).tolist() if len(valid) else [None, None]}
    return {'status': 'PASS', 'metrics': summary, 'structural_NA': structural_na,
            'replicates': 2000, 'seed': 6203}
