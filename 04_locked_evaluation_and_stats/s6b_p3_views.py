"""Local P3 D1–D5 feature and risk adapters using the accepted v3 definitions."""
import ast

import numpy as np
import pandas as pd

from s6b_fixed_inference import frozen_probabilities


def predict_p3(bundle, model, data):
    if model == 'A3-frozen-LR':
        return frozen_probabilities({**bundle, 'scale': bundle['preprocessor']}, data, kind='frozen_probe')
    kinds = {'Summary-LR': 'classical_lr', 'Summary-XGBoost': 'classical_xgb'}
    return frozen_probabilities(bundle, data, kind=kinds[model])


def functions(path, names, scope):
    source = ast.parse(path.read_text(encoding='utf-8'))
    definitions = [n for n in source.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in definitions} != set(names):
        raise ValueError('FROZEN_P3_FUNCTION_MISSING')
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), scope)
    return scope


class FrozenP3Views:
    def __init__(self, s5, v3):
        adapter = s5 / 'runs/jamia_next_v1/P3/execution_v1/scripts/cpu_adapter.py'
        development = s5 / 'scripts/prepare_development.py'
        stream = v3 / 'scripts/stream_core.py'
        self.sources = (adapter, development, stream)
        helpers = functions(adapter, ('anchor_array', 'eligible_dynamic'), {'np': np})
        self.anchor = helpers['anchor_array']
        self.development = functions(development, ('feature_matrix', 'eligible'), {'np': np, 'pd': pd})
        self.stream = functions(stream, ('filtered_block', 'build_arrays'),
                                {'np': np, 'pd': pd, 'helpers': helpers})

    def risk(self, version, cohort, labels, dynamic):
        if version not in ('D1', 'D2', 'D3', 'D4', 'D5'):
            raise ValueError('P3_TEMPORAL_VERSION_REQUIRED')
        if not cohort.pregnancy_seq.is_unique or not cohort.pregnancy_seq.equals(labels.pregnancy_seq):
            raise ValueError('P3_REQUIRES_CANONICAL_COHORT_AND_LABELS')
        ga = labels.delivery_ga_day.to_numpy(float)
        if version == 'D1':
            row = pd.Index(cohort.pregnancy_seq).get_indexer(dynamic.pregnancy_seq)
            if (row < 0).any():
                raise ValueError('P3_DYNAMIC_ROW_OUTSIDE_COHORT')
            cut = self.anchor(row, dynamic.measurement_ga_day.to_numpy(float), ga)
        else:
            cut = np.full(len(cohort), 140.)
        if version == 'D5':
            risk, y = self.development['eligible'](labels, 'sPTB37', 140)
        else:
            risk = np.isfinite(ga) & (ga >= cut) & (ga > 0) & np.isfinite(cut)
            y = (np.isfinite(ga) & (ga > 0) & (ga < 259)).astype(np.int64)
        return cut, risk, y

    def view(self, version, cohort, dynamic, static, cut, static_columns):
        if version not in ('D1', 'D2', 'D3', 'D4', 'D5') or len(cut) != len(cohort):
            raise ValueError('INVALID_P3_VIEW_VERSION_OR_CUT')
        history, visible = self.stream['filtered_block'](
            cohort, dynamic, static, cut, knowledge=version not in ('D1', 'D2'),
            static_main=version in ('D4', 'D5'))
        features = visible.copy()
        features.loc[~np.isfinite(features.available_ga_day), 'available_ga_day'] = 0.
        features = self.development['feature_matrix'](
            cohort, history, features, static_columns, np.inf).astype(np.float64, copy=False)
        if version == 'D1':
            keep = np.isfinite(cut)
            encoder_cohort = cohort.loc[keep]
            ids = encoder_cohort.pregnancy_seq
            arrays = self.stream['build_arrays'](
                encoder_cohort, history[history.pregnancy_seq.isin(ids)],
                visible[visible.pregnancy_seq.isin(ids)])
        else:
            arrays = self.stream['build_arrays'](cohort, history, visible)
        return features, arrays
