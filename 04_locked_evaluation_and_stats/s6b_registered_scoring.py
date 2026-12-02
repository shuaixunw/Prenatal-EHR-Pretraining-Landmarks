"""Pure registered scoring dispatch; row artifacts are supplied by guarded loaders."""
import numpy as np

from locked_scoring_executor import classification, mean_auc_contrast
from s6b_aligned_scoring import risk_rows, score_bound_auc, score_bound_h4, score_bound_h5
from s6b_subgroups import score_subgroups
from s6b_trajectory import LABS, WEEKS, trajectory_summary


DEVELOPMENT_NA = {'status': 'PRESPECIFIED_NA',
                  'reason': 'PRESPECIFIED_INSUFFICIENT_DEVELOPMENT_EVENTS_OR_CLASSES'}


class RegisteredScores:
    def __init__(self, cohort, fids, universe, inputs, bindings):
        self.cohort = cohort
        self.fids = fids
        self.mothers = cohort.mother_seq.to_numpy()
        self.ordinals = np.arange(len(cohort))
        self.universe = universe
        self.inputs = inputs
        self.bindings = bindings
        self._h1 = None

    def probability(self, key):
        p = self.inputs.probability(key)
        if p.shape != self.ordinals.shape or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError('REGISTERED_FIT_PROBABILITY_OUTSIDE_COHORT_OR_RANGE')
        return p

    def aligned(self, key):
        return self.ordinals, self.probability(key)

    def risk(self, task, view='main'):
        return risk_rows(self.cohort, self.inputs.labels(view), self.inputs.events(view),
                         task['endpoint'], int(task['landmark']), task['family'], task.get('variant', 'main'), self.fids)

    def classification(self, task, fit, threshold, view='main'):
        rows, y = self.risk(task, view)
        return classification(y[rows], self.probability(fit)[rows], self.mothers[rows], threshold)

    def paired(self, task, left, right):
        rows, y = self.risk(task)
        return mean_auc_contrast(y[rows], [self.probability(k)[rows] for k in left],
                                 [self.probability(k)[rows] for k in right], self.mothers[rows], self.universe)

    def variant(self, task, key, route, main):
        rows, y = self.risk(task, route['feature_view'])
        p = self.probability(key)
        output = classification(y[rows], p[rows], self.mothers[rows], route['asset']['threshold'])
        reference = route['baseline_fit_id']
        if main[reference]['kind'] == 'unavailable_development_fit':
            output['paired_reference'] = dict(DEVELOPMENT_NA)
            return output
        # Match the original risk set as well as the variant risk set. For an
        # alternative label definition, both probabilities are scored on its y.
        original, _ = self.risk({**task, 'family': 'MAIN', 'variant': 'main'})
        matched = np.intersect1d(rows, original, assume_unique=True)
        output['paired_reference'] = mean_auc_contrast(
            y[matched], p[matched][None, :], self.probability(reference)[matched][None, :],
            self.mothers[matched], self.universe)
        return output

    def h3_group(self, tasks, information_decomposition):
        scope = {(row['endpoint'], int(row['landmark']), float(row['fraction'])) for row in tasks}
        if len(scope) != 1:
            raise ValueError('H3_GROUP_REQUIRES_MATCHED_ENDPOINT_LANDMARK_FRACTION')
        endpoint, week, fraction = scope.pop()
        if endpoint not in ('GDM', 'SGA', 'LGA') or week != 14 or fraction not in (.1, 1.):
            raise ValueError('H3_GROUP_SCOPE_CHANGED')
        if len(tasks) != (15 if fraction == .1 else 3):
            raise ValueError('H3_GROUP_FIT_PANEL_INCOMPLETE')
        rows, y = self.risk(tasks[0])
        if min(y[rows].sum(), len(rows) - y[rows].sum()) < 5:
            return {'status': 'NA_SMALL_CLASS_CELL', 'metrics_suppressed': True}
        arms = ([], [], [])
        for task in tasks:
            key = task['task_id']
            route = self.bindings['sensitivity'][key]
            for results, fit in zip(arms, (key, route['summary_fit_id'], route['baseline_fit_id'])):
                results.append(self.probability(fit)[rows])
        return {'status': 'PASS', **information_decomposition(y[rows], *arms,
                                                              self.mothers[rows], self.universe)}

    def score(self, task, kind):
        key = task['task_id']
        main, panels, variants = (self.bindings[name] for name in ('main_ft', 'paired', 'sensitivity'))
        if kind == 'main_ft':
            fit = main[key]
            if fit['kind'] == 'unavailable_development_fit':
                return dict(DEVELOPMENT_NA)
            return self.classification(task, key, fit['threshold'])
        if kind == 'paired':
            return score_bound_auc(self.cohort, self.inputs.labels('main'), self.inputs.events('main'),
                                   self.fids, panels['bindings'][key], self.aligned, self.universe)
        if kind == 'r12_paired':
            fit = panels['R12_registered_pairs'][key]
            if fit['development_fits_unavailable']:
                return dict(DEVELOPMENT_NA)
            return self.paired(task, [fit['target']], [fit['reference']])
        if kind == 'size':
            cell = self.bindings['size'][key]
            return self.paired(task, cell['target_fits'], cell['reference_fits'])
        if kind == 'p3':
            fit = self.bindings['p3'][key]
            if fit['status'] == 'PRESPECIFIED_NA':
                return dict(DEVELOPMENT_NA)
            rows, y, probability = self.inputs.p3(key)
            return classification(y, probability, self.mothers[rows], fit['frozen_tune_threshold'])
        if kind == 'h4_rank_budget':
            return score_bound_h4(self.cohort, self.inputs.labels('main'), self.fids,
                                  panels['H4_rank_budget_panel'], self.aligned, self.universe)
        if kind == 'h5_slope':
            return score_bound_h5(self.cohort, self.inputs.labels('main'), self.fids,
                                  panels['H5_slope_panels'], self.aligned, self.universe)
        if kind == 'h1_trajectory':
            if self._h1 is None:
                a3, gru = [np.stack([self.inputs.forecast(arm, seed, 'main') for seed in (1101, 2202, 3303)])
                           for arm in ('A3', 'GRU')]
                self._h1 = self.inputs.trajectory.confirmatory(
                    self.cohort, self.inputs.events('main'), self.ordinals, a3, gru, self.universe)
            return self._h1[key]

        route = variants[key]
        if kind in ('subgroups', 'main_mask_reuse'):
            ref = route['baseline_fit_id']
            fit = main[ref]
            if fit['kind'] == 'unavailable_development_fit':
                return dict(DEVELOPMENT_NA)
            if kind == 'main_mask_reuse':
                return self.classification(task, ref, fit['threshold'])
            propensity = self.inputs.propensity(task) if task['family'] == 'R07' else None
            return score_subgroups(self.cohort, self.inputs.labels('main'),
                                   self.inputs.features('main', int(task['landmark'])), task, self.fids,
                                   self.ordinals, self.probability(ref), fit['threshold'], self.universe,
                                   propensity=propensity)
        if kind == 'variant_frozen_classifier':
            return self.variant(task, key, route, main)
        if kind == 'h3_forecast_augmented_classifier':
            return self.classification(task, key, route['asset']['threshold'], route['feature_view'])
        if kind == 'trajectory_sensitivity':
            view, indicator, week = (route[name] for name in ('feature_view', 'indicator', 'target_week'))
            history = self.inputs.trajectory_history(view)
            rows, y, controls = self.inputs.trajectory.target_controls(
                self.cohort, self.inputs.events(view), indicator, week, history, quantiles=True)
            arm = route['arm']
            if arm in ('A3', 'GRU'):
                values = self.inputs.forecast(arm, route['seed'], view)
                query = tuple(LABS).index(indicator) * len(WEEKS) + WEEKS.index(week)
                prediction = values[rows, query, :]
            else:
                prediction = controls[arm]
            return trajectory_summary(y, prediction, self.mothers[rows], self.universe,
                                      self.inputs.trajectory_sd(indicator))
        raise ValueError('UNREGISTERED_S6B_SCIENTIFIC_SCORING_ROUTE')
