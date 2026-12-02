"""Locked, aggregate-only dispatcher. Clinical readers must be registered separately."""
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import math
import os

import numpy as np

from analysis_core import diagnostics
from locked_transaction import LockedTransaction, TransactionBlocked, exclusive_json
from paired_statistics import RankedAUC, paired_p_value


def binary_inputs(y, p, mothers):
    y, p, mothers = map(np.asarray, (y, p, mothers))
    if y.ndim != 1 or y.shape != p.shape or y.shape != mothers.shape:
        raise ValueError('PROBABILITIES_LABELS_MOTHERS_MUST_ALIGN')
    if not np.isin(y, (0, 1)).all() or not np.isfinite(p).all() or not ((0 <= p) & (p <= 1)).all():
        raise ValueError('INVALID_BINARY_SCORING_INPUT')
    return y, p, mothers


def classification(y, probability, mothers, frozen_threshold, weights=None):
    y, p, mothers = binary_inputs(y, probability, mothers)
    if frozen_threshold is not None and (not math.isfinite(frozen_threshold) or not 0 <= frozen_threshold <= 1):
        raise ValueError('INVALID_DEVELOPMENT_FROZEN_THRESHOLD')
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != y.shape or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError('INVALID_FROZEN_EVALUATION_WEIGHTS')
    # A singleton conveys exactly the frozen threshold to the existing diagnostics.
    pt = np.array([] if frozen_threshold is None else [frozen_threshold])
    return diagnostics(y, p, pt, mothers, weights=weights)


@lru_cache(maxsize=1)
def _mother_draws(universe_n, count, seed):
    if universe_n < 1:
        raise ValueError('EMPTY_MOTHER_UNIVERSE')
    random = np.random.default_rng(seed)
    dtype = np.int16 if universe_n <= np.iinfo(np.int16).max else np.int64
    draws = np.empty((count, universe_n), dtype=dtype)
    for row in draws:
        row[:] = np.bincount(random.integers(0, universe_n, universe_n), minlength=universe_n)
    draws.flags.writeable = False
    return draws


def mother_weights(universe_n, count=2000, seed=6203):
    yield from _mother_draws(universe_n, count, seed)


def evaluate_mother_draws(effect, universe_n):
    """Evaluate disjoint halves of the same read-only draw matrix in draw order."""
    draws = _mother_draws(universe_n, 2000, 6203)
    if os.environ.get('S6B_LOCAL_BOOTSTRAP_THREADS') != '2':
        return [effect(draw) for draw in draws]

    def evaluate(block):
        return [effect(draw) for draw in block]

    with ThreadPoolExecutor(max_workers=2) as pool:
        halves = list(pool.map(evaluate, (draws[:1000], draws[1000:])))
    return halves[0] + halves[1]


def mean_auc_contrast(y, arm, reference, mothers, universe):
    """Paired difference of mean individual fit AUROCs, with a shared mother draw."""
    universe, mothers, y = map(np.asarray, (universe, mothers, y))
    arm, reference = map(np.asarray, (arm, reference))
    if any(p.ndim != 2 or p.shape[1] != len(y) or not len(p) for p in (arm, reference)):
        raise ValueError('EMPTY_OR_MISALIGNED_FIT_PANEL')
    if universe.ndim != 1 or not len(universe) or (universe[1:] <= universe[:-1]).any():
        raise ValueError('MOTHER_UNIVERSE_MUST_BE_SORTED_UNIQUE')
    if y.ndim != 1 or y.shape != mothers.shape or not np.isin(y,(0,1)).all():
        raise ValueError('INVALID_PAIRED_LABELS_OR_MOTHERS')
    indices = np.searchsorted(universe, mothers)
    if (indices >= len(universe)).any() or not np.array_equal(universe[indices], mothers):
        raise ValueError('MOTHER_OUTSIDE_FROZEN_UNIVERSE')
    if min(int(y.sum()), len(y)-int(y.sum())) < 5:
        return {'status':'NA_SMALL_CLASS_CELL','metrics_suppressed':True}

    def build(panel):
        return [RankedAUC(*binary_inputs(y, p, mothers)[:2], indices) for p in panel]

    a, b = build(arm), build(reference)

    def effect(w):
        return float(np.mean([f(w) for f in a]) - np.mean([f(w) for f in b]))

    point = effect(np.ones(len(universe)))
    bootstrap = np.array(evaluate_mother_draws(effect, len(universe)))
    valid = bootstrap[np.isfinite(bootstrap)]
    return {'status':'PASS','difference':point,'CI95':np.quantile(valid,[.025,.975]).tolist() if len(valid) else [None,None],
            'paired_p':float(paired_p_value(valid,point)) if len(valid) else None,
            'replicates':2000,'seed':6203,'valid_replicates':int(len(valid)),
            'invalid_replicates':int(2000-len(valid)), 'probabilities_ensembled':False}


def holm_family(results, ordered_ids):
    if len(ordered_ids) != 19 or len(set(ordered_ids)) != 19 or set(results) != set(ordered_ids):
        raise ValueError('ORIGINAL_19_TESTS_REQUIRED')
    finite = [(float(results[k]),i) for i,k in enumerate(ordered_ids) if results[k] is not None]
    if any(not math.isfinite(p) or p < 0 or p > 1 for p,_ in finite):
        raise ValueError('INVALID_P_VALUE')
    output = dict.fromkeys(ordered_ids)
    previous = 0.
    for rank,(p,index) in enumerate(sorted(finite)):
        previous = max(previous, min(1., (19-rank)*p))
        output[ordered_ids[index]] = previous
    return output


def execute_registered(directory, freeze, approval, input_id, adapters, *, synthetic=False):
    """Fail before a clinical reader can run when any frozen adapter is unavailable."""
    tasks = freeze['tasks']
    if any(t.get('adapter') not in adapters or not t.get('aggregate_fields') for t in tasks):
        raise TransactionBlocked('FROZEN_EXECUTION_ADAPTERS_INCOMPLETE')
    txn = LockedTransaction(directory, freeze, approval, input_id, synthetic=synthetic)
    for task in tasks:
        identifier = task['task_id']
        if txn.start(identifier) == 'SKIP_ALREADY_ACCEPTED':
            continue
        status, aggregate, reason = adapters[task['adapter']](task)
        if status == 'PRESPECIFIED_NA':
            txn.accept(identifier, status, [], reason)
            continue
        if status != 'COMPLETE' or not isinstance(aggregate, dict) or not set(aggregate) <= set(task['aggregate_fields']):
            raise TransactionBlocked('OUTPUT_OUTSIDE_FROZEN_AGGREGATE_FIELDS')
        path = txn.paths(identifier)[0].with_suffix('.aggregate.json')
        exclusive_json(path, aggregate)
        txn.accept(identifier, status, [Path(path)], reason)
