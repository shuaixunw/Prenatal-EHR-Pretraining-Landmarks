"""Score the one authorized S6-B transaction after verified fixed prediction recovery."""
import os

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

from collections import defaultdict
import shutil
import sys
import time
import types
from functools import lru_cache

import numpy as np
import pandas as pd

from audit_s6b_rehearsal_scope import csv_rows
from local_common import C, R, ROOT, S5, put, read, sha
from locked_transaction import LockedTransaction, TransactionBlocked, exclusive_json
from s6b_inference_views import inputs as inference_inputs
from s6b_local_encoding import encode_local_archive, local_main_history, local_p3_view
from s6b_local_outcomes import load_after_release
from s6b_local_views import LocalViews
from s6b_p3_views import FrozenP3Views, functions
from s6b_p3_scoring import p3_intersection
from s6b_probability_store import FrozenProbabilityStore
from s6b_registered_scoring import RegisteredScores
from s6b_results_export import export_results
from s6b_scoring_inputs import ScoringInputs
from s6b_trajectory import FrozenTrajectory


def main():
    release = R / 'step11_release_v1'
    decision = read(release / 'reports/STEP11_RELEASE_DECISION.json')
    if not (decision['release_gate_passed'] and decision['technical_end_to_end_executor_accepted']):
        raise TransactionBlocked('S6B_PRODUCTION_RELEASE_NOT_ACCEPTED')
    approval = read(release / 'S6B_FINAL_PRODUCTION_LOCK.json')
    scope = read(release / 'S6_B_BUDGET_AND_INPUT_APPROVAL.json')
    candidate = release / 'private/input_candidate_v1'
    archive = candidate / 's6b_2023_inference_features_v1.zip'
    if archive.stat().st_size != scope['test_input_bytes'] or sha(archive) != scope['test_input_binding_sha256']:
        raise TransactionBlocked('S6B_LOCAL_INFERENCE_ARCHIVE_CHANGED')
    from s6b_formal_resume import verify_sources
    verify_sources(release, approval, resume=os.environ.get('S6B_FORMAL_RESUME') == '1')
    freeze = approval['freeze']
    if freeze['purpose'] != 'S6_B_PRODUCTION_2023' or freeze['cohort_year'] != 2023:
        raise TransactionBlocked('S6B_PRODUCTION_COHORT_SCOPE_CHANGED')
    work = release / 'private/production_transaction_v1'
    if not (work / 'TRANSACTION_ORIGIN.json').is_file():
        raise TransactionBlocked('S6B_EXISTING_FORMAL_TRANSACTION_REQUIRED')
    txn = LockedTransaction(work, freeze, approval['transaction_approval'], scope['test_input_binding_sha256'])
    if txn.accepted('S6_B_FIXED_PREDICTIONS_ACCEPT') is None:
        raise TransactionBlocked('S6B_ALL_FIXED_PREDICTIONS_MUST_BE_ACCEPTED_BEFORE_LOCAL_OUTCOMES')
    clock = work / 'LOCAL_CPU_CLOCK.json'
    if not clock.exists():
        exclusive_json(clock, {'wall_deadline_unix': time.time() + scope['CPU_hard_hours'] * 3600})
    deadline = read(clock)['wall_deadline_unix']

    def guard():
        if time.time() >= deadline or (work / 'STOP_REQUESTED').exists():
            raise TimeoutError('S6B_LOCAL_CPU_WALL_OR_STOP_GUARD')
        if shutil.disk_usage(work).free < 4 * 1024**3:
            raise RuntimeError('S6B_PRIVATE_STORAGE_HEADROOM')

    def storage_guard():
        guard()
        usage = sum(path.stat().st_size for path in work.rglob('*') if path.is_file())
        if usage >= scope['private_storage_GiB'] * 1024**3:
            raise RuntimeError('S6B_PRIVATE_STORAGE_CAP')

    guard()
    cloud = read(work / 'fixed_predictions/ACCEPTED_ALL_FIXED_PREDICTIONS.json')
    dataset = inference_inputs(archive)
    recovered = FrozenProbabilityStore(work / 'fixed_predictions', approval['L4_jobs'],
                                       cloud['receipts'], len(dataset[0]), scope['test_input_binding_sha256'])
    s1root = ROOT / 'nc_stages/stages/S1'
    s2source = ROOT / 'nc_stages/stages/S3/runs/l4_resume_20261021/scripts'
    sys.path[:0] = [str(s1root / 'scripts'), str(s2source)]
    from label_rules_s1_v3 import derive as s1
    from frozen_labels import derive as s2, BLOBS
    rules = types.ModuleType('frozen_s2')
    exec(compile(BLOBS['label_rules_s2_v1.py'], 'frozen_s2', 'exec'), rules.__dict__)
    if txn.accepted('S6_B_LOCAL_OUTCOME_BUILD') is None:
        derived, _, cohort = load_after_release(txn, s1root / 'local', candidate,
                                                candidate / 'inference_only/feature_dictionary.json', s1, s2)
        decision.update(test2023_labels_read=True, actual_2023_label_evidence_values_read=True)
        put(release / 'reports/STEP11_RELEASE_DECISION.json', decision)
    else:
        derived = pd.read_parquet(work / 'private_2023_outcomes.parquet')
        cohort = pd.read_parquet(s1root / 'local/sealed_test_pack/cohort_metadata.parquet',
                                 filters=[('year', '==', 2023)]).sort_values('pregnancy_seq').reset_index(drop=True)
    stage1 = pd.read_parquet(work / 'private_2023_s1_outcomes.parquet')
    row_mapping = pd.read_parquet(candidate / 'local_only_evaluation_row_mapping.parquet')
    assert cohort.year.eq(2023).all() and derived.year.eq(2023).all() and stage1.year.eq(2023).all()
    feature_matrix = functions(S5 / 'scripts/prepare_development.py', ('feature_matrix',),
                               {'np': np, 'pd': pd})['feature_matrix']
    names = [item['feature_id'] for item in dataset[3]['dynamic']['features']]
    views = LocalViews(dataset, cohort, stage1, derived, row_mapping, feature_matrix,
                       rules.refine, FrozenTrajectory(ROOT / 'nc_stages/stages/S3', names))
    config = release / 'config'
    dispatch = read(config / 'REGISTERED_OFFLINE_DISPATCH.json')['tasks']
    whitelist = csv_rows(R / 'config/TEST_TASK_WHITELIST_REFERENCE.csv')
    excluded = csv_rows(R / 'config/TEST_TASK_EXCLUSIONS_REFERENCE.csv')
    registry = read(C / 's7s8_reduced_rehearsal_v1/config/FINAL_ANALYSIS_REGISTRY_UNCHANGED.json')['tasks']
    tasks = {row['task_id']: row for row in registry if row['task_id'] in whitelist}
    if not tasks.keys() == dispatch.keys() == whitelist.keys():
        raise TransactionBlocked('S6B_PRODUCTION_REGISTERED_SCOPE_CHANGED')
    size = read(config / 'SIZE_FROZEN_MODEL_BINDINGS.json')
    bindings = {
        'main_ft': read(config / 'MAIN_FT_FROZEN_MODEL_BINDINGS.json')['bindings'],
        'paired': read(config / 'AUROC_PANEL_BINDINGS.json'),
        'sensitivity': read(config / 'SENSITIVITY_FROZEN_ROUTES.json')['bindings'],
        'p3': {row['task_id']: row for row in read(config / 'P3_FROZEN_MODEL_BINDINGS.json')['bindings']},
        'size': {row['task_id']: row for row in size['comparisons']}, 'size_index': size,
    }
    proofs = read(release / 'reports/LOCAL_A3_SENSITIVITY_ENCODER_REPLAY_2022.json')['jobs']
    checkpoints = {(row['seed'], row['landmark']): row for row in proofs}
    p3_builder = FrozenP3Views(S5, C / 'a4_cpu_grid_v3')
    adapter = S5 / 'runs/jamia_next_v1/P3/execution_v1/scripts/cpu_adapter.py'
    worker = R / 'scripts/s6b_encode_cpu_archive.py'
    interpreter = ROOT.parent / '.venv_p3_cpu_a1_v1/Scripts/python.exe'

    def encode(key, history, checkpoint):
        storage_guard()
        return encode_local_archive(work, key, history, checkpoint, sha(adapter), deadline,
                                    worker, interpreter, purpose=freeze['purpose'], freeze_sha=txn.freeze_sha)

    @lru_cache(maxsize=12)
    def local_a3(seed, week):
        return encode(f'A3_{seed}_L{week}', local_main_history(views, week), checkpoints[seed, week])

    @lru_cache(maxsize=5)
    def p3(version):
        view = local_p3_view(views, p3_builder, version)
        if version == 'D5':
            return {**p3('D4'), **view}
        representation = encode(f'P3_{version}', view.pop('history'), checkpoints[1101, 20])
        return {**view, 'representation': representation}

    propensity = read(R / 'reports/PROPENSITY_PARAMETERS_COMPLETE.json')['cells']
    scoring_inputs = ScoringInputs(ROOT, R, views, recovered, tasks, bindings, p3, local_a3, propensity)
    scorer = RegisteredScores(views.cohort, names, np.unique(views.cohort.mother_seq), scoring_inputs, bindings)
    families = defaultdict(int)
    amendments = {}
    for name in ('S6B_TRAJECTORY_TARGET_AMENDMENT.json', 'S6B_TRAJECTORY_HISTORY_AMENDMENT.json'):
        path = release / 'reports' / name
        if path.is_file():
            evidence = read(path)
            amendments[evidence['interrupted_task']] = evidence
    ordered = list(tasks.values())
    r09 = iter(sorted((task for task in ordered if task['family'] == 'R09'),
                      key=lambda task: bindings['sensitivity'][task['task_id']]['feature_view']))
    ordered = [next(r09) if task['family'] == 'R09' else task for task in ordered]
    try:
        for i, task in enumerate(ordered, 1):
            guard()
            key = task['task_id']
            if key in amendments and txn.accepted(key) is None:
                started, accepted = txn.paths(key)
                if (not started.is_file() or sha(started) != amendments[key]['original_start_sha256']
                        or accepted.exists() or started.with_suffix('.aggregate.json').exists()):
                    raise TransactionBlocked('TRAJECTORY_RESUME_START_CHANGED')
                task_state = 'STARTED'
            else:
                task_state = txn.start(key)
            if task_state != 'SKIP_ALREADY_ACCEPTED':
                value = scorer.score(task, dispatch[key]['route'])
                if not set(value) <= set(txn.tasks[key]['aggregate_fields']):
                    raise TransactionBlocked('S6B_OUTPUT_OUTSIDE_FROZEN_AGGREGATE_FIELDS')
                if value['status'] == 'PRESPECIFIED_NA':
                    txn.accept(key, 'PRESPECIFIED_NA', [], value['reason'])
                else:
                    artifact = txn.paths(key)[0].with_suffix('.aggregate.json')
                    exclusive_json(artifact, value)
                    txn.accept(key, 'COMPLETE', [artifact])
            families[task['family']] += 1
            if i % 100 == 0:
                storage_guard()
                put(work / 'AGGREGATE_SCORE_PROGRESS.json', {'accepted_tasks': i, 'by_family': dict(families)})
        index = read(R / 'config/CONFIRMATORY_19_INDEX_REFERENCE.json')['tests']
        sys.path.append(str(C / 's7s8_reduced_rehearsal_v1/scripts'))
        from supplemental_paths import information_decomposition
        h3_cells = defaultdict(list)
        for task in tasks.values():
            if task['family'] == 'H3':
                h3_cells[task['endpoint'], task['fraction']].append(task)
        h3_summary = []
        for (endpoint, fraction), panel in sorted(h3_cells.items()):
            guard()
            h3_summary.append({'endpoint': endpoint, 'fraction': fraction,
                               **scorer.h3_group(panel, information_decomposition)})
        risks = {version: (p3(version)['risk_rows'], p3(version)['y']) for version in ('D1', 'D2', 'D3', 'D4', 'D5')}
        indexed = {(fit['version'], fit['model'], tasks[key]['fraction'], tasks[key]['draw_seed']): key
                   for key, fit in bindings['p3'].items()}
        p3_summary = []
        for left, right in (('D1', 'D2'), ('D2', 'D3'), ('D3', 'D4'), ('D4', 'D5')):
            for arm in ('A3-frozen-LR', 'Summary-LR', 'Summary-XGBoost'):
                for fraction in (.1, 1.):
                    guard()
                    seeds = range(4101, 4106) if fraction == .1 else (4101,)
                    pairs = [[indexed[v, arm, fraction, seed] for v in (left, right)] for seed in seeds]
                    if any(bindings['p3'][key]['status'] == 'PRESPECIFIED_NA' for pair in pairs for key in pair):
                        result = {'status': 'NA_MISSING_PRESPECIFIED_FIT'}
                    else:
                        probabilities = [[scoring_inputs.p3(key)[2] for key in pair] for pair in pairs]
                        result = p3_intersection(left, right, probabilities, risks,
                                                 views.cohort.mother_seq.to_numpy(), scorer.universe)
                    p3_summary.append({'left': left, 'right': right, 'model': arm, 'fraction': fraction, **result})
        storage_guard()
        export_results(txn, whitelist, [row['task_id'] for row in index], excluded, work / 'aggregate_results',
                       supplements={'H3': h3_summary, 'P3_intersections': p3_summary})
    finally:
        scoring_inputs.close()
        local_a3.cache_clear()
        p3.cache_clear()


if __name__ == '__main__':
    main()
