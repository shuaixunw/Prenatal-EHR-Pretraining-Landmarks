"""Label-free transaction bookkeeping; this module never loads clinical data.

Preparing a manifest does not grant evaluation authority.  The future B executor
must pass the separate explicit approval receipt before creating its transaction.
Interrupted work without an accepted receipt requires investigation, not a rerun.
"""
from pathlib import Path
import hashlib
import json
import os


class TransactionBlocked(RuntimeError):
    pass


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode('utf-8')


def exclusive_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # No overwrite, including after a crash. A partial receipt is not accepted.
    with path.open('xb') as stream:
        stream.write(canonical(value))
        stream.flush()
        os.fsync(stream.fileno())


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def authorize(approval, freeze_sha, input_sha):
    required = ('P4_approved', 'S6_A_accepted', 'S6_B_execution_approved',
                'S6_B_budget_approved', 'test2023_explicitly_unlocked')
    if any(approval.get(k) is not True for k in required):
        raise TransactionBlocked('SEPARATE_B_APPROVAL_AND_EXPLICIT_UNLOCK_REQUIRED')
    if approval.get('frozen_execution_sha256') != freeze_sha:
        raise TransactionBlocked('EXECUTION_FREEZE_NOT_APPROVED')
    if approval.get('test_input_sha256') != input_sha:
        raise TransactionBlocked('EXACT_TEST_INPUT_NOT_APPROVED')
    if not approval.get('researcher_exact_words'):
        raise TransactionBlocked('RESEARCHER_UNLOCK_RECEIPT_REQUIRED')


class LockedTransaction:
    def __init__(self, directory, freeze, approval, input_sha, *, synthetic=False):
        self.directory = Path(directory).resolve()
        self.freeze = freeze
        self.freeze_sha = hashlib.sha256(canonical(freeze)).hexdigest()
        if synthetic:
            if (freeze.get('purpose') != 'S6_B_SYNTHETIC_TRANSACTION_REHEARSAL'
                    or freeze.get('cohort_year') is not None
                    or approval != {'synthetic_rehearsal_only': True, 'input_sha256': input_sha}
                    or not self.directory.name.startswith('synthetic_journal_')):
                raise TransactionBlocked('SYNTHETIC_TRANSACTION_SCOPE_MISMATCH')
        else:
            if freeze.get('purpose') == 'S6_B_SYNTHETIC_TRANSACTION_REHEARSAL':
                raise TransactionBlocked('SYNTHETIC_TRANSACTION_MODE_REQUIRED')
            authorize(approval, self.freeze_sha, input_sha)
        tasks = freeze['tasks']
        if len(tasks) != len({x['task_id'] for x in tasks}):
            raise TransactionBlocked('DUPLICATE_LOGICAL_TASK')
        self.tasks = {x['task_id']: x for x in tasks}
        origin = {'schema': 'S6_LOCKED_TRANSACTION_v1',
                  'freeze_sha256': self.freeze_sha,
                  'test_input_sha256': input_sha,
                  'approval_sha256': hashlib.sha256(canonical(approval)).hexdigest()}
        if synthetic:
            origin['synthetic_only'] = True
        path = self.directory / 'TRANSACTION_ORIGIN.json'
        if path.exists():
            if load(path) != origin:
                raise TransactionBlocked('EXISTING_TRANSACTION_BINDING_CHANGED')
        else:
            exclusive_json(path, origin)

    def paths(self, task_id):
        if task_id not in self.tasks:
            raise TransactionBlocked('TASK_OUTSIDE_FROZEN_SCOPE')
        token = hashlib.sha256(task_id.encode('utf-8')).hexdigest()
        base = self.directory / 'tasks' / token
        return base.with_suffix('.started.json'), base.with_suffix('.accepted.json')

    def accepted(self, task_id):
        started, receipt = self.paths(task_id)
        if not receipt.exists():
            return None
        if not started.exists():
            raise TransactionBlocked('ACCEPTED_WITHOUT_START')
        row = load(receipt)
        if row['task_id'] != task_id or row['freeze_sha256'] != self.freeze_sha:
            raise TransactionBlocked('RECEIPT_BINDING_CHANGED')
        if row['start_sha256'] != digest(started):
            raise TransactionBlocked('START_RECORD_CHANGED')
        for artifact in row['artifacts']:
            path = (self.directory / artifact['path']).resolve()
            if not path.is_relative_to(self.directory):
                raise TransactionBlocked('ARTIFACT_OUTSIDE_TRANSACTION')
            if not path.is_file() or path.stat().st_size != artifact['bytes'] or digest(path) != artifact['sha256']:
                raise TransactionBlocked('ACCEPTED_ARTIFACT_CHANGED')
        return row

    def start(self, task_id):
        if self.accepted(task_id) is not None:
            return 'SKIP_ALREADY_ACCEPTED'
        started, _ = self.paths(task_id)
        if started.exists():
            raise TransactionBlocked('INTERRUPTED_UNACCEPTED_TASK_REQUIRES_REVIEW')
        exclusive_json(started, {'task_id': task_id, 'freeze_sha256': self.freeze_sha,
                                'definition_sha256': hashlib.sha256(canonical(self.tasks[task_id])).hexdigest()})
        return 'STARTED'

    def accept(self, task_id, status, artifacts, reason=None):
        started, receipt = self.paths(task_id)
        if not started.exists() or receipt.exists():
            raise TransactionBlocked('ACCEPTANCE_REQUIRES_UNACCEPTED_START')
        if status not in ('COMPLETE', 'PRESPECIFIED_NA'):
            raise TransactionBlocked('INVALID_ACCEPTANCE_STATUS')
        if status == 'PRESPECIFIED_NA' and reason not in self.tasks[task_id].get('allowed_NA_reasons', []):
            raise TransactionBlocked('NA_REASON_NOT_FROZEN')
        if status == 'COMPLETE' and not artifacts:
            raise TransactionBlocked('COMPLETE_WITHOUT_OUTPUT')
        proof = []
        for artifact in artifacts:
            path = Path(artifact).resolve()
            if not path.is_relative_to(self.directory) or not path.is_file() or path.stat().st_size == 0:
                raise TransactionBlocked('INVALID_OUTPUT_ARTIFACT')
            proof.append({'path': path.relative_to(self.directory).as_posix(),
                          'bytes': path.stat().st_size, 'sha256': digest(path)})
        exclusive_json(receipt, {'task_id': task_id, 'freeze_sha256': self.freeze_sha,
                                'start_sha256': digest(started), 'status': status,
                                'reason': reason, 'artifacts': proof})
        return self.accepted(task_id)
