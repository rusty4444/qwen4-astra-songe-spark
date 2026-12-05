# SPDX-License-Identifier: Apache-2.0
"""Opt-in Codex collector. Importing this module never invokes a teacher."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from corpus import build_corpus, canonical, public_task, strict_json, validate

MODEL = 'gpt-6-astra'
SCHEMA = {'type': 'object', 'properties': {'answers': {'type': 'array', 'items': {
    'type': 'object', 'properties': {'id': {'type': 'string'}, 'answer': {'type': 'string'}},
    'required': ['id', 'answer'], 'additionalProperties': False}}},
    'required': ['answers'], 'additionalProperties': False}
FATAL = ('unauthorized', 'authentication', 'not logged in', 'login required', 'quota',
         'capacity', 'rate limit', 'usage limit', 'insufficient', 'sign in', '401', '429',
         'codex login', 'token expired', 'credentials', 'api key', 'rate_limit',
         'usage_limit', 'overloaded', 'server busy')


class CollectionError(RuntimeError):
    pass


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        stream.write(canonical(value) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def read_json(path):
    return strict_json(path.read_text(encoding='utf-8'))


def command_for(schema, response, prompt):
    return ['codex', 'exec', '--ignore-user-config', '--skip-git-repo-check',
            '--ephemeral', '-m', MODEL, '-s', 'read-only',
            '-c', 'approval_policy="never"', '-c', 'model_reasoning_effort="low"',
            '--json', '--output-schema', str(schema), '-o', str(response), prompt]


def make_prompt(tasks, repair=False):
    instruction = ('Answer these independent invented tasks. Do not use tools, files, network, '
                   'shell commands or external information. Return only an object with an answers '
                   'array of {id:string,answer:string}, exactly once per supplied ID. '
                   'The answer field is always a string. For tool-choice tasks encode the actual '
                   'function call as a JSON string with name and arguments; do NOT execute it. '
                   'For JSON tasks encode the populated object; math is final decimal only; '
                   'Python is un-fenced def transform(rows) source. Use list/dict comprehensions, '
                   'not generator expressions; use x*x rather than exponentiation. No imports, '
                   'annotations, decorators, nested functions, lambdas, recursion or while loops. ')
    if repair:
        instruction += 'A previous batch failed content validation. Recompute these answers carefully. '
    return instruction + canonical([public_task(task) for task in tasks])


def check_events(text):
    """Only non-executing known Codex events are admissible."""
    events = [strict_json(line) for line in text.splitlines() if line.strip()]
    if not events:
        raise CollectionError('empty event stream')
    completed = False
    for event in events:
        if not isinstance(event, dict):
            raise CollectionError('malformed event')
        if event.get('model', MODEL) != MODEL:
            raise CollectionError('reported model differs from requested teacher')
        kind = event.get('type')
        if kind in ('item.started', 'item.updated', 'item.completed'):
            item = event.get('item', {})
            if not isinstance(item, dict) or item.get('type') not in ('agent_message', 'reasoning'):
                raise CollectionError('tool use or unknown item in event stream')
        elif kind == 'turn.completed':
            completed = True
        elif kind not in ('thread.started', 'turn.started'):
            raise CollectionError('failed or unknown event in stream')
    if not completed:
        raise CollectionError('missing completed turn')
    return events


def answer_map(response, tasks):
    if not isinstance(response, dict) or set(response) != {'answers'} or not isinstance(response['answers'], list):
        raise ValueError('invalid response envelope')
    answers = {}
    for item in response['answers']:
        if (not isinstance(item, dict) or set(item) != {'id', 'answer'}
                or not isinstance(item['id'], str) or not isinstance(item['answer'], str)
                or item['id'] in answers):
            raise ValueError('invalid/duplicate answer')
        answers[item['id']] = item['answer']
    if set(answers) != {task['id'] for task in tasks}:
        raise ValueError('IDs do not match request')
    return answers


def normalized_row(task, answer, provenance):
    assistant = {'role': 'assistant', 'content': answer}
    if task['category'] == 'tools':
        call = strict_json(answer)
        assistant = {'role': 'assistant', 'content': '', 'tool_calls': [
            {'type': 'function', 'function': call}]}
    row = {key: task[key] for key in ('id', 'split', 'category')}
    row.update(messages=[{'role': 'user', 'content': task['prompt']}, assistant],
               teacher=provenance)
    if 'tools' in task:
        row['tools'] = task['tools']
    return row


def inspect_attempt(directory, tasks):
    metadata = read_json(directory / 'attempt.json')
    if metadata['status'] != 'finished':
        raise CollectionError('interrupted attempt: refusing ambiguous automatic re-invocation')
    if metadata['model'] != MODEL or metadata['case_ids'] != [task['id'] for task in tasks]:
        raise CollectionError('attempt identity mismatch')
    for name, expected in metadata['hashes'].items():
        if digest((directory / name).read_bytes()) != expected:
            raise CollectionError('attempt evidence hash mismatch')
    if metadata.get('fatal'):
        save_json(directory / 'validation.json', {
            'receipts': [{'id': task['id'], 'accepted': False,
                          'reason': 'fatal teacher availability failure'} for task in tasks],
            'accepted': 0, 'rejected': len(tasks)})
        raise CollectionError('teacher unavailable/auth/quota/capacity; no retry')
    receipts, rows = [], []
    try:
        if metadata['returncode'] != 0:
            raise CollectionError('teacher process failed')
        check_events((directory / 'events.jsonl').read_text())
        answers = answer_map(read_json(directory / 'response.json'), tasks)
        for task in tasks:
            answer = answers[task['id']]
            receipt = validate(task, answer)
            receipts.append(receipt)
            if receipt['accepted']:
                provenance = {'requested_model': MODEL, 'attempt': directory.name,
                              'response_sha256': metadata['hashes']['response.json'],
                              'events_sha256': metadata['hashes']['events.jsonl'],
                              'answer_sha256': digest(answer.encode()),
                              'raw_answer': answer}
                rows.append(normalized_row(task, answer, provenance))
    except (ValueError, KeyError, OSError, CollectionError) as error:
        receipts = [{'id': task['id'], 'accepted': False,
                     'reason': str(error)[:160]} for task in tasks]
        rows = []
    save_json(directory / 'validation.json', {'receipts': receipts,
              'accepted': len(rows), 'rejected': len(tasks) - len(rows)})
    return rows


def invoke(directory, tasks, root, timeout, repair, runner):
    directory.mkdir()
    schema, response = directory / 'schema.json', directory / 'response.json'
    save_json(schema, SCHEMA)
    prompt = make_prompt(tasks, repair)
    (directory / 'prompt.txt').write_text(prompt)
    command = command_for(schema, response, prompt)
    metadata = {'status': 'started', 'model': MODEL, 'case_ids': [task['id'] for task in tasks],
                'command': command, 'timeout_seconds': timeout}
    save_json(directory / 'attempt.json', metadata)
    stdout, stderr, returncode = '', '', -1
    try:
        result = runner(command, cwd=root, capture_output=True, text=True, timeout=timeout)
        stdout, stderr, returncode = result.stdout, result.stderr, result.returncode
    except subprocess.TimeoutExpired as error:
        stdout, stderr = error.stdout or '', error.stderr or ''
        if isinstance(stdout, bytes): stdout = stdout.decode(errors='replace')
        if isinstance(stderr, bytes): stderr = stderr.decode(errors='replace')
        stderr += '\ncollector timeout'
    except OSError:
        stderr = 'teacher executable unavailable'
    (directory / 'events.jsonl').write_text(stdout)
    (directory / 'stderr.txt').write_text(stderr)
    # Fatal classifier examines errors, not benign agent answers containing words like quota.
    error_events = []
    for line in stdout.splitlines():
        try:
            event = strict_json(line)
            if event.get('type') in ('error', 'turn.failed'):
                error_events.append(line)
        except (ValueError, AttributeError):
            pass
    errors = (stderr + '\n' + '\n'.join(error_events)).lower()
    fatal = any(word in errors for word in FATAL) or 'unavailable' in errors
    names = ['schema.json', 'prompt.txt', 'events.jsonl', 'stderr.txt']
    if response.exists(): names.append('response.json')
    metadata.update(status='finished', returncode=returncode, fatal=fatal,
                    hashes={name: digest((directory / name).read_bytes()) for name in names})
    save_json(directory / 'attempt.json', metadata)


def publish(out, tasks, rows):
    ordered = [rows[task['id']] for task in tasks if task['id'] in rows]
    data = ''.join(canonical(row) + '\n' for row in ordered)
    temporary = out / 'accepted.jsonl.tmp'
    temporary.write_text(data)
    temporary.replace(out / 'accepted.jsonl')
    summary = {'model': MODEL, 'accepted': len(ordered), 'rejected': len(tasks) - len(ordered),
               'complete': len(ordered) == 160, 'accepted_sha256': digest(data.encode())}
    save_json(out / 'summary.json', summary)
    return summary


def collect(root, out, batch_size=8, timeout=180, runner=subprocess.run):
    root, out = Path(root).resolve(), Path(out).resolve()
    if not root.is_dir() or not 8 <= batch_size <= 16 or not 0 < timeout <= 180:
        raise ValueError('require existing root, batch size 8..16, timeout 0..180')
    tasks = build_corpus()
    assert math.ceil(len(tasks) / batch_size) <= 20
    out.mkdir(parents=True, exist_ok=True)
    # Exclusive owner, released even on exceptions; an abrupt death leaves a manual-review fence.
    lock = out / 'collector.lock'
    try:
        descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as error:
        raise CollectionError('collector locked; review interrupted owner before removing lock') from error
    os.close(descriptor)
    rows = {}
    try:
        identity = {'model': MODEL, 'batch_size': batch_size, 'corpus_sha256': digest(canonical(tasks).encode()),
                    'validator_sha256': digest(Path(__file__).with_name('corpus.py').read_bytes()),
                    'collector_sha256': digest(Path(__file__).read_bytes()), 'root': str(root)}
        manifest = out / 'manifest.json'
        if manifest.exists():
            if read_json(manifest) != identity:
                raise CollectionError('resume manifest mismatch')
        else:
            if any(out.glob('batch-*')):
                raise CollectionError('orphan batch evidence without manifest')
            save_json(manifest, identity)
        summary = publish(out, tasks, rows) if not (out / 'summary.json').exists() else read_json(out / 'summary.json')
        for index, start in enumerate(range(0, len(tasks), batch_size)):
            batch = tasks[start:start + batch_size]
            pending = batch
            for attempt in range(2):
                directory = out / f'batch-{index:02d}-{attempt}'
                if not directory.exists():
                    invoke(directory, pending, root, timeout, attempt == 1, runner)
                accepted = inspect_attempt(directory, pending)
                rows.update({row['id']: row for row in accepted})
                summary = publish(out, tasks, rows)
                print(f'batch {index + 1} attempt {attempt + 1}: {len(accepted)}/{len(pending)} accepted; total {len(rows)}/160', flush=True)
                pending = [task for task in batch if task['id'] not in rows]
                if not pending:
                    break
            if pending:
                raise CollectionError('batch remains invalid after one repair; progress retained')
        if not summary['complete']:
            raise CollectionError('generation incomplete')
        return summary
    finally:
        # Do not rewrite an old accepted projection on preflight or evidence failure.
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--timeout', type=float, default=180)
    args = parser.parse_args()
    try:
        summary = collect(args.root, args.out, args.batch_size, args.timeout)
    except (CollectionError, ValueError, OSError) as error:
        print(f'Collection stopped: {error}', file=sys.stderr)
        return 1
    print(canonical(summary))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())