# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests. All collector teacher responses are explicitly FAKE fixtures."""
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import collect_teacher as collector
from corpus import build_corpus, canonical, check_python_ast, public_task, validate

ROOT = Path(__file__).resolve().parent


def fixture_answer(task):
    """FAKE response for offline orchestration testing, never generation output."""
    oracle = task['oracle']
    return oracle if isinstance(oracle, str) else canonical(oracle)


class FakeTeacher:
    """No external processes or model APIs: writes only labelled synthetic fixtures."""
    def __init__(self, failure=None):
        self.calls = []
        self.failure = failure
        self.tasks = {task['id']: task for task in build_corpus()}

    def __call__(self, command, **kwargs):
        self.calls.append(command)
        cases = json.loads(command[-1][command[-1].index('[{'):])
        for case in cases:
            assert not {'oracle', 'tests', 'expression'} & set(case)
        answers = [{'id': case['id'], 'answer': fixture_answer(self.tasks[case['id']])} for case in cases]
        events = [{'type': 'thread.started', 'thread_id': 'FAKE-OFFLINE-FIXTURE'},
                  {'type': 'turn.started'},
                  {'type': 'item.completed', 'item': {'type': 'agent_message', 'text': 'FAKE FIXTURE'}},
                  {'type': 'turn.completed', 'usage': {}}]
        failure = self.failure(len(self.calls), answers, events) if self.failure else None
        if failure == 'timeout':
            raise subprocess.TimeoutExpired(command, kwargs['timeout'], output='{"type":"turn.started"}\n')
        if failure == 'missing':
            raise FileNotFoundError('FAKE missing executable')
        response = Path(command[command.index('-o') + 1])
        response.write_text(canonical({'answers': answers}))
        return subprocess.CompletedProcess(command, 1 if failure == 'quota' else 0,
                                           ''.join(canonical(event) + '\n' for event in events),
                                           'FAKE quota exceeded' if failure == 'quota' else '')


class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = build_corpus()

    def test_deterministic_balanced_counts(self):
        self.assertEqual(self.tasks, build_corpus())
        self.assertEqual(len(self.tasks), 160)
        self.assertEqual(Counter(t['split'] for t in self.tasks), {'train': 128, 'heldout': 32})
        self.assertEqual(Counter(t['category'] for t in self.tasks), dict.fromkeys(('json', 'math', 'tools', 'python'), 40))
        for category in ('json', 'math', 'tools', 'python'):
            self.assertEqual(Counter(t['split'] for t in self.tasks if t['category'] == category), {'train': 32, 'heldout': 8})

    def test_split_disjoint_questions_groups_ids(self):
        for field in ('id', 'prompt', 'group'):
            train = {t[field] for t in self.tasks if t['split'] == 'train'}
            heldout = {t[field] for t in self.tasks if t['split'] == 'heldout'}
            self.assertFalse(train & heldout)
        self.assertEqual(len({t['prompt'] for t in self.tasks}), 160)

    def test_all_oracles_validate(self):
        for task in self.tasks:
            with self.subTest(id=task['id']):
                self.assertTrue(validate(task, fixture_answer(task))['accepted'])

    def test_math_oracles_independent_decimal_evaluation(self):
        # Tokenize numbers as Decimal; only generated arithmetic operators occur.
        import re
        for task in self.tasks:
            if task['category'] != 'math': continue
            expression = re.sub(r'\d+(?:\.\d+)?', lambda match: f'Decimal("{match[0]}")', task['expression'])
            actual = eval(expression, {'__builtins__': {}, 'Decimal': Decimal})
            self.assertEqual(actual, Decimal(task['oracle']))
            self.assertFalse(validate(task, str(actual + Decimal('0.01')))['accepted'])

    def test_json_populated_not_schema_and_exact_types(self):
        for task in self.tasks:
            if task['category'] != 'json': continue
            self.assertFalse(validate(task, '{"type":"object"}')['accepted'])
            wrong = dict(task['oracle'], units=True)
            self.assertFalse(validate(task, canonical(wrong))['accepted'])
            wrong = dict(task['oracle'], units=task['oracle']['units'] + 1)
            self.assertFalse(validate(task, canonical(wrong))['accepted'])

    def test_tools_multiple_schemas_and_wrong_args(self):
        for task in self.tasks:
            if task['category'] != 'tools': continue
            self.assertEqual(len(task['tools']), 3)
            self.assertIn(task['oracle']['name'], [tool['function']['name'] for tool in task['tools']])
            wrong = dict(task['oracle'], arguments={'wrong': 'R-001'})
            self.assertFalse(validate(task, canonical(wrong))['accepted'])
            wrong = dict(task['oracle'], name='lookup_weather')
            self.assertFalse(validate(task, canonical(wrong))['accepted'])

    def test_public_tasks_never_expose_oracles(self):
        for task in self.tasks:
            self.assertEqual(set(public_task(task)), {'id', 'prompt', 'tools'} if 'tools' in task else {'id', 'prompt'})

    def test_answer_size_budget_proxy(self):
        # Conservative ASCII four-characters/token estimate, not a tokenizer proof.
        for task in self.tasks:
            self.assertLess(len(task['prompt']) + len(fixture_answer(task)), 3000)

    def test_duplicate_keys_nan_nonstring_rejected(self):
        task = self.tasks[0]
        for answer in ('{"x":1,"x":2}', '{"x":NaN}', None, {}, 'x' * 16001):
            self.assertFalse(validate(task, answer)['accepted'])


class SandboxTests(unittest.TestCase):
    def setUp(self):
        self.task = next(t for t in build_corpus() if t['category'] == 'python')

    def test_wrong_function_and_constant_fail_genuine_cases(self):
        for source in ('def other(rows):\n return rows', 'def transform(rows):\n return []',
                       'def transform(rows):\n return [0, 1, 2, 3]'):
            self.assertFalse(validate(self.task, source)['accepted'])

    def test_files_network_import_dunder_nested_payloads_rejected(self):
        bodies = ('import os\n return []', "return open('secret').read()",
                  "return __import__('socket').socket()", 'return rows.__class__',
                  'return getattr(rows, "append")([])', 'global rows\n return []',
                  'def evil():\n  return 1\n return evil()', 'class X:\n  pass\n return []',
                  'return eval("1")', 'return (lambda: 1)()',
                  'return transform(rows)', 'return rows.pop()', 'nonlocal rows\n return []')
        for body in bodies:
            with self.subTest(body=body):
                self.assertFalse(validate(self.task, 'def transform(rows):\n ' + body.replace('\n', '\n '))['accepted'])

    def test_decorators_annotations_top_level_and_defaults_rejected(self):
        for source in ('@list\ndef transform(rows):\n return []',
                       'def transform(rows=open("x")):\n return []',
                       'def transform(rows: int):\n return []',
                       'x=1\ndef transform(rows):\n return []',
                       'async def transform(rows):\n return []'):
            self.assertFalse(validate(self.task, source)['accepted'])

    def test_runaway_loop_bounded_in_real_child(self):
        source = 'def transform(rows):\n for i in range(1000000000000):\n  pass\n return []'
        check_python_ast(source)
        self.assertFalse(validate(self.task, source)['accepted'])

    def test_while_and_power_not_allowed(self):
        for source in ('def transform(rows):\n while True:\n  pass',
                       'def transform(rows):\n return 2 ** 1000000000'):
            self.assertFalse(validate(self.task, source)['accepted'])

    def test_child_has_empty_environment_isolation_and_deadline(self):
        with patch('corpus.subprocess.run', return_value=subprocess.CompletedProcess([], 0, 'wrong\n', '')) as run:
            self.assertFalse(validate(self.task, self.task['oracle'])['accepted'])
        args, kwargs = run.call_args
        self.assertIn('-I', args[0])
        self.assertIn('-S', args[0])
        self.assertEqual(kwargs['env'], {})
        self.assertEqual(kwargs['timeout'], 3)


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='.pipeline-test-', dir=ROOT)
        self.addCleanup(self.temporary.cleanup)
        self.out = Path(self.temporary.name) / 'output'

    def collect(self, fake, **kwargs):
        return collector.collect(ROOT, self.out, runner=fake, **kwargs)

    def test_complete_fake_run_and_resume_zero_calls(self):
        fake = FakeTeacher()
        summary = self.collect(fake)
        self.assertEqual(len(fake.calls), 20)
        self.assertTrue(summary['complete'])
        rows = [json.loads(line) for line in (self.out / 'accepted.jsonl').read_text().splitlines()]
        self.assertEqual(len(rows), 160)
        for row in rows:
            self.assertEqual(row['teacher']['requested_model'], collector.MODEL)
            if row['category'] == 'tools':
                assistant = row['messages'][-1]
                self.assertEqual(assistant['content'], '')
                self.assertIsInstance(assistant['tool_calls'][0]['function']['arguments'], dict)
            else:
                self.assertEqual(row['messages'][-1]['content'], row['teacher']['raw_answer'])
        resumed = FakeTeacher()
        self.assertEqual(self.collect(resumed), summary)
        self.assertEqual(resumed.calls, [])

    def test_one_repair_only_and_partial_acceptance(self):
        def failure(count, answers, events):
            if count == 1: answers[0]['answer'] = 'incorrect FAKE fixture'
        fake = FakeTeacher(failure)
        self.assertTrue(self.collect(fake)['complete'])
        self.assertEqual(len(fake.calls), 21)
        repaired = collector.read_json(self.out / 'batch-00-1' / 'attempt.json')
        self.assertEqual(repaired['case_ids'], ['json-00-0'])

    def test_repair_exhaustion_retains_progress_and_never_retries_on_resume(self):
        def failure(count, answers, events):
            answers[0]['answer'] = 'incorrect FAKE fixture'
        fake = FakeTeacher(failure)
        with self.assertRaises(collector.CollectionError): self.collect(fake)
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(collector.read_json(self.out / 'summary.json')['accepted'], 7)
        resumed = FakeTeacher()
        with self.assertRaises(collector.CollectionError): self.collect(resumed)
        self.assertEqual(resumed.calls, [])

    def test_quota_abort_no_repair_and_resume_no_retry(self):
        fake = FakeTeacher(lambda count, answers, events: 'quota' if count == 2 else None)
        with self.assertRaises(collector.CollectionError): self.collect(fake)
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(collector.read_json(self.out / 'summary.json')['accepted'], 8)
        resumed = FakeTeacher()
        with self.assertRaises(collector.CollectionError): self.collect(resumed)
        self.assertEqual(resumed.calls, [])

    def test_auth_capacity_fatal_classifier(self):
        for word in ('authentication required', 'capacity exhausted', '401 unauthorized'):
            out = self.out / word.split()[0]
            def fake(command, **kwargs):
                return subprocess.CompletedProcess(command, 1, '', word)
            with self.assertRaises(collector.CollectionError):
                collector.collect(ROOT, out, runner=fake)
            self.assertFalse((out / 'batch-00-1').exists())

    def test_missing_cli_preserves_evidence(self):
        fake = FakeTeacher(lambda *args: 'missing')
        with self.assertRaises(collector.CollectionError): self.collect(fake)
        self.assertEqual(len(fake.calls), 1)
        self.assertTrue((self.out / 'batch-00-0' / 'stderr.txt').exists())

    def test_timeout_raw_events_retained_and_single_repair(self):
        fake = FakeTeacher(lambda *args: 'timeout')
        with self.assertRaises(collector.CollectionError): self.collect(fake)
        self.assertEqual(len(fake.calls), 2)
        self.assertIn('turn.started', (self.out / 'batch-00-0' / 'events.jsonl').read_text())

    def test_tool_execution_rejects_entire_batch(self):
        def failure(count, answers, events):
            events.insert(1, {'type': 'item.completed', 'item': {'type': 'command_execution', 'command': 'FAKE forbidden'}})
        fake = FakeTeacher(failure)
        with self.assertRaises(collector.CollectionError): self.collect(fake)
        self.assertEqual(collector.read_json(self.out / 'summary.json')['accepted'], 0)
        self.assertEqual(len(fake.calls), 2)

    def test_malformed_duplicate_missing_ids_rejected(self):
        tasks = build_corpus()[:8]
        for answers in ([], [{'id': tasks[0]['id'], 'answer': 'x'}] * 8,
                        [{'id': 'unknown', 'answer': 'x'}]):
            with self.assertRaises(ValueError): collector.answer_map({'answers': answers}, tasks)

    def test_unknown_event_missing_completion_and_model_mismatch(self):
        for events in ([{'type': 'item.completed', 'item': {'type': 'mcp_tool_call'}}],
                       [{'type': 'turn.started'}],
                       [{'type': 'turn.completed', 'model': 'other-model'}],
                       [{'type': 'new_unknown_event'}]):
            with self.assertRaises(collector.CollectionError): collector.check_events('\n'.join(canonical(e) for e in events))

    def test_resume_hash_tamper_fails_closed(self):
        fake = FakeTeacher(lambda count, answers, events: 'quota' if count == 2 else None)
        with self.assertRaises(collector.CollectionError): self.collect(fake)
        (self.out / 'batch-00-0' / 'response.json').write_text('{}')
        resumed = FakeTeacher()
        with self.assertRaisesRegex(collector.CollectionError, 'hash mismatch'): self.collect(resumed)
        self.assertEqual(resumed.calls, [])

    def test_configuration_and_prompt_no_oracles(self):
        tasks = build_corpus()
        command = collector.command_for(Path('schema.json'), Path('response.json'), collector.make_prompt(tasks[-8:]))
        self.assertEqual(command[:9], ['codex', 'exec', '--ignore-user-config', '--skip-git-repo-check', '--ephemeral', '-m', 'gpt-6-astra', '-s', 'read-only'])
        self.assertIn('approval_policy="never"', command)
        self.assertIn('model_reasoning_effort="low"', command)
        self.assertNotIn('"tests":', command[-1])
        self.assertNotIn('"oracle":', command[-1])
        with self.assertRaises(ValueError): self.collect(FakeTeacher(), batch_size=7)

    def test_interrupted_attempt_refuses_ambiguous_retry(self):
        self.out.mkdir()
        tasks = build_corpus()[:8]
        directory = self.out / 'interrupted'
        directory.mkdir()
        collector.save_json(directory / 'attempt.json', {'status': 'started'})
        with self.assertRaisesRegex(collector.CollectionError, 'interrupted'):
            collector.inspect_attempt(directory, tasks)

    def test_error_event_capacity_zero_exit_stops_without_repair(self):
        def failure(count, answers, events):
            events.append({'type': 'turn.failed', 'error': {'message': 'FAKE capacity exhausted'}})
        fake = FakeTeacher(failure)
        with self.assertRaises(collector.CollectionError): self.collect(fake)
        self.assertEqual(len(fake.calls), 1)
        receipt = collector.read_json(self.out / 'batch-00-0' / 'validation.json')
        self.assertEqual(receipt['rejected'], 8)
        self.assertEqual(collector.read_json(self.out / 'summary.json')['accepted'], 0)

    def test_resume_changed_batch_layout_refused_before_calls(self):
        fake = FakeTeacher(lambda *args: 'quota')
        with self.assertRaises(collector.CollectionError): self.collect(fake)
        resumed = FakeTeacher()
        with self.assertRaisesRegex(collector.CollectionError, 'manifest mismatch'):
            self.collect(resumed, batch_size=16)
        self.assertEqual(resumed.calls, [])

    def test_event_nonobject_item_rejected(self):
        with self.assertRaises(collector.CollectionError):
            collector.check_events(canonical({'type': 'item.completed', 'item': 'FAKE malformed'}))

    def test_exclusive_collector_lock(self):
        self.out.mkdir()
        (self.out / 'collector.lock').write_text('FAKE locked owner')
        fake = FakeTeacher()
        with self.assertRaisesRegex(collector.CollectionError, 'locked'): self.collect(fake)
        self.assertEqual(fake.calls, [])


if __name__ == '__main__':
    unittest.main()