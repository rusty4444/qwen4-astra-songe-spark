# SPDX-License-Identifier: Apache-2.0
"""Portable distribution contracts, not Songe/GPU runtime tests."""
import ast
from pathlib import Path
import re
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / 'songe/patches/qwen4-astra-alpha15.patch'


class SongePatchTests(unittest.TestCase):
    def test_git_parses_patch_and_exact_manifest_file_set(self):
        result = subprocess.run(['git', 'apply', '--numstat', str(PATCH)],
                                cwd=ROOT, capture_output=True, text=True, check=True)
        files = {line.split('\t')[2] for line in result.stdout.splitlines()}
        manifest = (ROOT / 'songe/patched-files.sha256').read_text().splitlines()
        self.assertEqual(files, {line.split('  ', 1)[1] for line in manifest})
        self.assertEqual(len(files), 22)
        self.assertIn('src/songe/artifacts/storage.py', files)
        self.assertTrue({'src/songe/models/inkling.py',
                         'tests/test_inkling_vllm_adapter.py',
                         'tests/test_vllm_sglang.py',
                         'tests/test_vllm_sglang_admin.py'} <= files)
        self.assertTrue(all(p == 'pyproject.toml' or p.startswith(('src/', 'tests/'))
                            for p in files))
        for line in manifest:
            self.assertRegex(line, r'^[a-f0-9]{64}  [\w/.-]+$')

    def test_all_changed_files_have_modification_notices(self):
        sections = PATCH.read_text().split('diff --git ')[1:]
        for section in sections:
            with self.subTest(file=section.splitlines()[0]):
                self.assertIn('+# Modified for Qwen4 FP8/Astra integration', section)
                self.assertIn('+# SPDX-License-Identifier: Apache-2.0', section)

    def test_new_python_files_parse_and_metadata_needs_no_torch(self):
        sections = PATCH.read_text().split('diff --git ')[1:]
        new_files = {}
        for section in sections:
            if '--- /dev/null\n' in section:
                name = section.splitlines()[0].split(' b/')[1]
                text = ''.join(line[1:] for line in section.splitlines(keepends=True)
                               if line.startswith('+') and not line.startswith('+++'))
                ast.parse(text, filename=name)
                new_files[name] = text
        self.assertEqual(len(new_files), 10)
        metadata = new_files['src/songe/models/qwen4.py']
        self.assertIn('framework="np"', metadata)
        self.assertNotRegex(metadata, r'^import torch|^from torch',)
        self.assertIn('def seed_version(', metadata)
        self.assertIn('qwen4-host = ["safetensors==0.8.0"]', PATCH.read_text())

    def test_neutral_user_unit_and_runtime_control(self):
        unit = (ROOT / 'songe/songe-qwen4.service').read_text()
        self.assertIn('ExecStart=%h/songe-qwen4-runtime/bin/python', unit)
        self.assertIn('Environment=SONGE_DATA_DIR=%h/songe-qwen4', unit)
        self.assertIn('Restart=on-failure', unit)
        self.assertNotIn('User=', unit)
        text = PATCH.read_text()
        self.assertIn('"systemctl", "--user", "start", service', text)
        self.assertNotIn('/home/' + 'hermes', text)

    def test_native_memory_binding_and_regressions_are_distributed(self):
        text = PATCH.read_text()
        for contract in (
            'async def guard_process(config, process):',
            '{{.State.Pid}} {{.Image}} {{.Config.User}}',
            'observed_process = await guard_process(self.config, process)',
            'test_guard_observes_container_pid_not_docker_client',
            'test_guard_rejects_unexpected_container_image',
            'Qwen4 worker PID unavailable; refusing unguarded training',
        ):
            self.assertIn(contract, text)
        self.assertNotIn('diff --git a/src/songe/memory.py ', text)

    def test_scoped_start_limit_recovery_and_regression_are_distributed(self):
        text = PATCH.read_text()
        self.assertIn('if result == "start-limit-hit":', text)
        self.assertIn('"systemctl", "--user", "reset-failed", service', text)
        self.assertIn('test_restore_resets_only_scoped_start_limit_after_cleanup', text)
        self.assertIn('test_cleanup_failure_never_starts_inference', text)

    def test_documented_limitations_remain_explicit(self):
        text = (ROOT / 'docs/songe.md').read_text()
        self.assertIn('Native canary result: trained and rejected', text)
        self.assertIn('Candidate adoption and unattended-learning qualification remain unproven', ' '.join(text.split()))
        self.assertIn('Keep automatic dreams disabled', text)
        self.assertIn('NOT Astra supervised NLL', text)
        self.assertIn('kind="base"', text)
        self.assertIn('https://github.com/sous-labs/songe', text)
        self.assertIn('actual official upstream', text)
        self.assertIn('all 22 result hashes', text)
        training = (ROOT / 'docs/training.md').read_text()
        self.assertIn('not a reproduced build', training)
        self.assertIn('not supplied', training.replace('**', ''))


if __name__ == '__main__':
    unittest.main()
