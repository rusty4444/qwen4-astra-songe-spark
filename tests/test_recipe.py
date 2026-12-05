# SPDX-License-Identifier: Apache-2.0
"""Public CPU contracts; fake modules, containers and credentials only."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.utils = ModuleType('sglang.srt.lora.utils')
        self.pool = ModuleType('sglang.srt.lora.mem_pool')

        def original(name, config, model, layer, vocab=0):
            return (2048, 5120) if name == 'qkv_proj' else (4096, 2048)

        self.original = original
        self.utils.get_hidden_dim = original
        self.pool.get_hidden_dim = original
        self.modules = {}
        for name in ('sglang', 'sglang.srt', 'sglang.srt.lora'):
            self.modules[name] = ModuleType(name)
        self.modules['sglang.srt.lora.utils'] = self.utils
        self.modules['sglang.srt.lora.mem_pool'] = self.pool
        self.modules['sglang.srt.lora'].utils = self.utils
        self.modules['sglang.srt.lora'].mem_pool = self.pool
        spec = importlib.util.spec_from_file_location(
            'geometry_under_test', ROOT / 'lora-overlay/qwen4_lora_geometry.py')
        self.geometry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.geometry)
        self.config = SimpleNamespace(hidden_size=2048, head_dim=256,
                                      num_attention_heads=16,
                                      num_key_value_heads=2, attn_output_gate=True)
        self.model = type('Qwen4ExpForConditionalGeneration', (), {})()

    def install(self):
        with patch.dict(sys.modules, self.modules):
            self.geometry.install()

    def test_gated_qkv_expansion_updates_both_aliases_and_is_idempotent(self):
        self.install()
        function = self.utils.get_hidden_dim
        self.assertEqual(function('qkv_proj', self.config, self.model, 3),
                         (2048, 9216))
        self.assertIs(function, self.pool.get_hidden_dim)
        self.install()
        self.assertIs(function, self.utils.get_hidden_dim)

    def test_other_models_modules_and_ungated_geometry_unchanged(self):
        self.install()
        self.assertEqual(self.utils.get_hidden_dim('qkv_proj', self.config, object(), 3),
                         (2048, 5120))
        self.assertEqual(self.utils.get_hidden_dim('o_proj', self.config, self.model, 3),
                         (4096, 2048))
        self.config.attn_output_gate = False
        self.assertEqual(self.utils.get_hidden_dim('qkv_proj', self.config, self.model, 3),
                         (2048, 5120))

    def test_unexpected_upstream_geometry_refused(self):
        self.utils.get_hidden_dim = lambda *args: (2048, 9216)
        self.install()
        with self.assertRaisesRegex(RuntimeError, 'Unexpected Qwen4'):
            self.utils.get_hidden_dim('qkv_proj', self.config, self.model, 3)

    def test_head_dimension_fallback(self):
        del self.config.head_dim
        # Labelled fake upstream shape matching hidden_size // heads = 128.
        self.utils.get_hidden_dim = lambda *args: (2048, 2560)
        self.install()
        self.assertEqual(self.utils.get_hidden_dim('qkv_proj', self.config, self.model, 3),
                         (2048, 4608))


class ShellTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='.recipe-test-', dir=ROOT)
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        self.runtime = self.home / 'runtime'
        self.data = self.home / 'songe'
        self.adapter = self.home / 'seed'
        self.overlay = self.home / 'overlay'
        self.required = [
            self.runtime / 'models/qwen4-fp8-abliterated/config.json',
            self.runtime / 'models/dflash2/config.json',
            self.runtime / 'recipe/launch/memguard.sh',
            self.data / 'upstream-admin-key',
            self.adapter / 'adapter_model.safetensors',
            self.adapter / 'adapter_config.json',
            self.overlay / 'sitecustomize.py',
            self.overlay / 'qwen4_lora_geometry.py',
        ]
        for path in self.required:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('# Explicit fake CPU fixture\n')
        self.env = dict(os.environ, QWEN4_HOME=str(self.runtime),
                        SONGE_DATA_DIR=str(self.data),
                        ASTRA_ADAPTER_DIR=str(self.adapter),
                        LORA_OVERLAY=str(self.overlay))

    def run_script(self, name, env=None):
        return subprocess.run(['bash', str(ROOT / 'scripts' / name)],
                              env=env or self.env, capture_output=True,
                              text=True, timeout=10)

    def test_preflight_missing_helper_fails_closed(self):
        self.required[2].unlink()
        result = self.run_script('preflight-serving.sh')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('memguard.sh', result.stderr)

    def test_preflight_empty_credential_fails_without_echoing_content(self):
        (self.data / 'upstream-admin-key').write_text('')
        result = self.run_script('preflight-serving.sh')
        self.assertNotEqual(result.returncode, 0)

    def test_preflight_requires_explicit_layout(self):
        env = dict(self.env)
        del env['QWEN4_HOME']
        result = self.run_script('preflight-serving.sh', env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('set QWEN4_HOME', result.stderr)

    def test_preflight_checks_only_local_files(self):
        result = self.run_script('preflight-serving.sh')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('GPU execution NOT verified', result.stdout)
        self.assertNotIn('Explicit fake', result.stdout + result.stderr)

    def test_launcher_arguments_with_fake_docker_never_start_container(self):
        fake_bin = self.home / 'bin'
        fake_bin.mkdir()
        record = self.home / 'docker-args.json'
        docker = fake_bin / 'docker'
        docker.write_text(
            '#!' + sys.executable + '\n'
            'import json, os, pathlib, sys\n'
            'pathlib.Path(os.environ["FAKE_DOCKER_RECORD"]).write_text('
            'json.dumps({"argv":sys.argv[1:],'
            '"admin_present":bool(os.environ.get("SGLANG_ADMIN_API_KEY"))}))\n')
        docker.chmod(0o700)
        env = dict(self.env, PATH=str(fake_bin) + os.pathsep + os.environ['PATH'],
                   FAKE_DOCKER_RECORD=str(record))
        result = self.run_script('serve-qwen4.sh', env)
        self.assertEqual(result.returncode, 0, result.stderr)
        invocation = json.loads(record.read_text())
        args = invocation['argv']
        self.assertTrue(invocation['admin_present'])
        self.assertIn('127.0.0.1:8000:8000', args)
        self.assertIn('astra-ft=' + str(self.adapter), args)
        self.assertIn('--enable-linear-replayssm-spec', args)
        self.assertIn('--no-ple-offload-embedding', args)
        self.assertEqual(args[args.index('--context-length') + 1], '262144')
        self.assertEqual(args[args.index('--mem-fraction-static') + 1], '0.62')
        self.assertIn('lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd', args)
        self.assertNotIn('# Explicit fake CPU fixture', ' '.join(args))
        self.assertNotIn('# Explicit fake CPU fixture', result.stdout + result.stderr)


class SourceContracts(unittest.TestCase):
    def test_python_sources_parse_without_importing_gpu_or_startup_hooks(self):
        for directory in ('training', 'lora-overlay', 'tests'):
            for path in (ROOT / directory).glob('*.py'):
                with self.subTest(path=path.name):
                    ast.parse(path.read_text(), filename=str(path))

    def test_frozen_fp8_training_and_grouped_mm_are_explicit(self):
        tree = ast.parse((ROOT / 'training/train_lora.py').read_text())
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        self.assertTrue(any(any(keyword.arg == 'experts_implementation'
                                 and isinstance(keyword.value, ast.Constant)
                                 and keyword.value.value == 'grouped_mm'
                                 for keyword in call.keywords) for call in calls))
        self.assertTrue(any(isinstance(call.func, ast.Attribute)
                            and call.func.attr == 'requires_grad_'
                            and call.args and isinstance(call.args[0], ast.Constant)
                            and call.args[0].value is False for call in calls))


if __name__ == '__main__':
    unittest.main()
