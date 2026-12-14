# SPDX-License-Identifier: Apache-2.0
"""The serving entry point must name a missing prerequisite before doing anything."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'serve-qwen4.sh'


class ServeScriptPrerequisites(unittest.TestCase):
    def test_missing_adapter_is_reported(self):
        with tempfile.TemporaryDirectory() as empty:
            env = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'HOME': empty,
                   'QWEN4_HOME': empty, 'SONGE_DATA_DIR': empty,
                   'ASTRA_ADAPTER_DIR': empty, 'LORA_OVERLAY': empty}
            result = subprocess.run(['bash', str(SCRIPT)], env=env, capture_output=True,
                                    text=True, timeout=10)
        self.assertEqual(result.returncode, 1)
        self.assertIn('Missing or empty prerequisite', result.stderr)
        self.assertIn('adapter_model.safetensors', result.stderr)


if __name__ == '__main__':
    unittest.main()
