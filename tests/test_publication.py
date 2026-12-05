# SPDX-License-Identifier: Apache-2.0
"""Bounded source-release checks, not a comprehensive secret scanner."""
from pathlib import Path
import re
import json
import hashlib
import struct
import unittest

ROOT = Path(__file__).resolve().parents[1]
IGNORED = {'.git', '.local', '__pycache__'}
FORBIDDEN_SUFFIXES = {'.safetensors', '.bin', '.pt', '.pth', '.gguf', '.jsonl',
                      '.log', '.zip', '.pyc', '.pem', '.key'}


def public_files():
    return [path for path in ROOT.rglob('*') if path.is_file()
            and not any(part in IGNORED or part.startswith(('.pipeline-test-', '.recipe-test-'))
                        for part in path.relative_to(ROOT).parts)]


class PublicationTests(unittest.TestCase):
    def test_no_bundled_artifacts_private_state_or_credentials(self):
        for path in public_files():
            relative = path.relative_to(ROOT)
            with self.subTest(path=str(relative)):
                self.assertNotIn(path.suffix, FORBIDDEN_SUFFIXES)
                self.assertFalse(set(relative.parts) & {'private_ops', 'teacher', 'models'})
                self.assertNotEqual(path.name, '.env')
                self.assertNotEqual(path.name, 'auth.json')

    def test_no_personal_paths_private_addresses_or_private_key_blocks(self):
        personal_path = re.compile(r'/(?:Users|Volumes)/|/home/(?!operator(?:/|\b))[\w.-]+')
        private_address = re.compile(r'\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b')
        private_key = re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----')
        token = re.compile(r'\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|sk-[A-Za-z0-9_-]{32,})\b')
        for path in public_files():
            if path.suffix == '.png':
                continue  # Exact allowed image set, header and digest checked below.
            with self.subTest(path=str(path.relative_to(ROOT))):
                text = path.read_text(encoding='utf-8')
                self.assertIsNone(personal_path.search(text))
                self.assertIsNone(private_address.search(text))
                self.assertIsNone(private_key.search(text))
                self.assertIsNone(token.search(text))

    def test_infographic_is_exact_reviewed_png_with_provenance(self):
        expected = ROOT / 'assets/qwen4-astra-songe-benchmarks.png'
        self.assertEqual({p for p in public_files() if p.suffix == '.png'}, {expected})
        payload = expected.read_bytes()
        metadata = json.loads((ROOT / 'assets/infographic-data.json').read_text())
        self.assertEqual(payload[:8], b'\x89PNG\r\n\x1a\n')
        self.assertEqual(payload[12:16], b'IHDR')
        self.assertEqual(struct.unpack('>II', payload[16:24]), (1600, 2640))
        self.assertEqual(hashlib.sha256(payload).hexdigest(), metadata['image']['sha256'])
        self.assertLess(len(payload), 5_000_000)
        self.assertFalse(metadata['songe_canary']['automatic_learning_enabled'])
        self.assertEqual(metadata['songe_canary']['outcome'], 'rejected')
        self.assertEqual(metadata['looping']['gpu_benchmark_status'], 'pending')

    def test_documented_relative_markdown_links_resolve(self):
        for path in [ROOT / 'README.md', *(ROOT / 'docs').glob('*.md')]:
            for link in re.findall(r'\]\(([^)]+)\)', path.read_text()):
                if '://' not in link and not link.startswith('#'):
                    with self.subTest(path=path.name, link=link):
                        self.assertTrue((path.parent / link.split('#')[0]).exists())

    def test_exactly_three_overlay_source_files(self):
        self.assertEqual({path.name for path in (ROOT / 'lora-overlay').glob('*.py')},
                         {'qwen4_lora_geometry.py', 'sitecustomize.py', 'test_geometry.py'})


if __name__ == '__main__':
    unittest.main()
