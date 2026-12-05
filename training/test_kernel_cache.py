# SPDX-License-Identifier: Apache-2.0
"""Synthetic filesystem fixtures only; never import CUDA or contact a hub."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from preflight_kernel_cache import VERSIONS, verify_cache, main


class KernelCacheTests(unittest.TestCase):
    def setUp(self):
        # Publication change: keep synthetic fixtures inside this checkout.
        self.tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name) / 'cache'
        self.commit = '1' * 40  # Explicit synthetic commit identifier, not a real hash.
        self.snapshots = {}
        for name in VERSIONS:
            snapshot = self.home / 'hub' / ('kernels--kernels-community--' + name) / 'snapshots' / self.commit
            snapshot.mkdir(parents=True)
            (snapshot / 'fixture.py').write_text('# labelled fixture, not a kernel\n')
            self.snapshots[name] = snapshot
        self.calls = []

    def resolve(self, repo, version, **kwargs):
        self.calls.append((repo, version, kwargs))
        return SimpleNamespace(target_commit=self.commit)

    def test_complete_offline_metadata(self):
        result = verify_cache(self.home, self.resolve)
        self.assertEqual(set(result['resolved']), set(VERSIONS))
        self.assertTrue(result['offline'])
        self.assertFalse(result['gpu_execution'])
        self.assertTrue(all(k == {'local_files_only': True} for _, _, k in self.calls))

    def test_missing_snapshot(self):
        self.snapshots['fla'].rename(self.snapshots['fla'].with_name('missing'))
        with self.assertRaisesRegex(ValueError, 'Missing'): verify_cache(self.home, self.resolve)

    def test_broken_link(self):
        (self.snapshots['fla'] / 'broken').symlink_to('missing')
        with self.assertRaisesRegex(ValueError, 'Broken'): verify_cache(self.home, self.resolve)

    def test_escape_link(self):
        (self.snapshots['fla'] / 'escape').symlink_to(Path(self.tmp.name))
        with self.assertRaisesRegex(ValueError, 'escapes'): verify_cache(self.home, self.resolve)

    def test_invalid_commit(self):
        with self.assertRaisesRegex(ValueError, 'Invalid'):
            verify_cache(self.home, lambda *a, **k: SimpleNamespace(target_commit='bad'))

    def test_empty_snapshot(self):
        (self.snapshots['fla'] / 'fixture.py').unlink()
        with self.assertRaisesRegex(ValueError, 'Empty'): verify_cache(self.home, self.resolve)

    def test_resolver_failure_propagates(self):
        def fail(*a, **k): raise ValueError('not cached')
        with self.assertRaisesRegex(ValueError, 'not cached'): verify_cache(self.home, fail)

    def test_main_requires_offline_mode(self):
        with patch.dict('os.environ', {}, clear=True):
            with self.assertRaisesRegex(ValueError, 'HF_HUB_OFFLINE'): main()


if __name__ == '__main__': unittest.main()