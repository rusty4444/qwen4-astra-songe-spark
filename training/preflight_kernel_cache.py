# SPDX-License-Identifier: Apache-2.0
"""CPU-only, offline check of kernels required by the pinned training image.

The successful native FP8 pilot used these kernel major versions. A tokenizer
preflight alone cannot discover the GPU kernel cache required at model loading.
No kernel is imported or executed here, and no download is permitted.
"""
import json
import os
from pathlib import Path
import re

VERSIONS = {'fla': 3, 'mamba-ssm': 7, 'finegrained-fp8': 4, 'activation': 2, 'einops': 1}


def verify_cache(home, resolver):
    home = Path(home).resolve()
    resolved = {}
    for name, version in VERSIONS.items():
        ref = resolver('kernels-community/' + name, version, local_files_only=True)
        commit = ref.target_commit
        if not re.fullmatch(r'[0-9a-f]{40}', commit):
            raise ValueError('Invalid cached kernel commit: ' + name)
        snapshot = home / 'hub' / ('kernels--kernels-community--' + name) / 'snapshots' / commit
        if not snapshot.is_dir():
            raise ValueError('Missing cached kernel snapshot: ' + name)
        files = 0
        for path in snapshot.rglob('*'):
            target = path.resolve()
            if home not in target.parents:
                raise ValueError('Kernel cache path escapes cache: ' + str(path))
            if path.is_symlink() and not target.exists():
                raise ValueError('Broken kernel cache link: ' + str(path))
            if path.is_file():
                files += 1
        if not files:
            raise ValueError('Empty kernel cache snapshot: ' + name)
        resolved[name] = {'major_version': version, 'commit': commit, 'snapshot_files': files}
    return {'offline': True, 'gpu_execution': False, 'resolved': resolved}


def main():
    if os.environ.get('HF_HUB_OFFLINE') != '1':
        raise ValueError('Kernel cache preflight requires HF_HUB_OFFLINE=1')
    from kernels._internals._versions import resolve_version_spec_as_ref
    receipt = verify_cache(os.environ['HF_HOME'], resolve_version_spec_as_ref)
    Path('/work/kernel-cache-preflight.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()