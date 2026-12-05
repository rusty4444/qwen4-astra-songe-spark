#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
# No overlay in PYTHONPATH: sitecustomize requires the real serving environment.
unset PYTHONPATH
python3 -m unittest discover -s training -p 'test_*.py'
python3 -m unittest discover -s tests -p 'test_*.py'
for script in scripts/*.sh; do bash -n "$script"; done
