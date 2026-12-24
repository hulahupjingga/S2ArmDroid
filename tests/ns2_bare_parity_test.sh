#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 S2Arm contributors
# 门禁覆盖：translator/ns2_shaders.py translator/shader_split.py pack/onphone/native_extract/split/* graphics/tools/direct/tests/t_ndsr_bare.py
# 门禁预算：300
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${S2A_PY:-${S2A_PYTHON:-}}
if [ -z "$PY" ]; then
    PY=python3
    for candidate in .venv/bin/python3 build/venv/bin/python3 "$HOME/.s2arm/venv/bin/python3"; do
        if [ -x "$candidate" ]; then PY=$candidate; break; fi
    done
fi
exec "$PY" graphics/tools/direct/tests/t_ndsr_bare.py --parity
