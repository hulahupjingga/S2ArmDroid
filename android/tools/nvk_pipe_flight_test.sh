#!/usr/bin/env bash
# 配方级在途表（android/native/nvn/nvn_pipe_flight.c）宿主单测：同配方合并 / 不同配方不排队 / 失败传播 /
# 表满 / 认领后复检命中。纯逻辑，无 GPU。
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
cc="${CC:-cc}"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
"$cc" -std=gnu11 -O1 -Wall -Wextra -Werror -pthread -D_GNU_SOURCE \
  -I "$repo/android/native/nvn" \
  -o "$tmp/t" "$repo/android/tests/nvn_pipe_flight_test.c" "$repo/android/native/nvn/nvn_pipe_flight.c"
"$tmp/t"

# 前台编译优先与同配方等待共用上面的在途表。
"$cc" -std=gnu11 -O1 -Wall -Wextra -Werror -pthread -I "$repo/android/native/nvn" \
  -o "$tmp/gate" "$repo/android/tests/pipe_compile_gate_test.c" "$repo/android/native/nvn/nvn_pipe_flight.c"
"$tmp/gate"

if [[ ${1:-} == --mutations ]]; then
    # 只改临时副本。超时、崩溃或编译不通过不能代替指定判据。
    python3 - "$repo" "$tmp" "$cc" <<'PY'
from pathlib import Path
import subprocess, sys
root, out, cc = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
src = root / 'android/native/nvn'
gate = 'backend_vulkan_pipe_gate.inc'
text = (src / gate).read_text()
for name, old, new, reason in (
    ('overbook', 'g_bg_active >= g_bg_limit', 'g_bg_active > g_bg_limit', 'background cap'),
    ('no-priority', 'if (g_fg_active) return 1;', 'if (0) return 1;', 'foreground has priority'),
    ('serial-demand', 'if (p == PIPE_DEMAND) return 0;', 'if (p == PIPE_DEMAND) return g_fg_active;', 'demand runs alongside foreground'),
    ('no-inherit', 'w->priority > p && pi_eq', '0 && pi_eq', 'foreground join promotes matching builder'),
    ('warm-steals', 'pipe_gate_priority(q) > PIPE_WARM', 'pipe_gate_priority(q) > PIPE_FG', 'queued demand owns next slot'),
    ('no-wake', 'g_gate_sampling = 0;\n    pthread_cond_broadcast(&g_gate_cv);',
     'g_gate_sampling = 0;', 'close wakes builder'),
    ('ignore-cpu', 'cpu_inf <= 1.85', 'cpu_inf <= 5', 'reject weak samples'),
    ('block-foreground', 'if (p == PIPE_FG) return 0;', 'if (p == PIPE_FG) return g_bg_active >= g_bg_limit;', 'foreground bypass'),
):
    assert text.count(old) == 1
    (out / gate).write_text(text.replace(old, new))
    exe = out / name
    subprocess.run([cc, '-std=gnu11', '-O1', '-Wall', '-Wextra', '-Werror', '-pthread',
                    '-I', str(out), '-I', str(src), str(root / 'android/tests/pipe_compile_gate_test.c'),
                    str(src / 'nvn_pipe_flight.c'), '-o', str(exe)], check=True)
    result = subprocess.run([str(exe)], timeout=10, text=True, capture_output=True)
    if result.returncode != 1 or 'FAIL ' + reason not in result.stderr:
        raise SystemExit(f'{name} rc={result.returncode}: {result.stderr}')
    print(f'{name}: expected failure: {reason}')
PY
fi
