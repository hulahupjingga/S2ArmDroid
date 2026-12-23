#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 S2Arm contributors

"""Step 2D8-C 写保护预过滤 + resolve_log 整字快清宿主单测与点变异负对照。

正对照：t_dirty_fast_clear 全绿（普通编译 + ASan/UBSan）。
负对照：在 build/dirty-fast-clear-mutations/ 副本里对 nvn_dirty.c / rp_buf.c 做点变异，每项必红。

用法：python3 graphics/nvn/tests/dirty_fast_clear_mutation_test.py
"""
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REPLAY = ROOT / 'graphics/nvn/replay'
DIRTY_DIR = ROOT / 'graphics/nvn/gfx/nvn'
BUF = REPLAY / 'rp_buf.c'
DIRTY = DIRTY_DIR / 'nvn_dirty.c'
TEST = Path(__file__).with_name('t_dirty_fast_clear.c')
OUT = ROOT / 'build/dirty-fast-clear-mutations'
OUT.mkdir(parents=True, exist_ok=True)
CC = shlex.split(os.environ.get('CC', 'cc'))
INC = [REPLAY, ROOT / 'runtime/include', ROOT / 'graphics/nvn/backend',
       *(ROOT / 'graphics/nvn' / p for p in ('gfx/nvn', 'gfx/nvn/include', 'gfx/tex', 'gfx'))]
WEAK_LINK = (subprocess.run([sys.executable, str(ROOT / 'tools/weak_link_decl.py'), 'flags', 'replay'],
                            check=True, capture_output=True, text=True).stdout.split()
             if sys.platform == 'darwin' else [])
LINK = (['-Wl,-dead_strip', '-Wl,-exported_symbol,_main', *WEAK_LINK]
        if sys.platform == 'darwin' else ['-Wl,--gc-sections'])


def build_and_run(name, buf_code, dirty_code, strict=False, sanitizers=False):
    d = OUT / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / 'rp_buf.c').write_text(buf_code, encoding='utf-8')
    (d / 'nvn_dirty.c').write_text(dirty_code, encoding='utf-8')
    shutil.copy2(REPLAY / 'rp_buf_alias.inc', d / 'rp_buf_alias.inc')
    exe = d / 't_dirty_fast_clear'
    cmd = [*CC, '-std=c11', '-D_DEFAULT_SOURCE', '-O1', '-g',
           *(['-Wall', '-Wextra', '-Werror'] if strict else ['-w']),
           *(['-fsanitize=address,undefined', '-fno-omit-frame-pointer'] if sanitizers else []),
           '-pthread', '-ffunction-sections', '-fdata-sections',
           '-I' + str(d), *('-I' + str(p) for p in INC),
           *LINK, str(d / 'nvn_dirty.c'), str(TEST), '-o', str(exe)]
    subprocess.run(cmd, check=True, cwd=ROOT)
    env = dict(os.environ)
    if sanitizers:
        env['ASAN_OPTIONS'] = 'detect_leaks=0'
    return subprocess.run([str(exe)], capture_output=True, text=True, cwd=ROOT, timeout=60, env=env)


MUTANTS = [
    (
        'nvn_dirty.c',
        '忽略并发 PG_BUSY 仍假报 all_armed=1',
        'if (!took && i >= p && i <= q && cur != PG_PROT) all_armed = 0;',
        'if (0 && !took && i >= p && i <= q && cur != PG_PROT) all_armed = 0;',
        '并发 PG_BUSY 竞态期间 protect_armed 必须返回 0',
    ),
    (
        'nvn_dirty.c',
        'mprotect 失败后漏标不可靠且假报 all_armed=1',
        'tracking_mark_unreliable(); all_armed = 0;',   # integ13：与 integ12 合流后改走 tracking_mark_unreliable（带日志作废栅栏）
        '(void)0;',
        'mprotect 失败时 protect_armed 必须返回 0',
    ),
    (
        'rp_buf.c',
        '批量清零漏更新 stale_sum',
        'm->stale[w] &= ~mask;\n        if (!m->stale[w]) m->stale_sum[w >> 6] &= ~(1ull << (w & 63));',
        'm->stale[w] &= ~mask;\n        if (0 && !m->stale[w]) m->stale_sum[w >> 6] &= ~(1ull << (w & 63));',
        '字 1 清零后 stale_sum bit 1 精确清零',
    ),
    (
        'rp_buf.c',
        '非对齐尾字掩码多清一位（off-by-1）',
        'const uint64_t hi = w == (q >> 6) ? (q & 63) : 63;',
        'const uint64_t hi = w == (q >> 6) ? ((q & 63) < 63 ? (q & 63) + 1 : 63) : 63;',
        '字 2 非对齐尾掩码精确清位 128..130 且保留 131..191',
    ),
    (
        'rp_buf.c',
        '撤掉 nvk_dirty_fast_clear=0 开关（始终走快清）',
        'if (dirty_fast_clear_on() && nvn_dirty_protect_armed) {',
        'if (nvn_dirty_protect_armed) {',
        'fast_clear=0 不走 nvn_dirty_protect_armed',
    ),
    (
        'rp_buf.c',
        '用保护后的代号覆盖拷贝前的写入',
        'const int marked = !armed && !s->untracked;',
        'st = nvn_dirty_now(); if (!st) st = 1; const int marked = !armed && !s->untracked;',
        '保护后开始的写不能被同步代号吞掉，第二轮镜像必须读到 B',
    ),
    (
        'rp_buf.c',
        '未落锁回退路径漏调 ep_bump()',
        '        if (!armed && !s->untracked) ep_bump();',
        '        if (0) ep_bump();',
        '未落锁页 145 必须推进 rp_buf_epoch()',
    ),
]


def main():
    base_buf = BUF.read_text(encoding='utf-8')
    base_dirty = DIRTY.read_text(encoding='utf-8')

    pos = build_and_run('positive', base_buf, base_dirty, strict=True, sanitizers=False)
    if pos.returncode != 0 or '0 项红' not in pos.stdout:
        raise SystemExit('正对照没过\n' + pos.stdout[-2000:] + pos.stderr[-1000:])
    print('正对照：' + pos.stdout.strip(), flush=True)

    asan = build_and_run('positive-asan', base_buf, base_dirty, strict=True, sanitizers=True)
    if asan.returncode != 0 or '0 项红' not in asan.stdout or 'AddressSanitizer' in asan.stderr or 'runtime error' in asan.stderr:
        raise SystemExit('ASan/UBSan 没过\n' + asan.stdout[-2000:] + asan.stderr[-1000:])
    print('ASan/UBSan：' + asan.stdout.strip(), flush=True)

    print('【负对照开始】', flush=True)
    for idx, (target, name, old, new, want) in enumerate(MUTANTS):
        src = base_dirty if target == 'nvn_dirty.c' else base_buf
        cnt = src.count(old)
        if cnt != 1:
            raise SystemExit('%s：变异锚点不唯一（%d 处）' % (name, cnt))
        mbuf = base_buf if target == 'nvn_dirty.c' else base_buf.replace(old, new, 1)
        mdirty = base_dirty.replace(old, new, 1) if target == 'nvn_dirty.c' else base_dirty
        r = build_and_run('m%d' % idx, mbuf, mdirty, strict=False, sanitizers=False)
        if r.returncode == 0:
            raise SystemExit(name + '：变异体居然通过了')
        out = r.stdout + '\n' + r.stderr
        if want not in out:
            reds = [l for l in out.splitlines() if '【红】' in l]
            raise SystemExit('%s：红在别处，期望含 %r\n%s' % (name, want, '\n'.join(reds[:8])))
        print('  %s：已拦住（红在「%s」）' % (name, want), flush=True)
    print('【负对照结束】', flush=True)
    print('PASS: Step 2D8-C 写保护预过滤与整字快清正控+ASan全绿，%d 个变异体全部红在预期处' % len(MUTANTS), flush=True)


if __name__ == '__main__':
    main()
