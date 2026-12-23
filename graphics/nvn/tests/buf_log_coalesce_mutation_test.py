#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 S2Arm contributors

"""resolve_log() 跨 64 页字合并连续脏区间（rp_buf.c）的宿主单测与点变异负对照。

正对照：t_buf_log_coalesce 全绿（跨多 64 页字合并计数=1、间隙分段、非对齐边界裁剪、未布防留旧、
GPU 覆盖页按 k>>6 查旧位、单段 4096 页上限切分、日志跨字相邻合并）。
负对照：在 build/buf-log-coalesce-mutations/ 副本里对 rp_buf.c 做点变异（不碰源码树），每项必红。

用法：python3 graphics/nvn/tests/buf_log_coalesce_mutation_test.py
"""
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REPLAY = ROOT / 'graphics/nvn/replay'
BUF = REPLAY / 'rp_buf.c'
TEST = Path(__file__).with_name('t_buf_log_coalesce.c')
OUT = ROOT / 'build/buf-log-coalesce-mutations'
OUT.mkdir(parents=True, exist_ok=True)
CC = shlex.split(os.environ.get('CC', 'cc'))
INC = [REPLAY, *(ROOT / 'graphics/nvn' / p for p in ('gfx/nvn', 'gfx/nvn/include', 'gfx/tex', 'gfx'))]
WEAK_LINK = (subprocess.run([sys.executable, str(ROOT / 'tools/weak_link_decl.py'), 'flags', 'replay'],
                            check=True, capture_output=True, text=True).stdout.split()
             if sys.platform == 'darwin' else [])
LINK = (['-Wl,-dead_strip', '-Wl,-exported_symbol,_main', *WEAK_LINK]
        if sys.platform == 'darwin' else ['-Wl,--gc-sections'])


def build_and_run(name, buf_code, strict=False):
    d = OUT / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / 'rp_buf.c').write_text(buf_code, encoding='utf-8')
    # 同目录放 rp_buf_alias.inc（#include "rp_buf_alias.inc" 按当前源文件所在目录找）
    shutil.copy2(REPLAY / 'rp_buf_alias.inc', d / 'rp_buf_alias.inc')
    exe = d / 't_buf_log_coalesce'
    cmd = [*CC, '-std=c11', '-D_DEFAULT_SOURCE', '-O1', '-g',
           *(['-Wall', '-Wextra', '-Werror'] if strict else ['-w']),
           '-pthread', '-ffunction-sections', '-fdata-sections',
           '-I' + str(d), *('-I' + str(p) for p in INC),
           *LINK, str(TEST), '-o', str(exe)]
    subprocess.run(cmd, check=True, cwd=ROOT)
    return subprocess.run([str(exe)], capture_output=True, text=True, cwd=ROOT, timeout=60)


MUTANTS = [
    (
        '撤掉跨 64 页字合并（还原逐字断开）',
        'if (has_run && i == run_hi + 1) {',
        'if (0 && has_run && i == run_hi + 1) {',
        '跨 4 字 200 页合并后 mprotect 计数 == 1',
    ),
    (
        '忽略干净间隙直接桥接合并',
        'if (has_run && i == run_hi + 1) {',
        'if (has_run) {',
        '两处间隙将 3 段跨字脏区间精确分成 3 次同步',
    ),
    (
        '漏掉循环尾部冲洗',
        '    if (has_run) resolve_log_flush_run(&cursor, s, m, mem, size, run_lo, run_hi, &pages);\n    rp_perf_add(RP_PERF_BUF_LOG_WORDS, words);',
        '    if (0 && has_run) resolve_log_flush_run(&cursor, s, m, mem, size, run_lo, run_hi, &pages);\n    rp_perf_add(RP_PERF_BUF_LOG_WORDS, words);',
        '跨 4 字 200 页合并后 mprotect 计数 == 1',
    ),
    (
        '拷贝前逐页证明清错页（清段首而非本页）',
        'if (ok && m->path == MP_LOG) stale_clear(m, k);',
        'if (ok && m->path == MP_LOG) stale_clear(m, i);',
        '未布防页 65 留旧且下一轮仅重传单页 65',
    ),
    (
        'GPU 分段后漏清整段已布防的子段',
        'else if (armed && !marked) stale_clear_range(m, i, j);',
        'else if (armed && !marked && !s->ngw) stale_clear_range(m, i, j);',
        '混合分段只重传未布防页，不重传整段已布防的另一侧',
    ),
    (
        '写回窗口内整段重复置旧',
        'if (!uploaded) stale_set(m, i, j);',
        'if (!uploaded || landing) stale_set(m, i, j);',
        '部分页写回窗口内重复解析不再重复同步',
    ),
    (
        '写回完成漏作废已追踪池另一份镜像',
        'if (ok) pages_invalidate_locked(s, off, len, wmi);',
        'if (ok && s->untracked) pages_invalidate_locked(s, off, len, wmi);',
        '写回完成后另一份镜像作废补传并看到落地 GPU 字节',
    ),
    (
        '没有传输命令也清旧位',
        'if (!uploaded) stale_set(m, i, j);',
        'if (0) stale_set(m, i, j);',
        '未实际上传的整段应留旧补传',
    ),
    (
        '撤掉非对齐单段上限裁剪',
        'if (j <= cap_hi) {',
        'if (1 || j <= cap_hi) {',
        '非对齐上限第 1 段精确为 4096 页',
    ),
    (
        '撤掉单段上限保护 RP_BUF_LOG_RUN_MAX_PAGES',
        'enum { RP_BUF_LOG_RUN_MAX_PAGES = 4096u };',
        'enum { RP_BUF_LOG_RUN_MAX_PAGES = 1000000u };',
        '5000 页按上限 4096 精确拆成 2 段',
    ),
]


def main():
    base = BUF.read_text(encoding='utf-8')
    pos = build_and_run('positive', base, strict=True)
    if pos.returncode != 0 or '0 项红' not in pos.stdout:
        raise SystemExit('正对照没过\n' + pos.stdout[-2000:] + pos.stderr[-1000:])
    print('正对照：' + pos.stdout.strip(), flush=True)

    print('【负对照开始】', flush=True)
    for idx, (name, old, new, want) in enumerate(MUTANTS):
        cnt = base.count(old)
        if cnt != 1:
            raise SystemExit('%s：变异锚点不唯一（%d 处）' % (name, cnt))
        r = build_and_run('m%d' % idx, base.replace(old, new, 1), strict=False)
        if r.returncode == 0:
            raise SystemExit(name + '：变异体居然通过了')
        out = r.stdout + '\n' + r.stderr
        if want not in out:
            reds = [l for l in out.splitlines() if '【红】' in l]
            raise SystemExit('%s：红在别处，期望含 %r\n%s' % (name, want, '\n'.join(reds[:8])))
        print('  %s：已拦住（红在「%s」）' % (name, want), flush=True)
    print('【负对照结束】', flush=True)
    print('PASS: resolve_log 跨 64 页字合并共 %d 个变异体全部被单测拦住' % len(MUTANTS), flush=True)


if __name__ == '__main__':
    main()
