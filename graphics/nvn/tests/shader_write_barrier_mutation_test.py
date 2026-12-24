#!/usr/bin/env python3
"""通道里着色器写之后的游戏屏障要拆通道（rp_pass.c rp_pass_barrier / rp_pass_prepare_draw，rp_draw.c prog_shader_writes）的点变异：
每个变异体撤掉 / 改坏一处判据，t_nvn_replay 的 t_shader_write_barrier_split 必须红在指定的那一行（用例名 + 期望值）上。
变异落在 rp_pass.c 或 rp_draw.c；每个变异体在 build/ 下的副本里只重编被改的那个文件再链接，源码树不动。

用法：python3 shader_write_barrier_mutation_test.py
仅跑存储访问快路及其独立负对照：python3 shader_write_barrier_mutation_test.py --store-order-only
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from mut_red import red_exit   # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools'))
import cc_cache  # noqa: E402  同一局各变异测试共享不变源的目标文件（tools/cc_cache.py，S2A_CC_CACHE_DIR）
OUT = ROOT / 'build/shader-write-barrier-mutations'
OUT.mkdir(parents=True, exist_ok=True)
CC = os.environ.get('CC', 'cc')
PASS = 'graphics/nvn/replay/rp_pass.c'
DRAW = 'graphics/nvn/replay/rp_draw.c'

MASK = '(bits & (NVN_BARRIER_ORDER_PRIMITIVES_BIT | NVN_BARRIER_ORDER_FRAGMENTS_BIT | NVN_BARRIER_ORDER_FRAGMENTS_TILED_BIT | NVN_BARRIER_ORDER_INDIRECT_DATA_BIT))'
BARRIER = 'if (P.open && P.sw_pend && ' + MASK + ') P.sw_split = 1;'
CUT = 'if (P.open && P.sw_split) { rp_perf_add(RP_PERF_P_CUT_BAR, 1); rp_pass_end(c); }'
RESET = 'P.ndraw = 0; P.sw_pend = P.sw_split = 0;'
NOTE = 'if (note & RP_NOTE_SHADER_WRITE) P.sw_pend = 1;'
KINDS = '(e->src_kind == NVN_RB_IMG || e->src_kind == NVN_RB_IMGU || e->src_kind == NVN_RB_IMGA || e->src_kind == NVN_RB_SBUFP || e->src_kind == NVN_RB_GMEM || e->src_kind == NVN_RB_GMEML || e->src_kind == NVN_RB_SBUFQ)'
WACC = '(e->access & NVN_GPU_ACC_W) && ' + KINDS
CALL = '(prog_shader_writes(g_prog) ? RP_NOTE_SHADER_WRITE : 0)'


def barrier_mask(drop):   # 屏障位判据里去掉一个顺序位
    return MASK.replace(' | NVN_BARRIER_' + drop + '_BIT', '').replace('NVN_BARRIER_' + drop + '_BIT | ', '')


# (名字, 文件, [(锚点, 替换)], 期望红的那一行里必须出现的片段)
mutations = [
    ('计算存储图像池漏派发前屏障', DRAW, [('            bar |= NVN_BARRIER_INVALIDATE_SHADER_BIT;\n', '')],
     'g_bar[g_nbar - 2].ndisp == n + 3'),
    ('屏障之后不拆通道（退回修前：只记位）', PASS, [(CUT, 'if (P.open && P.sw_split && 0) { rp_perf_add(RP_PERF_P_CUT_BAR, 1); rp_pass_end(c); }')],
     't_shader_write_barrier_split img=0 W b21 R：通道 1（期望 2）'),
    ('拆了通道不记读数', PASS, [(CUT, 'if (P.open && P.sw_split) { rp_pass_end(c); }')],
     't_shader_write_barrier_split img=0 W b21 R：通道 2（期望 2）被屏障结束 0（期望 1）'),
    ('通道里的着色器写不记（note_draw 不收写位）', PASS, [(NOTE, '')],
     't_shader_write_barrier_split img=0 W b21 R：通道 1（期望 2）'),
    ('任何屏障都拆（不看顺序位：只有缓存失效位的也拆）', PASS, [(MASK, '(bits)')],
     't_shader_write_barrier_split img=0 W b20 R：通道 2（期望 1）'),
    ('没有着色器写也拆（只读的通道遇到屏障也拆）', PASS, [('P.open && P.sw_pend && ' + MASK, 'P.open && ' + MASK)],
     't_shader_write_barrier_split img=0 R b21 R：通道 2（期望 1）'),
    ('不认 ORDER_PRIMITIVES', PASS, [(MASK, barrier_mask('ORDER_PRIMITIVES'))],
     't_shader_write_barrier_split img=0 W b21 R：通道 1（期望 2）'),
    ('不认 ORDER_FRAGMENTS', PASS, [(MASK, barrier_mask('ORDER_FRAGMENTS'))],
     't_shader_write_barrier_split img=0 W b02 R：通道 1（期望 2）'),
    ('不认 ORDER_FRAGMENTS_TILED', PASS, [(MASK, barrier_mask('ORDER_FRAGMENTS_TILED'))],
     't_shader_write_barrier_split img=0 W b04 R：通道 1（期望 2）'),
    ('不认 ORDER_INDIRECT_DATA', PASS, [(MASK, barrier_mask('ORDER_INDIRECT_DATA'))],
     't_shader_write_barrier_split img=0 W b08 R：通道 1（期望 2）'),
    ('新通道开头不清写标记（拆过的通道里没有写，下一次屏障又拆）', PASS, [(RESET, 'P.ndraw = 0;')],
     't_shader_write_barrier_split img=0 W b01 R b01 R：通道 3（期望 2）'),
    ('读也算着色器写（不看写访问位）', DRAW, [(WACC, KINDS)],
     't_shader_write_barrier_split img=0 R b21 R：通道 2（期望 1）'),
    ('存储缓冲的写不算', DRAW, [(KINDS, KINDS.replace('e->src_kind == NVN_RB_SBUFP || ', ''))],
     't_shader_write_barrier_split img=0 W b21 R：通道 1（期望 2）'),
    ('存储图像的写不算', DRAW, [(KINDS, KINDS.replace('(e->src_kind == NVN_RB_IMG || ', '('))],
     't_shader_write_barrier_split img=1 W b21 R：通道 1（期望 2）'),
    ('绘制收尾不告诉通道这笔有着色器写', DRAW, [(CALL, '0')],
     't_shader_write_barrier_split img=0 W b21 R：通道 1（期望 2）'),
    # 前光栅阶段写存储的先后（rp_pass.c rp_pass_sb_hit / rp_draw.c pass_store_order，t_vtx_store_war）
    ('前光栅写同址也不拆', DRAW, [('    if (hit) rp_pass_order_split(c);', '')],
     't_vtx_store_war RAWA：通道 1（期望 2）'),
    ('进了通道不记账', DRAW, [('    pass_store_note();\n', '')],
     't_vtx_store_war RAWA：通道 1（期望 2）'),
    ('拆了不补顺序屏障', PASS, [('    P.barrier_bits |= NVN_BARRIER_ORDER_PRIMITIVES_BIT;   // 下一个通道开头交后端', '    // 下一个通道开头交后端')],
     't_vtx_store_war RAWA：顺序屏障位'),
    ('片元阶段的写也算前光栅写', DRAW, [('const int pre_w = st != NVN_GPU_SH_FS && (e->access & NVN_GPU_ACC_W);', 'const int pre_w = (e->access & NVN_GPU_ACC_W) != 0;')],
     't_vtx_store_war RAFA：通道 2（期望 1）'),
    ('不看地址、有前光栅写就拆', PASS, [('if (lo < P.sb[i].hi && P.sb[i].lo < hi) return 1;', 'return 1;')],
     't_vtx_store_war RAWB：通道 2（期望 1）'),
    ('新通道开头不清账', PASS, [('P.sw_pend = P.sw_split = 0; P.nsb = P.sb_over = 0;', 'P.sw_pend = P.sw_split = 0;')],
     't_vtx_store_war RBRAWAWB：通道 3（期望 2）'),
]
store_mutations = [
    ('乱序和重复槽仍走位图', DRAW,
     'if (pg->read_mask_ready && pg->sbo_ordered) {', 'if (pg->read_mask_ready) {', 'overflow'),
    ('片元写混入前光栅写位', DRAW, 'if (pre) prew |= bit;', 'if (writes) prew |= bit;', 'mask-prew'),
    ('槽位写掩码只保留最后一个', DRAW, 'if (pre) prew |= bit;', 'if (pre) prew = bit;', 'mask-prew'),
    ('丢地址不明的前光栅写', DRAW, '} else if (pre) p->sbo_wany = 1;', '}', 'unknown-write'),
    ('已发布程序不记着色器写', DRAW, 'if (pg->read_mask_ready) return pg->shader_writes;',
     'if (pg->read_mask_ready) return 0;', 'shader-writes'),
    ('绘制访问表满时略掉写', DRAW, 'if (g_sbo_n == SBO_MAX) { if (w) g_sbo_wany = 1; return; }',
     'if (g_sbo_n == SBO_MAX) return;', 'overflow'),
    ('通道访问账已满仍读批次', PASS, 'if (!P.open || P.sb_over || n <= 0) return;',
     'if (!P.open || n <= 0) return;', 'batch-overflow'),
    ('批次中途写满仍继续读', PASS, '        if (P.sb_over) break;\n', '', 'batch-break'),
    ('附带解析的索引也记作顶点流', DRAW,
     'pass_store_order(c, nv, vaddr, vlen);', 'pass_store_order(c, nv + 1, vaddr, vlen);', 'index-ledger'),
    ('换底回退时重复解析顶点流', DRAW, '    goto afbc_draw_rebind;', '    goto draw_rebind;', 'vb-translation'),
]
others = ['graphics/nvn/tests/t_nvn_replay.c', 'graphics/nvn/tests/nvn_clear_view_unused.c',
          *('graphics/nvn/replay/' + x for x in ('rp_exec.c','rp_split.c', 'rp_copy_t2b.c', 'rp_clear_tex.c', 'rp_draw_tex.c', 'rp_state.c', 'rp_entry.c', 'rp_res.c', 'rp_buf.c', 'rp_present.c', 'nvn_unimpl.c')),
          'graphics/nvn/gfx/nvn/nvn_tex.c', 'graphics/nvn/gfx/tex/nvn_deswizzle.c']
flags = ['-O1', '-g', '-Wall', '-Wextra', '-Wno-unused-parameter', '-std=c11', '-D_DEFAULT_SOURCE', '-DS2A_TEST_TS_ALLOC', '-DS2A_GPU_LAND_TEST', '-DS2A_TEST_TREG_SCRUB', '-DS2A_TEST_STORE_ORDER',
         *('-I' + str(ROOT / x) for x in ('.', 'graphics/nvn/gfx/nvn', 'graphics/nvn/gfx/nvn/include', 'graphics/nvn/gfx/tex', 'graphics/nvn/replay'))]
link = subprocess.run([sys.executable, str(ROOT / 'tools/weak_link_decl.py'), 'flags', 'replay'], check=True, capture_output=True, text=True).stdout.split() if sys.platform == 'darwin' else []
objs = []


def compile_one(d, rel, code, strict):
    src = d / Path(rel).name; src.write_text(code, encoding='utf-8')
    o = d / (Path(rel).stem + '.o')
    cc_cache.run([CC, *flags, *(['-Werror'] if strict else ['-w']), '-c', str(src), '-o', str(o)], check=True, cwd=ROOT)
    return str(o)


def run(name, rel, code, base_objs, mode=None):   # rel：被改的文件；base_objs：{rel: 未改的 .o}
    d = OUT / name
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    mine = compile_one(d, rel, code, name == 'positive')
    exe = d / 't'
    cc_cache.run([CC, *objs, *(v for k, v in base_objs.items() if k != rel), mine, *link, '-lm', '-o', str(exe)], check=True, cwd=ROOT)
    return subprocess.run([str(exe), mode or str(ROOT / 'docs/直连_Vulkan回放接线表.tsv')], capture_output=True, text=True, cwd=ROOT, timeout=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store-order-only', action='store_true')
    args = parser.parse_args()
    for x in others:
        o = OUT / ('obj_%s.o' % Path(x).stem)
        cc_cache.run([CC, *flags, '-Werror', '-c', str(ROOT / x), '-o', str(o)], check=True, cwd=ROOT)
        objs.append(str(o))
    src = {rel: (ROOT / rel).read_text(encoding='utf-8') for rel in (PASS, DRAW)}
    base_objs = {}
    for rel in (PASS, DRAW):
        d = OUT / ('base_' + Path(rel).stem); shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
        base_objs[rel] = compile_one(d, rel, src[rel], True)
    run_store_order(src, base_objs)
    if args.store_order_only:
        return
    pos = run('positive', PASS, src[PASS], base_objs)
    if pos.returncode:
        red_exit('正对照没过', pos)
    print('正对照：', [l for l in pos.stdout.splitlines() if '项检查' in l][-1:], flush=True)
    for i, (name, rel, edits, want) in enumerate(mutations):
        code = src[rel]
        for old, new in edits:
            assert code.count(old) == 1, (name, '变异锚点', old[:60])
            code = code.replace(old, new)
        assert code != src[rel], (name, '变异没改动任何东西')
        r = run('m%d' % i, rel, code, base_objs)
        out = r.stdout + r.stderr
        if r.returncode == 0:
            raise SystemExit(name + '：变异体居然通过了')
        if want not in out:
            reds = [l for l in out.splitlines() if '【红】' in l or 't_shader_write_barrier_split' in l or 't_vtx_store_war' in l]
            raise SystemExit('%s：红在别处，期望含 %r\n%s' % (name, want, '\n'.join(reds[:6])))
        print('  %s：已拦住（红在「%s」）' % (name, want), flush=True)
    print('PASS: 通道里着色器写的先后（游戏屏障 + 前光栅写同址）共 %d 个变异体全部被单测拦住' % len(mutations))


def run_store_order(src, base_objs):
    mode = '--pass-store-order'
    pos = run('positive', PASS, src[PASS], base_objs, mode)
    if pos.returncode:
        red_exit('存储访问快路正对照没过', pos)
    print(pos.stdout.strip(), flush=True)
    print('【负对照开始】', flush=True)
    for i, (name, target, old, new, tag) in enumerate(store_mutations):
        assert src[target].count(old) == 1, (name, '变异锚点')
        r = run('store-m%d' % i, target, src[target].replace(old, new), base_objs, mode)
        want = 'RED store-' + tag
        if r.returncode != 1 or want not in r.stdout.splitlines():
            red_exit(f'{name}：未命中 {want}', r)
        print(f'  {name}：已拦住（红在 {want}）', flush=True)
    print('【负对照结束】', flush=True)
    print('PASS: 存储访问快路 %d 个负对照全部命中指定断言' % len(store_mutations), flush=True)


main()
