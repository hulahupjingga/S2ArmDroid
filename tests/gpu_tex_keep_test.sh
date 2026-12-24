#!/usr/bin/env bash
# 门禁只看：graphics/nvn/replay/rp_res.c graphics/nvn/tests/t_nvn_replay.c runtime/tests/mk/nvn_replay.mk
# 重新登记 GPU 算出的图（rp_res.c mark_cpu / tex_resolve）：推断的 CPU 写不覆盖这段地址上 GPU 写过、游戏内存字节没变的存储；首用猜成 CPU 时接过同址 GPU 那份。
# 回放核整套（含 t_gpu_tex_reregister）普通（同 nvn_replay.mk 的 -Werror）+ ASan/UBSan 0 红；负对照五个（去掉保护 / 去掉同址只差用途标志那一查 /
#   不比字节一律保留 GPU / 推断记下的序号也挡接回 / 首用猜成 CPU 时不接同址 GPU 存储）各自必须红，红行逐个打出来。
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"; tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT; cd "$repo"
python3 - "$repo" "$tmp" <<'PY'
import os, re, subprocess, sys
repo, D = sys.argv[1:]; os.chdir(repo); cc = os.environ.get('CC', 'cc')
def die(s): print('【红】' + s); sys.exit(1)
mk = open('runtime/tests/mk/nvn_replay.mk', encoding='utf-8').read()
core = re.search(r'^NVN_REPLAY_CORE := (.*?)\n(?=[^ \t])', mk, re.M | re.S)[1].replace('\\\n', ' ').replace('$(NVN_REPLAY_DIR)', 'graphics/nvn/replay').split()
weak = subprocess.check_output([sys.executable, 'tools/weak_link_decl.py', 'flags', 'replay'], text=True).split() if sys.platform == 'darwin' else []
INC = ['-I.', '-Igraphics/nvn/gfx/nvn', '-Igraphics/nvn/gfx/nvn/include', '-Igraphics/nvn/gfx/tex', '-Igraphics/nvn/replay']
F = ['-O1', '-g', '-DS2A_TEST_TS_ALLOC', '-DS2A_GPU_LAND_TEST', '-DS2A_TEST_TREG_SCRUB', '-DS2A_TEST_SEL_MEMO', '-std=c11', '-D_DEFAULT_SOURCE', *INC]   # 宏同 nvn_replay.mk
srcs = ['graphics/nvn/tests/t_nvn_replay.c', 'graphics/nvn/tests/nvn_clear_view_unused.c', *core]
def objs(tag, extra=(), werr=True):   # 每个源各编一份 .o（负对照只重编被改的那份）
    out = []
    for s in srcs:
        o = '%s/%s_%s.o' % (D, tag, os.path.basename(s).replace('.', '_'))
        subprocess.run([cc, *F, *(['-Wall', '-Wextra', '-Werror'] if werr else ['-w']), *extra, '-c', s, '-o', o], check=True)
        out.append(o)
    return out
def link(out, os_, extra=()): subprocess.run([cc, *extra, *os_, *weak, '-lm', '-o', out], check=True)
def run(b, env=None):
    r = subprocess.run([b, 'docs/直连_Vulkan回放接线表.tsv'], capture_output=True, text=True, errors='replace', env=env, timeout=600)
    L = [l for l in r.stdout.splitlines() if 't_nvn_replay：' in l]
    return r, (L[-1] if L else '')
case = 'static void t_gpu_tex_reregister(void)'
if case not in open('graphics/nvn/tests/t_nvn_replay.c', encoding='utf-8').read(): die('用例不在：' + case)
base = objs('rt'); link(D + '/rt', base); r, last = run(D + '/rt')
if r.returncode or '，0 项红' not in last: die('回放核整套：' + last + r.stdout[-300:])
print('回放核整套（含 t_gpu_tex_reregister）：' + last, flush=True)
san = ['-fsanitize=address,undefined', '-fno-sanitize-address-use-after-scope']
link(D + '/asan', objs('asan', san), san)
r, last = run(D + '/asan', dict(os.environ, ASAN_OPTIONS='detect_leaks=0:detect_stack_use_after_scope=0'))
if r.returncode or '，0 项红' not in last or 'runtime error' in r.stderr: die('ASan / UBSan：' + last + r.stderr[-600:])
print('ASan / UBSan：' + last, flush=True)
RES = 'graphics/nvn/replay/rp_res.c'
src = open(RES, encoding='utf-8').read()
MUT = [('推断的 CPU 写照旧覆盖 GPU 写过的存储', '        if (kept) { res_unlock(); return; }\n', ''),
       ('不比字节：GPU 写过一律保留', '&& guest_unchanged(g, t);', '&& 1;'),
       ('推断记下的序号也挡接回', '(uintptr_t)nvn_hm_get(&g_cpu_ser, &t->serial) != 2', '!nvn_hm_get(&g_cpu_ser, &t->serial)'),
       ('首用猜成 CPU 时不接同址 GPU 写过的存储', '        if (retained && !share && !gpu_content_kept(retained, t)) retained = NULL;', '        if (retained && !share) retained = NULL;'),
       ('不查同址只差用途标志的存储', '        if (!g && t->pool) { alias_key k; alias_key_of(&k, t); g = nvn_hm_get(&g_alias, &k); }\n', '')]
ri = srcs.index(RES)
print('【负对照开始】', flush=True)
for name, a, b in MUT:
    if src.count(a) != 1: die('负对照锚点变了：' + name)
    m = D + '/neg_rp_res.c'; open(m, 'w', encoding='utf-8').write(src.replace(a, b))
    o = D + '/neg_rp_res.o'; subprocess.run([cc, *F, '-w', '-c', m, '-o', o], check=True)
    link(D + '/neg', base[:ri] + [o] + base[ri + 1:]); r, last = run(D + '/neg')
    if '，0 项红' in last and not r.returncode: die('负对照没红：' + name)
    red = [l for l in r.stdout.splitlines() if l.startswith('【红】')]
    print('负对照红：' + name + '（' + last + '）首条红行：' + (red[0] if red else '退出码 %d' % r.returncode), flush=True)
print('【负对照结束】', flush=True)
print('gpu_tex_keep: GREEN')
PY
