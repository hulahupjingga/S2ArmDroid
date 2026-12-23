#!/usr/bin/env bash
# 门禁只看：graphics/nvn/replay/rp_draw_same.inc graphics/nvn/replay/rp_draw.c graphics/nvn/replay/rp_state.c graphics/nvn/replay/rp_buf.c graphics/nvn/replay/rp_buf_alias.inc graphics/nvn/replay/rp_res.c graphics/nvn/tests/t_nvn_draw_same.c graphics/nvn/replay/rp_res.h
# 一笔里「和上一笔一样」的段短路（nvk_draw_same）：随机命令流三档逐笔相同 + 比对档 0 红 + 回放核整套在比对档 0 红 + 每个失效条件拿掉一个的负对照
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"; tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT; cd "$repo"
python3 - "$repo" "$tmp" <<'PY'
import os, re, subprocess, sys
repo, D = sys.argv[1:]; os.chdir(repo); cc = os.environ.get('CC', 'cc')
def die(s): print('【红】' + s); sys.exit(1)
mk = open('runtime/tests/mk/nvn_replay.mk').read()
core = re.search(r'^NVN_REPLAY_CORE := (.*?)\n(?=[^ \t])', mk, re.M | re.S)[1].replace('\\\n', ' ').replace('$(NVN_REPLAY_DIR)', 'graphics/nvn/replay').split()
weak = subprocess.check_output([sys.executable, 'tools/weak_link_decl.py', 'flags', 'replay'], text=True).split() if sys.platform == 'darwin' else []
INC = ['-I.', '-Igraphics/nvn/gfx/nvn', '-Igraphics/nvn/gfx/nvn/include', '-Igraphics/nvn/gfx/tex', '-Igraphics/nvn/replay']
F = ['-O1', '-g', '-w', '-DS2A_TEST_TS_ALLOC', '-DS2A_TEST_TREG_SCRUB', '-DS2A_TEST_SEL_MEMO', '-std=c11', '-D_DEFAULT_SOURCE', *INC]
srcs = core + ['graphics/nvn/tests/t_nvn_draw_same.c', 'graphics/nvn/tests/nvn_clear_view_unused.c']
def obj(f): return D + '/' + os.path.basename(f) + '.o'
def comp(f, out, extra=()): subprocess.run([cc, *F, *extra, '-c', f, '-o', out], check=True)
def link(objs, out, extra=()): subprocess.run([cc, *objs, *extra, *weak, '-lm', '-o', out], check=True)
for f in srcs: comp(f, obj(f))
SEEDS = range(1, 15)
def run(b, mode, seed):
    r = subprocess.run([b, str(mode), str(seed), '60'], capture_output=True, text=True, errors='replace', timeout=120)
    k = re.search(r'绘制 (\d+) 笔；相同 (\d+)/(\d+)/(\d+)/(\d+)/(\d+) 红 (\d+)/(\d+)/(\d+)/(\d+)/(\d+) 用例内红 (\d+)', r.stderr)
    return r.stdout, (sum(map(int, k.groups()[6:11])) if k else 99), r.returncode, (tuple(map(int, k.groups()[:6])) if k else None)
B = D + '/base'; link([obj(f) for f in srcs], B)
base = {s: run(B, 0, s)[0] for s in SEEDS}
def crashed(rc): return rc < 0 or rc >= 128
IB_MUT = '索引：ib_reuse 命中不看跨绘制贴图清除'
def test(b, ib_mutant=False):
    for vr in ('1', '0'):
        u = subprocess.run([b, 'unit'], capture_output=True, text=True, env=dict(os.environ, T_VIEW_REUSE=vr))
        if crashed(u.returncode): return ('CRASH', u.returncode, 'unit 崩溃 (T_VIEW_REUSE=%s)' % vr)
        if ib_mutant:
            expect = ['clear ib mode=%d order=1112 fall_buffer=0 target=0' % m for m in range(3)]
            if u.returncode != 3 or [l for l in u.stdout.splitlines() if l.startswith('clear ib ')] != expect:
                die('索引负对照未在三档复现清除晚于绘制：' + u.stdout[-1200:])
        if u.returncode or ' 0 红' not in u.stdout:
            m = re.search(r'unit \d+ 项 \d+ 红', u.stdout)
            return ('FAIL', u.returncode, '单元用例红 (T_VIEW_REUSE=%s, %s)' % (vr, m.group(0) if m else 'no-summary'))
    for s in SEEDS:
        o1, _, rc, _ = run(b, 1, s)
        if crashed(rc): return ('CRASH', rc, '种子 %d 1档崩溃' % s)
        if rc or o1 != base[s]: return ('FAIL', rc, '种子 %d 真短路档与基准不同' % s)
        o2, r2, rc, _ = run(b, 2, s)
        if crashed(rc): return ('CRASH', rc, '种子 %d 2档崩溃' % s)
        if rc or r2 or o2 != base[s]: return ('FAIL', rc, '种子 %d 比对档红 %d' % (s, r2))
        r = subprocess.run([b, '1', str(s), '60', '22'], capture_output=True, text=True, errors='replace', timeout=120)   # 只开存储 / 常量 / 动态
        if crashed(r.returncode): return ('CRASH', r.returncode, '种子 %d 按类开0x16崩溃' % s)
        k = re.search(r'真沿用 (\d+)/(\d+)/(\d+)/(\d+)/(\d+)', r.stderr)
        if r.returncode or r.stdout != base[s] or not k or int(k[1]) or int(k[4]): return ('FAIL', r.returncode, '种子 %d 按类开 0x16 不对（顶点流 / 贴图有沿用或结果不同）' % s)
    return None
e = test(B)
if e: die('%s (rc=%s): %s' % e)
k = [run(B, 1, s)[3] for s in SEEDS]; draws = sum(x[0] for x in k); same = [sum(x[i] for x in k) for i in range(1, 6)]
# 缓冲三段只在完整解析签发证书时可沿用：随机流里「加保护没落地」页会粘住多次、日志失效后镜像永久转逐页路、三分之一种子不受跟踪，这些一律不签发，
#   故缓冲三段只要求走到（每段 ≥ 100 笔）；贴图 / 动态不经证书，仍要 1/20
if min(same[:3]) < 100 or min(same[3:]) < draws // 20: die('短路几乎没走到：绘制 %d，每段相同 %s' % (draws, same))
print('随机流 %d 个种子 %d 笔，三档逐笔相同、比对档 0 红；每段短路成立（顶点流 / 存储 / 常量待写回 / 贴图 / 动态）%s' % (len(SEEDS), draws, same), flush=True)
# 按类开（nvk_draw_same_mask）：只开存储 / 常量 / 动态（2|4|16 = 22）与单开每一类，1 档仍与基准逐笔相同；没开的类一笔不沿用、开了的有沿用
for mask in (22, 1, 2, 4, 8, 16):
    took = [0] * 5
    for sd in SEEDS:
        r = subprocess.run([B, '1', str(sd), '60', str(mask)], capture_output=True, text=True, errors='replace', timeout=120)
        if r.returncode or r.stdout != base[sd]: die('按类开 %#x 种子 %d 与基准不同' % (mask, sd))
        k = re.search(r'真沿用 (\d+)/(\d+)/(\d+)/(\d+)/(\d+)', r.stderr)
        if not k: die('按类开 %#x：没有「真沿用」行' % mask)
        took = [x + int(y) for x, y in zip(took, k.groups())]
    for c in range(5):
        if (mask >> c & 1) != (took[c] > 0): die('按类开 %#x：第 %d 类真沿用 %d 笔（开了的必须有、没开的必须 0）' % (mask, c, took[c]))
print('按类开 6 种掩码：与基准逐笔相同，没开的类 0 笔沿用', flush=True)
# 回放核整套在 1 档（真短路）与 2 档（比对）：用例里注入开关
t = open('graphics/nvn/tests/t_nvn_replay.c').read(); a = '    if (!strcmp(name, "nvk_tex_reupload_diag")) return g_flag_tdiag;'
if t.count(a) != 1: die('回放核用例的开关替身锚点变了')
for dm, lbl in ((1, '真短路档'), (2, '比对档')):
    open(D + '/t_nvn_replay.c', 'w').write(t.replace(a, a + '\n    if (!strcmp(name, "nvk_draw_same")) return %d;' % dm))
    comp(D + '/t_nvn_replay.c', D + '/rt.o', ['-Igraphics/nvn/tests']); link([obj(f) for f in core] + [D + '/rt.o', obj('graphics/nvn/tests/nvn_clear_view_unused.c')], D + '/rt')
    r = subprocess.run([D + '/rt', 'docs/直连_Vulkan回放接线表.tsv'], capture_output=True, text=True); L = [l for l in r.stdout.splitlines() if 't_nvn_replay：' in l]
    if r.returncode or not L or '，0 项红' not in L[-1]: die('回放核整套（%s）：' % lbl + r.stdout[-400:] + r.stderr[-200:])
    if dm == 2 and '短路判定说' in r.stdout + r.stderr: die('回放核整套里比对档有红')
    print('回放核整套，%s：' % lbl + L[-1], flush=True)
# 消毒器
subprocess.run([cc, *F, '-fsanitize=address,undefined', *srcs, *weak, '-lm', '-o', D + '/asan'], check=True)
for vr in ('1', '0'):
    r = subprocess.run([D + '/asan', 'unit'], capture_output=True, text=True, env=dict(os.environ, ASAN_OPTIONS='detect_leaks=0', T_VIEW_REUSE=vr))
    if r.returncode or ' 0 红' not in r.stdout or 'ERROR: AddressSanitizer' in r.stderr or 'runtime error' in r.stderr:
        die('ASan / UBSan unit (T_VIEW_REUSE=%s)：' % vr + r.stdout[-400:] + r.stderr[-600:])
for m in ('0', '1', '2'):
    for s in (1, 2, 3):
        r = subprocess.run([D + '/asan', m, str(s), '30'], capture_output=True, text=True, env=dict(os.environ, ASAN_OPTIONS='detect_leaks=0'))
        if r.returncode or 'ERROR: AddressSanitizer' in r.stderr or 'runtime error' in r.stderr: die('ASan / UBSan 档 %s 种子 %d：' % (m, s) + r.stderr[-600:])
print('ASan / UBSan 干净', flush=True)
MUT = (lambda I,S,B,R:[
('加保护没落地的页不推解析代号',B,'        if (!armed && !s->untracked) ep_bump();','        if (0) ep_bump();'),
('拷贝前不证只读',B,'        const int ok = span && nvn_dirty_page_armed(','        const int ok = 1 || nvn_dirty_page_armed('),
('事后凭 page_armed 清旧位',B,'else if (armed && !marked) stale_clear_range(m, i, j);','else for (uint64_t k = i; k <= j; k++) if (armed || nvn_dirty_page_armed(s->span, (const void *)(s->page0 + ((uintptr_t)k << s->page_shift)))) stale_clear(m, k);'),
(IB_MUT,'graphics/nvn/replay/rp_draw.c','!g_ib_c.ok || rp_tex_clear_on() ||','!g_ib_c.ok ||'),
# 证书拒因里「未证只读 / 本段在别名包络内 / 读范围记不全 / 解析失败」是纵深防御：分别已由解析代号（sync_cpu_run 推）、别名发布序号与提交内置旧、
#   只多录有序拷贝、解析失败跳过这一笔覆盖，单独拿掉观察不到，不列负对照
# 贴图段的跨绘制贴图清除门同理：tbuf_prepare 经 rp_buf_resolve 先落清除，贴图沿用本身已要求视图未变，单独拿掉观察不到
('证书：close 不看证书',I,'p->ok = p->n <= SM_NB && cert && ','p->ok = p->n <= SM_NB && '),
('证书：close 不核 open/close 代号',I,' && cert && sm_env_stable(&g_sm_open[s], &e1);',' && cert;'),
('段：命中不看跨绘制贴图清除',I,'pg->vac || g_layer_iter || rp_tex_clear_on() ? SMW_ENV','pg->vac || g_layer_iter ? SMW_ENV'),
('段：命中不双读',I,'if (w == SMW_SAME) { const struct sm_env again = sm_env_now(c); g_sm_pre[s] = again; if (!sm_env_stable(&now, &again)) w = SMW_ENV; }',''),
('证书：不拒 GPU 写 / 落地',B,': s->ngw || s->landing ? RP_CERT_GW',': 0 ? RP_CERT_GW'),
('证书：不拒本池作别名后备',B,'(!alias_outside(addr, len) || mirror_has_alias(s)) ? RP_CERT_ALIAS','(!alias_outside(addr, len)) ? RP_CERT_ALIAS'),
('证书：别池在途写一律拒签（过严）',B,'(!alias_outside(addr, len) || mirror_has_alias(s)) ? RP_CERT_ALIAS','(g_gw_live || !alias_outside(addr, len) || mirror_has_alias(s)) ? RP_CERT_ALIAS'),
('证书：不拒逐页路',B,'const int why = m->path != MP_LOG ? RP_CERT_PLAIN','const int why = 0 ? RP_CERT_PLAIN'),
('按类开：不看掩码',I,'return g_sm_mode == 1 && (g_sm_mask >> s & 1); }','return g_sm_mode == 1; }'),
('段：不看日志序号',I,'p->e.dirty != now.dirty || p->e.lser != now.lser ? SMW_DIRTY','p->e.dirty != now.dirty ? SMW_DIRTY'),
('贴图：不看日志序号',R,'t->lser != vt_lser(&st_) || ',''),
('段：不看日志写到一半',I,'        && !a->lbusy && !b->lbusy && !(a->aseq & 1)','        && !(a->aseq & 1)'),
('贴图：不看日志写到一半',R,' || (tl->vt.cpu && tl->vt.lbusy)) return 0;',') return 0;'),
('段：不看提交',I,'p->e.sub != now.sub ? SMW_SUB','0 ? SMW_SUB'),
('段：不看解析代号',I,'p->e.ep != now.ep ? SMW_EPOCH','0 ? SMW_EPOCH'),
('段：不看写代号',I,'p->e.dirty != now.dirty || p->e.lser','0 || p->e.lser'),
('段：不看映射代号',I,'p->e.map != now.map || p->e.pool != now.pool','p->e.pool != now.pool'),
('段：不看程序',I,'p->pg != pg ? SMW_PROG','0 ? SMW_PROG'),
('段：不看地址表',I,'p->key != key || p->n != n || memcmp(p->a, a, sizeof *a * (size_t)n) || memcmp(p->l, l, sizeof *l * (size_t)n)','p->key != key || p->n != n || memcmp(p->l, l, sizeof *l * (size_t)n)'),
('段：不看长度表',I,' || memcmp(p->l, l, sizeof *l * (size_t)n) ? SMW_INPUT',' ? SMW_INPUT'),
('段：不看跟踪可靠',I,[(': nvn_dirty_tracking_unreliable() || !rp_buf_reuse_ok() || __atomic','  : !rp_buf_reuse_ok() || __atomic'),('&& !nvn_dirty_tracking_unreliable() && rp_buf_reuse_ok();','&& rp_buf_reuse_ok();')],''),
('动态：不看版本',I,'g_sm.dyn_ver != rp_V.dyn || ',''),
('动态：不看命令段',I,'g_sm.dyn_c != c || g_sm.dyn_all != rp_V.all ? SMW_CMD','0 ? SMW_CMD'),
('动态：不看尺寸',I,'g_sm.tw != tw || g_sm.th != th || ',''),
('贴图：不看版本',I,'memcmp(g_sm.tv, v, sizeof v) ? SMW_INPUT','0 ? SMW_INPUT'),
('贴图：不看全脏号',I,'g_sm.tex_all != rp_V.all ? SMW_CMD','0 ? SMW_CMD'),
('贴图：不看池起点',I,'g_sm.tex_base != rp_S.tex_base || g_sm.samp_base != rp_S.samp_base || g_sm.samp_pool_n != rp_S.samp_pool_n ? SMW_INPUT','0 ? SMW_INPUT'),
('贴图：只看前两阶段',I,'for (int st = 0; st < RP_PROG_STAGES; st++)','for (int st = 0; st < RP_PROG_STAGES && st < 2; st++)'),
('贴图：不看程序',I,'g_sm.tex_pg != pg ? SMW_PROG','0 ? SMW_PROG'),
('贴图：不核视图代号',I,': !rp_view_track_reuse(&g_sm.track) ? SMW_STAMP : SMW_SAME',': SMW_SAME'),
('解析代号：旧策略翻转不立',B,'g_mirror_cur ^= 1; ep_bump();','g_mirror_cur ^= 1;'),
('解析代号：按需换份不立',B,'            i = other;\n            ep_bump();','            i = other;'),
('解析代号：登记不立',B,'    ep_bump();\n    g_gw_ep++;   // 跨对象拷贝','    g_gw_ep++;   // 跨对象拷贝'),
# 「解析代号：落地不立」不再列：GPU 写登记在途时证书不签发、登记本身已推代号，落地推代号对 nvk_draw_same 冗余（代码保留给 ib_reuse）
('解析代号：别名两处都不立','graphics/nvn/replay/rp_buf_alias.inc',[('pthread_mutex_lock(&g_bmu); ep_bump();','pthread_mutex_lock(&g_bmu);'),('    if (!m->synced) return;\n    ep_bump();','    if (!m->synced) return;')],''),
('状态：贴图不换号',S,'        ARGS(stage); VERL(tex[stage]);\n        if (first + n','        ARGS(stage);\n        if (first + n'),
('状态：视口不换号',S,"if (memcmp(S->vp[b->first + i], b->v[i], 16)) VERL(dyn); ",""),
('状态：裁剪不换号',S,"if (!R->has_sc || memcmp(&R->sc, a, sizeof R->sc)) VERL(dyn);",""),
('状态：模板不换号',S,"            VERL(dyn);   // 模板三个动态量",'            ;   // 模板三个动态量'),
('状态：混合常量不换号',S,"if (memcmp(S->blend_color, ((const p_blend_color *)a)->rgba, 16)) VERL(dyn);",""),
('状态：深度范围不换号',S,"if (memcmp(&S->dr[0], &b->n, 4) || memcmp(&S->dr[1], &b->f, 4)) VERL(dyn); ",""),
('状态：偏移不换号',S,"if (memcmp(&S->po, a, sizeof S->po)) VERL(dyn);",""),
('状态：深度状态不换号',S,"if (b.kind == 4 || b.kind == 5) VERL(dyn);",""),
('状态：视口重排不换号',S,"if (changed) VERL(dyn);\n            return 1; }\n        case OP_BLEND_COLOR:","(void)changed;\n            return 1; }\n        case OP_BLEND_COLOR:"),
('动态：不看深度夹取',I,' || g_sm.clamp != (rp_S.depth_clamp != 0)',''),
# 「解析代号：页作废不立」不再列：页作废只发生在不受跟踪的池（证书不签发）与落地（落地前登记在途、证书不签发），对 nvk_draw_same 冗余

('全部重发不换号',S,'args_dirty_all(); VER(all); }','args_dirty_all(); }'),
('跟踪：CPU 内容不看写代号',R,"t->dnow != nvn_dirty_now() || ",""),
('跟踪：不比代号',R,"if (vm_stamp_now(tl) != t->stamp) return 0;","(void)vm_stamp_now(tl);"),
('跟踪：不可记的也沿用',R,"tl->vt.on = 0; out->ok = 0; if (tl->vt.bad) return 0;","tl->vt.on = 0; out->ok = 0;"),
('跟踪：不标本轮交出',R,"for (int i = 0; i < t->n; i++) __atomic_store_n(&g_vf_seen[t->slot[i]], (uint32_t)tok, __ATOMIC_SEQ_CST);",""),
('跟踪：不核 begin→end 期间代号变动',R,"if (!tl->vt.stamp0 || out->stamp != tl->vt.stamp0) return 0;",""),
('跟踪：不核 prebind 起点到 begin 期间代号变动',R,"if (tl->vt.used_prebind && tl->sample_pin_stamp != tl->vt.stamp0) return 0;",""),
('跟踪：不核 prebind 起点到 begin 期间脏页推进',R,"tl->sample_pin_lser != tl->vt.lser || tl->sample_pin_dnow != tl->vt.dnow ||","0 ||"),
('跟踪：reuse 不看日志写完位',R," || !st_ || t->dnow != nvn_dirty_now()"," || t->dnow != nvn_dirty_now()"),
('跟踪：不核 begin→end 期间日志序号推进',R,"if (tl->vt.cpu && (vt_lser(&st_end) != tl->vt.lser ||","if (0 && tl->vt.cpu && (vt_lser(&st_end) != tl->vt.lser ||"),
('备忘：CPU 贴图不看日志序号',R,"e->lser == vt_lser(&vm_st_) && vm_st_ && ",""),
('备忘：vm_stamp 不看 sample_content 与 xfer_aborted 不推 memo',R,[("__atomic_load_n(&g_memo_gen, __ATOMIC_ACQUIRE), sample_content_load()};","__atomic_load_n(&g_memo_gen, __ATOMIC_ACQUIRE), 0};"),("    sample_content_bump();\n    __atomic_fetch_add(&g_memo_gen, 1, __ATOMIC_SEQ_CST);\n    atomic_fetch_add_explicit(&g_pool_backing_gen","    sample_content_bump();\n    atomic_fetch_add_explicit(&g_pool_backing_gen")],''),
('落回唤醒：gland_wake 不作废重叠 CPU 贴图缓存',R,"        if ((uintptr_t)y->mem < e && (uintptr_t)y->mem + y->size > a) {\n            if (!y->gpu_written) {\n                tex_bytes_drop(y);\n                y->check_dirty = 1;\n                y->uploaded = 0;\n                y->rd_clean_ok = 0;\n                y->log_proven_ok = 0;\n            }\n            rev_uid(y->uid);","        if (0 && (uintptr_t)y->mem < e && (uintptr_t)y->mem + y->size > a) {"),
('落回唤醒：gland_wake 不清 uploaded 仍走局部脏页路径',R,"                y->check_dirty = 1;\n                y->uploaded = 0;\n                y->rd_clean_ok = 0;","                y->check_dirty = 1;\n                y->rd_clean_ok = 0;"),
('分裂发布：mark_cpu 先推全局戳后逐项失效',R,[("#ifdef S2A_TEST_TREG_SCRUB\n    if (g_rp_test_content_pub_mid) g_rp_test_content_pub_mid();\n#endif\n    rev_ser(t->serial);","    sample_content_bump();\n    __atomic_fetch_add(&g_memo_gen, 1, __ATOMIC_SEQ_CST);\n#ifdef S2A_TEST_TREG_SCRUB\n    if (g_rp_test_content_pub_mid) g_rp_test_content_pub_mid();\n#endif\n    rev_ser(t->serial);"),("    // 全部逐项状态变更与 rev_ser/rev_uid 完成后再以 SEQ_CST 发布收尾全局戳，消除无锁跟踪窗口的分裂发布空窗。\n    sample_content_bump();\n    __atomic_fetch_add(&g_memo_gen, 1, __ATOMIC_SEQ_CST);\n    res_unlock();","    res_unlock();")],''),
('分裂发布：gland_wake 先推全局戳后逐项失效',R,[("static void gland_wake(const struct gland_st *s) {\n#ifdef S2A_TEST_TREG_SCRUB\n    if (g_rp_test_content_pub_mid) g_rp_test_content_pub_mid();\n#endif","static void gland_wake(const struct gland_st *s) {\n    sample_content_bump();\n    __atomic_fetch_add(&g_memo_gen, 1, __ATOMIC_SEQ_CST);\n#ifdef S2A_TEST_TREG_SCRUB\n    if (g_rp_test_content_pub_mid) g_rp_test_content_pub_mid();\n#endif"),("            if (g_pool_delta_on == 1 && y->g) pool_image_wake_locked(y->g);\n        }\n    }\n    sample_content_bump();\n    __atomic_fetch_add(&g_memo_gen, 1, __ATOMIC_SEQ_CST);\n}","            if (g_pool_delta_on == 1 && y->g) pool_image_wake_locked(y->g);\n        }\n    }\n}")],''),
('比对：SM_TEX 晚到命中又要求读日志那一刻已写完',R,"g_rtls.cur_dirty_from_log = 1;","g_rtls.cur_dirty_from_log = settled;"),
('比对：SM_TEX 晚到的写不取证明之后的序号',R,"g_rtls.cur_dirty_ev_ser = x->log_proven_ser + 1;","g_rtls.cur_dirty_ev_ser = x->log_proven_ser;"),
('解析：CPU 贴图纪元快路不看日志序号',R,"x->check_lser_ok && lset0 && x->check_lser == lser0 && ",""),
('解析：bc1_cold_init 不核日志发布态',R,"        x->check_lser = lser0;\n        x->check_lser_ok = (uint8_t)(lset0 && lset1 && lser1 == lser0);","        x->check_lser = lser0;\n        x->check_lser_ok = 1;"),
('块线性脏页：upload_bl_dirty 不核 unarmed',R,"if (x->unarmed || !x->uploaded || !x->span || x->sparse || x->rs || !t->mem || !bl_static_ok(t)) return -1;","if (!x->uploaded || !x->span || x->sparse || x->rs || !t->mem || !bl_static_ok(t)) return -1;"),
('跟踪：提前退出不清 vt.on',R,"tl->vt.on = 0;   // 提前退出","/* muted */ // 提前退出"),
('顶点流：新段不清已发','graphics/nvn/replay/rp_draw.c',"if (g_sm.sent_c != c || g_sm.sent_all != rp_V.all) { g_sm.sent_c = c; g_sm.sent_all = rp_V.all; g_sm.sent = 0; }","if (g_sm.sent_c != c) { g_sm.sent_c = c; g_sm.sent = 0; }"),
('跟踪：采样预绑定复用不报','graphics/nvn/replay/rp_draw.c',"            rp_view_track_note(slot->cpu);","            (void)slot;"),
('顶点流：已发不比偏移','graphics/nvn/replay/rp_draw.c',"g_sm.sent_vb[i] == vb_buf[i] && g_sm.sent_vo[i] == vb_off[i]","g_sm.sent_vb[i] == vb_buf[i]"),
('存储：不看地址','graphics/nvn/replay/rp_draw.c',"same_list(SM_SB, c, (uint32_t)nb, nb, ba, bl, g_prog)","same_list(SM_SB, c, (uint32_t)nb, 0, ba, bl, g_prog)"),
('比对：SM_TEX 晚到不核全量已证明','graphics/nvn/replay/rp_draw.c',"if (g_sm.track.cpu && g_sm_tex_ls_settled && all_proven &&","if (g_sm.track.cpu &&"),
('比对：SM_TEX 晚到连重传后没锁住也算红',R,"tl->cur_dirty_from_log && x->log_ok &&","tl->cur_dirty_from_log && x->log_ok && !x->unarmed &&"),
('比对：SM_TEX 刚重传完不算证明过',R,"if (!x->sparse && armed && x->log_ok && x->log_span == x->span && larm_s0","if (0 && !x->sparse && armed && x->log_ok && x->log_span == x->span && larm_s0"),
('预绑定：核对戳不看日志序号',R,".dirty = nvn_dirty_now(), .lser = lser,",".dirty = nvn_dirty_now(), .lser = 0,"),
('预绑定：核对戳不看日志写到一半',R," || nvn_dirty_tracking_unreliable() || !settled"," || nvn_dirty_tracking_unreliable()"),
('预绑定：认证不核贴图日志序号',R,"x->check_dirty || x->unarmed || !x->check_lser_ok || x->check_lser != now.lser ||","x->check_dirty ||"),
])('graphics/nvn/replay/rp_draw_same.inc','graphics/nvn/replay/rp_state.c','graphics/nvn/replay/rp_buf.c','graphics/nvn/replay/rp_res.c')
print('【负对照开始】', flush=True)
def mutant(job):   # 各用各的目录，可并行
    idx, (name, f, a, b) = job; W = D + '/m%d' % idx; os.makedirs(W)
    s = open(f).read(); pairs = a if isinstance(a, list) else [(a, b)]
    for x, _ in pairs:
        if s.count(x) != 1: die('负对照锚点失效：%s（%d 处）' % (name, s.count(x)))
    for x, y in pairs: s = s.replace(x, y)
    objs = {g: obj(g) for g in srcs}
    if f.endswith('.inc'):
        host = 'graphics/nvn/replay/rp_draw.c' if 'draw_same' in f else 'graphics/nvn/replay/rp_buf.c'
        open(W + '/' + os.path.basename(f), 'w').write(s); src = W + '/' + os.path.basename(host); open(src, 'w').write(open(host).read())
        ex = ['-I' + W, '-Igraphics/nvn/replay']
    else: host = f; src = W + '/mut_' + os.path.basename(f); open(src, 'w').write(s); ex = ['-Igraphics/nvn/replay']
    comp(src, W + '/m.o', ex); objs[host] = W + '/m.o'; link([objs[g] for g in srcs], W + '/mut')
    why = test(W + '/mut', name == IB_MUT)
    if not why: die('负对照没变红：' + name)
    kind, rc, detail = why
    if kind != 'FAIL': die('负对照发生非预期崩溃而非目标断言：%s -> %s rc=%d %s' % (name, kind, rc, detail))
    return '  负对照 [%02d/%02d] %s -> rc=%d %s' % (idx, len(MUT), name, rc, detail)
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
    for line in ex.map(mutant, enumerate(MUT, 1)): print(line, flush=True)
print('负对照 %d 个都红（全部命中目标断言，0 崩溃）' % len(MUT)); print('【负对照结束】')
PY
echo 'rp_draw_same_test 全过'
