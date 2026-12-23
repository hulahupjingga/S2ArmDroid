// 一笔绘制里「和上一笔一样」的段短路（开关 nvk_draw_same，缺省见 nvn_plat.h：鸿蒙 1，其余含安卓 0；rp_draw.c 包含，提交线程独占）。
//   0 = 现状；1 = 真短路；2 = 比对：照走完整路径，同时算判定，说「相同」而完整结果不同就打红并点名类别与程序键。
// 分段各判各的：顶点流、存储缓冲窗口、常量缓冲的 GPU 待写回（这三段是池镜像解析）、贴图采样器、动态状态。任一段判不成就走完整路径。
// 相同的前提 = 输入一样（地址长度表 / 各类版本号 rp_V）+ 内容与解析环境没变：
//   缓冲：同一提交（读范围登记、页的「本次提交里同步过」按提交算）、解析代号（rp_buf_epoch：镜像新建 / 换镜像 / 登记与落地 / 页作废 / 池增减 / 别名 / 窗口开关）、写代号（任何一页写跟踪缺页）、
//         映射代号、跟踪可靠、镜像精确记录关着、池登记表没变、同一程序、没在逐笔抓帧
//   贴图：同一程序、贴图 / 采样器 / 图像版本号、取视图备忘的三个代号（含释放）、CPU 内容的另加写代号 / 映射代号 / 段
//   动态：动态状态版本号、目标尺寸、窗口原点、命令段与「状态要全部重发」的代号
enum { SM_VB, SM_SB, SM_UB, SM_TEX, SM_DYN, SM_N };
enum { SMW_SAME, SMW_FIRST, SMW_PROG, SMW_INPUT, SMW_CMD, SMW_SUB, SMW_EPOCH, SMW_DIRTY, SMW_MAP, SMW_ENV, SMW_STAMP, SMW_NOTTRACKED, SMW_N };
enum { SM_NB = 64 };
uint64_t rp_pool_mirror_epoch(const uint8_t *mem, uint64_t size) __attribute__((weak));
uint64_t nvn_dirty_log_serial(int *settled) __attribute__((weak));   // 只链回放核的用例 / 测试宿主没有它 = 0
static int g_sm_mode = -1; static unsigned g_sm_k;
int rp_draw_same_force = -1;   // ≥ 0：压过开关 nvk_draw_same（帧回放同一局里 0 / 1 交替比收益用）
static uint64_t g_sm_n[SM_N][SMW_N], g_sm_reds[SM_N], g_sm_draws;
struct sm_env { uint64_t sub, ep, dirty, lser, map, pool, aseq; nvn_gpu_cmd c; int lbusy; };   // lbusy：取代号时有日志事件正写到一半；aseq：别名发布序号（奇数 = 发布中）
static struct sm_list { int ok; uint32_t key; int n; uint64_t a[SM_NB], l[SM_NB]; const struct rp_prog *pg; struct sm_env e; } g_sm_l[3];
static struct {
    nvn_gpu_buf vb[16]; uint64_t vo[16];
    nvn_gpu_buf sbuf[SM_NB]; uint64_t soff[SM_NB];
    int tex_ok; const struct rp_prog *tex_pg; uint64_t tv[RP_PROG_STAGES][3], tex_all; int tex_base, samp_base, samp_pool_n; struct rp_view_track track;
    int dyn_ok; nvn_gpu_dyn dyn; uint64_t dyn_ver, dyn_all; uint32_t tw, th; int origin, clamp; nvn_gpu_cmd dyn_c;
    nvn_gpu_cmd sent_c; uint64_t sent_all; uint32_t sent; nvn_gpu_buf sent_vb[16]; uint64_t sent_vo[16];
} g_sm;
static struct sm_env sm_env_now(nvn_gpu_cmd c) {
#ifdef S2A_TEST_REPLAY_PERF
    void rp_test_same_env_read(void);
    rp_test_same_env_read();
#endif
    struct sm_env e; e.sub = rp_sub_serial(); e.ep = rp_buf_epoch(); e.dirty = nvn_dirty_now(); int st = 1; e.lser = nvn_dirty_log_serial ? nvn_dirty_log_serial(&st) : 0; e.lbusy = !st; e.map = nvn_dirty_mapping_generation(); e.pool = rp_pool_mirror_epoch ? rp_pool_mirror_epoch(NULL, 0) : 0; e.aseq = rp_buf_alias_seq(); e.c = c; return e;
}
// 两次读到的代号一致、都不在发布 / 追加途中：这段时间里没有任何会改变解析结果的事发生
static int sm_env_stable(const struct sm_env *a, const struct sm_env *b) {
    return a->sub == b->sub && a->ep == b->ep && a->dirty == b->dirty && a->lser == b->lser && a->map == b->map && a->pool == b->pool && a->aseq == b->aseq
        && !a->lbusy && !b->lbusy && !(a->aseq & 1) && !nvn_dirty_tracking_unreliable() && rp_buf_reuse_ok();
}
// 按类开（nvk_draw_same_mask，缺省 31 = 全开）：位 0 顶点流、1 存储、2 常量待写回、3 贴图、4 动态。只管 1 档真短路：没开的类照走完整路径（判定与计数照常）；2 档比对全部类
static int g_sm_mask = 31;
// 同一笔里 same_list 判定时读到的那份（命中取第二次读）：紧接着的 same_open 拿它当开头快照，少读一次。
//   它早于 same_open 现读，close 要与它相等才签发，只会更严；每笔开头（same_mode_tick）作废，没判定过的段照旧现读
static struct sm_env g_sm_pre[3]; static uint8_t g_sm_pre_ok[3];
static void same_mode_tick(void) {
    memset(g_sm_pre_ok, 0, sizeof g_sm_pre_ok);
    if (g_sm_mode < 0 || !(++g_sm_k & 255)) { g_sm_mode = nvn_plat_flag("nvk_draw_same", NVK_DRAW_SAME_DEFAULT); g_sm_mask = nvn_plat_flag("nvk_draw_same_mask", 31) & 31; }
    if (rp_draw_same_force >= 0) g_sm_mode = rp_draw_same_force;   // 帧回放逐遍交替（rp_frec.inc nvk_frec_play_alt_same）：压过开关
    if (g_sm_mode < 0 || g_sm_mode > 2) g_sm_mode = 0;
}
static inline int sm_short(int s) { return g_sm_mode == 1 && (g_sm_mask >> s & 1); }   // 这一类开了真短路
static uint64_t g_sm_took[5];
static inline int sm_take(int s, int same) { if (same == 1 && sm_short(s)) { g_sm_took[s]++; return 1; } return 0; }   // 这一笔这一类真沿用了（计数给用例）
void rp_draw_same_stats(uint64_t took[5], uint64_t same[5], uint64_t *draws) { for (int i = 0; i < 5; i++) { took[i] = g_sm_took[i]; same[i] = g_sm_n[i][SMW_SAME]; } *draws = g_sm_draws; }   // 帧回放读数：累计（读方取差）
static int sm_note(int s, int w) { g_sm_n[s][w]++; return w == SMW_SAME; }
static void same_red(int s, const char *why) {
    static const char *const nm[SM_N] = {"顶点流", "存储缓冲", "常量缓冲待写回", "贴图采样器", "动态状态"};
    if (g_sm_reds[s]++ >= 32) return;
    char b[900]; snprintf(b, sizeof b, "【红】短路判定说「相同」而完整结果不同：%s；程序 %02x%02x%02x%02x/%02x%02x%02x%02x（本类第 %llu 次）：%s", nm[s], rp_S.skey[0][0], rp_S.skey[0][1], rp_S.skey[0][2], rp_S.skey[0][3], rp_S.skey[1][0], rp_S.skey[1][1], rp_S.skey[1][2], rp_S.skey[1][3], (unsigned long long)g_sm_reds[s], why);
    nvn_plat_log(NVN_PLAT_LOG_RED, "draw", b);
}
static struct sm_env g_sm_open[3];
static uint64_t g_ub_alias_seq;
// 常量缓冲预解析（rp_draw.c cbuf_prepared_clear）用的代号：每笔准备时都取，不随 nvk_draw_same 档位。
//   原先借 g_sm_open[SM_UB]，那份只在 nvk_draw_same 开着时才更新：安卓 / iOS / Mac 缺省关，比的是开局的全零快照，
//   结论恒为「准备后变了」，快路从不生效，部分沿用的写入区间核对也走不到（bind_part_mutation_test「不核写入区间」测不出）。
static uint64_t g_ub_prep_ep, g_ub_prep_pool;
static inline int cbuf_alias_unchanged(void) {
    return !(g_ub_alias_seq & 1) && g_ub_alias_seq == rp_buf_alias_seq();
}
static uint64_t g_sm_runs, g_sm_lev, g_sm_lrb, g_sm_ls_prev, g_sm_ls_now; void rp_buf_thread_log(uint64_t *ev, uint64_t *rebuild); void rp_buf_thread_log_mark(void); void rp_buf_thread_log3(uint64_t *, uint64_t *); void rp_buf_thread_log2(uint64_t *, uint64_t *, uint64_t *, uint64_t *, uint64_t *); uint64_t rp_buf_thread_syncs(uint64_t *last_addr); uint64_t rp_res_thread_uploads(void);
static uint64_t sm_runs(void) { return rp_buf_thread_syncs(NULL); }
static void same_open(int s) {
    if (s == SM_UB) {
        g_ub_alias_seq = rp_buf_alias_seq();
        g_ub_prep_ep = rp_buf_epoch();
        g_ub_prep_pool = rp_pool_mirror_epoch ? rp_pool_mirror_epoch(NULL, 0) : 0;
    }
    g_sm_l[s].ok = 0;
    if (!g_sm_mode) return;
#ifdef S2A_TEST_TREG_SCRUB
    rp_buf_cert_open(1);
#else
    rp_buf_cert_open(g_sm_mode == 2);
#endif
    g_sm_open[s] = g_sm_pre_ok[s] ? g_sm_pre[s] : sm_env_now(NULL); g_sm_pre_ok[s] = 0; if (g_sm_mode == 2) { g_sm_runs = sm_runs(); rp_buf_thread_log(&g_sm_lev, &g_sm_lrb); rp_buf_thread_log_mark(); }
}   // 解析之前读代号：解析中途代号动了，下一笔比对不等、重走完整路径
static uint64_t g_sm_late[SM_N];   // 比对档：完整路径同步了，但读到的事件是判定之后才记下的（游戏在判定与解析之间又写了一笔）：不算判定漏，单独计
uint64_t rp_buf_thread_ev_ser(void);
static void same_synced(int s) {   // 比对档：说「相同」的这一笔，完整路径却真同步了字节 = 判定漏了
    if (g_sm_mode != 2 || sm_runs() == g_sm_runs) return;
    // 读日志那一刻的序号比判定时的大：同步的是判定之后才到的写。按 NVN 的规矩这些写不归这次提交，沿用判定时的结果不比完整路径错
    if (rp_buf_thread_ev_ser() > g_sm_ls_now) { g_sm_late[s]++; return; }
    uint64_t at = 0; const uint64_t n = rp_buf_thread_syncs(&at); int rp_buf_thread_sync_how(void); const int how = rp_buf_thread_sync_how(); char b[640];
    uint64_t ev = 0, rb = 0, evin = 0, ea = 0, eb = 0, c0 = 0, c1 = 0; rp_buf_thread_log(&ev, &rb); rp_buf_thread_log2(&evin, &ea, &eb, &c0, &c1); uint64_t ps = 0, pg = 0; rp_buf_thread_log3(&ps, &pg);
    snprintf(b, sizeof b, "完整路径真同步了 %llu 段，最近一段地址 %#llx、%s%s；这一笔从日志读到 %llu 条事件（落在本池 %llu，首条 [%#llx,%#llx)）、日志重建 %llu 次；游标 %llu→%llu；判定比的日志序号 上一笔开头 %llu / 现在 %llu；这份镜像上一次读日志时序号 %llu、隔了 %llu 次读；这一笔读到事件时序号 %llu",
             (unsigned long long)(n - g_sm_runs), (unsigned long long)at, how & 1 ? "日志路" : "逐页路", how & 2 ? "、不受写跟踪的池" : "", (unsigned long long)(ev - g_sm_lev),
             (unsigned long long)evin, (unsigned long long)ea, (unsigned long long)eb, (unsigned long long)(rb - g_sm_lrb), (unsigned long long)c0, (unsigned long long)c1,
             (unsigned long long)g_sm_ls_prev, (unsigned long long)g_sm_ls_now, (unsigned long long)ps, (unsigned long long)pg, (unsigned long long)rp_buf_thread_ev_ser());
    same_red(s, b);
}   // 比对档：说「相同」的这一笔，完整路径却真同步了字节 = 判定漏了
static int same_list(int s, nvn_gpu_cmd c, uint32_t key, int n, const uint64_t *a, const uint64_t *l, const struct rp_prog *pg) {   // 1 = 上一笔的结果还是这一笔的
    struct sm_list *p = &g_sm_l[s];
    if (!g_sm_mode) { p->ok = 0; return sm_note(s, SMW_ENV); }
    const struct sm_env now = sm_env_now(c);
    int w = pg->vac || g_layer_iter || rp_tex_clear_on() ? SMW_ENV : !p->ok ? SMW_FIRST : p->pg != pg ? SMW_PROG : p->key != key || p->n != n || memcmp(p->a, a, sizeof *a * (size_t)n) || memcmp(p->l, l, sizeof *l * (size_t)n) ? SMW_INPUT
          : p->e.sub != now.sub ? SMW_SUB : p->e.ep != now.ep ? SMW_EPOCH : p->e.dirty != now.dirty || p->e.lser != now.lser ? SMW_DIRTY : p->e.map != now.map || p->e.pool != now.pool ? SMW_MAP
          : s == SM_UB && !cbuf_alias_unchanged() ? SMW_MAP
          : nvn_dirty_tracking_unreliable() || !rp_buf_reuse_ok() || __atomic_load_n(&g_cap_on, __ATOMIC_ACQUIRE) ? SMW_ENV : SMW_SAME;
    g_sm_pre[s] = now; g_sm_pre_ok[s] = 1;
    if (w == SMW_SAME) { const struct sm_env again = sm_env_now(c); g_sm_pre[s] = again; if (!sm_env_stable(&now, &again)) w = SMW_ENV; }   // 命中时双读：判定期间代号动了、或在发布 / 追加途中，不沿用
    sm_note(s, w); if (n > SM_NB) w = SMW_ENV;
    if (w == SMW_SAME) { g_sm_ls_prev = p->e.lser; g_sm_ls_now = now.lser; }   // 读数：比对档红行带出判定时比的日志序号
    if (w != SMW_SAME) { p->ok = 0; p->key = key; p->n = n > SM_NB ? 0 : n; p->pg = pg; if (n <= SM_NB) { memcpy(p->a, a, sizeof *a * (size_t)n); memcpy(p->l, l, sizeof *l * (size_t)n); } }
    return w == SMW_SAME;
}
static uint64_t g_sm_cert_rej[SM_N];   // 完整路径走完却没签发可复用标志的次数（读数）
static void same_cert_note(int s) {   // 比对档：前 16 次未签发各打一行，每份镜像第一个拒因与页
    static unsigned said;
    struct rp_buf_cert_rej r[4];
    const int k = said < 16 ? rp_buf_cert_rejects(r, 4) : 0;
    if (!k) return;
    said++;
    char b[300]; size_t o = (size_t)snprintf(b, sizeof b, "短路未签发（类 %d）：", s);
    for (int i = 0; i < k && o < sizeof b - 60; i++) o += (size_t)snprintf(b + o, sizeof b - o, "%s镜像 %p 页 %llu 拒因 %d", i ? "；" : "", r[i].mirror, (unsigned long long)r[i].page, r[i].why);
    nvn_plat_log(NVN_PLAT_LOG_INFO, "draw", b);
}
// 只在这一笔完整解析的窗口里签发：解析前后代号一致、rp_buf 证书成立（日志路、无别名 / GPU 写 / 落地、读范围记全、拷贝前全部只读）。挂起的清除由命中时的门挡。
//   跟踪不可靠 / 取不到页代号 / 加保护没落地由 rp_buf 推解析代号，open / close 不一致即不签。
static void same_close(int s) {
    struct sm_list *p = &g_sm_l[s];
    p->ok = 0;
    if (!g_sm_mode) return;
    const int cert = rp_buf_cert_close();
    const struct sm_env e1 = sm_env_now(NULL);
    p->e = g_sm_open[s];
    p->ok = p->n <= SM_NB && cert && sm_env_stable(&g_sm_open[s], &e1);
    if (!p->ok) { g_sm_cert_rej[s]++; if (g_sm_mode == 2) same_cert_note(s); }
}   // 解析前有日志事件正写到一半（读者会停在它前面）：结果不给下一笔；跟踪不可靠 / 取不到页代号 / 加保护没落地由 rp_buf 推解析代号
static int same_tex_kind(const nvn_gpu_layout_ent *e) {
    switch (e->src_kind) { case NVN_RB_TBUF: case NVN_RB_TBUFU: case NVN_RB_FBC: case NVN_RB_TEXU: case NVN_RB_TEXP: case NVN_RB_SAMPP: case NVN_RB_IMG: return 1; case NVN_RB_TEX: return e->count > 1; default: return 0; }
}
static void sm_tex_ver(uint64_t v[RP_PROG_STAGES][3]) { for (int st = 0; st < RP_PROG_STAGES; st++) { v[st][0] = rp_V.tex[st]; v[st][1] = rp_V.samp[st]; v[st][2] = rp_V.img[st]; } }
static uint64_t g_sm_tex_ls_now;
static int g_sm_tex_ls_settled;
static int same_tex(const struct rp_prog *pg, int logging, int lib_retry) {
    if (!g_sm_mode) return sm_note(SM_TEX, SMW_ENV);
    uint64_t v[RP_PROG_STAGES][3] = {{0}}; sm_tex_ver(v);
    int st_now = 1;
    uint64_t ls_now = 0;
    if (g_sm_mode == 2 && g_sm.tex_ok && g_sm.track.cpu && nvn_dirty_log_serial) ls_now = nvn_dirty_log_serial(&st_now);
    const int w = logging || lib_retry || rp_tex_clear_on() || pg->vac || g_layer_iter || __atomic_load_n(&g_cap_on, __ATOMIC_ACQUIRE) ? SMW_ENV : !g_sm.tex_ok ? SMW_FIRST : g_sm.tex_pg != pg ? SMW_PROG : g_sm.tex_all != rp_V.all ? SMW_CMD : memcmp(g_sm.tv, v, sizeof v) ? SMW_INPUT
          : g_sm.tex_base != rp_S.tex_base || g_sm.samp_base != rp_S.samp_base || g_sm.samp_pool_n != rp_S.samp_pool_n ? SMW_INPUT
          : !rp_view_track_reuse(&g_sm.track) ? SMW_STAMP : SMW_SAME;
    if (w == SMW_SAME) { g_sm_tex_ls_now = ls_now; g_sm_tex_ls_settled = st_now; }
    return sm_note(SM_TEX, w);
}
static void same_tex_store(const struct rp_prog *pg, int ok, const struct rp_view_track *t) {
    if (!g_sm_mode) { g_sm.tex_ok = 0; return; }
    g_sm.tex_ok = ok; if (!g_sm.tex_ok) { g_sm_n[SM_TEX][SMW_NOTTRACKED]++; return; }
    g_sm.tex_pg = pg; g_sm.tex_all = rp_V.all; g_sm.tex_base = rp_S.tex_base; g_sm.samp_base = rp_S.samp_base; g_sm.samp_pool_n = rp_S.samp_pool_n; sm_tex_ver(g_sm.tv); g_sm.track = *t;
}
static int same_dyn(nvn_gpu_cmd c, uint32_t tw, uint32_t th) {
    if (!g_sm_mode) return sm_note(SM_DYN, SMW_ENV);
    const int w = rp_rs_on() || __atomic_load_n(&g_cap_on, __ATOMIC_ACQUIRE) ? SMW_ENV : !g_sm.dyn_ok ? SMW_FIRST : g_sm.dyn_c != c || g_sm.dyn_all != rp_V.all ? SMW_CMD
          : g_sm.dyn_ver != rp_V.dyn || g_sm.tw != tw || g_sm.th != th || g_sm.origin != rp_origin_lower_left() || g_sm.clamp != (rp_S.depth_clamp != 0) ? SMW_INPUT : SMW_SAME;
    return sm_note(SM_DYN, w);
}
static void same_dyn_store(nvn_gpu_cmd c, uint32_t tw, uint32_t th) {
    if (!g_sm_mode) { g_sm.dyn_ok = 0; return; }
    g_sm.dyn_ok = !rp_rs_on(); g_sm.dyn_c = c; g_sm.dyn_all = rp_V.all; g_sm.dyn_ver = rp_V.dyn; g_sm.tw = tw; g_sm.th = th; g_sm.origin = rp_origin_lower_left(); g_sm.clamp = rp_S.depth_clamp != 0;
}
static void same_report(void) {   // 每 20000 笔一行
    static int sm_log_on = -1; if (sm_log_on < 0) sm_log_on = nvn_plat_flag("nvk_draw_same_log", 0) != 0;
    if (!sm_log_on || !g_sm_mode || ++g_sm_draws % 20000) return;
    static const char *const nm[SM_N] = {"顶点流", "存储", "常量待写回", "贴图", "动态"}; static const char *const wn[SMW_N] = {"相同", "首次", "换程序", "输入变", "换段", "换提交", "解析代号", "写代号", "映射", "环境", "视图代号", "不可记"};
    char b[900]; size_t o = (size_t)snprintf(b, sizeof b, "短路判定（每类自开局，档 %d，真短路的类 %#x，红 ", g_sm_mode, g_sm_mask);
    for (int s = 0; s < SM_N; s++) o += (size_t)snprintf(b + o, sizeof b - o, "%s%llu", s ? "/" : "", (unsigned long long)g_sm_reds[s]);
    o += (size_t)snprintf(b + o, sizeof b - o, "，未签发 %llu/%llu/%llu", (unsigned long long)g_sm_cert_rej[SM_VB], (unsigned long long)g_sm_cert_rej[SM_SB], (unsigned long long)g_sm_cert_rej[SM_UB]);
    o += (size_t)snprintf(b + o, sizeof b - o, "，判定后才到的写 %llu/%llu/%llu/%llu）：", (unsigned long long)g_sm_late[SM_VB], (unsigned long long)g_sm_late[SM_SB], (unsigned long long)g_sm_late[SM_UB], (unsigned long long)g_sm_late[SM_TEX]);
    for (int s = 0; s < SM_N && o < sizeof b - 140; s++) { uint64_t t = 0; for (int w = 0; w < SMW_N; w++) if (w != SMW_NOTTRACKED) t += g_sm_n[s][w];
        o += (size_t)snprintf(b + o, sizeof b - o, "%s%s 相同 %.0f%%", s ? "；" : "", nm[s], t ? 100.0 * (double)g_sm_n[s][SMW_SAME] / (double)t : 0.0);
        for (int w = 1; w < SMW_N && o < sizeof b - 40; w++) if (g_sm_n[s][w] && w != SMW_SAME) o += (size_t)snprintf(b + o, sizeof b - o, " %s%llu", wn[w], (unsigned long long)g_sm_n[s][w]); }
    nvn_plat_log(NVN_PLAT_LOG_INFO, "draw", b);
}
void rp_same_stats(uint64_t *same, uint64_t *reds) { for (int s = 0; s < SM_N; s++) { same[s] = g_sm_n[s][SMW_SAME]; reds[s] = g_sm_reds[s]; } }
void rp_same_took(uint64_t *took) { for (int s = 0; s < SM_N; s++) took[s] = g_sm_took[s]; }   // 用例读：每类真沿用的笔数   // 用例读
void rp_same_late(uint64_t *late) { for (int s = 0; s < SM_N; s++) late[s] = g_sm_late[s]; }   // 用例读：比对档判定后晚到写计数
void rp_same_reset(void) { memset(&g_sm, 0, sizeof g_sm); memset(g_sm_l, 0, sizeof g_sm_l); memset(g_sm_n, 0, sizeof g_sm_n); memset(g_sm_reds, 0, sizeof g_sm_reds); g_sm_mode = -1; g_sm_mask = 31; memset(g_sm_took, 0, sizeof g_sm_took); memset(g_sm_late, 0, sizeof g_sm_late); memset(g_sm_cert_rej, 0, sizeof g_sm_cert_rej); g_sm_draws = 0; g_sm_tex_ls_now = 0; g_sm_tex_ls_settled = 0; }
