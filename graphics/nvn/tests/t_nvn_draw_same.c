// 「和上一笔一样」的段短路（rp_draw_same.inc，开关 nvk_draw_same）：随机命令流，穿插写跟踪事件、镜像登记与落地、换镜像、重登记贴图 / 采样器、释放贴图、换池、换命令段。
//   每笔绘制发到后端时，把后端此刻真正持有的状态（管线、动态状态、顶点流、各阶段绑定）与之前发生的同步 / 上传写散列成一行；三档各跑一遍，
//   0 档是基准：1 档（真短路）必须逐行相同；2 档（比对）逐行相同且一条「说相同而结果不同」都没有。编译与链接同 t_nvn_replay（重命名它的 main 与几个替身后 include）。
#include <stdint.h>
static uint64_t g_lser, g_lpub;   // 开始追加 / 发布完的日志事件数（声明在包含 t_nvn_replay.c 之前：它的写页钩子 T_LOG_APPEND 要推这两个）
#define T_LOG_APPEND() ((void)(g_lser++, g_lpub++))
#define nvn_gpu_format_caps base_format_caps
#define main replay_main
#define nvn_gpu_set_dyn base_set_dyn
#define nvn_gpu_set_vbuf base_set_vbuf
#define nvn_gpu_bind base_bind
#define nvn_gpu_draw base_draw
#define nvn_gpu_buf_write base_buf_write
#define nvn_gpu_tex_upload base_tex_upload
#define nvn_gpu_cmd_begin base_cmd_begin
#define nvn_plat_flag base_plat_flag
#define rp_shader_resolve base_shader_resolve
#define nvn_gpu_buf_create base_buf_create
#define nvn_gpu_view_release base_view_release
#define nvn_gpu_samp_release base_samp_release
#define nvn_dirty_now base_dirty_now
#define nvn_dirty_page_armed base_page_armed
#define nvn_plat_log base_plat_log
#include "t_nvn_replay.c"
#undef main
#undef nvn_gpu_format_caps
static int clear_order, watch_clear;
uint32_t nvn_gpu_format_caps(uint32_t f) {
    return base_format_caps(f) | (f == NVN_FORMAT_RGBA8 ? NVN_GPU_FMT_RENDER | NVN_GPU_FMT_CLEAR_FOLD : 0);
}
int nvn_gpu_cmd_keep_clear_view(nvn_gpu_cmd c, nvn_gpu_view v) { return c && v; }
void nvn_gpu_clear_kept_view(nvn_gpu_cmd c, nvn_gpu_view v, const float rgba[4], const uint32_t u4[4], int is_int) {
    (void)rgba; (void)u4; (void)is_int;
    CHECK(watch_clear && c && v);
    clear_order = clear_order * 10 + 2;
}
#undef nvn_gpu_set_dyn
#undef nvn_gpu_set_vbuf
#undef nvn_gpu_bind
#undef nvn_gpu_draw
#undef nvn_gpu_buf_write
#undef nvn_gpu_tex_upload
#undef nvn_gpu_cmd_begin
#undef nvn_plat_flag
#undef rp_shader_resolve
#undef nvn_gpu_buf_create
#undef nvn_gpu_view_release
#undef nvn_gpu_samp_release
#undef nvn_dirty_now
#undef nvn_dirty_page_armed
#undef nvn_plat_log
static int g_mode, g_rec; static uint64_t g_row[200000]; static int g_nrow; static uint64_t g_pend_h = 0;   // g_pend_h：自上一笔以来的写
// 认对象按内容与创建序号，不按地址（释放后地址会被复用）：缓冲 = 建的先后；贴图 = 替身的递增序号；视图 = 贴图 + 视图记录；采样器 = 替身记的环绕
static struct { const void *p; uint64_t ord; } g_bufs[4096]; static int g_nbufs; static uint64_t g_buf_ord;
static uint64_t cbuf(const void *p) { if (!p) return 0; if (p == &g_arena_buf) return 1; for (int i = g_nbufs - 1; i >= 0; i--) if (g_bufs[i].p == p) return g_bufs[i].ord + 2; return 2; }
nvn_gpu_rc nvn_gpu_buf_create(uint64_t bytes, int mem, const void *init, nvn_gpu_buf *out, nvn_gpu_err *err) { const nvn_gpu_rc r = base_buf_create(bytes, mem, init, out, err); if (*out && g_nbufs < 4096) { g_bufs[g_nbufs].p = *out; g_bufs[g_nbufs++].ord = ++g_buf_ord; } return r; }
static uint64_t mix(uint64_t h, uint64_t v) { h ^= v; h *= 0x9E3779B97F4A7C15ull; return h ^ h >> 31; }
static uint64_t blk(uint64_t h, const void *p, size_t n) { const uint8_t *b = p; for (size_t i = 0; i < n; i++) h = mix(h, b[i]); return h; }
static uint64_t cview(nvn_gpu_view v) { if (!v) return 0; uint64_t h = v->of ? (uint64_t)v->of->ord : 0; h = mix(h, v->has_v); if (v->has_v) h = blk(h, &v->v, sizeof v->v); h = mix(h, cbuf(v->buf)); h = mix(h, v->off); return mix(h, v->bytes); }
static uint64_t csamp(nvn_gpu_samp p) { return p ? 1 + (uint64_t)(uint32_t)p->x : 0; }
static int g_mask = 31; static int g_flag_tex_bytes_off;
int nvn_plat_flag(const char *n, int d) { if (g_flag_tex_bytes_off && !strcmp(n, "nvk_tex_byte_equal")) return 0; return !strcmp(n, "nvk_draw_same_mask") ? g_mask : !strcmp(n, "nvk_draw_same") ? g_mode : !strcmp(n, "nvk_view_memo") ? 1 : base_plat_flag(n, d); }
static struct { nvn_gpu_dyn dyn; int has_dyn; nvn_gpu_buf vb[16]; uint64_t vo[16]; uint32_t vbs; nvn_gpu_binding b[3][16]; uint32_t nb[3]; nvn_gpu_cmd c; } E;
nvn_gpu_rc nvn_gpu_cmd_begin(const nvn_gpu_cmd_desc *d, nvn_gpu_cmd *out, nvn_gpu_err *err) { const nvn_gpu_rc r = base_cmd_begin(d, out, err); if (*out && !(*out)->is_pre) { memset(&E, 0, sizeof E); } return r; }   // 后端的命令段是新的：什么都没设过
void nvn_gpu_set_dyn(nvn_gpu_cmd c, const nvn_gpu_dyn *d) { E.dyn = *d; E.has_dyn = 1; E.c = c; base_set_dyn(c, d); }
void nvn_gpu_set_vbuf(nvn_gpu_cmd c, uint32_t s, nvn_gpu_buf b, uint64_t o) { if (s < 16) { E.vb[s] = b; E.vo[s] = o; E.vbs |= 1u << s; } base_set_vbuf(c, s, b, o); }
static const void *g_uaf_view; static int g_uaf_view_rid, g_uaf_view_freed, g_uaf_view_bound;
static const void *g_uaf_samp; static int g_uaf_samp_freed, g_uaf_samp_bound;
static void (*g_mid_dirty_hook)(void);
static int g_mid_dirty_skip;
static int g_dirty_now_calls;
uint64_t nvn_dirty_now(void) {
    g_dirty_now_calls++;
    if (g_mid_dirty_hook) {
        if (g_mid_dirty_skip > 0) g_mid_dirty_skip--;
        else { void (*fn)(void) = g_mid_dirty_hook; g_mid_dirty_hook = NULL; fn(); }
    }
    return base_dirty_now();
}
static void (*g_mid_lser_hook)(void);
static uint64_t g_mid_lser_after_sm_tex;
static int g_bc1_snap_on, g_bc1_snap_replace, g_bc1_snap_calls, g_bc1_cold_calls;
int nvn_gpu_tex_create_bc1_snapshot(nvn_gpu_cmd c, const nvn_gpu_tex_desc *d, const void *src, uint64_t len,
                                    uint64_t serial, nvn_gpu_tex *out, uint64_t *plain_bytes, nvn_gpu_err *err) {
    (void)c; (void)src; (void)serial;
    if (!g_bc1_snap_on) return 0;
    g_bc1_cold_calls++;
    if (!nvn_gpu_ok(nvn_gpu_tex_create(d, out, err))) return -1;
    if (plain_bytes) *plain_bytes = len;
    return 1;
}
int nvn_gpu_tex_bc1_snapshot(nvn_gpu_cmd c, nvn_gpu_tex tex, const void *src, uint64_t len,
                             uint64_t serial, nvn_gpu_tex *next, uint64_t *plain_bytes) {
    (void)c; (void)src; (void)serial;
    if (!g_bc1_snap_on) return 0;
    g_bc1_snap_calls++;
    if (next && g_bc1_snap_replace) {
        nvn_gpu_err err = {0};
        if (!nvn_gpu_ok(nvn_gpu_tex_create(&tex->d, next, &err))) return -1;
    }
    if (plain_bytes) *plain_bytes = len;
    return 1;
}
void nvn_gpu_bind(nvn_gpu_cmd c, nvn_gpu_stage st, const nvn_gpu_binding *b, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        if (b[i].cls == NVN_GPU_RES_TEX_SAMP || b[i].cls == NVN_GPU_RES_TEX || b[i].cls == NVN_GPU_RES_IMAGE) {
            // 按 rid 识别已 release 的视图，避免 free 后 calloc 复用同一堆地址造成误报；ASan 下若真用已释放指针此处也会立即报 UAF。
            if (g_uaf_view_rid && g_uaf_view_freed && b[i].u.ts.view && b[i].u.ts.view->rid == g_uaf_view_rid) g_uaf_view_bound++;
            if (g_uaf_samp && g_uaf_samp_freed && b[i].u.ts.samp == g_uaf_samp) g_uaf_samp_bound++;
        }
    }
    if ((int)st < 2) { E.nb[st] = n; memcpy(E.b[st], b, (n < 16 ? n : 16) * sizeof *b); }
    base_bind(c, st, b, n);
}
static uint8_t g_pm_unarmed[NPG];   // 只读保护未落地，页上的写不进日志
static int before_ro, g_apply_bw;   // g_apply_bw：录成 GPU 拷贝的同步当场落进镜像的 CPU 内存（用例里绘制按序执行，等价于 GPU 按序）
void nvn_gpu_buf_write(nvn_gpu_cmd c, nvn_gpu_buf dst, uint64_t off, const void *src, uint64_t n) { if (g_rec) { g_pend_h = mix(g_pend_h, 1); g_pend_h = mix(g_pend_h, cbuf(dst)); g_pend_h = mix(g_pend_h, off); g_pend_h = blk(g_pend_h, src, (size_t)n); } base_buf_write(c, dst, off, src, n);
    if (g_apply_bw && dst && dst->cpu && off <= dst->bytes && n <= dst->bytes - off) memcpy(dst->cpu + off, src, (size_t)n);
    if (before_ro && src == g_pmem) {
        g_pmem[0] = 0xb2;   // A 已复制，B 写完另一线程才发布只读
        g_pm_unarmed[0] = before_ro = 0;
    }
}
static uint64_t g_tex_up_calls, g_tex_up_last_ib;
static int g_tex_up_last_x, g_tex_up_last_y, g_tex_up_last_w, g_tex_up_last_h;
static uint8_t g_tex_up_last_b0, g_tex_up_last_sample[64];
void nvn_gpu_tex_upload(nvn_gpu_cmd c, nvn_gpu_tex t, uint32_t l, uint32_t y, const NVNcopyRegion *r, const void *src, uint64_t rb, uint64_t ib) {
    g_tex_up_calls++;
    g_tex_up_last_ib = ib;
    g_tex_up_last_x = r ? r->xoffset : 0; g_tex_up_last_y = r ? r->yoffset : 0;
    g_tex_up_last_w = r ? r->width : (t ? (int)t->d.d.width : 0);
    g_tex_up_last_h = r ? r->height : (t ? (int)t->d.d.height : 0);
    if (src && ib) {
        g_tex_up_last_b0 = *(const uint8_t *)src;
        size_t cp = ib < sizeof g_tex_up_last_sample ? (size_t)ib : sizeof g_tex_up_last_sample;
        memcpy(g_tex_up_last_sample, src, cp);
    }
    if (g_rec) { g_pend_h = mix(g_pend_h, 2); g_pend_h = mix(g_pend_h, t ? (uint64_t)t->ord : 0); g_pend_h = blk(g_pend_h, src, ib < 256 ? (size_t)ib : 256); }
    base_tex_upload(c, t, l, y, r, src, rb, ib);
}
static const void *g_freed_view; static int g_freed_hit; void nvn_gpu_view_release(nvn_gpu_view v) { if (g_freed_view && v == g_freed_view) g_freed_hit++; if (g_uaf_view && v == g_uaf_view) g_uaf_view_freed++; base_view_release(v); }
void nvn_gpu_samp_release(nvn_gpu_samp s) { if (g_uaf_samp && s == g_uaf_samp) g_uaf_samp_freed++; base_samp_release(s); }
static char g_same_red1[1200];   // 第一条「说相同而结果不同」
void nvn_plat_log(int level, const char *cls, const char *text) { if (text && strstr(text, "短路判定说") && !g_same_red1[0]) snprintf(g_same_red1, sizeof g_same_red1, "%s", text); base_plat_log(level, cls, text); }
int nvn_dirty_page_armed(const void *span, const void *addr) { if (span == g_pmem) { const size_t k = (size_t)((const uint8_t *)addr - g_pmem) / PG; if (k < NPG && g_pm_unarmed[k]) return 0; } return base_page_armed(span, addr); }
static uint32_t g_seed; static uint32_t rnd(void) { g_seed ^= g_seed << 13; g_seed ^= g_seed >> 17; g_seed ^= g_seed << 5; return g_seed; }
static void event(void);
static int g_in_draw_ev; static int g_pg_was;
void nvn_gpu_draw(nvn_gpu_cmd c, const nvn_gpu_draw_args *a) {
    if (g_rec) {
        uint64_t h = g_pend_h; g_pend_h = 0;
        h = mix(h, E.has_dyn); if (E.has_dyn) h = blk(h, &E.dyn, sizeof E.dyn);
        for (int i = 0; i < 16; i++) if (E.vbs >> i & 1) { h = mix(h, cbuf(E.vb[i])); h = mix(h, E.vo[i]); }
        for (int s = 0; s < 2; s++) { h = mix(h, E.nb[s]); for (uint32_t i = 0; i < E.nb[s] && i < 16; i++) { const nvn_gpu_binding *b = &E.b[s][i]; h = mix(h, b->ent << 8 | b->cls);
            if (b->cls == NVN_GPU_RES_UBO || b->cls == NVN_GPU_RES_SSBO) { h = mix(h, cbuf(b->u.b.buf)); h = mix(h, b->u.b.off); h = mix(h, b->u.b.len); } else { h = mix(h, cview(b->u.ts.view)); h = mix(h, csamp(b->u.ts.samp)); } } }
        h = mix(h, cbuf(a->ibuf)); h = mix(h, a->ioff); h = mix(h, a->prim); h = mix(h, a->count);
        if (g_nrow < 200000) g_row[g_nrow++] = h;
    }
    if (watch_clear) clear_order = clear_order * 10 + 1;
    base_draw(c, a);
    if (g_rec && g_in_draw_ev && rnd() % 3 == 0) event();
}
static struct rp_prog g_pr[3];
int rp_shader_resolve(const struct rp_shader_req *q, const struct rp_prog **out) { g_resolves++; g_last_req = *q; *out = &g_pr[rp_S.bser[0] == 41 ? 1 : rp_S.bser[0] == 51 ? 2 : 0]; return 0; }
static void ent(struct rp_prog *p, int st, uint32_t cls, uint32_t kind, uint32_t reg) { nvn_gpu_layout_ent *e = &p->ent[st][p->nent[st]++]; e->cls = (uint8_t)cls; e->src_kind = (uint8_t)kind; e->src_reg = (uint16_t)reg; e->src_reg2 = UINT16_MAX; e->count = 1; e->access = NVN_GPU_ACC_R; }
// 绑定掩码用 0x07（顶点 / 片元 / 几何）：这里的程序没有细分阶段，按号绑定又没有快照可窄化，0x1f 会把细分两阶段当成已绑（本仓支持细分），每笔按「细分没配补丁图元」跳过
static void progs(void) {
    for (int k = 0; k < 3; k++) { struct rp_prog *p = &g_pr[k]; memset(p, 0, sizeof *p); for (int st = 0; st < RP_PROG_INLINE_STAGES; st++) for (int i = 0; i < RP_PROG_ENT_MAX; i++) p->ent[st][i].src_reg2 = UINT16_MAX; p->sh[0] = &g_fsh[0]; p->sh[1] = &g_fsh[1]; p->support_bytes = 2608; p->attr_mask = 3; p->color_out_mask = 0xf;
        ent(p, 0, NVN_GPU_RES_UBO, NVN_RB_SUPPORT, 0); if (k == 2) ent(p, 0, NVN_GPU_RES_SSBO, NVN_RB_SBUFP, 0); ent(p, 0, NVN_GPU_RES_UBO, NVN_RB_CBUF, 2); if (k == 0) ent(p, 0, NVN_GPU_RES_SSBO, NVN_RB_SBUFP, 0);   // 同样的缓冲、程序不同则项号不同
        ent(p, 1, NVN_GPU_RES_TEX_SAMP, NVN_RB_TEX, 5); p->dtt[1][0] = NVN_TEXTURE_TARGET_2D + 1; if (k == 0) { ent(p, 1, NVN_GPU_RES_TEX_SAMP, NVN_RB_TEX, 6); p->dtt[1][1] = NVN_TEXTURE_TARGET_2D + 1; ent(p, 1, NVN_GPU_RES_UBO, NVN_RB_CBUF, 1); } }
}
static prog_t PA = {.magic = MAGIC('P', 'R', 'O', 'G'), .serial = 31}, PB = {.magic = MAGIC('P', 'R', 'O', 'G'), .serial = 41}, PC = {.magic = MAGIC('P', 'R', 'O', 'G'), .serial = 51};
static tex_t TX[6], RT[2]; static samp_par SP[3]; static uint64_t g_base; static uint64_t g_land_key, g_land_id; static int g_tx_gen;
static void tex_fill(int k) { memset(TX[k].mem, (int)(0x10 + k + g_tx_gen++), 64); }
static pool_t g_tpp;
static void mk_texs(void) { g_tpp = g_tp; g_tpp.mem = g_pmem; g_tpp.size = sizeof g_pmem; for (int k = 0; k < 6; k++) { TX[k] = mk_tex((uint64_t)(400 + k), 0x20000 + 0x4000 * k, NVN_FORMAT_RGBA8, 8, 8, 1, 0); TX[k].pool = &g_tpp; TX[k].off = 6 * PG + k * 1024; TX[k].mem = g_pmem + TX[k].off; memset(TX[k].mem, 0x10 + k, 256); if (k & 1) nvn_be_tex_cpu_written(&TX[k]); nvn_be_tex_init(&TX[k]); nvn_be_reg_tex(7 + k, &TX[k], NULL); } for (int i = 0; i < 3; i++) { memset(&SP[i], 0, sizeof SP[i]); SP[i].ws = (uint32_t)(i + 1); nvn_be_reg_samp(3 + i, &SP[i]); } RT[0] = mk_tex(301, 0x100000, NVN_FORMAT_RGBA8, 64, 36, 1, 0); RT[1] = mk_tex(302, 0x140000, NVN_FORMAT_RGBA8, 32, 32, 1, 0); }
// 换底 / 跟踪不可靠 / 跟踪区间撤掉恢复这三类事件同真实现 nvn_dirty.c 的 log_inval_begin/end：序号先推、事件做完再发布，
//   否则替身里这些事件不推序号，按序号跳过日志的快路会沿用作废前的「干净」结论，逐笔对拍报出真实现不会有的差异。
static int g_lpend = -1;   // 开始追加 / 发布完的日志事件数（真实现：缺页时先于推代际变）；g_lpend：正写到一半的那页（-1 = 没有）
static int g_lser_bump_at;   // 证书用例：第 n 次取「写完了没有」时开始一条日志事件（判定的两次读之间插进来）
uint64_t nvn_dirty_log_serial(int *settled) {
    if (settled && g_lser_bump_at && !--g_lser_bump_at) g_lser++;
    if (g_mid_lser_hook) {
        uint64_t sm[5], rd[5]; void rp_same_stats(uint64_t *, uint64_t *);
        rp_same_stats(sm, rd);
        if (sm[3] > g_mid_lser_after_sm_tex) { void (*fn)(void) = g_mid_lser_hook; g_mid_lser_hook = NULL; fn(); }
    }
    if (settled) *settled = g_lpub == g_lser;
    return g_lser;
}
static void page_dirty(uint32_t k) { g_lser++; g_lpub++; g_pg_gen[k % NPG] = ++g_dirty_now; memset(g_pmem + (k % NPG) * PG + 300, (int)(rnd() & 0xff), 16); }
// 会让解析结果失效的事：都发生在两笔绘制之间
static void event(void) {
    if (g_lpend >= 0 && rnd() % 2) { g_pg_gen[g_lpend] = g_dirty_now + 1; memset(g_pmem + (size_t)g_lpend * PG + 600, (int)(rnd() & 0xff), 8); g_lpub++; g_lpend = -1; return; }   // 写到一半的事件写完：日志里这才看得见
    switch (rnd() % 19) {
    case 0: case 1: page_dirty(rnd()); break;                                   // 写跟踪事件：这一页要重新同步
    case 2: rp_buf_frame_flip(); break;                                          // 帧间翻转偏好
    case 3: case 15: if (!g_land_id) g_land_id = rp_buf_gpu_write_note(g_base + (rnd() % 6) * PG + 64, 64, &g_land_key); else { rp_buf_gpu_write_land(g_land_key, g_land_id, (int)(rnd() & 1)); g_land_id = 0; } break;   // GPU 写登记 / 落地
    case 4: { const int k = (int)(rnd() % 6); tex_fill(k); nvn_be_tex_cpu_written(&TX[k]); g_dirty_written = ++g_dirty_now; break; }   // CPU 写贴图（显式通知）
    case 11: { const int k = 1 + 2 * (int)(rnd() % 3); tex_fill(k); g_dirty_written = g_dirty_now + 1; g_dirty_now += 2; break; }   // CPU 写已在册的贴图：只有页脏

    case 5: { const int k = (int)(rnd() % 6); nvn_be_reg_tex(7 + (int)(rnd() % 6), &TX[k], NULL); break; }        // 重登记
    case 6: { const int k = (int)(rnd() % 3); SP[k].ws = rnd() % 5; nvn_be_reg_samp(3 + (int)(rnd() % 3), &SP[k]); break; }
    case 7: { const uint32_t k = rnd(); const int ser = !(k >> 8 & 1);   // 只抽一次随机数：事件流与改前逐个相同（逐笔对拍的射程不变），半支由同一个数的第 8 位定（NPG = 8 只用低 3 位）
              if (ser) g_lser++; g_dirty_map++; g_pg_gen[k % NPG] = g_dirty_now + 1; if (ser) g_lpub++; break; }   // 映射代号：ser = 原地换底（页代号推了、全局写代号没动，整段在日志作废括号里）；
              //   !ser = 长度变的换底后半段（真实现 replace_range：remove_range 推完序号 → 无别名的 add_range 不推 → 才推映射代号），两笔之间只有映射代号变
    case 8: { const int k = (int)(rnd() % 6); nvn_be_tex_release(&TX[k]); TX[k].serial += 100; nvn_be_tex_init(&TX[k]); nvn_be_reg_tex(7 + k, &TX[k], NULL); break; }   // 释放再建
    case 9: rp_tex_mark_gpu_written(&TX[rnd() % 6]); break;
    case 10: { const uint32_t k = rnd(); const int ser = !(k >> 8 & 1);   // 同 case 7 只抽一次
               if (ser) g_lser++; g_block_unreliable = (int)(k % 8 == 0); if (ser) g_lpub++; break; }   // ser = tracking_mark_unreliable / 恢复（在日志作废括号里）；
               //   !ser = 局部解防 ENOMEM 重试（真实现 g_local_fault_unprotects 进出不走日志作废括号）：只有「跟踪可靠」变
    case 12: { const uint32_t p = rnd() % 5; memset(g_pmem + p * PG + 40, (int)(rnd() & 0xff), 8); rp_write_note(g_base + p * PG + 40, 8); break; }   // 回放自己改游戏内存（三条按序写）
    case 13: { const uint32_t p = rnd() % 6; if (g_pm_unarmed[p]) { memset(g_pmem + p * PG + 200, (int)(rnd() & 0xff), 8); g_pm_unarmed[p] = rnd() & 1; } else { page_dirty(p); g_pm_unarmed[p] = 1; } break; }   // 加保护没落地：写不进日志、也不推代号，只靠「每次都重传」
    case 16: { const uint32_t p = rnd() % 6; g_lser++; g_lpub++; g_pg_gen[p] = g_dirty_now + 1; memset(g_pmem + p * PG + 500, (int)(rnd() & 0xff), 8); break; }   // 缺页的空窗：日志已追加、页已可写，全局写代号还没推（下一次写跟踪事件才推）
    case 17: if (g_lpend < 0) { g_lpend = (int)(rnd() % 6); g_lser++; } break;   // 日志事件写到一半：开始数已加、读者还看不见（游标停在它前面）
    case 14: if (rnd() % 6 == 0) { g_lser++; g_pg_tracked = !g_pg_tracked && g_pg_was; g_dirty_map++; g_lpub++; } break;     // 跟踪区间撤掉 / 恢复（映射代号随之变）：撤掉期间受跟踪的池取不到页代号，逐页路每次都整段传
    default: rp_buf_alias_set(0x7000000000ull + (rnd() % 3) * 0x10000, 0x8000, rnd() & 1 ? g_base : 0); break;
    }
}
static void bind_all(stream *s) {
    p_bind_vattr *va = put(s, OP_BIND_VATTR, sizeof *va); va->n = 2; va_st a0 = {.fmt = 0x2A, .offset = 0, .stream = 1}, a1 = {.fmt = 0x2A, .offset = 4, .stream = 2}; memcpy(&va->st[0], &a0, 4); memcpy(&va->st[1], &a1, 4);
    p_bind_vstream *vs = put(s, OP_BIND_VSTREAM, sizeof *vs); vs->n = 3; vs->st[1].stride = 16; vs->st[2].stride = 32;
    for (int i = 1; i <= 2; i++) { p_bind_vbuf_single *vb = put(s, OP_BIND_VBUF, sizeof *vb); vb->first = i; vb->size = 64; vb->addr = g_base + (uint64_t)i * PG + 32 - 0x1000; }
    p_bind_buf *ub = put(s, OP_BIND_UBO, sizeof *ub); ub->stage = 0; ub->index = 2; ub->addr = g_base + 128; ub->size = 256;
    ub = put(s, OP_BIND_UBO, sizeof *ub); ub->stage = 1; ub->index = 1; ub->addr = g_base + 3 * PG; ub->size = 256;
    ub = put(s, OP_BIND_SSBO, sizeof *ub); ub->stage = 0; ub->index = 0; ub->addr = g_base + 4 * PG; ub->size = 256;
    p_bind_handles *bh = put(s, OP_BIND_TEX, sizeof *bh); bh->stage = 1; bh->first = 5; bh->n = 1; bh->h[0] = 7 | 3 << 20;
    bh = put(s, OP_BIND_TEX, sizeof *bh); bh->stage = 1; bh->first = 6; bh->n = 1; bh->h[0] = 8 | 4 << 20;
    p_viewports *vp = put(s, OP_VIEWPORTS, sizeof *vp); vp->n = 1; vp->v[0][2] = 64; vp->v[0][3] = 36;
}
static void change(stream *s) {
    switch (rnd() % 16) {
    case 0: { p_bind_handles *b = put(s, OP_BIND_TEX, sizeof *b); b->stage = 1; b->first = 5 + (int)(rnd() & 1); b->n = 1; b->h[0] = (7 + rnd() % 6) | (uint64_t)(3 + rnd() % 3) << 20; break; }
    case 1: { p_bind_vbuf_single *b = put(s, OP_BIND_VBUF, sizeof *b); b->first = 1 + (int)(rnd() & 1); b->size = 64; b->addr = g_base + (1 + rnd() % 5) * PG + 32 - 0x1000; break; }
    case 2: { p_bind_buf *b = put(s, OP_BIND_UBO, sizeof *b); const int f = (int)(rnd() & 1); b->stage = f; b->index = f ? 1 : 2; b->addr = g_base + (rnd() % 5) * PG + 256; b->size = 256; break; }
    case 3: { p_bind_buf *b = put(s, OP_BIND_SSBO, sizeof *b); b->stage = 0; b->index = 0; b->addr = rnd() % 6 == 0 ? 0x7000000000ull + (rnd() % 3) * 0x10000 : g_base + (rnd() % 3) * PG; b->size = 64 + (rnd() % 4) * 1500; break; }
    case 4: { p_viewports *v = put(s, OP_VIEWPORTS, sizeof *v); v->n = 1; v->v[0][2] = (float)(32 + rnd() % 3); v->v[0][3] = 36; break; }
    case 5: { p_scissor *c = put(s, OP_SCISSOR, sizeof *c); c->x = 0; c->y = 0; c->w = rnd() % 3 ? 8 + (int)(rnd() % 3) : 80; c->h = 20; break; }
    case 6: { p_stencil *c = put(s, OP_STENCIL, sizeof *c); c->which = (int)(rnd() % 3); c->face = 3; c->value_mask = (int)(rnd() & 3); c->mask = (int)(rnd() & 3); c->ref = (int)(rnd() & 3); break; }
    case 7: { p_poly_offset *c = put(s, OP_POLY_OFFSET, sizeof *c); c->factor = (float)(rnd() & 1); break; }
    case 8: { p_blend_color *c = put(s, OP_BLEND_COLOR, sizeof *c); c->rgba[0] = (float)(rnd() & 1); break; }
    case 9: { p_depth_range *c = put(s, OP_DEPTH_RANGE, sizeof *c); c->n = 0; c->f = (float)(1 + (rnd() & 1)); break; }
    case 10: { const int k = (int)(rnd() % 3); p_bind_program_id *id = put(s, OP_BIND_PROGRAM, sizeof *id); id->prog = k == 0 ? &PA : k == 1 ? &PB : &PC; id->serial = k == 0 ? 31 : k == 1 ? 41 : 51; id->stages = 0x07; break; }
    case 11: put_set_rt(s, &RT[rnd() & 1], NULL); break;
    case 12: { p_vp_swizzle *c = put(s, OP_VP_SWIZZLE, sizeof *c); c->n = 1; c->sw[0][1] = (uint8_t)(rnd() & 1); break; }
    case 13: { uint8_t *b = put(s, OP_BARRIER, 8); int32_t bits = (int32_t)(1u << (rnd() % 5)); memcpy(b, &bits, 4); break; }
    case 14: { p_bind_state *b = put(s, OP_BIND_STATE, sizeof *b); b->kind = 5; ds_st d = {0, 1, NVN_DEPTH_FUNC_LESS, 0, NVN_STENCIL_FUNC_ALWAYS, NVN_STENCIL_FUNC_ALWAYS, 1, 1, 1, 1, 1, 1}; d.dt = rnd() & 1; memcpy(b->bytes, &d, sizeof d); break; }
    default: { p_depth_clamp *c = put(s, OP_DEPTH_CLAMP, sizeof *c); c->on = (int)(rnd() & 1); break; }
    }
}
static void run(int seed, int subs) {
    pass_fresh(); memset(g_pg_gen, 0, sizeof g_pg_gen); g_pg_tracked = g_pg_was = seed % 3 != 0; memset(g_pm_unarmed, 0, sizeof g_pm_unarmed); g_dirty_now = 100; g_lser = g_lpub = 0; g_lpend = -1; g_dirty_written = 0; g_dirty_map = 1; g_block_unreliable = 0; memset(g_pmem, 0, sizeof g_pmem);
    g_buf_cpu_auto = 1; g_base = (uint64_t)(uintptr_t)g_pmem; nvn_be_pool_add(g_pmem, sizeof g_pmem); progs(); g_seed = (uint32_t)seed * 2654435761u | 1; g_land_id = 0; mk_texs();
    g_nrow = 0; g_rec = 1; g_in_draw_ev = 1; g_pend_h = 0; g_nbufs = 0; g_buf_ord = 0;
    for (int u = 0; u < subs; u++) {
        g_arena_used = 0; stream s = {0};
        if (!u) { p_bind_program_id *id = put(&s, OP_BIND_PROGRAM, sizeof *id); id->prog = &PA; id->serial = 31; id->stages = 0x07; put_set_rt(&s, &RT[0], NULL); bind_all(&s); }
        while (s.n < 3000) { for (int k = (int)(rnd() % 3); k-- > 0;) change(&s); const int rep = 1 + (int)(rnd() % 5); for (int d = 0; d < rep && s.n < 3200; d++) { if (rnd() & 1) { p_draw_idx *di = put(&s, OP_DRAW_IDX, sizeof *di); di->prim = 4; di->itype = 1; di->count = 3; di->ibuf = g_base + 5 * PG + 8 + (rnd() % 3) * 2; } else q_draw(&s); } }
        end(&s); submit1(&s); fake_complete(NVN_GPU_DONE_OK);
        for (int k = (int)(rnd() % 3); k-- > 0;) event();
    }
    g_rec = 0;
}
static void clear_test_draw(stream *list, int indexed) {
    if (!indexed) { q_draw(list); return; }
    p_draw_idx *di = put(list, OP_DRAW_IDX, sizeof *di);
    di->prim = 4; di->itype = 1; di->count = 3; di->instances = 1;
    di->ibuf = g_base + 5 * PG + 8;   // 与顶点流、常量、存储缓冲和采样贴图分开，只有索引解析会落清除
}
static void sync_order(void) {
    extern int rp_draw_same_force;
    pass_fresh();
    g_buf_cpu_auto = 0; g_pg_tracked = 1; g_dirty_now = 100; g_dirty_map = 1;
    g_lser = g_lpub = 10; g_block_unreliable = 0;
    memset(g_pg_gen, 0, sizeof g_pg_gen);
    g_base = (uintptr_t)g_pmem;
    nvn_be_pool_add(g_pmem, sizeof g_pmem);
    nvn_be_sub_begin();
    CHECK(rp_buf_resolve(&g_fake_cmd, g_base + PG, 64, NULL, NULL));
    g_nbw = 0;
    g_pmem[0] = 0xa1; before_ro = g_pm_unarmed[0] = 1;
    uint64_t ep = rp_buf_epoch();
    CHECK(rp_buf_resolve(&g_fake_cmd, g_base, 64, NULL, NULL));
    CHECK(!before_ro && g_nbw == 1 && g_bw[0].head[0] == 0xa1);
    CHECK(rp_buf_epoch() != ep);
    CHECK(rp_buf_resolve(&g_fake_cmd, g_base, 64, NULL, NULL));
    CHECK(g_nbw == 2 && g_bw[1].head[0] == 0xb2);
    nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
    nvn_be_pool_del(g_pmem);
    const int saved_misc = g_flag_misc_fast;
    g_flag_misc_fast = 1;
    for (int indexed = 0; indexed <= 1; indexed++) for (int mode = 0; mode <= 2; mode++) {
        pass_fresh(); g_buf_cpu_auto = 1; rp_draw_same_force = mode;
        nvn_be_pool_add(g_pmem, sizeof g_pmem); progs(); mk_texs();
        tex_t t = mk_tex(607, 0x20000, NVN_FORMAT_RGBA8, 16, 16, 1, 0);
        t.off = indexed ? 5 * PG : PG; t.mem = g_pmem + t.off; t.pool = &g_tpp;
        nvn_be_sub_begin();
        CHECK(rp_tex_resolve(&t, &g_fake_cmd));
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
        stream list = {0};
        p_bind_program_id *id = put(&list, OP_BIND_PROGRAM, sizeof *id);
        id->prog = &PA; id->serial = 31; id->stages = 7;
        put_set_rt(&list, &RT[0], NULL); bind_all(&list);
        clear_test_draw(&list, indexed); clear_test_draw(&list, indexed);
        p_clear_tex *op = put(&list, OP_CLEAR_TEX, sizeof *op);
        *op = (p_clear_tex){.tex = &t, .r = {0, 0, 0, 16, 16, 1}, .mask = 15,
                            .value_type = CLEAR_TEX_FLOAT, .c.f = {1, 0, 0, 1}};
        clear_test_draw(&list, indexed); end(&list);
        struct rp_tex_fold_stats stats;
        rp_tex_fold_stats_take(&stats);
        clear_order = 0; watch_clear = 1;
        submit1(&list); fake_complete(NVN_GPU_DONE_OK);
        watch_clear = 0;
        rp_tex_fold_stats_take(&stats);
        printf("clear %s mode=%d order=%d fall_buffer=%llu target=%llu\n", indexed ? "ib" : "vb", mode, clear_order,
               (unsigned long long)stats.counts[RP_TF_FALL_BUFFER], (unsigned long long)stats.counts[RP_TF_FALL_TARGET]);
        CHECK(stats.counts[RP_TF_FALL_BUFFER] == 1 && stats.counts[RP_TF_FALL_TARGET] == 0 && clear_order == 1121);
        nvn_be_pool_del(g_pmem);
    }
    g_flag_misc_fast = saved_misc;
    rp_draw_same_force = -1;
}
// 缓冲证书（nvk_draw_same 1 档）：只在上一笔完整解析证明成立时沿用；每个失效条件单独核，每笔核镜像字节 == 游戏内存
static uint64_t took_vb(void) { uint64_t t[5]; void rp_same_took(uint64_t *); rp_same_took(t); return t[0]; }
static int vb_fresh(void) {
    for (int i = 1; i <= 2; i++) {
        if (!(E.vbs >> i & 1) || !E.vb[i] || !E.vb[i]->cpu || E.vo[i] + 16 > sizeof g_pmem) return 0;
        if (memcmp(E.vb[i]->cpu + E.vo[i], g_pmem + E.vo[i], 16)) return 0;
    }
    return 1;
}
static _Alignas(4096) uint8_t g_pmem2[PG * 2];   // 别名用例的另一池
static int cert_line;
static int cert_draw(void) {   // 画一笔：返回顶点流这一笔是否真沿用；字节不对就红在调用行
    const uint64_t t0 = took_vb();
    stream s = {0}; q_draw(&s); end(&s); nvn_be_exec(s.b);
    if (!vb_fresh()) { g_checks++; g_fail++; printf("【红】 %s:%d  证书用例：顶点流镜像字节与游戏内存不同\n", __FILE__, cert_line); }
    return took_vb() != t0;
}
#define CERT(hit) do { cert_line = __LINE__; CHECK(cert_draw() == (hit)); } while (0)
static void bind_vb(int slot, uint64_t off, uint64_t size) {
    stream s = {0}; p_bind_vbuf_single *vb = put(&s, OP_BIND_VBUF, sizeof *vb);
    vb->first = (uint32_t)slot; vb->size = size; vb->addr = g_base + off - 0x1000; end(&s); nvn_be_exec(s.b);
}
static void t_cert_gates(void) {
    extern int rp_draw_same_force;
    pass_fresh(); g_buf_cpu_auto = 1; g_pg_tracked = 1; g_dirty_now = 100; g_dirty_written = 0; g_dirty_map = 1; g_lser = g_lpub = 0; g_lpend = -1; g_block_unreliable = 0;
    memset(g_pg_gen, 0, sizeof g_pg_gen); memset(g_pm_unarmed, 0, sizeof g_pm_unarmed); memset(g_pmem, 0x5a, sizeof g_pmem);
    g_base = (uint64_t)(uintptr_t)g_pmem; nvn_be_pool_add(g_pmem, sizeof g_pmem); progs(); mk_texs(); rp_draw_same_force = 1; g_apply_bw = 1;
    nvn_be_sub_begin();
    stream a = {0}; p_bind_program_id *id = put(&a, OP_BIND_PROGRAM, sizeof *id); id->prog = &PA; id->serial = 31; id->stages = 0x07;
    put_set_rt(&a, &RT[0], NULL); bind_all(&a); end(&a); nvn_be_exec(a.b);
    CERT(0); CERT(1);                                   // 首笔完整解析签发，第二笔沿用
    g_dirty_now++; CERT(0); CERT(1);                    // 只推全局写代号
    page_dirty(2); CERT(0); CERT(1);                    // 跨槽事件：只写第 2 条流的页
    g_lser_bump_at = 2; CERT(0); g_lser_bump_at = 0;    // 命中判定的第一次读之后开始追加：第二次读不一致，不沿用
    g_lpub = g_lser; CERT(0); CERT(1);
    g_dirty_map++; CERT(0); CERT(1);                    // 映射换代
    g_lser++; CERT(0); CERT(0);                         // 日志事件写到一半：不沿用、也不签发
    g_lpub = g_lser; CERT(0); CERT(1);                  // 写完：再走一次完整解析才签发
    bind_vb(1, PG + 32, 48); CERT(0); CERT(1);          // 长度表变
    bind_vb(2, PG + 96, 64); CERT(0); CERT(1);          // 双槽同页
    page_dirty(1); CERT(0); CERT(1);                    // 双槽同页：一个事件两条流都失效
    page_dirty(1); g_pm_unarmed[1] = 1; CERT(0);        // 旧写（日志里有）+ 加保护没落地：同步了，但拷贝前未证只读，不签发
    g_pmem[PG + 40] ^= 0xff; CERT(0);                   // 晚写（不进日志、不推代号）：旧页位还留着，这一笔照样重传
    g_pmem[PG + 100] ^= 0xff; CERT(0);
    g_pm_unarmed[1] = 0; CERT(0); CERT(1);              // 只读落地：完整解析一次后才签发
    uint64_t key = 0, gid = rp_buf_gpu_write_note(g_base + PG + 32, 16, &key);   // GPU 写真交
    CERT(0); CERT(0);
    rp_buf_gpu_write_land(key, gid, 1); CERT(0); CERT(1);
    gid = rp_buf_gpu_write_note(g_base + 2 * PG, 16, &key);                       // GPU 写邻页（同池、不交）
    CERT(0); CERT(0);
    rp_buf_gpu_write_land(key, gid, 0); CERT(0); CERT(1);
    gid = rp_buf_gpu_write_note(g_base + 5 * PG + 64, 16, &key);                  // GPU 写远页（同池、不交）
    CERT(0); CERT(0);
    rp_buf_gpu_write_land(key, gid, 1); CERT(0); CERT(1);
    {   // 别名：别的池上有在途 GPU 写本身不拦；本段在包络外、本池也不是别名后备才签发
        nvn_be_pool_add(g_pmem2, sizeof g_pmem2); const uint64_t b2 = (uint64_t)(uintptr_t)g_pmem2;
        CHECK(rp_buf_alias_set(0x7000000000ull, PG, b2));                          // 别名后备在另一池
        gid = rp_buf_gpu_write_note(b2 + 64, 16, &key); CHECK(gid != 0);
        CERT(0); CERT(1);                                                          // 另一池在途写：顶点流照样签发、沿用
        CHECK(rp_buf_alias_set(0x7000000000ull, PG, g_base + 5 * PG));            // 本池第 5 页成了别名后备（顶点流在 1、2 页，物理字节不交）
        CERT(0); CERT(0);                                                          // 本池作后备：不签发
        CHECK(rp_buf_alias_set(0x7000000000ull, PG, 0));
        CERT(0); CERT(1);
        rp_buf_gpu_write_land(key, gid, 1); CERT(0); CERT(1);
        nvn_be_pool_del(g_pmem2); CERT(0); CERT(1);                                // 删池换池表代号：完整解析一次再沿用（下面换提交单独核）
    }
    nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
    nvn_be_sub_begin(); CERT(0); CERT(1);               // 换提交
    g_block_unreliable = 1; CERT(0); CERT(0);           // 跟踪不可靠：不沿用、不签发
    g_block_unreliable = 0; CERT(0); CERT(0);           // 日志读失败、镜像已转逐页路：之后不再签发
    nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
    nvn_be_pool_del(g_pmem); rp_draw_same_force = -1; g_apply_bw = 0;
    // 取证：每份镜像只记第一个拒因与页，后面的拒（同镜像别的页 / 另一个解析失败）不覆盖前面的
    pass_fresh(); g_pg_tracked = 1; g_dirty_map++; g_block_unreliable = 0; g_lser = g_lpub; memset(g_pm_unarmed, 0, sizeof g_pm_unarmed);
    nvn_be_pool_add(g_pmem, sizeof g_pmem); nvn_be_sub_begin();
    CHECK(rp_buf_resolve(&g_fake_cmd, g_base + 3 * PG, 64, NULL, NULL));   // 先建镜像
    page_dirty(3); page_dirty(4); g_pm_unarmed[3] = g_pm_unarmed[4] = 1;
    rp_buf_cert_open(1);
    CHECK(rp_buf_resolve(&g_fake_cmd, g_base + 3 * PG, 64, NULL, NULL));
    CHECK(rp_buf_resolve(&g_fake_cmd, g_base + 4 * PG, 64, NULL, NULL));
    CHECK(!rp_buf_resolve(&g_fake_cmd, 0x10, 64, NULL, NULL));
    struct rp_buf_cert_rej rj[8]; const int nrj = rp_buf_cert_rejects(rj, 8);
    CHECK(!rp_buf_cert_close());
    CHECK(nrj == 2 && rj[0].mirror && rj[0].page == 3 && rj[0].why == RP_CERT_UNPROVEN && !rj[1].mirror && rj[1].why == RP_CERT_FAIL);
    rp_buf_cert_open(0); CHECK(rp_buf_resolve(&g_fake_cmd, g_base + 3 * PG, 64, NULL, NULL)); CHECK(!rp_buf_cert_close() && !rp_buf_cert_rejects(rj, 8));   // 生产档不取证
    nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK); nvn_be_pool_del(g_pmem); memset(g_pm_unarmed, 0, sizeof g_pm_unarmed);
}
static void mirror_flip_epoch(void) {
    pass_fresh();
    g_flag_mirror2_max_mb = 0;
    const uint64_t base = (uintptr_t)g_pmem;
    nvn_be_pool_add(g_pmem, sizeof g_pmem);
    nvn_be_sub_begin();
    nvn_gpu_buf first = NULL, second = NULL;
    CHECK(rp_buf_resolve(&g_fake_cmd, base, PG, &first, NULL) && first);
    const uint64_t epoch = rp_buf_epoch();
    rp_buf_frame_flip();
    CHECK(rp_buf_epoch() != epoch);
    CHECK(rp_buf_resolve(&g_fake_cmd, base, PG, &second, NULL) && second && second != first);
    nvn_be_sub_commit();
    fake_complete(NVN_GPU_DONE_OK);
    g_flag_mirror2_max_mb = -1;
    pass_fresh();
}

static tex_t g_mid_drop_tex;
static int g_mid_drop_tid;
static void mid_drop_reg_tex_cb(void) { nvn_be_reg_tex(g_mid_drop_tid, &g_mid_drop_tex, NULL); }
static void mid_late_fault_cb(void) {
    tex_fill(1);
    g_lser++; g_lpub = g_lser;
    g_dirty_written = ++g_dirty_now;
    g_pg_gen[6] = g_dirty_now;
}
static void mid_late_twice_cb(void) { mid_late_fault_cb(); g_mid_lser_after_sm_tex++; g_mid_lser_hook = mid_late_fault_cb; }
static void mid_late_unrelated_cb(void) {
    g_lser++; g_lpub = g_lser;
    g_pg_gen[0] = ++g_dirty_now;   // 无关页 0（非 TX[0]/TX[1] 所在页 6）
}
static void mid_late_unarmed_cb(void) {
    tex_fill(1);
    g_pm_unarmed[6] = 1;
    g_lser++; g_lpub = g_lser;
    g_dirty_written = ++g_dirty_now;
    g_pg_gen[6] = g_dirty_now;
}
static void mid_late_fallback_cb(void) {
    tex_fill(1);
    g_lser++; g_lpub = g_lser;
    g_dirty_map++;                 // 迫使 nvn_dirty_log_read 回退到逐页路径
    g_dirty_written = ++g_dirty_now;
}
static void mid_late_mixed_cb(void) {
    // 混合：TX[0]（页 6 auto_log）走真晚到日志命中；TX[1]（g_block_mem 手工日志）故意置 bad 回退逐页
    tex_fill(0);
    g_lser++; g_lpub = g_lser;
    g_dirty_written = ++g_dirty_now;
    g_pg_gen[6] = g_dirty_now;
    g_log_fake_bad = 1;
}
static void mid_late_unsettled_cb(void) {
    // 这条写已在日志里命中（页 6 脏），同时全局还有写没写完（g_lpub < g_lser）：判定时干净的证明不受影响，归入 late
    tex_fill(1);
    g_lser++;
    g_dirty_written = ++g_dirty_now;
    g_pg_gen[6] = g_dirty_now;
}
void rp_res_set_content_pub_mid_hook(void (*fn)(void));
static int g_pub_mid_arm, g_pub_mid_hits, g_pub_mid_tid;
static nvn_gpu_view g_pub_mid_view;
static void content_pub_mid_cb(void) {
    if (!g_pub_mid_arm) return;
    g_pub_mid_arm = 0;
    g_pub_mid_hits++;
    rp_view_pin_begin();
    rp_view_track_begin();
    g_pub_mid_view = rp_view_by_id_decl(g_pub_mid_tid, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL);
}

static void t_sm_tex_uaf_and_dirty_gates(void) {
    extern int rp_draw_same_force;
    void rp_same_stats(uint64_t *, uint64_t *);
    void rp_same_late(uint64_t *);
    uint64_t rp_res_thread_uploads(void);
    void rp_res_tex_gone(uint64_t serial);
    // S1: 同笔取视图中途 treg_drop_view（另一张贴图仍命中备忘/新建），rp_view_track_end 必须拒记，
    //     且端到端 nvk_draw_same=1 下一笔不能把已 release 的视图 V0 交进 nvn_gpu_bind。
    {
        pass_fresh(); g_buf_cpu_auto = 1; g_dirty_now = 100; g_lser = g_lpub = 10; g_dirty_map = 1; g_block_unreliable = 0;
        g_base = (uint64_t)(uintptr_t)g_pmem; nvn_be_pool_add(g_pmem, sizeof g_pmem); progs(); mk_texs();
        tex_t a1 = mk_tex(960, 0x200000, NVN_FORMAT_RGBA8, 16, 16, 1, 0);
        tex_t a2 = mk_tex(961, 0x210000, NVN_FORMAT_RGBA8, 32, 32, 1, 0);
        tex_t b1 = mk_tex(962, 0x220000, NVN_FORMAT_RGBA8, 16, 16, 1, 0);
        nvn_be_reg_tex(40, &a1, NULL); nvn_be_reg_tex(41, &b1, NULL);
        nvn_be_sub_begin();
        rp_view_pin_begin();
        nvn_gpu_view v0 = rp_view_by_id_decl(40, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL);
        nvn_gpu_view v1 = rp_view_by_id_decl(41, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL);
        rp_view_pin_end();
        CHECK(v0 && v1);
        g_uaf_view = v0; g_uaf_view_freed = 0; g_uaf_view_bound = 0;
        struct rp_view_track t;
        rp_view_pin_begin(); rp_view_track_begin();
        CHECK(rp_view_by_id_decl(40, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL) == v0);
        nvn_be_reg_tex(40, &a2, NULL);
        CHECK(rp_view_by_id_decl(41, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL) == v1);
        const int ok = rp_view_track_end(&t);
        rp_view_pin_end();
        CHECK(g_uaf_view_freed == 1);
        CHECK(!ok && !t.ok);
        rp_view_pin_begin(); CHECK(!rp_view_track_reuse(&t)); rp_view_pin_end();
        g_uaf_view = NULL;
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
    }
    // S1-e2e: 端到端两笔连续绘制（nvk_draw_same=1）：第 1 笔取槽 0 得到 V0 后，取槽 1 前并发重登记槽 0（挂起释放 V0）；
    //         第 1 笔收尾释放 V0，第 2 笔绝不能把已释放的 V0 交给 nvn_gpu_bind。
    {
        pass_fresh(); g_buf_cpu_auto = 1; g_dirty_now = 100; g_lser = g_lpub = 10; g_dirty_map = 1; g_block_unreliable = 0;
        g_base = (uint64_t)(uintptr_t)g_pmem; nvn_be_pool_add(g_pmem, sizeof g_pmem); progs(); mk_texs();
        tex_t a1 = mk_tex(963, 0x230000, NVN_FORMAT_RGBA8, 16, 16, 1, 0);
        tex_t a2 = mk_tex(964, 0x240000, NVN_FORMAT_RGBA8, 32, 32, 1, 0);
        nvn_be_reg_tex(40, &a1, NULL);
        rp_draw_same_force = 1;
        nvn_be_sub_begin();
        stream s0 = {0};
        p_bind_program_id *id = put(&s0, OP_BIND_PROGRAM, sizeof *id); id->prog = &PA; id->serial = 31; id->stages = 0x07;
        put_set_rt(&s0, &RT[0], NULL); bind_all(&s0);
        p_bind_handles *bh = put(&s0, OP_BIND_TEX, sizeof *bh); bh->stage = 1; bh->first = 5; bh->n = 1; bh->h[0] = 40 | (3ull << 20);
        bh = put(&s0, OP_BIND_TEX, sizeof *bh); bh->stage = 1; bh->first = 6; bh->n = 1; bh->h[0] = 7 | (4ull << 20);
        q_draw(&s0); q_draw(&s0); end(&s0); nvn_be_exec(s0.b);
        nvn_gpu_view v0 = g_fb[1][0].u.ts.view;
        CHECK(v0 != NULL);
        g_uaf_view = v0; g_uaf_view_rid = v0->rid; g_uaf_view_freed = 0; g_uaf_view_bound = 0;
        g_mid_drop_tid = 40; g_mid_drop_tex = a2;
        g_mid_dirty_skip = 5;
        g_mid_dirty_hook = mid_drop_reg_tex_cb;
        stream s1 = {0};
        bh = put(&s1, OP_BIND_TEX, sizeof *bh); bh->stage = 1; bh->first = 5; bh->n = 1; bh->h[0] = 40 | (3ull << 20);
        q_draw(&s1); q_draw(&s1); end(&s1); nvn_be_exec(s1.b);
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
        CHECK(g_mid_dirty_hook == NULL);
        CHECK(g_uaf_view_freed == 1);
        CHECK(g_uaf_view_bound == 0);
        CHECK(g_fb[1][0].u.ts.view && g_fb[1][0].u.ts.view->rid != g_uaf_view_rid);
        g_uaf_view = NULL; g_uaf_view_rid = 0;
        rp_draw_same_force = -1;
    }
    // S2: 同笔中途 g_vf 视图被 vf_drop_of（rp_res_tex_gone + nvn_be_alias_drop_pool）挂起释放，rp_view_track_end 必须拒记。
    {
        pass_fresh(); g_buf_cpu_auto = 1; g_dirty_now = 100; g_lser = g_lpub = 10; g_dirty_map = 1; g_block_unreliable = 0;
        g_base = (uint64_t)(uintptr_t)g_pmem; nvn_be_pool_add(g_pmem, sizeof g_pmem); mk_texs();
        pool_t p2 = g_tp; p2.mem = g_pmem; p2.size = sizeof g_pmem;
        tex_t c = mk_tex(970, 0x270000, NVN_FORMAT_RGBA8, 16, 16, 1, 0);
        c.pool = &p2;
        nvn_be_reg_tex(43, &c, NULL);
        nvn_be_sub_begin();
        rp_view_pin_begin();
        nvn_gpu_view vf = rp_view_by_id_decl(43, NVN_TEXTURE_TARGET_2D_ARRAY + 1, 0, 0, &g_fake_cmd, NULL);
        rp_view_pin_end();
        CHECK(vf != NULL);
        g_uaf_view = vf; g_uaf_view_freed = 0;
        struct rp_view_track t;
        rp_view_pin_begin(); rp_view_track_begin();
        CHECK(rp_view_by_id_decl(43, NVN_TEXTURE_TARGET_2D_ARRAY + 1, 0, 0, &g_fake_cmd, NULL) == vf);
        rp_res_tex_gone(970);
        nvn_be_alias_drop_pool(&p2);
        const int ok = rp_view_track_end(&t);
        rp_view_pin_end();
        CHECK(g_uaf_view_freed == 1);
        CHECK(!ok && !t.ok);
        rp_view_pin_begin(); CHECK(!rp_view_track_reuse(&t)); rp_view_pin_end();
        g_uaf_view = NULL;
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
    }
    // S3: 同笔中途 nvn_be_reg_samp 替换采样器（挂入 g_pinned_samps），不论 nvk_view_reuse=0 还是 1，rp_view_track_end 都必须拒记。
    {
        pass_fresh(); g_buf_cpu_auto = 1; g_dirty_now = 100; g_lser = g_lpub = 10; g_dirty_map = 1; g_block_unreliable = 0;
        g_base = (uint64_t)(uintptr_t)g_pmem; nvn_be_pool_add(g_pmem, sizeof g_pmem); mk_texs();
        tex_t a = mk_tex(971, 0x280000, NVN_FORMAT_RGBA8, 16, 16, 1, 0);
        samp_par sp = {0}; sp.ws = 1;
        nvn_be_reg_tex(44, &a, NULL); nvn_be_reg_samp(12, &sp);
        nvn_be_sub_begin();
        rp_view_pin_begin();
        nvn_gpu_samp s0 = rp_samp_for_tex(12, 44);
        rp_view_pin_end();
        CHECK(s0 != NULL);
        g_uaf_samp = s0; g_uaf_samp_freed = 0;
        struct rp_view_track t;
        rp_view_pin_begin(); rp_view_track_begin();
        CHECK(rp_samp_for_tex(12, 44) == s0);
        sp.ws = 2; nvn_be_reg_samp(12, &sp);
        const int ok = rp_view_track_end(&t);
        rp_view_pin_end();
        CHECK(g_uaf_samp_freed == 1);
        CHECK(!ok && !t.ok);
        rp_view_pin_begin(); CHECK(!rp_view_track_reuse(&t)); rp_view_pin_end();
        g_uaf_samp = NULL;
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
    }
    // S4: rp_sample_pin_begin 之后、rp_view_track_begin 之前登记变了（g_prebind 复用窗口空窗），
    //     rp_view_track_note 记下预绑定复用后，rp_view_track_end 必须拒记。
    {
        pass_fresh(); g_buf_cpu_auto = 1; g_dirty_now = 100; g_lser = g_lpub = 10; g_dirty_map = 1; g_block_unreliable = 0;
        g_base = (uint64_t)(uintptr_t)g_pmem; nvn_be_pool_add(g_pmem, sizeof g_pmem); mk_texs();
        tex_t a1 = mk_tex(972, 0x290000, NVN_FORMAT_RGBA8, 16, 16, 1, 0);
        tex_t a2 = mk_tex(973, 0x2a0000, NVN_FORMAT_RGBA8, 32, 32, 1, 0);
        nvn_be_reg_tex(45, &a1, NULL);
        nvn_be_sub_begin();
        struct rp_sample_stamp pst; struct rp_view_track t;
        rp_sample_pin_begin(&pst);
        nvn_be_reg_tex(45, &a2, NULL);
        rp_view_track_begin();
        rp_view_track_note(0);
        const int ok = rp_view_track_end(&t);
        rp_view_pin_end();
        CHECK(!ok && !t.ok);
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
    }
    // S5a/S5b/S5c: CPU 贴图脏页日志三个窗口：
    //   S5a: rp_view_track_reuse 调时同序号但 settled==0（半写）必须判不可沿用；
    //   S5b: begin→end 期间日志序号推进（分裂发布：dnow 未动）必须拒记；
    //   S5c: tl->vm 备忘在分裂发布窗口（lser 推进且页已脏、dnow 未动）必须未命中并上传。
    {
        pass_fresh(); memset(g_pg_gen, 0, sizeof g_pg_gen); g_pg_tracked = 1; g_buf_cpu_auto = 1; g_dirty_now = 100; g_lser = g_lpub = 100; g_dirty_map++; g_block_unreliable = 0;
        g_base = (uint64_t)(uintptr_t)g_pmem; nvn_be_pool_add(g_pmem, sizeof g_pmem); mk_texs();
        nvn_be_reg_tex(8, &TX[1], NULL);
        nvn_be_sub_begin();
        struct rp_view_track u; int cpu = 0;
        for (int k = 0; k < 2 && !cpu; k++) {
            rp_view_pin_begin(); rp_view_track_begin();
            (void)rp_view_by_id_decl(8, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL);
            cpu = rp_view_track_end(&u) && u.cpu;
            rp_view_pin_end();
        }
        CHECK(cpu && u.lser == 100);
        g_lpub = 99;
        rp_view_pin_begin(); CHECK(!rp_view_track_reuse(&u)); rp_view_pin_end();
        g_lpub = 100;
        rp_view_pin_begin(); CHECK(rp_view_track_reuse(&u)); rp_view_pin_end();
        struct rp_view_track u2;
        rp_view_pin_begin(); rp_view_track_begin();
        (void)rp_view_by_id_decl(8, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL);
        g_lser = 101; g_lpub = 101;
        CHECK(!rp_view_track_end(&u2) && !u2.ok);
        rp_view_pin_end();
        rp_view_pin_begin();
        (void)rp_view_by_id_decl(8, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL);
        rp_view_pin_end();
        const uint64_t up0 = rp_res_thread_uploads();
        tex_fill(1); g_lser = 102; g_lpub = 102; g_pg_gen[6] = g_dirty_now + 1;
        rp_view_pin_begin();
        (void)rp_view_by_id_decl(8, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL);
        rp_view_pin_end();
        CHECK(rp_res_thread_uploads() == up0 + 1);
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
    }
    // S6: 提前退出（rp_view_pin_end 时未调 rp_view_track_end）必须清理 tl->vt.on，后续误调 rp_view_track_end 必须返回 0。
    {
        pass_fresh(); g_buf_cpu_auto = 1; g_dirty_now = 100; g_lser = g_lpub = 10; g_dirty_map = 1; g_block_unreliable = 0;
        nvn_be_sub_begin();
        rp_view_pin_begin(); rp_view_track_begin();
        rp_view_pin_end();
        struct rp_view_track t;
        rp_view_pin_begin();
        CHECK(!rp_view_track_end(&t) && !t.ok);
        rp_view_pin_end();
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
    }
    // S7: 比对档（nvk_draw_same=2）判定 same_tex==1 之后、完整路径取视图之前并发游戏线程缺页写 CPU 贴图：
    //     这是判定后才到的写（同 SM_VB/SB/UB 的 g_sm_late），不能打假红。
    {
        pass_fresh(); memset(g_pg_gen, 0, sizeof g_pg_gen); g_pg_tracked = 1; g_buf_cpu_auto = 1; g_dirty_now = 100; g_lser = g_lpub = 12213; g_dirty_map++; g_block_unreliable = 0;
        g_base = (uint64_t)(uintptr_t)g_pmem; nvn_be_pool_add(g_pmem, sizeof g_pmem); progs(); mk_texs();
        rp_draw_same_force = 2; g_same_red1[0] = 0;
        nvn_be_sub_begin();
        stream s0 = {0};
        p_bind_program_id *id = put(&s0, OP_BIND_PROGRAM, sizeof *id); id->prog = &PA; id->serial = 31; id->stages = 0x07;
        put_set_rt(&s0, &RT[0], NULL); bind_all(&s0);
        q_draw(&s0); q_draw(&s0); end(&s0); nvn_be_exec(s0.b);
        uint64_t sm0[5], rd0[5], sm1[5], rd1[5], lt0[5], lt1[5];
        rp_same_stats(sm0, rd0); rp_same_late(lt0);
        const uint64_t up0 = rp_res_thread_uploads();
        g_mid_lser_after_sm_tex = sm0[3];
        g_mid_lser_hook = mid_late_fault_cb;
        stream s1 = {0}; q_draw(&s1); end(&s1); nvn_be_exec(s1.b);
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
        rp_same_stats(sm1, rd1); rp_same_late(lt1);
        CHECK(g_mid_lser_hook == NULL);
        CHECK(sm1[3] == sm0[3] + 1);
        CHECK(rp_res_thread_uploads() > up0);
        CHECK(lt1[3] == lt0[3] + 1);
        CHECK(rd1[3] == rd0[3] && !g_same_red1[0]);
        if (g_same_red1[0]) printf("  S7: %s\n", g_same_red1);
        rp_draw_same_force = -1;
    }
    // S7b: 无关页序号推进（12213→12214，不碰页 6）不得触发上传、不增加 late、不打红。
    {
        pass_fresh(); memset(g_pg_gen, 0, sizeof g_pg_gen); g_pg_tracked = 1; g_buf_cpu_auto = 1; g_dirty_now = 100; g_lser = g_lpub = 12213; g_dirty_map++; g_block_unreliable = 0;
        g_base = (uint64_t)(uintptr_t)g_pmem; nvn_be_pool_add(g_pmem, sizeof g_pmem); progs(); mk_texs();
        rp_draw_same_force = 2; g_same_red1[0] = 0;
        nvn_be_sub_begin();
        stream s0 = {0};
        p_bind_program_id *id = put(&s0, OP_BIND_PROGRAM, sizeof *id); id->prog = &PA; id->serial = 31; id->stages = 0x07;
        put_set_rt(&s0, &RT[0], NULL); bind_all(&s0);
        q_draw(&s0); q_draw(&s0); end(&s0); nvn_be_exec(s0.b);
        uint64_t sm0[5], rd0[5], sm1[5], rd1[5], lt0[5], lt1[5];
        rp_same_stats(sm0, rd0); rp_same_late(lt0);
        const uint64_t up0 = rp_res_thread_uploads();
        g_mid_lser_after_sm_tex = sm0[3];
        g_mid_lser_hook = mid_late_unrelated_cb;
        stream s1 = {0}; q_draw(&s1); end(&s1); nvn_be_exec(s1.b);
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
        rp_same_stats(sm1, rd1); rp_same_late(lt1);
        CHECK(g_mid_lser_hook == NULL);
        CHECK(sm1[3] == sm0[3] + 1);
        CHECK(rp_res_thread_uploads() == up0);
        CHECK(lt1[3] == lt0[3]);
        CHECK(rd1[3] == rd0[3] && !g_same_red1[0]);
        rp_draw_same_force = -1;
    }
    // S7g：同一次提交里连着两笔都在判定之后来写：第二笔的「判定时干净」只能由第一笔的重传证明（中间没有一次干净的日志核对）。两次都归入 late。
    {
        pass_fresh(); memset(g_pg_gen, 0, sizeof g_pg_gen); g_pg_tracked = 1; g_buf_cpu_auto = 1; g_dirty_now = 100; g_lser = g_lpub = 12213; g_dirty_map++; g_block_unreliable = 0;
        g_base = (uint64_t)(uintptr_t)g_pmem; nvn_be_pool_add(g_pmem, sizeof g_pmem); progs(); mk_texs();
        rp_draw_same_force = 2; g_same_red1[0] = 0;
        nvn_be_sub_begin();
        stream s0 = {0};
        p_bind_program_id *id = put(&s0, OP_BIND_PROGRAM, sizeof *id); id->prog = &PA; id->serial = 31; id->stages = 0x07;
        put_set_rt(&s0, &RT[0], NULL); bind_all(&s0);
        q_draw(&s0); q_draw(&s0); end(&s0); nvn_be_exec(s0.b);
        uint64_t sm0[5], rd0[5], sm1[5], rd1[5], lt0[5], lt1[5];
        rp_same_stats(sm0, rd0); rp_same_late(lt0);
        const uint64_t up0 = rp_res_thread_uploads();
        g_mid_lser_after_sm_tex = sm0[3];
        g_mid_lser_hook = mid_late_twice_cb;
        stream s1 = {0}; q_draw(&s1); q_draw(&s1); end(&s1); nvn_be_exec(s1.b);
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
        rp_same_stats(sm1, rd1); rp_same_late(lt1);
        CHECK(g_mid_lser_hook == NULL);
        CHECK(sm1[3] == sm0[3] + 2);
        CHECK(rp_res_thread_uploads() == up0 + 4);   // 页 6 上有 TX[0] / TX[1] 两张，每次写各重传一次
        CHECK(lt1[3] == lt0[3] + 2);
        CHECK(rd1[3] == rd0[3] && !g_same_red1[0]);
        rp_draw_same_force = -1;
    }
    // S7c / S7f：判定时干净且锁住、之后才来的写触发重传——重传后没能重新锁住（S7c）、读日志那一刻还有写没写完（S7f）都归入 late，不报红。
    // S7d/S7e: 只要包含「日志回退 / 混合晚到+回退」，即便全局序号推进也不得归入 late，必须报红。
    for (int kind = 0; kind < 4; kind++) {
        pass_fresh(); memset(g_pg_gen, 0, sizeof g_pg_gen); memset(g_pm_unarmed, 0, sizeof g_pm_unarmed);
        g_pg_tracked = 1; g_buf_cpu_auto = 1; g_dirty_now = 100; g_lser = g_lpub = 12213; g_dirty_map++; g_block_unreliable = 0;
        g_base = (uint64_t)(uintptr_t)g_pmem; nvn_be_pool_add(g_pmem, sizeof g_pmem); progs(); mk_texs();
        static uint8_t s7_blk[BLOCK_TEST_PAGES * PG];
        pool_t pblk = g_tpp;
        tex_t tmix = TX[1];
        if (kind == 2) {
            nvn_be_tex_cpu_written(&TX[0]); nvn_be_tex_init(&TX[0]); nvn_be_reg_tex(7, &TX[0], NULL);
            memset(s7_blk, 0x33, sizeof s7_blk);
            g_block_mem = s7_blk; g_log_fake_on = 1; g_log_fake_bad = 0; g_log_head = 0; g_log_ident++;
            pblk.mem = s7_blk; pblk.size = sizeof s7_blk;
            tmix = mk_tex(499, 0x300000, NVN_FORMAT_RGBA8, 8, 8, 1, 0);
            tmix.pool = &pblk; tmix.off = 0; tmix.mem = s7_blk;
            nvn_be_tex_cpu_written(&tmix); nvn_be_tex_init(&tmix); nvn_be_reg_tex(8, &tmix, NULL);
        }
        rp_draw_same_force = 2; g_same_red1[0] = 0;
        nvn_be_sub_begin();
        stream s0 = {0};
        p_bind_program_id *id = put(&s0, OP_BIND_PROGRAM, sizeof *id); id->prog = &PA; id->serial = 31; id->stages = 0x07;
        put_set_rt(&s0, &RT[0], NULL); bind_all(&s0);
        q_draw(&s0); q_draw(&s0); end(&s0); nvn_be_exec(s0.b);
        uint64_t sm0[5], rd0[5], sm1[5], rd1[5], lt0[5], lt1[5];
        rp_same_stats(sm0, rd0); rp_same_late(lt0);
        const uint64_t up0 = rp_res_thread_uploads();
        g_mid_lser_after_sm_tex = sm0[3];
        g_mid_lser_hook = kind == 0 ? mid_late_unarmed_cb : kind == 1 ? mid_late_fallback_cb : kind == 2 ? mid_late_mixed_cb : mid_late_unsettled_cb;
        stream s1 = {0}; q_draw(&s1); end(&s1); nvn_be_exec(s1.b);
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
        rp_same_stats(sm1, rd1); rp_same_late(lt1);
        CHECK(g_mid_lser_hook == NULL);
        CHECK(sm1[3] == sm0[3] + 1);
        CHECK(kind == 2 ? rp_res_thread_uploads() == up0 + 2 : rp_res_thread_uploads() > up0);
        const int late = kind == 0 || kind == 3;
        CHECK(lt1[3] == lt0[3] + late);
        CHECK(rd1[3] == rd0[3] + !late);
        if (kind == 0) {   // 没锁住之后不再走短路：那时的写可能进不了日志，拿不出「判定时干净」的证据
            uint64_t sm2[5], rd2[5], lt2[5];
            nvn_be_sub_begin(); stream s2 = {0}; q_draw(&s2); end(&s2); nvn_be_exec(s2.b); nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
            rp_same_stats(sm2, rd2); rp_same_late(lt2);
            CHECK(sm2[3] == sm1[3] && lt2[3] == lt1[3] && rd2[3] == rd1[3]);
        }
        g_lpub = g_lser;
        g_log_fake_on = 0; g_log_fake_bad = 0; g_block_mem = NULL; memset(g_pm_unarmed, 0, sizeof g_pm_unarmed);
        rp_draw_same_force = -1;
    }
    // S8a/S8b/S8c: CPU 贴图 g_prebind（仅换 UBO 走预绑定槽复用）必须与完整路径一致遵守分裂发布与未发布日志判据
    {
        void rp_view_memo_stats(uint64_t *, uint64_t *);
        const int saved_split = g_ubo_split_flag;
        uint64_t up_delta[2] = {0, 0};
        for (int sp = 0; sp <= 1; sp++) {
            g_ubo_split_flag = sp;
            pass_fresh(); memset(g_pg_gen, 0, sizeof g_pg_gen); g_pg_tracked = 1; g_buf_cpu_auto = 1;
            g_dirty_now = 100; g_lser = g_lpub = 200; g_dirty_map++; g_block_unreliable = 0;
            g_base = (uint64_t)(uintptr_t)g_pmem; nvn_be_pool_add(g_pmem, sizeof g_pmem); progs(); mk_texs();
            rp_draw_same_force = 0;
            nvn_be_sub_begin();
            stream a = {0};
            p_bind_program_id *id = put(&a, OP_BIND_PROGRAM, sizeof *id); id->prog = &PA; id->serial = 31; id->stages = 0x07;
            put_set_rt(&a, &RT[0], NULL); bind_all(&a);
            q_draw(&a);
            p_bind_buf *ub = put(&a, OP_BIND_UBO, sizeof *ub); ub->stage = 1; ub->index = 1; ub->addr = g_base + 2 * PG; ub->size = 256;
            q_draw(&a);
            end(&a); nvn_be_exec(a.b);
            const uint64_t up0 = rp_res_thread_uploads();
            tex_fill(1); g_lser = 201; g_lpub = 201; g_pg_gen[6] = g_dirty_now + 1;
            stream b = {0};
            ub = put(&b, OP_BIND_UBO, sizeof *ub); ub->stage = 1; ub->index = 1; ub->addr = g_base + 3 * PG; ub->size = 256;
            q_draw(&b); end(&b); nvn_be_exec(b.b);
            up_delta[sp] = rp_res_thread_uploads() - up0;
            nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
        }
        CHECK(up_delta[0] > 0);
        CHECK(up_delta[1] == up_delta[0]);
        g_ubo_split_flag = 1;
        pass_fresh(); memset(g_pg_gen, 0, sizeof g_pg_gen); g_pg_tracked = 1; g_buf_cpu_auto = 1;
        g_dirty_now = 100; g_lser = g_lpub = 210; g_dirty_map++; g_block_unreliable = 0;
        g_base = (uint64_t)(uintptr_t)g_pmem; nvn_be_pool_add(g_pmem, sizeof g_pmem); progs(); mk_texs();
        rp_draw_same_force = 0;
        nvn_be_sub_begin();
        stream a = {0};
        p_bind_program_id *id = put(&a, OP_BIND_PROGRAM, sizeof *id); id->prog = &PA; id->serial = 31; id->stages = 0x07;
        put_set_rt(&a, &RT[0], NULL); bind_all(&a);
        q_draw(&a);
        p_bind_buf *ub = put(&a, OP_BIND_UBO, sizeof *ub); ub->stage = 1; ub->index = 1; ub->addr = g_base + 2 * PG; ub->size = 256;
        q_draw(&a); end(&a); nvn_be_exec(a.b);
        uint64_t h0, m0, h1, m1;
        rp_view_memo_stats(&h0, &m0);
        g_lpub = 209;
        stream b = {0};
        ub = put(&b, OP_BIND_UBO, sizeof *ub); ub->stage = 1; ub->index = 1; ub->addr = g_base + 3 * PG; ub->size = 256;
        q_draw(&b); end(&b); nvn_be_exec(b.b);
        rp_view_memo_stats(&h1, &m1);
        CHECK(h1 + m1 > h0 + m0);
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
        pass_fresh(); memset(g_pg_gen, 0, sizeof g_pg_gen); g_pg_tracked = 1; g_buf_cpu_auto = 1;
        g_dirty_now = 100; g_lser = 220; g_lpub = 219; g_dirty_map++; g_block_unreliable = 0;
        g_base = (uint64_t)(uintptr_t)g_pmem; nvn_be_pool_add(g_pmem, sizeof g_pmem); progs(); mk_texs();
        nvn_be_sub_begin();
        rp_view_pin_begin();
        nvn_gpu_view pv = rp_view_by_id_decl(8, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL);
        nvn_gpu_samp psamp = rp_samp_by_id(4);
        rp_view_pin_end();
        CHECK(pv && psamp);
        g_lpub = 220;
        struct rp_sample_stamp pst;
        struct rp_sample_slot pslot = {.view = pv, .sampler = psamp, .tex_id = 8, .samp_id = 4};
        struct rp_sample_slot *pps = &pslot;
        rp_sample_pin_begin(&pst);
        CHECK(rp_sample_pin_end(&pst, &pps, 1) == 1);
        CHECK(pslot.serial == 0);
        rp_view_pin_begin();
        CHECK(rp_view_by_id_decl(8, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL) == pv);
        rp_view_pin_end();
        rp_sample_pin_begin(&pst);
        CHECK(rp_sample_pin_end(&pst, &pps, 1) == 1);
        CHECK(pslot.serial != 0);
        g_lser = g_lpub = 221;
        pslot.serial = 0;
        rp_sample_pin_begin(&pst);
        CHECK(rp_sample_pin_end(&pst, &pps, 1) == 1);
        CHECK(pslot.serial == 0);
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
        g_ubo_split_flag = saved_split;
        rp_draw_same_force = -1;
    }
    // S9: rp_sample_pin_begin 之后、rp_view_track_begin 之前并发写了 CPU 贴图（lser/dnow 推进，view 代号未动），
    //     若本笔通过 prebind 复用该 CPU 贴图，rp_view_track_end 绝不能用更新后的 lser/dnow 给旧预绑定贴图盖章。
    {
        pass_fresh(); memset(g_pg_gen, 0, sizeof g_pg_gen); g_pg_tracked = 1; g_buf_cpu_auto = 1;
        g_dirty_now = 100; g_lser = g_lpub = 300; g_dirty_map++; g_block_unreliable = 0;
        nvn_be_sub_begin();
        struct rp_sample_stamp pst; struct rp_view_track t;
        rp_sample_pin_begin(&pst);
        g_lser = g_lpub = 301;
        g_dirty_now = 101;
        rp_view_track_begin();
        rp_view_track_note(1);
        const int ok = rp_view_track_end(&t);
        rp_view_pin_end();
        CHECK(!ok && !t.ok);
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
    }
    // S10 / S10b / S10c: gland_wake 异步 GPU 落回写入与缓存 CPU 贴图重叠的游戏内存（不推 dnow/lser，模拟页已 PG_NONE / 位图全零 / 仅无关页置位）：
    //      1) SM_TEX（rp_view_track_reuse）与 tl->vm（nvk_view_reuse=0 与 1）与 tex_resolve_locked 纪元快路都必须失效；
    //      2) 打开脏页位图（g_wp_on=1）且位图全零（S10b）或仅无关页置位（S10c）时，gland_wake 清 uploaded=0 必须强制整张重传，
    //         实核后端 nvn_gpu_tex_upload 调用次数、完整区间（0,0 64x64）与上传的实际落回字节！
    for (int wp_case = 0; wp_case < 3; wp_case++) {
        const int cpu_auto = g_buf_cpu_auto, tb = g_tb_fill, rb2 = g_caps_readback[2];
        const size_t saved_span_len = g_span_len;
        pass_fresh(); memset(g_pg_gen, 0, sizeof g_pg_gen); memset(g_wp_dirty, 0, sizeof g_wp_dirty);
        g_pg_tracked = 1; g_buf_cpu_auto = 1; g_tb_fill = 1;
        g_flag_gland = 1; g_flag_gland_eager = 1; g_caps_readback[2] = NVN_FORMAT_RG8;
        g_dirty_now = 100; g_lser = g_lpub = 400 + (uint64_t)wp_case * 10; g_dirty_map++; g_block_unreliable = 0;
        nvn_be_set_frame(3000 + wp_case);
        _Alignas(16384) static uint8_t gl_mem[8 * PG];
        memset(gl_mem, 0x11 + wp_case, sizeof gl_mem);
        g_block_mem = gl_mem; g_span_len = sizeof gl_mem; memset(g_block_gen, 0, sizeof g_block_gen);
        g_wp_on = (wp_case > 0);
        pool_t pgl = g_tp; pgl.mem = gl_mem; pgl.size = sizeof gl_mem;
        // w 占页 0..1（0..8191），r 占页 1..2（4096..12287）：页 1 重叠落回、页 2 无关
        tex_t w = mk_tex(9801 + (uint64_t)wp_case * 2, 0, NVN_FORMAT_RG8, 64, 64, 1, 0);
        tex_t r = mk_tex(9802 + (uint64_t)wp_case * 2, PG, NVN_FORMAT_RG8, 64, 64, 1, 0);
        w.pool = &pgl; w.mem = gl_mem;
        r.pool = &pgl; r.mem = gl_mem + PG;
        nvn_be_reg_tex(50, &r, NULL);
        nvn_be_sub_begin();
        nvn_be_tex_cpu_written(&w); CHECK(rp_tex_resolve(&w, &g_fake_cmd) != NULL);
        nvn_be_tex_cpu_written(&r);
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
        nvn_be_sub_begin();
        struct rp_view_track u; int cpu = 0;
        for (int k = 0; k < 2 && !cpu; k++) {
            rp_view_pin_begin(); rp_view_track_begin();
            CHECK(rp_view_by_id_decl(50, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL) != NULL);
            cpu = rp_view_track_end(&u) && u.cpu;
            rp_view_pin_end();
        }
        CHECK(cpu && u.ok);
        rp_view_pin_begin(); CHECK(rp_view_track_reuse(&u)); rp_view_pin_end();
        const uint64_t up0 = rp_res_thread_uploads();
        const uint64_t dnow_before = g_dirty_now, lser_before = g_lser;
        // GPU 写 w 后提交落地：gland_ready -> gland_commit_locked -> gland_wake 覆写 gl_mem[0..8191]，但 dnow/lser 保持不动
        rp_tex_mark_gpu_written(&w);
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
        CHECK(g_dirty_now == dnow_before && g_lser == lser_before);
        CHECK(gl_mem[PG] != (uint8_t)(0x11 + wp_case));   // 确认落回确实改写了 r 所在的页 1 内存
        // wp_case==1: 全零脏页位图；wp_case==2: 仅无关页 2 置位、落回页 1 位仍为 0
        memset(g_wp_dirty, 0, sizeof g_wp_dirty);
        if (wp_case == 2) g_wp_dirty[2] = 1;
        const uint64_t tu0 = g_tex_up_calls;
        g_tex_up_last_w = g_tex_up_last_h = g_tex_up_last_x = g_tex_up_last_y = -1;
        g_tex_up_last_ib = 0; g_tex_up_last_b0 = 0; memset(g_tex_up_last_sample, 0, sizeof g_tex_up_last_sample);
        nvn_be_sub_begin();
        rp_view_pin_begin(); CHECK(!rp_view_track_reuse(&u)); rp_view_pin_end();
        rp_view_pin_begin();
        CHECK(rp_view_by_id_decl(50, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL) != NULL);
        rp_view_pin_end();
        CHECK(rp_res_thread_uploads() == up0 + 1);
        CHECK(g_tex_up_calls == tu0 + 1);
        CHECK(g_tex_up_last_x == 0 && g_tex_up_last_y == 0 && g_tex_up_last_w == 64 && g_tex_up_last_h == 64 && g_tex_up_last_ib == 64 * 64 * 2);
        CHECK(g_tex_up_last_b0 == gl_mem[PG] && memcmp(g_tex_up_last_sample, gl_mem + PG, 16) == 0);
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
        g_wp_on = 0; g_flag_gland = 0; g_flag_gland_eager = 0; g_buf_cpu_auto = cpu_auto; g_tb_fill = tb; g_caps_readback[2] = rb2;
        g_block_mem = NULL; g_span_len = saved_span_len; nvn_be_set_frame(0);
    }
    // S11: 取证 L929+L930（BC1 冷建 check_lser + 分裂发布窗口 + bc1_snapshot 换存储导致 VkImageView 切换 + rp_res_xfer_aborted）：
    //      1) bc1_cold_init 必须记下 check_lser / check_lser_ok，分裂发布推进 lser（dnow 未动）时必须重传；
    //      2) 端到端 nvk_draw_same=2（比对档）在分裂发布窗口 + bc1_snapshot 换存储下，SM_TEX 与 tl->vm 与 prebind 必须 0 红且切到新视图；
    //      3) rp_res_xfer_aborted 必须让 SM_TEX（rp_view_track_reuse）失效并触发重传。
    {
        const uint32_t saved_caps = g_caps_extra;
        g_flag_tex_bytes_off = 1;
        pass_fresh(); memset(g_pg_gen, 0, sizeof g_pg_gen); g_pg_tracked = 1; g_buf_cpu_auto = 1;
        g_dirty_now = 100; g_lser = g_lpub = 500; g_dirty_map++; g_block_unreliable = 0;
        g_caps_extra = NVN_GPU_CAP_BC1_SNAPSHOT | NVN_GPU_CAP_TEX_ASTC;
        g_bc1_snap_on = 1; g_bc1_snap_replace = 1; g_bc1_snap_calls = 0; g_bc1_cold_calls = 0;
        g_base = (uint64_t)(uintptr_t)g_pmem; nvn_be_pool_add(g_pmem, sizeof g_pmem); progs(); mk_texs();
        tex_t bc = mk_tex(9810, 6 * PG, NVN_FORMAT_RGBA_DXT1, 16, 16, 1, 0);
        bc.pool = &g_tpp; bc.off = 6 * PG; bc.mem = g_pmem + 6 * PG;
        memset(bc.mem, 0x55, 256);
        nvn_be_tex_cpu_written(&bc); nvn_be_tex_init(&bc); nvn_be_reg_tex(8, &bc, NULL);
        rp_draw_same_force = 2; g_same_red1[0] = 0;
        uint64_t sm0[5], rd0[5]; rp_same_stats(sm0, rd0);
        nvn_be_sub_begin();
        stream s0 = {0};
        p_bind_program_id *id = put(&s0, OP_BIND_PROGRAM, sizeof *id); id->prog = &PA; id->serial = 31; id->stages = 0x07;
        put_set_rt(&s0, &RT[0], NULL); bind_all(&s0);
        q_draw(&s0);   // 第 1 笔：bc1_cold_init 创建并上传，记录 check_lser=500
        q_draw(&s0);   // 第 2 笔：建 SM_TEX + tl->vm + prebind 缓存
        end(&s0); nvn_be_exec(s0.b);
        CHECK(g_bc1_cold_calls >= 1);
        nvn_gpu_view v_before = g_fb[1][1].u.ts.view;
        CHECK(v_before != NULL);
        const int rid_before = v_before->rid;
        const uint64_t up0 = rp_res_thread_uploads();
        // 分裂发布：仅推 lser 500->501 与页 6 代号，不动 dnow，模拟 L929+L930（reupload 时 bc1_snapshot 换存储换新 VkImageView）
        memset(bc.mem, 0x66, 256);
        g_lser = g_lpub = 501; g_pg_gen[6] = g_dirty_now + 1;
        stream s1 = {0};
        p_bind_buf *ub = put(&s1, OP_BIND_UBO, sizeof *ub); ub->stage = 1; ub->index = 1; ub->addr = g_base + 2 * PG; ub->size = 256;
        q_draw(&s1); q_draw(&s1); end(&s1); nvn_be_exec(s1.b);
        uint64_t sm1[5], rd1[5]; rp_same_stats(sm1, rd1);
        CHECK(rp_res_thread_uploads() > up0);
        CHECK(g_bc1_snap_calls >= 1);
        CHECK(g_fb[1][1].u.ts.view && g_fb[1][1].u.ts.view->rid != rid_before);
        CHECK(rd1[3] == rd0[3] && !g_same_red1[0]);
        if (g_same_red1[0]) printf("  S11: %s\n", g_same_red1);
        // S11b: rp_res_xfer_aborted 必须通过 sample_content / g_memo_gen 让 SM_TEX 失效
        struct rp_view_track ut; int ok_bc = 0;
        for (int k = 0; k < 2 && !ok_bc; k++) {
            rp_view_pin_begin(); rp_view_track_begin();
            CHECK(rp_view_by_id_decl(8, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL) != NULL);
            ok_bc = rp_view_track_end(&ut) && ut.ok;
            rp_view_pin_end();
        }
        CHECK(ok_bc);
        rp_view_pin_begin(); CHECK(rp_view_track_reuse(&ut)); rp_view_pin_end();
        const uint64_t cur_sub = rp_sub_serial();
        rp_res_xfer_aborted(cur_sub);
        rp_view_pin_begin(); CHECK(!rp_view_track_reuse(&ut)); rp_view_pin_end();
        // S11c: bc1_cold_init 在日志未发布窗内建图不得置 check_lser_ok（prebind 必须拒认证），在已发布窗内建图应记下 check_lser 并可认证
        tex_t bc_un = mk_tex(9811, 6 * PG + 512, NVN_FORMAT_RGBA_DXT1, 16, 16, 1, 0);
        bc_un.pool = &g_tpp; bc_un.off = 6 * PG + 512; bc_un.mem = g_pmem + 6 * PG + 512;
        memset(bc_un.mem, 0x77, 256);
        nvn_be_tex_cpu_written(&bc_un); nvn_be_tex_init(&bc_un); nvn_be_reg_tex(52, &bc_un, NULL);
        g_lser = 510; g_lpub = 509;
        rp_view_pin_begin();
        nvn_gpu_view bv_un = rp_view_by_id_decl(52, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL);
        nvn_gpu_samp bs_un = rp_samp_by_id(4);
        rp_view_pin_end();
        CHECK(bv_un && bs_un);
        g_lpub = 510;
        {
            struct rp_sample_stamp pst;
            struct rp_sample_slot bslot = {.view = bv_un, .sampler = bs_un, .tex_id = 52, .samp_id = 4};
            struct rp_sample_slot *bps = &bslot;
            rp_sample_pin_begin(&pst);
            CHECK(rp_sample_pin_end(&pst, &bps, 1) == 1);
            CHECK(bslot.serial == 0);   // 未发布窗内 bc1_cold_init 必须拒认证
        }
        tex_t bc_ok = mk_tex(9812, 6 * PG + 1024, NVN_FORMAT_RGBA_DXT1, 16, 16, 1, 0);
        bc_ok.pool = &g_tpp; bc_ok.off = 6 * PG + 1024; bc_ok.mem = g_pmem + 6 * PG + 1024;
        memset(bc_ok.mem, 0x88, 256);
        nvn_be_tex_cpu_written(&bc_ok); nvn_be_tex_init(&bc_ok); nvn_be_reg_tex(53, &bc_ok, NULL);
        g_lser = g_lpub = 520;
        rp_view_pin_begin();
        nvn_gpu_view bv_ok = rp_view_by_id_decl(53, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL);
        nvn_gpu_samp bs_ok = rp_samp_by_id(4);
        rp_view_pin_end();
        CHECK(bv_ok && bs_ok);
        {
            struct rp_sample_stamp pst;
            struct rp_sample_slot bslot = {.view = bv_ok, .sampler = bs_ok, .tex_id = 53, .samp_id = 4};
            struct rp_sample_slot *bps = &bslot;
            rp_sample_pin_begin(&pst);
            CHECK(rp_sample_pin_end(&pst, &bps, 1) == 1);
            CHECK(bslot.serial != 0);   // 已发布窗内 bc1_cold_init 正确记下 check_lser 与 check_lser_ok
        }
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
        g_bc1_snap_on = 0; g_bc1_snap_replace = 0; g_caps_extra = saved_caps; g_flag_tex_bytes_off = 0;
        rp_draw_same_force = -1;
    }
    // S12: 块线性 CPU 贴图 x->unarmed==1（+8 加保护没落地）后，下次重传不能走 upload_bl_dirty（脏页位图会漏掉一直可写的页），
    //      必须退回 upload_all 整张上传新字节。
    {
        const size_t saved_span_len = g_span_len;
        pass_fresh(); memset(g_pg_gen, 0, sizeof g_pg_gen); memset(g_wp_dirty, 0, sizeof g_wp_dirty);
        memset(g_log_unarmed, 0, sizeof g_log_unarmed);
        _Alignas(16384) static uint8_t bl_mem[4 * PG];
        memset(bl_mem, 0x22, sizeof bl_mem);
        g_block_mem = bl_mem; g_span_len = sizeof bl_mem; memset(g_block_gen, 0, sizeof g_block_gen);
        g_pg_tracked = 1; g_buf_cpu_auto = 1; g_wp_on = 1;
        g_log_fake_on = 1; g_log_fake_bad = 0; g_log_head = 0; g_log_ident++;
        g_dirty_now = 100; g_lser = g_lpub = 600; g_dirty_map++; g_block_unreliable = 0;
        pool_t pbl = g_tp; pbl.mem = bl_mem; pbl.size = sizeof bl_mem;
        tex_t bl = mk_tex(9820, 0, NVN_FORMAT_RGBA8, 32, 32, 1, 0);
        bl.pool = &pbl; bl.mem = bl_mem;
        nvn_be_tex_cpu_written(&bl); nvn_be_tex_init(&bl); nvn_be_reg_tex(51, &bl, NULL);
        nvn_be_sub_begin();
        // 首次上传并故意让页 0 加保护没落地（x->unarmed = 1）
        g_log_unarmed[0] = 1;
        rp_view_pin_begin();
        CHECK(rp_view_by_id_decl(51, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL) != NULL);
        rp_view_pin_end();
        g_log_unarmed[0] = 0;
        // 模拟向一直可写的页 0 写入新字节：不触发缺页，脏页位图 g_wp_dirty[0] 仍为 0！
        memset(bl_mem, 0x7A, bl.L.size);
        g_wp_dirty[0] = 0;
        const uint64_t tu0 = g_tex_up_calls;
        g_tex_up_last_b0 = 0;
        rp_view_pin_begin();
        CHECK(rp_view_by_id_decl(51, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL) != NULL);
        rp_view_pin_end();
        // upload_bl_dirty 若未检查 x->unarmed，会因 g_wp_dirty==0 零上传（g_tex_up_calls == tu0）；退回 upload_all 则必真实上传新字节 0x7A
        CHECK(g_tex_up_calls > tu0 && g_tex_up_last_b0 == 0x7A);
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
        g_wp_on = 0; g_log_fake_on = 0; g_block_mem = NULL; g_span_len = saved_span_len;
    }
    // S13a / S13b: 确定性交错用例（nvk_view_reuse=1）——消除 mark_cpu 与 gland_wake 全局戳与逐项失效的分裂发布：
    //      在 mark_cpu / gland_wake 逐项失效之前，无锁回放线程执行 rp_view_pin_begin + rp_view_track_begin + 窄 VM 命中旧项（vr_fresh 仅看 rev_* 不拿 g_rmu），
    //      随后写方完成逐项失效与收尾全局戳发布；rp_view_track_end 必须拒记（!ok），下一笔必须重传最新像素（而非经 SM_TEX 复用旧项）。
    if (getenv("T_VIEW_REUSE") && atoi(getenv("T_VIEW_REUSE")) == 1) {
        // S13a: mark_cpu 交错
        pass_fresh(); memset(g_pg_gen, 0, sizeof g_pg_gen); g_pg_tracked = 1; g_buf_cpu_auto = 1;
        g_dirty_now = 100; g_lser = g_lpub = 700; g_dirty_map++; g_block_unreliable = 0;
        _Alignas(16384) static uint8_t mc_mem[4 * PG];
        memset(mc_mem, 0x31, sizeof mc_mem);
        pool_t pmc = g_tp; pmc.mem = mc_mem; pmc.size = sizeof mc_mem;
        tex_t mt = mk_tex(9830, 0, NVN_FORMAT_RGBA8, 16, 16, 1, 0);
        mt.pool = &pmc; mt.mem = mc_mem;
        nvn_be_tex_init(&mt); nvn_be_reg_tex(54, &mt, NULL);
        nvn_be_sub_begin();
        // 先建存储并标记 GPU 写，再让 tl->vm 记住 e->cpu == 0 的窄 VM 项（nvk_view_reuse=1 下命中不看 lser/dnow、不拿 g_rmu）
        CHECK(rp_tex_resolve(&mt, &g_fake_cmd) != NULL);
        rp_tex_mark_gpu_written(&mt);
        struct rp_view_track t0;
        for (int k = 0; k < 3; k++) {
            rp_view_pin_begin(); rp_view_track_begin();
            CHECK(rp_view_by_id_decl(54, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL) != NULL);
            if (k >= 1) CHECK(rp_view_track_end(&t0) && t0.ok && !t0.cpu);
            else (void)rp_view_track_end(&t0);
            rp_view_pin_end();
        }
        // CPU 写入新字节 0xAB，并在 mark_cpu 逐项失效前插入无锁 pin+track_begin+窄 VM 命中
        memset(mc_mem, 0xAB, mt.L.size);
        g_pub_mid_tid = 54; g_pub_mid_hits = 0; g_pub_mid_view = NULL; g_pub_mid_arm = 1;
        rp_res_set_content_pub_mid_hook(content_pub_mid_cb);
        nvn_be_tex_cpu_written(&mt);
        rp_res_set_content_pub_mid_hook(NULL);
        CHECK(g_pub_mid_hits == 1 && g_pub_mid_view != NULL);
        struct rp_view_track tmid;
        const int ok_mid = rp_view_track_end(&tmid);
        rp_view_pin_end();
        CHECK(!ok_mid && !tmid.ok);
        // 下一笔不得复用旧项，必须上传最新 CPU 像素 0xAB
        const uint64_t tu0 = g_tex_up_calls;
        g_tex_up_last_b0 = 0;
        rp_view_pin_begin();
        CHECK(rp_view_by_id_decl(54, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL) != NULL);
        rp_view_pin_end();
        CHECK(g_tex_up_calls == tu0 + 1 && g_tex_up_last_b0 == 0xAB);
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
    }
    if (getenv("T_VIEW_REUSE") && atoi(getenv("T_VIEW_REUSE")) == 1) {
        // S13b: gland_wake 交错（dnow/lser 不动，Sub 1 异步落回发生在 Sub 2 录制窗口期间，r 已在 Sub 2 进窄 VM）
        const int cpu_auto = g_buf_cpu_auto, tb = g_tb_fill, rb2 = g_caps_readback[2];
        const size_t saved_span_len = g_span_len;
        pass_fresh(); memset(g_pg_gen, 0, sizeof g_pg_gen); g_pg_tracked = 1; g_buf_cpu_auto = 1; g_tb_fill = 1;
        g_flag_gland = 1; g_flag_gland_eager = 1; g_caps_readback[2] = NVN_FORMAT_RG8;
        g_dirty_now = 100; g_lser = g_lpub = 720; g_dirty_map++; g_block_unreliable = 0;
        nvn_be_set_frame(3100);
        _Alignas(16384) static uint8_t gw_mem[8 * PG];
        memset(gw_mem, 0x44, sizeof gw_mem);
        g_block_mem = gw_mem; g_span_len = sizeof gw_mem; memset(g_block_gen, 0, sizeof g_block_gen);
        pool_t pgw = g_tp; pgw.mem = gw_mem; pgw.size = sizeof gw_mem;
        tex_t w = mk_tex(9835, 0, NVN_FORMAT_RG8, 64, 64, 1, 0);
        tex_t r = mk_tex(9836, PG, NVN_FORMAT_RG8, 64, 64, 1, 0);
        w.pool = &pgw; w.mem = gw_mem; r.pool = &pgw; r.mem = gw_mem + PG;
        nvn_be_reg_tex(55, &r, NULL);
        // Sub 0：先上传 r（uploaded=1、干净）并完成，避免后续在 w 仍在途时触发首用推迟
        nvn_be_sub_begin();
        nvn_be_tex_cpu_written(&w); CHECK(rp_tex_resolve(&w, &g_fake_cmd) != NULL);
        nvn_be_tex_cpu_written(&r);
        rp_view_pin_begin();
        CHECK(rp_view_by_id_decl(55, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL) != NULL);
        rp_view_pin_end();
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
        // Sub 1：GPU 写 w 并提交，暂不完成（w 留在 GL_STAGING）
        nvn_be_sub_begin();
        rp_tex_mark_gpu_written(&w);
        nvn_be_sub_commit();
        // Sub 2：把已上传干净的 r 缓存进窄 VM（e->seg == Sub 2 的段号、e->nar == 1）
        nvn_be_sub_begin();
        struct rp_view_track u0; int cpu = 0;
        for (int k = 0; k < 3 && !cpu; k++) {
            rp_view_pin_begin(); rp_view_track_begin();
            CHECK(rp_view_by_id_decl(55, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL) != NULL);
            cpu = rp_view_track_end(&u0) && u0.cpu;
            rp_view_pin_end();
        }
        CHECK(cpu && u0.ok);
        // 此时完成 Sub 1：gland_ready -> gland_wake 期间，同段的无锁回放命中窄 VM
        g_pub_mid_tid = 55; g_pub_mid_hits = 0; g_pub_mid_view = NULL; g_pub_mid_arm = 1;
        rp_res_set_content_pub_mid_hook(content_pub_mid_cb);
        fake_complete(NVN_GPU_DONE_OK);
        rp_res_set_content_pub_mid_hook(NULL);
        CHECK(g_pub_mid_hits == 1 && g_pub_mid_view != NULL);
        struct rp_view_track umid;
        const int ok_mid = rp_view_track_end(&umid);
        rp_view_pin_end();
        CHECK(!ok_mid && !umid.ok);
        const uint64_t tu0 = g_tex_up_calls;
        g_tex_up_last_b0 = 0;
        rp_view_pin_begin();
        CHECK(rp_view_by_id_decl(55, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL) != NULL);
        rp_view_pin_end();
        CHECK(g_tex_up_calls == tu0 + 1 && g_tex_up_last_b0 == gw_mem[PG] && gw_mem[PG] != 0x44);
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
        g_flag_gland = 0; g_flag_gland_eager = 0; g_buf_cpu_auto = cpu_auto; g_tb_fill = tb; g_caps_readback[2] = rb2;
        g_block_mem = NULL; g_span_len = saved_span_len; nvn_be_set_frame(0);
    }
}

static int unit(void) {   // 取视图跟踪：不归备忘管的不沿用；沿用要把表里的视图标成本轮已交出
    g_flag_vf_sets = 128;   // 下面插 6000 个视图要把沿用的那组挤满：按旧容量 128 组 x 8 格（1024 组时那组平均只进 6 个，不标交出也挤不掉）
    pass_fresh(); g_buf_cpu_auto = 1; g_dirty_now = 100; mk_texs(); nvn_be_pool_add(g_pmem, sizeof g_pmem);
    tex_t a = mk_tex(901, 0x180000, NVN_FORMAT_RGBA8, 64, 64, 1, 0); nvn_be_reg_tex(40, &a, NULL); nvn_be_sub_begin();
    struct rp_view_track t; rp_view_pin_begin(); rp_view_track_begin(); (void)rp_view_by_id_decl(40, 0, 0, 0, &g_fake_cmd, NULL);
    const int first = rp_view_track_end(&t); rp_view_pin_end();
    rp_view_pin_begin(); rp_view_track_begin(); (void)rp_view_by_id_decl(8, NVN_TEXTURE_TARGET_2D + 1, 0, 1, &g_fake_cmd, NULL); CHECK(!rp_view_track_end(&t) && !t.ok); rp_view_pin_end();   // 数组元素不归备忘管
    rp_view_pin_begin(); rp_view_track_begin(); nvn_gpu_view v = rp_view_by_id_decl(40, NVN_TEXTURE_TARGET_2D_ARRAY + 1, 0, 0, &g_fake_cmd, NULL); const int ok = rp_view_track_end(&t); rp_view_pin_end();
    CHECK(v && ok && t.n >= 1); (void)first;   // 声明成阵列的二维图：桥接视图在按存储取视图的表里
    rp_view_pin_begin(); CHECK(rp_view_track_reuse(&t)); g_freed_view = v; g_freed_hit = 0;
    for (int i = 0; i < 6000; i++) { view_t vv; memset(&vv, 0, sizeof vv); vv.set_levels = 1; vv.base_level = (uint8_t)(i & 255); vv.nlevels = 1; vv.set_layers = 1; vv.min_layer = (uint16_t)(i >> 8); vv.nlayers = 1; (void)rp_view_for(&a, &vv, &g_fake_cmd); }
    CHECK(!g_freed_hit); g_freed_view = NULL; rp_view_pin_end();
    g_flag_vf_sets = 1024;   // 下一次复位（pass_fresh）回到缺省组数
    {   // CPU 内容的贴图：沿用前提含日志序号——缺页时先追加日志、后推写代号，空窗里写代号没变、日志里已有这次写
        nvn_be_reg_tex(7, &TX[0], NULL); struct rp_view_track u; int cpu = 0;
        for (int k = 0; k < 2 && !cpu; k++) { rp_view_pin_begin(); rp_view_track_begin(); (void)rp_view_by_id_decl(7, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL); cpu = rp_view_track_end(&u) && u.cpu; rp_view_pin_end(); }
        CHECK(cpu);   // 第二次取走备忘，记成 CPU 内容
        rp_view_pin_begin(); CHECK(rp_view_track_reuse(&u)); rp_view_pin_end();
        g_dirty_now++; rp_view_pin_begin(); CHECK(!rp_view_track_reuse(&u)); rp_view_pin_end();   // 仅写代号变（日志序号未动）：也必须失效
        g_dirty_now--;
        g_lser++; rp_view_pin_begin(); CHECK(!rp_view_track_reuse(&u)); rp_view_pin_end();
        g_lpub = g_lser; g_lser++;   // 日志事件写到一半时 begin（随后写完再取视图）：这一轮的核对不作数，不给下一笔沿用
        rp_view_pin_begin(); rp_view_track_begin(); g_lpub = g_lser; (void)rp_view_by_id_decl(7, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL); CHECK(!rp_view_track_end(&u)); rp_view_pin_end();
        rp_view_pin_begin(); rp_view_track_begin(); (void)rp_view_by_id_decl(7, NVN_TEXTURE_TARGET_2D + 1, 0, 0, &g_fake_cmd, NULL); CHECK(rp_view_track_end(&u) && u.cpu); rp_view_pin_end();   // 写完了：照常可沿用
    }
    nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
    {   // 1) rp_dirty_all() + 程序布局内常量采样器变更、2) rp_S.samp_base 变更、3) GS 阶段（st=2）贴图变更：same_tex 均不能沿用上一笔
        pass_fresh(); g_buf_cpu_auto = 0; g_dirty_now = 100; g_gdraws = 0; g_resolve_rc = 0; g_base = (uint64_t)(uintptr_t)g_pmem;
        mk_texs(); nvn_be_pool_add(g_pmem, sizeof g_pmem);
        tex_t ft = mk_tex(949, 0x160000, NVN_FORMAT_RGBA8, 4, 4, 1, 0); nvn_be_reg_tex(19, &ft, NULL);
        samp_par sp = {0}; sp.ws = 5; nvn_be_reg_samp(11, &sp); sp.ws = 7; nvn_be_reg_samp(9, &sp); sp.ws = 6; nvn_be_reg_samp(16, &sp);
        tex_t gt = mk_tex(950, 0x1a0000, NVN_FORMAT_RGBA8, 8, 8, 1, 0); nvn_be_reg_tex(20, &gt, NULL);
        tex_t gt2 = mk_tex(951, 0x1c0000, NVN_FORMAT_RGBA8, 16, 16, 1, 0); nvn_be_reg_tex(21, &gt2, NULL);
        struct rp_prog *p = &g_pr[0]; progs();
        p->nent[1] = 1; p->ent[1][0].cls = NVN_GPU_RES_TEX_SAMP; p->ent[1][0].src_kind = NVN_RB_TEX; p->ent[1][0].src_reg = 130; p->ent[1][0].count = 1; p->ent[1][0].src_reg2 = NVN_GPU_SAMP2_CONST | 3; p->dtt[1][0] = NVN_TEXTURE_TARGET_2D + 1;
        p->sh[2] = &g_fsh[0]; p->nent[2] = 1; p->ent[2][0].cls = NVN_GPU_RES_TEX_SAMP; p->ent[2][0].src_kind = NVN_RB_TEX; p->ent[2][0].src_reg = 5; p->ent[2][0].count = 1; p->ent[2][0].src_reg2 = UINT16_MAX; p->dtt[2][0] = NVN_TEXTURE_TARGET_2D + 1;
        stream s0 = {0}; p_bind_program_id *id = put(&s0, OP_BIND_PROGRAM, sizeof *id); id->prog = &PA; id->serial = 31; id->stages = 0x07;
        put_set_rt(&s0, &RT[0], NULL); bind_all(&s0);
        p_bind_handles *b = put(&s0, OP_BIND_TEX, sizeof *b); b->stage = 1; b->first = 130; b->n = 1; b->h[0] = 19 | (uint64_t)9 << 20;
        b = put(&s0, OP_BIND_TEX, sizeof *b); b->stage = 2; b->first = 5; b->n = 1; b->h[0] = 20 | (uint64_t)3 << 20;
        q_draw(&s0); q_draw(&s0); end(&s0); submit1(&s0); fake_complete(NVN_GPU_DONE_OK);
        CHECK(g_fb[1][0].u.ts.samp && g_fb[1][0].u.ts.samp->x == 5);
        // 1) 同程序指针改常量采样器 + rp_dirty_all()：不能沿用旧的 5，必须重取到 9（标记 7）
        p->ent[1][0].src_reg2 = NVN_GPU_SAMP2_CONST | 0; rp_dirty_all();
        stream s1 = {0}; q_draw(&s1); end(&s1); submit1(&s1); fake_complete(NVN_GPU_DONE_OK);
        CHECK(g_fb[1][0].u.ts.samp && g_fb[1][0].u.ts.samp->x == 7);
        // 2) 同一提交内（rp_V.all 不变）仅改 samp_base（|3 → 11+5=16 标记 6）：不能沿用上一笔
        // 3) 同一提交内（rp_V.all 不变）GS 阶段（st=2）换贴图句柄（20 -> 21，宽 8 -> 16）：same_tex 必须看到 rp_V.tex[2] 变化
        p->ent[1][0].src_reg2 = NVN_GPU_SAMP2_CONST | 3; rp_dirty_all();
        nvn_be_sub_begin();
        stream s2a = {0}; q_draw(&s2a); end(&s2a); nvn_be_exec(s2a.b);
        CHECK(g_fb[1][0].u.ts.samp && g_fb[1][0].u.ts.samp->x == 5);
        rp_S.samp_base = 5;
        stream s2b = {0}; q_draw(&s2b); end(&s2b); nvn_be_exec(s2b.b);
        CHECK(g_fb[1][0].u.ts.samp && g_fb[1][0].u.ts.samp->x == 6);
        rp_S.samp_base = 0;
        stream s3a = {0}; q_draw(&s3a); end(&s3a); nvn_be_exec(s3a.b);
        CHECK(g_fb[2][0].u.ts.view && g_fb[2][0].u.ts.view->of->d.d.width == 8);
        stream s3b = {0}; b = put(&s3b, OP_BIND_TEX, sizeof *b); b->stage = 2; b->first = 5; b->n = 1; b->h[0] = 21 | (uint64_t)3 << 20;
        q_draw(&s3b); end(&s3b); nvn_be_exec(s3b.b);
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
        CHECK(g_fb[2][0].u.ts.view && g_fb[2][0].u.ts.view->of->d.d.width == 16);
    }
    {   // 采样预绑定复用（同段、同程序、只换了常量缓冲：rp_draw.c 直接拿上一笔的槽、不经取视图）也要报给沿用跟踪：
        //   第 1 笔完整取视图（首次上传动了代号，不发布槽）；第 2 笔只换片元常量缓冲，完整取视图并发布槽；第 3 笔再换常量缓冲，走槽复用；
        //   之后 CPU 改写在册的 CPU 贴图（只有页脏）再画第 4 笔。跟踪里有这张 CPU 贴图，第 4 笔贴图类必须判「不同」；
        //   漏报时第 3 笔的跟踪是空的，比对档第 4 笔判「相同」而完整路径重传了贴图 = 红
        extern int rp_draw_same_force; void rp_view_memo_stats(uint64_t *, uint64_t *); void rp_same_stats(uint64_t *, uint64_t *);
        pass_fresh(); g_buf_cpu_auto = 1; g_dirty_now = 100; g_dirty_written = 0; g_dirty_map = 1; g_lser = g_lpub = 0; g_lpend = -1; g_block_unreliable = 0; g_base = (uint64_t)(uintptr_t)g_pmem;
        nvn_be_pool_add(g_pmem, sizeof g_pmem); progs(); mk_texs(); rp_draw_same_force = 2; g_same_red1[0] = 0;   // 比对档：每笔照走完整路径（才会进槽复用），同时核判定
        uint64_t sm0[5], rd0[5], sm1[5], rd1[5], h0, m0, h1, m1;
        nvn_be_sub_begin();
        stream a = {0}; p_bind_program_id *id = put(&a, OP_BIND_PROGRAM, sizeof *id); id->prog = &PA; id->serial = 31; id->stages = 0x07;
        put_set_rt(&a, &RT[0], NULL); bind_all(&a); q_draw(&a);
        p_bind_buf *ub = put(&a, OP_BIND_UBO, sizeof *ub); ub->stage = 1; ub->index = 1; ub->addr = g_base + 2 * PG; ub->size = 256; q_draw(&a);
        end(&a); nvn_be_exec(a.b);
        rp_view_memo_stats(&h0, &m0);
        stream b = {0}; ub = put(&b, OP_BIND_UBO, sizeof *ub); ub->stage = 1; ub->index = 1; ub->addr = g_base + 3 * PG; ub->size = 256; q_draw(&b); end(&b); nvn_be_exec(b.b);   // 第 3 笔
        rp_view_memo_stats(&h1, &m1);
        CHECK(h1 == h0 && m1 == m0);   // 第 3 笔一次取视图都没有 = 两张贴图都走了槽复用（这条用例要证的分支）
        rp_same_stats(sm0, rd0);
        tex_fill(1); g_dirty_written = g_dirty_now + 1; g_dirty_now += 2;   // CPU 改写在册的 CPU 贴图：只有页脏（同随机流 case 11）
        stream d = {0}; q_draw(&d); end(&d); nvn_be_exec(d.b);   // 第 4 笔
        nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
        rp_same_stats(sm1, rd1);
        CHECK(sm1[3] == sm0[3]);   // 第 4 笔贴图类判「不同」
        CHECK(rd1[3] == rd0[3] && !g_same_red1[0]);
        if (g_same_red1[0]) printf("  %s\n", g_same_red1);
        rp_draw_same_force = -1;
    }
    t_sm_tex_uaf_and_dirty_gates();
    sync_order();
    t_cert_gates();
    mirror_flip_epoch();
    t_mirror_on_demand();  // 已初始化脏页与在途读相撞：默认策略换份时也要作废解析代号。
    printf("unit %d 项 %d 红\n", g_checks, g_fail); printf("%s t_nvn_draw_same：单元 %s\n", g_fail ? "✗" : "✓", g_fail ? "有红" : "全过"); return g_fail;
}
int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "unit")) { g_mode = 1; return unit(); }
    g_mask = argc > 4 ? atoi(argv[4]) : 31; g_mode = atoi(argv[1]); const int seed = atoi(argv[2]), subs = atoi(argv[3]); run(seed, subs);
    uint64_t same[5], reds[5]; void rp_same_stats(uint64_t *, uint64_t *); rp_same_stats(same, reds);
    for (int i = 0; i < g_nrow; i++) printf("%016llx\n", (unsigned long long)g_row[i]);
    fprintf(stderr, "档 %d 种子 %d：绘制 %d 笔；相同 %llu/%llu/%llu/%llu/%llu 红 %llu/%llu/%llu/%llu/%llu 用例内红 %d\n", g_mode, seed, g_nrow, (unsigned long long)same[0], (unsigned long long)same[1], (unsigned long long)same[2], (unsigned long long)same[3], (unsigned long long)same[4], (unsigned long long)reds[0], (unsigned long long)reds[1], (unsigned long long)reds[2], (unsigned long long)reds[3], (unsigned long long)reds[4], g_fail);
    { uint64_t tk[5]; void rp_same_took(uint64_t *); rp_same_took(tk); fprintf(stderr, "真沿用 %llu/%llu/%llu/%llu/%llu\n", (unsigned long long)tk[0], (unsigned long long)tk[1], (unsigned long long)tk[2], (unsigned long long)tk[3], (unsigned long long)tk[4]); }
    if (reds[0] + reds[1] + reds[2] + reds[3] + reds[4]) fprintf(stderr, "第一条：%s\n", g_same_red1);
    return 0;
}
