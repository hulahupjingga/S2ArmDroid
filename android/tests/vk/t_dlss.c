// SPDX-License-Identifier: Apache-2.0
// DLSS 求值（graphics/nvn/replay/rp_dlss.inc / rp_op_dlss）的安卓接线：真 rp_state + rp_draw + 真 Vulkan 后端（EASU 核 / 时域核 + nvn_gpu_blit），读回像素。
//   · 整张 16x16 输入色放大到 32x32 输出色：整张输出 = 输入色（EASU 对常色块输出该常色），a = 1，输出记 GPU 写过
//   · 子矩形：输入 (0,0) 起 8x8 → 输出 (8,8) 起 16x16，区域内部 = 输入色，区域外全 0（不写满整张）
//   · 缺输出图 / 缺输入图：各报 dlss missing_texture 一次，输出图不动、不记 GPU 写
//   · 时域路径（带深度 D32F + 运动向量 RG16F）：
//       首帧 / reset：RGB = 纯空间 EASU 参考；同深度同零运动 + 上一帧常色 P → 当前棋盘格每像素 = 0.9*P + 0.1*空间参考；
//       深度突变 / 运动向量出界：拒收历史，RGB 必须回到纯空间参考（零残影）。
//   · 期望值不跑被测实现：输入常色经 fp16 量化手算；EASU 取样脚印 ±2 个输入纹素，子矩形只核离边界 ≥4 像素的内部；
//     时域混合期望由「上一帧常色 P 与当前空间参考按固定权重 0.9/0.1 混合」手算（历史常色、零运动、同深度）
#include "rp_exec.h"
#include "vk_die.h"
#include "replay_pass_barrier_fixture.h"
#include "replay_single_layer_fixture.h"
#include "rp_state.h"
#include "rp_res.h"
#include "replay_view_track_fixture.h"
#include "rp_shader.h"
#include "nvn_unimpl.h"
#include "nvn_dirty.h"
#include "nvn_refl.h"
#include "vk_device.h"
#include "nvn_plat_vk.h"
#include "nvn_plat.h"
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdalign.h>
static nvn_gpu_err err;
static unsigned failures;
#define REQUIRE(x) do { if(!(x)){fprintf(stderr,"assertion failed line %d: %s rc=%d why=%s\n",__LINE__,#x,err.rc.code,err.why);s2a_vk_die(2);} } while(0)
#define GPU(x) REQUIRE(nvn_gpu_ok(x))
const char *const *nvn_plat_vk_instance_exts(uint32_t *n){*n=0;return NULL;}
VkResult nvn_plat_vk_surface_create(VkInstance i,void *w,VkSurfaceKHR *s){(void)i;(void)w;*s=VK_NULL_HANDLE;return VK_ERROR_EXTENSION_NOT_PRESENT;}
int nvn_plat_window_size(void *w,uint32_t *x,uint32_t *y){(void)w;(void)x;(void)y;return 0;}
void nvn_plat_safepoint(void){}
static int g_flag_standin = 1;   // 调试开关 nvn_tensor_standin 的值（诊断关那一臂置 0）
int nvn_plat_flag(const char *n,int d){return n && !strcmp(n, "nvn_tensor_standin") ? g_flag_standin : d;}
const char *nvn_plat_dir(int which) { (void)which; return NULL; }
// 日志：tensor 类别的行留下来给断言数（红行数、局末统计行）
static char g_log[64][512]; static unsigned g_nlog;
#include "../s2a_test_log.h"   // 一行一次 write：长行不被别的线程劈开（12-18 main android-vk 偶发红）
void nvn_plat_log(int l,const char *c,const char *s){
    s2a_test_logf("[%s%s] %s\n",c?c:"",l==NVN_PLAT_LOG_RED?" 红":"",s?s:"");
    if (c && !strcmp(c, "dlss") && g_nlog < 64) { snprintf(g_log[g_nlog++], sizeof g_log[0], "%s%s", l == NVN_PLAT_LOG_RED ? "RED " : "", s ? s : ""); }
}
static void done(void *u,const nvn_gpu_done *d){(void)u;(void)d;}
void rp_buf_reset(void);
int g_s2a_logfd=2,s2a_nvn_rast_flip;
enum { GUEST_BYTES = 0x10000 };
static alignas(4096) unsigned char guest[GUEST_BYTES];
static nvn_gpu_cmd active; static uint64_t serial=1; static int pass_open;

// ---- 来源侧替身：识别、反射、普通取程序（计数） ----
// 程序键第 0 字节 = 哪一种程序（下面 enum）。识别结果：不是网络的 hmma = 0；平方族 hsq = 2；sRGB 族 srgb = 3
enum { K_MID = 1, K_WHOLE = 2, K_SQ = 3, K_SRGB = 4, K_RED = 5, K_PLAIN = 6 };
static unsigned n_classify, n_reflect, n_resolve, n_cpipe, n_dispatch, n_mark; static uint64_t mark_serial;
int rp_shader_cs_tensor(const uint8_t key[8], unsigned cls[3]) {
    n_classify++;
    cls[0] = key[0] == K_PLAIN ? 0 : 7; cls[1] = key[0] == K_SQ ? 2 : 0; cls[2] = key[0] == K_SRGB ? 3 : 0;
    return 1;
}
static struct rp_prog g_refl;   // 当前这一臂的出口层 / 中间层绑定
int rp_shader_reflect_compute(const struct rp_prog **out) { n_reflect++; *out = &g_refl; return 0; }
int rp_shader_resolve_compute(const struct rp_prog **out) { n_resolve++; *out = NULL; return -1; }
nvn_gpu_rc __real_nvn_gpu_cpipe_get(const nvn_gpu_stage_desc *cs, int mode, nvn_gpu_pipe *out, nvn_gpu_err *e);
nvn_gpu_rc __wrap_nvn_gpu_cpipe_get(const nvn_gpu_stage_desc *cs, int mode, nvn_gpu_pipe *out, nvn_gpu_err *e) { n_cpipe++; return __real_nvn_gpu_cpipe_get(cs, mode, out, e); }
void __real_nvn_gpu_dispatch(nvn_gpu_cmd c, nvn_gpu_pipe p, uint32_t x, uint32_t y, uint32_t z, nvn_gpu_buf ind, uint64_t off);
void __wrap_nvn_gpu_dispatch(nvn_gpu_cmd c, nvn_gpu_pipe p, uint32_t x, uint32_t y, uint32_t z, nvn_gpu_buf ind, uint64_t off) { n_dispatch++; __real_nvn_gpu_dispatch(c, p, x, y, z, ind, off); }

// ---- 贴图登记替身：贴图号 → 游戏贴图对象 + 宿主贴图 ----
enum { T_IN = 10, T_OUT = 11, T_DECOY = 12, T_BIG = 13, T_DEPTH = 14, T_MOTION = 15, NT = 6 };
static const uint32_t tex_wh[NT][2] = {{16, 16}, {32, 32}, {30, 12}, {64, 64}, {16, 16}, {16, 16}};   // 输入 16x16、输出 32x32（2 倍）、诱饵 30x12（面积更大、宽高比不对）、太大的 64x64（放大 < 1）、深度 / 运动 16x16
static const uint32_t tex_fmt[NT] = {NVN_FORMAT_RGBA16F, NVN_FORMAT_RGBA16F, NVN_FORMAT_RGBA16F, NVN_FORMAT_RGBA16F, NVN_FORMAT_DEPTH32F, NVN_FORMAT_RG16F};
static nvn_gpu_tex host_tex[NT]; static nvn_gpu_view host_view[NT]; static tex_t game_tex[NT];
static int tex_index(int tid) { return tid >= T_IN && tid < T_IN + NT ? tid - T_IN : -1; }
int rp_tex_snap_by_id(int i, tex_t *t, view_t *v, int *h) {
    const int k = tex_index(i);
    if (k < 0) return 0;
    if (t) *t = game_tex[k];
    if (v) memset(v, 0, sizeof *v);
    if (h) *h = 0;
    return 1;
}
nvn_gpu_view rp_view_by_id(int i, nvn_gpu_cmd c, tex_t *t) { (void)c; const int k = tex_index(i); if (t) { if (k >= 0) *t = game_tex[k]; else memset(t, 0, sizeof *t); } return k >= 0 ? host_view[k] : NULL; }
nvn_gpu_view rp_view_for_plain(const tex_t *t, const view_t *v, nvn_gpu_cmd c) {
    (void)v; (void)c;
    for (int k = 0; k < NT; k++) if (t && t->serial == game_tex[k].serial) return host_view[k];
    return NULL;
}
void rp_tex_mark_gpu_written(const tex_t *t) { n_mark++; mark_serial = t ? t->serial : 0; }

// 下面是 rp_draw.c 其余依赖的中性替身（同 t_replay_push_const.c）
uint64_t nvn_ga2ca(uint64_t a){return a;}
int nvn_dpool_base(const void *p,int t){(void)p;(void)t;return 0;}
const prog_t *nvn_prog_snap_get(uint64_t s,uint8_t k[6][8],uint8_t *o,uint8_t t[6]){(void)s;(void)k;(void)o;(void)t;return NULL;}
int rp_shader_resolve(const struct rp_shader_req *q,const struct rp_prog **o){(void)q;*o=NULL;return -1;}
int rp_depth_zero(void){return 0;}int rp_origin_lower_left(void){return 1;}
uint64_t rp_frame(void){return 1;}
void rp_perf_add(int i,uint64_t n){(void)i;(void)n;}uint64_t rp_seg_serial(void){return serial;}
int rp_sub_defer(void (*fn)(void *arg, int ok), void *arg) { (void)fn; (void)arg; return 0; }   // rp_exec.c 的替身：本夹具不录提交，同真实现「没有当前提交返回 0」（池表写回登记具名跳过）
uint64_t rp_sub_serial(void){return serial;}uint64_t rp_sub_fence(void){return 1;}
int rp_fence_done(uint64_t f){(void)f;return 1;}
nvn_gpu_cmd rp_xfer_cmd(uint64_t *last){rp_pass_flush(active);*last=serial;return active;}
void rp_occl_draw(nvn_gpu_cmd c){(void)c;}
int rp_post_gpu_write(uint64_t a,uint64_t n){(void)a;(void)n;return 0;}
int rp_pool_find(uint64_t a,uint64_t n,const uint8_t **m,uint64_t *s){uint64_t base=(uint64_t)(uintptr_t)guest;if(a<base||n>sizeof guest||a-base>sizeof guest-n)return 0;if(m)*m=guest;if(s)*s=sizeof guest;return 1;}
size_t nvn_dirty_page_size(void){return 4096;}uint64_t nvn_dirty_now(void){return 1;}
uint64_t nvn_dirty_mapping_generation(void){return 1;}int nvn_dirty_tracking_unreliable(void){return 1;}
const void *nvn_dirty_span(const void *a,size_t n){(void)a;(void)n;return NULL;}
long nvn_dirty_page_gens(const void *s,const void *a,size_t l,uint64_t *g,size_t n){(void)s;(void)a;(void)l;(void)g;(void)n;return -1;}
#include "replay_single_page_fixture.h"
void nvn_dirty_protect(const void *a,size_t n){(void)a;(void)n;}
void rp_view_pin_begin(void){}void rp_view_pin_end(void){}
nvn_gpu_view rp_view_for(const tex_t *t, const view_t *v, nvn_gpu_cmd c) { (void)t; (void)v; (void)c; return NULL; }
uint32_t rp_storage_srgb_alias(uint32_t f) { (void)f; return 0; }
nvn_gpu_view rp_view_by_id_decl(int i,uint8_t t,uint8_t k,int e,nvn_gpu_cmd c,tex_t *o){(void)i;(void)t;(void)k;(void)e;(void)c;if (o) memset(o, 0, sizeof *o);return NULL;}
nvn_gpu_view rp_view_by_ubo_handle_decl(int i,uint8_t t,uint8_t k,nvn_gpu_cmd c,tex_t *o){return rp_view_by_id_decl(i,t,k,0,c,o);}
void rp_decl_probe_begin(void){} int rp_decl_probe_end(void){return 0;}
nvn_gpu_pool_table rp_pool_table(nvn_gpu_cmd c,int samp,int base,uint32_t n,uint8_t dtt,uint8_t dcls,const char **why){(void)c;(void)samp;(void)base;(void)n;(void)dtt;(void)dcls;if(why)*why="pool_table_unresolved";return NULL;}
nvn_gpu_buf rp_pool_mark_buf(void){return NULL;} void rp_pool_unmarked_note(void){}   // 本夹具不出整池数组：已读标记缓冲没有
nvn_gpu_samp rp_samp_by_id(int i){(void)i;return NULL;}
nvn_gpu_samp rp_samp_for_tex(int sid, int tid){(void)tid;return rp_samp_by_id(sid);}
nvn_gpu_samp rp_samp_or_default(int sid, int tid) { return rp_samp_for_tex(sid, tid); }
nvn_gpu_samp rp_samp_for_const_handle(int sid, int tid, int pb, int pn){(void)pb;(void)pn;return rp_samp_for_tex(sid,tid);}
nvn_gpu_samp rp_sampler_for_query(void) { return NULL; }
uint32_t rp_fmt_caps(uint32_t f){return nvn_gpu_format_caps(f);}
uint64_t rp_tex_reg_gen(void){return 1;}
int rp_pool_max_id(int samp, int base, int n, enum rp_pool_query query) {
    (void)samp; (void)base; (void)n; (void)query;
    return -1;
}
uint64_t rp_tex_fact_sig(const uint64_t *h,int n,int b,int c){(void)h;(void)n;(void)b;(void)c;return 0;}
int rp_tex_debug_state(uint64_t s){(void)s;return 0;}
nvn_gpu_tex rp_tex_backend_by_serial(uint64_t s){(void)s;return NULL;}
static p_set_rt target;
const p_set_rt *rp_pass_target(void){return &target;}int rp_pass_slot_attached(int i){(void)i;return 0;}
void rp_pass_slot_size(int i,uint32_t *w,uint32_t *h){(void)i;*w=*h=64;}void rp_pass_noatt_size(uint32_t *w,uint32_t *h){(void)w;(void)h;}void rp_pass_note_draw(int d){(void)d;}
int rp_pass_parked(void){return 0;}void rp_pass_prepare_draw(nvn_gpu_cmd c,uint32_t color_write_mask){(void)c;(void)color_write_mask;} void rp_pass_want_layered(nvn_gpu_cmd c, int layered) { (void)c; (void)layered; }void rp_pass_land_reads(nvn_gpu_cmd c,const rp_pass_read *ts,int n){(void)c;(void)ts;(void)n;}
void rp_pass_force_feedback(void) {}
int rp_pass_begin(nvn_gpu_cmd c){(void)c;return 1;}void rp_pass_flush(nvn_gpu_cmd c){(void)c;pass_open=0;}
int nvn_dirty_log_open(const void *s, uint64_t *i, uint64_t *c) { (void)s; (void)i; (void)c; return 0; }
int nvn_dirty_log_read(const void *s, uint64_t i, uint64_t *c, void (*f)(void *, uintptr_t, uintptr_t), void *u) { (void)s; (void)i; (void)c; (void)f; (void)u; return 0; }
int nvn_dirty_page_armed(const void *s, const void *a) { (void)s; (void)a; return 0; }
// ---- fp16 ----
static uint16_t f2h(float f) {   // 就近舍入到偶（本测试的值都在规格化范围内，含 0）
    uint32_t x; memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000u; int e = (int)((x >> 23) & 0xff) - 127 + 15; uint32_t m = x & 0x7fffffu;
    if (!(x & 0x7fffffffu)) return (uint16_t)s;
    if (e <= 0) { m |= 0x800000u; const int sh = 14 - e; uint32_t r = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1); if (rem > half || (rem == half && (r & 1))) r++; return (uint16_t)(s | r); }
    uint32_t r = ((uint32_t)e << 10) | (m >> 13); const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1))) r++;
    return (uint16_t)(s | r);
}
static float h2f(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16; const int e = (h >> 10) & 0x1f; const uint32_t m = h & 0x3ffu;
    float v = e ? ldexpf(1.0f + (float)m / 1024.0f, e - 15) : ldexpf((float)m / 1024.0f, -14);
    uint32_t x; memcpy(&x, &v, 4); x |= s; memcpy(&v, &x, 4); return v;
}
static float q16(float f) { return h2f(f2h(f)); }

// ---- 夹具 ----
static nvn_gpu_buf readback;
static void make_textures(void) {
    for (int k = 0; k < NT; k++) {
        nvn_gpu_tex_desc td; memset(&td, 0, sizeof td);
        td.d.target = NVN_TEXTURE_TARGET_2D; td.d.format = tex_fmt[k];
        td.d.width = tex_wh[k][0]; td.d.height = tex_wh[k][1]; td.d.depth = td.d.levels = 1;
        td.usage = k == T_DEPTH - T_IN || k == T_MOTION - T_IN ? NVN_GPU_TEX_SAMPLED : (NVN_GPU_TEX_SAMPLED | NVN_GPU_TEX_STORAGE);
        GPU(nvn_gpu_tex_create(&td, &host_tex[k], &err));
        GPU(nvn_gpu_view_create(host_tex[k], NULL, &host_view[k], &err));
        memset(&game_tex[k], 0, sizeof game_tex[k]);
        game_tex[k].d = td.d; game_tex[k].serial = 100 + (uint64_t)k;
    }
    GPU(nvn_gpu_buf_create(32 * 32 * 8, NVN_GPU_MEM_SHARED, NULL, &readback, &err));
}
// 贴图 k 填两色：[x0,x1)×[y0,y1) 里是 in，其余 out（out 为 NULL = 整张 in）
static void fill(int k, const float in[4], const float *out, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
    const uint32_t w = tex_wh[k][0], h = tex_wh[k][1];
    uint16_t *px = calloc((size_t)w * h * 4, 2); REQUIRE(px);
    for (uint32_t y = 0; y < h; y++) for (uint32_t x = 0; x < w; x++) {
        const float *c = (!out || (x >= x0 && x < x1 && y >= y0 && y < y1)) ? in : out;
        for (int i = 0; i < 4; i++) px[((size_t)y * w + x) * 4 + i] = f2h(c[i]);
    }
    const NVNcopyRegion r = {0, 0, 0, (int)w, (int)h, 1};
    nvn_gpu_tex_upload(active, host_tex[k], 0, 0, &r, px, (uint64_t)w * 8, (uint64_t)w * h * 8);
    free(px);
}
static const float ZERO[4] = {0, 0, 0, 0};
static void fill_checker(int k, const float a[4], const float b[4]) {
    const uint32_t w = tex_wh[k][0], h = tex_wh[k][1];
    uint16_t *px = calloc((size_t)w * h * 4, 2); REQUIRE(px);
    for (uint32_t y = 0; y < h; y++) for (uint32_t x = 0; x < w; x++) {
        const float *c = ((x + y) & 1u) ? b : a;
        for (int i = 0; i < 4; i++) px[((size_t)y * w + x) * 4 + i] = f2h(c[i]);
    }
    const NVNcopyRegion r = {0, 0, 0, (int)w, (int)h, 1};
    nvn_gpu_tex_upload(active, host_tex[k], 0, 0, &r, px, (uint64_t)w * 8, (uint64_t)w * h * 8);
    free(px);
}
static void fill_depth(float v) {
    static float px[16 * 16];
    for (int i = 0; i < 16 * 16; i++) px[i] = v;
    const NVNcopyRegion r = {0, 0, 0, 16, 16, 1};
    nvn_gpu_tex_upload(active, host_tex[T_DEPTH - T_IN], 0, 0, &r, px, 16 * 4, 16 * 16 * 4);
}
static void fill_motion(float u, float v) {
    static uint16_t px[16 * 16 * 2];
    const uint16_t hu = f2h(u), hv = f2h(v);
    for (int i = 0; i < 16 * 16; i++) { px[i * 2] = hu; px[i * 2 + 1] = hv; }
    const NVNcopyRegion r = {0, 0, 0, 16, 16, 1};
    nvn_gpu_tex_upload(active, host_tex[T_MOTION - T_IN], 0, 0, &r, px, 16 * 4, 16 * 16 * 4);
}
// 一帧开始：新命令缓冲、输出图清 0（不清回放状态，时域历史跨帧保留）
static void frame_begin(void) {
    GPU(nvn_gpu_cmd_begin(NULL, &active, &err)); serial++;
    fill(T_OUT - T_IN, ZERO, NULL, 0, 0, 0, 0);
}
// 一臂开始：清状态、新命令缓冲、输出图清 0
static void arm_begin(void) {
    rp_state_reset(); rp_draw_reset(); nvn_unimpl_reset();
    g_nlog = 0; n_classify = n_reflect = n_resolve = n_cpipe = n_dispatch = n_mark = 0; mark_serial = 0;
    memset(&g_refl, 0, sizeof g_refl); g_refl.is_compute = 1;
    frame_begin();
}
static const float *g_out_px;
static float g_out[32 * 32 * 4];
static void frame_flush(void) {
    nvn_gpu_copy_tex_buf(active, host_tex[T_OUT - T_IN], 0, 0, NULL, readback, 0, 32 * 8, 32 * 32 * 8);
    static uint64_t sig;
    sig++;
    GPU(nvn_gpu_cmd_commit(active, sig, done, NULL, &err));
    GPU(nvn_gpu_fence_wait(sig, S2A_TEST_FENCE_NS, &err));
    const uint16_t *h = (const uint16_t *)(const void *)nvn_gpu_buf_cpu(readback);
    for (int i = 0; i < 32 * 32 * 4; i++) g_out[i] = h2f(h[i]);
    g_out_px = g_out;
}
static void arm_end(void) { frame_flush(); rp_draw_reset(); }
static void issue_dlss_op(int temporal, int reset, float j0, float j1, float mvx, float mvy, uint64_t net) {
    p_dlss op; memset(&op, 0, sizeof op);
    op.tex[DLT_COLOR] = &game_tex[T_IN - T_IN]; op.tex[DLT_OUTPUT] = &game_tex[T_OUT - T_IN];
    if (temporal) { op.tex[DLT_DEPTH] = &game_tex[T_DEPTH - T_IN]; op.tex[DLT_MOTION] = &game_tex[T_MOTION - T_IN]; }
    op.in_w = 16; op.in_h = 16; op.out_w = 32; op.out_h = 32;
    op.jitter[0] = j0; op.jitter[1] = j1; op.mv_scale[0] = mvx; op.mv_scale[1] = mvy;
    op.pre_exposure = 1.0f; op.reset = (uint8_t)reset; op.network = net; op.flags = 0;
    rp_op_dlss(active, &op, &op);
}
static float rgb_bad_vs(const float *ref, float *worst) {
    float w = 0; unsigned bad = 0;
    for (int i = 0; i < 32 * 32; i++) for (int c = 0; c < 3; c++) {
        const float d = fabsf(g_out_px[i * 4 + c] - ref[i * 4 + c]);
        if (d > w) w = d;
        if (d > 4e-3f) { bad++; break; }
    }
    if (worst) *worst = w;
    return (float)bad;
}
static unsigned region_bad(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, const float rgb[3], float *worst) {
    unsigned bad = 0;
    for (uint32_t y = y0; y < y1; y++) for (uint32_t x = x0; x < x1; x++) {
        const float *p = g_out_px + (y * 32 + x) * 4;
        for (int i = 0; i < 4; i++) {
            const float want = i < 3 ? q16(rgb[i]) : 1.0f, d = fabsf(p[i] - want), tol = fabsf(want) / 1024.0f + 1e-6f;
            if (d > tol) { bad++; if (worst && d > *worst) *worst = d; break; }
        }
    }
    return bad;
}
static unsigned outside_nonzero(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
    unsigned bad = 0;
    for (uint32_t y = 0; y < 32; y++) for (uint32_t x = 0; x < 32; x++) {
        if (x >= x0 && x < x1 && y >= y0 && y < y1) continue;
        const float *p = g_out_px + (y * 32 + x) * 4;
        if (p[0] != 0 || p[1] != 0 || p[2] != 0 || p[3] != 0) bad++;
    }
    return bad;
}
static void line(const char *name, int ok, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void line(const char *name, int ok, const char *fmt, ...) {
    char b[600]; va_list ap; va_start(ap, fmt); vsnprintf(b, sizeof b, fmt, ap); va_end(ap);
    printf("%s %s：%s\n", ok ? "【绿】" : "【红】", name, b);
    if (!ok) failures++;
}
int main(void) {
    struct s2a_vk_device device; char why[256];
    if (s2a_vk_device_create(&device, why, sizeof why)) { fprintf(stderr, "%s\n", why); return 2; }
    printf("device: %s\n", device.properties.deviceName);
    nvn_gpu_open_desc open = {.host_device = &device, .app_label = "dlss"};
    GPU(nvn_gpu_open(&open, &err));
    make_textures();
    const float P[4] = {0.6f, -0.3f, 0.25f, 0.4f}, Q[4] = {0.05f, 0.9f, 0.7f, 0.2f};
    float Pq[4]; for (int i = 0; i < 4; i++) Pq[i] = q16(P[i]);
    const int in_k = T_IN - T_IN, out_k = T_OUT - T_IN;

    // 1. 整张放大：16x16 → 32x32，整张输出 = P（a = 1），记 GPU 写过输出图，不报未接
    arm_begin(); fill(in_k, P, NULL, 0, 0, 0, 0);
    {
        p_dlss op; memset(&op, 0, sizeof op);
        op.tex[DLT_COLOR] = &game_tex[in_k]; op.tex[DLT_OUTPUT] = &game_tex[out_k];
        op.in_w = 16; op.in_h = 16; op.out_w = 32; op.out_h = 32;
        rp_op_dlss(active, &op, &op);
    }
    arm_end();
    {
        float worst = 0; const unsigned bad = region_bad(0, 0, 32, 32, Pq, &worst);
        line("整张放大", bad == 0 && n_mark == 1 && mark_serial == game_tex[out_k].serial &&
             nvn_unimpl_count("dlss", "missing_texture") == 0 && nvn_unimpl_count("op", "OP_DLSS") == 0,
             "期望 1024 像素 = P = (%.6g, %.6g, %.6g, 1) / 记 GPU 写输出图 1（序号 %llu）/ dlss 缺图 0 / op OP_DLSS 未接 0 → 实际 不符 %u 像素（最大差 %.3g，左上 %.6g,%.6g,%.6g,%.6g）/ 记 GPU 写 %u（序号 %llu）/ dlss 缺图 %llu / op OP_DLSS %llu",
             Pq[0], Pq[1], Pq[2], (unsigned long long)game_tex[out_k].serial, bad, (double)worst,
             g_out[0], g_out[1], g_out[2], g_out[3], n_mark, (unsigned long long)mark_serial,
             (unsigned long long)nvn_unimpl_count("dlss", "missing_texture"), (unsigned long long)nvn_unimpl_count("op", "OP_DLSS"));
    }

    // 2. 子矩形：输入 (0,0) 起 8x8 = P（其余 Q）→ 输出 (8,8) 起 16x16；内部远离边界 [12,20)² = P，区域外全 0
    arm_begin(); fill(in_k, P, Q, 0, 0, 8, 8);
    {
        p_dlss op; memset(&op, 0, sizeof op);
        op.tex[DLT_COLOR] = &game_tex[in_k]; op.tex[DLT_OUTPUT] = &game_tex[out_k];
        op.in_w = 8; op.in_h = 8; op.out_w = 16; op.out_h = 16;
        op.base[DLT_COLOR][0] = 0; op.base[DLT_COLOR][1] = 0; op.base[DLT_OUTPUT][0] = 8; op.base[DLT_OUTPUT][1] = 8;
        rp_op_dlss(active, &op, &op);
    }
    arm_end();
    {
        float worst = 0; const unsigned bad = region_bad(12, 12, 20, 20, Pq, &worst), out = outside_nonzero(8, 8, 24, 24);
        line("子矩形放大", bad == 0 && out == 0 && n_mark == 1 && mark_serial == game_tex[out_k].serial,
             "期望 [12,20)² = P = (%.6g, %.6g, %.6g, 1)、子矩形外非 0 像素 0、记 GPU 写输出图 1 → 实际 内部不符 %u（最大差 %.3g，(15,15) = %.6g,%.6g,%.6g,%.6g）/ 区域外非 0 %u / 记 GPU 写 %u",
             Pq[0], Pq[1], Pq[2], bad, (double)worst, g_out[(15 * 32 + 15) * 4], g_out[(15 * 32 + 15) * 4 + 1],
             g_out[(15 * 32 + 15) * 4 + 2], g_out[(15 * 32 + 15) * 4 + 3], out, n_mark);
    }

    // 3. 缺输出图：报 dlss missing_texture 一次，输出图不动、不记 GPU 写
    arm_begin();
    {
        p_dlss op; memset(&op, 0, sizeof op);
        op.tex[DLT_COLOR] = &game_tex[in_k];
        rp_op_dlss(active, &op, &op);
    }
    arm_end();
    {
        const unsigned zero_nonzero = outside_nonzero(0, 0, 0, 0);
        line("缺输出图报红一次", nvn_unimpl_count("dlss", "missing_texture") == 1 && n_mark == 0 && zero_nonzero == 0,
             "期望 dlss missing_texture 计数 1 / 记 GPU 写 0 / 输出非 0 像素 0 → 实际 dlss 缺图 %llu / 记 GPU 写 %u / 输出非 0 像素 %u",
             (unsigned long long)nvn_unimpl_count("dlss", "missing_texture"), n_mark, zero_nonzero);
    }

    // 4. 缺输入图：报 dlss missing_texture 一次，输出图不动、不记 GPU 写
    arm_begin();
    {
        p_dlss op; memset(&op, 0, sizeof op);
        op.tex[DLT_OUTPUT] = &game_tex[out_k];
        rp_op_dlss(active, &op, &op);
    }
    arm_end();
    {
        const unsigned zero_nonzero = outside_nonzero(0, 0, 0, 0);
        line("缺输入图报红一次", nvn_unimpl_count("dlss", "missing_texture") == 1 && n_mark == 0 && zero_nonzero == 0,
             "期望 dlss missing_texture 计数 1 / 记 GPU 写 0 / 输出非 0 像素 0 → 实际 dlss 缺图 %llu / 记 GPU 写 %u / 输出非 0 像素 %u",
             (unsigned long long)nvn_unimpl_count("dlss", "missing_texture"), n_mark, zero_nonzero);
    }

    // ---- 时域路径（深度 D32F + RG16F 运动向量） ----
    float P1[4] = {P[0], P[1], P[2], 1.0f};
    float spatial_ref[32 * 32 * 4];
    // 5. 空间参考：棋盘格 P/Q 纯空间 EASU（无深度 / 运动）
    arm_begin(); fill_checker(in_k, P1, Q);
    issue_dlss_op(0, 0, 0, 0, 0, 0, 0);
    arm_end();
    memcpy(spatial_ref, g_out, sizeof spatial_ref);

    // 6. 时域首帧 / reset：jitter=0 时与空间参考一致，输出记 GPU 写过
    arm_begin(); fill_checker(in_k, P1, Q); fill_depth(0.5f); fill_motion(0, 0);
    issue_dlss_op(1, 1, 0, 0, 16, 16, 0x1122334455667788ull);
    arm_end();
    {
        float worst = 0; const float bad = rgb_bad_vs(spatial_ref, &worst);
        line("时域 reset 同空间参考", bad == 0 && n_mark == 1 && mark_serial == game_tex[out_k].serial,
             "期望 RGB 与纯空间 EASU 参考最大差 ≤ 4e-3、记 GPU 写输出图 1 → 实际 不符像素 %u（最大差 %.3g）/ 记 GPU 写 %u（序号 %llu）",
             (unsigned)bad, (double)worst, n_mark, (unsigned long long)mark_serial);
    }

    // 7. 有效历史混合：上一帧常色 P、同深度零运动，当前棋盘格 → 每像素 = 0.9*P + 0.1*空间参考
    arm_begin(); fill(in_k, P, NULL, 0, 0, 0, 0); fill_depth(0.5f); fill_motion(0, 0);
    issue_dlss_op(1, 1, 0, 0, 16, 16, 0x1122334455667788ull);
    frame_flush();
    frame_begin(); fill_checker(in_k, P1, Q); fill_depth(0.5f); fill_motion(0, 0);
    issue_dlss_op(1, 0, 0, 0, 16, 16, 0x1122334455667788ull);
    frame_flush();
    {
        float want[32 * 32 * 4]; float worst = 0; unsigned bad = 0;
        for (int i = 0; i < 32 * 32; i++) {
            for (int c = 0; c < 3; c++) want[i * 4 + c] = 0.1f * spatial_ref[i * 4 + c] + 0.9f * Pq[c];
            const float d = fabsf(g_out_px[i * 4] - want[i * 4]);
            if (d > worst) worst = d;
            int miss = 0;
            for (int c = 0; c < 3; c++) if (fabsf(g_out_px[i * 4 + c] - want[i * 4 + c]) > 2e-2f) miss = 1;
            if (miss) bad++;
        }
        line("有效历史按 0.9/0.1 混合", bad == 0 && worst < 2e-2f,
             "期望 每像素 = 0.9*P + 0.1*空间参考（P=(%.6g,%.6g,%.6g)）、不符像素 0 → 实际 不符 %u 像素（红通道最大差 %.3g）",
             Pq[0], Pq[1], Pq[2], bad, (double)worst);
    }
    rp_draw_reset();

    // 8. 深度突变（0.5 → 0.8）拒收历史：当前棋盘格 RGB 回到纯空间参考
    arm_begin(); fill(in_k, P, NULL, 0, 0, 0, 0); fill_depth(0.5f); fill_motion(0, 0);
    issue_dlss_op(1, 1, 0, 0, 16, 16, 0x2233445566778899ull);
    frame_flush();
    frame_begin(); fill_checker(in_k, P1, Q); fill_depth(0.8f); fill_motion(0, 0);
    issue_dlss_op(1, 0, 0, 0, 16, 16, 0x2233445566778899ull);
    frame_flush();
    {
        float worst = 0; const float bad = rgb_bad_vs(spatial_ref, &worst);
        line("深度突变拒收历史", bad == 0 && worst < 4e-3f,
             "期望 深度 0.5→0.8 拒收上一帧 P，RGB = 空间参考（最大差 ≤ 4e-3）→ 实际 不符像素 %u（最大差 %.3g）",
             (unsigned)bad, (double)worst);
    }
    rp_draw_reset();

    // 9. 运动向量出界（+20 输入像素）拒收历史：RGB 回到纯空间参考
    arm_begin(); fill(in_k, P, NULL, 0, 0, 0, 0); fill_depth(0.5f); fill_motion(0, 0);
    issue_dlss_op(1, 1, 0, 0, 1, 1, 0x33445566778899aaull);
    frame_flush();
    frame_begin(); fill_checker(in_k, P1, Q); fill_depth(0.5f); fill_motion(20.0f, 0.0f);
    issue_dlss_op(1, 0, 0, 0, 1, 1, 0x33445566778899aaull);
    frame_flush();
    {
        float worst = 0; const float bad = rgb_bad_vs(spatial_ref, &worst);
        line("运动向量出界拒收历史", bad == 0 && worst < 4e-3f,
             "期望 运动向量 +20 输入像素出界拒收上一帧 P，RGB = 空间参考（最大差 ≤ 4e-3）→ 实际 不符像素 %u（最大差 %.3g）",
             (unsigned)bad, (double)worst);
    }
    rp_draw_reset();

    rp_buf_reset();
    nvn_gpu_buf_release(readback, NULL, NULL);
    for (int k = 0; k < NT; k++) { nvn_gpu_view_release(host_view[k]); nvn_gpu_tex_release(host_tex[k]); }
    GPU(nvn_gpu_close(S2A_TEST_FENCE_NS, &err));
    REQUIRE(!s2a_vk_device_destroy(&device, 1));
    printf("t_dlss：9 臂，%u 处红\n", failures);
    return failures ? 1 : 0;
}
