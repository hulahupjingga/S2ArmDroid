// SPDX-License-Identifier: Apache-2.0
// 张量核超分网络顶替的安卓接线（graphics/nvn/replay/rp_tensor.inc，rp_dispatch 取程序之前的 tensor_take）：真实 rp_state + rp_draw + rp_buf + Vulkan 后端
//   （换域核 nvn_gpu_tensor_domain、EASU 核 nvn_gpu_easu、nvn_gpu_blit 落地），读回像素。共用规则本身由 graphics/nvn/tests/t_tensor_rules.c 测，这里只测接线：
//   · 认出网络后不调 rp_shader_resolve_compute、不建计算管线（nvn_gpu_cpipe_get 0 次）、不派发（nvn_gpu_dispatch 0 次）；负对照：不是网络的程序照常走 resolve（1 次）
//   · 只写缓冲区的一层计「跳过」，输出图不动
//   · 出口层：两张贴图里挑宽高比一致、放大 1–4 倍的那张（面积更大但宽高比不对的诱饵不选）；平方族按推常量取有效区域；sRGB 族 + 分屏族按两块区域取，区域外不写
//   · 挑不出输入报红只报一次（两遍派发 1 行红、计数 2）；诊断关不顶替、不取反射
//   期望值不跑被测实现：颜色 = tensor_rules.h 的 s2a_tensor_sq_ref / s2a_tensor_srgb_ref 在本测试里对 fp16 量化后的输入独立算；EASU 对常色块输出该常色（去振铃夹在邻域最小 / 最大之间），
//   所以只核区域内离边界够远（EASU 取样脚印 ±2 个输入纹素）的像素；alpha 由 EASU 核写 1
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
#include "tensor_rules.h"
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
    if (c && !strcmp(c, "tensor") && g_nlog < 64) { snprintf(g_log[g_nlog++], sizeof g_log[0], "%s%s", l == NVN_PLAT_LOG_RED ? "RED " : "", s ? s : ""); }
}
static unsigned log_count(const char *needle, int red_only) {
    unsigned n = 0;
    for (unsigned i = 0; i < g_nlog; i++) if (strstr(g_log[i], needle) && (!red_only || !strncmp(g_log[i], "RED ", 4))) n++;
    return n;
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
enum { T_IN = 10, T_OUT = 11, T_DECOY = 12, T_BIG = 13, NT = 4 };
static const uint32_t tex_wh[NT][2] = {{16, 16}, {32, 32}, {30, 12}, {64, 64}};   // 输入 16x16、输出 32x32（2 倍）、诱饵 30x12（面积更大、宽高比不对）、太大的 64x64（放大 < 1）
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
uint64_t rp_sub_serial(void){return serial;}uint64_t rp_sub_fence(void){return 1;}
int rp_fence_done(uint64_t f){(void)f;return 1;}
nvn_gpu_cmd rp_xfer_cmd(uint64_t *last){rp_pass_flush(active);*last=serial;return active;}
void rp_occl_draw(nvn_gpu_cmd c){(void)c;}
int rp_post_gpu_write(uint64_t a,uint64_t n){(void)a;(void)n;return 0;}
int rp_sub_defer(void (*fn)(void *arg, int ok), void *arg) { (void)fn; (void)arg; return 0; }   // rp_exec.c 的替身：本夹具不录提交，同真实现「没有当前提交返回 0」（池表写回登记具名跳过）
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
void rp_pass_flush_for(nvn_gpu_cmd c,const tex_t*const*texs,int ntex,const uint64_t*spans,int nspan,const rp_pass_read*reads,int nread){(void)texs;(void)ntex;(void)spans;(void)nspan;(void)reads;(void)nread;rp_pass_flush(c);}   // 替身：按资源落地不在这里测，一律整体落地（同旧行为）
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
        td.d.target = NVN_TEXTURE_TARGET_2D; td.d.format = NVN_FORMAT_RGBA16F;
        td.d.width = tex_wh[k][0]; td.d.height = tex_wh[k][1]; td.d.depth = td.d.levels = 1;
        td.usage = NVN_GPU_TEX_SAMPLED | NVN_GPU_TEX_STORAGE;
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
// 一臂开始：清状态、新命令缓冲、输出图清 0
static void arm_begin(void) {
    rp_state_reset(); rp_draw_reset(); nvn_unimpl_reset();
    g_nlog = 0; n_classify = n_reflect = n_resolve = n_cpipe = n_dispatch = n_mark = 0; mark_serial = 0;
    memset(&g_refl, 0, sizeof g_refl); g_refl.is_compute = 1;
    GPU(nvn_gpu_cmd_begin(NULL, &active, &err)); serial++;
    fill(T_OUT - T_IN, ZERO, NULL, 0, 0, 0, 0);
}
static void bind_ent(uint8_t kind, uint8_t cls, uint16_t reg) {
    nvn_gpu_layout_ent *e = &g_refl.ent[0][g_refl.nent[0]++];
    memset(e, 0, sizeof *e);
    e->set = 0; e->binding = (uint16_t)g_refl.nent[0]; e->cls = cls; e->src_kind = kind; e->src_reg = reg; e->src_reg2 = UINT16_MAX; e->count = 1;
    e->access = kind == NVN_RB_IMG ? NVN_GPU_ACC_W : NVN_GPU_ACC_R; e->stages = 1u << NVN_GPU_SH_CS;
}
static void push_compute(unsigned slot, const void *bytes, unsigned n) {
    unsigned char op[sizeof(p_push_const) + 256];
    const p_push_const h = {.compute = 1, .slot = (uint8_t)slot, .offset = 0, .size = (uint16_t)n};
    memcpy(op, &h, sizeof h); memcpy(op + sizeof h, bytes, n);
    REQUIRE(rp_state_op(OP_PUSH_CONST, op, sizeof h + n));
}
static void dispatch(uint8_t kind) {
    memset(rp_S.skey[5], 0, 8); rp_S.skey[5][0] = kind; rp_S.skey[5][7] = 0x5a; rp_S.skey_ok |= 1u << 5;
    const p_dispatch d = {.x = 4, .y = 4, .z = 1};
    rp_dispatch(active, &d, NULL);
}
static const float *g_out_px;   // 读回的输出图（32x32 RGBA16F 换成 float）
static float g_out[32 * 32 * 4];
// 一臂结束：输出图读回、提交等完，然后 rp_draw_reset（打局末统计行）
static void arm_end(void) {
    nvn_gpu_copy_tex_buf(active, host_tex[T_OUT - T_IN], 0, 0, NULL, readback, 0, 32 * 8, 32 * 32 * 8);
    static uint64_t sig;   // 每臂一次提交：信号值必须逐次严格递增
    sig++;
    GPU(nvn_gpu_cmd_commit(active, sig, done, NULL, &err));
    GPU(nvn_gpu_fence_wait(sig, S2A_TEST_FENCE_NS, &err));
    const uint16_t *h = (const uint16_t *)(const void *)nvn_gpu_buf_cpu(readback);
    for (int i = 0; i < 32 * 32 * 4; i++) g_out[i] = h2f(h[i]);
    g_out_px = g_out;
    rp_draw_reset();
}
// 局末统计行要等于这四个数
static int stats_is(unsigned skip, unsigned up, unsigned red, unsigned off) {
    char want[256];
    snprintf(want, sizeof want, "跳过 %u 次（入口 / 中间层）、顶替 %u 次、报红 %u 次、诊断关不派发 %u 次", skip, up, red, off);
    return log_count(want, 0) == 1;
}
// 区域 [x0,x1)×[y0,y1) 的像素都约等于 rgb（a = 1）；返回不符的像素数
static unsigned region_bad(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, const float rgb[3], float *worst) {
    unsigned bad = 0;
    for (uint32_t y = y0; y < y1; y++) for (uint32_t x = x0; x < x1; x++) {
        const float *p = g_out_px + (y * 32 + x) * 4;
        for (int i = 0; i < 4; i++) {
            const float want = i < 3 ? q16(rgb[i]) : 1.0f, d = fabsf(p[i] - want), tol = fabsf(want) / 1024.0f + 1e-6f;   // 1 个 fp16 ulp
            if (d > tol) { bad++; if (worst && d > *worst) *worst = d; break; }
        }
    }
    return bad;
}
// 区域外（[x0,x1)×[y0,y1) 之外）全 0 的像素数不符计数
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
    nvn_gpu_open_desc open = {.host_device = &device, .app_label = "tensor-standin"};
    GPU(nvn_gpu_open(&open, &err));
    make_textures();
    const float P[4] = {0.6f, -0.3f, 0.25f, 0.4f}, Q[4] = {0.05f, 0.9f, 0.7f, 0.2f}, S[4] = {0.5f, 0.02f, 0.8f, 0.3f};
    // 输入在 fp16 里的值（期望按它算）
    float Pq[4], Qq[4], Sq[4];
    for (int i = 0; i < 4; i++) { Pq[i] = q16(P[i]); Qq[i] = q16(Q[i]); Sq[i] = q16(S[i]); }
    (void)Qq;

    // 1. 中间层：只绑一张贴图 + 一个存储缓冲，没有存储图像 → 计跳过，不取程序、不建管线、不派发，输出图不动
    arm_begin();
    rp_S.tex[5][0] = T_IN;
    bind_ent(NVN_RB_TEX, NVN_GPU_RES_TEX_SAMP, 0); bind_ent(NVN_RB_SBUFQ, NVN_GPU_RES_SSBO, 1);
    fill(T_IN - T_IN, P, NULL, 0, 0, 0, 0);
    dispatch(K_MID);
    arm_end();
    line("中间层跳过", stats_is(1, 0, 0, 0) && n_resolve == 0 && n_cpipe == 0 && n_dispatch == 0 && n_mark == 0 && outside_nonzero(0, 0, 0, 0) == 0 && log_count("带 HMMA 7 条", 0) == 1,
         "期望 跳过 1 / resolve 0 / 建管线 0 / 派发 0 / 记 GPU 写 0 / 输出非 0 像素 0 / 首次识别 INFO 1 → 实际 统计行%s / resolve %u / 建管线 %u / 派发 %u / 记 GPU 写 %u / 输出非 0 像素 %u / 首次识别 INFO %u",
         stats_is(1, 0, 0, 0) ? "相符" : "不符", n_resolve, n_cpipe, n_dispatch, n_mark, outside_nonzero(0, 0, 0, 0), log_count("带 HMMA 7 条", 0));

    // 2. 出口层整张、同域：两张贴图（16x16 的画面 S、面积更大但宽高比不对的 30x12 诱饵 Q）→ 选 16x16，32x32 输出整张 = S，a = 1
    arm_begin();
    rp_S.tex[5][0] = T_DECOY; rp_S.tex[5][1] = T_IN; rp_S.img[5][0] = T_OUT;
    bind_ent(NVN_RB_TEX, NVN_GPU_RES_TEX_SAMP, 0); bind_ent(NVN_RB_TEX, NVN_GPU_RES_TEX_SAMP, 1); bind_ent(NVN_RB_IMG, NVN_GPU_RES_IMAGE, 0);
    fill(T_IN - T_IN, S, NULL, 0, 0, 0, 0); fill(T_DECOY - T_IN, Q, NULL, 0, 0, 0, 0);
    dispatch(K_WHOLE);
    arm_end();
    {
        float worst = 0; const unsigned bad = region_bad(0, 0, 32, 32, Sq, &worst);
        line("出口层整张同域选输入", bad == 0 && stats_is(0, 1, 0, 0) && n_resolve == 0 && n_cpipe == 0 && n_dispatch == 0 && n_mark == 1 && mark_serial == game_tex[T_OUT - T_IN].serial,
             "期望 1024 像素 = (%.6g, %.6g, %.6g, 1) / 顶替 1 / resolve 0 / 建管线 0 / 派发 0 / 记 GPU 写输出图 1 → 实际 不符 %u 像素（最大差 %.3g，左上 %.6g,%.6g,%.6g,%.6g）/ 统计行%s / resolve %u / 建管线 %u / 派发 %u / 记 GPU 写 %u（序号 %llu）",
             Sq[0], Sq[1], Sq[2], bad, (double)worst, g_out[0], g_out[1], g_out[2], g_out[3], stats_is(0, 1, 0, 0) ? "相符" : "不符", n_resolve, n_cpipe, n_dispatch, n_mark, (unsigned long long)mark_serial);
    }

    // 3. 平方族 + 有效区域：一张贴图 + 一张图 + 推常量槽 0。输入左上 8x8 = P、其余 Q；推常量 c[1].xy = (8,8)、c[6].xy = 16x16、c[6].zw = 1/32
    //    → 输入内容 8x8（16 × 1/32 × 16）放大进输出 (8,8) 起 16x16。期望：区域内部 [12,20)² = sq(P)，区域外全 0
    arm_begin();
    rp_S.tex[5][0] = T_IN; rp_S.img[5][0] = T_OUT;
    bind_ent(NVN_RB_TEX, NVN_GPU_RES_TEX_SAMP, 0); bind_ent(NVN_RB_IMG, NVN_GPU_RES_IMAGE, 0); bind_ent(NVN_RB_PUSH, NVN_GPU_RES_UBO, 0);
    {
        uint8_t pc[112]; memset(pc, 0, sizeof pc);
        const int32_t o[2] = {8, 8}, wh[2] = {16, 16}; const float kk[2] = {1.0f / 32.0f, 1.0f / 32.0f};
        memcpy(pc + 16, o, 8); memcpy(pc + 96, wh, 8); memcpy(pc + 104, kk, 8);
        push_compute(0, pc, sizeof pc);
    }
    fill(T_IN - T_IN, P, Q, 0, 0, 8, 8);
    dispatch(K_SQ);
    arm_end();
    {
        const float want[3] = {s2a_tensor_sq_ref(Pq[0]), s2a_tensor_sq_ref(Pq[1]), s2a_tensor_sq_ref(Pq[2])};
        float worst = 0; const unsigned bad = region_bad(12, 12, 20, 20, want, &worst), out = outside_nonzero(8, 8, 24, 24);
        line("平方族有效区域", bad == 0 && out == 0 && stats_is(0, 1, 0, 0) && log_count("有效区域：输入 16x16 里 (0,0) 起的 8x8 → 输出 32x32 的 (8,8) 起 16x16", 0) == 1,
             "期望 内部 64 像素 = sq(P) = (%.6g, %.6g, %.6g, 1)、区域外非 0 像素 0、有效区域 INFO 1 → 实际 内部不符 %u（最大差 %.3g，(15,15) = %.6g,%.6g,%.6g,%.6g）、区域外非 0 %u、统计行%s、有效区域 INFO %u",
             want[0], want[1], want[2], bad, (double)worst, g_out[(15 * 32 + 15) * 4], g_out[(15 * 32 + 15) * 4 + 1], g_out[(15 * 32 + 15) * 4 + 2], g_out[(15 * 32 + 15) * 4 + 3], out,
             stats_is(0, 1, 0, 0) ? "相符" : "不符", log_count("有效区域：输入 16x16 里 (0,0) 起的 8x8 → 输出 32x32 的 (8,8) 起 16x16", 0));
    }

    // 4. sRGB 族 + 分屏族：c[0] = 输入 (8,8) 起 8x8（宽高减一 7,7），c[1] = 输出 (0,0) 起 16x16（15,15）。输入右下 8x8 = S、其余 Q
    //    → 期望：区域内部 [4,12)² = srgb_decode(S)，区域外（x ≥ 16 或 y ≥ 16）全 0
    arm_begin();
    rp_S.tex[5][0] = T_IN; rp_S.img[5][0] = T_OUT;
    bind_ent(NVN_RB_TEX, NVN_GPU_RES_TEX_SAMP, 0); bind_ent(NVN_RB_IMG, NVN_GPU_RES_IMAGE, 0); bind_ent(NVN_RB_PUSH, NVN_GPU_RES_UBO, 2);
    {
        const int32_t pc[8] = {8, 8, 7, 7, 0, 0, 15, 15};
        push_compute(2, pc, sizeof pc);
    }
    fill(T_IN - T_IN, S, Q, 8, 8, 16, 16);
    dispatch(K_SRGB);
    arm_end();
    {
        const float want[3] = {s2a_tensor_srgb_ref(Sq[0]), s2a_tensor_srgb_ref(Sq[1]), s2a_tensor_srgb_ref(Sq[2])};
        float worst = 0; const unsigned bad = region_bad(4, 4, 12, 12, want, &worst), out = outside_nonzero(0, 0, 16, 16);
        line("sRGB 族分屏两块区域", bad == 0 && out == 0 && stats_is(0, 1, 0, 0) && log_count("有效区域：输入 16x16 里 (8,8) 起的 8x8 → 输出 32x32 的 (0,0) 起 16x16", 0) == 1,
             "期望 内部 64 像素 = srgb(S) = (%.6g, %.6g, %.6g, 1)、区域外非 0 像素 0、有效区域 INFO 1 → 实际 内部不符 %u（最大差 %.3g，(7,7) = %.6g,%.6g,%.6g,%.6g）、区域外非 0 %u、统计行%s、有效区域 INFO %u",
             want[0], want[1], want[2], bad, (double)worst, g_out[(7 * 32 + 7) * 4], g_out[(7 * 32 + 7) * 4 + 1], g_out[(7 * 32 + 7) * 4 + 2], g_out[(7 * 32 + 7) * 4 + 3], out,
             stats_is(0, 1, 0, 0) ? "相符" : "不符", log_count("有效区域：输入 16x16 里 (8,8) 起的 8x8 → 输出 32x32 的 (0,0) 起 16x16", 0));
    }

    // 5. 挑不出输入：唯一的贴图 64x64（输出 32x32，放大 < 1）。派发两遍 → 红行 1、报红计数 2、反射只取 1 次、输出图不动
    arm_begin();
    rp_S.tex[5][0] = T_BIG; rp_S.img[5][0] = T_OUT;
    bind_ent(NVN_RB_TEX, NVN_GPU_RES_TEX_SAMP, 0); bind_ent(NVN_RB_IMG, NVN_GPU_RES_IMAGE, 0);
    fill(T_BIG - T_IN, P, NULL, 0, 0, 0, 0);
    dispatch(K_RED); dispatch(K_RED);
    arm_end();
    line("挑不出输入只报一次", log_count("低分辨率画面", 1) == 1 && stats_is(0, 0, 2, 0) && n_reflect == 1 && n_classify == 1 && outside_nonzero(0, 0, 0, 0) == 0 && n_resolve == 0 && n_cpipe == 0,
         "期望 红行 1 / 报红 2 / 取反射 1 / 识别 1 / 输出非 0 像素 0 / resolve 0 / 建管线 0 → 实际 红行 %u / 统计行%s / 取反射 %u / 识别 %u / 输出非 0 像素 %u / resolve %u / 建管线 %u",
         log_count("低分辨率画面", 1), stats_is(0, 0, 2, 0) ? "相符" : "不符", n_reflect, n_classify, outside_nonzero(0, 0, 0, 0), n_resolve, n_cpipe);

    // 6. 诊断关：同第 2 臂的绑定，开关 0 → 不顶替、不取反射，输出图不动，计诊断关 1
    g_flag_standin = 0;
    arm_begin();
    rp_S.tex[5][0] = T_IN; rp_S.img[5][0] = T_OUT;
    bind_ent(NVN_RB_TEX, NVN_GPU_RES_TEX_SAMP, 0); bind_ent(NVN_RB_IMG, NVN_GPU_RES_IMAGE, 0);
    fill(T_IN - T_IN, S, NULL, 0, 0, 0, 0);
    dispatch(K_WHOLE);
    arm_end();
    g_flag_standin = 1;
    line("诊断关", stats_is(0, 0, 0, 1) && n_reflect == 0 && outside_nonzero(0, 0, 0, 0) == 0 && n_resolve == 0 && n_cpipe == 0 && n_dispatch == 0,
         "期望 诊断关 1 / 取反射 0 / 输出非 0 像素 0 / resolve 0 / 建管线 0 / 派发 0 → 实际 统计行%s / 取反射 %u / 输出非 0 像素 %u / resolve %u / 建管线 %u / 派发 %u",
         stats_is(0, 0, 0, 1) ? "相符" : "不符", n_reflect, outside_nonzero(0, 0, 0, 0), n_resolve, n_cpipe, n_dispatch);

    // 7. 负对照：不是网络的程序（hmma = 0）照常走 rp_shader_resolve_compute（替身返回取不到 → 普通路径自己报缺），不顶替
    arm_begin();
    rp_S.tex[5][0] = T_IN; rp_S.img[5][0] = T_OUT;
    dispatch(K_PLAIN);
    arm_end();
    line("非网络程序照常取程序（负对照）", n_resolve == 1 && n_reflect == 0 && g_nlog == 0 && outside_nonzero(0, 0, 0, 0) == 0,
         "期望 resolve 1 / 取反射 0 / tensor 日志 0 行 / 输出非 0 像素 0 → 实际 resolve %u / 取反射 %u / tensor 日志 %u 行 / 输出非 0 像素 %u", n_resolve, n_reflect, g_nlog, outside_nonzero(0, 0, 0, 0));

    rp_buf_reset();
    nvn_gpu_buf_release(readback, NULL, NULL);
    for (int k = 0; k < NT; k++) { nvn_gpu_view_release(host_view[k]); nvn_gpu_tex_release(host_tex[k]); }
    GPU(nvn_gpu_close(S2A_TEST_FENCE_NS, &err));
    REQUIRE(!s2a_vk_device_destroy(&device, 1));
    printf("t_tensor_standin：7 臂，%u 处红\n", failures);
    return failures ? 1 : 0;
}
