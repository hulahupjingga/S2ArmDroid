// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// 图形 LibPack 的存储缓冲窗口补偿：出包库的顶点着色器（翻译器重译、带窗口掩码，见 DshVk.cs StorageWindowContract）
//   → 生产取库合成（libpack_vk.c 按设备对齐 A 固化掩码）→ 生产解析 / 布局（nvk_shader.c）→ 回放绘制核心（rp_draw.c 把 c0 写原始基址 B、
//   存储缓冲窗口从 B & -A 起）→ 真实 rp_buf 镜像 → Vulkan（lavapipe + 校验层，含同步校验）→ 回写客体内存，逐字节比对。
// 着色器（原创合成 Maxwell 指令，见 graphics/tools/direct/tests/dsh_vk/Program.cs WindowFixture）：
//   R4 = [B+0x20]；[B+0x40] = R4；[B+0] = c3[0]。期望字节手算：[B+0] = 0x12345678、[B+0x40] = 初始 [B+0x20]，客体内存其余每个字节不变。
// 对齐档 A = 16 / 64 / 256：设备真对齐 16，其余档位把后端取到的能力改大（描述符偏移取 A 的倍数同样满足真设备的 16）。
//   基址 B = 池内 +0x4000 + A + 余数，余数 ∈ {0, 4, A/2, A-4}：B 的位 A 与位 A/2 都有取值，错的掩码（A/2、2A）总有一档读错地址。
#define main backend_fixture_main
#define __wrap_vkCreateGraphicsPipelines fixture_create_graphics
#define nvn_plat_flag fixture_plat_flag
#define nvn_plat_log fixture_plat_log
#include "t_backend_vk.c"
#undef nvn_plat_log
#undef nvn_plat_flag
#undef __wrap_vkCreateGraphicsPipelines
#undef main
#include <pthread.h>
#include "rp_shader.h"
#include "rp_rec.h"
#include "nvk_session.h"
#include "rp_state.h"
#include "rp_res.h"
#include "rp_exec.h"
#include "replay_pass_barrier_fixture.h"
#include "replay_single_layer_fixture.h"
#include "replay_view_track_fixture.h"
#include "nvn_unimpl.h"
#include "nvn_dirty.h"
#include "direct/compile_request.h"
#include "direct/source_store.h"
#include "direct/s2a_direct.h"
#include "../../../runtime/src/s2a_sha256.h"
#include "direct/jv.h"
#include "dmsh_chain.h"
#include "direct/libpack_vk.h"
#include "nvn_vk_gfx_warm.h"
#include "nvn_vk_driver_cache.h"
#include "nvk_session.h"
#include "nvk_gfx_canon_recipe.h"
#include <stdalign.h>
#include <sys/stat.h>

void rp_buf_reset(void);

static int compile_calls;
static const char *case_dir;
static const char *roll_cache_dir;
static unsigned roll_committed, roll_reused;
static prog_t guest_program; static uint8_t guest_keys[6][8], guest_stages[6];
static p_set_rt target; static tex_t target_tex; static nvn_gpu_view target_view; static nvn_gpu_tex target_tex_backend;
static nvn_gpu_cmd active; static uint64_t serial_no = 1;
static uint32_t profile_align = 16;   // 本局 profile 里的 storageBufferOffsetAlignment（与设备能力一致才放行；用例可故意错开）
int g_s2a_logfd = 2; int s2a_nvn_rast_flip;
uint64_t nvn_ga2ca(uint64_t a) { return a; }
int nvn_dpool_base(const void *p, int tex) { (void)p; (void)tex; return 0; }
const prog_t *nvn_prog_snap_get(uint64_t serial, uint8_t keys[6][8], uint8_t *ok, uint8_t stage[6]) {
    if (serial != guest_program.serial) return NULL;
    memcpy(keys, guest_keys, sizeof guest_keys); memcpy(stage, guest_stages, sizeof guest_stages);
    *ok = (uint8_t)((1u << guest_program.nstage) - 1);
    return &guest_program;
}
static int guest_near_neg1;   // S2A_TEST_ZREMAP_WINDOW：客体按 near = -w（深度闸），无 DCC 时取库要 VS 深度重映射
int rp_depth_zero(void) { return guest_near_neg1 ? 0 : !g_dev.depth_clip_control_enabled; }
int rp_origin_lower_left(void) { return 0; }
void rp_perf_add(int index, uint64_t value) { (void)index; (void)value; }
int rp_sub_defer(void (*fn)(void *arg, int ok), void *arg) { (void)fn; (void)arg; return 0; }   // rp_exec.c 的替身：本夹具不录提交，同真实现「没有当前提交返回 0」（池表写回登记具名跳过）
uint64_t rp_frame(void) { return 1; }
uint64_t rp_seg_serial(void) { return serial_no; }
uint64_t rp_sub_serial(void) { return serial_no; }
uint64_t rp_sub_fence(void) { return 1; }
int rp_fence_done(uint64_t f) { (void)f; return 1; }
void rp_occl_draw(nvn_gpu_cmd c) { (void)c; }
// 客体内存池：整块 guest[]（真实 rp_buf 据此建镜像、同步页、回写）
enum { GUEST_BYTES = 0x8000, UBO_OFF = 0x1000, SB_BASE = 0x4000, SB_BOUND = 0x100 };
static alignas(4096) unsigned char guest[GUEST_BYTES];
int rp_pool_find(uint64_t a, uint64_t n, const uint8_t **m, uint64_t *s) {
    const uint64_t base = (uint64_t)(uintptr_t)guest;
    if (a < base || n > sizeof guest || a - base > sizeof guest - n) return 0;
    if (m) *m = guest;
    if (s) *s = sizeof guest;
    return 1;
}
static uint64_t wkey[4], wid[4]; static int nw;
int rp_post_gpu_write(uint64_t a, uint64_t n) {
    if (nw >= 4) return 0;
    wid[nw] = rp_buf_gpu_write_note(a, n, &wkey[nw]);
    if (!wid[nw]) return 0;
    nw++; return 1;
}
// 不受写跟踪的池：每次解析都重新同步 CPU 页，真实 rp_buf 的「显卡写过未回写」排除负责保护
size_t nvn_dirty_page_size(void) { return 4096; }
uint64_t nvn_dirty_now(void) { return 1; }
uint64_t nvn_dirty_mapping_generation(void) { return 1; }
int nvn_dirty_tracking_unreliable(void) { return 1; }
const void *nvn_dirty_span(const void *a, size_t n) { (void)a; (void)n; return NULL; }
long nvn_dirty_page_gens(const void *s, const void *a, size_t l, uint64_t *g, size_t n) { (void)s; (void)a; (void)l; (void)g; (void)n; return -1; }
int nvn_dirty_log_open(const void *s, uint64_t *i, uint64_t *c) { (void)s; (void)i; (void)c; return 0; }
int nvn_dirty_log_read(const void *s, uint64_t i, uint64_t *c, void (*f)(void *, uintptr_t, uintptr_t), void *u) { (void)s; (void)i; (void)c; (void)f; (void)u; return 0; }
int nvn_dirty_page_armed(const void *s, const void *a) { (void)s; (void)a; return 0; }
void nvn_dirty_protect(const void *a, size_t n) { (void)a; (void)n; }
#include "replay_single_page_fixture.h"
// 独立夹具没有平台抓帧目录。
const char *nvn_plat_dir(int which) { (void)which; return NULL; }
void rp_view_pin_begin(void) {}
void rp_view_pin_end(void) {}
nvn_gpu_view rp_view_by_id(int id, nvn_gpu_cmd c, tex_t *t) { (void)id; (void)c; if (t) memset(t, 0, sizeof *t); return NULL; }
nvn_gpu_view rp_view_for(const tex_t *t, const view_t *v, nvn_gpu_cmd c) { (void)t; (void)v; (void)c; return NULL; }
nvn_gpu_view rp_view_for_plain(const tex_t *t, const view_t *v, nvn_gpu_cmd c) { (void)t; (void)v; (void)c; return NULL; }   // rp_tensor.inc 的出口层落地视图：本夹具没有张量核网络程序，走不到
uint32_t rp_storage_srgb_alias(uint32_t f) { (void)f; return 0; }
nvn_gpu_view rp_view_by_id_decl(int id, uint8_t tt, uint8_t cls, int elem, nvn_gpu_cmd c, tex_t *t) { (void)id; (void)tt; (void)cls; (void)elem; (void)c; if (t) memset(t, 0, sizeof *t); return NULL; }
nvn_gpu_view rp_view_by_ubo_handle_decl(int i, uint8_t t, uint8_t k, nvn_gpu_cmd c, tex_t *o) { return rp_view_by_id_decl(i, t, k, 0, c, o); }
void rp_decl_probe_begin(void) {} int rp_decl_probe_end(void) { return 0; }
nvn_gpu_pool_table rp_pool_table(nvn_gpu_cmd c, int samp, int base, uint32_t n, uint8_t dtt, uint8_t dcls, const char **why) { (void)c; (void)samp; (void)base; (void)n; (void)dtt; (void)dcls; if (why) *why = "pool_table_unresolved"; return NULL; }
nvn_gpu_buf rp_pool_mark_buf(void){return NULL;} void rp_pool_unmarked_note(void){}   // 本夹具不出整池数组：已读标记缓冲没有
nvn_gpu_samp rp_sampler_for_query(void) { return NULL; }
nvn_gpu_samp rp_samp_by_id(int id) { (void)id; return NULL; }
nvn_gpu_samp rp_samp_for_tex(int sid, int tid) { (void)tid; return rp_samp_by_id(sid); }
nvn_gpu_samp rp_samp_or_default(int sid, int tid) { return rp_samp_for_tex(sid, tid); }   // 同 rp_samp_for_tex：替身不给默认采样器（产品 rp_res.c 没登记的号绑默认采样器）
nvn_gpu_samp rp_samp_for_const_handle(int sid, int tid, int pb, int pn) { (void)pb; (void)pn; return rp_samp_for_tex(sid, tid); }
uint32_t rp_fmt_caps(uint32_t f) { return nvn_gpu_format_caps(f); }
int rp_tex_snap_by_id(int id, tex_t *t, view_t *v, int *h) { (void)id; (void)t; (void)v; (void)h; return 0; }
uint64_t rp_tex_reg_gen(void) { return 1; }
int rp_pool_max_id(int samp, int base, int n, enum rp_pool_query query) {
    (void)samp; (void)base; (void)n; (void)query;
    return -1;
}
uint64_t rp_tex_fact_sig(const uint64_t *h, int n, int b, int count) { (void)h; (void)n; (void)b; return (uint64_t)count; }
void rp_tex_mark_gpu_written(const tex_t *t) { (void)t; }
int rp_tex_debug_state(uint64_t s) { (void)s; return 0; }
nvn_gpu_tex rp_tex_backend_by_serial(uint64_t s) { (void)s; return NULL; }
const p_set_rt *rp_pass_target(void) { return &target; }
int rp_pass_slot_attached(int i) { return i == 0; }
void rp_pass_slot_size(int i, uint32_t *w, uint32_t *h) { (void)i; *w = *h = 4; }
void rp_pass_noatt_size(uint32_t *w, uint32_t *h) { (void)w; (void)h; }
void rp_pass_note_draw(int d) { (void)d; }
void rp_pass_want_layered(nvn_gpu_cmd c, int layered) { (void)c; (void)layered; }
void rp_pass_prepare_draw(nvn_gpu_cmd c, uint32_t color_write_mask) { (void)c; (void)color_write_mask; }
void rp_pass_force_feedback(void) {}   // 高级混合每笔强制重拍（rp_draw.c）：本夹具不链 rp_pass.c，同 rp_pass_prepare_draw 补桩
void rp_pass_land_reads(nvn_gpu_cmd c, const rp_pass_read *reads, int n) { (void)c; (void)reads; (void)n; }
int rp_pass_parked(void) { return 0; }
static int pass_open;
static void pass_begin_now(nvn_gpu_cmd c) {
    nvn_gpu_pass_desc pass = {0}; pass.ncolor = 1; pass.color[0].view = target_view;
    pass.color[0].load = NVN_GPU_LOAD_CLEAR; pass.color[0].store = NVN_GPU_STORE_STORE;
    pass.w = pass.h = 4; pass.layers = 1; nvn_gpu_pass_begin(c, &pass); pass_open = 1;
}
int rp_pass_begin(nvn_gpu_cmd c) { if (!pass_open) pass_begin_now(c); return 1; }
void rp_pass_flush(nvn_gpu_cmd c) { if (pass_open) { nvn_gpu_pass_end(c); pass_open = 0; } }
void rp_pass_flush_for(nvn_gpu_cmd c,const tex_t*const*texs,int ntex,const uint64_t*spans,int nspan,const rp_pass_read*reads,int nread){(void)texs;(void)ntex;(void)spans;(void)nspan;(void)reads;(void)nread;rp_pass_flush(c);}   // 替身：按资源落地不在这里测，一律整体落地（同旧行为）
nvn_gpu_cmd rp_xfer_cmd(uint64_t *last) { rp_pass_flush(active); *last = serial_no; return active; }

static char profile_json[320];
int s2a_direct_provider_compile_context(struct s2a_direct_compile_context *c) {
    memset(c, 0, sizeof *c); c->session = 4; c->generation = 6; c->direct_abi = 1;
    snprintf(profile_json, sizeof profile_json, "{\"schema\":\"s2a-direct-profile-v1\",\"profileHash\":\"sha256-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\",\"capabilities\":{\"storageBufferOffsetAlignment\":%u,\"supportsGeometryShader\":%s,\"reduceShaderPrecision\":false}}",
             profile_align, g_dev.core_features.geometryShader ? "true" : "false");
    c->profile_json = profile_json; c->profile_bytes = strlen(profile_json);
    c->profile_hash = "sha256-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";   // 同 profile_json 里的 profileHash（计算请求核二者一致）
    c->translator_closure = "libpack-ssbo-window-test"; c->storage_buffer_offset_alignment = (uint32_t)g_dev.properties.limits.minStorageBufferOffsetAlignment; return 0;
}
// 现编不该被走到：出库命中不会现编；出库拒后的退路调用次数就是证据。
static int32_t compiled_result(uint64_t session, uint64_t generation, s2a_direct_bytes req, s2a_direct_emit_fn emit, void *sink) {
    (void)session; (void)generation; (void)req; (void)emit; (void)sink; compile_calls++; return -1;
}
s2a_direct_compile_fn s2a_direct_bound_compile_any(void) { return compiled_result; }

static void put32(uint8_t *p, uint32_t n) { p[0] = n; p[1] = n >> 8; p[2] = n >> 16; p[3] = n >> 24; }
static void put64(uint8_t *p, uint64_t n) { put32(p, (uint32_t)n); put32(p + 4, (uint32_t)(n >> 32)); }
struct rec { uint64_t key; uint8_t kind; const uint8_t *d; size_t n; };
static int rec_cmp(const void *a, const void *b) {
    const struct rec *x = a, *y = b;
    return x->key != y->key ? (x->key < y->key ? -1 : 1) : (int)x->kind - (int)y->kind;
}
static int write_container(const char *dir, struct rec *r, int n) {
    qsort(r, (size_t)n, sizeof *r, rec_cmp);
    char path[1200]; snprintf(path, sizeof path, "%s/lib.000.pak", dir);
    FILE *f = fopen(path, "wb"); if (!f) return -1;
    uint64_t off[8], at = 0;
    for (int i = 0; i < n; i++) { off[i] = at; if (fwrite(r[i].d, 1, r[i].n, f) != r[i].n) { fclose(f); return -1; } at += r[i].n; }
    if (fclose(f)) return -1;
    uint8_t idx[64 + 24 * 8]; memset(idx, 0, sizeof idx);
    memcpy(idx, "S2ALIB\0\0", 8); put32(idx + 8, 1); put32(idx + 12, (uint32_t)n); put32(idx + 16, 1);
    memcpy(idx + 24, DMSH_CHAIN, 12); put64(idx + 48, at);
    for (int i = 0; i < n; i++) {
        uint8_t *p = idx + 64 + 24 * i;
        put64(p, r[i].key); p[8] = r[i].kind; put32(p + 12, (uint32_t)r[i].n); put64(p + 16, off[i]);
    }
    snprintf(path, sizeof path, "%s/lib.idx", dir);
    f = fopen(path, "wb"); if (!f) return -1;
    if (fwrite(idx, 1, 64 + 24 * (size_t)n, f) != 64 + 24 * (size_t)n) { fclose(f); return -1; }
    return fclose(f) ? -1 : 0;
}
static uint64_t key64(const uint8_t k[8]) { uint64_t v = 0; for (int i = 0; i < 8; i++) v = v << 8 | k[i]; return v; }

enum { V_WINDOW, V_OLD_ABI, V_BAD_MASK_ID, V_CANON_FIXTURE };   // 库里的顶点段：带窗口合同 / 旧库（无合同）/ 掩码 id 指不到常量
struct vsrc { char *json; uint8_t *spv; size_t spv_n; char key[17]; };   // 翻译器出的顶点段（_b.json / _b.spv）与它原来的程序键
static struct vsrc syn, psrc, csrc;
static struct vsrc gs_vs, gsrc[3];
static const int gs_topologies[3] = {0, 1, 3};   // LibPack InputTopology：点、线、三角
static const int gs_prims[3] = {NVN_DRAW_PRIMITIVE_POINTS, NVN_DRAW_PRIMITIVE_LINES, NVN_DRAW_PRIMITIVE_TRIANGLES};
static uint8_t *fs_spv, *vs_triv_spv, *fs_unmatched_spv;
static size_t fs_n, vs_triv_n, fs_unmatched_n;
static const char canon_unmatched_key[] = "0000000000000001";
static const char canon_fallback_key[] = "0000000000000002";
// 判据用的不变量：读回夹具里每个字都是 xorshift 出来的伪随机数，撞上期望值的概率 2^-32
static uint32_t rng = 0x9e3779b9u;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }
static void word_put(uint64_t off, uint32_t v) { memcpy(guest + off, &v, 4); }

static int load_vsrc(struct vsrc *v, const char *dir, const char *keyfile, const char *suffix) {
    char path[1100]; size_t n = 0;
    snprintf(path, sizeof path, "%s/%s", dir, keyfile); uint8_t *k = read_file(path, &n);
    if (!k || n != 16) return -1;
    memcpy(v->key, k, 16); v->key[16] = 0; free(k);
    snprintf(path, sizeof path, "%s/%s%s.json", dir, v->key, suffix); uint8_t *js = read_file(path, &n);
    if (!js) return -1;
    v->json = malloc(n + 1); memcpy(v->json, js, n); v->json[n] = 0; free(js);
    snprintf(path, sizeof path, "%s/%s%s.spv", dir, v->key, suffix); v->spv = read_file(path, &v->spv_n);
    return v->spv ? 0 : -1;
}
// 写一份顶点、片元及可选几何阶段的出包库，设成本局的资源根。
static void make_library(const char *tag, const struct vsrc *v, int variant, int gs) {
    char root[1024], dir[1100];
    snprintf(root, sizeof root, "%s/%s%s", case_dir, variant == V_CANON_FIXTURE ? "" : "lp-", tag);
    mkdir(root, 0700);
    snprintf(dir, sizeof dir, "%s/shaders", root); mkdir(dir, 0700);
    snprintf(dir, sizeof dir, "%s/shaders/direct", root); mkdir(dir, 0700);
    snprintf(dir, sizeof dir, "%s/shaders/direct/b-%s-vk", root, DMSH_CHAIN); mkdir(dir, 0700);
    char hx[3][17], jfs[256];
    for (int s = 0; s < 3; s++) for (int b = 0; b < 8; b++) snprintf(hx[s] + 2 * b, 3, "%02x", guest_keys[s][b]);
    const int stage = gs >= 0 ? 2 : 0;
    char *jvs = malloc(strlen(v->json) + 32); strcpy(jvs, v->json);
    for (char *p = jvs; (p = strstr(p, v->key)); p += 16) memcpy(p, hx[stage], 16);   // 同长度：原键换成本夹具的程序键
    if (variant == V_OLD_ABI) { char *p = strstr(jvs, ",\"ssbo_window_abi\""); CHECK(p != NULL, "%s: window fields present in template", tag); if (p) strcpy(p, "}"); }
    if (variant == V_BAD_MASK_ID) { char *p = strstr(jvs, "\"ssbo_window_mask\":"); CHECK(p != NULL, "%s: mask field present in template", tag); if (p) strcpy(p, "\"ssbo_window_mask\":99999}"); }
    snprintf(jfs, sizeof jfs, "{\"stage\":\"ps\",\"dm_ctl\":\"%s\",\"bindings\":[],\"ssbo_window_abi\":1}", hx[1]);
    const int t = gs >= 0 ? gs_topologies[gs] : 0;
    struct rec r[8] = {
        {key64(guest_keys[stage]), gs >= 0 ? 112 + t : 1, (const uint8_t *)jvs, strlen(jvs)},
        {key64(guest_keys[stage]), gs >= 0 ? 120 + t : 52, v->spv, v->spv_n},
        {key64(guest_keys[1]), 1, (const uint8_t *)jfs, strlen(jfs)}, {key64(guest_keys[1]), 52, fs_spv, fs_n},
    };
    char *other_vs_json = NULL, unmatched_json[256];
    int nrec = 4;
    if (gs >= 0) {
        other_vs_json = strdup(gs_vs.json);
        for (char *p = other_vs_json; (p = strstr(p, gs_vs.key)); p += 16) memcpy(p, hx[0], 16);
        r[4] = (struct rec){key64(guest_keys[0]), 1, (const uint8_t *)other_vs_json, strlen(other_vs_json)};
        r[5] = (struct rec){key64(guest_keys[0]), 52, gs_vs.spv, gs_vs.spv_n};
        nrec = 6;
    } else if (variant == V_CANON_FIXTURE) {
        snprintf(unmatched_json, sizeof unmatched_json,
                 "{\"stage\":\"ps\",\"dm_ctl\":\"%s\",\"bindings\":[]}", canon_unmatched_key);
        r[4] = (struct rec){1, 1, (const uint8_t *)unmatched_json, strlen(unmatched_json)};
        r[5] = (struct rec){1, 52, fs_unmatched_spv, fs_unmatched_n};
        other_vs_json = strdup(syn.json);
        for (char *p = other_vs_json; (p = strstr(p, syn.key)); p += 16) memcpy(p, canon_fallback_key, 16);
        r[6] = (struct rec){2, 1, (const uint8_t *)other_vs_json, strlen(other_vs_json)};
        r[7] = (struct rec){2, 52, syn.spv, syn.spv_n};
        nrec = 8;
    }
    CHECK(write_container(dir, r, nrec) == 0, "%s: library container written", tag);
    free(jvs);
    free(other_vs_json);
    setenv("S2A_SHADER_REVISION_ROOT", root, 1); unsetenv("S2A_DIRECT_CACHE_DIR");
}
// 能力要在开后端之前改：fill_caps 在 open 时取一次
static int open_session(const char *tag, uint32_t dev_align, uint32_t prof_align) {
    g_dev.properties.limits.minStorageBufferOffsetAlignment = dev_align; profile_align = prof_align;
    memset(&g_desc, 0, sizeof g_desc); g_desc.host_device = &g_dev; g_desc.app_label = "libpack-ssbo-window";
    g_desc.cache_dir = roll_cache_dir;
    const int opened = open_backend(); CHECK(opened, "%s: backend open", tag); if (!opened) return 0;
    nvn_gpu_tex tex = make_tex(4, 4, NVN_FORMAT_RGBA8, NVN_GPU_TEX_RENDER); target_view = make_view(tex); target_tex_backend = tex;
    memset(&target_tex, 0, sizeof target_tex); target_tex.d.target = NVN_TEXTURE_TARGET_2D; target_tex.d.format = NVN_FORMAT_RGBA8;
    target_tex.d.width = target_tex.d.height = 4; target_tex.d.depth = 1; target_tex.d.levels = 1; target_tex.serial = 7;
    memset(&target, 0, sizeof target); target.n = 1; target.color[0] = &target_tex;
    return 1;
}
static void close_session(const char *tag) {
    nvn_gpu_err e = {0};
    rp_shader_reset();   // 本会话载入的着色器必须在关会话之前放掉：留到下一个用例再放就是在别的后端上销毁旧句柄
    nvn_gpu_view_release(target_view); nvn_gpu_tex_release(target_tex_backend);
    rp_buf_reset(); rp_draw_reset();
    CHECK(OK(nvn_gpu_close(S2A_TEST_FENCE_NS, &e)), "%s: close session", tag);
}
static void bind_program(const char *tag, int geometry) {
    rp_buf_reset(); rp_draw_reset(); rp_shader_reset(); rp_state_reset(); nw = 0;
    guest_program.serial++; serial_no++;
    guest_program.nstage = geometry ? 3 : 2;
    p_bind_program_id bind = {&guest_program, guest_program.serial, geometry ? 0x7 : 0x3, 0};
    CHECK(rp_state_op(OP_BIND_PROGRAM, &bind, sizeof bind + 8), "%s: OP_BIND_PROGRAM accepted", tag);
    dpool_t tp = {0}, sp = {0}; tp.n = 7; sp.n = 9; p_set_pool t = {&tp}, s = {&sp};
    CHECK(rp_state_op(OP_SET_TEX_POOL, &t, sizeof t) && rp_state_op(OP_SET_SAMP_POOL, &s, sizeof s), "%s: descriptor pools accepted", tag);
}
// 一笔绘制 + 提交 + 回写落地；pixels 非空时同时读回 4×4 颜色目标
static int draw_and_land(const char *tag, uint8_t *pixels, int prim, int count) {
    uint64_t d0 = 0, k0 = 0; rp_draw_stats(&d0, &k0);
    nvn_gpu_buf rb = make_buf(64, NVN_GPU_MEM_SHARED, NULL); memset(buf_cpu(rb), 0xEE, 64);
    active = begin_cmd(); p_draw draw = {0}; draw.prim = prim; draw.count = count; draw.instances = 1;
    rp_draw(active, &draw, NULL, &draw);
    uint64_t d1 = 0, k1 = 0; rp_draw_stats(&d1, &k1);
    nvn_gpu_err e = {0};
    if (d1 - d0 == 1) {
        static uint64_t fence_no; rp_pass_flush(active);
        if (pixels) nvn_gpu_copy_tex_buf(active, target_tex_backend, 0, 0, NULL, rb, 0, 16, 64);
        nvn_gpu_rc rc = nvn_gpu_cmd_commit(active, ++fence_no, on_done, NULL, &e); CHECK(OK(rc), "%s: commit %d %s", tag, rc.code, e.why);
        rc = nvn_gpu_fence_wait(fence_no, S2A_TEST_FENCE_NS, &e); CHECK(OK(rc), "%s: wait %d %s", tag, rc.code, e.why);
        for (int k = 0; k < nw; k++) rp_buf_gpu_write_land(wkey[k], wid[k], 1);
        if (pixels) memcpy(pixels, buf_cpu(rb), 64);
    } else { rp_pass_flush(active); nvn_gpu_cmd_abort(active); }
    nvn_gpu_buf_release(rb, NULL, NULL);
    return d1 - d0 == 1 && k1 - k0 == 0;
}

struct result { int drew, hit, rej, mismatches; };
// 一个用例：设备对齐 A（真设备 16，其余档改能力）、基址 B = SB_BASE + A + rem；variant 选库里顶点段的合同形态。
static struct result run_case(const char *tag, uint32_t dev_align, uint32_t prof_align, uint32_t rem, int variant, int gs) {
    struct result res = {0};
    if (!open_session(tag, dev_align, prof_align)) return res;
    make_library(tag, gs >= 0 ? &gsrc[gs] : &syn, variant, gs);
    // 客体内存：基址附近整片是伪随机，窗口前缀、目标字、邻居字互不相同
    const uint64_t B_off = SB_BASE + dev_align + rem, gbase = (uint64_t)(uintptr_t)guest, B = gbase + B_off;
    for (unsigned i = 0; i < GUEST_BYTES; i += 4) word_put(i, rnd());
    const uint32_t src_val = 0xCAFEF00Du, ubo_val = 0x12345678u;
    word_put(B_off + 0x20, src_val); word_put(UBO_OFF, ubo_val);
    static uint8_t expect[GUEST_BYTES]; memcpy(expect, guest, sizeof expect);
    memcpy(expect + B_off + 0x40, &src_val, 4); memcpy(expect + B_off + 0, &ubo_val, 4);
    if (gs >= 0) memcpy(expect + B_off + 0x80, guest + B_off + 0x30, 16);

    bind_program(tag, gs >= 0);
    const int stage = gs >= 0 ? NVN_SHADER_STAGE_GEOMETRY : NVN_SHADER_STAGE_VERTEX;
    p_bind_buf ubo = {stage, 0, gbase + UBO_OFF, 16}, ssbo = {stage, 0, B, SB_BOUND};
    CHECK(rp_state_op(OP_BIND_UBO, &ubo, sizeof ubo) && rp_state_op(OP_BIND_SSBO, &ssbo, sizeof ssbo), "%s: stage %d UBO 0 / SSBO 0 bound", tag, stage);
    const uint64_t h0 = s2a_libpack_hits(), j0 = s2a_libpack_rejects();
    res.drew = draw_and_land(tag, NULL, gs >= 0 ? gs_prims[gs] : NVN_DRAW_PRIMITIVE_TRIANGLES, gs >= 0 ? gs + 1 : 3);
    res.hit = (int)(s2a_libpack_hits() - h0); res.rej = (int)(s2a_libpack_rejects() - j0);
    if (res.drew) {
        // 回写只登记游戏绑的那一段 [B, B + 0x100)：段内逐字节比对，段外保持随机初值（不由 GPU 回写，也不该被改）
        for (unsigned i = 0; i < GUEST_BYTES; i++) if (guest[i] != expect[i]) {
            if (res.mismatches < 6) printf("  %s: byte %#x (B%+d) got %02x want %02x\n", tag, i, (int)i - (int)B_off, guest[i], expect[i]);
            res.mismatches++;
        }
    }
    close_session(tag);
    return res;
}

// 片元阶段的窗口读回：库 = 无输入的全屏三角形顶点段（abi 1、无存储缓冲）+ 合成片元段（两个存储缓冲槽，32 位 / 128 位读写）。
//   [B0+0x40] = [B0+0x20]；[B0+0x80..0x8f] = [B0+0x30..0x3f]；[B0+0] = c3[0]；[B1+0x20] = [B1+0x10]。两个缓冲各有各的基址余数。
static void make_library_ps(const char *tag, const struct vsrc *fsv) {
    char root[1024], dir[1100];
    snprintf(root, sizeof root, "%s/lp-%s", case_dir, tag); mkdir(root, 0700);
    snprintf(dir, sizeof dir, "%s/shaders", root); mkdir(dir, 0700);
    snprintf(dir, sizeof dir, "%s/shaders/direct", root); mkdir(dir, 0700);
    snprintf(dir, sizeof dir, "%s/shaders/direct/b-%s-vk", root, DMSH_CHAIN); mkdir(dir, 0700);
    char hx[2][17], jvs[256];
    for (int s = 0; s < 2; s++) for (int b = 0; b < 8; b++) snprintf(hx[s] + 2 * b, 3, "%02x", guest_keys[s][b]);
    snprintf(jvs, sizeof jvs, "{\"stage\":\"vs\",\"dm_ctl\":\"%s\",\"bindings\":[],\"ssbo_window_abi\":1}", hx[0]);
    char *jfs = malloc(strlen(fsv->json) + 32); strcpy(jfs, fsv->json);
    for (char *p = jfs; (p = strstr(p, fsv->key)); p += 16) memcpy(p, hx[1], 16);
    struct rec r[4] = {
        {key64(guest_keys[0]), 1, (const uint8_t *)jvs, strlen(jvs)}, {key64(guest_keys[0]), 52, vs_triv_spv, vs_triv_n},
        {key64(guest_keys[1]), 1, (const uint8_t *)jfs, strlen(jfs)}, {key64(guest_keys[1]), 52, fsv->spv, fsv->spv_n},
    };
    CHECK(write_container(dir, r, 4) == 0, "%s: library container written", tag);
    free(jfs);
    setenv("S2A_SHADER_REVISION_ROOT", root, 1); unsetenv("S2A_DIRECT_CACHE_DIR");
}
static char prep_summary[2048];
static unsigned prep_summaries;
static struct result run_ps_case(const char *tag, uint32_t dev_align, uint32_t rem0, uint32_t rem1, int prep_mode) {
    struct result res = {0};
    if (!open_session(tag, dev_align, dev_align)) return res;
    make_library_ps(tag, &psrc);
    const uint64_t B0_off = SB_BASE + dev_align + rem0, B1_off = SB_BASE + 0x1000 + dev_align + rem1, gbase = (uint64_t)(uintptr_t)guest;
    for (unsigned i = 0; i < GUEST_BYTES; i += 4) word_put(i, rnd());
    const uint32_t src0 = 0xCAFEF00Du, src1 = 0xFEEDBEEFu, ubo_val = 0x12345678u;
    word_put(B0_off + 0x20, src0); word_put(B1_off + 0x10, src1); word_put(UBO_OFF, ubo_val);
    static uint8_t expect[GUEST_BYTES]; memcpy(expect, guest, sizeof expect);
    memcpy(expect + B0_off + 0x40, &src0, 4); memcpy(expect + B0_off + 0, &ubo_val, 4);
    memcpy(expect + B0_off + 0x80, guest + B0_off + 0x30, 16);   // 128 位：四个相邻的随机字原样搬
    memcpy(expect + B1_off + 0x20, &src1, 4);

    bind_program(tag, 0);
    if (prep_mode >= 0) CHECK(!nvk_shader_open(), "%s: shader session open", tag);
    p_bind_buf ubo = {1, 0, gbase + UBO_OFF, 16}, s0 = {1, 0, gbase + B0_off, SB_BOUND}, s1 = {1, 1, gbase + B1_off, SB_BOUND};   // 片元阶段（NVN 阶段 1）
    CHECK(rp_state_op(OP_BIND_UBO, &ubo, sizeof ubo) && rp_state_op(OP_BIND_SSBO, &s0, sizeof s0) && rp_state_op(OP_BIND_SSBO, &s1, sizeof s1), "%s: FS UBO 0 / SSBO 0, 1 bound", tag);
    rp_S.color.logic_op = 3; rp_S.chmask.mask = 15; rp_S.poly.mode = NVN_POLYGON_MODE_FILL;
    const uint64_t h0 = s2a_libpack_hits(), j0 = s2a_libpack_rejects();
    uint8_t pixels[64] = {0};
    res.drew = draw_and_land(tag, pixels, NVN_DRAW_PRIMITIVE_TRIANGLES, 3);
    if (res.drew) {
        int good = 1;
        for (unsigned i = 0; i < sizeof pixels; i += 4)
            good &= pixels[i] == 255 && abs((int)pixels[i + 1] - 128) <= 1 &&
                pixels[i + 2] == 0 && pixels[i + 3] == 255;
        CHECK(good, "%s FS produces the expected RGBA pixels", tag);
    }
    if (prep_mode >= 0 && res.drew) {
        uint8_t next_pixels[64] = {0};
        nw = 0;
        rp_rec_init(rp_rec_current());
        rp_S.tex_pool_n++;   // New identity with the same statically bound program and sources.
        rp_S.chmask.mask = 7;
        const int drew = draw_and_land(tag, next_pixels, NVN_DRAW_PRIMITIVE_TRIANGLES, 3);
        int pixels_ok = 1;
        for (unsigned i = 0; i < sizeof pixels; i += 4)
            pixels_ok &= !memcmp(next_pixels + i, pixels + i, 3) && next_pixels[i + 3] == 0;
        CHECK(drew && pixels_ok, "%s: second draw preserves RGB and leaves masked alpha at clear value", tag);
        res.drew &= drew;
        nvk_shader_stop();
        const char *wanted = prep_mode ? "fg_parse=1 fg_load=2 fg_admitted=2" : "fg_parse=2 fg_load=4 fg_admitted=2";
        CHECK(prep_summaries == 1 && strstr(prep_summary, wanted), "%s: %s in final shader readout (%s)", tag, wanted, prep_summary);
    }
    // The JSON/prepare memo does not increment the container hit counter again.
    res.hit = (int)(s2a_libpack_hits() - h0); res.rej = (int)(s2a_libpack_rejects() - j0);
    if (res.drew) {
        for (unsigned i = 0; i < GUEST_BYTES; i++) if (guest[i] != expect[i]) {
            if (res.mismatches < 6) printf("  %s: byte %#x (B0%+d B1%+d) got %02x want %02x\n", tag, i, (int)i - (int)B0_off, (int)i - (int)B1_off, guest[i], expect[i]);
            res.mismatches++;
        }
    }
    close_session(tag);
    return res;
}

// 计算阶段：库 = 单个计算段（abi 1 + 掩码）。[B+0x40] = [B+0x20]；[B+0x80..0x8f] = [B+0x30..0x3f]（128 位）；[B+0] = c3[0]。
static void make_library_cs(const char *tag, const struct vsrc *cs, int variant) {
    char root[1024], dir[1100];
    snprintf(root, sizeof root, "%s/lp-%s", case_dir, tag); mkdir(root, 0700);
    snprintf(dir, sizeof dir, "%s/shaders", root); mkdir(dir, 0700);
    snprintf(dir, sizeof dir, "%s/shaders/direct", root); mkdir(dir, 0700);
    snprintf(dir, sizeof dir, "%s/shaders/direct/b-%s-vk", root, DMSH_CHAIN); mkdir(dir, 0700);
    char hx[17];
    for (int b = 0; b < 8; b++) snprintf(hx + 2 * b, 3, "%02x", guest_keys[0][b]);
    char *jcs = malloc(strlen(cs->json) + 32); strcpy(jcs, cs->json);
    for (char *p = jcs; (p = strstr(p, cs->key)); p += 16) memcpy(p, hx, 16);
    if (variant == V_OLD_ABI) { char *p = strstr(jcs, ",\"ssbo_window_abi\""); CHECK(p != NULL, "%s: window fields present in template", tag); if (p) strcpy(p, "}"); }
    struct rec r[2] = { {key64(guest_keys[0]), 1, (const uint8_t *)jcs, strlen(jcs)}, {key64(guest_keys[0]), 52, cs->spv, cs->spv_n} };
    CHECK(write_container(dir, r, 2) == 0, "%s: library container written", tag);
    free(jcs);
    setenv("S2A_SHADER_REVISION_ROOT", root, 1); unsetenv("S2A_DIRECT_CACHE_DIR");
}
static struct result run_cs_case(const char *tag, uint32_t dev_align, uint32_t rem, int variant) {
    struct result res = {0};
    if (!open_session(tag, dev_align, dev_align)) return res;
    make_library_cs(tag, &csrc, variant);
    const uint64_t B_off = SB_BASE + dev_align + rem, gbase = (uint64_t)(uintptr_t)guest;
    for (unsigned i = 0; i < GUEST_BYTES; i += 4) word_put(i, rnd());
    const uint32_t src0 = 0xCAFEF00Du, ubo_val = 0x12345678u;
    word_put(B_off + 0x20, src0); word_put(UBO_OFF, ubo_val);
    static uint8_t expect[GUEST_BYTES]; memcpy(expect, guest, sizeof expect);
    memcpy(expect + B_off + 0x40, &src0, 4); memcpy(expect + B_off + 0, &ubo_val, 4);
    memcpy(expect + B_off + 0x80, guest + B_off + 0x30, 16);
    const uint32_t before_atomic = 0x10203040u, after_atomic = 0x10203047u;
    word_put(B_off + 0x90, before_atomic);
    memcpy(expect + B_off + 0x90, &after_atomic, 4);
    memcpy(expect + B_off + 0xa0, &before_atomic, 4);

    bind_program(tag, 0);
    memcpy(rp_S.skey[5], guest_keys[0], 8); rp_S.skey_ok |= 1u << 5;   // 计算阶段的程序键（生产解析按它取库）
    p_bind_buf ubo = {5, 0, gbase + UBO_OFF, 16}, s0 = {5, 0, gbase + B_off, SB_BOUND};   // NVN 阶段 5 = 计算
    CHECK(rp_state_op(OP_BIND_UBO, &ubo, sizeof ubo) && rp_state_op(OP_BIND_SSBO, &s0, sizeof s0), "%s: CS UBO 0 / SSBO 0 bound", tag);
    const uint64_t h0 = s2a_libpack_hits(), j0 = s2a_libpack_rejects();
    active = begin_cmd();
    p_dispatch dp = {0}; dp.x = dp.y = dp.z = 1;
    rp_dispatch(active, &dp, NULL);
    nvn_gpu_err e = {0};
    {
        static uint64_t fence_no = 100000; rp_pass_flush(active);
        nvn_gpu_rc rc = nvn_gpu_cmd_commit(active, ++fence_no, on_done, NULL, &e); CHECK(OK(rc), "%s: commit %d %s", tag, rc.code, e.why);
        rc = nvn_gpu_fence_wait(fence_no, S2A_TEST_FENCE_NS, &e); CHECK(OK(rc), "%s: wait %d %s", tag, rc.code, e.why);
        for (int k = 0; k < nw; k++) rp_buf_gpu_write_land(wkey[k], wid[k], 1);
    }
    res.hit = (int)(s2a_libpack_hits() - h0); res.rej = (int)(s2a_libpack_rejects() - j0);
    for (unsigned i = 0; i < GUEST_BYTES; i++) if (guest[i] != expect[i]) {
        if (res.mismatches < 6) printf("  %s: byte %#x (B%+d) got %02x want %02x\n", tag, i, (int)i - (int)B_off, guest[i], expect[i]);
        res.mismatches++;
    }
    res.drew = res.mismatches == 0;
    close_session(tag);
    return res;
}

static int receipt_override, receipt_queries, receipt_sizes;
static struct nvk_driver_cache_status receipt;
int __real_nvn_gpu_vk_pipe_cache_status(struct nvk_driver_cache_status *, int);
void __real_nvn_gpu_vk_pipe_cache_flush(uint64_t);
int __wrap_nvn_gpu_vk_pipe_cache_status(struct nvk_driver_cache_status *out, int measure) {
    if (!receipt_override) return __real_nvn_gpu_vk_pipe_cache_status(out, measure);
    receipt_queries++;
    receipt_sizes += measure != 0;
    *out = receipt;
    if (!measure) out->live_bytes = 0;
    return 1;
}
void __wrap_nvn_gpu_vk_pipe_cache_flush(uint64_t deadline) {
    if (!receipt_override) __real_nvn_gpu_vk_pipe_cache_flush(deadline);
}

static int g_canon_warm = -1;
int nvn_plat_flag(const char *name, int def) {
    const char *prep = getenv("S2A_TEST_LP_PREP");
    if (prep && !strcmp(name, "nvk_lp_prep_v2")) return atoi(prep);
    if (prep && !strcmp(name, "nvk_lp_prep_diag")) return 1;
    if (g_canon_warm >= 0 && !strcmp(name, "nvk_libpack_gfx_warm")) return g_canon_warm;
    return fixture_plat_flag(name, def);
}

static int canon_test_stopping(void *unused) { (void)unused; return 0; }

static int canon_capture, canon_expect_dcc, canon_skipped_old;
static unsigned canon_dcc, canon_depth, canon_d32f, canon_specialized, canon_remapped;
static int canon_capture_recipes, canon_fail_rg16;
static struct {
    unsigned sparse, zero_rt, rg16_blend, injected_failure;
    unsigned inst_full, inst_pruned;
} canon_recipes;

// 共享的兼容通道可能在前一轮就建好。按存活句柄查附件，不能用最近一次创建代替。
typedef struct {
    VkRenderPass pass;
    VkFormat color0, depth;
    unsigned active;
} CanonPass;
static CanonPass canon_passes[128];
static size_t canon_pass_count;
static pthread_mutex_t canon_pass_lock = PTHREAD_MUTEX_INITIALIZER;

static CanonPass canon_pass_lookup(VkRenderPass pass) {
    CanonPass found = {0};
    pthread_mutex_lock(&canon_pass_lock);
    for (size_t i = 0; i < canon_pass_count; i++)
        if (canon_passes[i].pass == pass) { found = canon_passes[i]; break; }
    pthread_mutex_unlock(&canon_pass_lock);
    CHECK(found.pass != VK_NULL_HANDLE, "graphics Canon pipeline references a live render pass");
    return found;
}

VKAPI_ATTR void VKAPI_CALL __real_vkDestroyRenderPass(VkDevice, VkRenderPass, const VkAllocationCallbacks *);
VKAPI_ATTR void VKAPI_CALL __wrap_vkDestroyRenderPass(VkDevice device, VkRenderPass pass,
                                                       const VkAllocationCallbacks *a) {
    pthread_mutex_lock(&canon_pass_lock);
    for (size_t i = 0; i < canon_pass_count; i++)
        if (canon_passes[i].pass == pass) {
            canon_passes[i] = canon_passes[--canon_pass_count];
            break;
        }
    pthread_mutex_unlock(&canon_pass_lock);
    __real_vkDestroyRenderPass(device, pass, a);
}
VKAPI_ATTR VkResult VKAPI_CALL __real_vkCreateRenderPass(VkDevice, const VkRenderPassCreateInfo *,
                                                          const VkAllocationCallbacks *, VkRenderPass *);
VKAPI_ATTR VkResult VKAPI_CALL __wrap_vkCreateRenderPass(VkDevice device, const VkRenderPassCreateInfo *ci,
                                                          const VkAllocationCallbacks *a, VkRenderPass *out) {
    const VkResult result = __real_vkCreateRenderPass(device, ci, a, out);
    if (result == VK_SUCCESS && ci->subpassCount) {
        const VkSubpassDescription *subpass = &ci->pSubpasses[0];
        CanonPass info = {.pass = *out};
        const VkAttachmentReference *depth = subpass->pDepthStencilAttachment;
        if (depth && depth->attachment < ci->attachmentCount)
            info.depth = ci->pAttachments[depth->attachment].format;
        for (unsigned i = 0; i < subpass->colorAttachmentCount; ++i) {
            const uint32_t attachment = subpass->pColorAttachments[i].attachment;
            if (attachment == VK_ATTACHMENT_UNUSED) continue;
            info.active |= 1u << i;
            if (!i) info.color0 = ci->pAttachments[attachment].format;
        }
        const size_t capacity = sizeof canon_passes / sizeof canon_passes[0];
        pthread_mutex_lock(&canon_pass_lock);
        CHECK(canon_pass_count < capacity, "graphics Canon live pass capture capacity");
        if (canon_pass_count < capacity) canon_passes[canon_pass_count++] = info;
        pthread_mutex_unlock(&canon_pass_lock);
    }
    return result;
}
void nvn_plat_log(int level, const char *cls, const char *message) {
    if (roll_cache_dir && !strcmp(cls, "warm")) {
        if (!strcmp(message, "libpack_gfx_canon complete=1 source=committed_driver_cache")) roll_committed++;
        if (!strcmp(message, "libpack_gfx_canon complete=1 source=driver_cache built=0")) roll_reused++;
    }
    if (!strcmp(cls, "shader") && !strncmp(message, "nvk_lp_prep ", 12)) {
        prep_summaries++;
        snprintf(prep_summary, sizeof prep_summary, "%s", message);
    }
    if (!strcmp(message, "libpack_gfx_canon skipped=no_shader_pairs_or_manifest candidates=0")) canon_skipped_old++;
    if (canon_capture && !strncmp(message, "libpack_gfx_canon warm ", 22)) {
        const char *p = strstr(message, " zremap=");
        if (p) canon_remapped = (unsigned)strtoul(p + 8, NULL, 10);
    }
    fixture_plat_log(level, cls, message);
}
static VkShaderModule canon_base_fs;
VKAPI_ATTR VkResult VKAPI_CALL __wrap_vkCreateGraphicsPipelines(VkDevice device, VkPipelineCache cache, uint32_t n,
        const VkGraphicsPipelineCreateInfo *ci, const VkAllocationCallbacks *a, VkPipeline *out) {
    if (canon_capture) for (uint32_t i = 0; i < n; ++i) {
        const VkBaseInStructure *next = ci[i].pViewportState->pNext;
        for (; next; next = next->pNext) {
            if (next->sType == VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT) {
                const VkPipelineViewportDepthClipControlCreateInfoEXT *dcc = (const void *)next;
                canon_dcc += dcc->negativeOneToOne != VK_FALSE;
            }
        }
        canon_d32f += canon_pass_lookup(ci[i].renderPass).depth == VK_FORMAT_D32_SFLOAT;
        const VkPipelineDepthStencilStateCreateInfo *ds = ci[i].pDepthStencilState;
        canon_depth += ds->depthTestEnable && ds->depthWriteEnable && ds->depthCompareOp == VK_COMPARE_OP_LESS_OR_EQUAL;
        for (uint32_t st = 0; st < ci[i].stageCount; ++st) {
            const VkPipelineShaderStageCreateInfo *stage = &ci[i].pStages[st];
            if (stage->stage != VK_SHADER_STAGE_FRAGMENT_BIT) continue;
            const VkSpecializationInfo *sp = stage->pSpecializationInfo;
            if (!sp) canon_base_fs = stage->module;
            else if (sp->dataSize == sizeof(uint32_t) && sp->mapEntryCount == 1) {
                uint32_t mask;
                memcpy(&mask, sp->pData, sizeof mask);
                canon_specialized += mask == 1 && canon_base_fs && stage->module != canon_base_fs;
            }
        }
    }
    if (canon_capture_recipes) for (uint32_t i = 0; i < n; ++i) {
        const CanonPass pass = canon_pass_lookup(ci[i].renderPass);
        const VkPipelineColorBlendStateCreateInfo *color = ci[i].pColorBlendState;
        const unsigned active = pass.active;
        canon_recipes.sparse += active == 0xa && color && color->attachmentCount == 4 &&
            color->pAttachments[0].colorWriteMask == 0 && color->pAttachments[2].colorWriteMask == 0;
        canon_recipes.zero_rt += !active && pass.depth && (!color || !color->attachmentCount);
        if (active == 1 && pass.color0 == VK_FORMAT_R16G16_UNORM &&
            color && color->pAttachments[0].blendEnable &&
            color->pAttachments[0].srcColorBlendFactor == VK_BLEND_FACTOR_SRC_ALPHA &&
            color->pAttachments[0].dstColorBlendFactor == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA) {
            canon_recipes.rg16_blend++;
            if (canon_fail_rg16 && n == 1) {
                canon_recipes.injected_failure++;
                out[0] = VK_NULL_HANDLE;
                return VK_ERROR_OUT_OF_HOST_MEMORY;
            }
        }
        const VkPipelineVertexInputStateCreateInfo *vertex = ci[i].pVertexInputState;
        if (!vertex || vertex->vertexBindingDescriptionCount != 2 || vertex->vertexAttributeDescriptionCount != 2)
            continue;
        const VkVertexInputBindingDescription *b = vertex->pVertexBindingDescriptions;
        const VkVertexInputAttributeDescription *a = vertex->pVertexAttributeDescriptions;
        if (b[0].binding != 0 || b[0].inputRate != VK_VERTEX_INPUT_RATE_VERTEX || b[0].stride != 8 ||
            b[1].binding != 1 || b[1].inputRate != VK_VERTEX_INPUT_RATE_INSTANCE || b[1].stride != 16 ||
            a[0].location != 0 || a[0].binding != 0 || a[0].offset ||
            a[1].location != 2 || a[1].binding != 1 || a[1].offset)
            continue;
        canon_recipes.inst_full += active == 3;
        canon_recipes.inst_pruned += active == 1;
    }
    return fixture_create_graphics(device, cache, n, ci, a, out);
}

static unsigned canon_destroyed;
VKAPI_ATTR void VKAPI_CALL __real_vkDestroyPipeline(VkDevice, VkPipeline, const VkAllocationCallbacks *);
VKAPI_ATTR void VKAPI_CALL __wrap_vkDestroyPipeline(VkDevice device, VkPipeline pipe, const VkAllocationCallbacks *a) {
    __atomic_fetch_add(&canon_destroyed, 1, __ATOMIC_RELAXED);
    __real_vkDestroyPipeline(device, pipe, a);
}

static void test_gfx_canon(void) {
    if (!open_session("graphics Canon", 16, 16)) return;
    const char *original_dir = case_dir;
    char tmp[1024], cache[1100], marks[1120];
    snprintf(tmp, sizeof tmp, "%s/canon-XXXXXX", case_dir);
    if (!mkdtemp(tmp)) { CHECK(0, "graphics Canon scratch directory"); close_session("graphics Canon"); return; }
    case_dir = tmp;
    char trivial_json[] = "{\"stage\":\"vs\",\"dm_ctl\":\"0000000000000003\",\"bindings\":[],\"vertex_inputs\":[]}";
    const struct vsrc trivial = {.json = trivial_json, .spv = vs_triv_spv, .spv_n = vs_triv_n,
                                 .key = "0000000000000003"};
    make_library("sha256-cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc", &trivial, V_CANON_FIXTURE, -1);
    snprintf(cache, sizeof cache, "%s/cache", tmp);
    snprintf(marks, sizeof marks, "%s/libpack-gfx-canon", cache);
    CHECK(mkdir(cache, 0700) == 0 && setenv("S2A_DIRECT_CACHE_DIR", cache, 1) == 0,
          "graphics Canon private cache directory");
    receipt_override = 1;
    receipt = (struct nvk_driver_cache_status){.epoch = 9, .persistent = 1, .live_bytes = 32, .saved_digest = {0x43}};
    char vs[17], fs[17], path[1200];
    for (int i = 0; i < 8; i++) {
        snprintf(vs + 2 * i, 3, "%02x", guest_keys[0][i]);
        snprintf(fs + 2 * i, 3, "%02x", guest_keys[1][i]);
    }
    const char *root = getenv("S2A_SHADER_REVISION_ROOT");
    struct nvk_gfx_warm_plan *old = NULL;
    const int old_queries = receipt_queries, old_skip = canon_skipped_old;
    const unsigned old_pipes = g_plc_rec.gp;
    CHECK(nvk_gfx_warm_begin(&old, canon_test_stopping, NULL) == 0 && !old,
          "graphics Canon revision with no pairs or manifest returns no plan");
    CHECK(receipt_queries == old_queries && g_plc_rec.gp == old_pipes,
          "graphics Canon without inputs does not query cache or build a pipeline");
    CHECK(canon_skipped_old == old_skip + 1, "graphics Canon names both missing inputs");
    nvk_gfx_warm_end(old);
    char manifest_path[1200];
    snprintf(manifest_path, sizeof manifest_path, "%s/shaders/direct/pso_manifest.tsv", root);
    FILE *manifest = fopen(manifest_path, "w");
    CHECK(manifest, "graphics Canon manifest pair file");
    if (manifest) {
        unsigned char row[432] = {0};
        snprintf((char *)row, 24, "%s_b", vs);
        snprintf((char *)row + 24, 24, "%s_b", fs);
        row[49] = 1;
        row[104] = 70; // RGBA8
        row[136] = 252; // Depth32Float
        row[144] = 1;
        row[152] = 15;
        fputs("R\t", manifest);
        for (unsigned i = 0; i < sizeof row; i++) fprintf(manifest, "%02x", row[i]);
        fputc('\n', manifest);
        fclose(manifest);
    }
    CHECK(nvk_gfx_warm_begin(&old, canon_test_stopping, NULL) == 1 && old, "graphics Canon R-only input schedules a pair");
    nvk_gfx_warm_end(old);
    old = NULL;
    snprintf(path, sizeof path, "%s/shaders/direct/shader_pairs.tsv", root);
    CHECK(mkdir(path, 0700) == 0, "graphics Canon unreadable pair file");
    CHECK(nvk_gfx_warm_begin(&old, canon_test_stopping, NULL) == 1 && old, "graphics Canon bad pairs allow good manifest");
    nvk_gfx_warm_end(old);
    CHECK(rmdir(path) == 0, "graphics Canon removes unreadable pair file");
    FILE *pairs = fopen(path, "w");
    CHECK(pairs, "graphics Canon static pair file");
    if (pairs) {
        fprintf(pairs, "%s\t%s\n%s\t0000000000000000\n%s\t%s\n%s\t%s\ninvalid\n",
                vs, fs, vs, vs, canon_unmatched_key, canon_fallback_key, fs);
        fclose(pairs);
    }
    CHECK(nvk_gfx_warm_begin(&old, canon_test_stopping, NULL) == 4 && old, "graphics Canon both inputs dedup shared pairs");
    nvk_gfx_warm_end(old);
    CHECK(unlink(manifest_path) == 0, "graphics Canon pairs-only fixture");
    struct nvk_gfx_warm_plan *plan = NULL;
    g_canon_warm = 0;
    CHECK(nvk_gfx_warm_begin(&plan, canon_test_stopping, NULL) == 0 && !plan, "graphics Canon explicit opt-out");
    nvk_gfx_warm_end(plan);
    g_canon_warm = -1;
    const int count = nvk_gfx_warm_begin(&plan, canon_test_stopping, NULL);
    CHECK(count == 4 && plan, "graphics Canon default-on deduped candidates %d (expected 4)", count);
    const unsigned gp = g_plc_rec.gp, cached = g_plc_rec.gp_cached;
    const unsigned destroys = __atomic_load_n(&canon_destroyed, __ATOMIC_RELAXED);
    const uint64_t hits = s2a_libpack_hits(), misses = s2a_libpack_misses(), rejects = s2a_libpack_rejects();
    canon_dcc = canon_depth = canon_d32f = canon_specialized = canon_remapped = 0;
    canon_base_fs = VK_NULL_HANDLE;
    canon_capture = 1;
    for (int i = 0; i < count; i++) nvk_gfx_warm_build(plan, (size_t)i);
    receipt.created = 6;
    receipt.live_bytes = receipt.saved_bytes = 32768;
    nvk_gfx_warm_finished(plan);
    canon_capture = 0;
    nvk_gfx_warm_persist(plan);
    CHECK(access(marks, F_OK) != 0, "graphics Canon no marker for uncommitted generation");
    receipt.committed = 6;
    receipt.epoch++;
    nvk_gfx_warm_persist(plan);
    CHECK(access(marks, F_OK) != 0, "graphics Canon rejects a replaced cache generation");
    receipt.epoch--;
    receipt.partial = 1;
    nvk_gfx_warm_persist(plan);
    CHECK(access(marks, F_OK) != 0, "graphics Canon no marker for partial generation");
    receipt.partial = 0;
    nvk_gfx_warm_persist(plan);
    CHECK(access(marks, F_OK) == 0, "graphics Canon complete generation publishes marker");
    nvk_gfx_warm_end(plan);
    const unsigned built = g_plc_rec.gp - gp, shared = g_plc_rec.gp_cached - cached;
    const unsigned destroyed = __atomic_load_n(&canon_destroyed, __ATOMIC_RELAXED) - destroys;
    printf("graphics Canon: candidates=%d created=%u shared_cache=%u destroyed=%u\n", count, built, shared, destroyed);
    CHECK(destroyed == built, "graphics Canon immediately destroys all %u temporary pipelines", built);
    CHECK(hits == s2a_libpack_hits() && misses == s2a_libpack_misses() && rejects == s2a_libpack_rejects(),
          "graphics Canon leaves runtime library counters unchanged");
    CHECK(built == shared, "graphics Canon uses the live shared Vulkan pipeline cache (%u/%u)", shared, built);
    CHECK(built == 6, "graphics Canon builds the padded pair and its guard (total %u/6)", built);
    CHECK(canon_depth == 6 && canon_d32f == 6,
          "graphics Canon matches depth test/write/compare and D32F attachment (%u/%u of 6)", canon_depth, canon_d32f);
    printf("graphics Canon DCC=%d negative-one-to-one=%u d32f=%u zremap=%u nan_guard=%u\n",
           canon_expect_dcc, canon_dcc, canon_d32f, canon_remapped, canon_specialized);
    CHECK(canon_dcc == (unsigned)(canon_expect_dcc ? 6 : 0), "graphics Canon depth clip control matches (%u)", canon_dcc);
    CHECK(canon_specialized == 3, "graphics Canon needs a rewritten FS and mask specialization (%u)", canon_specialized);
    CHECK(canon_remapped == (canon_expect_dcc ? 0u : 3u), "graphics Canon rewrites all VS variants without DCC (%u)", canon_remapped);
    receipt.epoch++;
    receipt.loaded_bytes = receipt.saved_bytes;
    receipt.created = receipt.committed = 0;
    const int saved_sizes = receipt_sizes;
    const unsigned saved_pipes = g_plc_rec.gp;
    CHECK(nvk_gfx_warm_begin(&plan, canon_test_stopping, NULL) == 0 && !plan,
          "graphics Canon reopens the complete saved blob");
    CHECK(receipt_sizes == saved_sizes && g_plc_rec.gp == saved_pipes,
          "graphics Canon receipt hit avoids building pipelines and measuring the driver cache");
    printf("graphics Canon receipt hit: prebuild=%u driver-size-queries=%d\n",
           g_plc_rec.gp - saved_pipes, receipt_sizes - saved_sizes);
    nvk_gfx_warm_end(plan);
    receipt.saved_digest[0] ^= 1;
    CHECK(nvk_gfx_warm_begin(&plan, canon_test_stopping, NULL) == count && plan,
          "graphics Canon rejects a changed cache digest");
    nvk_gfx_warm_end(plan);
    receipt.saved_digest[0] ^= 1;
    receipt.partial = 1;
    CHECK(nvk_gfx_warm_begin(&plan, canon_test_stopping, NULL) == count && plan,
          "graphics Canon rejects a partial loaded blob");
    nvk_gfx_warm_end(plan);
    receipt_override = 0;
    unsetenv("S2A_DIRECT_CACHE_DIR");
    case_dir = original_dir;
    g_canon_warm = -1;
    close_session("graphics Canon");
}

enum { CANON_RECORD_BYTES = 432, CANON_ROW_BYTES = 866 };

static void canon_record(uint8_t row[CANON_RECORD_BYTES], const char *vs, const char *fs) {
    memset(row, 0, CANON_RECORD_BYTES);
    snprintf((char *)row, 24, "%s_b", vs);
    snprintf((char *)row + 24, 24, "%s_b", fs);
    row[49] = 1;
    row[136] = 252;
}

static void canon_row_hex(char row[CANON_ROW_BYTES + 2], const uint8_t b[CANON_RECORD_BYTES]) {
    static const char digit[] = "0123456789abcdef";
    row[0] = 'R'; row[1] = '\t';
    for (unsigned i = 0; i < CANON_RECORD_BYTES; ++i) {
        row[2 + i * 2] = digit[b[i] >> 4];
        row[3 + i * 2] = digit[b[i] & 15];
    }
    row[CANON_ROW_BYTES] = '\n'; row[CANON_ROW_BYTES + 1] = '\0';
}

static void test_canon_decode(const char *manifest_path) {
    FILE *f = fopen(manifest_path, "r");
    CHECK(f, "graphics Canon can open the real manifest");
    if (!f) return;
    struct canon_recipe_hint hint;
    uint8_t key[2][8];
    char *row = NULL;
    size_t cap = 0, seen = 0, kept = 0, instanced = 0, blended = 0;
    ssize_t len;
    while ((len = getline(&row, &cap, f)) >= 0) {
        if (len < 2 || row[0] != 'R' || row[1] != '\t') continue;
        ++seen;
        while (len && (row[len - 1] == '\n' || row[len - 1] == '\r')) --len;
        const enum canon_row result = canon_recipe_row(row, (size_t)len, key, &hint);
        CHECK(result == CANON_ROW_RECIPE, "graphics Canon recorded row %zu decodes (status %d)", seen, result);
        if (result != CANON_ROW_RECIPE) continue;
        ++kept;
        instanced += hint.inst_locs != 0;
        blended += hint.blend_en != 0;
    }
    const int io_failed = ferror(f);
    fclose(f);
    free(row);
    printf("graphics Canon recorded ABI: r_seen=%zu r_kept=%zu instanced=%zu blended=%zu\n",
           seen, kept, instanced, blended);
    CHECK(!io_failed && seen == 546 && kept == seen && instanced == 35, "graphics Canon recorded manifest coverage");

    const char vs[] = "0000000000000003", fs[] = "0000000000000004";
    uint8_t b[CANON_RECORD_BYTES];
    char hex[CANON_ROW_BYTES + 2];
    canon_record(b, vs, fs);
    b[108] = 115; // RGBA16F at slot 1
    b[148] = 2;
    b[152] = 0x70;
    put64(b + 168, UINT64_C(5) << 3 | UINT64_C(6) << 10 | UINT64_C(2) << 17 |
                   UINT64_C(6) << 24 | UINT64_C(1) << 31 | UINT64_C(1) << 34);
    put32(b + 224, 1u | 1u << 27);
    put32(b + 228, 1u | 16u << 27); // Out-of-range stream.
    put32(b + 232, 1u << 27);      // No attribute format.
    b[300] = 2; // Stream 1 divisor 2, zero stride.
    canon_row_hex(hex, b);
    CHECK(canon_recipe_row(hex, CANON_ROW_BYTES, key, &hint) == CANON_ROW_RECIPE &&
          hint.inst_locs == 1 && hint.blend_en == 2 && hint.dfmt == NVN_FORMAT_DEPTH32F &&
          canon_active_slots(&hint) == 2 && canon_nan_guard_slots(&hint) == 2,
          "graphics Canon decodes LE fields, sparse RGBA16F guard and valid instance stream");
    CHECK(canon_recipe_row(hex, CANON_ROW_BYTES - 1, key, &hint) == CANON_ROW_MALFORMED, "graphics Canon rejects short hex");
    hex[20] = 'z';
    CHECK(canon_recipe_row(hex, CANON_ROW_BYTES, key, &hint) == CANON_ROW_MALFORMED, "graphics Canon rejects bad hex");

    static const struct { unsigned offset; uint8_t value; enum canon_row result; } mutations[] = {
        {95, 1, CANON_ROW_MALFORMED}, {103, 1, CANON_ROW_MALFORMED}, {431, 1, CANON_ROW_MALFORMED},
        {18, 'x', CANON_ROW_MALFORMED}, {49, 2, CANON_ROW_MALFORMED}, {24, 0, CANON_ROW_VS_ONLY},
        {50, 1, CANON_ROW_PASS_FLAGS}, {51, 1, CANON_ROW_PASS_FLAGS}, {144, 2, CANON_ROW_PASS_FLAGS},
        {156, 1, CANON_ROW_PASS_FLAGS}, {157, 1, CANON_ROW_PASS_FLAGS},
        {158, 1, CANON_ROW_PASS_FLAGS}, {159, 1, CANON_ROW_PASS_FLAGS},
        {172, 0x24, CANON_ROW_ADV_BLEND}, {168, 0x80, CANON_ROW_SRC1},
        {168, 0, CANON_ROW_BAD_BLEND}, {104, 252, CANON_ROW_FORMAT_CLASS}, {104, 128, CANON_ROW_UNMAPPED},
    };
    for (size_t i = 0; i < sizeof mutations / sizeof mutations[0]; ++i) {
        const unsigned at = mutations[i].offset;
        const uint8_t old = b[at];
        b[at] = mutations[i].value;
        canon_row_hex(hex, b);
        CHECK(canon_recipe_row(hex, CANON_ROW_BYTES, key, &hint) == mutations[i].result,
              "graphics Canon records rejection for mutation at byte %u", at);
        b[at] = old;
    }
}

static void test_gfx_canon_recipes(void) {
    if (!open_session("graphics Canon recipes", 16, 16)) return;
    char tmp[1024], root[1100], path[1200];
    const char revision[] = "sha256-eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";
    snprintf(tmp, sizeof tmp, "%s/canon-recipes-XXXXXX", case_dir);
    if (!mkdtemp(tmp)) { CHECK(0, "graphics Canon recipes scratch directory"); goto done; }
    snprintf(root, sizeof root, "%s/%s", tmp, revision);
    CHECK(mkdir(root, 0700) == 0, "graphics Canon recipe revision directory");
    snprintf(path, sizeof path, "%s/shaders", root); mkdir(path, 0700);
    snprintf(path, sizeof path, "%s/shaders/direct", root); mkdir(path, 0700);
    snprintf(path, sizeof path, "%s/shaders/direct/b-%s-vk", root, DMSH_CHAIN); mkdir(path, 0700);
    const char vs[] = "0000000000000003", mrt[] = "0000000000000004";
    const char depth[] = "0000000000000005", rgba[] = "0000000000000006";
    const char *names[] = {vs, mrt, depth, rgba};
    const char *files[] = {"libpack_canon_attrs.vert", "libpack_canon_mrt.frag",
                           "libpack_canon_depth.frag", "libpack_window.frag"};
    char json[4][180], stage_path[1200];
    struct rec records[8] = {0};
    for (unsigned i = 0; i < 4; ++i) {
        snprintf(json[i], sizeof json[i], "{\"stage\":\"%s\",\"dm_ctl\":\"%s\",\"bindings\":[]%s}", i ? "ps" : "vs",
                 names[i], i ? "" : ",\"vertex_inputs\":[{\"location\":0},{\"location\":2}]");
        snprintf(stage_path, sizeof stage_path, "%s/%s.spv", case_dir, files[i]);
        size_t size = 0;
        const uint8_t *spv = read_file(stage_path, &size);
        CHECK(spv, "graphics Canon fixture shader %s", files[i]);
        const uint64_t key = strtoull(names[i], NULL, 16);
        records[2 * i] = (struct rec){key, 1, (const uint8_t *)json[i], strlen(json[i])};
        records[2 * i + 1] = (struct rec){key, 52, spv, size};
    }
    const int packed = write_container(path, records, 8);
    for (unsigned i = 0; i < 4; ++i) free((void *)records[2 * i + 1].d);
    CHECK(!packed, "graphics Canon recipe library");
    if (packed) goto done;
    setenv("S2A_SHADER_REVISION_ROOT", root, 1);
    char pairs_path[1200];
    snprintf(pairs_path, sizeof pairs_path, "%s/shaders/direct/shader_pairs.tsv", root);
    FILE *pairs = fopen(pairs_path, "w");
    CHECK(pairs, "graphics Canon pairs-only fixture");
    if (!pairs) goto done;
    fprintf(pairs, "%s\t%s\n", vs, mrt);
    fclose(pairs);
    struct nvk_gfx_warm_plan *plan = NULL;
    int count = nvk_gfx_warm_begin(&plan, canon_test_stopping, NULL);
    CHECK(count == 1 && plan, "graphics Canon pairs-only input enters warm planner");
    memset(&canon_recipes, 0, sizeof canon_recipes);
    canon_capture_recipes = 1;
    nvk_gfx_warm_build(plan, 0);
    canon_capture_recipes = 0;
    nvk_gfx_warm_end(plan);
    CHECK(canon_recipes.sparse == 1, "graphics Canon pairs-only leaves undeclared MRT slots unused");
    CHECK(unlink(pairs_path) == 0, "graphics Canon removes pair file before R-only run");

    char manifest_path[1200];
    snprintf(manifest_path, sizeof manifest_path, "%s/shaders/direct/pso_manifest.tsv", root);
    FILE *manifest = fopen(manifest_path, "w");
    CHECK(manifest, "graphics Canon streaming R-only fixture");
    if (!manifest) goto done;
    uint8_t b[CANON_RECORD_BYTES];
    char row[CANON_ROW_BYTES + 2];
    canon_record(b, vs, rgba);
    b[104] = b[108] = 70;
    b[152] = 0xf;
    put32(b + 232, 1u | 1u << 27);
    put32(b + 252, 1u | 1u << 27);
    b[300] = 1;
    canon_row_hex(row, b);
    // >16 MiB, with repeated valid data and a real record after the old limit.
    for (unsigned i = 0; i < 19500; ++i) fputs(row, manifest);
    put32(b + 252, 0);  // Unreflected location 7 must not make a second DCC recipe.
    b[104] = 71;        // A non-blended format does not change either driver key.
    canon_row_hex(row, b);
    fputs(row, manifest);
    canon_record(b, vs, rgba);
    b[104] = 60;
    b[148] = 1;
    b[152] = 0xf;
    put64(b + 160, UINT64_C(5) << 3 | UINT64_C(6) << 10 | UINT64_C(2) << 17 |
                   UINT64_C(6) << 24 | UINT64_C(1) << 31 | UINT64_C(1) << 34);
    canon_row_hex(row, b);
    fputs(row, manifest);
    canon_record(b, vs, depth);
    canon_row_hex(row, b);
    fputs(row, manifest);
    canon_record(b, vs, mrt);
    b[108] = b[116] = 70;
    b[152] = b[153] = 0xf0;
    canon_row_hex(row, b);
    fputs(row, manifest);
    CHECK(!fclose(manifest), "graphics Canon writes the >16 MiB manifest");
    count = nvk_gfx_warm_begin(&plan, canon_test_stopping, NULL);
    CHECK(count == 3 && plan, "graphics Canon streams R-only data beyond 16 MiB (pairs=%d)", count);
    memset(&canon_recipes, 0, sizeof canon_recipes);
    canon_capture_recipes = 1;
    const unsigned gp = g_plc_rec.gp;
    for (int i = 0; i < count; ++i) nvk_gfx_warm_build(plan, (size_t)i);
    canon_capture_recipes = 0;
    nvk_gfx_warm_finished(plan);
    nvk_gfx_warm_end(plan);
    const unsigned built = g_plc_rec.gp - gp;
    printf("graphics Canon recipes: dcc=%d built=%u sparse=%u zero_rt=%u rg16_blend=%u inst_mask03=%u inst_mask01=%u\n",
           canon_expect_dcc, built, canon_recipes.sparse, canon_recipes.zero_rt,
           canon_recipes.rg16_blend, canon_recipes.inst_full, canon_recipes.inst_pruned);
    CHECK(canon_recipes.sparse == 1, "graphics Canon preserves recorded sparse slots 1,3");
    CHECK(canon_recipes.zero_rt == 1, "graphics Canon 0-RT uses the recorded depth attachment");
    CHECK(canon_recipes.rg16_blend == 1, "graphics Canon keeps the exact RG16 blend state");
    CHECK(canon_recipes.inst_full == 1, "graphics Canon keeps instanced and per-vertex bindings");
    CHECK(canon_recipes.inst_pruned == (unsigned)!canon_expect_dcc,
          "graphics Canon Mali alone warms drop_unwritten mask 0x01");
    CHECK(built == (unsigned)(canon_expect_dcc ? 4 : 5), "graphics Canon dedups driver recipes (built=%u)", built);

    // The RG16 pipeline shares its VS/FS pair with a successful instanced
    // recipe. A committed driver blob must not certify that partial pair.
    char cache[1100], marks[1200];
    snprintf(cache, sizeof cache, "%s/partial-pair-cache", tmp);
    snprintf(marks, sizeof marks, "%s/libpack-gfx-canon", cache);
    CHECK(mkdir(cache, 0700) == 0 && setenv("S2A_DIRECT_CACHE_DIR", cache, 1) == 0,
          "graphics Canon mixed-result private cache directory");
    receipt_override = 1;
    receipt = (struct nvk_driver_cache_status){.epoch = 19, .persistent = 1, .live_bytes = 32, .saved_digest = {0x51}};
    count = nvk_gfx_warm_begin(&plan, canon_test_stopping, NULL);
    CHECK(count == 3 && plan, "graphics Canon mixed-result fixture schedules all pairs");
    memset(&canon_recipes, 0, sizeof canon_recipes);
    canon_capture_recipes = canon_fail_rg16 = 1;
    const unsigned before_partial = g_plc_rec.gp;
    for (int i = 0; i < count; ++i) nvk_gfx_warm_build(plan, (size_t)i);
    canon_capture_recipes = canon_fail_rg16 = 0;
    CHECK(canon_recipes.injected_failure == 1 && canon_recipes.inst_full == 1 &&
          g_plc_rec.gp - before_partial == built - 1, "graphics Canon RG16 fails while its instanced sibling compiles");
    receipt.created = receipt.committed = built - 1;
    receipt.live_bytes = receipt.saved_bytes = 32768;
    nvk_gfx_warm_finished(plan);
    nvk_gfx_warm_persist(plan);
    CHECK(access(marks, F_OK) != 0, "graphics Canon failed sibling recipe prevents completion marker");
    nvk_gfx_warm_end(plan);
    receipt_override = 0;
    unsetenv("S2A_DIRECT_CACHE_DIR");

    manifest = fopen(manifest_path, "w");
    CHECK(manifest, "graphics Canon fallback-only fixture");
    if (!manifest) goto done;
    canon_record(b, vs, mrt);
    b[50] = 1;
    canon_row_hex(row, b);
    fputs(row, manifest);
    fclose(manifest);
    count = nvk_gfx_warm_begin(&plan, canon_test_stopping, NULL);
    CHECK(count == 1 && plan, "graphics Canon downgraded R alone keeps its pair");
    memset(&canon_recipes, 0, sizeof canon_recipes);
    canon_capture_recipes = 1;
    nvk_gfx_warm_build(plan, 0);
    canon_capture_recipes = 0;
    nvk_gfx_warm_end(plan);
    CHECK(canon_recipes.sparse == 1, "graphics Canon warms sparse fallback after R downgrade");
done:
    close_session("graphics Canon recipes");
}

// 只要绑定反射（rp_shader_reflect_compute，张量核网络顶替）：同 cs-old-unaligned 的局面（旧库无窗口合同 + 非对齐基址，执行取库必拒）。
//   反射只要绑定表，库里这份记录就该给出绑定：返回 0、不现编、库命中 +1、不派发（客体逐字节不变）、绑定表里有 NVN 存储槽 0（夹具绑的那个槽）。
//   failed_first：反射之前先走一次执行解析（rp_shader_resolve_compute：拒库 → 现编被拒 → 发布失败项进 g_progs），同真机上
//   推演取库线程抢先现编这份网络层被拒（#3130：张量程序带 HMMA，现编译不出）。失败项是「本设备执行不了」，不是「没有绑定表」：反射照样要从库里拿到。
static void run_cs_reflect_case(const char *tag, uint32_t dev_align, uint32_t rem, int failed_first) {
    if (!open_session(tag, dev_align, dev_align)) return;
    make_library_cs(tag, &csrc, V_OLD_ABI);
    const uint64_t B_off = SB_BASE + dev_align + rem, gbase = (uint64_t)(uintptr_t)guest;
    for (unsigned i = 0; i < GUEST_BYTES; i += 4) word_put(i, rnd());
    static uint8_t before[GUEST_BYTES]; memcpy(before, guest, sizeof before);
    bind_program(tag, 0);
    memcpy(rp_S.skey[5], guest_keys[0], 8); rp_S.skey_ok |= 1u << 5;
    p_bind_buf ubo = {5, 0, gbase + UBO_OFF, 16}, s0 = {5, 0, gbase + B_off, SB_BOUND};
    CHECK(rp_state_op(OP_BIND_UBO, &ubo, sizeof ubo) && rp_state_op(OP_BIND_SSBO, &s0, sizeof s0), "%s: CS UBO 0 / SSBO 0 bound", tag);
    if (failed_first) {
        compile_calls = 0;
        const struct rp_prog *fp = NULL;
        const int frc = rp_shader_resolve_compute(&fp);
        CHECK(frc != 0 && !fp && compile_calls == 1, "%s: execution resolve refuses the library, live compile rejected (rc %d, compiles %d)", tag, frc, compile_calls);
    }
    const uint64_t h0 = s2a_libpack_hits();
    compile_calls = 0;
    const struct rp_prog *p = NULL;
    const int rc = rp_shader_reflect_compute(&p);
    int sbuf0 = 0;
    for (uint32_t i = 0; p && i < p->nent[0]; i++) sbuf0 |= p->ent[0][i].src_kind == NVN_RB_SBUFP && p->ent[0][i].src_reg == 0;
    CHECK(rc == 0 && p && sbuf0, "%s: reflection from the old (no window ABI) library at an unaligned base (rc %d, prog %p, NVN storage slot 0 %d)", tag, rc, (const void *)p, sbuf0);
    CHECK(compile_calls == 0 && s2a_libpack_hits() == h0 + 1, "%s: no live compile, one library hit (compiles %d hits+%d)", tag, compile_calls, (int)(s2a_libpack_hits() - h0));
    CHECK(!memcmp(before, guest, sizeof before), "%s: reflection only, nothing dispatched (guest bytes unchanged)", tag);
    close_session(tag);
}

static void roll_expect_cold(const char *arm) {
    if (!open_session(arm, 16, 16)) return;
    CHECK(!nvk_shader_open(), "%s: shader admission", arm);
    struct nvk_gfx_warm_plan *canon = NULL;
    CHECK(nvk_gfx_warm_begin(&canon, canon_test_stopping, NULL) == 1 && canon, "%s: Canon rewarms", arm);
    nvk_gfx_warm_end(canon);
    nvk_shader_stop();
    close_session(arm);
}

static struct c89_st roll_append_graphics(const char *shader_dir, size_t growth) {
    nvn_gpu_shader vs = NULL, fs = NULL;
    void *vm = NULL, *fm = NULL;
    g_plc_extra = growth;
    const struct c89_st counts = c89_stats();
    CHECK(load_shader_pair(shader_dir, "libpack_full.vert", "libpack_window.frag", NULL, NULL, &vs, &fs, &vm, &fm),
          "driver marker gameplay pipeline shaders");
    if (vs && fs) c89_more_pipes_with(vs, fs, 1, 1, 4, 0);
    if (vs) nvn_gpu_shader_release(vs);
    if (fs) nvn_gpu_shader_release(fs);
    free(vm);
    free(fm);
    const struct c89_st saved = c89_wait_done(&counts, 1, 4000);
    CHECK(saved.ok == counts.ok + 1, "driver marker gameplay save succeeded");
    return saved;
}

static void roll_warm2(const char *cache, int grow) {
    roll_cache_dir = cache;
    g_plc_strip_tail = 1;
    g_plc_extra = grow ? C89_X2 : C89_X3;
    if (grow) {
        g_plc_thr_new = 1;
        g_plc_thr_every_ms = g_plc_thr_first_ms = 0;
    }
    if (!open_session("driver marker Warm2", 16, 16)) return;
    CHECK(!nvk_shader_open(), "driver marker Warm2 shader admission");
    const unsigned pipelines = g_plc_rec.gp;
    struct nvk_gfx_warm_plan *plan = NULL;
    CHECK(nvk_gfx_warm_begin(&plan, canon_test_stopping, NULL) == 0 && !plan &&
          roll_reused == 1 && g_plc_rec.gp == pipelines,
          "driver marker warm restart uses the Canon receipt without building a pipeline");
    nvk_gfx_warm_end(plan);
    if (grow && !g_fail) (void)roll_append_graphics(case_dir, C89_X3);
    nvk_shader_stop();
    close_session("driver marker warm restart");
    printf("driver marker %s fresh process: Canon receipts=%u/1\n", grow ? "Warm2" : "Warm3", roll_reused);
}

static int roll_restart(char **argv, const char *cache, const char *phase) {
    fflush(stdout);
    const pid_t child = fork();
    if (!child) {
        execl(argv[0], argv[0], argv[1], argv[2], argv[3], cache, phase, (char *)NULL);
        _exit(127);
    }
    int status = 0;
    return child > 0 && waitpid(child, &status, 0) == child && WIFEXITED(status) && !WEXITSTATUS(status);
}

// Exercise the real writer, file codec and Canon entry point. lavapipe normally serializes
// just its header, so the Vulkan wrapper adds a synthetic tail to model cache growth.
static void test_driver_marker_roll(char **argv) {
    const char *original_dir = case_dir;
    char tmp[1024], cache[1100], root_file[1200], name[NVK_DRIVER_CACHE_NAME], path[1200];
    snprintf(tmp, sizeof tmp, "%s/driver-marker-XXXXXX", case_dir);
    if (!mkdtemp(tmp)) { CHECK(0, "driver marker scratch directory"); return; }
    case_dir = tmp;
    snprintf(cache, sizeof cache, "%s/cache", tmp);
    roll_cache_dir = cache;
    g_plc_strip_tail = 1;
    g_plc_extra = C89_X1;
    g_plc_thr_new = 1;
    g_plc_thr_every_ms = g_plc_thr_first_ms = 0;
    char json[] = "{\"stage\":\"vs\",\"dm_ctl\":\"0000000000000003\",\"bindings\":[],\"vertex_inputs\":[]}";
    const struct vsrc trivial = {.json = json, .spv = vs_triv_spv, .spv_n = vs_triv_n, .key = "0000000000000003"};
    make_library("sha256-eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee", &trivial, V_CANON_FIXTURE, -1);
    CHECK(mkdir(cache, 0700) == 0 && setenv("S2A_DIRECT_CACHE_DIR", cache, 1) == 0, "driver marker private cache");
    snprintf(root_file, sizeof root_file, "%s/shaders/direct/shader_pairs.tsv", getenv("S2A_SHADER_REVISION_ROOT"));
    FILE *pairs = fopen(root_file, "w");
    CHECK(pairs, "driver marker writes one Canon pair");
    if (!pairs) return;
    for (int i = 0; i < 8; ++i) fprintf(pairs, "%02x", guest_keys[0][i]);
    fputc('\t', pairs);
    for (int i = 0; i < 8; ++i) fprintf(pairs, "%02x", guest_keys[1][i]);
    fputc('\n', pairs);
    fclose(pairs);
    if (!open_session("driver marker Cold1", 16, 16)) return;
    CHECK(!nvk_shader_open(), "driver marker Cold1 shader admission");
    struct nvk_gfx_warm_plan *plan = NULL;
    const int count = nvk_gfx_warm_begin(&plan, canon_test_stopping, NULL);
    CHECK(count == 1 && plan, "driver marker Cold1 prepares one Canon pair");
    if (count == 1 && plan) {
        nvk_gfx_warm_build(plan, 0);
        nvk_gfx_warm_finished(plan);
        for (int i = 0; i < 2500 && !roll_committed; ++i) {
            nvk_gfx_warm_persist(plan);
            if (!roll_committed) c89_sleep_ms(2);
        }
    }
    nvk_gfx_warm_end(plan);
    CHECK(roll_committed == 1, "driver marker Cold1 publishes the Canon receipt");
    struct nvk_driver_cache_status first = {0}, later = {0};
    CHECK(nvn_gpu_vk_pipe_cache_status(&first, 0) && nvk_driver_cache_blob_complete(&first),
          "driver marker Cold1 wrote a complete cache");
    (void)roll_append_graphics(original_dir, C89_X2);
    CHECK(nvn_gpu_vk_pipe_cache_status(&later, 0) && later.saved_bytes > first.saved_bytes &&
          later.committed > first.committed && memcmp(first.saved_digest, later.saved_digest, sizeof later.saved_digest),
          "driver marker gameplay save grew the complete blob and changed its digest");
    nvk_shader_stop();
    close_session("driver marker Cold1");

    const int warm2 = roll_restart(argv, cache, "grow");
    CHECK(warm2, "driver marker growth survives a fresh Warm2 process");
    if (warm2) CHECK(roll_restart(argv, cache, "check"), "driver marker renewal survives a further warm-process save");

    CHECK(!nvk_driver_cache_name(later.uuid, name), "driver marker file name");
    snprintf(path, sizeof path, "%s/%s", cache, name);
    void *blob = NULL;
    size_t size = 0;
    CHECK(!nvk_driver_cache_read(cache, later.uuid, &blob, &size, NULL, NULL, 0) &&
          size > NVK_PIPELINE_CACHE_HEADER_BYTES, "driver marker read complete fixture blob");
    if (blob && size > NVK_PIPELINE_CACHE_HEADER_BYTES) {
        g_plc_extra = C89_X3;
        CHECK(!nvk_driver_cache_write(cache, later.uuid, blob, size, 1, NULL, 0), "driver marker writes partial snapshot");
        roll_expect_cold("driver marker partial blob");
        CHECK(!nvk_driver_cache_write(cache, later.uuid, blob, size - 1, 0, NULL, 0), "driver marker writes smaller snapshot");
        roll_expect_cold("driver marker smaller blob");
        CHECK(!nvk_driver_cache_write(cache, later.uuid, blob, size, 0, NULL, 0), "driver marker restores complete snapshot");
        if (open_session("driver marker live replacement", 16, 16)) {
            CHECK(!nvk_shader_open(), "driver marker live replacement admission");
            struct nvk_gfx_warm_plan *canon = NULL;
            CHECK(!nvk_gfx_warm_begin(&canon, canon_test_stopping, NULL) && !canon, "driver marker adopts warm Canon receipt");
            nvk_gfx_warm_end(canon);
            ((uint8_t *)blob)[size - 1] ^= 0x55;
            CHECK(!nvk_driver_cache_write(cache, later.uuid, blob, size, 0, NULL, 0), "driver marker writes same-size replacement while live");
            (void)roll_append_graphics(original_dir, C89_X3 + C89_X1);
            nvk_shader_stop();
            close_session("driver marker live replacement");
            roll_expect_cold("driver marker replaced blob followed by a same-session save");
        }
        CHECK(truncate(path, 64) == 0, "driver marker truncates fixture blob");
        roll_expect_cold("driver marker truncated blob");
        CHECK(unlink(path) == 0, "driver marker removes fixture blob");
        roll_expect_cold("driver marker removed blob");
    }
    free(blob);
    g_plc_extra = 0;
    g_plc_strip_tail = 0;
    g_plc_thr_new = g_plc_thr_first_ms = g_plc_thr_every_ms = -1;
    roll_cache_dir = NULL;
    case_dir = original_dir;
    unsetenv("S2A_DIRECT_CACHE_DIR");
    printf("driver marker roll-forward: %zu -> %zu bytes, negatives partial/smaller/live-replacement/truncated/removed\n",
           first.saved_bytes, later.saved_bytes);
}

int main(int argc, char **argv) {
    if (argc != 4 && argc != 6) return 2;
    case_dir = argv[1];
    char path[1100];
    if (load_vsrc(&syn, argv[2], "window_vs.key", "_b")) { fprintf(stderr, "stages: window_vs.key / _b.json / _b.spv missing in %s\n", argv[2]); return 2; }
    snprintf(path, sizeof path, "%s/libpack_window.frag.spv", case_dir); fs_spv = read_file(path, &fs_n);
    if (load_vsrc(&csrc, argv[2], "window_cs.key", "_b")) { fprintf(stderr, "stages: window_cs.key missing in %s\n", argv[2]); return 2; }
    if (load_vsrc(&psrc, argv[2], "window_ps.key", "_b")) { fprintf(stderr, "stages: window_ps.key / _b.json / _b.spv missing in %s\n", argv[2]); return 2; }
    if (load_vsrc(&gs_vs, argv[2], "window_gs_vs.key", "_b")) { fprintf(stderr, "stages: window_gs_vs.key missing in %s\n", argv[2]); return 2; }
    for (int gs = 0; gs < 3; gs++) {
        char suffix[16]; snprintf(suffix, sizeof suffix, "_vg%d", gs_topologies[gs]);
        if (load_vsrc(&gsrc[gs], argv[2], "window_gs.key", suffix)) {
            fprintf(stderr, "stages: window_gs.key / %s.json / %s.spv missing in %s\n", suffix, suffix, argv[2]);
            return 2;
        }
    }
    snprintf(path, sizeof path, "%s/libpack_full.vert.spv", case_dir); vs_triv_spv = read_file(path, &vs_triv_n);
    snprintf(path, sizeof path, "%s/libpack_canon_unmatched.frag.spv", case_dir);
    fs_unmatched_spv = read_file(path, &fs_unmatched_n);
    if (!fs_spv || !vs_triv_spv || !fs_unmatched_spv) return 2;
    memset(&guest_program, 0, sizeof guest_program); guest_program.magic = MAGIC('P','R','O','G'); guest_program.serial = 100; guest_program.nstage = 2;
    memset(guest_stages, 0xff, sizeof guest_stages);
    for (unsigned st = 0; st < 3; st++) {
        uint8_t code[16], ctl[0x760] = {0}, digest[32]; memset(code, (int)(0x30 + st), sizeof code); put32(ctl + 0x20, sizeof ctl);
        put32(ctl + 0x748, 8); put32(ctl + 0x74c, 2); put32(ctl + 0x750, 1); put32(ctl + 0x754, 17); put32(ctl + 0x758, 32);   // 作计算阶段用时的局部尺寸 8×2×1、共享内存等（同 nvk_shader_pool_test source()）
        s2a_sha256 h; s2a_sha256_init(&h); s2a_sha256_update(&h, ctl, sizeof ctl); s2a_sha256_update(&h, code, sizeof code); s2a_sha256_final(&h, digest);
        if (s2a_source_keep(digest, st, code, sizeof code, ctl, sizeof ctl)) return 2;
        memcpy(guest_keys[st], digest, 8); guest_stages[st] = (uint8_t)st;
    }
    const char *dcc = getenv("S2A_TEST_CANON_DCC");
    canon_expect_dcc = !dcc || atoi(dcc) != 0;
    setenv("debug.s2a.nvk_dcc", canon_expect_dcc ? "1" : "0", 1);
    setenv("debug.s2a.nvk_pipe_gpl", "0", 1);  // Canon targets the shared monolithic cache.
    char why[256] = {0}; if (s2a_vk_device_create(&g_dev, why, sizeof why)) { fprintf(stderr, "device: %s\n", why); return 2; }
    printf("device: %s (%s)\n", g_dev.properties.deviceName, g_dev.driver_name);
    CHECK(g_dev.depth_clip_control_enabled == canon_expect_dcc, "Canon fixture DCC capability (%d)", g_dev.depth_clip_control_enabled);
    if (!g_dev.core_features.geometryShader) {
        fprintf(stderr, "FAIL: fixture requires enabled geometryShader\n");
        return 2;
    }
    const uint32_t real_align = (uint32_t)g_dev.properties.limits.minStorageBufferOffsetAlignment;
    printf("real minStorageBufferOffsetAlignment=%u\n", real_align);
    if (real_align > 16) { fprintf(stderr, "FAIL: fixture expects the base device to report 16, got %u\n", real_align); return 2; }

    // 深度叠存储窗口（S2A_TEST_ZREMAP_WINDOW=1，配 S2A_TEST_CANON_DCC=0）：无 DCC、客体 near = -w，顶点+片元程序同时挡深度闸与不对齐闸
    //   （余数 0 时只挡深度闸）。期望：都从库取到（不现编、不拒）、取用时顶点段做了一次 VS 深度重映射、窗口掩码照样固化——
    //   客体字节与手算期望逐字节相同（同正档 A×rem 的 12 档）。原先「zremap 叠 require_ssbo_window 就拒」时余数非 0 的 9 档红在 library hit。
    const char *zw = getenv("S2A_TEST_ZREMAP_WINDOW");
    if (zw && atoi(zw)) {
        CHECK(!g_dev.depth_clip_control_enabled, "zremap-window: fixture presents no depth clip control");
        guest_near_neg1 = 1;
        static const uint32_t zt[3] = {16, 64, 256};
        int cases = 0;
        for (int t = 0; t < 3; t++) {
            const uint32_t A = zt[t], rems[4] = {0, 4, A / 2, A - 4};
            for (int k = 0; k < 4; k++) {
                char tag[48]; snprintf(tag, sizeof tag, "zw-A%u-rem%u", A, rems[k]);
                compile_calls = 0;
                const uint64_t p0 = s2a_libpack_vs_depth_patches();
                struct result r = run_case(tag, A, A, rems[k], V_WINDOW, -1);
                const uint64_t patched = s2a_libpack_vs_depth_patches() - p0;
                CHECK(r.hit == 1 && r.rej == 0 && compile_calls == 0, "%s library hit (hits+%d rejects+%d, live compiles %d)", tag, r.hit, r.rej, compile_calls);
                CHECK(patched == 1, "%s VS depth remap applied once (%llu)", tag, (unsigned long long)patched);
                CHECK(r.drew && r.mismatches == 0, "%s guest bytes with depth remap mismatches=%d", tag, r.mismatches);
                cases++;
            }
        }
        s2a_vk_device_destroy(&g_dev, 1);
        printf("libpack zremap window: cases=%d failures=%d\n", cases, g_fail);
        return !!g_fail;
    }
    const char *markers_only = getenv("S2A_TEST_DRIVER_MARKERS_ONLY");
    if (argc == 6 || (markers_only && *markers_only)) {
        if (argc == 6) roll_warm2(argv[4], !strcmp(argv[5], "grow"));
        else test_driver_marker_roll(argv);
        s2a_vk_device_destroy(&g_dev, 1);
        printf("driver marker fixture: failures=%d\n", g_fail);
        return !!g_fail;
    }
    const char *prep = getenv("S2A_TEST_LP_PREP");
    if (prep) {
        struct result r = run_ps_case("prepared-float", 16, 4, 8, atoi(prep));
        CHECK(r.hit == 1 && !r.rej && !compile_calls && r.drew && !r.mismatches,
              "prepared-float: same library and guest bytes, hits=%d rejects=%d compiles=%d draw=%d bad=%d",
              r.hit, r.rej, compile_calls, r.drew, r.mismatches);
        s2a_vk_device_destroy(&g_dev, 1);
        printf("libpack prepared replay: failures=%d\n", g_fail);
        return g_fail ? 1 : 0;
    }

    // 正：三档对齐 × 四种余数：库命中、不现编、画一笔、客体字节与手算期望逐字节相同
    static const uint32_t tiers[3] = {16, 64, 256};
    for (int t = 0; t < 3; t++) {
        const uint32_t A = tiers[t], rems[4] = {0, 4, A / 2, A - 4};
        for (int k = 0; k < 4; k++) {
            char tag[48]; snprintf(tag, sizeof tag, "A%u-rem%u", A, rems[k]);
            compile_calls = 0;
            struct result r = run_case(tag, A, A, rems[k], V_WINDOW, -1);
            CHECK(r.hit == 1 && r.rej == 0 && compile_calls == 0, "%s library hit (hits+%d rejects+%d, live compiles %d)", tag, r.hit, r.rej, compile_calls);
            CHECK(r.drew, "%s one replay draw, none skipped", tag);
            CHECK(r.mismatches == 0, "%s guest bytes (read [B+0x20] -> [B+0x40], c3[0] -> [B+0]) mismatches=%d", tag, r.mismatches);
        }
    }
    // 几何阶段：生产库的点、线、三角变体各跑一个真实图元，检查 32 / 128 位读写及邻居。
    static const uint32_t gs_rems[4] = {0, 4, 32, 60};
    for (int gs = 0; gs < 3; gs++) {
        for (int k = 0; k < 4; k++) {
            char tag[48]; snprintf(tag, sizeof tag, "gs-vg%d-A64-rem%u", gs_topologies[gs], gs_rems[k]);
            compile_calls = 0;
            struct result r = run_case(tag, 64, 64, gs_rems[k], V_WINDOW, gs);
            CHECK(r.hit == 1 && r.rej == 0 && compile_calls == 0, "%s library hit (hits+%d rejects+%d, live compiles %d)", tag, r.hit, r.rej, compile_calls);
            CHECK(r.drew, "%s one replay draw, none skipped", tag);
            CHECK(r.mismatches == 0, "%s guest bytes (GS: 32-bit and 128-bit) mismatches=%d", tag, r.mismatches);
        }
    }
    // 片元阶段：32 位 + 128 位 + 第二个存储缓冲，两个缓冲各取不同的余数
    for (int t = 0; t < 3; t++) {
        const uint32_t A = tiers[t], rems[4] = {0, 4, A / 2, A - 4};
        for (int k = 0; k < 4; k++) {
            char tag[48]; snprintf(tag, sizeof tag, "ps-A%u-rem%u", A, rems[k]);
            compile_calls = 0;
            struct result r = run_ps_case(tag, A, rems[k], rems[(k + 1) % 4], -1);
            CHECK(r.hit == 1 && r.rej == 0 && compile_calls == 0, "%s library hit (hits+%d rejects+%d, live compiles %d)", tag, r.hit, r.rej, compile_calls);
            CHECK(r.drew, "%s one replay draw, none skipped", tag);
            CHECK(r.mismatches == 0, "%s guest bytes (FS: 32-bit, 128-bit, second SSBO) mismatches=%d", tag, r.mismatches);
        }
    }
    // 计算阶段：32 位 + 128 位读写，A × 余数同图形
    for (int t = 0; t < 3; t++) {
        const uint32_t A = tiers[t], rems[4] = {0, 4, A / 2, A - 4};
        for (int k = 0; k < 4; k++) {
            char tag[48]; snprintf(tag, sizeof tag, "cs-A%u-rem%u", A, rems[k]);
            compile_calls = 0;
            struct result r = run_cs_case(tag, A, rems[k], V_WINDOW);
            CHECK(r.hit == 1 && r.rej == 0 && compile_calls == 0, "%s library hit (hits+%d rejects+%d, live compiles %d)", tag, r.hit, r.rej, compile_calls);
            CHECK(r.mismatches == 0, "%s guest bytes (CS: 32-bit, 128-bit, atomic add and return value) mismatches=%d", tag, r.mismatches);
        }
    }
    // 计算：旧库（无窗口合同）+ 非对齐基址 → 具名 MISS，走现编（现编桩无结果 = 不派发，客体不变）；对齐基址照用
    {
        compile_calls = 0;
        struct result a = run_cs_case("cs-old-aligned", 64, 0, V_OLD_ABI);
        CHECK(a.hit == 1 && a.mismatches == 0 && compile_calls == 0, "old CS library, aligned base: still used (hit %d mismatches %d compiles %d)", a.hit, a.mismatches, compile_calls);
        compile_calls = 0;
        struct result b = run_cs_case("cs-old-unaligned", 64, 4, V_OLD_ABI);
        CHECK(b.hit == 0 && b.mismatches != 0 && compile_calls == 1, "old CS library, unaligned base: library refused, live compile requested (hit %d compiles %d)", b.hit, compile_calls);
    }
    run_cs_reflect_case("cs-old-unaligned-reflect", 64, 4, 0);
    run_cs_reflect_case("cs-reflect-after-failed", 64, 4, 1);
    // 门：旧库（无窗口合同）。对齐基址照旧用库；非对齐基址必须拒库、走现编（现编桩无结果 = 不画），不返回成功兜底
    {
        compile_calls = 0;
        struct result a = run_case("old-aligned", 64, 64, 0, V_OLD_ABI, -1);
        CHECK(a.hit == 1 && a.drew && a.mismatches == 0 && compile_calls == 0, "old library, aligned base: still used (hit %d drew %d mismatches %d compiles %d)", a.hit, a.drew, a.mismatches, compile_calls);
        compile_calls = 0;
        struct result b = run_case("old-unaligned", 64, 64, 4, V_OLD_ABI, -1);
        CHECK(b.hit == 0 && !b.drew && compile_calls == 1, "old library, unaligned base: library refused, live compile requested (hit %d drew %d compiles %d)", b.hit, b.drew, compile_calls);
    }
    // 坏合同：掩码 id 指不到常量 / profile 与设备对齐不一致 → 具名拒绝、不画
    {
        compile_calls = 0;
        struct result a = run_case("bad-mask-id", 64, 64, 4, V_BAD_MASK_ID, -1);
        CHECK(a.hit == 0 && !a.drew && a.rej == 1, "mask id not a constant: rejected by name (hit %d rejects %d drew %d)", a.hit, a.rej, a.drew);
        struct result b = run_case("profile-mismatch", 64, 256, 4, V_WINDOW, -1);
        CHECK(b.hit == 0 && !b.drew && b.rej == 1, "profile alignment != device alignment: rejected by name (hit %d rejects %d drew %d)", b.hit, b.rej, b.drew);
    }
    test_gfx_canon();
    test_canon_decode(argv[3]);
    test_gfx_canon_recipes();
    s2a_vk_device_destroy(&g_dev, 1);
    free(fs_unmatched_spv);
    printf("libpack SSBO window: failures=%d\n", g_fail); return g_fail ? 1 : 0;
}
