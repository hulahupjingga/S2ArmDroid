// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// End-to-end Lavapipe + VVL + SyncVal test for M3 #5 (nvk_lp_dynset):
//   Real LibPack synthesis -> nvn_vk_program_parse_graphics_stages -> nvk_shader build_graphics
//   -> nvk_lp_dynset_split -> rp_draw / backend_vulkan -> pixel & SSBO readback + bindds diag
//   + cross-process driver cache domain-UUID isolation (OFF <-> ON flat cache dir + path overflow).
#define main backend_fixture_main
#define nvn_plat_flag backend_fixture_flag
#define nvn_plat_log backend_fixture_log
#include "t_backend_vk.c"
#undef main
#undef nvn_plat_flag
#undef nvn_plat_log
#include "nvk_session.h"
#include "rp_shader.h"
#include "rp_state.h"
#include "rp_res.h"
#include "replay_draw_only_fixture.h"
#include "rp_exec.h"
#include "replay_pass_barrier_fixture.h"
#include "replay_single_layer_fixture.h"
#include "nvn_unimpl.h"
#include "direct/compile_request.h"
#include "direct/source_store.h"
#include "direct/s2a_direct.h"
#include "../../../runtime/src/s2a_sha256.h"
#include "direct/jv.h"
#include "dmsh_chain.h"
#include "direct/libpack_vk.h"
#include "nvn/nvn_vk_driver_cache.h"
#include "nvk_lp_dynset.h"
#include <stdatomic.h>
#include <sys/stat.h>

extern uint32_t nvn_vk_lp_dynset_limit(void);
struct nvk_gfx_warm_plan;
extern int nvk_gfx_warm_begin(struct nvk_gfx_warm_plan **out, int (*stopping)(void *), void *user);
extern void nvk_gfx_warm_build(struct nvk_gfx_warm_plan *p, size_t index);
extern void nvk_gfx_warm_finished(struct nvk_gfx_warm_plan *p);
extern void nvk_gfx_warm_persist(struct nvk_gfx_warm_plan *p);
extern void nvk_gfx_warm_end(struct nvk_gfx_warm_plan *p);

static int g_flag_dynset = 0;
static int g_flag_memo = 1;
static int g_flag_dq = 1;
static int g_flag_cold = 0;
static int g_flag_ddiag = 0;

#ifdef S2A_WRAP_BINDDS_TEST
extern PFN_vkVoidFunction __real_vkGetDeviceProcAddr(VkDevice dev, const char *name);
static PFN_vkCmdBindDescriptorSets g_real_bds;
typedef struct { uint32_t bp, first, cnt, ndyn; VkPipelineLayout layout; } bds_spy_rec_t;
static pthread_mutex_t g_bds_spy_mu = PTHREAD_MUTEX_INITIALIZER;
static bds_spy_rec_t g_bds_spy[64];
static uint32_t g_bds_spy_n;
static void bds_spy_reset(void) {
    pthread_mutex_lock(&g_bds_spy_mu);
    g_bds_spy_n = 0;
    pthread_mutex_unlock(&g_bds_spy_mu);
}
static VKAPI_ATTR void VKAPI_CALL spy_vkCmdBindDescriptorSets(
        VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout layout,
        uint32_t first, uint32_t cnt, const VkDescriptorSet *sets,
        uint32_t ndyn, const uint32_t *offs) {
    pthread_mutex_lock(&g_bds_spy_mu);
    if (g_bds_spy_n < 64) {
        g_bds_spy[g_bds_spy_n++] = (bds_spy_rec_t){(uint32_t)bp, first, cnt, ndyn, layout};
    }
    pthread_mutex_unlock(&g_bds_spy_mu);
    g_real_bds(cb, bp, layout, first, cnt, sets, ndyn, offs);
}
PFN_vkVoidFunction __wrap_vkGetDeviceProcAddr(VkDevice dev, const char *name) {
    PFN_vkVoidFunction fn = __real_vkGetDeviceProcAddr(dev, name);
    if (fn && name && strcmp(name, "vkCmdBindDescriptorSets") == 0) {
        g_real_bds = (PFN_vkCmdBindDescriptorSets)fn;
        return (PFN_vkVoidFunction)spy_vkCmdBindDescriptorSets;
    }
    return fn;
}
static _Atomic int g_fail_dynset_calloc;
void *__real_calloc(size_t nmemb, size_t size);
void *__wrap_calloc(size_t nmemb, size_t size) {
    if (size == sizeof(struct nvk_lp_dynset_id) &&
        atomic_exchange_explicit(&g_fail_dynset_calloc, 0, memory_order_acq_rel) > 0)
        return NULL;
    return __real_calloc(nmemb, size);
}
#endif
static int g_flag_pipe_cache = 0;
static int g_flag_no_gpl = 0;
static int g_flag_desc_range_bind = -1;
static int g_flag_playout_dedup = -1;

static char g_bds_log[1024];
static char g_rec_log[1024];
static int g_oom_log_seen;
static int g_lp_bad_log_seen;
static pthread_mutex_t g_bds_log_mu = PTHREAD_MUTEX_INITIALIZER;

void nvn_plat_log(int level, const char *tag, const char *msg) {
    if (msg && strstr(msg, "nvk dq-drain-sites: bindds=")) {
        pthread_mutex_lock(&g_bds_log_mu);
        snprintf(g_bds_log, sizeof g_bds_log, "%s", msg);
        pthread_mutex_unlock(&g_bds_log_mu);
    } else if (msg && strstr(msg, "nvk dq-drain-sites: recorder=")) {
        pthread_mutex_lock(&g_bds_log_mu);
        snprintf(g_rec_log, sizeof g_rec_log, "%s", msg);
        pthread_mutex_unlock(&g_bds_log_mu);
    } else if (msg && level == NVN_PLAT_LOG_RED && strstr(msg, "动态 UBO 拆分临时表分配失败")) {
        pthread_mutex_lock(&g_bds_log_mu);
        g_oom_log_seen++;
        pthread_mutex_unlock(&g_bds_log_mu);
    } else if (msg && strstr(msg, "出包预编程序不可用")) {
        pthread_mutex_lock(&g_bds_log_mu);
        g_lp_bad_log_seen++;
        pthread_mutex_unlock(&g_bds_log_mu);
    }
    backend_fixture_log(level, tag, msg);
}

int nvn_plat_flag(const char *name, int dflt) {
    if (!strcmp(name, "nvk_lp_dynset")) return g_flag_dynset;
    if (!strcmp(name, "nvk_desc_memo")) return g_flag_memo;
    if (!strcmp(name, "nvk_dq")) return g_flag_dq;
    if (!strcmp(name, "nvk_cold_guard")) return g_flag_cold;
    if (!strcmp(name, "nvk_dq_drain_diag")) return g_flag_ddiag;
    if (!strcmp(name, "nvk_pipe_cache")) return g_flag_pipe_cache;
    if (!strcmp(name, "nvk_desc_range_bind") && g_flag_desc_range_bind >= 0) return g_flag_desc_range_bind;
    if (!strcmp(name, "nvk_playout_dedup") && g_flag_playout_dedup >= 0) return g_flag_playout_dedup;
    if (!strcmp(name, "nvk_gpl_stage_sets")) return 0;   // legacy 2-set LibPack dynset fixture isolates from GPL 4-set stage split
    if (!strcmp(name, "nvk_gpl") && g_flag_no_gpl) return 0;
    return backend_fixture_flag(name, dflt);
}

static int compile_calls;
static const char *case_dir;
static prog_t guest_prog_a, guest_prog_b;
static uint8_t guest_keys_a[6][8], guest_keys_b[6][8], guest_stages_ab[6];
static p_set_rt target;
static tex_t target_tex;
static nvn_gpu_view target_view;
static nvn_gpu_tex target_tex_backend;
static nvn_gpu_view g_tex_views[2];
static nvn_gpu_samp g_samp;
static nvn_gpu_buf g_ubo_a, g_ubo_hi, g_ubo_vs, g_ubo_b, g_ssbo_b;
static uint64_t g_ubo_a_addr, g_ubo_hi_addr, g_ubo_vs_addr, g_ubo_b_addr, g_ssbo_b_addr;
static uint64_t g_fence_no = 0;
static uint64_t g_seg_serial = 1;
static nvn_gpu_cmd next_cmd(void) { g_seg_serial++; return begin_cmd(); }

int g_s2a_logfd = 2;
int s2a_nvn_rast_flip;
uint64_t rp_cpu_write_gen;
uint64_t nvn_ga2ca(uint64_t a) { return a; }
int nvn_dpool_base(const void *p, int tex) { (void)p; (void)tex; return 0; }
const prog_t *nvn_prog_snap_get(uint64_t serial, uint8_t keys[6][8], uint8_t *ok, uint8_t stage[6]) {
    if (serial == guest_prog_a.serial) {
        memcpy(keys, guest_keys_a, sizeof guest_keys_a);
        memcpy(stage, guest_stages_ab, sizeof guest_stages_ab);
        *ok = 3;
        return &guest_prog_a;
    }
    if (serial == guest_prog_b.serial) {
        memcpy(keys, guest_keys_b, sizeof guest_keys_b);
        memcpy(stage, guest_stages_ab, sizeof guest_stages_ab);
        *ok = 3;
        return &guest_prog_b;
    }
    return NULL;
}
int rp_depth_zero(void) { return 0; }
int rp_origin_lower_left(void) { return 0; }
void rp_perf_add(int index, uint64_t value) { (void)index; (void)value; }
uint64_t rp_frame(void) { return 1; }
uint64_t rp_seg_serial(void) { return g_seg_serial; }
void rp_occl_draw(nvn_gpu_cmd c) { (void)c; }
int rp_post_gpu_write(uint64_t a, uint64_t n) { (void)a; (void)n; return 0; }
int rp_pool_find(uint64_t a, uint64_t n, const uint8_t **m, uint64_t *s) {
    struct { nvn_gpu_buf b; uint64_t base, sz; } pools[5] = {
        { g_ubo_a, g_ubo_a_addr, 4096 },
        { g_ubo_hi, g_ubo_hi_addr, 2u << 20 },
        { g_ubo_vs, g_ubo_vs_addr, 4096 },
        { g_ubo_b, g_ubo_b_addr, 4096 },
        { g_ssbo_b, g_ssbo_b_addr, 4096 },
    };
    for (int i = 0; i < 5; i++) {
        if (pools[i].b && a >= pools[i].base && n <= pools[i].sz && a - pools[i].base <= pools[i].sz - n) {
            uint64_t off = a - pools[i].base;
            if (m) *m = (const uint8_t *)buf_cpu(pools[i].b) + off;
            if (s) *s = pools[i].sz - off;
            return 1;
        }
    }
    return 0;
}
nvn_gpu_buf rp_buf_for_null_storage(void) { return NULL; }
int rp_buf_resolve(nvn_gpu_cmd c, uint64_t a, uint64_t n, nvn_gpu_buf *b, uint64_t *o) {
    (void)c; (void)n;
    if (g_ubo_a && a >= g_ubo_a_addr && a < g_ubo_a_addr + 4096) { *b = g_ubo_a; *o = a - g_ubo_a_addr; return 1; }
    if (g_ubo_hi && a >= g_ubo_hi_addr && a < g_ubo_hi_addr + (2u << 20)) { *b = g_ubo_hi; *o = a - g_ubo_hi_addr; return 1; }
    if (g_ubo_vs && a >= g_ubo_vs_addr && a < g_ubo_vs_addr + 4096) { *b = g_ubo_vs; *o = a - g_ubo_vs_addr; return 1; }
    if (g_ubo_b && a >= g_ubo_b_addr && a < g_ubo_b_addr + 4096) { *b = g_ubo_b; *o = a - g_ubo_b_addr; return 1; }
    if (g_ssbo_b && a >= g_ssbo_b_addr && a < g_ssbo_b_addr + 4096) { *b = g_ssbo_b; *o = a - g_ssbo_b_addr; return 1; }
    return 0;
}
int rp_buf_gpu_pending(uint64_t a, uint64_t n) {
    (void)n;
    if (g_ubo_a && a >= g_ubo_a_addr && a < g_ubo_a_addr + 4096) return 1;
    if (g_ubo_hi && a >= g_ubo_hi_addr && a < g_ubo_hi_addr + (2u << 20)) return 1;
    if (g_ubo_b && a >= g_ubo_b_addr && a < g_ubo_b_addr + 4096) return 1;
    return 0;
}
int rp_buf_resolve_multi(int n, const uint64_t *a, const uint64_t *l, nvn_gpu_buf *b, uint64_t *o, unsigned char *ok) {
    for (int i = 0; i < n; i++) ok[i] = l[i] && rp_buf_resolve(NULL, a[i], l[i], &b[i], &o[i]);
    return 1;
}
void rp_view_pin_begin(void) {}
void rp_view_pin_end(void) {}
nvn_gpu_view rp_view_by_id(int id, nvn_gpu_cmd c, tex_t *t) {
    (void)c;
    if (t) {
        memset(t, 0, sizeof *t);
        t->d.target = NVN_TEXTURE_TARGET_2D;
        t->d.format = NVN_FORMAT_RGBA8;
        t->d.width = t->d.height = 4;
        t->d.depth = 1; t->d.levels = 1;
        t->serial = (uint64_t)(100 + id);
    }
    if (id == 1) return g_tex_views[0];
    if (id == 2) return g_tex_views[1];
    return NULL;
}
nvn_gpu_view rp_view_for(const tex_t *t, const view_t *v, nvn_gpu_cmd c) { (void)t; (void)v; (void)c; return NULL; }
uint32_t rp_storage_srgb_alias(uint32_t f) { (void)f; return 0; }
nvn_gpu_view rp_view_by_id_decl(int id, uint8_t tt, uint8_t cls, int elem, nvn_gpu_cmd c, tex_t *t) {
    (void)tt; (void)cls; (void)elem;
    return rp_view_by_id(id, c, t);
}
nvn_gpu_view rp_view_by_ubo_handle_decl(int i, uint8_t t, uint8_t k, nvn_gpu_cmd c, tex_t *o) {
    return rp_view_by_id_decl(i, t, k, 0, c, o);
}
void rp_decl_probe_begin(void) {}
int rp_decl_probe_end(void) { return 0; }
nvn_gpu_pool_table rp_pool_table(nvn_gpu_cmd c, int samp, int base, uint32_t n, uint8_t dtt, uint8_t dcls, const char **why) {
    (void)c; (void)samp; (void)base; (void)n; (void)dtt; (void)dcls;
    if (why) *why = "pool_table_unresolved";
    return NULL;
}
nvn_gpu_buf rp_pool_mark_buf(void){return NULL;} void rp_pool_unmarked_note(void){}   // 本夹具不出整池数组：已读标记缓冲没有
nvn_gpu_samp rp_sampler_for_query(void) { return g_samp; }
nvn_gpu_samp rp_samp_by_id(int id) { (void)id; return g_samp; }
nvn_gpu_samp rp_samp_for_tex(int sid, int tid) { (void)sid; (void)tid; return g_samp; }
nvn_gpu_samp rp_samp_or_default(int sid, int tid) { (void)sid; (void)tid; return g_samp; }
nvn_gpu_samp rp_samp_for_const_handle(int sid, int tid, int pb, int pn) { (void)sid; (void)tid; (void)pb; (void)pn; return g_samp; }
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
const char *nvn_plat_dir(int which) { (void)which; return NULL; }
const void *nvn_dirty_span(const void *a, size_t n) { (void)a; (void)n; return NULL; }
long nvn_dirty_page_gens(const void *s, const void *a, size_t l, uint64_t *g, size_t n) { (void)s; (void)a; (void)l; (void)g; (void)n; return -1; }
const p_set_rt *rp_pass_target(void) { return &target; }
int rp_pass_slot_attached(int i) { return i == 0; }
void rp_pass_slot_size(int i, uint32_t *w, uint32_t *h) { (void)i; *w = 32; *h = 4; }
void rp_pass_noatt_size(uint32_t *w, uint32_t *h) { *w = 32; *h = 4; }
void rp_pass_note_draw(int d) { (void)d; }
uint64_t rp_write_mark(void) { return 0; }
int rp_write_touched(uint64_t mark, uint64_t addr, uint64_t len) { (void)mark; (void)addr; (void)len; return 1; }
void rp_pass_prepare_draw(nvn_gpu_cmd c, uint32_t color_write_mask) { (void)c; (void)color_write_mask; }
void rp_pass_force_feedback(void) {}
void rp_pass_want_layered(nvn_gpu_cmd c, int layered) { (void)c; (void)layered; }
void rp_pass_land_reads(nvn_gpu_cmd c, const rp_pass_read *ts, int n) { (void)c; (void)ts; (void)n; }
int rp_pass_parked(void) { return 0; }
static int pass_began;
static int g_pass_load_keep;
int rp_pass_begin(nvn_gpu_cmd c) {
    if (pass_began) return 1;
    pass_began = 1;
    nvn_gpu_pass_desc pass = {0};
    pass.ncolor = 1; pass.color[0].view = target_view;
    pass.color[0].load = g_pass_load_keep ? NVN_GPU_LOAD_LOAD : NVN_GPU_LOAD_CLEAR;
    pass.color[0].store = NVN_GPU_STORE_STORE;
    pass.w = 32; pass.h = 4; pass.layers = 1;
    nvn_gpu_pass_begin(c, &pass);
    return 1;
}
int rp_pass_is_open(void) { return pass_began; }
void rp_pass_flush(nvn_gpu_cmd c) { if (pass_began) nvn_gpu_pass_end(c); pass_began = 0; }
void rp_pass_flush_for(nvn_gpu_cmd c,const tex_t*const*texs,int ntex,const uint64_t*spans,int nspan,const rp_pass_read*reads,int nread){(void)texs;(void)ntex;(void)spans;(void)nspan;(void)reads;(void)nread;rp_pass_flush(c);}   // 替身：按资源落地不在这里测，一律整体落地（同旧行为）

static const char profile_json[] = "{\"schema\":\"s2a-direct-profile-v1\",\"profileHash\":\"sha256-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\",\"capabilities\":{\"storageBufferOffsetAlignment\":16}}";
int s2a_direct_provider_compile_context(struct s2a_direct_compile_context *c) {
    memset(c, 0, sizeof *c); c->session = 4; c->generation = 6; c->direct_abi = 1;
    c->profile_json = profile_json; c->profile_bytes = sizeof profile_json - 1;
    c->profile_hash = "sha256-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    c->translator_closure = "libpack-dynset-test"; c->storage_buffer_offset_alignment = 16; return 0;
}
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
    uint64_t off[16], at = 0;
    for (int i = 0; i < n; i++) { off[i] = at; if (fwrite(r[i].d, 1, r[i].n, f) != r[i].n) { fclose(f); return -1; } at += r[i].n; }
    if (fclose(f)) return -1;
    uint8_t idx[64 + 24 * 16]; memset(idx, 0, sizeof idx);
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

static void upload_solid_tex(nvn_gpu_tex tex, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    uint8_t px[4 * 4 * 4];
    for (int i = 0; i < 16; i++) { px[i*4+0] = r; px[i*4+1] = g; px[i*4+2] = b; px[i*4+3] = a; }
    nvn_gpu_buf stg = make_buf(sizeof px, NVN_GPU_MEM_SHARED, px);
    nvn_gpu_cmd cmd = next_cmd();
    nvn_gpu_copy_buf_tex(cmd, stg, 0, 16, 64, tex, 0, 0, NULL);
    nvn_gpu_err e = {0};
    CHECK(OK(nvn_gpu_cmd_commit(cmd, ++g_fence_no, on_done, NULL, &e)), "upload tex commit");
    CHECK(OK(nvn_gpu_fence_wait(g_fence_no, S2A_TEST_FENCE_NS, &e)), "upload tex wait");
    nvn_gpu_buf_release(stg, NULL, NULL);
}

static void set_tile(int idx) {
    p_viewports vp = {0};
    vp.first = 0; vp.n = 1;
    vp.v[0][0] = (float)(idx * 4); vp.v[0][1] = 0.0f;
    vp.v[0][2] = 4.0f; vp.v[0][3] = 4.0f;
    vp.v[0][4] = 0.0f; vp.v[0][5] = 1.0f;
    p_scissor sc = { idx * 4, 0, 4, 4 };
    rp_state_op(OP_VIEWPORTS, &vp, sizeof vp);
    rp_state_op(OP_SCISSOR, &sc, sizeof sc);
}

static void check_tile_approx(const uint8_t img[32 * 4 * 4], int tile,
                              uint8_t r, uint8_t g, uint8_t b, uint8_t a, const char *tag) {
    int bad = 0;
    const uint8_t *first = NULL;
    for (int y = 0; y < 4; y++) {
        for (int x = 0; x < 4; x++) {
            const uint8_t *v = img + (y * 32 + tile * 4 + x) * 4;
            if (!first) first = v;
            if (abs((int)v[0] - (int)r) > 2 || abs((int)v[1] - (int)g) > 2 ||
                abs((int)v[2] - (int)b) > 2 || abs((int)v[3] - (int)a) > 2) bad++;
        }
    }
    CHECK(bad == 0, "%s (tile %d): pixel got (%u,%u,%u,%u) want (%u,%u,%u,%u) bad=%d",
          tag, tile, first[0], first[1], first[2], first[3], r, g, b, a, bad);
}

static void run_draw_sequence(const char *tag, const uint8_t *cs_spv, size_t cs_n) {
    /* 32x4 tiled render target (8 x 4x4 tiles) + 4x4 scratch RT for internal clear_rect + 2 source textures */
    nvn_gpu_tex rt = make_tex(32, 4, NVN_FORMAT_RGBA8, NVN_GPU_TEX_RENDER);
    nvn_gpu_tex scratch_rt = make_tex(4, 4, NVN_FORMAT_RGBA8, NVN_GPU_TEX_RENDER);
    nvn_gpu_tex t0 = make_tex(4, 4, NVN_FORMAT_RGBA8, NVN_GPU_TEX_SAMPLED);
    nvn_gpu_tex t1 = make_tex(4, 4, NVN_FORMAT_RGBA8, NVN_GPU_TEX_SAMPLED);
    target_view = make_view(rt); target_tex_backend = rt;
    nvn_gpu_view scratch_view = make_view(scratch_rt);
    g_tex_views[0] = make_view(t0); g_tex_views[1] = make_view(t1);
    samp_par sd;
    memset(&sd, 0, sizeof sd);
    nvn_gpu_err e = {0};
    CHECK(OK(nvn_gpu_samp_create(&sd, &g_samp, &e)), "%s: samp create", tag);
    upload_solid_tex(t0, 200, 100, 50, 255);
    upload_solid_tex(t1, 80, 160, 240, 255);

    memset(&target_tex, 0, sizeof target_tex);
    target_tex.d.target = NVN_TEXTURE_TARGET_2D; target_tex.d.format = NVN_FORMAT_RGBA8;
    target_tex.d.width = 32; target_tex.d.height = 4; target_tex.d.depth = 1; target_tex.d.levels = 1; target_tex.serial = 7;
    memset(&target, 0, sizeof target); target.n = 1; target.color[0] = &target_tex;

    float ubo_a_data[1024] = {0};
    ubo_a_data[0] = 0.5f; ubo_a_data[1] = 1.0f; ubo_a_data[2] = 1.0f; ubo_a_data[3] = 1.0f;         /* off 0 */
    ubo_a_data[64] = 1.0f; ubo_a_data[65] = 0.5f; ubo_a_data[66] = 1.0f; ubo_a_data[67] = 1.0f;     /* off 256 */
    ubo_a_data[128] = 0.25f; ubo_a_data[129] = 0.5f; ubo_a_data[130] = 0.25f; ubo_a_data[131] = 1.0f; /* off 512 */
    g_ubo_a = make_buf(sizeof ubo_a_data, NVN_GPU_MEM_SHARED, ubo_a_data);
    g_ubo_a_addr = (uint64_t)(uintptr_t)buf_cpu(g_ubo_a);

    float *hi_data = (float *)calloc(1, 2u << 20);
    float *hi_at = (float *)((uint8_t *)hi_data + 0x100100u);
    hi_at[0] = 0.5f; hi_at[1] = 0.5f; hi_at[2] = 0.5f; hi_at[3] = 1.0f;
    g_ubo_hi = make_buf(2u << 20, NVN_GPU_MEM_SHARED, hi_data);
    free(hi_data);
    g_ubo_hi_addr = (uint64_t)(uintptr_t)buf_cpu(g_ubo_hi);

    float ubo_vs_data[1024] = {0};
    g_ubo_vs = make_buf(sizeof ubo_vs_data, NVN_GPU_MEM_SHARED, ubo_vs_data);
    g_ubo_vs_addr = (uint64_t)(uintptr_t)buf_cpu(g_ubo_vs);

    uint32_t ubo_b_data[1024] = { 0x11223344u, 0x55667788u, 0x99AABBCCu, 0xDDEEFF00u };
    g_ubo_b = make_buf(sizeof ubo_b_data, NVN_GPU_MEM_SHARED, ubo_b_data);
    g_ubo_b_addr = (uint64_t)(uintptr_t)buf_cpu(g_ubo_b);

    g_ssbo_b = make_buf(4096, NVN_GPU_MEM_SHARED, NULL);
    memset(buf_cpu(g_ssbo_b), 0, 4096);
    g_ssbo_b_addr = (uint64_t)(uintptr_t)buf_cpu(g_ssbo_b);

    /* Create Compute shader/pipeline & buffers before opening the single combined CB */
    nvn_gpu_layout_ent ce[2] = {0};
    ce[0] = (nvn_gpu_layout_ent){ .set = 0, .binding = 5, .cls = NVN_GPU_RES_UBO, .access = NVN_GPU_ACC_R, .count = 1, .stages = 1u << NVN_GPU_SH_CS };
    ce[1] = (nvn_gpu_layout_ent){ .set = 0, .binding = 11, .cls = NVN_GPU_RES_SSBO, .access = NVN_GPU_ACC_W, .count = 1, .stages = 1u << NVN_GPU_SH_CS };
    nvn_gpu_layout cl = { .ent = ce, .nent = 2 };
    nvn_gpu_shader_src csrc = { .stage = NVN_GPU_SH_CS, .kind = NVN_GPU_BLOB_SPIRV, .blob = cs_spv, .bytes = cs_n, .entry = "main", .layout = &cl, .precompiled = 1 };
    nvn_gpu_shader csh = NULL; nvn_gpu_pipe cpipe = NULL;
    CHECK(OK(nvn_gpu_shader_load(&csrc, &csh, &e)), "%s CS load", tag);
    nvn_gpu_stage_desc cs_desc = { .sh = csh };
    CHECK(OK(nvn_gpu_cpipe_get(&cs_desc, NVN_GPU_PIPE_SYNC, &cpipe, &e)), "%s CS pipe", tag);
    uint32_t c_in[64] = { 0xCAFEBABEu, 0x13572468u, 0, 0 };
    nvn_gpu_buf c_ub = make_buf(sizeof c_in, NVN_GPU_MEM_SHARED, c_in);
    nvn_gpu_buf c_sb = make_buf(256, NVN_GPU_MEM_SHARED, NULL);
    memset(buf_cpu(c_sb), 0, 256);

    rp_draw_reset(); rp_shader_reset(); rp_state_reset();
    dpool_t tp = {0}, sp = {0}; tp.n = 7; sp.n = 9;
    p_set_pool pt = {&tp}, ps = {&sp};
    rp_state_op(OP_SET_TEX_POOL, &pt, sizeof pt);
    rp_state_op(OP_SET_SAMP_POOL, &ps, sizeof ps);

    p_bind_program_id ba = {&guest_prog_a, guest_prog_a.serial, 0x1f, 0};
    p_bind_program_id bb = {&guest_prog_b, guest_prog_b.serial, 0x1f, 0};
    p_bind_buf vs_cb = {0, 0, g_ubo_vs_addr, 256};
    p_bind_buf fs_cb0 = {1, 0, g_ubo_a_addr, 256};
    p_bind_buf fs_cb256 = {1, 0, g_ubo_a_addr + 256, 256};
    p_bind_buf fs_cb512 = {1, 0, g_ubo_a_addr + 512, 256};
    p_bind_tex1 fs_t0 = {1, 0, 1u | (0u << 20), 0, 0};
    p_bind_tex1 fs_t1 = {1, 0, 2u | (0u << 20), 0, 0};
    p_draw dr = {0}; dr.prim = 4; dr.count = 3; dr.instances = 1;

    /* === SINGLE COMMAND BUFFER covering D1..D8c with independent tile pixels === */
#ifdef S2A_WRAP_BINDDS_TEST
    bds_spy_reset();
#endif
    {
        nvn_gpu_cmd cmd = next_cmd();
        pass_began = 0; g_pass_load_keep = 0;

        /* Tile 0: D1 (initial Prog A: Tex0 * off 0) + D2 (exact same-state repeat in SAME CB & pass -> clean skip!) */
        CHECK(rp_state_op(OP_BIND_PROGRAM, &ba, sizeof ba + 8), "%s: bind prog A", tag);
        rp_state_op(OP_BIND_UBO, &vs_cb, sizeof vs_cb);
        rp_state_op(OP_BIND_UBO, &fs_cb0, sizeof fs_cb0);
        rp_state_op(OP_BIND_TEX1, &fs_t0, sizeof fs_t0);
        set_tile(0);
        rp_draw(cmd, &dr, NULL, &dr); /* D1 */
        rp_draw(cmd, &dr, NULL, &dr); /* D2: identical state, zero op changes */

        /* Tile 1: D3 (same CB & pass: pure UBO dynamic offset 0 -> 256, set 0 untouched) */
        set_tile(1);
        rp_state_op(OP_BIND_UBO, &fs_cb256, sizeof fs_cb256);
        rp_draw(cmd, &dr, NULL, &dr);

        /* Tile 2: D4 (same CB & pass: swap Tex0 -> Tex1, keep UBO off 256) */
        set_tile(2);
        rp_state_op(OP_BIND_TEX1, &fs_t1, sizeof fs_t1);
        rp_draw(cmd, &dr, NULL, &dr);

        /* Tile 3: D5 (same CB & pass: swap UBO buf + hi-offset via nvn_vk_dbg_dyn_split(20), off=0x100100) */
        set_tile(3);
        nvn_vk_dbg_dyn_split(20);
        p_bind_buf fs_cbhi = {1, 0, g_ubo_hi_addr + 0x100100u, 256};
        rp_state_op(OP_BIND_UBO, &fs_cbhi, sizeof fs_cbhi);
        rp_draw(cmd, &dr, NULL, &dr);
        nvn_vk_dbg_dyn_split(0);

        /* Tile 4: D6 (same CB & pass: A -> B -> A back to Tex0 + UBO A off 0 -> hits desc_memo on both set 0 & set 1!) */
        set_tile(4);
        rp_state_op(OP_BIND_TEX1, &fs_t0, sizeof fs_t0);
        rp_state_op(OP_BIND_UBO, &fs_cb0, sizeof fs_cb0);
        rp_draw(cmd, &dr, NULL, &dr);

        /* Tile 5: D7 (same CB & pass: layout switch to Prog B SSBO + UBO) */
        set_tile(5);
        CHECK(rp_state_op(OP_BIND_PROGRAM, &bb, sizeof bb + 8), "%s: bind prog B", tag);
        p_bind_buf fs_cbb = {1, 0, g_ubo_b_addr, 256};
        p_bind_buf fs_sb = {1, 0, g_ssbo_b_addr, 256};
        rp_state_op(OP_BIND_UBO, &fs_cbb, sizeof fs_cbb);
        rp_state_op(OP_BIND_SSBO, &fs_sb, sizeof fs_sb);
        rp_draw(cmd, &dr, NULL, &dr);
        rp_pass_flush(cmd);

        /* D8a (SAME CB): Compute dispatch (set 0 untouched!) */
        nvn_gpu_set_pipe(cmd, cpipe);
        nvn_gpu_binding cb[2] = {
            { .ent = 0, .cls = NVN_GPU_RES_UBO, .u = { .b = { c_ub, 0, 256 } } },
            { .ent = 1, .cls = NVN_GPU_RES_SSBO, .u = { .b = { c_sb, 0, 256 } } },
        };
        nvn_gpu_bind(cmd, NVN_GPU_SH_CS, cb, 2);
        nvn_gpu_dispatch(cmd, cpipe, 1, 1, 1, NULL, 0);

        /* D8b (SAME CB): Internal clear_rect pass on scratch RT (overwrites backend desc/pipe state) */
        nvn_gpu_pass_desc pd = {0}; pd.ncolor = 1; pd.color[0].view = scratch_view;
        pd.color[0].load = NVN_GPU_LOAD_CLEAR; pd.color[0].store = NVN_GPU_STORE_STORE;
        pd.w = pd.h = 4; pd.layers = 1;
        nvn_gpu_pass_begin(cmd, &pd);
        nvn_gpu_clear clr = {0};
        clr.color = 0; clr.color_mask = 0xf; clr.value.f[3] = 1.0f; clr.w = 4; clr.h = 4;
        nvn_gpu_clear_rect(cmd, &clr);
        nvn_gpu_pass_end(cmd);

        /* Tile 6: D8c (SAME CB, LOAD_LOAD pass): back to Prog A (Tex1 * off 512) after CS + clear_rect! */
        g_pass_load_keep = 1;
        set_tile(6);
        CHECK(rp_state_op(OP_BIND_PROGRAM, &ba, sizeof ba + 8), "%s: same-CB rebind prog A", tag);
        rp_state_op(OP_BIND_TEX1, &fs_t1, sizeof fs_t1);
        rp_state_op(OP_BIND_UBO, &fs_cb512, sizeof fs_cb512);
        rp_draw(cmd, &dr, NULL, &dr);
        rp_pass_flush(cmd);

        nvn_gpu_buf rb = make_buf(32 * 4 * 4, NVN_GPU_MEM_SHARED, NULL);
        memset(buf_cpu(rb), 0xEE, 32 * 4 * 4);
        nvn_gpu_copy_tex_buf(cmd, target_tex_backend, 0, 0, NULL, rb, 0, 32 * 4, 32 * 4 * 4);
        CHECK(OK(nvn_gpu_cmd_commit(cmd, ++g_fence_no, on_done, NULL, &e)), "%s: same-CB commit %s", tag, e.why);
        CHECK(OK(nvn_gpu_fence_wait(g_fence_no, S2A_TEST_FENCE_NS, &e)), "%s: same-CB wait %s", tag, e.why);

        uint8_t img[32 * 4 * 4];
        memcpy(img, buf_cpu(rb), sizeof img);
        nvn_gpu_buf_release(rb, NULL, NULL);

        check_tile_approx(img, 0, 100, 100, 50, 255, "sameCB-D1+D2-skip");
        check_tile_approx(img, 1, 200, 50, 50, 255, "sameCB-D3-pure-off");
        check_tile_approx(img, 2, 80, 80, 240, 255, "sameCB-D4-tex-swap");
        check_tile_approx(img, 3, 40, 80, 120, 255, "sameCB-D5-hi-off");
        check_tile_approx(img, 4, 100, 100, 50, 255, "sameCB-D6-ABA-memo");
        check_tile_approx(img, 5, 64, 128, 191, 255, "sameCB-D7-progB-px");
        check_tile_approx(img, 6, 20, 80, 60, 255, "sameCB-D8c-post-CS-clear");

        const uint32_t *out_w = (const uint32_t *)buf_cpu(g_ssbo_b);
        CHECK(out_w[0] == 0x11223344u && out_w[1] == 0x55667788u &&
              out_w[2] == 0x99AABBCCu && out_w[3] == 0xDDEEFF00u,
              "%s sameCB-D7-progB-ssbo: got %08x %08x %08x %08x", tag, out_w[0], out_w[1], out_w[2], out_w[3]);
        const uint32_t *cw = (const uint32_t *)buf_cpu(c_sb);
        CHECK(cw[0] == (0xCAFEBABEu ^ 0x5A5A5A5Au) && cw[1] == 0x13572468u,
              "%s sameCB-D8a-CS readback %08x %08x", tag, cw[0], cw[1]);
    }

    /* === FRESH COMMAND BUFFER D9 (Tile 7: Prog A Tex0 * off 256) === */
    {
        nvn_gpu_cmd cmd2 = next_cmd();
        pass_began = 0; g_pass_load_keep = 0;
        set_tile(7);
        rp_state_op(OP_BIND_TEX1, &fs_t0, sizeof fs_t0);
        rp_state_op(OP_BIND_UBO, &fs_cb256, sizeof fs_cb256);
        rp_draw(cmd2, &dr, NULL, &dr);
        rp_pass_flush(cmd2);
        nvn_gpu_buf rb2 = make_buf(32 * 4 * 4, NVN_GPU_MEM_SHARED, NULL);
        memset(buf_cpu(rb2), 0xEE, 32 * 4 * 4);
        nvn_gpu_copy_tex_buf(cmd2, target_tex_backend, 0, 0, NULL, rb2, 0, 32 * 4, 32 * 4 * 4);
        CHECK(OK(nvn_gpu_cmd_commit(cmd2, ++g_fence_no, on_done, NULL, &e)), "%s: freshCB-D9 commit %s", tag, e.why);
        CHECK(OK(nvn_gpu_fence_wait(g_fence_no, S2A_TEST_FENCE_NS, &e)), "%s: freshCB-D9 wait %s", tag, e.why);
        uint8_t img2[32 * 4 * 4];
        memcpy(img2, buf_cpu(rb2), sizeof img2);
        nvn_gpu_buf_release(rb2, NULL, NULL);
        check_tile_approx(img2, 7, 200, 50, 50, 255, "freshCB-D9-recovery");
    }

#ifdef S2A_WRAP_BINDDS_TEST
    {
        pthread_mutex_lock(&g_bds_spy_mu);
        uint32_t nrec = g_bds_spy_n;
        bds_spy_rec_t recs[64];
        if (nrec > 64) nrec = 64;
        memcpy(recs, g_bds_spy, nrec * sizeof recs[0]);
        pthread_mutex_unlock(&g_bds_spy_mu);
        CHECK(nrec == 9, "%s spy: expected 9 BindDS calls, got %u", tag, nrec);
        if (nrec == 9) {
            if (g_flag_dynset && g_flag_memo) {
                /* Exact partial-bind sequence verification on real driver vkCmdBindDescriptorSets
                 * (when nvk_desc_range_bind=0, all graphics binds restore full [0, nset) + full dynamic offsets):
                 * [0] D1 fresh CB:           (0, 2, 4)
                 * (D2 clean-skip: no call)
                 * [1] D3 pure dyn offset:    (1, 1, 4) [full: (0, 2, 4)] same layout
                 * [2] D4 pure tex swap:      (0, 1, 0) [full: (0, 2, 4)] same layout
                 * [3] D5 set1 buf/hi-offset: (1, 1, 4) [full: (0, 2, 4)] same layout
                 * [4] D6 both sets dirty:    (0, 2, 4) same layout (single call, not split!)
                 * [5] D7 layout switch (B):  (0, 2, 3) different layout
                 * [6] D8a CS dispatch:       COMPUTE (0, 1, 0)
                 * [7] D8c post-CS+clear:     (0, 2, 4) same layout as D1
                 * [8] D9 fresh CB:           (0, 2, 4) same layout as D1 */
                const int full_bind = (g_flag_desc_range_bind == 0);
                const struct { uint32_t bp, first, cnt, ndyn; int same_pl0; const char *name; } want[9] = {
                    { VK_PIPELINE_BIND_POINT_GRAPHICS, 0, 2, 4,  1, "D1-init" },
                    { VK_PIPELINE_BIND_POINT_GRAPHICS, full_bind ? 0u : 1u, full_bind ? 2u : 1u, 4,  1, "D3-pure-dyn" },
                    { VK_PIPELINE_BIND_POINT_GRAPHICS, 0, full_bind ? 2u : 1u, full_bind ? 4u : 0u,  1, "D4-pure-tex" },
                    { VK_PIPELINE_BIND_POINT_GRAPHICS, full_bind ? 0u : 1u, full_bind ? 2u : 1u, 4,  1, "D5-set1-hi-off" },
                    { VK_PIPELINE_BIND_POINT_GRAPHICS, 0, 2, 4,  1, "D6-both-dirty" },
                    { VK_PIPELINE_BIND_POINT_GRAPHICS, 0, 2, 3, -1, "D7-layout-switch" },
                    { VK_PIPELINE_BIND_POINT_COMPUTE,  0, 1, 0,  0, "D8a-compute" },
                    { VK_PIPELINE_BIND_POINT_GRAPHICS, 0, 2, 4,  1, "D8c-post-cs-clear" },
                    { VK_PIPELINE_BIND_POINT_GRAPHICS, 0, 2, 4,  1, "D9-fresh-cb" },
                };
                for (int i = 0; i < 9; i++) {
                    CHECK(recs[i].bp == want[i].bp && recs[i].first == want[i].first &&
                          recs[i].cnt == want[i].cnt && recs[i].ndyn == want[i].ndyn,
                          "%s spy[%d %s]: got bp=%u (%u,%u) ndyn=%u want bp=%u (%u,%u) ndyn=%u",
                          tag, i, want[i].name, recs[i].bp, recs[i].first, recs[i].cnt, recs[i].ndyn,
                          want[i].bp, want[i].first, want[i].cnt, want[i].ndyn);
                    if (want[i].same_pl0 > 0)
                        CHECK(recs[i].layout == recs[0].layout, "%s spy[%d %s]: expected same layout", tag, i, want[i].name);
                    else if (want[i].same_pl0 < 0)
                        CHECK(recs[i].layout != recs[0].layout, "%s spy[%d %s]: expected different layout", tag, i, want[i].name);
                }
            } else {
                for (int i = 0; i < 9; i++) {
                    CHECK(recs[i].first == 0 && recs[i].cnt == 1,
                          "%s spy[%d] OFF: got (%u,%u) want (0,1)", tag, i, recs[i].first, recs[i].cnt);
                }
            }
        }
    }
#endif

    rp_draw_reset(); rp_shader_reset();
    nvn_gpu_buf_release(c_ub, NULL, NULL); nvn_gpu_buf_release(c_sb, NULL, NULL);
    nvn_gpu_shader_release(csh);
    nvn_gpu_buf_release(g_ubo_a, NULL, NULL); g_ubo_a = NULL;
    nvn_gpu_buf_release(g_ubo_hi, NULL, NULL); g_ubo_hi = NULL;
    nvn_gpu_buf_release(g_ubo_vs, NULL, NULL); g_ubo_vs = NULL;
    nvn_gpu_buf_release(g_ubo_b, NULL, NULL); g_ubo_b = NULL;
    nvn_gpu_buf_release(g_ssbo_b, NULL, NULL); g_ssbo_b = NULL;
    nvn_gpu_samp_release(g_samp); g_samp = NULL;
    nvn_gpu_view_release(g_tex_views[0]); nvn_gpu_view_release(g_tex_views[1]);
    nvn_gpu_view_release(scratch_view); nvn_gpu_view_release(target_view);
    nvn_gpu_tex_release(t0); nvn_gpu_tex_release(t1); nvn_gpu_tex_release(scratch_rt); nvn_gpu_tex_release(rt);
}

static void setup_libpack_container(const char *root, const uint8_t *vs_spv, size_t vs_n,
                                    const uint8_t *fs_a_spv, size_t fs_a_n,
                                    const uint8_t *fs_b_spv, size_t fs_b_n) {
    char dir[1100];
    mkdir(root, 0700);
    snprintf(dir, sizeof dir, "%s/shaders", root); mkdir(dir, 0700);
    snprintf(dir, sizeof dir, "%s/shaders/direct", root); mkdir(dir, 0700);
    snprintf(dir, sizeof dir, "%s/shaders/direct/b-%s-vk", root, DMSH_CHAIN); mkdir(dir, 0700);
    char hvs[17], hfa[17], hfb[17];
    for (int b = 0; b < 8; b++) {
        snprintf(hvs + 2*b, 3, "%02x", guest_keys_a[0][b]);
        snprintf(hfa + 2*b, 3, "%02x", guest_keys_a[1][b]);
        snprintf(hfb + 2*b, 3, "%02x", guest_keys_b[1][b]);
    }
    char jvs[512], jfa[768], jfb[768];
    snprintf(jvs, sizeof jvs,
        "{\"stage\":\"vs\",\"dm_ctl\":\"%s\",\"bindings\":["
        "{\"msl_name\":\"vp_c3\",\"kind\":\"cbuf\",\"reg\":0,\"arg_id\":0},"
        "{\"msl_name\":\"support_buffer\",\"kind\":\"support\",\"arg_id\":8}],\"vertex_inputs\":[]}", hvs);
    snprintf(jfa, sizeof jfa,
        "{\"stage\":\"ps\",\"dm_ctl\":\"%s\",\"bindings\":["
        "{\"msl_name\":\"fp_c3\",\"kind\":\"cbuf\",\"reg\":0,\"arg_id\":0},"
        "{\"msl_name\":\"fp_tex0\",\"kind\":\"tex\",\"reg\":0,\"arg_id\":1},"
        "{\"msl_name\":\"support_buffer\",\"kind\":\"support\",\"arg_id\":8}]}", hfa);
    snprintf(jfb, sizeof jfb,
        "{\"stage\":\"ps\",\"dm_ctl\":\"%s\",\"bindings\":["
        "{\"msl_name\":\"fp_c3\",\"kind\":\"cbuf\",\"reg\":0,\"arg_id\":0},"
        "{\"msl_name\":\"fp_sbuf0\",\"kind\":\"sbuf\",\"reg\":0,\"rw\":true,\"arg_id\":2}]}", hfb);
    struct rec r[6] = {
        {key64(guest_keys_a[0]), 1, (const uint8_t *)jvs, strlen(jvs)},
        {key64(guest_keys_a[0]), 52, vs_spv, vs_n},
        {key64(guest_keys_a[1]), 1, (const uint8_t *)jfa, strlen(jfa)},
        {key64(guest_keys_a[1]), 52, fs_a_spv, fs_a_n},
        {key64(guest_keys_b[1]), 1, (const uint8_t *)jfb, strlen(jfb)},
        {key64(guest_keys_b[1]), 52, fs_b_spv, fs_b_n},
    };
    CHECK(write_container(dir, r, 6) == 0, "write libpack container");
    snprintf(dir, sizeof dir, "%s/shaders/direct/shader_pairs.tsv", root);
    FILE *pf = fopen(dir, "w");
    CHECK(pf != NULL, "write shader_pairs.tsv");
    if (pf) {
        fprintf(pf, "%s\t%s\n", hvs, hfa);
        fclose(pf);
    }
    setenv("S2A_SHADER_REVISION_ROOT", root, 1);
}

static int never_stop(void *user) { (void)user; return 0; }

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    case_dir = argv[1];
    char path[1100];
    size_t vs_n = 0, fa_n = 0, fb_n = 0, cs_n = 0;
    snprintf(path, sizeof path, "%s/libpack_dynset.vert.spv", case_dir); uint8_t *vs_spv = read_file(path, &vs_n);
    snprintf(path, sizeof path, "%s/libpack_dynset_tex.frag.spv", case_dir); uint8_t *fa_spv = read_file(path, &fa_n);
    snprintf(path, sizeof path, "%s/libpack_dynset_ssbo.frag.spv", case_dir); uint8_t *fb_spv = read_file(path, &fb_n);
    snprintf(path, sizeof path, "%s/libpack_dynset.comp.spv", case_dir); uint8_t *cs_spv = read_file(path, &cs_n);
    if (!vs_spv || !fa_spv || !fb_spv || !cs_spv) return 2;

    memset(&guest_prog_a, 0, sizeof guest_prog_a);
    guest_prog_a.magic = MAGIC('P','R','O','G'); guest_prog_a.serial = 200; guest_prog_a.nstage = 2;
    guest_prog_b = guest_prog_a; guest_prog_b.serial = 201;
    memset(guest_stages_ab, 0xff, sizeof guest_stages_ab);
    guest_stages_ab[0] = 0; guest_stages_ab[1] = 1;

    /* Register 3 distinct guest sources (VS, FS_A, FS_B) */
    uint8_t *key_dst[3] = { guest_keys_a[0], guest_keys_a[1], guest_keys_b[1] };
    unsigned st_of[3] = { 0, 1, 1 };
    for (int i = 0; i < 3; i++) {
        uint8_t code[16], ctl[0x760] = {0}, digest[32];
        memset(code, 0x30 + i, sizeof code);
        put32(ctl + 0x20, sizeof ctl);
        s2a_sha256 h; s2a_sha256_init(&h); s2a_sha256_update(&h, ctl, sizeof ctl);
        s2a_sha256_update(&h, code, sizeof code); s2a_sha256_final(&h, digest);
        if (s2a_source_keep(digest, st_of[i], code, sizeof code, ctl, sizeof ctl)) return 2;
        memcpy(key_dst[i], digest, 8);
    }
    memcpy(guest_keys_b[0], guest_keys_a[0], 8);

    char root[1024];
    snprintf(root, sizeof root, "%s/sha256-1111111111111111111111111111111111111111111111111111111111111111", case_dir);
    setup_libpack_container(root, vs_spv, vs_n, fa_spv, fa_n, fb_spv, fb_n);

    char why[256] = {0};
    if (s2a_vk_device_create(&g_dev, why, sizeof why)) { fprintf(stderr, "device: %s\n", why); return 2; }
    printf("device: %s (%s)\n", g_dev.properties.deviceName, g_dev.driver_name);

    /* Mode 2: Cross-process cache domain & warm-marker isolation step */
    if (argc == 9 && !strcmp(argv[2], "--cache-step")) {
        const char *cdir = argv[3];
        const char *sdir = argv[4];
        g_flag_dynset = atoi(argv[5]);
        int want_loaded = atoi(argv[6]);
        int want_persist = atoi(argv[7]);
        int want_warm = atoi(argv[8]);
        g_flag_memo = 1; g_flag_dq = 1; g_flag_cold = 0; g_flag_ddiag = 1; g_flag_pipe_cache = 1; g_flag_no_gpl = 1;
        g_dev.graphics_pipeline_library_enabled = 0;
        if (sdir && sdir[0]) {
            mkdir(sdir, 0700);
            setenv("S2A_DIRECT_CACHE_DIR", sdir, 1);
        }
        memset(&g_desc, 0, sizeof g_desc);
        g_desc.host_device = &g_dev; g_desc.app_label = "libpack-dynset-cache"; g_desc.cache_dir = cdir;
        CHECK(open_backend(), "cache-step open");
        struct nvk_driver_cache_status st = {0};
        CHECK(nvn_gpu_vk_pipe_cache_status(&st, 0), "cache-step status");
        int is_loaded = st.loaded_bytes > NVK_PIPELINE_CACHE_HEADER_BYTES;
        CHECK(is_loaded == want_loaded, "cache-step dynset=%d loaded=%d (bytes=%zu) want=%d",
              g_flag_dynset, is_loaded, st.loaded_bytes, want_loaded);
        CHECK((st.persistent != 0) == want_persist, "cache-step dynset=%d persistent=%d want=%d", g_flag_dynset, st.persistent, want_persist);

        struct nvk_gfx_warm_plan *wplan = NULL;
        int wcnt = nvk_gfx_warm_begin(&wplan, never_stop, NULL);
        CHECK(wcnt == want_warm, "cache-step dynset=%d warm_cnt=%d want=%d", g_flag_dynset, wcnt, want_warm);
        if (wplan) {
            for (int wi = 0; wi < wcnt; wi++) nvk_gfx_warm_build(wplan, (size_t)wi);
            nvk_gfx_warm_finished(wplan);
            if (want_persist) {
                nvn_gpu_vk_pipe_cache_flush(1ull);
                for (int tries = 0; tries < 100; tries++) {
                    nvk_gfx_warm_persist(wplan);
                    struct nvk_driver_cache_status cur = {0};
                    if (nvn_gpu_vk_pipe_cache_status(&cur, 0) && cur.committed > 0 && !cur.saving) {
                        nvk_gfx_warm_persist(wplan);
                        break;
                    }
                    struct timespec ts = { 0, 20000000L };
                    nanosleep(&ts, NULL);
                }
            }
            nvk_gfx_warm_end(wplan);
        }

        run_draw_sequence("cache-step", cs_spv, cs_n);
        nvn_gpu_err ce = {0};
        CHECK(OK(nvn_gpu_close(S2A_TEST_FENCE_NS, &ce)), "cache-step close");
        s2a_vk_device_destroy(&g_dev, 1);
        free(vs_spv); free(fa_spv); free(fb_spv); free(cs_spv);
        printf("libpack dynset cache-step (dynset=%d loaded=%d loaded_bytes=%zu persistent=%d warm=%d): failures=%d\n",
               g_flag_dynset, is_loaded, st.loaded_bytes, st.persistent, wcnt, g_fail);
        return g_fail ? 1 : 0;
    }

    /* Mode 3: Mid-session nvk_dq_drain_diag 0 -> 1 flip reusing PSO built while diag=0 */
    if (argc == 4 && !strcmp(argv[2], "--diag-flip")) {
        int ds = atoi(argv[3]);
        g_flag_dq = 1; g_flag_memo = 1; g_flag_dynset = ds; g_flag_cold = 0;
        g_flag_ddiag = 0; g_flag_pipe_cache = 0;
        g_bds_log[0] = 0; g_rec_log[0] = 0;
        memset(&g_desc, 0, sizeof g_desc); g_desc.host_device = &g_dev; g_desc.app_label = "diag-flip";
        CHECK(open_backend(), "diag-flip open");

        /* Build & draw Prog A while nvk_dq_drain_diag == 0 (PSO cached in pipe table) */
        nvn_gpu_tex rt = make_tex(32, 4, NVN_FORMAT_RGBA8, NVN_GPU_TEX_RENDER);
        nvn_gpu_tex t0 = make_tex(4, 4, NVN_FORMAT_RGBA8, NVN_GPU_TEX_SAMPLED);
        target_view = make_view(rt); target_tex_backend = rt;
        g_tex_views[0] = make_view(t0); g_tex_views[1] = g_tex_views[0];
        samp_par sd; memset(&sd, 0, sizeof sd);
        nvn_gpu_err e = {0};
        CHECK(OK(nvn_gpu_samp_create(&sd, &g_samp, &e)), "diag-flip samp");
        upload_solid_tex(t0, 200, 100, 50, 255);
        memset(&target_tex, 0, sizeof target_tex);
        target_tex.d.target = NVN_TEXTURE_TARGET_2D; target_tex.d.format = NVN_FORMAT_RGBA8;
        target_tex.d.width = 32; target_tex.d.height = 4; target_tex.d.depth = 1; target_tex.d.levels = 1; target_tex.serial = 7;
        memset(&target, 0, sizeof target); target.n = 1; target.color[0] = &target_tex;
        float ubo_a_data[1024] = {0};
        ubo_a_data[0] = 0.5f; ubo_a_data[1] = 1.0f; ubo_a_data[2] = 1.0f; ubo_a_data[3] = 1.0f;
        g_ubo_a = make_buf(sizeof ubo_a_data, NVN_GPU_MEM_SHARED, ubo_a_data);
        g_ubo_a_addr = (uint64_t)(uintptr_t)buf_cpu(g_ubo_a);
        float ubo_vs_data[1024] = {0};
        g_ubo_vs = make_buf(sizeof ubo_vs_data, NVN_GPU_MEM_SHARED, ubo_vs_data);
        g_ubo_vs_addr = (uint64_t)(uintptr_t)buf_cpu(g_ubo_vs);
        rp_draw_reset(); rp_shader_reset(); rp_state_reset();
        dpool_t tp = {0}, sp = {0}; tp.n = 7; sp.n = 9;
        p_set_pool pt = {&tp}, ps = {&sp};
        rp_state_op(OP_SET_TEX_POOL, &pt, sizeof pt);
        rp_state_op(OP_SET_SAMP_POOL, &ps, sizeof ps);
        p_bind_program_id ba = {&guest_prog_a, guest_prog_a.serial, 0x1f, 0};
        CHECK(rp_state_op(OP_BIND_PROGRAM, &ba, sizeof ba + 8), "diag-flip bind prog A");
        p_bind_buf vs_cb = {0, 0, g_ubo_vs_addr, 256};
        p_bind_buf fs_cb0 = {1, 0, g_ubo_a_addr, 256};
        p_bind_tex1 fs_t0 = {1, 0, 1u | (0u << 20), 0, 0};
        rp_state_op(OP_BIND_UBO, &vs_cb, sizeof vs_cb);
        rp_state_op(OP_BIND_UBO, &fs_cb0, sizeof fs_cb0);
        rp_state_op(OP_BIND_TEX1, &fs_t0, sizeof fs_t0);
        set_tile(0);
        p_draw dr = {0}; dr.prim = 4; dr.count = 3; dr.instances = 1;
        {
            nvn_gpu_cmd cmd = next_cmd(); pass_began = 0; g_pass_load_keep = 0;
            rp_draw(cmd, &dr, NULL, &dr); rp_pass_flush(cmd);
            CHECK(OK(nvn_gpu_cmd_commit(cmd, ++g_fence_no, on_done, NULL, &e)), "diag-flip pre-commit");
            CHECK(OK(nvn_gpu_fence_wait(g_fence_no, S2A_TEST_FENCE_NS, &e)), "diag-flip pre-wait");
        }
        /* Flip diag 0 -> 1 mid-session and reuse the EXACT same cached PSO across 65 submits (crosses dq_poll & 63) */
        g_flag_ddiag = 1;
        for (int k = 0; k < 66; k++) {
            nvn_gpu_cmd cmd = next_cmd(); pass_began = 0; g_pass_load_keep = 0;
            rp_draw(cmd, &dr, NULL, &dr); rp_pass_flush(cmd);
            CHECK(OK(nvn_gpu_cmd_commit(cmd, ++g_fence_no, on_done, NULL, &e)), "diag-flip loop commit %d", k);
            CHECK(OK(nvn_gpu_fence_wait(g_fence_no, S2A_TEST_FENCE_NS, &e)), "diag-flip loop wait %d", k);
        }
        rp_draw_reset(); rp_shader_reset();
        nvn_gpu_buf_release(g_ubo_a, NULL, NULL); g_ubo_a = NULL;
        nvn_gpu_buf_release(g_ubo_vs, NULL, NULL); g_ubo_vs = NULL;
        nvn_gpu_samp_release(g_samp); g_samp = NULL;
        nvn_gpu_view_release(g_tex_views[0]); nvn_gpu_view_release(target_view);
        nvn_gpu_tex_release(t0); nvn_gpu_tex_release(rt);
        nvn_gpu_err ce = {0};
        CHECK(OK(nvn_gpu_close(S2A_TEST_FENCE_NS, &ce)), "diag-flip close");
        unsigned long long lp_split = 0, lp_mixed = 0, lp_dyn = 0, lp_stc = 0, nonlib = 0, cs = 0, in = 0;
        unsigned long long rng_s01 = 0, rng_s1 = 0, rng_s0 = 0;
        unsigned long long ndyn = 0, co_stc = 0, mh = 0, mm = 0, rec_ns = 0, rec_cnt = 0;
        int parsed = sscanf(g_bds_log,
            "nvk dq-drain-sites: bindds=[lp_split=%llu,lp_mixed=%llu,lp_dyn=%llu,lp_stc=%llu,nonlib=%llu,cs=%llu,int=%llu] rng=[s01=%llu,s1=%llu,s0=%llu] ndyn=%llu co_stc=%llu memo=[hit=%llu,miss=%llu] rec_bind_ns=%llu rec_bind_cnt=%llu",
            &lp_split, &lp_mixed, &lp_dyn, &lp_stc, &nonlib, &cs, &in,
            &rng_s01, &rng_s1, &rng_s0, &ndyn, &co_stc, &mh, &mm, &rec_ns, &rec_cnt);
        CHECK(parsed == 16, "diag-flip ds=%d unparsed: '%s'", ds, g_bds_log);
        if (ds == 1) {
            CHECK(lp_split > 0 && lp_mixed == 0 && nonlib == 0 && co_stc == 0 && rec_cnt > 0 &&
                  rng_s01 == lp_split && rng_s1 == 0 && rng_s0 == 0,
                  "diag-flip ds=1 misclassified: %s", g_bds_log);
        } else {
            CHECK(lp_mixed > 0 && lp_split == 0 && nonlib == 0 && co_stc > 0 && rec_cnt > 0 &&
                  rng_s01 == 0 && rng_s1 == 0 && rng_s0 == 0,
                  "diag-flip ds=0 misclassified: %s", g_bds_log);
        }
        printf("  diag-flip ds=%d: %s\n", ds, g_bds_log);
        s2a_vk_device_destroy(&g_dev, 1);
        free(vs_spv); free(fa_spv); free(fb_spv); free(cs_spv);
        printf("libpack dynset diag-flip ds=%d: failures=%d\n", ds, g_fail);
        return g_fail ? 1 : 0;
    }

    /* Mode 4: Runtime isolation switch nvk_desc_range_bind=0 under both nvk_playout_dedup=1 and =0 */
    if (argc == 3 && !strcmp(argv[2], "--full-bind-off")) {
        for (int pd = 1; pd >= 0; pd--) {
            for (int dq = 1; dq >= 0; dq--) {
                char tag[64];
                snprintf(tag, sizeof tag, "full-bind-off-pd%d-dq%d", pd, dq);
                g_flag_dq = dq; g_flag_memo = 1; g_flag_dynset = 1; g_flag_cold = 0;
                g_flag_desc_range_bind = 0;
                g_flag_playout_dedup = pd;
                g_flag_ddiag = (dq == 1) ? 1 : 0;
                g_flag_pipe_cache = 0;
                g_bds_log[0] = 0;
                g_rec_log[0] = 0;
                memset(&g_desc, 0, sizeof g_desc); g_desc.host_device = &g_dev; g_desc.app_label = tag;
                CHECK(open_backend(), "%s open", tag);
                run_draw_sequence(tag, cs_spv, cs_n);
                nvn_gpu_err ce = {0};
                CHECK(OK(nvn_gpu_close(S2A_TEST_FENCE_NS, &ce)), "%s close", tag);
                if (g_flag_ddiag) {
                    unsigned long long lp_split = 0, lp_mixed = 0, lp_dyn = 0, lp_stc = 0, nonlib = 0, cs = 0, in = 0;
                    unsigned long long rng_s01 = 0, rng_s1 = 0, rng_s0 = 0;
                    unsigned long long ndyn = 0, co_stc = 0, mh = 0, mm = 0, rec_ns = 0, rec_cnt = 0;
                    int parsed = sscanf(g_bds_log,
                        "nvk dq-drain-sites: bindds=[lp_split=%llu,lp_mixed=%llu,lp_dyn=%llu,lp_stc=%llu,nonlib=%llu,cs=%llu,int=%llu] rng=[s01=%llu,s1=%llu,s0=%llu] ndyn=%llu co_stc=%llu memo=[hit=%llu,miss=%llu] rec_bind_ns=%llu rec_bind_cnt=%llu",
                        &lp_split, &lp_mixed, &lp_dyn, &lp_stc, &nonlib, &cs, &in,
                        &rng_s01, &rng_s1, &rng_s0, &ndyn, &co_stc, &mh, &mm, &rec_ns, &rec_cnt);
                    CHECK(parsed == 16, "%s bindds diag line missing/unparsed: '%s'", tag, g_bds_log);
                    CHECK(lp_split == 8 && lp_mixed == 0 && co_stc == 0 &&
                          rng_s01 == 8 && rng_s1 == 0 && rng_s0 == 0 &&
                          ndyn == 31 && cs == 1 && mh > 0 && mm > 0 &&
                          rec_cnt == lp_split + cs,
                          "%s full-bind-off diag: split=%llu rng=%llu/%llu/%llu ndyn=%llu cs=%llu rec=%llu",
                          tag, lp_split, rng_s01, rng_s1, rng_s0, ndyn, cs, rec_cnt);
                    printf("  %s diag: %s\n", tag, g_bds_log);
                }
            }
        }
        s2a_vk_device_destroy(&g_dev, 1);
        free(vs_spv); free(fa_spv); free(fb_spv); free(cs_spv);
        printf("libpack dynset full-bind-off: failures=%d\n", g_fail);
        return g_fail ? 1 : 0;
    }

#ifdef S2A_WRAP_BINDDS_TEST
    /* Mode 5: Caller-level nvk_shader.c transient OOM must log red1("lp_dynset_oom") and NOT call libpack_mark_bad */
    if (argc == 3 && !strcmp(argv[2], "--oom-no-mark-bad")) {
        g_flag_dq = 1; g_flag_memo = 1; g_flag_dynset = 1; g_flag_cold = 0;
        g_flag_ddiag = 0; g_flag_pipe_cache = 0;
        g_oom_log_seen = 0; g_lp_bad_log_seen = 0; compile_calls = 0;
        memset(&g_desc, 0, sizeof g_desc); g_desc.host_device = &g_dev; g_desc.app_label = "oom-no-mark-bad";
        CHECK(open_backend(), "oom-no-mark-bad open");

        nvn_gpu_tex rt = make_tex(32, 4, NVN_FORMAT_RGBA8, NVN_GPU_TEX_RENDER);
        nvn_gpu_tex t0 = make_tex(4, 4, NVN_FORMAT_RGBA8, NVN_GPU_TEX_SAMPLED);
        target_view = make_view(rt); target_tex_backend = rt;
        g_tex_views[0] = make_view(t0); g_tex_views[1] = g_tex_views[0];
        samp_par sd; memset(&sd, 0, sizeof sd);
        nvn_gpu_err e = {0};
        CHECK(OK(nvn_gpu_samp_create(&sd, &g_samp, &e)), "oom-no-mark-bad samp");
        upload_solid_tex(t0, 200, 100, 50, 255);
        memset(&target_tex, 0, sizeof target_tex);
        target_tex.d.target = NVN_TEXTURE_TARGET_2D; target_tex.d.format = NVN_FORMAT_RGBA8;
        target_tex.d.width = 32; target_tex.d.height = 4; target_tex.d.depth = 1; target_tex.d.levels = 1; target_tex.serial = 7;
        memset(&target, 0, sizeof target); target.n = 1; target.color[0] = &target_tex;
        float ubo_a_data[1024] = {0};
        ubo_a_data[0] = 0.5f; ubo_a_data[1] = 1.0f; ubo_a_data[2] = 1.0f; ubo_a_data[3] = 1.0f;
        g_ubo_a = make_buf(sizeof ubo_a_data, NVN_GPU_MEM_SHARED, ubo_a_data);
        g_ubo_a_addr = (uint64_t)(uintptr_t)buf_cpu(g_ubo_a);
        float ubo_vs_data[1024] = {0};
        g_ubo_vs = make_buf(sizeof ubo_vs_data, NVN_GPU_MEM_SHARED, ubo_vs_data);
        g_ubo_vs_addr = (uint64_t)(uintptr_t)buf_cpu(g_ubo_vs);
        dpool_t tp = {0}, sp = {0}; tp.n = 7; sp.n = 9;
        p_set_pool pt = {&tp}, ps = {&sp};
        p_bind_program_id ba = {&guest_prog_a, guest_prog_a.serial, 0x1f, 0};
        p_bind_buf vs_cb = {0, 0, g_ubo_vs_addr, 256};
        p_bind_buf fs_cb0 = {1, 0, g_ubo_a_addr, 256};
        p_bind_tex1 fs_t0 = {1, 0, 1u | (0u << 20), 0, 0};
        p_draw dr = {0}; dr.prim = 4; dr.count = 3; dr.instances = 1;

        /* Pass 1: inject calloc OOM in nvk_lp_dynset_split -> red1("lp_dynset_oom") fires, libpack_mark_bad MUST NOT run */
        rp_draw_reset(); rp_shader_reset(); rp_state_reset();
        rp_state_op(OP_SET_TEX_POOL, &pt, sizeof pt);
        rp_state_op(OP_SET_SAMP_POOL, &ps, sizeof ps);
        CHECK(rp_state_op(OP_BIND_PROGRAM, &ba, sizeof ba + 8), "oom pass1 bind prog A");
        rp_state_op(OP_BIND_UBO, &vs_cb, sizeof vs_cb);
        rp_state_op(OP_BIND_UBO, &fs_cb0, sizeof fs_cb0);
        rp_state_op(OP_BIND_TEX1, &fs_t0, sizeof fs_t0);
        set_tile(0);
        atomic_store_explicit(&g_fail_dynset_calloc, 1, memory_order_release);
        {
            nvn_gpu_cmd cmd = next_cmd(); pass_began = 0; g_pass_load_keep = 0;
            rp_draw(cmd, &dr, NULL, &dr); rp_pass_flush(cmd);
            CHECK(OK(nvn_gpu_cmd_commit(cmd, ++g_fence_no, on_done, NULL, &e)), "oom pass1 commit");
            CHECK(OK(nvn_gpu_fence_wait(g_fence_no, S2A_TEST_FENCE_NS, &e)), "oom pass1 wait");
        }
        atomic_store_explicit(&g_fail_dynset_calloc, 0, memory_order_release);
        CHECK(g_oom_log_seen == 1, "oom-no-mark-bad: expected red1 lp_dynset_oom log (seen=%d)", g_oom_log_seen);
        CHECK(g_lp_bad_log_seen == 0, "oom-no-mark-bad: transient OOM must not mark libpack bad (bad_seen=%d)", g_lp_bad_log_seen);
        const int cc_after_oom = compile_calls;

        /* Pass 2: reset in-session g_progs (g_lp_bad persists!) and redraw -> MUST hit healthy libpack with zero new compiles */
        rp_draw_reset(); rp_shader_reset(); rp_state_reset();
        rp_state_op(OP_SET_TEX_POOL, &pt, sizeof pt);
        rp_state_op(OP_SET_SAMP_POOL, &ps, sizeof ps);
        CHECK(rp_state_op(OP_BIND_PROGRAM, &ba, sizeof ba + 8), "oom pass2 bind prog A");
        rp_state_op(OP_BIND_UBO, &vs_cb, sizeof vs_cb);
        rp_state_op(OP_BIND_UBO, &fs_cb0, sizeof fs_cb0);
        rp_state_op(OP_BIND_TEX1, &fs_t0, sizeof fs_t0);
        set_tile(0);
        {
            nvn_gpu_cmd cmd = next_cmd(); pass_began = 0; g_pass_load_keep = 0;
            rp_draw(cmd, &dr, NULL, &dr); rp_pass_flush(cmd);
            nvn_gpu_buf rb = make_buf(32 * 4 * 4, NVN_GPU_MEM_SHARED, NULL);
            memset(buf_cpu(rb), 0xEE, 32 * 4 * 4);
            nvn_gpu_copy_tex_buf(cmd, target_tex_backend, 0, 0, NULL, rb, 0, 32 * 4, 32 * 4 * 4);
            CHECK(OK(nvn_gpu_cmd_commit(cmd, ++g_fence_no, on_done, NULL, &e)), "oom pass2 commit");
            CHECK(OK(nvn_gpu_fence_wait(g_fence_no, S2A_TEST_FENCE_NS, &e)), "oom pass2 wait");
            uint8_t img[32 * 4 * 4];
            memcpy(img, buf_cpu(rb), sizeof img);
            nvn_gpu_buf_release(rb, NULL, NULL);
            check_tile_approx(img, 0, 100, 100, 50, 255, "oom-pass2-libpack-recovery");
        }
        CHECK(compile_calls == cc_after_oom && g_lp_bad_log_seen == 0,
              "oom-no-mark-bad: pass2 reused healthy libpack (compile_calls %d -> %d, bad_seen=%d)",
              cc_after_oom, compile_calls, g_lp_bad_log_seen);

        rp_draw_reset(); rp_shader_reset();
        nvn_gpu_buf_release(g_ubo_a, NULL, NULL); g_ubo_a = NULL;
        nvn_gpu_buf_release(g_ubo_vs, NULL, NULL); g_ubo_vs = NULL;
        nvn_gpu_samp_release(g_samp); g_samp = NULL;
        nvn_gpu_view_release(g_tex_views[0]); nvn_gpu_view_release(target_view);
        nvn_gpu_tex_release(t0); nvn_gpu_tex_release(rt);
        nvn_gpu_err ce = {0};
        CHECK(OK(nvn_gpu_close(S2A_TEST_FENCE_NS, &ce)), "oom-no-mark-bad close");
        s2a_vk_device_destroy(&g_dev, 1);
        free(vs_spv); free(fa_spv); free(fb_spv); free(cs_spv);
        printf("libpack dynset oom-no-mark-bad: failures=%d\n", g_fail);
        return g_fail ? 1 : 0;
    }
#endif

    /* Mode 1: Policy freeze matrix (only when --freeze or no mode arg) */
    if (argc == 2 || (argc == 3 && !strcmp(argv[2], "--freeze"))) {
        uint32_t dev_cap = g_dev.properties.limits.maxDescriptorSetUniformBuffersDynamic;
        if (dev_cap > 32u) dev_cap = 32u;
        struct { const char *name; int ds, memo, cold; uint32_t want; } cases[] = {
            {"freeze-off",      0, 1, 0, 0},
            {"freeze-nomemo",   1, 0, 0, 0},
            {"freeze-coldgrd",  1, 1, 1, 0},
            {"freeze-on",       1, 1, 0, dev_cap},
        };
        for (int i = 0; i < 4; i++) {
            g_flag_dynset = cases[i].ds; g_flag_memo = cases[i].memo; g_flag_cold = cases[i].cold;
            g_flag_dq = 1; g_flag_ddiag = 0; g_flag_pipe_cache = 0;
            memset(&g_desc, 0, sizeof g_desc); g_desc.host_device = &g_dev; g_desc.app_label = cases[i].name;
            CHECK(open_backend(), "%s open", cases[i].name);
            uint32_t got = nvn_vk_lp_dynset_limit();
            CHECK(got == cases[i].want, "%s limit got=%u want=%u", cases[i].name, got, cases[i].want);
            nvn_gpu_err ce = {0};
            CHECK(OK(nvn_gpu_close(S2A_TEST_FENCE_NS, &ce)), "%s close", cases[i].name);
        }
        if (argc == 3) {
            s2a_vk_device_destroy(&g_dev, 1);
            free(vs_spv); free(fa_spv); free(fb_spv); free(cs_spv);
            printf("libpack dynset freeze: failures=%d\n", g_fail);
            return g_fail ? 1 : 0;
        }
    }

    /* Mode 1b: Isolated-process DQ x memo matrix (--matrix <dq> <memo>) testing both ds=0 and ds=1 */
    int dq_lo = 1, dq_hi = 1, memo_lo = 1, memo_hi = 1;
    if (argc == 5 && !strcmp(argv[2], "--matrix")) {
        dq_lo = dq_hi = atoi(argv[3]);
        memo_lo = memo_hi = atoi(argv[4]);
    }
    for (int memo = memo_hi; memo >= memo_lo; memo--) {
        for (int dq = dq_hi; dq >= dq_lo; dq--) {
            for (int ds = 0; ds <= 1; ds++) {
                char tag[64];
                snprintf(tag, sizeof tag, "dq%d-memo%d-ds%d", dq, memo, ds);
                g_flag_dq = dq; g_flag_memo = memo; g_flag_dynset = ds; g_flag_cold = 0;
                g_flag_ddiag = (dq == 1 && memo == 1) ? 1 : 0;
                g_flag_pipe_cache = 0;
                g_bds_log[0] = 0;
                g_rec_log[0] = 0;
                memset(&g_desc, 0, sizeof g_desc); g_desc.host_device = &g_dev; g_desc.app_label = tag;
                CHECK(open_backend(), "%s open", tag);
                run_draw_sequence(tag, cs_spv, cs_n);
                nvn_gpu_err ce = {0};
                CHECK(OK(nvn_gpu_close(S2A_TEST_FENCE_NS, &ce)), "%s close", tag);
                if (g_flag_ddiag) {
                    unsigned long long lp_split = 0, lp_mixed = 0, lp_dyn = 0, lp_stc = 0, nonlib = 0, cs = 0, in = 0;
                    unsigned long long rng_s01 = 0, rng_s1 = 0, rng_s0 = 0;
                    unsigned long long ndyn = 0, co_stc = 0, mh = 0, mm = 0, rec_ns = 0, rec_cnt = 0;
                    int parsed = sscanf(g_bds_log,
                        "nvk dq-drain-sites: bindds=[lp_split=%llu,lp_mixed=%llu,lp_dyn=%llu,lp_stc=%llu,nonlib=%llu,cs=%llu,int=%llu] rng=[s01=%llu,s1=%llu,s0=%llu] ndyn=%llu co_stc=%llu memo=[hit=%llu,miss=%llu] rec_bind_ns=%llu rec_bind_cnt=%llu",
                        &lp_split, &lp_mixed, &lp_dyn, &lp_stc, &nonlib, &cs, &in,
                        &rng_s01, &rng_s1, &rng_s0, &ndyn, &co_stc, &mh, &mm, &rec_ns, &rec_cnt);
                    CHECK(parsed == 16, "%s bindds diag line missing/unparsed: '%s'", tag, g_bds_log);
                    /* Negative control: rec_bind_ns/cnt reported on bindds line even when BindDescriptorSets falls outside top_ops (Top3)! */
                    CHECK(g_rec_log[0] != 0 && rec_cnt > 0 && rec_ns > 0,
                          "%s bindds rec_bind missing: cnt=%llu ns=%llu rec_line='%s'", tag, rec_cnt, rec_ns, g_rec_log);
                    /* D2 clean-skip check: 9 graphics draws (D1, D2-same, D3, D4, D5, D6, D7, D8c, D9) emit exactly 8 graphics binds (D2 skipped)! */
                    if (ds == 1) {
                        CHECK(lp_split == 8 && lp_mixed == 0 && co_stc == 0 &&
                              rng_s01 == 5 && rng_s1 == 2 && rng_s0 == 1 &&
                              ndyn == 27 && cs == 1 && mh > 0 && mm > 0 &&
                              rec_cnt == lp_split + cs,
                              "%s ON diag: split=%llu mixed=%llu rng=%llu/%llu/%llu co_stc=%llu ndyn=%llu cs=%llu memo=%llu/%llu rec=%llu/%lluns",
                              tag, lp_split, lp_mixed, rng_s01, rng_s1, rng_s0, co_stc, ndyn, cs, mh, mm, rec_cnt, rec_ns);
                    } else {
                        CHECK(lp_mixed == 8 && lp_split == 0 && co_stc > 0 &&
                              rng_s01 == 0 && rng_s1 == 0 && rng_s0 == 0 &&
                              ndyn == 31 && cs == 1 && mh > 0 && mm > 0 &&
                              rec_cnt == lp_mixed + cs,
                              "%s OFF diag: split=%llu mixed=%llu rng=%llu/%llu/%llu co_stc=%llu ndyn=%llu cs=%llu memo=%llu/%llu rec=%llu/%lluns",
                              tag, lp_split, lp_mixed, rng_s01, rng_s1, rng_s0, co_stc, ndyn, cs, mh, mm, rec_cnt, rec_ns);
                    }
                    printf("  %s diag: %s\n", tag, g_bds_log);
                    printf("  %s rec : %s\n", tag, g_rec_log);
                }
            }
        }
    }

    s2a_vk_device_destroy(&g_dev, 1);
    free(vs_spv); free(fa_spv); free(fb_spv); free(cs_spv);
    printf("libpack dynset e2e: failures=%d\n", g_fail);
    return g_fail ? 1 : 0;
}
