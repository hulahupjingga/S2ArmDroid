// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <pthread.h>
#include "direct/installed_seed.h"
#include "direct/program_cache.h"
#include <stdio.h>
#include <unistd.h>
#include <sys/stat.h>
#include <stdatomic.h>
#include <stdlib.h>

static unsigned alloc_index, fail_at;
#define calloc(n, s) (++alloc_index == fail_at ? NULL : calloc(n, s))
#define malloc(n) (++alloc_index == fail_at ? NULL : malloc(n))
#include "nvk_gfx_canon_io.h"
#include "direct/spirv_vs_link_pad.h"
#include "link.inc"
#include "nvn/nvn_vk_float_blend_nan.h"
#include "nvn/nvn_vk_late_depth_spv.h"
#undef malloc
#undef calloc
#include "direct/libpack_vk.h"
#include "direct/source_store.h"
#include "rp_shader.h"
#include "nvn_hmap.h"
#include "direct/compile_request.h"
#include "nvn/nvn_vk_driver_cache.h"
#include "s2a_sha256.h"

static int stop_on_cleanup;
static int shader_stopped(void) {
    return stop_on_cleanup;
}
#define s2a_libpack_get_base_spirv(lp, ...) ((void)(lp), S2A_LIBPACK_MISS)
#define s2a_libpack_close(lp) ((void)0)
static struct nvk_driver_cache_status receipt;

static int cache_status(struct nvk_driver_cache_status *out, int measure) {
    (void)measure;
    *out = receipt;
    return 1;
}
#define nvn_gpu_vk_pipe_cache_status cache_status
static uint32_t nvk_lp_dynset_limit(void) { return 8; }   // 动态 UBO 拆组缺省开（#3149）：收据域带上它
static int stage_sets, dynrender, eds, spirv_mem2reg = 1;
static int nvk_gpl_eds_on(void) { return eds; }
static int nvk_gpl_stage_sets_on(void) { return stage_sets; }
static int nvk_gpl_dynrender_on(void) { return dynrender; }
static int nvk_spirv_mem2reg_on(void) { return spirv_mem2reg; }
#include "marker.inc"

int s2a_direct_provider_compile_context(struct s2a_direct_compile_context *out) {
    *out = (struct s2a_direct_compile_context){
        .direct_abi = 1,
        .profile_hash = "test-profile",
        .translator_closure = "test-closure",
    };
    return 0;
}
static int test_dcc = 1;
#define nvn_plat_flag(k, d) (d)
static char summary[1600];
static unsigned wall_warnings, errors;
static char order_note[256];
static void log_plan(const char *text) {
    if (strstr(text, "规范预热按种子表首用序")) snprintf(order_note, sizeof order_note, "%s", text);
    if (strstr(text, "late_time_limit_s=60")) ++wall_warnings;
    if (strstr(text, "libpack_gfx_canon warm candidates=")) {
        snprintf(summary, sizeof summary, "%s", text);
    }
}
enum { NVN_PLAT_LOG_INFO, NVN_PLAT_LOG_WARN, NVN_PLAT_LOG_RED };
#define nvn_plat_log(level, cls, text)                                                                            \
    do {                                                                                                          \
        errors += (level) == NVN_PLAT_LOG_RED;                                                                    \
        log_plan(text);                                                                                           \
    } while (0)
#define shader_enter() 0
#define shader_leave() ((void)0)
#define depth_clip_cap() test_dcc
static int supported = 1;
#define nvn_gpu_vk_gfx_warm_supported() supported
#define nvn_gpu_vk_pipe_cache_flush(ns) ((void)0)
static uint64_t clock_ns = 1;
#define now_ns() clock_ns
#define S2A_LIBPACK_ROOT_OPEN 1
#define s2a_libpack_counts(lp, r, s, n) ((void)(lp), *(r) = *(s) = *(n) = 0)
#define s2a_libpack_open_root(lp, root, dir, cap, why, whycap) ((void)(dir), 1)
static int calls, reply;
static uint64_t build_ns;
static nvn_gpu_pipe_desc submitted;
static struct fd_program input;
static unsigned variant_fail;
static nvn_gpu_rc combined(int canon) {
    const int blend = 1;
    struct { const char *entry; } shader = {"main"}, *sh = &shader;
    struct { const uint32_t *source; size_t words; uint32_t spec_id; } state = {
        (const uint32_t *)input.stage[1].spirv, input.stage[1].spirv_bytes / 4, 0
    }, *guard = &state;
    struct nvk_nan_spv first = {0};
    alloc_index = fail_at = 0;
    assert(nvk_nan_rewrite(guard->source, guard->words, sh->entry, &first) > 0 && first.slots);
    guard->spec_id = first.spec_id;
    free(first.words);
    // Only the second rewrite fails. The first module has already been prepared.
    alloc_index = 0;
    fail_at = variant_fail;
    nvn_gpu_rc r = {0};
#define fail(err, code, ...) ((nvn_gpu_rc){code})
#include "variant.inc"
#undef fail
    free(nan.words);
    free(words);
    assert(alloc_index >= fail_at);
    fail_at = 0;
    return r;
}

#include "slots.inc"
static int test_variant;
static nvn_gpu_rc fake_warm(const nvn_gpu_pipe_desc *d, int guard) {
    (void)guard;
    if (test_variant && d->late_depth) {
        assert(float_blend_nan_slots(d) == 1);
        nvn_gpu_rc r = combined(1);
        assert(r.code == (variant_fail ? NVN_GPU_E_OOM : NVN_GPU_OK));
        return r;
    }
    if (d->late_depth) clock_ns += build_ns;
    submitted = *d;
    calls++;
    return (nvn_gpu_rc){d->late_depth ? reply : 0};
}
#define nvn_gpu_vk_gfx_warm_pipeline(d, g, e) fake_warm(d, g)
// Keep canon_compile and the job/receipt paths intact. Inject failures only
// at library synthesis, shader construction and the driver boundary.
static _Atomic int g_libpack_c0_reads, g_fu_reflection;
struct lp_build_options {
    nvn_gpu_pipe_desc *canon;
    int c0_bound, fu_reflection, canon_unproven, canon_oom;
};
struct entry {
    struct rp_prog prog;
    int failed, outputs_unknown;
};
enum shader_case {
    VALID,
    MISSING,
    REJECTED,
    NO_ENTRY,
    LOAD_FAILED,
    UNKNOWN_OUTPUTS,
    DEPTH_OOM,
    DEPTH_UNSUPPORTED,
    REFLECTION,
    INTERFACE,
    LINK
};
static enum shader_case shader_case;
#define nvn_gpu_pipe_warm_scope(on) ((void)0)
#define entry_free(e) free(e)
static unsigned attempts;
static int program(int remap, char *why) {
    ++attempts;
    if ((shader_case == DEPTH_OOM || shader_case == DEPTH_UNSUPPORTED) && remap) {
        strcpy(why, shader_case == DEPTH_OOM ? "vsdepth_nomem" : "vsdepth_program_shape");
        return S2A_LIBPACK_REJECT;
    }
    return shader_case == MISSING    ? S2A_LIBPACK_MISS
           : shader_case == REJECTED ? S2A_LIBPACK_REJECT
                                     : S2A_LIBPACK_HIT;
}
#define s2a_libpack_program_v1(lp, key, mask, gfx, abi, pr, tr, bytes, size, why, n) program((gfx)->zremap, why)
static uint32_t (*nvn_vk_max_vertex_output_components)(void);
static void release_stages(struct fd_program *fp) {
    free(fp->stage[0].spirv);
    free(fp->stage[1].spirv);
}
static struct entry *build_link(struct entry *e, struct lp_build_options *opt) {
    struct fd_program fp = input;
    for (int i = 0; i < 2; ++i) {
        fp.stage[i].spirv = malloc(input.stage[i].spirv_bytes);
        assert(fp.stage[i].spirv);
        memcpy(fp.stage[i].spirv, input.stage[i].spirv, input.stage[i].spirv_bytes);
    }
    const int nst = 2, lib = 1, stages = 3;
    alloc_index = 0;
#define nvn_vk_program_free release_stages
#include "build.inc"
#undef nvn_vk_program_free
    if (!fail_at) assert(link_ok && link_padded);
    release_stages(&fp);
    return e;
}

static struct entry *build_graphics(const uint8_t *bytes, size_t size, const struct s2a_source_entry_view *views,
                                    uint32_t stages, const uint8_t *id, int route, struct lp_build_options *opt) {
    (void)bytes;
    (void)size;
    (void)views;
    (void)stages;
    (void)id;
    (void)route;
    if (shader_case == NO_ENTRY) return NULL;
    struct entry *e = calloc(1, sizeof *e);
    assert(e);
    if (shader_case == LINK) return build_link(e, opt);
    opt->canon_unproven = shader_case == INTERFACE;
    e->failed = shader_case == LOAD_FAILED;
    e->outputs_unknown = shader_case == UNKNOWN_OUTPUTS;
    e->prog.layer_out = shader_case == REFLECTION;
    e->prog.color_out_mask = 15;
    *opt->canon = (nvn_gpu_pipe_desc){.samples = 1, .cfmt = {NVN_FORMAT_RGBA8},
                                     .color.logic_op = NVN_LOGIC_OP_COPY};
    return e;
}
#include "nvk_gfx_canon_warm.inc"

static void put(const char *name, const char *data) {
    FILE *f = fopen(name, "w");
    assert(f && fputs(data, f) >= 0 && !fclose(f));
}

// Hand-encode two stage names and the format fields of a portable 432-byte key.
static void row(char text[868], unsigned vs, unsigned depth, int blend) {
    unsigned char b[432] = {0};
    snprintf((char *)b, 24, "%016x_b", vs);
    snprintf((char *)b + 24, 24, "%016x_b", 3);
    b[49] = 1;
    b[104] = blend ? 115 : 70;
    if (blend) {
        b[148] = 1;
        const uint64_t bits = (uint64_t)NVN_BLEND_FUNC_SRC_ALPHA << 3 |
                              (uint64_t)NVN_BLEND_FUNC_ONE_MINUS_SRC_ALPHA << 10 |
                              (uint64_t)NVN_BLEND_FUNC_ONE << 17 | (uint64_t)NVN_BLEND_FUNC_ZERO << 24 |
                              (uint64_t)NVN_BLEND_EQUATION_ADD << 31 | (uint64_t)NVN_BLEND_EQUATION_ADD << 34;
        for (unsigned i = 0; i < 8; ++i) b[160 + i] = (uint8_t)(bits >> (8 * i));
    }
    b[136] = depth;
    b[152] = 15;
    strcpy(text, "R\t");
    for (unsigned i = 0; i < sizeof b; ++i) snprintf(text + 2 + 2 * i, 3, "%02x", b[i]);
    strcat(text, "\n");
}

static struct nvk_gfx_warm_plan *begin(int count) {
    struct nvk_gfx_warm_plan *p = NULL;
    int n = nvk_gfx_warm_begin(&p, NULL, NULL);
    assert(n == count && "late-only stage pairs must enter the installed plan");
    return p;
}

static void *overlap(void *plan) {
    struct nvk_gfx_warm_plan *p = plan;
    assert(canon_late_admit(p));
    clock_ns += 100;
    canon_late_leave(&p->late, 0);
    return NULL;
}

static int heavy_stop_now(void *user) { (void)user; return 1; }
static _Atomic int g_heavy_inside, g_heavy_peak, g_heavy_done;
static void *heavy_worker(void *plan) {
    struct nvk_gfx_warm_plan *p = plan;
    for (int i = 0; i < 200; ++i) {
        assert(canon_heavy_gate(p, 0, 3u << 20, 0) == 1);
        const int in = atomic_fetch_add(&g_heavy_inside, 1) + 1;
        for (int peak = atomic_load(&g_heavy_peak); in > peak && !atomic_compare_exchange_weak(&g_heavy_peak, &peak, in);) {}
        for (volatile int spin = 0; spin < 2000; ++spin) {}
        atomic_fetch_sub(&g_heavy_inside, 1);
        atomic_fetch_add(&g_heavy_done, 1);
        canon_heavy_release(p);
    }
    return NULL;
}

static void test_overlap(void) {
    struct nvk_gfx_warm_plan plan = {0};
    pthread_t worker;
    assert(canon_late_admit(&plan));
    clock_ns += 10;
    assert(!pthread_create(&worker, NULL, overlap, &plan));
    assert(!pthread_join(worker, NULL));
    clock_ns += 10;
    canon_late_leave(&plan.late, 0);
    assert(plan.late.wall_ns == 120 && !plan.late.active);
    clock_ns += 1000;
    assert(canon_late_admit(&plan));
    clock_ns += 5;
    canon_late_leave(&plan.late, 0);
    assert(plan.late.wall_ns == 125);
}

static _Atomic int hint_started, hint_done;
static void *hint_reader(void *arg) {
    const uint8_t (*keys)[8] = arg;
    do {
        size_t index, built;
        int state;
        int64_t age;
        nvk_gfx_canon_hint(keys, 2);
        nvk_gfx_canon_pair_where(keys[0], keys[1], &index, &built, &state, &age);
        atomic_store(&hint_started, 1);
    } while (!atomic_load(&hint_done));
    return NULL;
}

int main(int argc, char **argv) {
    test_overlap();
    assert(argc == 2);
    assert(!setenv("S2A_DIRECT_CACHE_DIR", argv[1], 1));
    assert(!chdir(argv[1]));
    for (int i = 0; i < 2; ++i) {
        FILE *f = fopen(i ? "f.spv" : "v.spv", "rb");
        assert(f && !fseek(f, 0, SEEK_END));
        struct fd_stage *s = &input.stage[i];
        s->spirv_bytes = ftell(f);
        s->spirv = malloc(s->spirv_bytes);
        rewind(f);
        assert(s->spirv && fread(s->spirv, 1, s->spirv_bytes, f) == s->spirv_bytes && !fclose(f));
    }
    const char *name = "sha256-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    assert(!mkdir("objects", 0700) && !mkdir("objects/ab", 0700));
    assert(!mkdir("revisions", 0700) && !chdir("revisions"));
    assert(!mkdir(name, 0700) && !chdir(name));
    char root[PATH_MAX];
    assert(getcwd(root, sizeof root) && !setenv("S2A_SHADER_REVISION_ROOT", root, 1));
    assert(!mkdir("shaders", 0700) && !mkdir("shaders/direct", 0700) && !chdir("shaders/direct"));
    receipt = (struct nvk_driver_cache_status){
        .epoch = 7, .created = 2, .live_bytes = 4096, .persistent = 1, .saved_bytes = 4096, .saved_digest = {1}};
    const char *hint_case = getenv("NVK_TEST_HINT");
    uint8_t hint_keys[2][8] = {{[7] = 1}, {[7] = 3}};
    if (hint_case) {
        for (int i = 0; i < 1024; i++) nvk_gfx_canon_hint(hint_keys, 2);
        if (!strcmp(hint_case, "dedup")) {
            assert(g_hint_raw_n == 2 && "duplicate startup hints");
            for (unsigned i = 1; i <= 10000; i++) {
                memcpy(hint_keys[0] + 1, &i, sizeof i);
                nvk_gfx_canon_hint(hint_keys, 2);
            }
            assert(g_hint_raw_n <= 4096 && "unbounded startup hints");
        } else if (!strcmp(hint_case, "unsupported")) {
            char record[868]; row(record, 1, 252, 0); put("pso_manifest.tsv", record);
            supported = 0;
        } else if (!strcmp(hint_case, "receipt")) {
            char record[868];
            row(record, 1, 252, 0);
            put("pso_manifest.tsv", record);
            struct nvk_gfx_warm_plan *plan = begin(1);
            assert(atomic_load(&g_hint_phase) == HINT_INSTALLED && !g_hint_raw && g_hint_top == 1);
            receipt.committed = 2;
            assert(lp_warm_mark_store(plan->mark_dir, plan->mark, receipt.epoch, 2) == 1);
            receipt.committed = 0;
            receipt.loaded_bytes = receipt.saved_bytes;
            assert(lp_warm_mark_hit(plan->mark_dir, plan->mark, &receipt));
            nvk_gfx_warm_end(plan);
            pthread_t reader;
            assert(!pthread_create(&reader, NULL, hint_reader, hint_keys));
            while (!atomic_load(&hint_started)) sched_yield();
            nvk_gfx_hints_release();
            atomic_store(&hint_done, 1);
            assert(!pthread_join(reader, NULL));
            assert(!g_canon_keys && !g_hint_stack && !g_canon_hint_ms && !g_canon_state);
            nvk_gfx_hints_open();
            nvk_gfx_canon_hint(hint_keys, 2);
            assert(g_hint_raw_n == 2);
        }
        assert(!begin(0));
        assert(atomic_load(&g_hint_phase) == HINT_CLOSED);
        nvk_gfx_canon_hint(hint_keys, 2);
        assert(!g_hint_raw_n && !g_hint_raw && "hint buffer after skip");
        free(input.stage[0].spirv); free(input.stage[1].spirv);
        return 0;
    }
    char a[868], b[868], no_depth[868], data[5000];
    row(a, 1, 252, 0);
    row(b, 2, 250, 0);
    row(no_depth, 4, 0, 0);
    snprintf(data, sizeof data, "S\tstage\nC\tcompute\nM\tmetal\n%s", a);
    put("pso_manifest.tsv", data);
    struct nvk_gfx_warm_plan *p = begin(1);
    assert(p->recipe_count == 1 && !p->late.count);
    // 头一个计划装表：种子表那一行（S / C / M 行不算）按首用序排上第 0 份
    assert(p->keys_owner && p->norder == 1 && p->order[0] == 0 && strstr(order_note, "1 行，排上 1 份"));
    uint8_t base[32] = {0}, expected[32] = {0};
    char dir[512] = {0};
    lp_warm_marker(dir, expected, root, "libpack-gfx-canon", "nvk-libpack-gfx-canon-v5", &receipt, &p->pc);
    memcpy(base, p->mark, 32);
    assert(!memcmp(base, expected, 32));
    // 同一份种子在渲染方式、描述符集与 EDS 八种组合间不能共用预热收据。
    uint8_t marks[8][32];
    for (int mode = 0; mode < 8; ++mode) {
        stage_sets = mode & 1;
        dynrender = (mode >> 1) & 1;
        eds = mode >> 2;
        lp_warm_marker(dir, marks[mode], root, "libpack-gfx-canon", "nvk-libpack-gfx-canon-v5", &receipt, &p->pc);
        for (int j = 0; j < mode; ++j) assert(memcmp(marks[j], marks[mode], 32));
    }
    char gpl_dir[512] = {0};
    uint8_t gpl_key[32] = {0};
    lp_warm_marker(gpl_dir, gpl_key, root, "libpack-gpl-warm", "nvk-gpl-warm-v1", &receipt, &p->pc);
    assert(strcmp(gpl_dir, dir) && memcmp(gpl_key, marks[7], 32));
    stage_sets = dynrender = eds = 0;
    assert(!memcmp(base, marks[0], 32));
    uint8_t no_m2r[32] = {0};
    spirv_mem2reg = 0;
    lp_warm_marker(dir, no_m2r, root, "libpack-gfx-canon", "nvk-libpack-gfx-canon-v5", &receipt, &p->pc);
    assert(memcmp(base, no_m2r, 32));
    spirv_mem2reg = 1;
    puts("PASS separate warm receipts for dynamic rendering, stage sets, EDS and mem2reg");
    nvk_gfx_warm_build(p, 0);
    nvk_gfx_warm_finished(p);
    assert(p->complete && calls == 1 && !strstr(summary, "late_"));
    nvk_gfx_warm_end(p);
    snprintf(data, sizeof data, "%s%s%s%s", b, no_depth, a, b);
    const char *object = "../../../../objects/ab/ab00000000000000000000000000000000000000000000000000000000000000";
    // A published leaf may still point at a missing object. Even a valid
    // base-only receipt must not hide a broken installation.
    receipt.committed = 2;
    assert(lp_warm_mark_store(dir, base, receipt.epoch, 2) == 1);
    assert(lp_warm_mark_store(gpl_dir, gpl_key, receipt.epoch, 2) == 1);
    assert(!strcmp(g_lp_warm_mark.dir, dir) && !strcmp(g_lp_warm_mark_gpl.dir, gpl_dir));
    receipt.committed = 0;
    receipt.loaded_bytes = receipt.saved_bytes;
    assert(lp_warm_mark_hit(gpl_dir, gpl_key, &receipt));
    receipt.saved_digest[0] ^= 2;
    assert(!lp_warm_mark_hit(gpl_dir, gpl_key, &receipt));
    receipt.saved_digest[0] ^= 2;
    receipt.partial = 1;
    assert(!lp_warm_mark_hit(gpl_dir, gpl_key, &receipt));
    receipt.partial = 0;
    assert(!lp_warm_mark_hit(dir, gpl_key, &receipt));
    puts("PASS GPL marker: exact digest only; partial, stale and cross-domain receipts rejected");
    assert(!begin(0));
    assert(!symlink(object, "pso_late.tsv"));
    errors = calls = 0;
    assert(nvk_gfx_warm_begin(&p, NULL, NULL) == 1 && "missing object must bypass the base receipt");
    nvk_gfx_warm_build(p, 0);
    nvk_gfx_warm_finished(p);
    assert(errors == 1 && calls == 1 && !p->complete && !p->mark_dir[0]);
    nvk_gfx_warm_end(p);
    receipt.loaded_bytes = 0;
    assert(!unlink("pso_late.tsv"));
    puts("PASS missing object invalidates base-only receipt and still warms base");

    put(object, data);
    assert(!symlink(object, "pso_late.tsv"));
    p = begin(2);
    assert(p->late.count == 2 && p->late.no_depth == 1 && p->recipe_count == 1);
    assert(memcmp(base, p->mark, 32));
    calls = 0;
    for (int i = 0; i < 2; ++i) {
        assert(p->pairs[i].key[0][7] == i + 1);
        nvk_gfx_warm_build(p, i);
        assert(submitted.late_depth && submitted.ds.dt && !submitted.ds.dw && !submitted.ds.st);
        assert(submitted.dfmt == (i ? NVN_FORMAT_DEPTH16 : NVN_FORMAT_DEPTH32F));
    }
    nvk_gfx_warm_finished(p);
    assert(p->complete && p->late.compiled == 2 && strstr(summary, "late_no_depth=1"));
    receipt.committed = 1;
    nvk_gfx_warm_persist(p);
    assert(p->mark_dir[0]);
    receipt.committed = 2;
    nvk_gfx_warm_persist(p);
    assert(!p->mark_dir[0] && g_lp_warm_mark.generation == 2);
    nvk_gfx_warm_end(p);
    receipt.committed = 0;
    receipt.loaded_bytes = receipt.saved_bytes;
    assert(!begin(0)); // persisted cache, same revision and same tables
    receipt.saved_digest[0] ^= 2;
    nvk_gfx_warm_end(begin(2));
    receipt.saved_digest[0] ^= 2;
    receipt.partial = 1;
    nvk_gfx_warm_end(begin(2));
    receipt.partial = 0;
    assert(!unlink("pso_late.tsv"));
    data[2 + 2 * 136] = 'f';
    data[3 + 2 * 136] = 'c'; // same size, Depth16 -> Depth32
    put("pso_late.tsv", data);
    p = begin(2);
    nvk_gfx_warm_end(p);
    receipt.loaded_bytes = 0;
    assert(!unlink("pso_late.tsv"));
    p = begin(1);
    assert(!memcmp(base, p->mark, 32) && !p->late.count);
    nvk_gfx_warm_end(p);
    puts("PASS overlapping admissions, absent, mixed manifest, independent pairs, dedup, depthless skip, receipt "
         "hit/change/removal");

    assert(!symlink("pso_manifest.tsv", "pso_late.tsv"));
    errors = 0;
    p = begin(1);
    assert(errors == 1 && !p->late.count);
    nvk_gfx_warm_end(p);
    assert(!unlink("pso_late.tsv"));
    put("pso_late.tsv", no_depth);
    errors = calls = 0;
    p = begin(1);
    assert(!errors && !p->late.count && p->late.no_depth == 1 && memcmp(p->mark, base, 32));
    nvk_gfx_warm_build(p, 0);
    nvk_gfx_warm_finished(p);
    assert(p->complete && calls == 1 && strstr(summary, "late_no_depth=1"));
    receipt.committed = 2;
    nvk_gfx_warm_persist(p);
    assert(!p->mark_dir[0]);
    nvk_gfx_warm_end(p);
    receipt.committed = 0;
    receipt.loaded_bytes = receipt.saved_bytes;
    assert(!begin(0));
    receipt.loaded_bytes = 0;
    puts("PASS depthless-only table skipped with independent receipt and reuse");

    char reserved[868];
    memcpy(reserved, a, sizeof reserved);
    reserved[2 + 2 * 61] = '1';
    for (int i = 0; i < 5; ++i) {
        const char *bad[] = {"R\tbroken\n", "S\tstage\n", "", "R", reserved};
        snprintf(data, sizeof data, "%s%s%s", a, b, bad[i]);
        put("pso_late.tsv", i == 2 ? "" : data);
        errors = calls = 0;
        p = begin(1);
        assert(errors == 1 && !p->late.count && !p->pairs[0].late_first);
        nvk_gfx_warm_build(p, 0);
        nvk_gfx_warm_finished(p);
        assert(!p->complete && calls == 1 && !submitted.late_depth);
        nvk_gfx_warm_end(p);
    }
    assert(!unlink("pso_manifest.tsv"));
    put("pso_late.tsv", b);
    p = begin(1);
    assert(p->late.count == 1);
    nvk_gfx_warm_end(p);
    puts("PASS invalid companion rolls back links and pairs, base still runs, standalone companion");

    const char *primary[] = {"pso_manifest.tsv", "shader_pairs.tsv"};
    const char *contents[] = {a, "0000000000000001\t0000000000000003\n"};
    assert(!unlink(object));
    for (int i = 0; i < 2; ++i) {
        assert(!symlink(object, primary[i]));
        receipt.saved_digest[0]++;
        p = begin(1);
        nvk_gfx_warm_build(p, 0);
        nvk_gfx_warm_finished(p);
        receipt.committed = 2;
        nvk_gfx_warm_persist(p);
        assert(p->source_errors == 1 && p->late.compiled == 1 && !p->complete && !p->requested);
        nvk_gfx_warm_end(p);

        // Repair the object under the same revision. Both pairs must run before a cache hit.
        put(object, contents[i]);
        receipt.committed = 0;
        receipt.loaded_bytes = receipt.saved_bytes;
        p = begin(2);
        assert(!p->source_errors && p->pairs[0].key[0][7] == 1 && p->pairs[1].key[0][7] == 2);
        nvk_gfx_warm_build(p, 0);
        nvk_gfx_warm_build(p, 1);
        nvk_gfx_warm_finished(p);
        assert(p->complete && p->results[CANON_COMPILED] == 2);
        receipt.committed = 2;
        nvk_gfx_warm_persist(p);
        nvk_gfx_warm_end(p);
        receipt.committed = 0;
        assert(!begin(0));

        assert(!unlink(object));
        assert(nvk_gfx_warm_begin(&p, NULL, NULL) == 1 && "lost primary must bypass the combined receipt");
        assert(p->source_errors == 1 && !p->mark_dir[0]);
        nvk_gfx_warm_end(p);
        assert(!unlink(primary[i]));
        receipt.loaded_bytes = 0;
    }
    receipt.saved_digest[0]++;
    p = begin(1);
    nvk_gfx_warm_build(p, 0);
    nvk_gfx_warm_finished(p);
    assert(!p->source_errors && p->complete);
    receipt.committed = 2;
    nvk_gfx_warm_persist(p);
    nvk_gfx_warm_end(p);
    receipt.committed = 0;
    receipt.loaded_bytes = receipt.saved_bytes;
    assert(!begin(0));
    receipt.loaded_bytes = 0;
    assert(!unlink("pso_late.tsv"));
    for (int i = 0; i < 2; ++i) {
        assert(!symlink(object, primary[i]));
        put(primary[1 - i], contents[1 - i]);
        p = begin(1);
        assert(!p->source_errors && !memcmp(p->mark, base, 32) && "preserve base-only reads");
        nvk_gfx_warm_end(p);
        assert(!unlink(primary[0]) && !unlink(primary[1]));
    }
    puts("PASS lost primary blocks receipt reuse and publication, repair warms both, absent and legacy reuse");

    put("pso_manifest.tsv", a);
    put("pso_late.tsv", a);
    enum { NORMAL, TIME, LAST_TIME, CACHE, PARTIAL, STOP, FAILED, UNSUPPORTED, PENDING, OLD_LIMIT };
    for (int mode = NORMAL; mode <= OLD_LIMIT; ++mode) {
        p = begin(1);
        calls = errors = wall_warnings = 0;
        reply = mode == FAILED ? NVN_GPU_E_FAILED : mode == UNSUPPORTED ? NVN_GPU_E_UNSUPPORTED : 0;
        build_ns = mode == LAST_TIME ? 60000000000ull : 0;
        if (mode == TIME) p->late.wall_ns = 60000000000ull;
        if (mode == OLD_LIMIT) p->late.wall_ns = 15000000000ull;
        if (mode == CACHE) receipt.live_bytes = NVK_DRIVER_CACHE_LIMIT() - NVK_DRIVER_CACHE_LIMIT() / 8;   // 正好到留 1/8 余量的线
        stop_on_cleanup = mode == STOP;
        if (mode != PENDING) nvk_gfx_warm_build(p, 0);
        receipt.partial = mode == PARTIAL;
        nvk_gfx_warm_finished(p);
        assert(p->complete == (mode == NORMAL || mode == UNSUPPORTED || mode == OLD_LIMIT));
        assert(p->late.budget_time == (mode == TIME) && p->late.cache_full == (mode == CACHE));
        assert(wall_warnings == (mode == TIME || mode == LAST_TIME) && errors == wall_warnings);
        assert(p->late.stopped == (mode == STOP) && p->late.failed == (mode == FAILED || mode == PENDING));
        assert(p->late.unsupported == (mode == UNSUPPORTED));
        nvk_gfx_warm_end(p);
        receipt.live_bytes = 4096;
        receipt.partial = stop_on_cleanup = reply = 0;
        build_ns = 0;
    }
    puts("PASS 60s admission, final overrun, cache, partial, stop, failure, unsupported, pending");

    char blended[868];
    row(blended, 1, 252, 1);
    put("pso_late.tsv", blended);
    test_variant = 1;
    for (variant_fail = 0; variant_fail <= 4; ++variant_fail) {
        p = begin(1);
        nvk_gfx_warm_build(p, 0);
        nvk_gfx_warm_finished(p);
        assert(p->complete == !variant_fail && p->late.failed == !!variant_fail && !p->late.unsupported);
        nvk_gfx_warm_end(p);
    }
    test_variant = 0;
    variant_fail = 1;
    assert(combined(0).code == NVN_GPU_E_UNSUPPORTED); // Runtime keeps its existing fallback.
    puts("PASS combined fragment variant, three guard allocation failures and late rewrite OOM");

    test_dcc = 0;
    snprintf(data, sizeof data, "%s%s", a, b);
    put("pso_late.tsv", data);
    for (shader_case = VALID; shader_case < LINK; ++shader_case) {
        p = begin(2);
        attempts = 0;
        nvk_gfx_warm_build(p, 0);
        if (shader_case == DEPTH_OOM) assert(attempts == 1 && p->results[CANON_FAILED]);
        if (shader_case == DEPTH_UNSUPPORTED) assert(attempts == 2);
        const size_t skip = shader_case == MISSING || shader_case == REFLECTION || shader_case == INTERFACE;
        const size_t failed = !skip && shader_case != VALID && shader_case != DEPTH_UNSUPPORTED;
        enum shader_case save = shader_case;
        shader_case = VALID;
        nvk_gfx_warm_build(p, 1);
        shader_case = save;
        nvk_gfx_warm_finished(p);
        assert(p->complete == !failed && p->late.failed == failed && p->late.pair_unavailable == skip);
        nvk_gfx_warm_end(p);
    }
    puts("PASS transient and deterministic terminals including vsdepth_nomem without retry");

    shader_case = LINK;
    put("pso_late.tsv", a);
    // Initial link (6), padding (2 interfaces + patched module), recheck (6), reflection (2).
    for (fail_at = 0; fail_at <= 17; ++fail_at) {
        p = begin(1);
        nvk_gfx_warm_build(p, 0);
        nvk_gfx_warm_finished(p);
        assert(alloc_index >= fail_at);
        assert(p->complete == !fail_at && p->late.failed == !!fail_at);
        nvk_gfx_warm_end(p);
    }
    release_stages(&input);
    puts("PASS real VS/FS link and 17 single-allocation failures with no false receipt");
    {   // 首遇读数查表：常驻键表 = 第一次排好序的表（装表的是第一个计划，1 份，上面建过）；第 0 份查得到、序号 0、已建、没收到程序信号；改一个字节查不到
        size_t index = 99, next = 0;
        int state = -1;
        int64_t age = 0;
        const size_t n = atomic_load(&g_canon_nkeys);
        assert(n > 0 && g_canon_keys);
        assert(nvk_gfx_canon_pair_where(g_canon_keys[0][0], g_canon_keys[0][1], &index, &next, &state, &age) == 1 && index == 0 &&
               next >= 1 && state == 2 && age == -1);
        uint8_t fs[8];
        memcpy(fs, g_canon_keys[n - 1][1], 8);
        fs[7] ^= 0xff;
        uint8_t vs[8];
        memcpy(vs, g_canon_keys[n - 1][0], 8);
        int found = 0;
        for (size_t i = 0; i < n; ++i) found |= !memcmp(g_canon_keys[i][0], vs, 8) && !memcmp(g_canon_keys[i][1], fs, 8);
        assert(nvk_gfx_canon_pair_where(vs, fs, &index, &next, &state, &age) == found);
        puts("PASS canon pair lookup for slow first-use builds");
    }
    {   // 按程序创建提前建。换上一张 4 份的表（键已排序：第 i 份 VS = {i+1}、FS = {0x80+i}），手算：
        //   程序 1 = {第 3 份 FS, 第 3 份 VS}（阶段序反着给）→ 只有 VS→FS 方向在表里 → 压第 3 份；同一程序再来一次不重压 → 栈里 1 份
        //   程序 2 = {第 1 份 VS, 第 1 份 FS, 全零阶段} → 压第 1 份（全零键不配对）；栈 [3, 1]
        //   取份（调用方给的序号依次 0、1、2、3；种子首用序只留第 2 份，它没收到信号）：① 首用序里有信号的没有 → ② 首用序 2
        //   → ③ 不在首用序的信号按到达先后 3、1 → 序号 3 已建、往后找第一份没建的 = 0
        //   四次各取一份、互不重复；探针读第 3 份 = 建了、信号时刻 ≥ 0；第 2 份没收到信号
        static uint8_t keys[4][2][8];
        for (int i = 0; i < 4; ++i) { memset(keys[i], 0, sizeof keys[i]); keys[i][0][7] = (uint8_t)(i + 1); keys[i][1][7] = (uint8_t)(0x80 + i); }
        static _Atomic uint64_t hint_ms[4];
        static _Atomic uint8_t state4[4];
        static uint32_t stack[4];
        nvk_gfx_hints_release();
        atomic_store(&g_hint_phase, HINT_INSTALLED);
        g_canon_keys = keys;
        g_canon_hint_ms = hint_ms;
        g_canon_state = state4;
        g_hint_stack = stack;
        g_hint_top = g_hint_head = 0;
        atomic_store(&g_canon_nkeys, 4);
        uint8_t prog1[2][8], prog2[3][8] = {{0}};
        memcpy(prog1[0], keys[3][1], 8);
        memcpy(prog1[1], keys[3][0], 8);
        nvk_gfx_canon_hint((const uint8_t (*)[8])prog1, 2);
        nvk_gfx_canon_hint((const uint8_t (*)[8])prog1, 2);
        assert(g_hint_top == 1 && g_hint_stack[0] == 3);
        memcpy(prog2[0], keys[1][0], 8);
        memcpy(prog2[1], keys[1][1], 8);
        nvk_gfx_canon_hint((const uint8_t (*)[8])prog2, 3);
        assert(g_hint_top == 2 && g_hint_stack[1] == 1);
        // 种子表首用序：行序 第 2 份、第 2 份重复、表里没有的键、第 0 份 → 4 行、排上 [2, 0]（重复只取第一次、表外键跳过）
        static uint8_t seen_rows[4][2][8];
        const int rows[] = {2, 2, 9, 0};
        for (int r = 0; r < 4; ++r) {
            if (rows[r] == 9) memset(seen_rows[r], 0x55, sizeof seen_rows[r]);
            else memcpy(seen_rows[r], keys[rows[r]], sizeof seen_rows[r]);
        }
        struct nvk_gfx_warm_plan q = {.count = 4, .keys_owner = 1};
        q.seen_keys = malloc(sizeof seen_rows);
        assert(q.seen_keys);
        memcpy(q.seen_keys, seen_rows, sizeof seen_rows);
        q.nseen = q.seen_cap = 4;
        canon_order_build(&q);
        assert(q.norder == 2 && q.order[0] == 2 && q.order[1] == 0 && !q.seen_keys && strstr(order_note, "4 行，排上 2 份"));
        q.norder = 1;   // 只留第 2 份：取份顺序 首用序 2、信号先到的 3、信号后到的 1、键序（序号 3 已建 → 第一份没建的 0）
        int hinted = -1;
        const size_t want[4] = {2, 3, 1, 0};
        const int want_hinted[4] = {2, 1, 1, 0};
        for (size_t call = 0; call < 4; ++call) {
            int may_defer = -1;
            const size_t got = canon_pick(&q, call, &hinted, &may_defer);
            assert(may_defer == 1);
            if (got != want[call] || hinted != want_hinted[call]) {
                printf("FAIL: 第 %zu 次取份 期望 第 %zu 份（提前 %d），真结果 第 %zu 份（提前 %d）\n", call, want[call], want_hinted[call], got, hinted);
                return 1;
            }
            atomic_store(&state4[got], 2);
        }
        size_t index = 0, built = 0;
        int state = -1;
        int64_t age = -2;
        assert(nvk_gfx_canon_pair_where(keys[3][0], keys[3][1], &index, &built, &state, &age) == 1 && index == 3 && state == 2 && age >= 0);
        assert(nvk_gfx_canon_pair_where(keys[2][0], keys[2][1], &index, &built, &state, &age) == 1 && index == 2 && age == -1);
        free(q.order);
        puts("PASS canon warm order: seed first-use order, then created programs outside it in arrival order, then key order");
    }
    {   // 加载时一次性建程序（12-19 vivo 冷局：400/408 份的程序创建信号挤在进程起后 20–60 秒，用到散在整局）。
        //   同一张 4 份的表，种子首用序 [2, 0, 3, 1]；信号先到第 3 份、再到第 1 份。手算：
        //   第 1 次取：① 首用序里有信号且没建的第一份 = 3（2、0 没信号跳过，不消耗）
        //   这时第 0 份的程序才建（信号晚到）→ 第 2 次取：① = 0；第 3 次：① = 1；第 4 次：① 没了 → ② 首用序下一份没建的 = 2
        //   期望 3、0、1、2（提前 3、3、3、2）。原先「栈顶先取」会取 1、0、3、2：后到的信号先建，加载时一下压几千份就成了倒序乱挑
        for (int i = 0; i < 4; ++i) { atomic_store(&g_canon_state[i], 0); atomic_store(&g_canon_hint_ms[i], 0); }
        g_hint_top = g_hint_head = 0;
        uint8_t prog[2][8];
        const int arrive[2] = {3, 1};
        for (int a = 0; a < 2; ++a) {
            memcpy(prog[0], g_canon_keys[arrive[a]][0], 8);
            memcpy(prog[1], g_canon_keys[arrive[a]][1], 8);
            nvk_gfx_canon_hint((const uint8_t (*)[8])prog, 2);
        }
        static uint32_t order4[4] = {2, 0, 3, 1};
        struct nvk_gfx_warm_plan b = {.count = 4, .keys_owner = 1, .order = order4, .norder = 4};
        const size_t want[4] = {3, 0, 1, 2};
        const int want_hinted[4] = {3, 3, 3, 2};
        for (size_t call = 0; call < 4; ++call) {
            int hinted = -1, may_defer = -1;
            const size_t got = canon_pick(&b, call, &hinted, &may_defer);
            if (got != want[call] || hinted != want_hinted[call]) {
                printf("FAIL: 加载时一次性建程序 第 %zu 次取份 期望 第 %zu 份（提前 %d），真结果 第 %zu 份（提前 %d）\n", call, want[call], want_hinted[call], got, hinted);
                return 1;
            }
            atomic_store(&g_canon_state[got], 2);
            if (call == 0) {
                memcpy(prog[0], g_canon_keys[0][0], 8);
                memcpy(prog[1], g_canon_keys[0][1], 8);
                nvk_gfx_canon_hint((const uint8_t (*)[8])prog, 2);
            }
        }
        for (int i = 0; i < 4; ++i) atomic_store(&g_canon_state[i], 0);
        puts("PASS canon warm: load-time program burst follows the seed first-use order, late signals still taken first");
    }
    {   // 大配方同时只建一份（canon_heavy_gate / canon_pick）。沿用上面 4 份的表与状态数组，手算：
        //   槽被别路占着：第 1 份（3 MiB）让开 → 进 deferred、状态 3、探针报「没建」；第 2 份（1 MiB）不是大配方 → 2
        //   槽占着时取份不取让开的：给序号 0 → 第 0 份（可让）；第 0、2、3 份都建完后只剩让开的 → 取第 1 份、这次不许让（等槽）
        //   槽空出来后再让开一次：取份先取让开的那份、可让
        for (int i = 0; i < 4; ++i) atomic_store(&g_canon_state[i], 0);
        struct nvk_gfx_warm_plan h = {.count = 4, .keys_owner = 1};
        atomic_store(&h.heavy_busy, 1);
        assert(canon_heavy_gate(&h, 1, 3u << 20, 1) == 0 && h.ndeferred == 1 && h.deferrals == 1 && atomic_load(&g_canon_state[1]) == 3);
        size_t index = 0, built = 0;
        int state = -1, may_defer = -1, hinted = -1;
        int64_t age = 0;
        assert(nvk_gfx_canon_pair_where(g_canon_keys[1][0], g_canon_keys[1][1], &index, &built, &state, &age) == 1 && index == 1 && state == 0);
        assert(canon_heavy_gate(&h, 2, 1u << 20, 1) == 2);
        g_hint_top = g_hint_head = 0;
        size_t got = canon_pick(&h, 0, &hinted, &may_defer);
        assert(got == 0 && may_defer == 1 && h.ndeferred == 1);
        atomic_store(&g_canon_state[0], 2);
        atomic_store(&g_canon_state[2], 2);
        atomic_store(&g_canon_state[3], 2);
        got = canon_pick(&h, 3, &hinted, &may_defer);
        if (got != 1 || may_defer != 0 || h.ndeferred != 0) {
            printf("FAIL: 只剩让开的大配方时 期望 取第 1 份且不许再让，真结果 第 %zu 份 可让 %d 队里 %zu 份\n", got, may_defer, h.ndeferred);
            return 1;
        }
        atomic_store(&g_canon_state[1], 0);
        assert(canon_heavy_gate(&h, 1, 5u << 20, 1) == 0 && h.ndeferred == 1);
        atomic_store(&h.heavy_busy, 0);
        got = canon_pick(&h, 0, &hinted, &may_defer);
        assert(got == 1 && may_defer == 1 && h.ndeferred == 0);
        // 等槽时停局：返回 -1，不占槽
        atomic_store(&h.heavy_busy, 1);
        h.stopping = heavy_stop_now;
        assert(canon_heavy_gate(&h, 1, 5u << 20, 0) == -1 && atomic_load(&h.heavy_busy) == 1);
        h.stopping = NULL;
        atomic_store(&h.heavy_busy, 0);
        // 4 路各 200 次抢大配方槽（不许让）：同时在里面的最多 1 路
        pthread_t th[4];
        for (int i = 0; i < 4; ++i) assert(!pthread_create(&th[i], NULL, heavy_worker, &h));
        for (int i = 0; i < 4; ++i) assert(!pthread_join(th[i], NULL));
        if (atomic_load(&g_heavy_peak) != 1 || atomic_load(&g_heavy_done) != 800) {
            printf("FAIL: 大配方槽 期望 同时最多 1 路、共进 800 次，真结果 峰值 %d、%d 次\n", atomic_load(&g_heavy_peak), atomic_load(&g_heavy_done));
            return 1;
        }
        free(h.deferred);
        for (int i = 0; i < 4; ++i) atomic_store(&g_canon_state[i], 0);
        puts("PASS heavy canon recipes: one at a time, others step aside, deferred ones first when the slot frees, wait when only they remain");
    }
    {   // 大配方判据先看实测耗时表，没测过才按程序大小（canon_is_heavy）。手算：
        //   第 1 份实测 500 毫秒、程序 3 MiB → 不算大 → 2（程序大但实测快，light_by_cost 记 1）
        //   第 2 份实测 20000 毫秒、程序 100 KiB → 算大 → 槽被占、不许让、停局 → -1（heavy_by_cost 记 1）
        //   第 0 份没测过：3 MiB → 算大 → -1（heavy_by_size 记 1）；100 KiB → 2
        uint32_t cost[4] = {0, 500, 20000, 0};
        struct nvk_gfx_warm_plan h = {.count = 4, .cost_ms = cost, .stopping = heavy_stop_now};
        atomic_store(&h.heavy_busy, 1);
        const int fast_big = canon_heavy_gate(&h, 1, 3u << 20, 0), slow_small = canon_heavy_gate(&h, 2, 100u << 10, 0);
        const int unmeasured_big = canon_heavy_gate(&h, 0, 3u << 20, 0), unmeasured_small = canon_heavy_gate(&h, 0, 100u << 10, 0);
        if (fast_big != 2 || slow_small != -1 || unmeasured_big != -1 || unmeasured_small != 2 ||
            atomic_load(&h.light_by_cost) != 1 || atomic_load(&h.heavy_by_cost) != 1 || atomic_load(&h.heavy_by_size) != 1) {
            printf("FAIL: 大配方判据 期望 2/-1/-1/2、按实测快不限 1 按实测判大 1 按大小判大 1，真结果 %d/%d/%d/%d、%zu %zu %zu\n",
                   fast_big, slow_small, unmeasured_big, unmeasured_small, atomic_load(&h.light_by_cost),
                   atomic_load(&h.heavy_by_cost), atomic_load(&h.heavy_by_size));
            return 1;
        }
        // 实测耗时表落盘 / 载入：3 份（键按序）；第 1 份记 30000 再记 5000（取大，表里留 30000），第 2 份记 12000；
        //   再起一个计划载入 → {0, 30000, 12000}、读到 2 行、对上 2 份；表尾追加一行坏的 → 读到 3 行、仍对上 2 份
        char dir[1024];
        snprintf(dir, sizeof dir, "%s/costtest", argv[1]);
        assert(!mkdir(dir, 0700) || errno == EEXIST);
        assert(!setenv("S2A_DIRECT_CACHE_DIR", dir, 1));
        struct canon_pair pairs[3] = {0};
        for (int i = 0; i < 3; ++i) { pairs[i].key[0][0] = (uint8_t)(0x10 + i); pairs[i].key[1][7] = (uint8_t)(0xa0 + i); }
        struct nvk_gfx_warm_plan q = {.count = 3, .pairs = pairs};
        canon_cost_load(&q);
        assert(q.cost_ms && q.cost_path[0] && q.cost_rows == 0);
        canon_cost_note(&q, 1, 30000);
        canon_cost_note(&q, 1, 5000);
        canon_cost_note(&q, 2, 12000);
        struct nvk_gfx_warm_plan r = {.count = 3, .pairs = pairs};
        canon_cost_load(&r);
        if (!r.cost_ms || r.cost_ms[0] != 0 || r.cost_ms[1] != 30000 || r.cost_ms[2] != 12000 || r.cost_rows != 2 || r.cost_known != 2) {
            printf("FAIL: 实测耗时表 期望 {0,30000,12000} 读 2 行对上 2 份，真结果 {%u,%u,%u} 读 %zu 行对上 %zu 份\n",
                   r.cost_ms ? r.cost_ms[0] : 9, r.cost_ms ? r.cost_ms[1] : 9, r.cost_ms ? r.cost_ms[2] : 9, r.cost_rows, r.cost_known);
            return 1;
        }
        FILE *t = fopen(q.cost_path, "r");
        char line[96];
        assert(t && fgets(line, sizeof line, t) && !strcmp(line, "1100000000000000\t00000000000000a1\t30000\n"));
        fclose(t);
        t = fopen(q.cost_path, "a");
        assert(t && fputs("zz\tnot-a-row\n", t) >= 0);
        fclose(t);
        struct nvk_gfx_warm_plan u = {.count = 3, .pairs = pairs};
        canon_cost_load(&u);
        assert(u.cost_rows == 3 && u.cost_known == 2 && u.cost_ms[1] == 30000);
        free(q.cost_ms); free(r.cost_ms); free(u.cost_ms);
        assert(!setenv("S2A_DIRECT_CACHE_DIR", argv[1], 1));
        puts("PASS heavy canon recipes judged by measured build time first, program size only when unmeasured; the time table keeps the max and survives a bad row");
    }
    return 0;
}
