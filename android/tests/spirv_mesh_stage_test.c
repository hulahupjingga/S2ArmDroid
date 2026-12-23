// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// Invoked by spirv_mesh_stage_test.py. Fail each allocation in turn, including growth
// of partially emitted streams. Track live blocks even on hosts without LeakSanitizer.
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "spirv_vs_depth.h"
#include "spirv_vs_link_pad.h"

static size_t allocations, fail_at, live;
static void* test_calloc(size_t n, size_t bytes) {
    if (++allocations == fail_at) return NULL;
    void* v = calloc(n, bytes);
    if (v) ++live;
    return v;
}
static void* test_realloc(void* p, size_t n) {
    if (++allocations == fail_at) return NULL;
    int fresh = p == NULL;
    void* v = realloc(p, n);
    if (v && fresh) ++live;
    return v;
}
static void test_free(void* p) {
    if (p) {
        assert(live > 0);
        --live;
    }
    free(p);
}
#define calloc test_calloc
#define realloc test_realloc
#define free test_free
#include "spirv_mesh_stage.h"
#include "spirv_mesh_pull.h"
#include "spirv_mesh_helpers.h"
#undef calloc
#undef realloc
#undef free

// 直接编译后端的整段分支，记录普通 CS 的改写和网格核的跳过。测试不初始化 Vulkan。
#include "../native/nvn/nvn_vk_cs_exit_barrier.h"
#include "../native/nvn/nvn_vk_subgroup64.h"
enum { NVN_GPU_SH_CS = 5, NVN_PLAT_LOG_INFO, NVN_PLAT_LOG_RED };
static int exit_checks, exit_logs;
static int nvn_plat_flag(const char* name, int fallback) {
    assert(!strcmp(name, "nvk_cs_exit_barrier"));
    ++exit_checks;
    return fallback;
}
static void nvn_plat_log(int level, const char* tag, const char* line) {
    assert(level == NVN_PLAT_LOG_INFO && !strcmp(tag, "gpu") && !strstr(line, "【红】"));
    ++exit_logs;
}
static uint32_t* backend_exit(const uint32_t* w, size_t* nw, int wrapped) {
    const struct { int stage, mesh_wrapped; uint8_t key[8]; } shader = {NVN_GPU_SH_CS, wrapped, {0}}, *s = &shader;
    struct { const uint32_t* pCode; size_t codeSize; } ci = {w, *nw * 4};
    uint32_t* array_code = NULL;
#include "mesh_backend_exit.inc"
    assert(ci.pCode == (array_code ? array_code : w));
    *nw = ci.codeSize / 4;
    return array_code;
}

static const struct nvk_mesh_component vertex[] = {{-1, 0}, {-1, 1}, {-1, 2}, {-1, 3}, {0, 0}, {1, 2}};
static const struct nvk_mesh_component primitive[] = {{2, 1}, {3, 3}};
static const struct nvk_mesh_meta ts = {.kind = NVK_MESH_TS,
                                        .threads = 32,
                                        .payload_bytes = 33,
                                        .stage_memory = {0, 16, 64, 97},
                                        .stage_memory_size = 100};
static const struct nvk_mesh_meta ms = {.kind = NVK_MESH_MS,
                                        .threads = 32,
                                        .max_v = 33,
                                        .max_p = 9,
                                        .stage_memory = {0, 16, 16, 1552},
                                        .stage_memory_size = 1584,
                                        .vertex = vertex,
                                        .nv = 6};
static const struct nvk_mesh_meta task = {.kind = NVK_MESH_MS,
                                          .threads = 32,
                                          .payload_bytes = 33,
                                          .has_task = 1,
                                          .max_v = 33,
                                          .max_p = 9,
                                          .stage_memory = {0, 16, 64, 2112},
                                          .stage_memory_size = 2144,
                                          .vertex = vertex,
                                          .nv = 6,
                                          .primitive = primitive,
                                          .np = 2};

static void layout_test(void) {
    struct nvk_mesh_xo_hdr h;
    uint32_t words = nvk_mesh_xo_init(&h, &ts, &task, 2, 7, 42, 3);
    assert(words == 96 + 7 * (540 + 27));
    assert(h.first == 42 && h.task_slice_base == 32 && h.task_slice_words == 28 && h.map_base == 88 &&
           h.mesh_slice_base == 96 && h.index_base == 96 + 7 * 540 && h.task_dispatch[0] == 2 &&
           h.requested == 3 && h.task_out_word == 16 && h.prim_word == 528 && h.has_prim_attrs &&
           !h.guard_tripped);
    assert(nvk_mesh_xo_init(&h, NULL, &ms, 0, 2, 10, 2) == 32 + 2 * (400 + 27));
    assert(!nvk_mesh_xo_init(&h, NULL, &task, 0, 2, 10, 2));
    struct nvk_mesh_meta bad = task;
    bad.slice_words = 536;  // No word left to absorb a clamped write.
    assert(!nvk_mesh_xo_init(&h, &ts, &bad, 2, 7, 42, 3));
    bad.slice_words = 1 << 20;
    assert(!nvk_mesh_xo_init(&h, &ts, &bad, 2, 65535, 42, 3));
    bad = task;
    bad.payload_bytes = 34;
    assert(!nvk_mesh_xo_init(&h, &ts, &bad, 2, 7, 42, 3));
    uint32_t* out;
    size_t n;
    bad = ms;
    bad.nv = 133;
    assert(s2a_spirv_mesh_pull(&bad, 2, 3, &out, &n) && !out && !n);
    bad.nv = 1;
    bad.vertex = primitive;
    assert(s2a_spirv_mesh_pull(&bad, 2, 3, &out, &n) && !out && !n);
    bad.vertex = (struct nvk_mesh_component[]){{-1, 4}};
    assert(s2a_spirv_mesh_pull(&bad, 2, 3, &out, &n) && !out && !n);
    bad.vertex = (struct nvk_mesh_component[]){{-1, 1}, {-1, 1}};
    bad.nv = 2;
    assert(s2a_spirv_mesh_pull(&bad, 2, 3, &out, &n) && !out && !n);
}

static void save(const char* name, const uint32_t* w, size_t bytes) {
    FILE* f = fopen(name, "wb");
    assert(f && fwrite(w, 1, bytes, f) == bytes && !fclose(f));
}

static const char* refuse(const uint32_t* w, size_t nw, const struct nvk_mesh_meta* m) {
    size_t n = 1;
    uint32_t* out = (uint32_t*)w;
    const char* why = s2a_spirv_mesh_stage(w, nw, m, 2, 3, &out, &n);
    assert(why && !out && !n && !live);
    return why;
}

// Mutate one word at a time in the validated native shader.
static void subgroup_refusals(uint32_t* w, size_t nw, const struct nvk_mesh_meta* m) {
    uint32_t wg = 0, input = 0, lane = 0, count = 0;
    for (uint32_t* p = w + 5; p < w + nw; p += mx_wc(p)) {
        if (mx_op(p) == SpvOpCapability && p[1] == SpvCapabilityGroupNonUniformVote) {
            p[1] = SpvCapabilityGroupNonUniformArithmetic;
            assert(!strcmp(refuse(w, nw, m), "mesh_capability"));
            p[1] = SpvCapabilityGroupNonUniformVote;
        }
        if (mx_op(p) == SpvOpDecorate && p[2] == SpvDecorationBuiltIn && p[3] == SpvBuiltInSubgroupLocalInvocationId)
            input = p[1];
        if (mx_op(p) == SpvOpControlBarrier) wg = p[1];
        if (mx_op(p) == SpvOpLoad && p[3] == input) lane = p[2];
        if (mx_op(p) < SpvOpGroupNonUniformAll || mx_op(p) > SpvOpGroupNonUniformShuffle) continue;
        uint32_t scope = p[3];
        assert(wg && lane);
        if (!count) {
            uint32_t* def = w + 5;
            while (def < p && !(mx_op(def) == SpvOpConstant && def[2] == scope)) def += mx_wc(def);
            assert(def < p && def[3] == SpvScopeSubgroup);
            *def = (4u << 16) | SpvOpSpecConstant;
            assert(!strcmp(refuse(w, nw, m), "mesh_subgroup_scope"));
            *def = (4u << 16) | SpvOpConstant;
        }
        p[3] = wg;
        assert(!strcmp(refuse(w, nw, m), "mesh_subgroup_scope"));
        p[3] = lane;  // dynamic, even when a lane happens to be 3
        assert(!strcmp(refuse(w, nw, m), "mesh_subgroup_scope"));
        p[3] = scope;
        ++count;
        if (mx_op(p) == SpvOpGroupNonUniformShuffle) {
            const SpvOp denied[] = {SpvOpGroupNonUniformShuffleXor, SpvOpGroupNonUniformShuffleUp,
                                    SpvOpGroupNonUniformShuffleDown, SpvOpGroupNonUniformBroadcast,
                                    SpvOpGroupNonUniformIAdd};
            uint32_t original = *p;
            for (unsigned i = 0; i < sizeof denied / sizeof *denied; ++i) {
                *p = (6u << 16) | denied[i];
                assert(!strcmp(refuse(w, nw, m), "mesh_instruction"));
            }
            *p = original;
        }
    }
    assert(count == 5);
}

static void malformed(uint32_t* w, size_t nw, struct nvk_mesh_meta m) {
    for (size_t n = 0; n < nw; ++n)
        refuse(w, n, &m);
    for (size_t i = 5; i < nw; i += w[i] >> 16) {
        uint32_t op = w[i];
        w[i] &= 65535;
        refuse(w, nw, &m);
        w[i] = op;
        if ((op & 65535) == SpvOpAccessChain) {
            uint32_t id = w[i + 4];
            w[i + 4] = w[3];
            refuse(w, nw, &m);
            w[i + 4] = id;
        }
    }
    uint32_t bound = w[3];
    w[3] = UINT32_MAX;
    refuse(w, nw, &m);
    w[3] = bound;
    m.own_shared = 1;
    refuse(w, nw, &m);
    m.own_shared = 0;
    ++m.threads;
    refuse(w, nw, &m);
}

int main(int argc, char** argv) {
    assert(argc == 4 || argc == 5);
    layout_test();
    uint32_t input[65536], copy[65536], *out = NULL;
    FILE* src = fopen(argv[2], "rb");
    assert(src);
    size_t nw = fread(input, 4, 65536, src), n = 0;
    assert(nw && feof(src) && !fclose(src));
    memcpy(copy, input, nw * 4);
    const char* mode = argv[1];
    int pull = !strncmp(mode, "pull", 4);
    struct nvk_mesh_meta m = !strcmp(mode, "ts")                                     ? ts
                             : (!strcmp(mode, "task") || !strcmp(mode, "pull-prim")) ? task
                                                                                     : ms;
    if (!strcmp(mode, "relay")) {
        m = ts;
        m.payload_bytes = 27904;
        m.stage_memory[2] = 16;
        m.stage_memory[3] = m.stage_memory_size = 27920;
    }
    if (!strcmp(mode, "pull-prim")) {
        m.max_p = 35;
        m.stage_memory_size = 2224;
    }
    if (!strcmp(mode, "task64")) {
        m = task;
        m.threads = 64;
    }
    if (!strcmp(mode, "reject-task")) {
        refuse(input, nw, &task);
        return 0;
    }
    if (!strcmp(mode, "reject")) {
        refuse(input, nw, &m);
        return 0;
    }
    if (!strcmp(mode, "exit")) {
        assert(nvn_vk_cs_exit_barrier_audit(input, (uint32_t)nw) == 1);
        uint32_t* fixed = backend_exit(input, &nw, 0);
        assert(fixed && exit_checks == 1 && exit_logs == 1 && !nvn_vk_cs_exit_barrier_audit(fixed, (uint32_t)nw));
        assert(!s2a_spirv_mesh_stage(fixed, nw, &m, 2, 3, &out, &n));
        free(fixed);
        assert(!backend_exit(out, &n, 1) && exit_checks == 1 && exit_logs == 1);
        save(argv[3], out, n * 4);
        test_free(out);
        assert(!live);
        return 0;
    }
    if (!strcmp(mode, "ts")) malformed(input, nw, m);

    size_t attempts = 0;
    for (fail_at = 0; fail_at <= attempts; ++fail_at) {
        allocations = 0;
        const char* why = pull ? s2a_spirv_mesh_pull(&m, 2, 3, &out, &n)
                               : s2a_spirv_mesh_stage(input, nw, &m, 2, 3, &out, &n);
        assert(!memcmp(input, copy, nw * 4));
        if (fail_at) {
            assert(why && !out && !n && !live);
            continue;
        }
        if (why) fprintf(stderr, "%s: %s\n", mode, why);
        assert(!why && out && n && live == 1);
        attempts = allocations;
        save(argv[3], out, n * 4);
        if (argc == 5) {
            uint32_t *lowered = NULL, words = 0, count = 0;
            int status;
            assert(!nvn_vk_subgroup_stage(out, (uint32_t)n, 1u << SpvExecutionModelGLCompute, &words, &count, &status));
            assert(status == NVK_SG_UNCHANGED && words == n && !count);
            assert(nvn_vk_subgroup64(out, (uint32_t)n, 0x1b, &lowered, &words) == 1);
            save(argv[4], lowered, words * 4);
            free(lowered);
        }
        if (pull) {
            uint32_t *z, *padded;
            size_t zb, pb;
            int oom;
            assert(!s2a_spirv_vs_depth(out, n * 4, 0, &z, &zb));
            assert(s2a_spirv_vs_link_pad(z, zb, input, nw * 4, 1u << 9, 128, &padded, &pb, &oom));
            assert(!oom);
            save("depth.spv", z, zb);
            save("padded.spv", padded, pb);
            free(z);
            free(padded);
        }
        test_free(out);
        assert(!live && attempts);
    }
    fail_at = 0;
    if (argc == 5) subgroup_refusals(input, nw, &m);
    save("schedule.spv", nvk_mesh_schedule_spv, sizeof nvk_mesh_schedule_spv);
    save("expand.spv", nvk_mesh_expand_spv, sizeof nvk_mesh_expand_spv);
    printf("%s: %zu allocation failures rejected\n", argv[3], attempts);
    return 0;
}
