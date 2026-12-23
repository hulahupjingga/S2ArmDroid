// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
#ifndef S2A_SPIRV_MESH_XO_H
#define S2A_SPIRV_MESH_XO_H

// dm_xo is one std430 SSBO. ALL offsets are in uint32 words from its start, including
// this header. Preserve the dispatch/draw, count, map and slice slots of nvn_geometry.inc.
// Each draw owns a fresh header. Order scheduler(clamp) -> TS -> scheduler(scan) -> MS
// -> expand -> indexed draw with compute-write -> shader-read / indirect / index barriers.
// The taskless path starts at scheduler(mesh only). The indirect source is {count, first}.
#define NVK_MESH_HEADER_WORDS 32
#define NVK_MESH_SCAN 0
#define NVK_MESH_CLAMP_TASKS 1
#define NVK_MESH_ONLY 2
#define NVK_MESH_ONLY_INDIRECT 3

#ifdef NVK_MESH_GLSL
#define uint32_t uint
#else
#include <stddef.h>
#include <stdint.h>
#endif

struct nvk_mesh_xo_hdr {
    uint32_t first;               // 0
    uint32_t task_slice_base;     // 1
    uint32_t map_base;            // 2: one (task << 10) | child per mesh group
    uint32_t task_cap, mesh_cap;  // 3, 4
    uint32_t task_slice_words;    // 5
    uint32_t task_count;          // 6: clamped task dispatch count
    uint32_t max_p;               // 7
    uint32_t mesh_dispatch[3];    // 8..10: VkDispatchIndirectCommand
    uint32_t max_v;               // 11
    uint32_t index_base;          // 12: VK_INDEX_TYPE_UINT32
    uint32_t draw[5];             // 13..17: VkDrawIndexedIndirectCommand
    uint32_t actual_mesh_groups;  // 18: before mesh_cap
    uint32_t requested;           // 19: direct count or original indirect count
    uint32_t task_dispatch[3];    // 20..22: VkDispatchIndirectCommand
    uint32_t mesh_slice_base;     // 23
    uint32_t mesh_slice_words;    // 24
    uint32_t task_out_word;       // 25: relative to task slice
    uint32_t prim_word;           // 26: relative to mesh slice
    uint32_t has_prim_attrs;      // 27
    uint32_t guard_tripped;       // 28: bit 0, atomic OR, host must report
    uint32_t reserved[3];         // 29..31
};

#ifdef NVK_MESH_GLSL
#undef uint32_t
#else
#define NVK_MESH_WORD(field) ((uint32_t)(offsetof(struct nvk_mesh_xo_hdr, field) / 4))
_Static_assert(sizeof(struct nvk_mesh_xo_hdr) == 4 * NVK_MESH_HEADER_WORDS, "mesh header");
_Static_assert(NVK_MESH_WORD(mesh_dispatch) == 8 && NVK_MESH_WORD(draw) == 13 &&
                   NVK_MESH_WORD(task_dispatch) == 20 && NVK_MESH_WORD(mesh_slice_base) == 23,
               "indirect ABI");

struct nvk_mesh_schedule_push {
    uint32_t mode, indirect_word;
};
enum nvk_mesh_kind { NVK_MESH_TS = 1, NVK_MESH_MS };
struct nvk_mesh_component {
    int location, component;
};  // -1 = Position (null in mesh JSON)
struct nvk_mesh_meta {
    enum nvk_mesh_kind kind;
    uint32_t threads, payload_bytes, has_task, max_v, max_p;
    uint32_t stage_memory[4], stage_memory_size, own_shared;  // bytes, DshVk mesh reflection
    uint32_t slice_words;                                     // 0 = include a clamp word, then align to 16 bytes
    const struct nvk_mesh_component *vertex, *primitive;
    uint32_t nv, np;  // component counts, only pull and host layout need the lists
};

static inline uint32_t nvk_mesh_words(const struct nvk_mesh_meta* m) {
    return m->slice_words ? m->slice_words : ((m->stage_memory_size + 4 + 15) / 16) * 4;
}

// MeshStage.Memory: TS Relay omits the input payload. The TS end marker is a byte
// offset (not necessarily aligned), unlike the MS primitive count word.
static inline int nvk_mesh_valid(const struct nvk_mesh_meta* m) {
    if (!m || m->own_shared || !m->threads || m->threads > 1024 || m->payload_bytes > 65535 ||
        m->has_task > 1 || m->stage_memory_size > (1u << 27) || (m->stage_memory_size & 3) ||
        m->stage_memory[0] || m->stage_memory[1] != 16 || m->slice_words > (1u << 25) ||
        nvk_mesh_words(m) <= m->stage_memory_size / 4)
        return 0;
    uint32_t out = 16 + ((m->payload_bytes + 15) & ~15u), prim = m->stage_memory[3];
    if (m->kind == NVK_MESH_TS) {
        if (m->payload_bytes > 16384) out = 16;
        return !m->has_task && m->payload_bytes >= 8 && m->stage_memory[2] == out &&
               prim == out + m->payload_bytes && m->stage_memory_size == ((prim + 3) & ~3u);
    }
    return m->kind == NVK_MESH_MS && m->max_v && m->max_v <= 256 && m->max_p && m->max_p <= 65535 &&
           (!m->has_task || m->payload_bytes >= 8) && m->stage_memory[2] == out && prim > out &&
           prim <= m->stage_memory_size && !((prim - out) % 128) &&
           m->stage_memory_size - prim == ((7 + 3 * m->max_p) & ~3u);
}

// Returns required SSBO words, or 0 on refusal. Caller also enforces device dispatch,
// descriptor range and allocation limits. Use the same immutable metadata for both modules.
static inline uint32_t nvk_mesh_xo_init(struct nvk_mesh_xo_hdr* h, const struct nvk_mesh_meta* ts,
                                        const struct nvk_mesh_meta* ms, uint32_t task_cap, uint32_t mesh_cap,
                                        uint32_t first, uint32_t count) {
    if (!h || !nvk_mesh_valid(ms) || ms->kind != NVK_MESH_MS || !!ts != ms->has_task || !!ts != !!task_cap ||
        !mesh_cap || task_cap > 65535 || mesh_cap > 65535 ||
        (ts && (!nvk_mesh_valid(ts) || ts->kind != NVK_MESH_TS || ts->payload_bytes != ms->payload_bytes)))
        return 0;
    uint32_t tw = ts ? nvk_mesh_words(ts) : 0, mw = nvk_mesh_words(ms);
    uint64_t map = NVK_MESH_HEADER_WORDS + (uint64_t)task_cap * tw;
    uint64_t slices = (map + (ts ? mesh_cap : 0) + 3) & ~UINT64_C(3);
    uint64_t indices = slices + (uint64_t)mesh_cap * mw;
    uint64_t end = indices + (uint64_t)mesh_cap * ms->max_p * 3;
    if (end > UINT32_MAX / 4) return 0;
    uint32_t n = ts ? (count < task_cap ? count : task_cap) : 0;
    *h = (struct nvk_mesh_xo_hdr){
        .first = first,
        .task_slice_base = NVK_MESH_HEADER_WORDS,
        .map_base = (uint32_t)map,
        .task_cap = task_cap,
        .mesh_cap = mesh_cap,
        .task_slice_words = tw,
        .task_count = n,
        .max_p = ms->max_p,
        .max_v = ms->max_v,
        .index_base = (uint32_t)indices,
        .requested = count,
        .task_dispatch = {n, 1, 1},
        .mesh_slice_base = (uint32_t)slices,
        .mesh_slice_words = mw,
        .task_out_word = ts ? ts->stage_memory[2] / 4 : 0,
        .prim_word = ms->stage_memory[3] / 4,
        .has_prim_attrs = !!ms->np,
    };
    return (uint32_t)end;
}
#endif
#endif
