// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
#pragma once
#include "spirv_mesh_spv.h"

// Sparse OMAP components stay in hardware order. Block stride counts *components*,
// not vec4s. All vertex blocks precede all primitive blocks (MeshStage.EntryMcX).
static inline uint32_t mx_block(struct mx_builder* b, uint32_t base, uint32_t item, uint32_t stride) {
    uint32_t block = MX_U(b, UDiv, item, mx_const(b, 32));
    uint32_t lane = MX_U(b, UMod, item, mx_const(b, 32));
    return mx_add(b, mx_add(b, base, MX_U(b, IMul, block, mx_const(b, stride))), lane);
}

// On success caller frees *out. nw counts uint32 words. Output raw clip Z for
// s2a_spirv_vs_depth. Single Position block and exit also permit VS link padding.
static inline const char* s2a_spirv_mesh_pull(const struct nvk_mesh_meta* m, uint32_t set, uint32_t binding,
                                              uint32_t** out, size_t* nw) {
    if (!out || !nw) return "mesh_output";
    *out = NULL;
    *nw = 0;
    if (!nvk_mesh_valid(m) || m->kind != NVK_MESH_MS || !m->nv || m->nv > 132 || m->np > 128 || !m->vertex ||
        (m->np && !m->primitive))
        return "mesh_pull_meta";
    uint32_t vstride = m->nv * 32, pstride = m->np * 32;
    uint32_t pbase = (m->max_v + 31) / 32 * vstride;
    uint32_t out_word = m->stage_memory[2] / 4, prim = m->stage_memory[3] / 4;
    if (out_word + pbase + (m->max_p + 31) / 32 * pstride > prim) return "mesh_pull_layout";

    struct {
        uint32_t offset[4], output;
        int active;
    } attrs[33] = {0};
    for (uint32_t i = 0; i < m->nv + m->np; ++i) {
        int per_prim = i >= m->nv;
        struct nvk_mesh_component c = per_prim ? m->primitive[i - m->nv] : m->vertex[i];
        if (c.location < (per_prim ? 0 : -1) || c.location >= 32 || c.component < 0 || c.component >= 4)
            return "mesh_pull_component";
        uint32_t slot = (uint32_t)(c.location + 1);
        if (attrs[slot].offset[c.component]) return "mesh_pull_duplicate";
        attrs[slot].active = 1;
        attrs[slot].offset[c.component] = i + 1;
    }
    if (!attrs[0].active) return "mesh_pull_position";

    struct mx_builder builder = {.next = 1}, *b = &builder;
    uint32_t header[] = {SpvMagicNumber, 0x10300, 0, 0, 0};
    mx_append(&b->pre, header, 5);
    MX_OP(b->pre, Capability, SpvCapabilityShader);
    MX_OP(b->pre, MemoryModel, SpvAddressingModelLogical, SpvMemoryModelGLSL450);
    uint32_t entry = mx_id(b), vvoid = mx_id(b), fn = mx_id(b);
    b->u32 = mx_id(b);
    b->boolean = mx_id(b);
    uint32_t f32 = mx_id(b), vec = mx_id(b), block = mx_id(b);
    MX_TYPE(b, TypeVoid, vvoid);
    MX_TYPE(b, TypeFunction, fn, vvoid);
    MX_TYPE(b, TypeInt, b->u32, 32, 0);
    MX_TYPE(b, TypeBool, b->boolean);
    MX_TYPE(b, TypeFloat, f32, 32);
    MX_TYPE(b, TypeVector, vec, f32, 4);
    MX_TYPE(b, TypeStruct, block, vec);
    MX_DEC(b, block, SpvDecorationBlock);
    MX_OP(b->decorations, MemberDecorate, block, 0, SpvDecorationBuiltIn, SpvBuiltInPosition);
    MX_OP(b->decorations, MemberDecorate, block, 0, SpvDecorationInvariant);
    uint32_t pos = mx_var(b, SpvStorageClassOutput, block);
    uint32_t ptr = mx_ptr(b, SpvStorageClassOutput, vec);
    uint32_t vid = mx_var(b, SpvStorageClassInput, b->u32);
    MX_DEC(b, vid, SpvDecorationBuiltIn, SpvBuiltInVertexIndex);
    uint32_t ep[7 + 32] = {SpvOpEntryPoint, SpvExecutionModelVertex, entry, 0x6e69616d, 0, vid, pos};
    uint32_t count = 7;
    for (uint32_t i = 1; i <= 32; ++i) {
        if (!attrs[i].active) continue;
        ep[count++] = attrs[i].output = mx_id(b);
        MX_TYPE(b, Variable, ptr, attrs[i].output, SpvStorageClassOutput);
        MX_DEC(b, attrs[i].output, SpvDecorationLocation, i - 1);
    }
    ep[0] |= count << 16;
    mx_append(&b->pre, ep, count);
    mx_exchange(b, set, binding, 1);
    uint32_t zero = mx_id(b), one = mx_id(b);
    MX_TYPE(b, Constant, f32, zero, 0);
    MX_TYPE(b, Constant, f32, one, 0x3f800000);
    MX_BODY(b, Function, vvoid, entry, 0, fn);
    MX_BODY(b, Label, mx_id(b));
    uint32_t index = mx_load(b, vid), stride = mx_const(b, m->np ? m->max_p * 3 : m->max_v);
    uint32_t gid = MX_U(b, UDiv, index, stride), v = MX_U(b, UMod, index, stride);
    uint32_t base =
        mx_add(b, MX_HEADER(b, mesh_slice_base), MX_U(b, IMul, gid, mx_const(b, nvk_mesh_words(m))));
    uint32_t out_base = mx_plus(b, base, out_word), pb = 0;
    if (m->np) {
        uint32_t p = MX_U(b, UDiv, v, mx_const(b, 3));
        pb = mx_block(b, mx_plus(b, out_base, pbase), p, pstride);
        uint32_t word = mx_read(b, mx_add(b, mx_plus(b, base, prim + 1), MX_U(b, UDiv, v, mx_const(b, 4))));
        uint32_t shift = MX_U(b, IMul, MX_U(b, UMod, v, mx_const(b, 4)), mx_const(b, 8));
        v = mx_min(b, MX_U(b, BitwiseAnd, MX_U(b, ShiftRightLogical, word, shift), mx_const(b, 255)),
                   m->max_v - 1);
    }
    uint32_t vb = mx_block(b, out_base, v, vstride);
    attrs[0].output = mx_id(b);
    MX_BODY(b, AccessChain, ptr, attrs[0].output, pos, mx_const(b, 0));
    for (uint32_t i = 0; i <= 32; ++i) {
        if (!attrs[i].active) continue;
        uint32_t values[4] = {zero, zero, zero, one};
        for (uint32_t k = 0; k < 4; ++k) {
            if (!attrs[i].offset[k]) continue;
            uint32_t c = attrs[i].offset[k] - 1;
            uint32_t at = c < m->nv ? mx_plus(b, vb, c * 32) : mx_plus(b, pb, (c - m->nv) * 32);
            values[k] = mx_id(b);
            MX_BODY(b, Bitcast, f32, values[k], mx_read(b, at));
        }
        uint32_t value = mx_id(b);
        MX_BODY(b, CompositeConstruct, vec, value, values[0], values[1], values[2], values[3]);
        MX_BODY(b, Store, attrs[i].output, value);
    }
    MX_BODY(b, Return);
    MX_BODY(b, FunctionEnd);
    return mx_finish(b, NULL, out, nw);
}
