// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// NVN registers hold the bits *after* vertex fetch. The bound format does
// widening, normalization and scaled conversion (or replay supplies RGBA32F).
// Match Ryujinx GetUserDefinedType / BitcastIfNeeded at this boundary only.
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "spirv_result.h"

enum { VIN_FLOAT = 1, VIN_UINT, VIN_SINT, VIN_KINDS, VIN_MAX_WORDS = 512 * 1024 / 4, VIN_MAX_BOUND = 65536 };

struct vin_id {
    const uint32_t *def;
    uint32_t pointee;                 // Input pointer type only
    uint8_t kind, lanes, location, in_main, target;
};

struct vin_types {
    uint32_t value[VIN_KINDS][5], pointer[VIN_KINDS][5]; // lanes 1..4
    uint8_t needed[VIN_KINDS][5];
};

// A word equal to a tracked pointer is a use unless known to be a literal.
// In particular no arithmetic, image, subgroup or extension opcode gets a
// blanket exemption. Only the instruction number in OpExtInst is a literal.
static int vin_literal(const uint32_t *p, unsigned op, unsigned j) {
    switch (op) {
    case SpvOpCapability: case SpvOpMemoryModel: case SpvOpExtension:
    case SpvOpSourceContinued: case SpvOpSourceExtension: case SpvOpModuleProcessed:
        return 1;
    case SpvOpSource: return j != 3;
    case SpvOpEntryPoint: return j == 1 || j == 3 || j == 4;
    case SpvOpExecutionMode: case SpvOpLine: case SpvOpName: case SpvOpMemberName:
    case SpvOpString: case SpvOpExtInstImport: case SpvOpTypeInt: case SpvOpTypeFloat:
    case SpvOpSelectionMerge:
        return j > 1;
    case SpvOpDecorate: case SpvOpMemberDecorate: {
        unsigned d = op == SpvOpDecorate ? 2 : 3;
        if (j <= d) return j != 1;
        // Other decorations can take ID parameters.
        switch (p[d]) {
        case SpvDecorationLocation: case SpvDecorationComponent: case SpvDecorationBuiltIn:
        case SpvDecorationBinding: case SpvDecorationDescriptorSet: case SpvDecorationSpecId:
        case SpvDecorationArrayStride: case SpvDecorationMatrixStride: case SpvDecorationOffset:
            return j == d + 1;
        default: return 0;
        }
    }
    case SpvOpConstant: case SpvOpSpecConstant: case SpvOpTypeVector:
    case SpvOpTypeMatrix: case SpvOpTypeImage:
        return j > 2;
    case SpvOpTypePointer: return j == 2;
    case SpvOpFunction: case SpvOpVariable: case SpvOpLoopMerge: return j == 3;
    case SpvOpExtInst: return j == 4;
    case SpvOpSwitch: return j >= 3 && (j & 1u); // 32-bit selector verified below
    case SpvOpCompositeExtract: case SpvOpBranchConditional: return j > 3;
    case SpvOpCompositeInsert: case SpvOpVectorShuffle: return j > 4;
    case SpvOpLoad: case SpvOpStore: {
        unsigned mask = op == SpvOpLoad ? 4 : 3;
        return j == mask || (j == mask + 1 && (p[mask] & SpvMemoryAccessAlignedMask));
    }
    case SpvOpImageSampleImplicitLod: case SpvOpImageSampleExplicitLod:
    case SpvOpImageSampleProjImplicitLod: case SpvOpImageSampleProjExplicitLod:
    case SpvOpImageFetch: case SpvOpImageRead: return j == 5;
    case SpvOpImageSampleDrefImplicitLod: case SpvOpImageSampleDrefExplicitLod:
    case SpvOpImageSampleProjDrefImplicitLod: case SpvOpImageSampleProjDrefExplicitLod:
    case SpvOpImageGather: case SpvOpImageDrefGather: return j == 6;
    case SpvOpImageWrite: return j == 4;
    case SpvOpGroupNonUniformBallotBitCount: return j == 4;
    default:
        return j == 4 && op >= SpvOpGroupNonUniformIAdd && op <= SpvOpGroupNonUniformLogicalXor;
    }
}

// Keep the original pointer types and their other users. Emit missing types
// once, after the last original type and before the moved Input variables.
static size_t vin_declarations(uint32_t *out, uint32_t *next, struct vin_types *types,
                               const struct vin_id *ids, const uint32_t vars[32]) {
    size_t at = 0;
    for (unsigned k = VIN_FLOAT; k <= VIN_SINT; k++) {
        uint32_t *t = types->value[k], *ptr = types->pointer[k];
        for (unsigned n = 1; n <= 4; n++) {
            if (!types->needed[k][n]) continue;
            if (!t[1]) {
                unsigned wc = k == VIN_FLOAT ? 3 : 4;
                unsigned op = k == VIN_FLOAT ? SpvOpTypeFloat : SpvOpTypeInt;
                uint32_t scalar[] = {wc << 16 | op, (*next)++, 32, k == VIN_SINT};
                t[1] = scalar[1];
                memcpy(out + at, scalar, wc * sizeof *out);
                at += wc;
            }
            if (!t[n]) {
                uint32_t vec[] = {4u << 16 | SpvOpTypeVector, (*next)++, t[1], n};
                t[n] = vec[1];
                memcpy(out + at, vec, sizeof vec);
                at += 4;
            }
            if (!ptr[n]) {
                uint32_t def[] = {4u << 16 | SpvOpTypePointer, (*next)++, SpvStorageClassInput, t[n]};
                ptr[n] = def[1];
                memcpy(out + at, def, sizeof def);
                at += 4;
            }
        }
    }
    for (unsigned i = 0; i < 32; i++) {
        const struct vin_id *v = &ids[vars[i]];
        if (!v->target) continue;
        uint32_t decl[] = {4u << 16 | SpvOpVariable, types->pointer[v->target][v->lanes], vars[i], SpvStorageClassInput};
        memcpy(out + at, decl, sizeof decl); at += 4;
    }
    return at;
}

// DshVk uses 32-bit scalar integer indices and switch selectors. This
// also proves the width of literals in the (case, label) operand pairs.
static int vin_int32(const struct vin_id *ids, uint32_t bound, uint32_t id) {
    const uint32_t *p = id < bound ? ids[id].def : NULL;
    return p && s2a_spv_result_word(*p & 65535) == 2 &&
           ids[p[1]].lanes == 1 && ids[p[1]].kind >= VIN_UINT;
}

// Transactional: leave the original module for lp_vs_input_types_ok on
// unsupported shapes, ambiguous aliases, malformed instructions or OOM.
static void lp_adapt_vertex_inputs(uint8_t **bytes, size_t *len, uint64_t attr_types) {
    const uint32_t *w = (const uint32_t *)*bytes;
    size_t n = *len / 4;
    if (attr_types == UINT64_MAX || (*len & 3) || n < 5 || n > VIN_MAX_WORDS ||
        w[0] != SpvMagicNumber || (w[1] & 0xffff00ffu) != 0x00010000u || w[1] > 0x00010600u ||
        !w[3] || w[3] > VIN_MAX_BOUND || w[4]) return;
    uint32_t bound = w[3], entry = 0, vars[32] = {0};
    struct vin_id *ids = calloc(bound, sizeof *ids);
    if (!ids) return;
    struct vin_types types = {0};
    size_t functions = 0, loads = 0;
    int shader = 0, memory = 0, changed = 0, in_function = 0, main_found = 0;

    for (size_t i = 5; i < n;) {
        const uint32_t *p = w + i;
        unsigned wc = *p >> 16, op = *p & 65535;
        if (!wc || wc > n - i) goto done;
        if (functions && op >= SpvOpTypeVoid && op <= SpvOpTypeForwardPointer) goto done;
        unsigned result = s2a_spv_result_word(op);
        if (result) {
            if (wc <= result || !p[result] || p[result] >= bound || ids[p[result]].def ||
                (result == 2 && (!p[1] || p[1] >= bound || !ids[p[1]].def))) goto done;
            ids[p[result]].def = p;
        } else if (!strcmp(SpvOpToString((SpvOp)op), "Unknown")) goto done;
        switch (op) {
        case SpvOpCapability:
            if (wc != 2) goto done;
            if (p[1] == SpvCapabilityShader) shader = 1;
            break;
        case SpvOpExtension: case SpvOpExtInstImport: case SpvOpName: case SpvOpMemberName: {
            unsigned start = op == SpvOpExtension ? 1 : op == SpvOpMemberName ? 3 : 2;
            if (wc <= start || (start > 1 && (!p[1] || p[1] >= bound))) goto done;
            const uint8_t *zero = memchr(p + start, 0, (wc - start) * sizeof *p);
            const uint8_t *end = (const uint8_t *)(p + wc);
            if (!zero || zero < end - 4) goto done;
            while (++zero < end) if (*zero) goto done;
            break;
        }
        case SpvOpExecutionMode:
            if (wc < 3 || !entry || p[1] != entry) goto done;
            break;
        case SpvOpMemoryModel:
            if (wc != 3 || memory || p[2] != SpvMemoryModelGLSL450 ||
                (p[1] != SpvAddressingModelLogical && p[1] != SpvAddressingModelPhysicalStorageBuffer64)) goto done;
            memory = 1;
            break;
        case SpvOpEntryPoint:
            if (wc < 5 || entry || p[1] != SpvExecutionModelVertex || !p[2] || p[2] >= bound ||
                memcmp(p + 3, "main\0\0\0", 8)) goto done;
            entry = p[2];
            for (unsigned j = 5; j < wc; j++) {
                if (!p[j] || p[j] >= bound || ids[p[j]].in_main) goto done;
                ids[p[j]].in_main = 1;
            }
            break;
        case SpvOpDecorationGroup: case SpvOpGroupDecorate: case SpvOpGroupMemberDecorate:
            goto done;
        case SpvOpDecorate:
            if (wc < 3 || !p[1] || p[1] >= bound || ids[p[1]].def) goto done;
            if (p[2] == SpvDecorationLocation) {
                if (wc != 4 || ids[p[1]].location) goto done;
                ids[p[1]].location = p[3] < 32 ? p[3] + 1 : 33;
            }
            break;
        case SpvOpTypeInt: case SpvOpTypeFloat: {
            int integer = op == SpvOpTypeInt;
            if (wc != (integer ? 4u : 3u) || (integer && p[3] > 1)) goto done;
            if (p[2] != 32) break;
            unsigned k = integer ? (p[3] ? VIN_SINT : VIN_UINT) : VIN_FLOAT;
            if (types.value[k][1]) goto done;
            ids[p[1]].kind = k; ids[p[1]].lanes = 1;
            types.value[k][1] = p[1];
            break;
        }
        case SpvOpTypeVector: {
            if (wc != 4 || !p[2] || p[2] >= bound || p[3] < 2 || p[3] > 4) goto done;
            unsigned k = ids[p[2]].kind;
            if (!k) break;
            if (ids[p[2]].lanes != 1 || types.value[k][p[3]]) goto done;
            ids[p[1]].kind = k; ids[p[1]].lanes = p[3];
            types.value[k][p[3]] = p[1];
            break;
        }
        case SpvOpTypePointer:
            if (wc != 4 || !p[3] || p[3] >= bound) goto done;
            if (p[2] == SpvStorageClassInput) {
                const struct vin_id *t = &ids[p[3]];
                ids[p[1]].pointee = p[3];
                if (t->kind) types.pointer[t->kind][t->lanes] = p[1];
            }
            break;
        case SpvOpVariable: {
            if (wc < 4) goto done;
            if (p[3] != SpvStorageClassInput) break;
            struct vin_id *v = &ids[p[2]];
            if (!v->location) break; // built-ins
            const struct vin_id *t = &ids[ids[p[1]].pointee];
            if (wc != 4 || functions || !v->in_main || !t->kind || v->location > 32) goto done;
            unsigned loc = v->location - 1, k = ((attr_types >> (2 * loc)) & 3) + 1;
            if (vars[loc]) goto done;
            vars[loc] = p[2];
            if (k != VIN_KINDS && k != t->kind) {
                v->target = k; v->lanes = t->lanes;
                types.needed[k][v->lanes] = 1;
                changed = 1;
            }
            break;
        }
        case SpvOpFunction:
            if (!changed || in_function || wc != 5) goto done;
            if (!functions) functions = i;
            in_function = 1;
            if (p[2] == entry) main_found = 1;
            break;
        case SpvOpFunctionEnd:
            if (wc != 1 || !in_function) goto done;
            in_function = 0;
            break;
        case SpvOpSwitch:
            if (!in_function || wc < 3 || !(wc & 1u) || !vin_int32(ids, bound, p[1])) goto done;
            break;
        case SpvOpAccessChain: case SpvOpInBoundsAccessChain: {
            if (!in_function || wc < 4 || !p[3] || p[3] >= bound) goto done;
            const struct vin_id *v = &ids[p[3]];
            if (!v->target) break;
            if (v->lanes == 1 || ids[p[2]].location || wc != 5 || !vin_int32(ids, bound, p[4])) goto done;
            const uint32_t *index = ids[p[4]].def;
            if ((*index & 65535) == SpvOpConstant && ((*index >> 16) != 4 || index[3] >= v->lanes)) goto done;
            const struct vin_id *vec = &ids[ids[v->def[1]].pointee];
            if (ids[p[1]].pointee != types.value[vec->kind][1]) goto done;
            ids[p[2]].target = v->target; ids[p[2]].lanes = 1;
            types.needed[v->target][1] = 1;
            break;
        }
        case SpvOpLoad:
            if (!in_function || wc < 4 || !p[3] || p[3] >= bound) goto done;
            break;
        default: break;
        }
        i += wc;
    }
    if (!shader || !memory || !entry || !main_found || in_function || !changed) goto done;

    // Audit *all* occurrences after collecting component pointers, including
    // forward uses. No call, copy, phi, store, pointer cast or other alias.
    for (size_t i = 5; i < n; i += w[i] >> 16) {
        const uint32_t *p = w + i;
        unsigned wc = *p >> 16, op = *p & 65535;
        for (unsigned j = 1; j < wc; j++) {
            if (p[j] >= bound || !ids[p[j]].target || vin_literal(p, op, j)) continue;
            const struct vin_id *v = &ids[p[j]];
            if ((p == v->def && j == 2) || (op == SpvOpName && j == 1)) continue;
            if (v->location) {
                if (op == SpvOpEntryPoint && j >= 5) continue;
                if (op == SpvOpDecorate && j == 1 && p[2] == SpvDecorationLocation) continue;
                if ((op == SpvOpAccessChain || op == SpvOpInBoundsAccessChain) && j == 3 &&
                    ids[p[2]].target && p > v->def) continue;
            }
            if (op != SpvOpLoad || wc != 4 || j != 3 || p <= v->def ||
                p[1] != ids[v->def[1]].pointee) goto done;
            loads++;
        }
    }

    // At most three classes x four shapes x (value + pointer), four words
    // each. Moving variables is size neutral. Each changed load adds one cast.
    uint32_t *out = malloc((n + 3 * 4 * 2 * 4 + 4 * loads) * sizeof *out);
    if (!out) goto done;
    memcpy(out, w, 5 * sizeof *out);
    uint32_t next = bound;
    size_t at = 5;
    for (size_t i = 5; i < n; i += w[i] >> 16) {
        const uint32_t *p = w + i;
        unsigned wc = *p >> 16, op = *p & 65535;
        if (i == functions) at += vin_declarations(out + at, &next, &types, ids, vars);
        if (op == SpvOpVariable && ids[p[2]].target) continue;
        memcpy(out + at, p, wc * sizeof *out);
        if ((op == SpvOpAccessChain || op == SpvOpInBoundsAccessChain) && ids[p[2]].target)
            out[at + 1] = types.pointer[ids[p[2]].target][1];
        if (op == SpvOpLoad && ids[p[3]].target) {
            const struct vin_id *v = &ids[p[3]];
            out[at + 1] = types.value[v->target][v->lanes];
            out[at + 2] = next;
            uint32_t cast[] = {4u << 16 | SpvOpBitcast, p[1], p[2], next++};
            memcpy(out + at + wc, cast, sizeof cast);
            at += 4;
        }
        at += wc;
    }
    out[3] = next;
    free(*bytes);
    *bytes = (uint8_t *)out;
    *len = at * sizeof *out;
done:
    free(ids);
}
