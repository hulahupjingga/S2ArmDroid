// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// Ryujinx DeclareLocals emits a Function slot for each AST local. Forward only
// direct, ordinary loads with a known reaching store. No new IDs, phis or CFG
// edits. Unknown operand layouts veto the affected slots, including via loads.
#ifndef NVN_VK_SPIRV_MEM2REG_H
#define NVN_VK_SPIRV_MEM2REG_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "../../../graphics/third_party/spirv_cross/spirv.h"

typedef struct {
    uint32_t type, aux;   // aux by definition: pointee, integer width, GLSL import flag or block number
    uint32_t var, load;   // one-based slot index for variable / load result respectively
    uint32_t replace;
    int volatile_member;
} m2r_id;

typedef struct {
    uint32_t entry, type, stores, block, first, value;
    int reject;
} m2r_slot;

typedef struct {
    uint32_t entry, term, pred, succ, rank, idom, in, out;
} m2r_block;

typedef struct {
    uint32_t from, to, pred, succ;
} m2r_edge;

// Core instructions with Result Type, Result ID. Keep reserved opcode gaps
// out of the ranges. An unknown producer cannot establish a store's type.
static int m2r_typed(uint32_t op) {
    return op == SpvOpUndef || op == SpvOpExtInst ||
           (op >= SpvOpConstantTrue && op <= SpvOpConstantNull) ||
           (op >= SpvOpSpecConstantTrue && op <= SpvOpSpecConstantOp) ||
           op == SpvOpFunction || op == SpvOpFunctionParameter || op == SpvOpFunctionCall ||
           (op >= SpvOpVariable && op <= SpvOpLoad) ||
           (op >= SpvOpAccessChain && op <= SpvOpInBoundsPtrAccessChain) ||
           (op >= SpvOpVectorExtractDynamic && op <= SpvOpTranspose) ||
           (op >= SpvOpSampledImage && op <= SpvOpImageRead) ||
           (op >= SpvOpImage && op <= SpvOpImageQuerySamples) ||
           (op >= SpvOpConvertFToU && op <= SpvOpBitcast) ||
           (op >= SpvOpSNegate && op <= SpvOpSMulExtended) ||
           (op >= SpvOpAny && op <= SpvOpFUnordGreaterThanEqual) ||
           (op >= SpvOpShiftRightLogical && op <= SpvOpBitCount) ||
           (op >= SpvOpDPdx && op <= SpvOpFwidthCoarse) ||
           op == SpvOpAtomicLoad ||
           (op >= SpvOpAtomicExchange && op <= SpvOpAtomicXor) || op == SpvOpPhi ||
           (op >= SpvOpGroupAll && op <= SpvOpGroupSMax) ||
           (op >= SpvOpImageSparseSampleImplicitLod && op <= SpvOpImageSparseTexelsResident) ||
           op == SpvOpAtomicFlagTestAndSet || op == SpvOpImageSparseRead ||
           op == SpvOpSizeOf ||
           (op >= SpvOpGroupNonUniformElect && op <= SpvOpGroupNonUniformQuadSwap) ||
           (op >= SpvOpCopyLogical && op <= SpvOpPtrDiff) ||
           op == SpvOpAtomicFAddEXT || op == SpvOpAtomicFMinEXT || op == SpvOpAtomicFMaxEXT;
}

static uint32_t m2r_switch_step(const m2r_id *ids, uint32_t bound, const uint32_t *p, uint32_t n) {
    if (n < 3 || p[1] >= bound) return 0;
    uint32_t width = ids[ids[p[1]].type].aux;
    if (!width || width > 64) return 0;
    uint32_t step = width > 32 ? 3 : 2;
    return (n - 3) % step ? 0 : step;
}

// One byte per word. The escape audit and emission consume the very same
// classification. Definitions and literal words stay zero.
enum { M2R_REF = 1, M2R_KEEP = 2 };

static int m2r_memory(const uint32_t *p, uint32_t n, uint8_t *r, uint32_t at, unsigned masks) {
    for (unsigned i = 0; i < masks && at < n; i++) {
        uint32_t mask = p[at++];
        if (mask & ~0x3003fu) return 0;
        if (mask & SpvMemoryAccessAlignedMask) at++;  // literal alignment
        // MakePointerAvailable/Visible, AliasScopeINTEL and NoAliasINTEL take IDs.
        for (uint32_t refs = mask & 0x30018u; refs; refs &= refs - 1) {
            if (at >= n) return 0;
            r[at++] = M2R_REF;
        }
    }
    return at == n;
}

// Local values are not legal in declarations or annotations. Pin any direct
// references in those sections, including group targets and ID decorations.
static void m2r_operands(const m2r_id *ids, uint32_t bound, const uint32_t *p, uint8_t *r) {
    uint32_t n = p[0] >> 16, op = p[0] & 65535, first = 3, end = n, skip = n;
    switch (op) {
    case SpvOpNop: case SpvOpSourceContinued: case SpvOpSourceExtension: case SpvOpName:
    case SpvOpString: case SpvOpExtension: case SpvOpExtInstImport: case SpvOpMemoryModel:
    case SpvOpCapability: case SpvOpModuleProcessed: case SpvOpNoLine:
    case SpvOpTypeVoid: case SpvOpTypeBool: case SpvOpTypeInt: case SpvOpTypeFloat:
    case SpvOpTypeSampler: case SpvOpTypeOpaque: case SpvOpDecorationGroup:
    case SpvOpConstant: case SpvOpSpecConstant: case SpvOpConstantSampler:
    case SpvOpLabel: case SpvOpFunctionEnd: case SpvOpReturn: case SpvOpKill:
    case SpvOpUnreachable: case SpvOpTerminateInvocation: case SpvOpEmitVertex: case SpvOpEndPrimitive:
        return;
    case SpvOpSource:
        if (n > 3) r[3] = M2R_KEEP;
        return;
    case SpvOpEntryPoint: {
        if (n < 4) goto unknown;
        r[2] = M2R_KEEP;
        const char *s = (const char *)(p + 3);
        const char *z = (const char *)memchr(s, 0, (n - 3) * 4);
        if (!z) goto unknown;
        first = 4 + (uint32_t)(z - s) / 4;
        memset(r + first, M2R_KEEP, n - first);
        return;
    }
    case SpvOpLine: case SpvOpMemberName: case SpvOpExecutionMode:
    case SpvOpTypeForwardPointer: case SpvOpDecorateString: case SpvOpMemberDecorateString:
        if (n > 1) r[1] = M2R_KEEP;
        return;
    case SpvOpDecorate: case SpvOpMemberDecorate: case SpvOpDecorateId: case SpvOpExecutionModeId: {
        uint32_t k = op == SpvOpMemberDecorate ? 3 : 2;
        if (n <= k) goto unknown;
        r[1] = M2R_KEEP;
        // Core literal parameters (e.g. Location, Binding, Offset) are not IDs.
        if (op == SpvOpDecorateId || op == SpvOpExecutionModeId ||
            p[k] == SpvDecorationUniformId || p[k] == SpvDecorationAlignmentId ||
            p[k] == SpvDecorationMaxByteOffsetId || p[k] >= 5000)
            memset(r + k + 1, M2R_KEEP, n - k - 1);
        return;
    }
    case SpvOpGroupMemberDecorate:
        if (n > 1) r[1] = M2R_KEEP;
        for (uint32_t i = 2; i < n; i += 2) r[i] = M2R_KEEP;
        return;
    case SpvOpGroupDecorate:
        memset(r + 1, M2R_KEEP, n - 1);
        return;
    case SpvOpTypeVector: case SpvOpTypeMatrix: case SpvOpTypeImage:
        if (n > 2) r[2] = M2R_KEEP;
        return;
    case SpvOpTypeSampledImage: case SpvOpTypeArray: case SpvOpTypeRuntimeArray:
    case SpvOpTypeStruct: case SpvOpTypeFunction:
        first = 2;
        break;
    case SpvOpTypePointer: break;
    case SpvOpSpecConstantOp:
        if (n < 4) goto unknown;
        first = 4;
        if (p[3] == SpvOpCompositeExtract) end = 5;
        else if (p[3] == SpvOpCompositeInsert || p[3] == SpvOpVectorShuffle) end = 6;
        else if (!m2r_typed(p[3])) goto unknown;
        break;
    case SpvOpFunction: case SpvOpVariable:
        first = 4;
        break;
    case SpvOpExtInst:
        // Only GLSL.std.450 has a known all-ID argument list here. Other
        // sets (especially debug info) can interleave IDs with literals.
        if (n < 5 || p[3] >= bound || !ids[p[3]].aux || !p[4] || p[4] > 81) goto unknown;
        r[3] = M2R_KEEP;
        first = 5;
        break;
    case SpvOpLoad: case SpvOpStore: case SpvOpCopyMemory: case SpvOpCopyMemorySized:
        first = op == SpvOpLoad ? 3 : 1;
        end = op == SpvOpStore || op == SpvOpCopyMemory ? 3 : 4;
        if (!m2r_memory(p, n, r, end, op >= SpvOpCopyMemory ? 2 : 1)) goto unknown;
        break;
    case SpvOpArrayLength: case SpvOpCompositeExtract: case SpvOpGenericCastToPtrExplicit:
        end = 4;
        break;
    case SpvOpVectorShuffle: case SpvOpCompositeInsert:
        end = 5;
        break;
    case SpvOpImageSampleImplicitLod: case SpvOpImageSampleExplicitLod:
    case SpvOpImageSampleProjImplicitLod: case SpvOpImageSampleProjExplicitLod:
    case SpvOpImageFetch: case SpvOpImageRead:
    case SpvOpImageSparseSampleImplicitLod: case SpvOpImageSparseSampleExplicitLod:
    case SpvOpImageSparseSampleProjImplicitLod: case SpvOpImageSparseSampleProjExplicitLod:
    case SpvOpImageSparseFetch: case SpvOpImageSparseRead:
        skip = 5;  // Image Operands mask; all trailing arguments are IDs.
        break;
    case SpvOpImageSampleDrefImplicitLod: case SpvOpImageSampleDrefExplicitLod:
    case SpvOpImageSampleProjDrefImplicitLod: case SpvOpImageSampleProjDrefExplicitLod:
    case SpvOpImageGather: case SpvOpImageDrefGather:
    case SpvOpImageSparseSampleDrefImplicitLod: case SpvOpImageSparseSampleDrefExplicitLod:
    case SpvOpImageSparseSampleProjDrefImplicitLod: case SpvOpImageSparseSampleProjDrefExplicitLod:
    case SpvOpImageSparseGather: case SpvOpImageSparseDrefGather:
        skip = 6;
        break;
    case SpvOpImageWrite: first = 1; skip = 4; break;
    case SpvOpLoopMerge: first = 1; end = 3; break;
    case SpvOpSelectionMerge: case SpvOpLifetimeStart: case SpvOpLifetimeStop:
        first = 1; end = 2; break;
    case SpvOpBranchConditional: first = 1; end = 4; break;
    case SpvOpSwitch: {
        uint32_t step = m2r_switch_step(ids, bound, p, n);
        if (!step) goto unknown;
        r[1] = r[2] = M2R_REF;
        for (uint32_t i = 2 + step; i < n; i += step) r[i] = M2R_REF;
        return;
    }
    case SpvOpBranch: case SpvOpReturnValue: case SpvOpControlBarrier: case SpvOpMemoryBarrier:
    case SpvOpAtomicStore: case SpvOpAtomicFlagClear: case SpvOpEmitStreamVertex: case SpvOpEndStreamPrimitive:
        first = 1;
        break;
    default:
        if (!m2r_typed(op)) goto unknown;
        if ((op >= SpvOpGroupIAdd && op <= SpvOpGroupSMax) ||
            op == SpvOpGroupNonUniformBallotBitCount ||
            (op >= SpvOpGroupNonUniformIAdd && op <= SpvOpGroupNonUniformLogicalXor))
            skip = 4;  // Group Operation
        break;
    }
    if (end > n) goto unknown;
    for (uint32_t i = first; i < end; i++) if (i != skip) r[i] = M2R_REF;
    return;
unknown:
    memset(r + 1, M2R_KEEP, n - 1);
}

// Build one function's CFG. Block 0 is the null link. No recursive walks:
// generated shaders may contain thousands of nested blocks.
static int m2r_cfg(const uint32_t *w, const m2r_id *ids, m2r_block *b, m2r_edge *e,
                   uint32_t entry, uint32_t limit, uint32_t *order, uint32_t *stack) {
    uint32_t ne = 0;
    for (uint32_t i = entry; i < limit; i++) {
        const uint32_t *p = w + b[i].term;
        uint32_t n = p[0] >> 16, first = 1, step = 1;
        switch (p[0] & 65535) {
        case SpvOpReturn: case SpvOpReturnValue: case SpvOpKill:
        case SpvOpTerminateInvocation: case SpvOpUnreachable:
            continue;
        case SpvOpBranch:
            if (n != 2) return 0;
            break;
        case SpvOpBranchConditional:
            if (n != 4 && n != 6) return 0;
            first = 2; n = 4;
            break;
        case SpvOpSwitch:
            step = m2r_switch_step(ids, w[3], p, n);
            if (!step) return 0;
            first = 2;
            break;
        default:
            return 0;   // No reachability proof for an unfamiliar terminator.
        }
        for (uint32_t j = first; j < n; j += step) {
            if (p[j] >= w[3]) return 0;
            uint32_t to = ids[p[j]].aux;
            if (to < entry || to >= limit) return 0;
            e[++ne] = (m2r_edge){i, to, b[to].pred, b[i].succ};
            b[to].pred = b[i].succ = ne;
        }
    }

    // Iterative DFS, consuming the successor lists. rank 0 = unreachable.
    uint32_t top = 0, count = 0;
    b[entry].rank = 1;
    stack[top++] = entry;
    while (top) {
        uint32_t x = stack[top - 1], k = b[x].succ;
        if (!k) {
            order[count++] = x;
            top--;
        } else {
            b[x].succ = e[k].succ;
            uint32_t y = e[k].to;
            if (!b[y].rank) {
                b[y].rank = 1;
                stack[top++] = y;
            }
        }
    }
    for (uint32_t i = 0; i < count; i++) b[order[i]].rank = count - i;

    // Cooper-Harvey-Kennedy in reverse postorder. CHK itself has a superlinear
    // worst case. Charge every scan and ancestor hop to a linear budget. On
    // exhaustion leave all intervals empty (only same-block forwarding).
    uint64_t budget = 64ull * (count + (uint64_t)ne);
    b[entry].idom = entry;
    int changed;
    do {
        changed = 0;
        for (uint32_t j = count - 1; j > 0; j--) {
            uint32_t x = order[j - 1], d = 0;
            for (uint32_t k = b[x].pred; k; k = e[k].pred) {
                if (!budget--) return 1;
                uint32_t y = e[k].from;
                if (!b[y].idom) continue;
                if (!d) d = y;
                while (d != y) {
                    if (!budget--) return 1;
                    if (b[d].rank > b[y].rank) d = b[d].idom;
                    else y = b[y].idom;
                }
            }
            if (d != b[x].idom) {
                b[x].idom = d;
                changed = 1;
            }
        }
    } while (changed);

    // Reuse consumed links as first child / next sibling. A subtree is a
    // contiguous preorder interval, so every dominance query is O(1).
    for (uint32_t j = 0; j + 1 < count; j++) {
        uint32_t x = order[j], d = b[x].idom;
        b[x].pred = b[d].succ;
        b[d].succ = x;
    }
    uint32_t clock = 1;
    b[entry].in = clock++;
    stack[top++] = entry;
    while (top) {
        uint32_t x = stack[top - 1], y = b[x].succ;
        if (y) {
            b[x].succ = b[y].pred;
            b[y].in = clock++;
            stack[top++] = y;
        } else {
            b[x].out = clock;
            top--;
        }
    }
    return 1;
}

// Declare IDs before inspecting references: names, decorations and phi inputs
// can precede a definition. Remember the last store even if its block occurs
// later in the binary than a dominated use.
static int m2r_index(const uint32_t *w, uint32_t nw, m2r_id *ids, m2r_slot *slots, m2r_block *b) {
    uint32_t bound = w[3], entry = 0, block = 0, slot = 0;
    int function = 0;
    for (uint32_t i = 5; i < nw; i += w[i] >> 16) {
        const uint32_t *p = w + i;
        uint32_t op = p[0] & 65535, n = p[0] >> 16;
        if (m2r_typed(op)) {
            if (n < 3 || !p[1] || p[1] >= bound || !p[2] || p[2] >= bound) return 0;
            ids[p[2]].type = p[1];
        }
        switch (op) {
        // An ordinary whole-object load/store can still access a Volatile
        // member. Annotations precede types, and by-value members precede
        // their container. Conservatively pin grouped member annotations.
        case SpvOpMemberDecorate:
            if (n < 4 || p[1] >= bound) return 0;
            if (p[3] == SpvDecorationVolatile) ids[p[1]].volatile_member = 1;
            break;
        case SpvOpGroupMemberDecorate:
            for (uint32_t j = 2; j < n; j += 2) {
                if (p[j] >= bound) return 0;
                ids[p[j]].volatile_member = 1;
            }
            break;
        case SpvOpTypeStruct: case SpvOpTypeArray: case SpvOpTypeRuntimeArray:
            if (n < 2 || !p[1] || p[1] >= bound) return 0;
            for (uint32_t j = 2; j < n; j++) {
                if (p[j] >= bound) return 0;
                ids[p[1]].volatile_member |= ids[p[j]].volatile_member;
                if (op != SpvOpTypeStruct) break;  // only the element type
            }
            break;
        case SpvOpTypeInt:
            if (n != 4 || p[1] >= bound) return 0;
            ids[p[1]].aux = p[2];
            break;
        case SpvOpTypePointer:
            if (n != 4 || p[1] >= bound || p[3] >= bound) return 0;
            if (p[2] == SpvStorageClassFunction) ids[p[1]].aux = p[3];
            break;
        case SpvOpExtInstImport:
            if (n < 3 || p[1] >= bound) return 0;
            ids[p[1]].aux = n == 6 && !memcmp(p + 2, "GLSL.std.450", sizeof("GLSL.std.450"));
            break;
        case SpvOpFunction:
            if (function) return 0;
            function = 1;
            break;
        case SpvOpFunctionEnd:
            if (!function || (entry && !b[block].term)) return 0;
            function = 0;
            entry = 0;
            break;
        case SpvOpLabel:
            if (!function || n != 2 || !p[1] || p[1] >= bound || (entry && !b[block].term)) return 0;
            ids[p[1]].aux = ++block;
            if (!entry) entry = block;
            b[block].entry = entry;
            break;
        case SpvOpVariable:
            if (n < 4) return 0;
            if (p[3] == SpvStorageClassFunction) {
                if (!entry || entry != block) return 0;
                uint32_t type = ids[p[1]].aux;
                ids[p[2]].var = ++slot;
                slots[slot].entry = entry;
                slots[slot].type = type;
                slots[slot].reject = n != 4 || !type || type >= bound || ids[type].volatile_member;
            }
            break;
        case SpvOpLoad:
            if (n < 4 || p[3] >= bound || !entry) return 0;
            ids[p[2]].load = ids[p[3]].var;
            break;
        case SpvOpStore: {
            if (n < 3 || p[1] >= bound || !p[2] || p[2] >= bound || !entry) return 0;
            if (!ids[p[1]].var) break;
            m2r_slot *v = &slots[ids[p[1]].var];
            if (++v->stores == 1) { v->block = block; v->first = i; }
            else if (v->block != block) v->reject = 1;
            v->value = p[2];
            break;
        }
        case SpvOpName:
            if (n < 3 || p[1] >= bound) return 0;
            break;
        }
        if (entry && op != SpvOpLabel && op != SpvOpLine && op != SpvOpNoLine)
            b[block].term = i;
    }
    return !function;
}

// In a single block only a preceding store reaches a load. Across blocks
// require exactly one store and strict dominance. In both cases its operand
// dominates the store, hence the load and all its uses (also phi edges).
static void m2r_audit(const uint32_t *w, uint32_t nw, m2r_id *ids, m2r_slot *slots,
                      const m2r_block *b, uint8_t *roles) {
    uint32_t block = 0;
    for (uint32_t i = 5; i < nw; i += w[i] >> 16) {
        const uint32_t *p = w + i;
        uint32_t n = p[0] >> 16, op = p[0] & 65535;
        if (op == SpvOpLabel) block++;
        uint8_t *r = roles + i;
        m2r_operands(ids, w[3], p, r);
        uint32_t ptr = op == SpvOpLoad ? 3 : op == SpvOpStore ? 1 : 0;
        for (uint32_t j = 1; j < n; j++) {
            if (!r[j] || p[j] >= w[3]) continue;
            const m2r_id *id = &ids[p[j]];
            if (id->var && (j != ptr || r[j] == M2R_KEEP)) slots[id->var].reject = 1;
            if (id->load && r[j] == M2R_KEEP) slots[id->load].reject = 1;
        }
        if (!ptr || !ids[p[ptr]].var) continue;
        m2r_slot *v = &slots[ids[p[ptr]].var];
        uint32_t access = op == SpvOpLoad ? 4 : 3;
        // Only None, Aligned and Nontemporal. In particular never elide
        // Volatile, availability/visibility or unknown memory effects.
        if (!b[block].rank || b[block].entry != v->entry ||
            (n > access && (p[access] & ~(SpvMemoryAccessAlignedMask | SpvMemoryAccessNontemporalMask))))
            v->reject = 1;
        if (op == SpvOpStore) {
            if (ids[p[2]].type != v->type) v->reject = 1;
            v->value = p[2];
        } else {
            const m2r_block *def = &b[v->block];
            if (p[1] != v->type || !v->stores) v->reject = 1;
            if (block == v->block) {
                if (i < v->first) v->reject = 1;
            } else if (v->stores != 1 || !def->in || b[block].in < def->in || b[block].in >= def->out) {
                v->reject = 1;
            }
            ids[p[2]].replace = v->value;
        }
    }
}

// All exclusions must be final before following a replacement: a load of
// a rejected slot remains a valid endpoint. Compress each path to its root;
// each nontrivial link is traversed at most twice. Abort on a corrupt cycle.
static int m2r_resolve(m2r_id *ids, uint32_t bound, const m2r_slot *slots) {
    for (uint32_t i = 1; i < bound; i++)
        if (slots[ids[i].load].reject) ids[i].replace = 0;
    for (uint32_t i = 1; i < bound; i++) {
        if (!ids[i].replace) continue;
        uint32_t root = i, hops = 0;
        while (ids[root].replace) {
            if (++hops >= bound) return 0;
            root = ids[root].replace;
        }
        for (uint32_t x = i; x != root;) {
            uint32_t next = ids[x].replace;
            ids[x].replace = root;
            x = next;
        }
    }
    return 1;
}

static size_t m2r_emit(const uint32_t *w, uint32_t nw, const m2r_id *ids, const m2r_slot *slots,
                       const uint8_t *roles, uint32_t *out) {
    size_t used = 5;
    memcpy(out, w, 5 * sizeof(*w));
    for (uint32_t i = 5; i < nw; i += w[i] >> 16) {
        const uint32_t *p = w + i;
        uint32_t n = p[0] >> 16, op = p[0] & 65535;
        if (op == SpvOpLoad && ids[p[2]].replace) continue;
        if (op == SpvOpName && ids[p[1]].replace) continue;
        if (op == SpvOpVariable || op == SpvOpStore || op == SpvOpName) {
            uint32_t var = ids[p[op == SpvOpVariable ? 2 : 1]].var;
            if (var && !slots[var].reject) continue;
        }
        for (uint32_t j = 0; j < n; j++) {
            uint32_t x = p[j];
            out[used++] = roles[i + j] == M2R_REF && x < w[3] && ids[x].replace ? ids[x].replace : x;
        }
    }
    return used;
}

// Input and output lengths in 32-bit words. Positive = removed slots (caller
// owns *out), 0 = unchanged, -1 = allocation failure. Never modify the input.
static inline int nvn_vk_spirv_mem2reg(const uint32_t *w, size_t nw, uint32_t **out, size_t *out_nw) {
    *out = NULL;
    *out_nw = 0;
    if (!w || nw < 5 || nw > UINT32_MAX || nw > SIZE_MAX / sizeof(*w) ||
        w[0] != SpvMagicNumber || w[1] < 0x10000 || w[1] > 0x10600 || (w[1] & 255) ||
        !w[3] || w[3] > 0x3fffff || w[4]) return 0;

    uint32_t vars = 0, blocks = 0, edges = 0, bound = w[3];
    for (size_t i = 5; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 65535;
        if (!n || n > nw - i) return 0;
        if (op == SpvOpVariable && n >= 4 && w[i + 3] == SpvStorageClassFunction) vars++;
        if (op == SpvOpLabel) blocks++;
        if (op == SpvOpBranch || op == SpvOpBranchConditional || op == SpvOpSwitch) edges += n - 1;
        i += n;
    }
    if (vars < 16 || !blocks || blocks >= bound || vars >= bound) return 0;
    // Bound the ID table and its scans by input size even for sparse or
    // corrupt headers. A skipped module stays byte-for-byte unchanged.
    if (bound > 16ull * nw + 65536u) return 0;

    int result = -1;
    m2r_id *ids = calloc(bound, sizeof(*ids));
    m2r_slot *slots = calloc(vars + 1, sizeof(*slots));
    m2r_block *b = calloc(blocks + 1, sizeof(*b));
    m2r_edge *e = calloc(edges + 1, sizeof(*e));
    uint32_t *scratch = calloc(blocks, 2 * sizeof(*scratch));
    uint8_t *roles = calloc(nw, 1);
    if (!ids || !slots || !b || !e || !scratch || !roles) goto done;

    result = 0;
    if (!m2r_index(w, (uint32_t)nw, ids, slots, b)) goto done;
    for (uint32_t entry = 1; entry <= blocks;) {
        uint32_t limit = entry + 1;
        while (limit <= blocks && b[limit].entry == entry) limit++;
        if (!m2r_cfg(w, ids, b, e, entry, limit, scratch, scratch + blocks)) goto done;
        entry = limit;
    }
    m2r_audit(w, (uint32_t)nw, ids, slots, b, roles);
    if (!m2r_resolve(ids, bound, slots)) goto done;
    for (uint32_t j = 1; j <= vars; j++) result += !slots[j].reject;
    if (result) {
        *out = malloc(nw * sizeof(*w));
        if (!*out) result = -1;
        else *out_nw = m2r_emit(w, (uint32_t)nw, ids, slots, roles, *out);
    }
done:
    free(roles);
    free(scratch);
    free(e);
    free(b);
    free(slots);
    free(ids);
    return result;
}

#endif
