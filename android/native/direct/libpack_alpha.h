// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// LibPack FS only. Inject EmitterContext.S2AAlphaTestRuntime at normal exits.
// Consume the final Output value, so whole-vector and component stores agree.
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "../../../graphics/third_party/spirv_cross/spirv.h"

struct alpha_id {
    const uint32_t *def, *end;
    uint32_t binding;
    uint8_t set0, bound, block, offset0, loc0, builtin, interface, split, component, writes, seen;
};

struct alpha_module {
    uint32_t entry, out, support, boolean, uint, uvec, fp, vector, member, ptr;
    uint32_t constants[9], next;
    size_t types, functions, returns;
    struct alpha_id *ids;
};

enum { LP_ALPHA_OOM = -1, LP_ALPHA_REJECT_STRUCTURAL = 0 };

static unsigned alpha_op_of(const uint32_t *p) { return p ? *p & 65535u : 0; }

// Walk just those paths from entry which have not yet stored alpha. A path
// ending in Kill is harmless. A mix of defined and undefined returns is not.
static int alpha_all_written(struct alpha_id *ids, uint32_t bound, uint32_t first) {
    uint32_t *todo = malloc(bound * sizeof *todo);
    if (!todo) return LP_ALPHA_OOM;
    size_t n = 0;
    todo[n++] = first;
    ids[first].seen = 1;
    int ok = 1;
    while (n && ok) {
        const struct alpha_id *b = &ids[todo[--n]];
        if (b->writes) continue;
        const uint32_t *p = b->end;
        const unsigned op = alpha_op_of(p);
        if (op == SpvOpKill || op == SpvOpUnreachable) continue;
        if (op != SpvOpBranch && op != SpvOpBranchConditional) { ok = 0; break; }
        for (unsigned i = op == SpvOpBranch ? 1 : 2; i <= (op == SpvOpBranch ? 1u : 3u); i++) {
            if (!p[i] || p[i] >= bound || !ids[p[i]].end) { ok = 0; break; }
            if (!ids[p[i]].seen) {
                ids[p[i]].seen = 1;
                todo[n++] = p[i];
            }
        }
    }
    free(todo);
    return ok;
}

static int alpha_analyze(struct alpha_module *m, const uint32_t *w, size_t n, int zero_busy) {
    const uint32_t bound = w[3];
    struct alpha_id *id = m->ids;
    uint32_t function = 0, label = 0, first = 0, named = 0, slot0 = 0;
    int written = 0;
    // The source is a Dsh module. Reject unsupported indirection and malformed
    // operands before using any word as an index, including decoration targets.
#define VALID(x) ((x) && (x) < bound)
    for (size_t i = 5; i < n; i += w[i] >> 16) {
        const uint32_t *p = w + i;
        const unsigned wc = *p >> 16, op = alpha_op_of(p);
        if (!wc || wc > n - i) return 0;
        if (op >= SpvOpTypeVoid && op <= SpvOpTypeForwardPointer) {
            if (!m->types) m->types = i;
            if (wc < 2 || !VALID(p[1]) || id[p[1]].def) return 0;
            id[p[1]].def = p;
        }
        switch (op) {
        case SpvOpEntryPoint: {
            if (wc < 4 || m->entry || p[1] != SpvExecutionModelFragment || !VALID(p[2])) return 0;
            m->entry = p[2];
            const char *name = (const char *)(p + 3);
            const char *end = memchr(name, 0, (wc - 3) * 4);
            if (!end || strcmp(name, "main")) return 0;
            for (unsigned j = 4 + (unsigned)(end - name) / 4; j < wc; j++) {
                if (!VALID(p[j])) return 0;
                id[p[j]].interface = 1;
            }
            break;
        }
        case SpvOpExecutionMode:
            if (wc < 3 || p[1] != m->entry || p[2] == SpvExecutionModeEarlyFragmentTests ||
                p[2] == SpvExecutionModeEarlyAndLateFragmentTestsAMD) return 0;
            break;
        case SpvOpName:
            if (wc < 3 || !VALID(p[1])) return 0;
            if (wc >= 6 && !memcmp(p + 2, "support_buffer", sizeof "support_buffer")) {
                if (named && named != p[1]) return 0;
                named = p[1];
            }
            break;
        case SpvOpDecorate: {
            if (wc < 3 || !VALID(p[1])) return 0;
            struct alpha_id *v = &id[p[1]];
            switch (p[2]) {
            case SpvDecorationBlock: v->block = 1; break;
            case SpvDecorationBinding:
                if (wc != 4 || v->bound || p[3] > UINT16_MAX) return 0;
                v->bound = 1; v->binding = p[3]; break;
            case SpvDecorationDescriptorSet:
                if (wc != 4 || p[3] || v->set0) return 0;
                v->set0 = 1; break;
            case SpvDecorationLocation:
                if (wc != 4) return 0;
                v->loc0 = !p[3]; break;
            case SpvDecorationBuiltIn: v->builtin = 1; break;
            case SpvDecorationComponent: case SpvDecorationIndex: v->split = 1; break;
            }
            break;
        }
        case SpvOpMemberDecorate:
            if (wc < 4 || !VALID(p[1]) || p[3] == SpvDecorationLocation) return 0;
            if (!p[2] && p[3] == SpvDecorationOffset) {
                if (wc != 5) return 0;
                id[p[1]].offset0 = !p[4];
            }
            break;
        case SpvOpTypeBool:
            if (wc != 2) return 0;
            m->boolean = p[1]; break;
        case SpvOpTypeInt:
            if (wc != 4) return 0;
            if (p[2] == 32 && !p[3]) m->uint = p[1];
            break;
        case SpvOpTypeFloat:
            if (wc != 3) return 0;
            if (p[2] == 32) m->fp = p[1];
            break;
        case SpvOpTypeVector:
            if (wc != 4 || !VALID(p[2])) return 0;
            if (p[2] == m->uint && p[3] == 4) m->uvec = p[1];
            break;
        case SpvOpTypePointer:
            if (wc != 4 || !VALID(p[3])) return 0;
            break;
        case SpvOpConstant:
            if (wc < 4 || !VALID(p[2]) || !VALID(p[1]) || id[p[2]].def) return 0;
            id[p[2]].def = p;
            if (wc == 4 && p[1] == m->uint && p[3] <= 8) m->constants[p[3]] = p[2];
            break;
        case SpvOpVariable: {
            if (wc < 4 || !VALID(p[2]) || !VALID(p[1]) || id[p[2]].def) return 0;
            struct alpha_id *v = &id[p[2]];
            v->def = p;
            if (v->bound != v->set0) return 0;
            if (v->bound && !v->binding) {
                if (slot0) return 0;
                slot0 = p[2];
            }
            if (p[3] != SpvStorageClassOutput || !v->loc0) break;
            if (m->out || wc != 4 || !v->interface || v->builtin || v->split) return 0;
            const uint32_t *ptr = id[p[1]].def;
            if (alpha_op_of(ptr) != SpvOpTypePointer || ptr[2] != SpvStorageClassOutput) return 0;
            const uint32_t *type = id[ptr[3]].def;
            if (alpha_op_of(type) == SpvOpTypeVector) {
                if (type[2] != m->fp || type[3] < 2 || type[3] > 4) return 0;
                if (type[3] == 4) m->vector = ptr[3];
            } else if (ptr[3] != m->fp) return 0;
            m->out = p[2];
            break;
        }
        case SpvOpFunction:
            if (wc != 5 || function || !VALID(p[2])) return 0;
            if (!m->functions) m->functions = i;
            function = p[2]; label = 0; break;
        case SpvOpFunctionEnd: function = label = 0; break;
        case SpvOpLabel:
            if (wc != 2 || !VALID(p[1])) return 0;
            label = p[1];
            if (function == m->entry && !first) first = label;
            break;
        case SpvOpAccessChain: case SpvOpInBoundsAccessChain:
            if (wc < 4 || !VALID(p[2]) || !VALID(p[3])) return 0;
            if (p[3] == m->out) {
                if (wc != 5 || !VALID(p[4])) return 0;
                const uint32_t *k = id[p[4]].def;
                if (alpha_op_of(k) != SpvOpConstant || k[0] >> 16 != 4 || k[3] > 3) return 0;
                id[p[2]].component = k[3] + 1;
            }
            break;
        case SpvOpStore:
            if (wc < 3 || !VALID(p[1])) return 0;
            if (m->vector && (p[1] == m->out || id[p[1]].component == 4)) {
                if (function != m->entry || !label) return 0;
                written = id[label].writes = 1;
            }
            break;
        case SpvOpBranch: case SpvOpBranchConditional: case SpvOpReturn: case SpvOpKill: case SpvOpUnreachable:
            if (!label || wc < (op == SpvOpBranch ? 2u : op == SpvOpBranchConditional ? 4u : 1u)) return 0;
            id[label].end = p;
            if (op == SpvOpReturn && function == m->entry) m->returns++;
            break;
        case SpvOpCopyObject: case SpvOpPhi: case SpvOpSelect: case SpvOpFunctionParameter: {
            if (wc < 3 || !VALID(p[1])) return 0;
            const uint32_t *t = id[p[1]].def;
            if (alpha_op_of(t) == SpvOpTypePointer && t[2] == SpvStorageClassOutput) return 0;
            break;
        }
        case SpvOpReturnValue:
            if (function == m->entry) return 0;
            break;
        case SpvOpCopyMemory: case SpvOpCopyMemorySized:
        case SpvOpPtrAccessChain: case SpvOpInBoundsPtrAccessChain:
        case SpvOpDecorationGroup: case SpvOpGroupDecorate: case SpvOpGroupMemberDecorate:
        case SpvOpExecutionModeId: case SpvOpDecorateId:
        case SpvOpSpecConstant: case SpvOpSpecConstantTrue: case SpvOpSpecConstantFalse:
        case SpvOpSpecConstantComposite: case SpvOpSpecConstantOp: return 0;
        }
    }
    if (!m->entry || !first || function || !m->returns || !m->types || m->types >= m->functions) return 0;
    if (written) {
        int complete = alpha_all_written(id, bound, first);
        if (complete <= 0) return complete;
    }
    if (!written) m->vector = 0;
    // DshVk.BindToArgIds remaps a named FS block to arg_id * 6 + 4.
    // Never alias the VS binding 0 or an unrecognised descriptor.
    if (slot0 && (zero_busy || (named && named != slot0))) return 0;
    m->support = named ? named : slot0;
    if (m->support) {
        const struct alpha_id *v = &id[m->support];
        if (!v->set0 || !v->bound || (v->binding && v->binding % 6 != 4) ||
            alpha_op_of(v->def) != SpvOpVariable || v->def[3] != SpvStorageClassUniform) return 0;
        const uint32_t *ptr = id[v->def[1]].def;
        if (alpha_op_of(ptr) != SpvOpTypePointer || ptr[2] != SpvStorageClassUniform) return 0;
        const struct alpha_id *block = &id[ptr[3]];
        if (!block->block || !block->offset0 || alpha_op_of(block->def) != SpvOpTypeStruct ||
            block->def[0] >> 16 < 3 || !VALID(block->def[2])) return 0;
        m->member = block->def[2];
        const uint32_t *vec = id[m->member].def;
        if (alpha_op_of(vec) != SpvOpTypeVector || vec[3] != 4) return 0;
        const uint32_t *scalar = id[vec[2]].def;
        if ((alpha_op_of(scalar) != SpvOpTypeInt && alpha_op_of(scalar) != SpvOpTypeFloat) || scalar[2] != 32) return 0;
        for (uint32_t i = 1; i < bound; i++) {
            const uint32_t *p = id[i].def;
            if (i != m->support && id[i].bound && id[i].binding == v->binding) return 0;
            if (alpha_op_of(p) == SpvOpTypePointer && p[2] == SpvStorageClassUniform && p[3] == m->member)
                m->ptr = i;
        }
    }
#undef VALID
    return 1;
}

#define ALPHA_EMIT(op, ...) do { \
    const uint32_t args[] = {0, __VA_ARGS__}; \
    *dst++ = (uint32_t)(sizeof args / 4) << 16 | SpvOp##op; \
    memcpy(dst, args + 1, sizeof args - 4); dst += sizeof args / 4 - 1; \
} while (0)

static uint32_t *alpha_exit(struct alpha_module *m, uint32_t *dst) {
    uint32_t ptr = m->next++, data = m->next++, op = m->next++, pass = m->next++;
    ALPHA_EMIT(AccessChain, m->ptr, ptr, m->support, m->constants[0]);
    ALPHA_EMIT(Load, m->member, data, ptr);
    if (m->member != m->uvec) {
        const uint32_t bits = m->next++;
        ALPHA_EMIT(Bitcast, m->uvec, bits, data);
        data = bits;
    }
    ALPHA_EMIT(CompositeExtract, m->uint, op, data, 0);
    if (!m->vector) {
        ALPHA_EMIT(INotEqual, m->boolean, pass, op, m->constants[1]);
    } else {
        uint32_t rgba = m->next++, a = m->next++, bits = m->next++, ref = m->next++;
        ALPHA_EMIT(Load, m->vector, rgba, m->out);
        ALPHA_EMIT(CompositeExtract, m->fp, a, rgba, 3);
        ALPHA_EMIT(CompositeExtract, m->uint, bits, data, 1);
        ALPHA_EMIT(Bitcast, m->fp, ref, bits);
        ALPHA_EMIT(IEqual, m->boolean, pass, op, m->constants[8]);
        // Instructions.cs GenerateCompareNotEqual uses FOrdNotEqual: NaN fails.
        static const uint32_t cmp[] = {SpvOpFOrdLessThan, SpvOpFOrdEqual, SpvOpFOrdLessThanEqual,
                                      SpvOpFOrdGreaterThan, SpvOpFOrdNotEqual, SpvOpFOrdGreaterThanEqual};
        for (unsigned i = 0; i < 6; i++) {
            uint32_t is = m->next++, result = m->next++, match = m->next++, next = m->next++;
            ALPHA_EMIT(IEqual, m->boolean, is, op, m->constants[i + 2]);
            *dst++ = 5u << 16 | cmp[i]; *dst++ = m->boolean; *dst++ = result; *dst++ = a; *dst++ = ref;
            ALPHA_EMIT(LogicalAnd, m->boolean, match, is, result);
            ALPHA_EMIT(LogicalOr, m->boolean, next, pass, match);
            pass = next;
        }
    }
    uint32_t merge = m->next++, kill = m->next++;
    ALPHA_EMIT(SelectionMerge, merge, SpvSelectionControlMaskNone);
    ALPHA_EMIT(BranchConditional, pass, merge, kill);
    ALPHA_EMIT(Label, kill);
    *dst++ = 1u << 16 | SpvOpKill;
    ALPHA_EMIT(Label, merge);
    return dst;
}

// Returns binding + 1 on success. Both failure codes leave the original bytes intact.
static int lp_adapt_alpha(uint8_t **spv, size_t *bytes, int zero_busy) {
    const uint32_t *w = (const uint32_t *)*spv;
    size_t n = *bytes / 4;
    if (!w || (*bytes & 3) || n < 5 || n > 262144 || w[0] != SpvMagicNumber ||
        w[1] < 0x10000 || w[1] > 0x10300 || !w[3] || w[3] > 65536 || w[4]) return 0;
    struct alpha_module mod = {.next = w[3]}, *m = &mod;
    m->ids = calloc(w[3], sizeof *m->ids);
    if (!m->ids) return LP_ALPHA_OOM;
    int ok = alpha_analyze(m, w, n, zero_busy);
    if (ok <= 0) { free(m->ids); return ok; }
    uint32_t binding = m->support ? m->ids[m->support].binding : 0;
    if (!m->support && zero_busy) {
        // A fresh FS slot above all existing FS descriptors.
        binding = 4;
        for (uint32_t i = 1; i < w[3]; i++)
            if (m->ids[i].bound && m->ids[i].binding >= binding) binding = (m->ids[i].binding / 6 + 1) * 6 + 4;
    }
    free(m->ids);
    if (binding > UINT16_MAX || m->returns > 1024) return LP_ALPHA_REJECT_STRUCTURAL;
    // At most 82 declaration/decoration words and 178 words per return.
    uint32_t *out = malloc((n + 96 + 192 * m->returns) * 4);
    if (!out) return LP_ALPHA_OOM;
    uint32_t *dst = out;
    memcpy(dst, w, m->types * 4); dst += m->types;
    uint32_t block = 0;
    if (!m->support) {
        m->support = m->next++; block = m->next++;
        ALPHA_EMIT(Decorate, block, SpvDecorationBlock);
        ALPHA_EMIT(MemberDecorate, block, 0, SpvDecorationOffset, 0);
        ALPHA_EMIT(Decorate, m->support, SpvDecorationDescriptorSet, 0);
        ALPHA_EMIT(Decorate, m->support, SpvDecorationBinding, binding);
    }
    memcpy(dst, w + m->types, (m->functions - m->types) * 4); dst += m->functions - m->types;
    if (!m->boolean) { m->boolean = m->next++; ALPHA_EMIT(TypeBool, m->boolean); }
    if (!m->uint) { m->uint = m->next++; ALPHA_EMIT(TypeInt, m->uint, 32, 0); }
    if (!m->uvec) { m->uvec = m->next++; ALPHA_EMIT(TypeVector, m->uvec, m->uint, 4); }
    if (block) {
        const uint32_t ptr = m->next++;
        m->member = m->uvec;
        ALPHA_EMIT(TypeStruct, block, m->member);
        ALPHA_EMIT(TypePointer, ptr, SpvStorageClassUniform, block);
        ALPHA_EMIT(Variable, ptr, m->support, SpvStorageClassUniform);
    }
    if (!m->ptr) { m->ptr = m->next++; ALPHA_EMIT(TypePointer, m->ptr, SpvStorageClassUniform, m->member); }
    for (unsigned i = 0; i <= (m->vector ? 8u : 1u); ++i) {
        if (m->constants[i]) continue;
        m->constants[i] = m->next++;
        ALPHA_EMIT(Constant, m->uint, m->constants[i], i);
    }
    uint32_t function = 0;
    for (size_t i = m->functions; i < n; i += w[i] >> 16) {
        unsigned op = alpha_op_of(w + i), wc = w[i] >> 16;
        if (op == SpvOpFunction) function = w[i + 2];
        if (op == SpvOpFunctionEnd) function = 0;
        if (op == SpvOpReturn && function == m->entry) dst = alpha_exit(m, dst);
        memcpy(dst, w + i, wc * 4); dst += wc;
    }
    out[3] = m->next;
    free(*spv);
    *spv = (uint8_t *)out;
    *bytes = (size_t)(dst - out) * 4;
    return (int)binding + 1;
}
#undef ALPHA_EMIT
