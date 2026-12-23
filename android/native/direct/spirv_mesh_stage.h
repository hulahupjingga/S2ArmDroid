// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
#pragma once
#include "spirv_mesh_spv.h"
#include "../gfx_plat/spirv_sampler_use.h"  // s2a_spirv_lit_word

// DshVk single-entry GLCompute modules. Run any original-body EXIT/barrier repair
// before this pass. Keep the body in its entry function, including all early exits.
// Only the stage array moves. The warp32 exchange must stay in Workgroup storage.
enum { NVK_MESH_EMU_LOOP_GUARD = 4096 };
struct mx_info {
    const uint32_t *def, *term;
    uint32_t fn, head, merge, tail;
    unsigned global_id : 1, named_stage : 1, warp : 1, precise : 1, iface : 1, has_loop : 1, has_set : 1,
        has_binding : 1, same_set : 1, same_binding : 1, subgroup : 1, mask : 1;
};

struct mx_stage {
    const struct nvk_mesh_meta* m;
    struct mx_info* ids;
    const uint32_t *entry, *types, *functions;
    uint32_t bound, stage, wg, lid, vec, base, local_wg, private_u32, counter_ptr;
    unsigned subgroup_caps;
    struct mx_builder b;
};

static inline unsigned mx_op(const uint32_t* p) {
    return *p & 65535;
}
static inline unsigned mx_wc(const uint32_t* p) {
    return *p >> 16;
}
static inline unsigned mx_subgroup_bit(unsigned cap) {
    return 1u << (cap - SpvCapabilityGroupNonUniform);
}
// Broadcast and BroadcastFirst sit between AllEqual and Ballot. List only
// the five native warp exchanges supported by portable TS/MS.
static inline unsigned mx_subgroup_requirement(unsigned op) {
    switch (op) {
    case SpvOpGroupNonUniformAll:
    case SpvOpGroupNonUniformAny:
    case SpvOpGroupNonUniformAllEqual:
        return mx_subgroup_bit(SpvCapabilityGroupNonUniformVote);
    case SpvOpGroupNonUniformBallot:
        return mx_subgroup_bit(SpvCapabilityGroupNonUniformBallot);
    case SpvOpGroupNonUniformShuffle:
        return mx_subgroup_bit(SpvCapabilityGroupNonUniformShuffle);
    default:
        return 0;
    }
}

// Supported Vulkan 1.1 shader grammar. Reject unknown opcodes, pointer arithmetic
// and decoration groups. Keep independent of optional spirv.h utility functions:
// libpack may already have included spirv.h via vs_depth.
static inline unsigned mx_result(unsigned op) {
    if ((op >= SpvOpTypeVoid && op <= SpvOpTypeFunction) || op == SpvOpString || op == SpvOpExtInstImport ||
        op == SpvOpLabel)
        return 1;
    if (op == SpvOpUndef || op == SpvOpExtInst || (op >= SpvOpConstantTrue && op <= SpvOpConstantNull) ||
        (op >= SpvOpSpecConstantTrue && op <= SpvOpSpecConstantOp) || op == SpvOpFunction ||
        op == SpvOpFunctionParameter || op == SpvOpFunctionCall || (op >= SpvOpVariable && op <= SpvOpLoad) ||
        op == SpvOpAccessChain || op == SpvOpInBoundsAccessChain || op == SpvOpArrayLength ||
        (op >= SpvOpVectorExtractDynamic && op <= SpvOpTranspose) ||
        (op >= SpvOpSampledImage && op <= SpvOpImageRead) ||
        (op >= SpvOpImage && op <= SpvOpImageQuerySamples) ||
        (op >= SpvOpConvertFToU && op <= SpvOpQuantizeToF16) || op == SpvOpBitcast ||
        (op >= SpvOpSNegate && op <= SpvOpSMulExtended) ||
        (op >= SpvOpAny && op <= SpvOpFUnordGreaterThanEqual) ||
        (op >= SpvOpShiftRightLogical && op <= SpvOpBitCount) || op == SpvOpAtomicLoad ||
        (op >= SpvOpAtomicExchange && op <= SpvOpAtomicXor) || op == SpvOpPhi || mx_subgroup_requirement(op))
        return 2;
    switch (op) {
    case SpvOpNop:
    case SpvOpSourceContinued:
    case SpvOpSource:
    case SpvOpSourceExtension:
    case SpvOpName:
    case SpvOpMemberName:
    case SpvOpLine:
    case SpvOpNoLine:
    case SpvOpExtension:
    case SpvOpMemoryModel:
    case SpvOpEntryPoint:
    case SpvOpExecutionMode:
    case SpvOpCapability:
    case SpvOpFunctionEnd:
    case SpvOpStore:
    case SpvOpCopyMemory:
    case SpvOpDecorate:
    case SpvOpMemberDecorate:
    case SpvOpImageWrite:
    case SpvOpControlBarrier:
    case SpvOpMemoryBarrier:
    case SpvOpAtomicStore:
    case SpvOpLoopMerge:
    case SpvOpSelectionMerge:
    case SpvOpBranch:
    case SpvOpBranchConditional:
    case SpvOpSwitch:
    case SpvOpReturn:
    case SpvOpReturnValue:
    case SpvOpUnreachable:
    case SpvOpModuleProcessed:
        return 0;
    default:
        return UINT32_MAX;
    }
}

static inline int mx_ref(const struct mx_stage* s, uint32_t id) {
    return id && id < s->bound;
}
static inline const uint32_t* mx_def(const struct mx_stage* s, uint32_t id, SpvOp op) {
    const uint32_t* p = mx_ref(s, id) ? s->ids[id].def : NULL;
    return p && mx_op(p) == (unsigned)op ? p : NULL;
}
static inline int mx_pointer(const struct mx_stage* s, uint32_t id, uint32_t sc, uint32_t type) {
    const uint32_t* p = mx_def(s, id, SpvOpTypePointer);
    return p && p[2] == sc && p[3] == type;
}
static inline int mx_literal(const struct mx_stage* s, uint32_t id, uint32_t* v) {
    const uint32_t* p = mx_def(s, id, SpvOpConstant);
    const uint32_t* t = p ? mx_def(s, p[1], SpvOpTypeInt) : NULL;
    if (!t || t[2] != 32 || mx_wc(p) != 4) return 0;
    *v = p[3];
    return 1;
}

static inline int mx_subgroup_builtin(unsigned builtin) {
    return (builtin >= SpvBuiltInSubgroupSize && builtin <= SpvBuiltInSubgroupLocalInvocationId) ||
           (builtin >= SpvBuiltInSubgroupEqMask && builtin <= SpvBuiltInSubgroupLtMask);
}

static inline int mx_decorate(struct mx_stage* s, const uint32_t* p, uint32_t set, uint32_t binding) {
    if (mx_wc(p) < 3 || !mx_ref(s, p[1])) return 0;
    struct mx_info* id = &s->ids[p[1]];
    switch (p[2]) {
    case SpvDecorationBuiltIn:
        if (mx_wc(p) != 4) return 0;
        if (p[3] == SpvBuiltInGlobalInvocationId) {
            id->global_id = 1;
        } else if (p[3] == SpvBuiltInWorkgroupId) {
            if (s->wg) return 0;
            s->wg = p[1];
        } else if (p[3] == SpvBuiltInLocalInvocationIndex) {
            if (s->lid) return 0;
            s->lid = p[1];
        } else if (mx_subgroup_builtin(p[3])) {
            if (id->subgroup) return 0;
            id->subgroup = 1;
            id->mask = p[3] >= SpvBuiltInSubgroupEqMask;
            if (!id->mask && p[3] != SpvBuiltInSubgroupSize && p[3] != SpvBuiltInSubgroupLocalInvocationId)
                return 0;
        }
        break;
    case SpvDecorationDescriptorSet:
        if (mx_wc(p) != 4 || id->has_set) return 0;
        id->has_set = 1;
        id->same_set = p[3] == set;
        break;
    case SpvDecorationBinding:
        if (mx_wc(p) != 4 || id->has_binding) return 0;
        id->has_binding = 1;
        id->same_binding = p[3] == binding;
        break;
    case SpvDecorationNoContraction:
        if (mx_wc(p) != 3) return 0;
        id->precise = 1;
        break;
    }
    return 1;
}

// Index and check boundaries before following even forward references. Only accept
// the control flow emitted by the translator, not arbitrary SPIR-V libraries.
static inline const char* mx_inventory(struct mx_stage* s, const uint32_t* w, size_t nw, uint32_t set,
                                       uint32_t binding) {
    uint32_t fn = 0, label = 0;
    int model = 0, local = 0, shader = 0, variables = 0;
    for (const uint32_t* p = w + 5; p < w + nw; p += mx_wc(p)) {
        unsigned op = mx_op(p), wc = mx_wc(p), r = mx_result(op);
        if (!wc || wc > (size_t)(w + nw - p) || r >= wc) return "mesh_instruction";
        if (r) {
            if (!mx_ref(s, p[r]) || s->ids[p[r]].def || (r == 2 && !mx_ref(s, p[1]))) return "mesh_result_id";
            s->ids[p[r]].def = p;
            s->ids[p[r]].fn = fn;
        }
        if (op >= SpvOpTypeVoid && op <= SpvOpTypeFunction) {
            if (!s->entry || s->functions) return "mesh_type_order";
            if (!s->types) s->types = p;
        }
        if (s->functions && !fn && op != SpvOpFunction && op != SpvOpNop) return "mesh_function";
        if (label && s->ids[label].term && op != SpvOpLabel && op != SpvOpFunctionEnd) return "mesh_terminator";
        if (label && op != SpvOpVariable && op != SpvOpLine && op != SpvOpNoLine) variables = 0;
        switch (op) {
        case SpvOpCapability:
            if (wc != 2) return "mesh_capability";
            shader |= p[1] == SpvCapabilityShader;
            if (p[1] >= SpvCapabilityGroupNonUniform && p[1] <= SpvCapabilityGroupNonUniformQuad) {
                if (p[1] == SpvCapabilityGroupNonUniformArithmetic) break;  // dropped in mx_globals
                if (p[1] > SpvCapabilityGroupNonUniformShuffle) return "mesh_capability";
                s->subgroup_caps |= mx_subgroup_bit(p[1]);
            }
            break;
        case SpvOpMemoryModel:
            if (wc != 3 || model++ || p[1] != SpvAddressingModelLogical || p[2] != SpvMemoryModelGLSL450)
                return "mesh_memory_model";
            break;
        case SpvOpEntryPoint:
            if (!model || s->entry || wc < 5 || wc > 65533 || p[1] != SpvExecutionModelGLCompute ||
                !mx_ref(s, p[2]) || p[3] != 0x6e69616d || p[4])
                return "mesh_entry";
            s->entry = p;
            for (unsigned j = 5; j < wc; ++j) {
                if (!mx_ref(s, p[j]) || s->ids[p[j]].iface) return "mesh_interface";
                s->ids[p[j]].iface = 1;
            }
            break;
        case SpvOpExecutionMode:
            if (!s->entry || wc < 3 || p[1] != s->entry[2]) return "mesh_mode";
            if (p[2] == SpvExecutionModeLocalSize &&
                (wc != 6 || local++ || p[3] != s->m->threads || p[4] != 1 || p[5] != 1))
                return "mesh_local_size";
            break;
        case SpvOpName: {
            if (wc < 3 || !mx_ref(s, p[1]) || !memchr(p + 2, 0, (wc - 2) * 4)) return "mesh_name";
            const char* name = (const char*)(p + 2);
            s->ids[p[1]].warp |= !strcmp(name, "s2a_warp_xchg");
            s->ids[p[1]].named_stage |= !strcmp(name, "shared_memory") || !strcmp(name, "stage_memory");
            break;
        }
        case SpvOpDecorate:
            if (s->types || !mx_decorate(s, p, set, binding)) return "mesh_decoration";
            break;
        case SpvOpMemberDecorate:
            if (wc < 4 || !mx_ref(s, p[1]) || s->types) return "mesh_member";
            if (p[3] == SpvDecorationBuiltIn && (wc != 5 || mx_subgroup_builtin(p[4]))) return "mesh_member";
            if (s->m->has_task && wc == 5 && p[3] == SpvDecorationBuiltIn && p[4] == SpvBuiltInGlobalInvocationId)
                return "mesh_global_invocation_id";
            break;
        case SpvOpTypeVoid:
            if (wc != 2) return "mesh_void";
            break;
        case SpvOpTypeFunction:
            if (wc < 3) return "mesh_signature";
            break;
        case SpvOpTypeBool:
            if (wc != 2 || s->b.boolean) return "mesh_bool";
            s->b.boolean = p[1];
            break;
        case SpvOpTypeInt:
            if (wc != 4) return "mesh_int";
            if (p[2] == 32 && !p[3]) {
                if (s->b.u32) return "mesh_uint";
                s->b.u32 = p[1];
            }
            break;
        case SpvOpTypeVector:
        case SpvOpTypeArray:
        case SpvOpTypePointer:
            if (wc != 4) return "mesh_type";
            if (op == SpvOpTypeVector && p[2] == s->b.u32 && p[3] == 3) s->vec = p[1];
            break;
        case SpvOpConstant:
            if (wc < 4) return "mesh_constant";
            break;
        case SpvOpFunction:
            if (wc != 5 || fn || !s->types || !mx_ref(s, p[4])) return "mesh_function";
            fn = p[2];
            if (!s->functions) s->functions = p;
            break;
        case SpvOpFunctionParameter:
            if (wc != 3 || !fn || label || fn == s->entry[2]) return "mesh_parameter";
            break;
        case SpvOpLabel:
            if (!fn || wc != 2 || (label && !s->ids[label].term)) return "mesh_block";
            variables = !label;
            label = p[1];
            break;
        case SpvOpVariable:
            if ((wc != 4 && wc != 5) || (!!fn != (p[3] == SpvStorageClassFunction)) || (fn && !variables))
                return "mesh_variable";
            break;
        case SpvOpLoopMerge:
            if (!label || wc < 4 || !mx_ref(s, p[1]) || !mx_ref(s, p[2]) || p[2] == label || s->ids[p[2]].head)
                return "mesh_loop";
            s->ids[p[2]].head = label;
            s->ids[p[2]].merge = p[1];
            s->ids[fn].has_loop = 1;
            break;
        case SpvOpSelectionMerge:
            if (wc != 3 || !label || !mx_ref(s, p[1])) return "mesh_selection";
            break;
        case SpvOpPhi:
            if (!label || wc < 5 || !(wc & 1)) return "mesh_phi";
            break;
        case SpvOpBranch:
        case SpvOpBranchConditional:
        case SpvOpSwitch:
        case SpvOpReturn:
        case SpvOpReturnValue:
        case SpvOpUnreachable:
            if (!label || (op == SpvOpBranch && wc != 2) ||
                (op == SpvOpBranchConditional && wc != 4 && wc != 6) ||
                (op == SpvOpSwitch && (wc < 3 || !(wc & 1))) ||
                (op == SpvOpReturnValue && (wc != 2 || fn == s->entry[2])) ||
                ((op == SpvOpReturn || op == SpvOpUnreachable) && wc != 1))
                return "mesh_branch";
            s->ids[label].term = p;
            break;
        case SpvOpFunctionEnd:
            if (wc != 1 || !label || !s->ids[label].term) return "mesh_function_end";
            fn = label = 0;
            break;
        case SpvOpAccessChain:
        case SpvOpInBoundsAccessChain:
            if (!label || wc < 5) return "mesh_access";
            break;
        case SpvOpFunctionCall:
            if (!label || wc < 4) return "mesh_call";
            break;
        case SpvOpAtomicCompareExchange:
        case SpvOpAtomicCompareExchangeWeak:
            if (!label || wc != 9) return "mesh_cas";
            break;
        case SpvOpLoad:
        case SpvOpStore:
        case SpvOpControlBarrier:
        case SpvOpMemoryBarrier:
            if (!label || (op == SpvOpLoad && wc < 4) || (op == SpvOpStore && wc < 3) ||
                (op == SpvOpControlBarrier && wc != 4) || (op == SpvOpMemoryBarrier && wc != 3))
                return "mesh_memory_op";
            if (op == SpvOpControlBarrier) {
                uint32_t exec, memory;
                if (!mx_literal(s, p[1], &exec) || exec != SpvScopeWorkgroup ||
                    !mx_literal(s, p[2], &memory) || memory == SpvScopeSubgroup)
                    return "mesh_barrier";
            }
            break;
        default: {
            if (fn && !label) return "mesh_block";
            unsigned required = mx_subgroup_requirement(op);
            if (required) {
                uint32_t scope;
                if (!label || wc != (op == SpvOpGroupNonUniformShuffle ? 6u : 5u) ||
                    !mx_literal(s, p[3], &scope) || scope != SpvScopeSubgroup)
                    return "mesh_subgroup_scope";
                if (!(s->subgroup_caps & required)) return "mesh_capability";
            }
            if ((op >= SpvOpIAdd && op <= SpvOpSMulExtended) ||
                (op >= SpvOpIEqual && op <= SpvOpFUnordGreaterThanEqual) ||
                (op >= SpvOpShiftRightLogical && op <= SpvOpBitwiseAnd)) {
                if (!label || wc != 5) return "mesh_binary_op";
            }
            if (op == SpvOpBitcast && (!label || wc != 4)) return "mesh_bitcast";
            if (op == SpvOpSelect && (!label || wc != 6)) return "mesh_select";
            break;
        }
        }
    }
    if (fn || !shader || !local || !s->functions || !s->b.u32) return "mesh_incomplete";
    const uint32_t* ep = mx_def(s, s->entry[2], SpvOpFunction);
    const uint32_t* sig = ep ? mx_def(s, ep[4], SpvOpTypeFunction) : NULL;
    if (!sig || mx_wc(sig) != 3 || sig[2] != ep[1] || !mx_def(s, ep[1], SpvOpTypeVoid))
        return "mesh_entry_type";
    return NULL;
}

static inline const char* mx_identify(struct mx_stage* s) {
    uint32_t warp_words = (s->m->threads + 31) & ~31u;
    int warp_found = 0;
    for (uint32_t i = 1; i < s->bound; ++i) {
        struct mx_info* id = &s->ids[i];
        const uint32_t* v = mx_def(s, i, SpvOpVariable);
        if (id->def && mx_result(mx_op(id->def)) == 2) {
            const uint32_t* type = s->ids[id->def[1]].def;
            if (!type || mx_op(type) < SpvOpTypeVoid || mx_op(type) > SpvOpTypeFunction)
                return "mesh_result_type";
        }
        if (v) {
            const uint32_t* ptr = mx_def(s, v[1], SpvOpTypePointer);
            if (!ptr || ptr[2] != v[3]) return "mesh_variable_type";
        }
        if (id->has_set != id->has_binding || (id->has_set && !v)) return "mesh_descriptor";
        if (id->same_set && id->same_binding) return "mesh_binding_busy";
        if (id->iface && (!v || v[3] != SpvStorageClassInput)) return "mesh_interface";
        if (id->subgroup) {
            if (!id->iface || !s->subgroup_caps) return "mesh_builtin";
            const uint32_t* ptr = mx_def(s, v[1], SpvOpTypePointer);
            uint32_t type = ptr[3];
            if (id->mask) {
                const uint32_t* vec = mx_def(s, type, SpvOpTypeVector);
                if (!vec || vec[3] != 4 || !(s->subgroup_caps & mx_subgroup_bit(SpvCapabilityGroupNonUniformBallot)))
                    return "mesh_builtin";
                type = vec[2];
            }
            const uint32_t* scalar = mx_def(s, type, SpvOpTypeInt);
            if (!scalar || scalar[2] != 32) return "mesh_builtin";
        }
        if (i == s->wg || i == s->lid) {
            uint32_t type = i == s->wg ? s->vec : s->b.u32;
            if (!type || !id->iface || !mx_pointer(s, v[1], SpvStorageClassInput, type)) return "mesh_builtin";
        }
        if (id->head) {
            const uint32_t* t = id->term;
            if (!t || !mx_def(s, i, SpvOpLabel) || !mx_def(s, id->merge, SpvOpLabel) ||
                id->fn != s->ids[id->head].fn || id->fn != s->ids[id->merge].fn)
                return "mesh_loop_target";
            if (mx_op(t) != SpvOpBranchConditional ||
                !((t[2] == id->head && t[3] == id->merge) || (t[3] == id->head && t[2] == id->merge)))
                return "mesh_back_edge";
            id->tail = mx_id(&s->b);  // the guard splits the continue block
        }
        if (!v || v[3] != SpvStorageClassWorkgroup) continue;
        const uint32_t* ptr = mx_def(s, v[1], SpvOpTypePointer);
        const uint32_t* arr = ptr ? mx_def(s, ptr[3], SpvOpTypeArray) : NULL;
        uint32_t n;
        if (!arr || ptr[2] != SpvStorageClassWorkgroup || arr[2] != s->b.u32 || !mx_literal(s, arr[3], &n) ||
            mx_wc(v) != 4)
            return "mesh_workgroup";
        if (id->warp || (n != s->m->stage_memory_size / 4 && !id->named_stage)) {
            if (warp_found++ || id->named_stage || n != warp_words) return "mesh_unknown_shared";
        } else {
            if (s->stage || n != s->m->stage_memory_size / 4) return "mesh_ambiguous_stage";
            s->stage = i;
        }
    }
    // DshVk currently strips both OpNames. Never infer identity from declaration order.
    if (!s->stage ||
        (!s->ids[s->stage].named_stage && !warp_found && s->m->stage_memory_size / 4 == warp_words))
        return "mesh_no_stage";
    return NULL;
}

static inline int mx_access(unsigned op) {
    return op == SpvOpAccessChain || op == SpvOpInBoundsAccessChain;
}

static inline int mx_label_operand(unsigned op, unsigned j) {
    switch (op) {
    case SpvOpBranch:
    case SpvOpSelectionMerge:
        return j == 1;
    case SpvOpBranchConditional:
        return j == 2 || j == 3;
    case SpvOpLoopMerge:
        return j == 1 || j == 2;
    case SpvOpPhi:
        return j >= 4 && !(j & 1);
    case SpvOpSwitch:
        return !(j & 1);
    default:
        return 0;
    }
}

// A relocated pointer must end in a memory operation. Never silently leave an alias
// with the original Workgroup pointer type (e.g. Phi, CopyObject or a call argument).
static inline const char* mx_check_uses(struct mx_stage* s, const uint32_t* end) {
    int accessed = 0;
    uint32_t fn = 0;
    for (const uint32_t* p = s->functions; p < end; p += mx_wc(p)) {
        unsigned op = mx_op(p), wc = mx_wc(p);
        if (op == SpvOpFunction) fn = p[2];
        if (op == SpvOpVariable && wc == 4) continue;
        if (op == SpvOpFunctionCall && (!mx_def(s, p[3], SpvOpFunction) || p[3] == s->entry[2]))
            return "mesh_call_target";
        for (unsigned j = op == SpvOpVariable ? 4 : mx_result(op) + 1; j < wc; ++j) {
            if (s2a_spirv_lit_word(op, j) || (op == SpvOpArrayLength && j == 4)) continue;
            uint32_t id = p[j];
            if (!mx_ref(s, id) || !s->ids[id].def) return "mesh_operand_id";
            const uint32_t* a = s->ids[id].def;
            if (mx_label_operand(op, j) && (mx_op(a) != SpvOpLabel || s->ids[id].fn != fn)) return "mesh_label";
            if (s->m->has_task && s->ids[id].global_id) return "mesh_global_invocation_id";
            if (id == s->stage || (s->m->has_task && id == s->wg)) {
                int stage = id == s->stage;
                if (!stage && op == SpvOpLoad && j == 3 && p[1] == s->vec) continue;
                if (!mx_access(op) || wc != 5 || j != 3 ||
                    !mx_pointer(s, p[1], stage ? SpvStorageClassWorkgroup : SpvStorageClassInput, s->b.u32))
                    return "mesh_pointer_escape";
                const uint32_t* idx = mx_ref(s, p[4]) ? s->ids[p[4]].def : NULL;
                const uint32_t* type =
                    idx && mx_result(mx_op(idx)) == 2 ? mx_def(s, idx[1], SpvOpTypeInt) : NULL;
                if (!type || type[2] != 32) return "mesh_index";
                accessed |= stage;
            } else if (mx_access(mx_op(a))) {
                if (a[3] == s->stage &&
                    !((op == SpvOpLoad && j == 3) || ((op == SpvOpStore || op == SpvOpAtomicStore) && j == 1) ||
                      (op >= SpvOpAtomicLoad && op <= SpvOpAtomicXor && j == 3)))
                    return "mesh_stage_alias";
                if (s->m->has_task && a[3] == s->wg && !(op == SpvOpLoad && j == 3))
                    return "mesh_builtin_alias";
            }
        }
    }
    return accessed ? NULL : "mesh_stage_unused";
}

static inline void mx_barrier(struct mx_builder* b) {
    uint32_t group = mx_const(b, SpvScopeWorkgroup);
    MX_BODY(b, ControlBarrier, group, group,
            mx_const(b, SpvMemorySemanticsAcquireReleaseMask | SpvMemorySemanticsUniformMemoryMask |
                            SpvMemorySemanticsWorkgroupMemoryMask));
}

// A strided clear (src == 0) or copy. The structured loop uses SSA, so no additional
// Function variables and no interaction with the translated shader's loop budget.
// Lanes can take different trip counts. All reach the merge barrier before the
// next fill or leader store, which also reconverges before the original body.
static inline uint32_t mx_fill(struct mx_stage* s, uint32_t from, uint32_t lid, uint32_t dst, uint32_t src,
                               uint32_t words) {
    struct mx_builder* b = &s->b;
    uint32_t head = mx_id(b), work = mx_id(b), next = mx_id(b), done = mx_id(b);
    uint32_t i = mx_id(b), inc = mx_id(b);
    MX_BODY(b, Branch, head);
    MX_BODY(b, Label, head);
    MX_BODY(b, Phi, b->u32, i, lid, from, inc, next);
    uint32_t more = MX_CMP(b, ULessThan, i, mx_const(b, words));
    MX_BODY(b, LoopMerge, done, next, 0);
    MX_BODY(b, BranchConditional, more, work, done);
    MX_BODY(b, Label, work);
    uint32_t value = src ? mx_read(b, mx_add(b, src, i)) : mx_const(b, 0);
    MX_BODY(b, Store, mx_at(b, mx_add(b, dst, i)), value);
    MX_BODY(b, Branch, next);
    MX_BODY(b, Label, next);
    MX_BODY(b, IAdd, b->u32, inc, i, mx_const(b, s->m->threads));
    MX_BODY(b, Branch, head);
    MX_BODY(b, Label, done);
    mx_barrier(b);
    return done;
}

static inline void mx_prologue(struct mx_stage* s, uint32_t first_label) {
    struct mx_builder* b = &s->b;
    const struct nvk_mesh_meta* m = s->m;
    int ts = m->kind == NVK_MESH_TS;
    uint32_t vec = mx_id(b), tg = mx_id(b), lid = mx_load(b, s->lid);
    MX_BODY(b, Load, s->vec, vec, s->wg);
    MX_BODY(b, CompositeExtract, b->u32, tg, vec, 0);
    uint32_t cap = ts ? MX_HEADER(b, task_cap) : MX_HEADER(b, mesh_cap);
    uint32_t active = MX_CMP(b, ULessThan, tg, cap), start = mx_id(b), skip = mx_id(b);
    // Uniform across the workgroup. No map, slice or stage access before this test.
    MX_BODY(b, SelectionMerge, start, 0);
    MX_BODY(b, BranchConditional, active, start, skip);
    MX_BODY(b, Label, skip);
    MX_BODY(b, Return);
    MX_BODY(b, Label, start);
    uint32_t first = ts ? MX_HEADER(b, task_slice_base) : MX_HEADER(b, mesh_slice_base);
    uint32_t words = nvk_mesh_words(m);
    uint32_t base = mx_add(b, first, MX_U(b, IMul, tg, mx_const(b, words)));
    MX_BODY(b, Store, s->base, base);
    uint32_t cleared = mx_fill(s, start, lid, base, 0, words);
    uint32_t inp = 0, group;
    if (m->has_task) {
        inp = mx_plus(b, base, m->stage_memory[1] / 4);
        uint32_t e = mx_read(b, mx_add(b, MX_HEADER(b, map_base), tg));
        uint32_t t = MX_U(b, ShiftRightLogical, e, mx_const(b, 10));
        group = MX_U(b, BitwiseAnd, e, mx_const(b, 1023));
        uint32_t local = mx_id(b), zero = mx_const(b, 0);
        MX_BODY(b, CompositeConstruct, s->vec, local, group, zero, zero);
        MX_BODY(b, Store, s->local_wg, local);
        uint32_t src =
            mx_add(b, MX_HEADER(b, task_slice_base), MX_U(b, IMul, t, MX_HEADER(b, task_slice_words)));
        src = mx_add(b, src, MX_HEADER(b, task_out_word));
        mx_fill(s, cleared, lid, inp, src, (m->payload_bytes + 3) / 4);
    } else {
        group = mx_add(b, MX_HEADER(b, first), tg);
    }
    uint32_t leader = MX_CMP(b, IEqual, lid, mx_const(b, 0)), write = mx_id(b), done = mx_id(b);
    MX_BODY(b, SelectionMerge, done, 0);
    MX_BODY(b, BranchConditional, leader, write, done);
    MX_BODY(b, Label, write);
    MX_BODY(b, Store, mx_at(b, mx_plus(b, base, m->stage_memory[0] / 4)), group);
    if (m->has_task) MX_BODY(b, Store, mx_at(b, inp), group);
    MX_BODY(b, Branch, done);
    MX_BODY(b, Label, done);
    mx_barrier(b);
    s->ids[first_label].tail = done;
}

static inline void mx_guard(struct mx_builder* b, const struct mx_info* block, uint32_t counter) {
    const uint32_t* t = block->term;
    uint32_t n = mx_plus(b, mx_load(b, counter), 1);
    MX_BODY(b, Store, counter, n);
    uint32_t ok = MX_CMP(b, ULessThan, n, mx_const(b, NVK_MESH_EMU_LOOP_GUARD));
    uint32_t trip = mx_id(b);
    MX_BODY(b, LogicalNot, b->boolean, trip, ok);
    uint32_t cond = t[1];
    if (t[3] == block->head) {
        cond = mx_id(b);
        MX_BODY(b, LogicalNot, b->boolean, cond, t[1]);
    }
    uint32_t again = MX_CMP(b, LogicalAnd, cond, ok);
    trip = MX_CMP(b, LogicalAnd, cond, trip);
    // Avoid an atomic on healthy iterations. Both original successors now see tail
    // as their predecessor, including any loop-carried OpPhi.
    uint32_t flag = mx_id(b);
    MX_BODY(b, SelectionMerge, block->tail, 0);
    MX_BODY(b, BranchConditional, trip, flag, block->tail);
    MX_BODY(b, Label, flag);
    uint32_t addr = mx_at(b, mx_const(b, NVK_MESH_WORD(guard_tripped)));
    MX_BODY(b, AtomicOr, b->u32, mx_id(b), addr, mx_const(b, SpvScopeDevice), mx_const(b, 0), mx_const(b, 1));
    MX_BODY(b, Branch, block->tail);
    MX_BODY(b, Label, block->tail);
    MX_BODY(b, BranchConditional, again, block->head, block->merge);
}

static inline void mx_globals(struct mx_stage* s, const uint32_t* w, uint32_t set, uint32_t binding) {
    struct mx_builder* b = &s->b;
    uint32_t header[] = {SpvMagicNumber, 0x10300, w[2], 0, 0};
    mx_append(&b->pre, header, 5);
    for (const uint32_t* p = s->types; p < s->functions; p += mx_wc(p)) {
        if (mx_op(p) == SpvOpVariable && p[2] == s->stage) continue;
        mx_append(&b->types, p, mx_wc(p));
    }
    if (!s->vec) {
        s->vec = mx_id(b);
        MX_TYPE(b, TypeVector, s->vec, b->u32, 3);
    }
    if (!b->boolean) {
        b->boolean = mx_id(b);
        MX_TYPE(b, TypeBool, b->boolean);
    }
    mx_exchange(b, set, binding, 0);
    s->private_u32 = mx_ptr(b, SpvStorageClassPrivate, b->u32);
    s->base = mx_id(b);
    MX_TYPE(b, Variable, s->private_u32, s->base, SpvStorageClassPrivate);
    if (s->m->has_task) s->local_wg = mx_var(b, SpvStorageClassPrivate, s->vec);

    uint32_t extra[2], n = 0;
    if (!s->wg) {
        extra[n++] = s->wg = mx_var(b, SpvStorageClassInput, s->vec);
        MX_DEC(b, s->wg, SpvDecorationBuiltIn, SpvBuiltInWorkgroupId);
    }
    if (!s->lid) {
        extra[n++] = s->lid = mx_var(b, SpvStorageClassInput, b->u32);
        MX_DEC(b, s->lid, SpvDecorationBuiltIn, SpvBuiltInLocalInvocationIndex);
    }
    for (const uint32_t* p = w + 5; p < s->types; p += mx_wc(p)) {
        if ((mx_op(p) == SpvOpName || mx_op(p) == SpvOpDecorate) && p[1] == s->stage) continue;
        // Ryujinx declares Arithmetic for vertex lane emulation even on compute.
        // No arithmetic subgroup opcode can pass mx_result above.
        if (mx_op(p) == SpvOpCapability && p[1] == SpvCapabilityGroupNonUniformArithmetic) continue;
        if (p == s->entry) {
            uint32_t op = *p + (n << 16);
            mx_append(&b->pre, &op, 1);
            mx_append(&b->pre, p + 1, mx_wc(p) - 1);
            mx_append(&b->pre, extra, n);
        } else {
            mx_append(&b->pre, p, mx_wc(p));
        }
    }
}

static inline const char* mx_rewrite(struct mx_stage* s, const uint32_t* end) {
    struct mx_builder* b = &s->b;
    uint32_t fn = 0, label = 0, counter = 0;
    int first = 0;
    for (const uint32_t* p = s->functions; p < end; p += mx_wc(p)) {
        unsigned op = mx_op(p), wc = mx_wc(p);
        if (first && op != SpvOpVariable && op != SpvOpLine && op != SpvOpNoLine) {
            if (s->ids[fn].has_loop) {
                if (!s->counter_ptr) s->counter_ptr = mx_ptr(b, SpvStorageClassFunction, b->u32);
                counter = mx_id(b);
                MX_BODY(b, Variable, s->counter_ptr, counter, SpvStorageClassFunction, mx_const(b, 0));
            }
            if (fn == s->entry[2]) mx_prologue(s, label);
            first = 0;
        }
        if (op == SpvOpFunction) {
            fn = p[2];
            label = counter = 0;
        } else if (op == SpvOpLabel) {
            first = !label;
            label = p[1];
        } else if (mx_access(op) && p[3] == s->stage) {
            uint32_t idx = p[4];
            if (s->ids[idx].def[1] != b->u32) {
                idx = mx_id(b);
                MX_BODY(b, Bitcast, b->u32, idx, p[4]);
            }
            uint32_t safe = mx_min(b, idx, nvk_mesh_words(s->m) - 1);
            uint32_t at = mx_add(b, mx_load(b, s->base), safe);
            MX_BODY(b, AccessChain, b->ptr_word, p[2], b->xo, mx_const(b, 0), at);
            continue;
        } else if (s->local_wg && (mx_access(op) || op == SpvOpLoad) && p[3] == s->wg) {
            uint32_t prefix[] = {*p, mx_access(op) ? s->private_u32 : p[1], p[2], s->local_wg};
            mx_append(&b->body, prefix, 4);
            mx_append(&b->body, p + 4, wc - 4);
            continue;
        } else if (op == SpvOpControlBarrier || op == SpvOpMemoryBarrier) {
            uint32_t sem;
            if (!mx_literal(s, p[wc - 1], &sem)) return "mesh_barrier";
            sem |= SpvMemorySemanticsUniformMemoryMask;
            if (!(sem & 0x1e)) sem |= SpvMemorySemanticsAcquireReleaseMask;
            uint32_t upgraded = mx_const(b, sem);
            mx_append(&b->body, p, wc - 1);
            mx_append(&b->body, &upgraded, 1);
            continue;
        } else if (op == SpvOpPhi) {
            mx_append(&b->body, p, 3);
            for (unsigned k = 3; k < wc; k += 2) {
                uint32_t tail = s->ids[p[k + 1]].tail;
                uint32_t pair[] = {p[k], tail ? tail : p[k + 1]};
                mx_append(&b->body, pair, 2);
            }
            continue;
        } else if (s->ids[label].head && s->ids[label].term == p) {
            if (!counter) return "mesh_counter";
            mx_guard(b, &s->ids[label], counter);
            continue;
        } else if (s->m->kind == NVK_MESH_MS && (op == SpvOpFAdd || op == SpvOpFSub || op == SpvOpFMul) &&
                   !s->ids[p[2]].precise) {
            MX_DEC(b, p[2], SpvDecorationNoContraction);
        }
        mx_append(&b->body, p, wc);
    }
    return NULL;
}

// Input and output sizes are words. The caller owns the successful result (free).
// On refusal the input is untouched, *out == NULL and *out_words == 0.
static inline const char* s2a_spirv_mesh_stage(const uint32_t* w, size_t nw, const struct nvk_mesh_meta* m,
                                               uint32_t set, uint32_t binding, uint32_t** out,
                                               size_t* out_words) {
    if (!out || !out_words) return "mesh_output";
    *out = NULL;
    *out_words = 0;
    if (m && m->own_shared) return "mesh_own_shared";
    if (!nvk_mesh_valid(m)) return "mesh_meta";
    if (!w || nw < 5 || nw > MX_MAX_WORDS || w[0] != SpvMagicNumber || w[4] || w[1] < 0x10000 ||
        w[1] > 0x10300 || (w[1] & 255) || !w[3] || w[3] >= MX_MAX_BOUND)
        return "mesh_header";
    struct mx_stage s = {.m = m, .bound = w[3]};
    s.b.next = w[3];
    s.ids = calloc(s.bound, sizeof *s.ids);
    if (!s.ids) return "mesh_oom";
    const char* error = mx_inventory(&s, w, nw, set, binding);
    if (!error) error = mx_identify(&s);
    if (!error) error = mx_check_uses(&s, w + nw);
    if (!error) {
        mx_globals(&s, w, set, binding);
        error = mx_rewrite(&s, w + nw);
    }
    free(s.ids);
    return mx_finish(&s.b, error, out, out_words);
}
