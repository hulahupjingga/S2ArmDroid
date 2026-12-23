// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// Exercise the public pack -> program -> decoded VS path. %32 and %33 share
// an Input pointer. Only %32 changes. Literal 32 also occurs in several places.
#include "../../graphics/third_party/spirv_cross/GLSL.std.450.h"

enum vin_case {
    VIN_OK, VIN_CALL, VIN_COPY, VIN_ALIAS, VIN_FORWARD, VIN_EXT_ARG, VIN_COMPONENT, VIN_FLAT,
    VIN_BAD_INDEX, VIN_BAD_PTR, VIN_BAD_LOAD, VIN_BAD_ID, VIN_DUPLICATE, VIN_NO_ENTRY,
    VIN_WRONG_STAGE, VIN_BAD_NAME, VIN_SWITCH_TARGET, VIN_UNKNOWN_OP, VIN_TRUNCATED
};

static size_t vin_vertex(uint32_t *spv, unsigned src, unsigned lanes, enum vin_case mode) {
    size_t at = 0;
    const uint32_t header[] = {SpvMagicNumber, 0x00010300, 0, 64, 0};
    wr(spv, header, sizeof header, &at);
#define INST(op, ...) do { const uint32_t args[] = {__VA_ARGS__}; \
    wr32(spv, ((1u + sizeof args / sizeof *args) << 16) | SpvOp##op, &at); \
    wr(spv, args, sizeof args, &at); } while (0)
    INST(Capability, SpvCapabilityShader);
    INST(Capability, SpvCapabilityGroupNonUniform);
    INST(Capability, SpvCapabilityDenormFlushToZero);
    wr32(spv, (7u << 16) | SpvOpExtension, &at);
    wr(spv, "SPV_KHR_float_controls\0", 24, &at);
    INST(ExtInstImport, 9, 0x4c534c47, 0x6474732e, 0x3035342e, 0);
    INST(MemoryModel, SpvAddressingModelLogical, SpvMemoryModelGLSL450);
    INST(EntryPoint, mode == VIN_WRONG_STAGE ? SpvExecutionModelTessellationControl : SpvExecutionModelVertex,
         30, 0x6e69616d, 0, 33, 34, mode == VIN_NO_ENTRY ? 55 : 32);
    INST(ExecutionMode, 30, SpvExecutionModeDenormFlushToZero, 32);
    INST(Name, 32, 0x61616161, mode == VIN_BAD_NAME ? 0x62626262 : 32);
    INST(Decorate, 34, SpvDecorationBuiltIn, SpvBuiltInVertexIndex);
    INST(Decorate, 32, SpvDecorationLocation, 0);
    INST(Decorate, 33, SpvDecorationLocation, mode == VIN_DUPLICATE ? 0 : 31);
    if (mode == VIN_COMPONENT) INST(Decorate, 32, SpvDecorationComponent, 0);
    if (mode == VIN_FLAT) INST(Decorate, 32, SpvDecorationFlat);
    INST(TypeVoid, 1);
    INST(TypeFunction, 2, 1);
    if (src) INST(TypeInt, 3, 32, src == 2);
    else INST(TypeFloat, 3, 32);
    unsigned value = lanes == 1 ? 3 : 4;
    if (lanes > 1) INST(TypeVector, 4, 3, lanes);
    if (!src) INST(TypeInt, 5, 32, 1);
    INST(TypeBool, 6);
    if (lanes > 1) INST(TypePointer, 7, SpvStorageClassInput, 3);
    INST(TypePointer, 8, SpvStorageClassInput, value);
    INST(Constant, src ? 3 : 5, 10, mode == VIN_BAD_INDEX ? lanes : lanes - 1);
    INST(Constant, src ? 3 : 5, 11, 3);
    if (mode == VIN_CALL) INST(TypeFunction, 13, 1, 8);
    if (mode == VIN_COPY) INST(TypePointer, 14, SpvStorageClassFunction, value);
    if (!src) INST(TypePointer, 16, SpvStorageClassInput, 5);
    INST(Variable, !src ? 16 : lanes > 1 ? 7 : 8, 34, SpvStorageClassInput);
    INST(Variable, 8, 32, SpvStorageClassInput);
    INST(Variable, 8, 33, SpvStorageClassInput);
    INST(Function, 1, 30, 0, 2);
    INST(Label, 31);
    if (mode == VIN_COPY) INST(Variable, 14, 15, SpvStorageClassFunction);
    INST(GroupNonUniformElect, 6, 35, 11);
    INST(Load, mode == VIN_BAD_LOAD ? 3 : value, mode == VIN_BAD_ID ? 64 : 36, 32);
    INST(Load, value, 37, 33);
    INST(Load, src ? 3 : 5, 54, 34);
    INST(CopyObject, value, 38, 36);
    if (lanes > 1) {
        if (mode == VIN_FORWARD) INST(CopyObject, 7, 39, 40);
        INST(AccessChain, mode == VIN_BAD_PTR ? 8 : 7, 40, 32, 10);
        INST(Load, 3, 41, 40);
        INST(CopyObject, src ? 3 : 5, 12, 10);
        INST(InBoundsAccessChain, 7, 42, 32, 12);
        INST(Load, 3, 43, 42);
        if (!src) INST(Bitcast, 5, 48, 43);
        if (!src) INST(ExtInst, 3, 44, 9, GLSLstd450InverseSqrt, mode == VIN_EXT_ARG ? 42 : 41);
        if (mode == VIN_CALL) INST(FunctionCall, 1, 45, 46, 32);
        if (mode == VIN_COPY) INST(CopyMemory, 15, 32);
        if (mode == VIN_ALIAS) INST(CopyObject, 7, 47, 42);
    }
    // SpirvGenerator.cs emits S32 selectors. The literal collides with
    // the changed pointer, which is forbidden in the adjacent label slot.
    INST(SelectionMerge, 53, SpvSelectionControlMaskNone);
    INST(Switch, 10, 53, 32, mode == VIN_SWITCH_TARGET ? 32 : 52);
    INST(Label, 52);
    INST(Branch, 53);
    INST(Label, 53);
    if (mode == VIN_UNKNOWN_OP) wr32(spv, (1u << 16) | 65535, &at);
    wr32(spv, (1u << 16) | SpvOpReturn, &at);
    wr32(spv, ((mode == VIN_TRUNCATED ? 2u : 1u) << 16) | SpvOpFunctionEnd, &at);
    if (mode == VIN_CALL) {
        INST(Function, 1, 46, 0, 13);
        INST(FunctionParameter, 8, 49);
        INST(Label, 50);
        wr32(spv, (1u << 16) | SpvOpReturn, &at);
        wr32(spv, (1u << 16) | SpvOpFunctionEnd, &at);
    }
#undef INST
    return at;
}

// Verify a typed load followed immediately by a cast restoring the old ID
// and type. Check downstream users and the sibling variable independently.
static int vin_check(const uint32_t *w, size_t n, unsigned src, unsigned dst, unsigned lanes) {
    uint32_t scalar = 0, vector = 0, ptr = 0, component = 0;
    int builtin = 0, shared = 0, adapted = 0, sibling = 0, copied = 0, sibling_load = 0, direct_load = 0;
    int access = 0, in_bounds = 0, first = 0, second = 0, downstream = 0;
    const unsigned value = lanes == 1 ? 3 : 4;
    for (size_t i = 5; i < n;) {
        const uint32_t *p = w + i;
        unsigned wc = *p >> 16, op = *p & 65535;
        if (!wc || wc > n - i) return 0;
        if ((!dst && op == SpvOpTypeFloat && wc == 3 && p[2] == 32) ||
            (dst && op == SpvOpTypeInt && wc == 4 && p[2] == 32 && p[3] == dst - 1)) {
            if (scalar) return 0;
            scalar = p[1];
            if (lanes == 1) vector = scalar;
        }
        if (op == SpvOpTypeVector && wc == 4 && p[2] == scalar && p[3] == lanes) {
            if (vector) return 0;
            vector = p[1];
        }
        if (op == SpvOpTypePointer && wc == 4 && p[2] == SpvStorageClassInput) {
            if (p[3] == scalar) component = p[1];
            if (p[3] == vector) ptr = p[1];
            if (p[1] == 8 && p[3] == value) shared++;
        }
        if (op == SpvOpVariable && wc == 4 && p[3] == SpvStorageClassInput) {
            if (p[2] == 32 && ptr && p[1] == ptr) adapted++;
            if (p[2] == 33 && p[1] == 8) sibling++;
        }
        if (op == SpvOpCopyObject && wc == 4 && p[1] == value && p[2] == 38 && p[3] == 36) copied++;
        if (op == SpvOpLoad && wc == 4) {
            if (p[3] == 34 && p[1] == (src ? 3 : 5) && p[2] == 54) builtin++;
            else if (p[3] == 33 && p[1] == value && p[2] == 37) sibling_load++;
            else {
                unsigned direct = p[3] == 32;
                if (n - i < 8 || p[1] != (direct ? vector : scalar) || p[2] < 64 || p[2] >= w[3] ||
                    p[4] != ((4u << 16) | SpvOpBitcast) || p[5] != (direct ? value : 3) || p[7] != p[2]) return 0;
                if (direct && p[6] == 36) direct_load++;
                if (p[3] == 40 && p[6] == 41) first++;
                if (p[3] == 42 && p[6] == 43) second++;
            }
        }
        if (wc == 5 && p[1] == component && component && p[3] == 32) {
            if (op == SpvOpAccessChain && p[2] == 40 && p[4] == 10) access++;
            if (op == SpvOpInBoundsAccessChain && p[2] == 42 && p[4] == 12) in_bounds++;
        }
        if (op == SpvOpBitcast && wc == 4 && p[1] == 5 && p[2] == 48 && p[3] == 43) downstream++;
        i += wc;
    }
    if (builtin != 1 || shared != 1 || adapted != 1 || sibling != 1 || copied != 1 || sibling_load != 1 || direct_load != 1) return 0;
    return lanes == 1 || (access == 1 && in_bounds == 1 && first == 1 && second == 1 && downstream == !src);
}

static void vertex_adapt_test(const char *root) {
    const char meta[] = "{\"stage\":\"vs\",\"dm_ctl\":\"0123456789abcdef\",\"bindings\":[],"
                        "\"vertex_inputs\":[{\"location\":0},{\"location\":31}]}";
    snprintf(g_dir, sizeof g_dir, "%s/vin-adapt", root);
    if (mkdir(g_dir, 0700)) { CHECK(0, "make vertex adapt fixture"); return; }
    for (unsigned src = 0; src < 3; src++) for (unsigned dst = 0; dst < 3; dst++) for (unsigned lanes = 1; lanes <= 4; lanes++) {
        uint32_t vs[256];
        size_t bytes = vin_vertex(vs, src, lanes, VIN_OK);
        char why[192] = "";
        uint8_t *json = NULL; size_t len = 0;
        struct s2a_libpack_gfx gfx = {.attr_types_valid = 1, .attr_types = ((uint64_t)src << 62) | dst};
        int rc = c0_program(&gfx, meta, vs, bytes, PS_JSON, libpack_frag_spv, sizeof libpack_frag_spv, &json, &len, why, sizeof why);
        struct fd_program parsed = {0};
        int decoded = rc == S2A_LIBPACK_HIT && !nvn_vk_program_parse_graphics(json, len, &parsed, why, sizeof why);
        if (!decoded) printf("vin %u -> %u x%u: %s\n", src, dst, lanes, why);
        CHECK(decoded, "vin: valid input shape accepted");
        if (decoded) {
            const struct fd_stage *v = &parsed.stage[0];
            CHECK(v->attr_mask == 0x80000001u, "vin: both input locations retained");
            if (src == dst) CHECK(v->spirv_bytes == bytes && !memcmp(vs, v->spirv, bytes), "vin: matching VS unchanged");
            else CHECK(vin_check((const uint32_t *)v->spirv, v->spirv_bytes / 4, src, dst, lanes),
                       "vin: adapted load restores SSA id and type, sibling unchanged");
            nvn_vk_program_free(&parsed);
        }
        free(json);
    }
    static const char *const rejects[] = {NULL, "vin: pointer call", "vin: copy memory", "vin: component alias",
        "vin: forward alias", "vin: extension pointer", "vin: Component", "vin: Flat", "vin: invalid index",
        "vin: wrong component pointer", "vin: load type", "vin: result ID", "vin: duplicate location",
        "vin: missing interface", "vin: not vertex", "vin: bad name", "vin: switch label", "vin: unknown opcode", "vin: truncated instruction"};
    _Static_assert(sizeof rejects / sizeof *rejects == VIN_TRUNCATED + 1, "name every refusal");
    for (int mode = VIN_CALL; mode <= VIN_TRUNCATED; mode++) {
        uint32_t vs[256];
        size_t bytes = vin_vertex(vs, 0, 4, mode);
        char why[192] = "";
        uint8_t *json = NULL; size_t len = 0;
        struct s2a_libpack_gfx gfx = {.attr_types_valid = 1, .attr_types = 1};
        int rc = c0_program(&gfx, meta, vs, bytes, PS_JSON, libpack_frag_spv, sizeof libpack_frag_spv, &json, &len, why, sizeof why);
        CHECK(rc == S2A_LIBPACK_REJECT && !json && !len && strstr(why, "vertex_input_type") &&
              (mode == VIN_TRUNCATED || (strstr(why, "location 0") && strstr(why, "float") && strstr(why, "uint"))), rejects[mode]);
        free(json);
    }
    // glslang VS with two UBOs, an SSBO, an image fetch and a Position block.
    const uint64_t types[] = {0, 1u << 2, 2u << 6, (1u << 2) | (2u << 6), (1u << 2) | (1u << 6), 3u << 2, 1u << 2};
    for (unsigned i = 0; i < sizeof types / sizeof *types; i++) {
        char why[192] = "";
        uint8_t *json = NULL; size_t len = 0;
        struct s2a_libpack_gfx gfx = {.attr_types_valid = i != 6, .attr_types = types[i]};
        int rc = c0_program(&gfx, VS_JSON, libpack_vert_spv, sizeof libpack_vert_spv, PS_JSON, libpack_frag_spv,
                            sizeof libpack_frag_spv, &json, &len, why, sizeof why);
        struct fd_program parsed = {0};
        int decoded = rc == S2A_LIBPACK_HIT && !nvn_vk_program_parse_graphics(json, len, &parsed, why, sizeof why);
        CHECK(decoded, "vin: UBO, SSBO and image fetch retained");
        if (decoded) {
            const struct fd_stage *v = &parsed.stage[0];
            if (!i || i >= 5) CHECK(v->spirv_bytes == sizeof libpack_vert_spv && !memcmp(v->spirv, libpack_vert_spv, v->spirv_bytes),
                                    "vin: matching, unknown or absent facts leave VS unchanged");
            else CHECK(v->spirv_bytes > sizeof libpack_vert_spv, "vin: shared input pointer specialized");
            nvn_vk_program_free(&parsed);
        }
        free(json);
    }
    char path[sizeof g_dir + 16];
    snprintf(path, sizeof path, "%s/lib.idx", g_dir); unlink(path);
    snprintf(path, sizeof path, "%s/lib.000.pak", g_dir); unlink(path);
    rmdir(g_dir);
    snprintf(g_dir, sizeof g_dir, "%s", root);
}
