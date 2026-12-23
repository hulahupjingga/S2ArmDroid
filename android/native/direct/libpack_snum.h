// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// DshVk emits a Float image without draw facts. For integer-coordinate fetches the
// guest registers carry bits (Spirv/Instructions.cs, ImageFetch). Retype the image
// and fetch together, then restore the old SSA value with a bitcast.
#pragma once
#include "../../../graphics/third_party/spirv_cross/spirv.h"

static uint8_t lp_snum_class(const struct s2a_libpack_gfx *gfx, unsigned nvn, int bank, uint32_t word) {
    if (!gfx || !gfx->sampled_numeric || gfx->reflect_only) return 0;
    uint8_t cls = 0;
    for (unsigned i = 0; i < gfx->sampled_numeric_count; i++) {
        const struct s2a_libpack_sampled_numeric *t = &gfx->sampled_numeric[i];
        if (t->stage != nvn || t->cbuf_slot != bank || t->handle != word) continue;
        if (cls || (t->cls != 2 && t->cls != 3)) return 0;
        cls = t->cls;
    }
    return cls;
}

struct snum_edit {
    const uint32_t *image;
    uint32_t var, value, new_image, new_value, new_vec;
    unsigned cls, sets, bindings, reads;
    int unsafe;
};
struct snum_id {
    const uint32_t *def;
    struct snum_edit *edit; // same owner for the variable and every derived opaque value
};

static const uint32_t *snum_decl(const struct snum_id *ids, uint32_t bound, uint32_t id, SpvOp op, unsigned wc) {
    const uint32_t *p = id < bound ? ids[id].def : NULL;
    return p && p[0] == (wc << 16 | op) ? p : NULL;
}

// Mark the entire chain before auditing uses, including uses earlier in the word
// stream (annotations and back edges). Descriptor arrays never match this shape.
static int snum_index(const uint32_t *w, size_t n, struct snum_id *ids, size_t *functions) {
    const uint32_t bound = w[3];
    for (size_t i = 5; i < n;) {
        const uint32_t *p = w + i;
        unsigned wc = p[0] >> 16, op = p[0] & 65535;
        if (!wc || wc > n - i) return 0;
        if (op == SpvOpFunction && !*functions) *functions = i;
        if (op == SpvOpTypeInt || op == SpvOpTypeFloat || op == SpvOpTypeVector || op == SpvOpTypeImage ||
            op == SpvOpTypeSampledImage || op == SpvOpTypePointer) {
            if (wc < 2 || !p[1] || p[1] >= bound || ids[p[1]].def) return 0;
            ids[p[1]].def = p;
        } else if (op == SpvOpVariable || op == SpvOpLoad || op == SpvOpImage) {
            if (wc < 4 || !p[2] || p[2] >= bound || ids[p[2]].def) return 0;
            struct snum_id *result = &ids[p[2]];
            result->def = p;
            if (op == SpvOpVariable && result->edit) {
                struct snum_edit *e = result->edit;
                const uint32_t *ptr = snum_decl(ids, bound, p[1], SpvOpTypePointer, 4);
                if (*functions || wc != 4 || p[3] != SpvStorageClassUniformConstant ||
                    !ptr || ptr[2] != SpvStorageClassUniformConstant) return 0;
                e->value = ptr[3];
                const uint32_t *sampled = snum_decl(ids, bound, e->value, SpvOpTypeSampledImage, 3);
                e->image = snum_decl(ids, bound, sampled ? sampled[2] : e->value, SpvOpTypeImage, 9);
                const uint32_t *img = e->image;
                const uint32_t *integer = img ? snum_decl(ids, bound, img[2], SpvOpTypeInt, 4) : NULL;
                // A sibling may already have the requested type. Keep all its uses intact.
                if (integer && integer[2] == 32 && integer[3] == e->cls - 2) {
                    result->edit = NULL;
                    e->var = 0;
                    i += wc;
                    continue;
                }
                const uint32_t *scalar = img ? snum_decl(ids, bound, img[2], SpvOpTypeFloat, 3) : NULL;
                if (!scalar || scalar[2] != 32 || img[4] != 0 || img[7] != 1 || img[8] != SpvImageFormatUnknown)
                    e->unsafe = 1;
            } else if (op != SpvOpVariable && p[3] < bound && ids[p[3]].edit) {
                struct snum_edit *e = ids[p[3]].edit;
                if (result->edit || !e->image || wc != 4 || !*functions ||
                    (op == SpvOpLoad ? p[3] != e->var || p[1] != e->value :
                     p[3] == e->var || e->value == e->image[1] || p[1] != e->image[1] ||
                     !ids[p[3]].def || (ids[p[3]].def[0] & 65535) != SpvOpLoad)) e->unsafe = 1;
                else result->edit = e;
            }
        }
        i += wc;
    }
    return *functions != 0;
}

// Only skip known literal operands. All operands of unfamiliar instructions are
// potential ID uses. A literal collision there can only decline specialization.
static int snum_literal(const uint32_t *p, unsigned op, unsigned j) {
    switch (op) {
    case SpvOpCapability: case SpvOpMemoryModel: case SpvOpExtension: return 1;
    case SpvOpName: case SpvOpMemberName: case SpvOpTypeFloat: case SpvOpTypeInt:
    case SpvOpExecutionMode: case SpvOpExtInstImport: return j > 1;
    case SpvOpTypeImage: case SpvOpTypeVector: case SpvOpTypeMatrix:
    case SpvOpConstant: case SpvOpSpecConstant: return j > 2;
    case SpvOpMemberDecorate: return j == 2 || j == 3 || (j == 4 && p[3] == SpvDecorationOffset);
    case SpvOpDecorate:
        return j == 2 || (j == 3 && (p[2] == SpvDecorationBinding || p[2] == SpvDecorationDescriptorSet ||
            p[2] == SpvDecorationLocation || p[2] == SpvDecorationArrayStride || p[2] == SpvDecorationBuiltIn));
    case SpvOpTypePointer: return j == 2;
    case SpvOpVariable: case SpvOpFunction: return j == 3;
    case SpvOpCompositeExtract: return j >= 4;
    case SpvOpCompositeInsert: case SpvOpVectorShuffle: return j >= 5;
    case SpvOpExtInst: return j == 4;
    case SpvOpImageFetch: case SpvOpImageSampleImplicitLod: case SpvOpImageSampleExplicitLod: return j == 5;
    default: return 0;
    }
}

static int snum_use(const struct snum_id *ids, uint32_t bound, const uint32_t *p,
                    unsigned op, unsigned wc, unsigned j, unsigned interface) {
    const struct snum_id *id = &ids[p[j]];
    struct snum_edit *e = id->edit;
    if (j == 2 && p == id->def) return 1;
    if (p[j] == e->var) {
        if (op == SpvOpName && wc >= 3 && j == 1) return 1;
        if (op == SpvOpEntryPoint && j >= interface) return 1;
        if (op == SpvOpDecorate && wc >= 3 && j == 1) {
            switch (p[2]) {
            case SpvDecorationDescriptorSet: return wc == 4 && !p[3] && ++e->sets == 1;
            case SpvDecorationBinding: return wc == 4 && ++e->bindings == 1;
            case SpvDecorationNonWritable: case SpvDecorationAliased:
            case SpvDecorationRestrict: case SpvDecorationCoherent: return wc == 3;
            default: return 0;
            }
        }
        return op == SpvOpLoad && j == 3 && ids[p[2]].edit == e;
    }
    if (j != 3) return 0;
    if (id->def[1] != e->image[1]) return op == SpvOpImage && ids[p[2]].edit == e;
    switch (op) {
    case SpvOpImageQuerySizeLod: return wc == 5;
    case SpvOpImageQuerySize: case SpvOpImageQueryLevels: case SpvOpImageQuerySamples: return wc == 4;
    case SpvOpImageFetch: {
        const uint32_t *v = snum_decl(ids, bound, p[1], SpvOpTypeVector, 4);
        if (wc < 5 || !p[2] || p[2] >= bound || !v || v[2] != e->image[2] || v[3] != 4) return 0;
        const unsigned allowed = SpvImageOperandsLodMask | SpvImageOperandsConstOffsetMask |
                                 SpvImageOperandsOffsetMask | SpvImageOperandsSampleMask;
        if (wc > 5 && ((p[5] & ~allowed) || wc != 6u + __builtin_popcount(p[5]))) return 0;
        return 1;
    }
    default: return 0;
    }
}

// Vulkan disallows duplicate non-aggregate types. Intern declarations against
// both the original module and previously emitted specializations.
struct snum_output { uint32_t *w, next; size_t n; };
static uint32_t snum_type(struct snum_output *out, const uint32_t *type) {
    unsigned wc = type[0] >> 16;
    for (size_t i = 5; i < out->n; i += out->w[i] >> 16)
        if (out->w[i] == type[0] && !memcmp(out->w + i + 2, type + 2, (wc-2) * 4)) return out->w[i+1];
    memcpy(out->w + out->n, type, wc * 4);
    out->w[out->n + 1] = out->next++;
    out->n += wc;
    return out->next - 1;
}

static void snum_declare(struct snum_output *out, struct snum_edit *e) {
    uint32_t scalar = snum_type(out, (uint32_t[]){4u<<16 | SpvOpTypeInt, 0, 32, e->cls == 3});
    uint32_t img[9];
    memcpy(img, e->image, sizeof img);
    img[2] = scalar;
    e->new_image = snum_type(out, img);
    e->new_value = e->value == img[1] ? e->new_image :
        snum_type(out, (uint32_t[]){3u<<16 | SpvOpTypeSampledImage, 0, e->new_image});
    e->new_vec = snum_type(out, (uint32_t[]){4u<<16 | SpvOpTypeVector, 0, scalar, 4});
    uint32_t ptr = snum_type(out, (uint32_t[]){4u<<16 | SpvOpTypePointer, 0, SpvStorageClassUniformConstant, e->new_value});
    uint32_t var[] = {4u<<16 | SpvOpVariable, ptr, e->var, SpvStorageClassUniformConstant};
    memcpy(out->w + out->n, var, sizeof var);
    out->n += 4;
}

static void lp_adapt_sampled_numeric(const struct lp_stage_contract *stage, uint8_t **spv, size_t *bytes) {
    const struct lp_spv_bindings *d = &stage->declared;
    const struct lp_emitted_bindings *b = &stage->emitted;
    if (d->overflow || d->uses_nonzero_set || b->count > LP_STAGE_BINDINGS) return;
    struct snum_edit edits[LP_STAGE_BINDINGS];
    unsigned count = 0;
    for (int i = 0; i < b->count; i++) {
        if (!b->entry[i].sampled_cls) continue;
        for (int j = 0; j < b->count; j++)
            if (j != i && b->entry[j].number == b->entry[i].number) return;
        uint32_t var = 0;
        for (int j = 0; j < d->count; j++) if (d->number[j] == b->entry[i].number) {
            if (var) return;
            var = d->var[j];
        }
        if (var) edits[count++] = (struct snum_edit){.var=var, .cls=b->entry[i].sampled_cls};
    }
    if (!count || *bytes < 20 || *bytes % 4 || *bytes > (4u << 20)) return;
    const uint32_t *w = (const uint32_t *)*spv;
    const uint32_t bound = w[3];
    if (w[0] != SpvMagicNumber || !bound || bound > (1u << 20)) return;
    struct snum_id *ids = calloc(bound, sizeof *ids);
    if (!ids) return;
    size_t n = *bytes / 4, functions = 0, fetches = 0;
    for (unsigned i = 0; i < count; i++) {
        uint32_t var = edits[i].var;
        if (var >= bound || ids[var].edit) goto done;
        ids[var].edit = &edits[i];
    }
    if (!snum_index(w, n, ids, &functions)) goto done;
    for (size_t i = 5; i < n;) {
        const uint32_t *p = w + i;
        unsigned op = p[0] & 65535, wc = p[0] >> 16, interface = 0;
        if (op == SpvOpEntryPoint) {
            if (wc < 4) goto done;
            const char *name = (const char *)(p + 3);
            const char *end = memchr(name, 0, (wc - 3) * 4);
            if (!end) goto done;
            interface = 4 + (unsigned)(end - name) / 4;
        }
        for (unsigned j = 1; j < wc; j++) {
            if (p[j] >= bound || !ids[p[j]].edit) continue;
            if (op == SpvOpEntryPoint && (j == 1 || (j >= 3 && j < interface))) continue;
            struct snum_edit *e = ids[p[j]].edit;
            if (e->unsafe || snum_literal(p, op, j)) continue;
            if (!snum_use(ids, bound, p, op, wc, j, interface)) e->unsafe = 1;
            else if (op == SpvOpImageFetch || (op >= SpvOpImageQuerySizeLod && op <= SpvOpImageQuerySamples)) {
                e->reads++;
                fetches += op == SpvOpImageFetch;
            }
        }
        i += wc;
    }
    unsigned active = 0;
    for (unsigned i = 0; i < count; i++) {
        const struct snum_edit *e = &edits[i];
        if (!e->var) continue;
        active++;
        if (e->unsafe || !e->image || !e->reads || e->sets != 1 || e->bindings != 1) goto done;
    }
    // Each changed variable moves after all original types, before the first
    // function. At most 4+9+3+4+4 new type words and four extra words per fetch.
    struct snum_output out = {.next=bound, .n=5};
    if (!active || bound + 5 * active + fetches > (1u << 20)) goto done;
    out.w = malloc((n + 24 * active + 4 * fetches) * 4);
    if (!out.w) goto done;
    memcpy(out.w, w, 20);
    for (size_t i = 5; i < n;) {
        const uint32_t *p = w + i;
        unsigned wc = p[0] >> 16, op = p[0] & 65535;
        if (i == functions)
            for (unsigned j = 0; j < count; j++) if (edits[j].var) snum_declare(&out, &edits[j]);
        i += wc;
        if (op == SpvOpVariable && ids[p[2]].edit) continue;
        uint32_t *dst = out.w + out.n;
        memcpy(dst, p, wc * 4);
        out.n += wc;
        if ((op == SpvOpLoad || op == SpvOpImage) && ids[p[2]].edit) {
            const struct snum_edit *e = ids[p[2]].edit;
            dst[1] = op == SpvOpLoad ? e->new_value : e->new_image;
        } else if (op == SpvOpImageFetch && wc >= 5 && p[3] < bound && ids[p[3]].edit) {
            dst[1] = ids[p[3]].edit->new_vec;
            dst[2] = out.next++;
            uint32_t cast[] = {4u<<16 | SpvOpBitcast, p[1], p[2], dst[2]};
            memcpy(out.w + out.n, cast, sizeof cast);
            out.n += 4;
        }
    }
    out.w[3] = out.next;
    free(*spv);
    *spv = (uint8_t *)out.w;
    *bytes = out.n * 4;
done:
    free(ids);
}
