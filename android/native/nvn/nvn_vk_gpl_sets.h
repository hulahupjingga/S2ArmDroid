// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
#pragma once

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "nvn_backend.h"

/* CANON_UBO8: Two-pass atomic per-stage SPIR-V descriptor-set & dense UBO
 * binding remapper for GPL independent sets (active ONLY when use_gpl &&
 * maxBoundDescriptorSets >= 4 && debug.s2a.nvk_gpl_stage_sets!=0, default 1):
 *   PRE stage (VS): non-UBO -> set 0 (orig binding), single UBO -> set 1 (dense 0..n-1)
 *   FS stage:       non-UBO -> set 2 (orig binding), single UBO -> set 3 (dense 0..n-1)
 *
 * Pass 1 validates SPIR-V decorations/types and ents[] read-only, recording both
 * DescriptorSet and Binding word indices and building an ascending dense UBO table.
 * Pass 2 commits SPIR-V copy patches and ents[i].{set,binding} updates only after
 * Pass 1 succeeds completely, guaranteeing zero half-mutation.
 *
 * Returns:
 *   1  = compliant & remapped (or trivially 0 bindings/0 descriptor vars)
 *   0  = cleanly skipped (nonzero input set, decoration group, collision, mismatch;
 *        zero bytes mutated in ents or SPIR-V)
 *  -2  = real host allocation failure (OOM; zero bytes mutated) */
enum {
    NVK_GPL_SETS_OOM  = -2,
    NVK_GPL_SETS_SKIP =  0,
    NVK_GPL_SETS_OK   =  1,
};

struct nvk_gpl_set_id {
    uint8_t kind;        /* 1=OpVariable, 2=OpTypePointer, 3=OpTypeStruct */
    uint8_t has_block;
    uint8_t has_bufblock;
    uint8_t n_set;
    uint8_t n_bind;
    uint32_t sc;
    uint32_t type_id;
    uint32_t set_val;
    uint32_t bind_val;
    size_t set_word_idx;
    size_t bind_word_idx;
};

struct nvk_gpl_set_patch {
    size_t word_idx;
    uint32_t new_val;
};

enum { NVK_GPL_MAX_ENTS = 64 };

static inline int nvn_vk_gpl_single_ubo(const nvn_gpu_layout_ent *e) {
    return e->cls == NVN_GPU_RES_UBO && e->count <= 1u;
}

// 整份程序装载前与单阶段实际改写共用这道检查。单 UBO 与其它资源的目标组不同。
static inline int nvn_vk_gpl_sets_layout_ok(const nvn_gpu_layout_ent *ents, uint32_t nent) {
    if (nent > NVK_GPL_MAX_ENTS || (nent && !ents)) return 0;
    for (uint32_t i = 0; i < nent; i++) {
        const nvn_gpu_layout_ent *e = &ents[i];
        if (e->set || e->src_kind == NVN_RB_TEXP || e->src_kind == NVN_RB_SAMPP) return 0;
        for (uint32_t j = 0; j < i; j++)
            if (ents[j].binding == e->binding && nvn_vk_gpl_single_ubo(&ents[j]) == nvn_vk_gpl_single_ubo(e))
                return 0;
    }
    return 1;
}

static inline int nvn_vk_gpl_sets_remap(int is_fs, const uint32_t *src_words, size_t nwords,
                                        nvn_gpu_layout_ent *ents, uint32_t nent,
                                        uint32_t **out_words, int *out_changed) {
    enum {
        SPV_MAGIC = 0x07230203u,
        SPV_OP_TYPE_STRUCT = 30u,
        SPV_OP_TYPE_POINTER = 32u,
        SPV_OP_FUNCTION = 54u,
        SPV_OP_VARIABLE = 59u,
        SPV_OP_DECORATE = 71u,
        SPV_OP_DECORATION_GROUP = 73u,
        SPV_OP_GROUP_DECORATE = 74u,
        SPV_OP_GROUP_MEMBER_DECORATE = 75u,
        SPV_OP_DECORATE_ID = 332u,
        SPV_OP_DECORATE_STRING = 5632u,
        SPV_SC_UNIFORM = 2u,
        SPV_DEC_BLOCK = 2u,
        SPV_DEC_BUFFER_BLOCK = 3u,
        SPV_DEC_BINDING = 33u,
        SPV_DEC_DESCRIPTOR_SET = 34u,
        MAX_PATCHES = 256u,
        MAX_ALLOC_BYTES = 16u * 1024u * 1024u,
    };

    if (out_words) *out_words = NULL;
    if (out_changed) *out_changed = 0;
    if (!src_words || nwords < 5u) return NVK_GPL_SETS_SKIP;
    if (src_words[0] != SPV_MAGIC) return NVK_GPL_SETS_SKIP;
    const uint32_t bound = src_words[3];
    if (bound == 0u || bound > (1u << 20)) return NVK_GPL_SETS_SKIP;
    if (!nvn_vk_gpl_sets_layout_ok(ents, nent)) return NVK_GPL_SETS_SKIP;

    const uint32_t set_nonubo = is_fs ? 2u : 0u;
    const uint32_t set_ubo    = is_fs ? 3u : 1u;

    uint8_t new_set[NVK_GPL_MAX_ENTS];
    uint16_t new_bind[NVK_GPL_MAX_ENTS];
    uint32_t ubo_orig[NVK_GPL_MAX_ENTS];
    uint32_t n_ubo = 0;
    for (uint32_t i = 0; i < nent; i++) {
        const int is_single_ubo = nvn_vk_gpl_single_ubo(&ents[i]);
        new_set[i] = (uint8_t)(is_single_ubo ? set_ubo : set_nonubo);
        new_bind[i] = ents[i].binding;
        if (is_single_ubo) ubo_orig[n_ubo++] = ents[i].binding;
    }

    const size_t tbl_bytes = (size_t)bound * sizeof(struct nvk_gpl_set_id);
    if (tbl_bytes > MAX_ALLOC_BYTES) return NVK_GPL_SETS_SKIP;
    struct nvk_gpl_set_id *ids = (struct nvk_gpl_set_id *)calloc(bound, sizeof *ids);
    if (!ids) return NVK_GPL_SETS_OOM;

    int ok = 1;
    int in_funcs = 0;
    for (size_t i = 5; i < nwords; ) {
        const uint32_t hdr = src_words[i];
        const uint32_t op = hdr & 0xffffu;
        const uint32_t wc = hdr >> 16;
        if (wc == 0u || wc > nwords - i) { ok = 0; break; }
        if (op == SPV_OP_FUNCTION) in_funcs = 1;
        if (!in_funcs) {
            if (op == SPV_OP_DECORATION_GROUP || op == SPV_OP_GROUP_DECORATE || op == SPV_OP_GROUP_MEMBER_DECORATE) {
                ok = 0; break;
            } else if (op == SPV_OP_DECORATE_ID || op == SPV_OP_DECORATE_STRING) {
                if (wc < 3u) { ok = 0; break; }
                const uint32_t dec = src_words[i + 2];
                if (dec == SPV_DEC_BINDING || dec == SPV_DEC_DESCRIPTOR_SET ||
                    dec == SPV_DEC_BLOCK || dec == SPV_DEC_BUFFER_BLOCK) {
                    ok = 0; break;
                }
            } else if (op == SPV_OP_DECORATE) {
                if (wc < 3u) { ok = 0; break; }
                const uint32_t tid = src_words[i + 1];
                const uint32_t dec = src_words[i + 2];
                if (tid == 0u || tid >= bound) { ok = 0; break; }
                if (dec == SPV_DEC_BLOCK) {
                    if (wc != 3u) { ok = 0; break; }
                    ids[tid].has_block = 1;
                } else if (dec == SPV_DEC_BUFFER_BLOCK) {
                    if (wc != 3u) { ok = 0; break; }
                    ids[tid].has_bufblock = 1;
                } else if (dec == SPV_DEC_DESCRIPTOR_SET) {
                    if (wc != 4u) { ok = 0; break; }
                    if (ids[tid].n_set < 2) ids[tid].n_set++;
                    ids[tid].set_val = src_words[i + 3];
                    ids[tid].set_word_idx = i + 3;
                } else if (dec == SPV_DEC_BINDING) {
                    if (wc != 4u) { ok = 0; break; }
                    if (ids[tid].n_bind < 2) ids[tid].n_bind++;
                    ids[tid].bind_val = src_words[i + 3];
                    ids[tid].bind_word_idx = i + 3;
                }
            } else if (op == SPV_OP_TYPE_STRUCT) {
                if (wc < 2u) { ok = 0; break; }
                const uint32_t rid = src_words[i + 1];
                if (rid == 0u || rid >= bound) { ok = 0; break; }
                ids[rid].kind = 3;
            } else if (op == SPV_OP_TYPE_POINTER) {
                if (wc != 4u) { ok = 0; break; }
                const uint32_t rid = src_words[i + 1];
                const uint32_t sc = src_words[i + 2];
                const uint32_t pty = src_words[i + 3];
                if (rid == 0u || rid >= bound) { ok = 0; break; }
                ids[rid].kind = 2;
                ids[rid].sc = sc;
                ids[rid].type_id = pty;
            } else if (op == SPV_OP_VARIABLE) {
                if (wc < 4u) { ok = 0; break; }
                const uint32_t ty = src_words[i + 1];
                const uint32_t rid = src_words[i + 2];
                const uint32_t sc = src_words[i + 3];
                if (rid == 0u || rid >= bound) { ok = 0; break; }
                ids[rid].kind = 1;
                ids[rid].sc = sc;
                ids[rid].type_id = ty;
            }
        }
        i += wc;
    }

    if (!ok) {
        free(ids);
        return NVK_GPL_SETS_SKIP;
    }

    /* Pass 1b: include any SPIR-V single-UBO block bindings into ubo_orig[], then sort ascending -> dense 0..n_ubo-1. */
    for (uint32_t id = 1; id < bound; id++) {
        const struct nvk_gpl_set_id *x = &ids[id];
        if (!x->n_set && !x->n_bind) continue;
        if (x->n_set != 1 || x->n_bind != 1 || x->kind != 1 || x->set_val != 0u || x->bind_val > UINT16_MAX) {
            ok = 0; break;
        }
        int is_ubo_block = 0;
        if (x->sc == SPV_SC_UNIFORM && x->type_id > 0u && x->type_id < bound) {
            const struct nvk_gpl_set_id *ptr = &ids[x->type_id];
            if (ptr->kind == 2 && ptr->sc == SPV_SC_UNIFORM && ptr->type_id > 0u && ptr->type_id < bound) {
                const struct nvk_gpl_set_id *stty = &ids[ptr->type_id];
                if (stty->kind == 3 && stty->has_block && !stty->has_bufblock)
                    is_ubo_block = 1;
            }
        }
        if (is_ubo_block) {
            uint32_t k = 0;
            for (; k < n_ubo; k++) if (ubo_orig[k] == x->bind_val) break;
            if (k == n_ubo) {
                if (n_ubo >= NVK_GPL_MAX_ENTS) { ok = 0; break; }
                ubo_orig[n_ubo++] = x->bind_val;
            }
        }
    }
    if (!ok) {
        free(ids);
        return NVK_GPL_SETS_SKIP;
    }
    for (uint32_t i = 1; i < n_ubo; i++) {
        const uint32_t v = ubo_orig[i];
        uint32_t j = i;
        while (j > 0u && ubo_orig[j - 1u] > v) {
            ubo_orig[j] = ubo_orig[j - 1u];
            j--;
        }
        ubo_orig[j] = v;
    }
    for (uint32_t i = 0; i < nent; i++) {
        if (new_set[i] != set_ubo) continue;
        uint32_t k = 0;
        for (; k < n_ubo; k++) if (ubo_orig[k] == ents[i].binding) break;
        if (k == n_ubo) { free(ids); return NVK_GPL_SETS_SKIP; }
        new_bind[i] = (uint16_t)k;
    }

    struct nvk_gpl_set_patch patches[MAX_PATCHES];
    uint32_t npatches = 0;
    uint32_t seen_key[MAX_PATCHES]; /* (want_set << 16) | want_bind */
    uint32_t nseen = 0;

    for (uint32_t id = 1; id < bound; id++) {
        const struct nvk_gpl_set_id *x = &ids[id];
        if (!x->n_set && !x->n_bind) continue;
        int is_ubo_block = 0;
        if (x->sc == SPV_SC_UNIFORM && x->type_id > 0u && x->type_id < bound) {
            const struct nvk_gpl_set_id *ptr = &ids[x->type_id];
            if (ptr->kind == 2 && ptr->sc == SPV_SC_UNIFORM && ptr->type_id > 0u && ptr->type_id < bound) {
                const struct nvk_gpl_set_id *stty = &ids[ptr->type_id];
                if (stty->kind == 3 && stty->has_block && !stty->has_bufblock)
                    is_ubo_block = 1;
            }
        }
        const uint32_t want_set = is_ubo_block ? set_ubo : set_nonubo;
        uint32_t want_bind = x->bind_val;
        if (is_ubo_block) {
            uint32_t k = 0;
            for (; k < n_ubo; k++) if (ubo_orig[k] == x->bind_val) break;
            if (k == n_ubo) { ok = 0; break; }
            want_bind = k;
        }
        const uint32_t sk = (want_set << 16) | want_bind;
        for (uint32_t k = 0; k < nseen; k++) {
            if (seen_key[k] == sk) { ok = 0; break; }
        }
        if (!ok) break;
        if (nseen >= MAX_PATCHES) { ok = 0; break; }
        seen_key[nseen++] = sk;

        /* Cross-check against sh->ents[] by original binding: target set & dense binding must match. */
        for (uint32_t ei = 0; ei < nent; ei++) {
            if (ents[ei].binding == x->bind_val) {
                if (new_set[ei] != want_set || new_bind[ei] != want_bind) { ok = 0; break; }
            }
        }
        if (!ok) break;

        if (x->set_val != want_set) {
            if (npatches >= MAX_PATCHES) { ok = 0; break; }
            patches[npatches++] = (struct nvk_gpl_set_patch){ x->set_word_idx, want_set };
        }
        if (x->bind_val != want_bind) {
            if (npatches >= MAX_PATCHES) { ok = 0; break; }
            patches[npatches++] = (struct nvk_gpl_set_patch){ x->bind_word_idx, want_bind };
        }
    }
    free(ids);
    if (!ok) return NVK_GPL_SETS_SKIP;

    /* Pass 2: atomic commit (allocate SPIR-V copy before mutating ents[]). */
    if (npatches > 0u) {
        uint32_t *copy = (uint32_t *)malloc(nwords * sizeof(uint32_t));
        if (!copy) return NVK_GPL_SETS_OOM;
        memcpy(copy, src_words, nwords * sizeof(uint32_t));
        for (uint32_t k = 0; k < npatches; k++)
            copy[patches[k].word_idx] = patches[k].new_val;
        if (out_words) *out_words = copy;
        else free(copy);
    }
    int ent_changed = 0;
    for (uint32_t i = 0; i < nent; i++) {
        if (ents[i].set != new_set[i] || ents[i].binding != new_bind[i]) {
            ents[i].set = new_set[i];
            ents[i].binding = new_bind[i];
            ent_changed = 1;
        }
    }
    if (out_changed) *out_changed = (npatches > 0u || ent_changed);
    return NVK_GPL_SETS_OK;
}
