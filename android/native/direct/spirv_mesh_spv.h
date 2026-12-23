// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
#pragma once
#include <stdlib.h>
#include <string.h>
#include "../../../graphics/third_party/spirv_cross/spirv.h"
#include "spirv_mesh_xo.h"

// Separate streams let the body request constants and decorations without a size pass.
// All streams have a hard ceiling and a sticky error. Publish only a complete module.
enum { MX_MAX_WORDS = 1 << 21, MX_MAX_BOUND = 1 << 20 };
struct mx_stream {
    uint32_t* w;
    size_t n, cap;
    int failed;
};
struct mx_builder {
    struct mx_stream pre, decorations, types, body;
    uint32_t next, u32, boolean, xo, ptr_word;
    struct {
        uint32_t value, id;
    } constants[256];
    size_t nconstants;
};

static inline void mx_append(struct mx_stream* s, const uint32_t* src, size_t n) {
    if (s->failed || !n) return;
    if (n > MX_MAX_WORDS - s->n) {
        s->failed = 1;
        return;
    }
    if (s->n + n > s->cap) {
        size_t cap = s->cap ? s->cap : 128;
        while (cap < s->n + n)
            cap *= 2;
        uint32_t* p = realloc(s->w, cap * sizeof *p);
        if (!p) {
            s->failed = 1;
            return;
        }
        s->w = p;
        s->cap = cap;
    }
    memcpy(s->w + s->n, src, n * sizeof *src);
    s->n += n;
}

#define MX_OP(stream, op, ...)                                 \
    do {                                                       \
        uint32_t mx_inst_[] = {SpvOp##op, __VA_ARGS__};        \
        size_t mx_count_ = sizeof mx_inst_ / sizeof *mx_inst_; \
        mx_inst_[0] |= (uint32_t)mx_count_ << 16;              \
        mx_append(&(stream), mx_inst_, mx_count_);             \
    } while (0)
#define MX_BODY(b, op, ...) MX_OP((b)->body, op, __VA_ARGS__)
#define MX_TYPE(b, op, ...) MX_OP((b)->types, op, __VA_ARGS__)
#define MX_DEC(b, ...) MX_OP((b)->decorations, Decorate, __VA_ARGS__)

static inline uint32_t mx_id(struct mx_builder* b) {
    if (b->next >= MX_MAX_BOUND) {
        b->body.failed = 1;
        return 0;
    }
    return b->next++;
}

static inline uint32_t mx_const(struct mx_builder* b, uint32_t v) {
    for (size_t i = 0; i < b->nconstants; ++i)
        if (b->constants[i].value == v) return b->constants[i].id;
    uint32_t id = mx_id(b);
    MX_TYPE(b, Constant, b->u32, id, v);
    if (b->nconstants < sizeof b->constants / sizeof *b->constants) {
        b->constants[b->nconstants].value = v;
        b->constants[b->nconstants++].id = id;
    }
    return id;
}

static inline uint32_t mx_ptr(struct mx_builder* b, uint32_t sc, uint32_t type) {
    uint32_t id = mx_id(b);
    MX_TYPE(b, TypePointer, id, sc, type);
    return id;
}

static inline uint32_t mx_var(struct mx_builder* b, uint32_t sc, uint32_t type) {
    uint32_t id = mx_id(b);
    MX_TYPE(b, Variable, mx_ptr(b, sc, type), id, sc);
    return id;
}

static inline void mx_exchange(struct mx_builder* b, uint32_t set, uint32_t binding, int readonly) {
    uint32_t array = mx_id(b), block = mx_id(b);
    MX_TYPE(b, TypeRuntimeArray, array, b->u32);
    MX_TYPE(b, TypeStruct, block, array);
    MX_DEC(b, array, SpvDecorationArrayStride, 4);
    MX_DEC(b, block, SpvDecorationBlock);
    MX_OP(b->decorations, MemberDecorate, block, 0, SpvDecorationOffset, 0);
    b->ptr_word = mx_ptr(b, SpvStorageClassStorageBuffer, b->u32);
    b->xo = mx_var(b, SpvStorageClassStorageBuffer, block);
    MX_DEC(b, b->xo, SpvDecorationDescriptorSet, set);
    MX_DEC(b, b->xo, SpvDecorationBinding, binding);
    MX_DEC(b, b->xo, readonly ? SpvDecorationNonWritable : SpvDecorationCoherent);
}

static inline uint32_t mx_bin(struct mx_builder* b, SpvOp op, uint32_t type, uint32_t x, uint32_t y) {
    uint32_t id = mx_id(b);
    uint32_t words[] = {(5u << 16) | (uint32_t)op, type, id, x, y};
    mx_append(&b->body, words, 5);
    return id;
}
#define MX_U(b, op, x, y) mx_bin(b, SpvOp##op, (b)->u32, x, y)
#define MX_CMP(b, op, x, y) mx_bin(b, SpvOp##op, (b)->boolean, x, y)
static inline uint32_t mx_add(struct mx_builder* b, uint32_t a, uint32_t c) {
    return MX_U(b, IAdd, a, c);
}
static inline uint32_t mx_plus(struct mx_builder* b, uint32_t a, uint32_t v) {
    return v ? mx_add(b, a, mx_const(b, v)) : a;
}
static inline uint32_t mx_min(struct mx_builder* b, uint32_t x, uint32_t limit) {
    uint32_t id = mx_id(b), y = mx_const(b, limit);
    MX_BODY(b, Select, b->u32, id, MX_CMP(b, ULessThan, x, y), x, y);
    return id;
}
static inline uint32_t mx_at(struct mx_builder* b, uint32_t index) {
    uint32_t id = mx_id(b);
    MX_BODY(b, AccessChain, b->ptr_word, id, b->xo, mx_const(b, 0), index);
    return id;
}
static inline uint32_t mx_load(struct mx_builder* b, uint32_t ptr) {
    uint32_t id = mx_id(b);
    MX_BODY(b, Load, b->u32, id, ptr);
    return id;
}
static inline uint32_t mx_read(struct mx_builder* b, uint32_t index) {
    return mx_load(b, mx_at(b, index));
}
#define MX_HEADER(b, field) mx_read(b, mx_const(b, NVK_MESH_WORD(field)))

static inline const char* mx_finish(struct mx_builder* b, const char* error, uint32_t** out, size_t* nw) {
    if (!error) {
        mx_append(&b->pre, b->decorations.w, b->decorations.n);
        mx_append(&b->pre, b->types.w, b->types.n);
        mx_append(&b->pre, b->body.w, b->body.n);
        if (b->pre.failed || b->decorations.failed || b->types.failed || b->body.failed)
            error = "mesh_oom_or_limit";
    }
    if (!error) {
        b->pre.w[3] = b->next;
        *out = b->pre.w;
        *nw = b->pre.n;
    } else {
        free(b->pre.w);
    }
    free(b->decorations.w);
    free(b->types.w);
    free(b->body.w);
    return error;
}
