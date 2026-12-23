// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned allocations, fail_at;
#define calloc(n, size) (++allocations == fail_at ? NULL : calloc((n), (size)))
#define malloc(size) (++allocations == fail_at ? NULL : malloc(size))
#include "nvn_vk_spirv_mem2reg.h"
#undef malloc
#undef calloc

#define OP(n, op) (((n) << 16) | (op))
#define LEN(a) (sizeof(a) / sizeof((a)[0]))
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); exit(1); } } while (0)
#define PUT(...) append(m, (const uint32_t[]){__VA_ARGS__}, LEN(((const uint32_t[]){__VA_ARGS__})))
#define VAR(x) OP(4, 59), PTR, x, 7
#define ST(x, v) OP(3, 62), x, v
#define LD(x, v) OP(4, 61), INT, x, v
#define LABEL(x) OP(2, 248), x
#define BR(x) OP(2, 249), x
#define END OP(1, 253), OP(1, 56)

enum { VOID = 10, BOOL, INT, PTR, FN, MAIN, YES, A, B, VEC, PAIR, GLSL,
       ENTRY = 30, LEFT, RIGHT, MERGE, HEAD, CONT, BODY, X = 40, Y, Z, R = 50, S, T, U };
typedef struct { uint32_t w[1024]; size_t n; } Module;
static void append(Module *m, const uint32_t *p, size_t n) {
    CHECK(n <= LEN(m->w) - m->n);
    memcpy(m->w + m->n, p, n * 4);
    m->n += n;
}

static void preamble(Module *m, uint32_t capability) {
    m->n = 0;
    PUT(0x07230203, 0x10300, 0, 256, 0, OP(2, 17), 1);
    if (capability) PUT(OP(2, 17), capability);
    PUT(OP(6, 11), GLSL, 0x4c534c47, 0x6474732e, 0x3035342e, 0,
        OP(3, 14), 0, 1, OP(5, 15), 5, MAIN, 0x6e69616d, 0,
        OP(6, 16), MAIN, 17, 1, 1, 1);
}

static void start(Module *m) {
    preamble(m, 0);
}

static void types(Module *m) {
    PUT(OP(2, 19), VOID, OP(2, 20), BOOL, OP(4, 21), INT, 32, 1, OP(4, 32), PTR, 7, INT,
        OP(3, 33), FN, VOID, OP(3, 41), BOOL, YES, OP(4, 43), INT, A, 1,
        OP(4, 43), INT, B, X, OP(4, 23), VEC, INT, 2, OP(5, 44), VEC, PAIR, A, B);
}

static void locals(Module *m, unsigned padding) {
    PUT(OP(5, 54), VOID, MAIN, 0, FN, LABEL(ENTRY));
    // Initialized locals count towards the threshold but must survive verbatim.
    for (unsigned i = 0; i < padding; i++) PUT(OP(5, 59), PTR, 100 + i, 7, A);
}

static void body(Module *m, unsigned padding) {
    types(m);
    locals(m, padding);
}

#define expect(in, want, count) verify((in), (want), (count), __LINE__)
static void verify(const Module *in, const Module *want, int count, int line) {
    uint32_t *out = NULL;
    size_t nw = 0;
    int got = nvn_vk_spirv_mem2reg(in->w, in->n, &out, &nw);
    if (got != count) fprintf(stderr, "line %d: expected %d promoted locals, got %d\n", line, count, got);
    CHECK(got == count);
    if (count) {
        CHECK(out && nw == want->n && !memcmp(out, want->w, nw * 4));
    } else {
        CHECK(!out && !nw);
    }
    free(out);
}

static void straight_line(void) {
    Module in, want, *m = &in;
    start(m);
    PUT(OP(3, 5), X, 'x', OP(3, 5), R, 'r', OP(3, 5), U, 'u');
    body(m, 15);
    PUT(VAR(X), VAR(Y), VAR(Z), ST(X, A), LD(R, X), LD(S, X), ST(Y, S), LD(T, Y),
        ST(X, B), LD(60, X), OP(5, 128), INT, U, R, T, OP(5, 128), INT, 61, S, 60, END);
    m = &want;
    start(m);
    PUT(OP(3, 5), U, 'u');
    body(m, 15);
    PUT(OP(5, 128), INT, U, A, A, OP(5, 128), INT, 61, A, B, END);
    expect(&in, &want, 3);
}

#define DIAMOND OP(3, 247), MERGE, 0, OP(4, 250), YES, LEFT, RIGHT
#define LOOP OP(4, 246), MERGE, CONT, 0, OP(4, 250), YES, BODY, MERGE
static void control_flow(void) {
    Module in, want, *m = &in;
    start(m);
    body(m, 15);
    want = in;
    // The entry store dominates both arms and the merge. A then-only
    // store and a pair of competing stores must stay in memory.
    PUT(VAR(X), VAR(Y), VAR(Z), ST(X, B), DIAMOND,
        LABEL(LEFT), LD(R, X), ST(Y, R), ST(Z, A), BR(MERGE),
        LABEL(RIGHT), LD(S, X), ST(Z, S), BR(MERGE),
        LABEL(MERGE), OP(7, 245), INT, T, R, LEFT, S, RIGHT,
        LD(60, X), LD(61, Y), LD(62, Z), OP(5, 128), INT, U, T, 60, END);
    m = &want;
    PUT(VAR(Y), VAR(Z), DIAMOND,
        LABEL(LEFT), ST(Y, B), ST(Z, A), BR(MERGE),
        LABEL(RIGHT), ST(Z, B), BR(MERGE),
        LABEL(MERGE), OP(7, 245), INT, T, B, LEFT, B, RIGHT,
        LD(61, Y), LD(62, Z), OP(5, 128), INT, U, T, B, END);
    expect(&in, &want, 1);

    m = &in;
    start(m);
    body(m, 15);
    want = in;
    PUT(VAR(X), VAR(Y), ST(X, A), BR(HEAD), LABEL(HEAD), LD(R, Y), ST(Y, B), LOOP,
        LABEL(BODY), LD(S, X), OP(5, 128), INT, T, R, S, BR(CONT),
        LABEL(CONT), BR(HEAD), LABEL(MERGE), END);
    m = &want;
    PUT(VAR(Y), BR(HEAD), LABEL(HEAD), LD(R, Y), ST(Y, B), LOOP,
        LABEL(BODY), OP(5, 128), INT, T, R, A, BR(CONT),
        LABEL(CONT), BR(HEAD), LABEL(MERGE), END);
    expect(&in, &want, 1);

    m = &in;
    start(m);
    body(m, 15);
    want = in;
    // X has an unreachable load. Even a same-block pair (Z) in dead
    // code is outside the proof. Y in the entry block still forwards.
    PUT(VAR(X), VAR(Y), VAR(Z), ST(X, A), ST(Y, B), LD(S, Y), BR(MERGE),
        LABEL(LEFT), LD(R, X), ST(Z, B), LD(T, Z), BR(MERGE), LABEL(MERGE), END);
    m = &want;
    PUT(VAR(X), VAR(Z), ST(X, A), BR(MERGE), LABEL(LEFT), LD(R, X),
        ST(Z, B), LD(T, Z), BR(MERGE), LABEL(MERGE), END);
    expect(&in, &want, 1);

    m = &in;
    start(m);
    body(m, 15);
    want = in;
    // A non-entry store strictly dominates its successor, but not the merge.
    PUT(VAR(X), DIAMOND, LABEL(LEFT), ST(X, B), BR(BODY),
        LABEL(BODY), LD(R, X), BR(MERGE), LABEL(RIGHT), BR(MERGE),
        LABEL(MERGE), OP(7, 245), INT, S, R, BODY, A, RIGHT, END);
    m = &want;
    PUT(DIAMOND, LABEL(LEFT), BR(BODY), LABEL(BODY), BR(MERGE), LABEL(RIGHT), BR(MERGE),
        LABEL(MERGE), OP(7, 245), INT, S, B, BODY, A, RIGHT, END);
    expect(&in, &want, 1);
}

static void surviving_uses(void) {
    Module in, want, *m = &in;
    start(m);
    PUT(OP(3, 71), R, 0);  // RelaxedPrecision pins X and its load.
    body(m, 15);
    want = in;
    PUT(VAR(X), VAR(Y), ST(X, A), LD(R, X), ST(Y, R), LD(S, Y), OP(5, 128), INT, T, R, S, END);
    m = &want;
    PUT(VAR(X), ST(X, A), LD(R, X), OP(5, 128), INT, T, R, R, END);
    expect(&in, &want, 1);

    // A store THROUGH a loaded pointer must survive with its pointer rewritten.
    m = &in;
    preamble(m, 4441);  // VariablePointersStorageBuffer
    PUT(OP(3, 71), 70, 2, OP(5, 72), 70, 0, 35, 0,
        OP(4, 71), 74, 34, 0, OP(4, 71), 74, 33, 0);
    types(m);
    PUT(OP(3, 30), 70, INT, OP(4, 32), 71, 12, 70, OP(4, 32), 72, 12, INT,
        OP(4, 32), 73, 7, 72, OP(4, 59), 71, 74, 12, OP(4, 43), INT, 75, 0);
    locals(m, 15);
    want = in;
    PUT(OP(4, 59), 73, X, 7, OP(5, 65), 72, 76, 74, 75, ST(X, 76),
        OP(4, 61), 72, R, X, ST(R, B), END);
    m = &want;
    PUT(OP(5, 65), 72, 76, 74, 75, ST(76, B), END);
    expect(&in, &want, 1);
}

static void volatile_member(void) {
    Module in, want, *m = &in;
    start(m);
    PUT(OP(4, 72), 70, 0, 21);  // Volatile on a nested member
    types(m);
    PUT(OP(3, 30), 70, INT, OP(4, 28), 71, 70, A, OP(3, 30), 72, 71,
        OP(4, 32), 73, 7, 72, OP(3, 46), 72, 74);
    locals(m, 15);
    want = in;
    PUT(OP(4, 59), 73, X, 7, VAR(Y), ST(X, 74), OP(4, 61), 72, R, X, ST(Y, A), LD(S, Y), END);
    m = &want;
    PUT(OP(4, 59), 73, X, 7, ST(X, 74), OP(4, 61), 72, R, X, END);
    expect(&in, &want, 1);
}

static void reject_unsafe(void) {
    Module in, *m = &in;
#define KEEP(...) do { start(m); body(m, 15); PUT(__VA_ARGS__, END); expect(m, NULL, 0); } while (0)
    KEEP(VAR(X), LD(R, X), ST(X, A));
    KEEP(VAR(X), LD(R, X));
    KEEP(VAR(X), ST(X, R), LD(R, X));  // corrupt replacement cycle
    KEEP(VAR(X), ST(X, A), BR(HEAD), LABEL(HEAD), LD(R, X), LOOP,
         LABEL(BODY), ST(X, B), BR(CONT), LABEL(CONT), BR(HEAD), LABEL(MERGE));
    KEEP(VAR(X), BR(HEAD), LABEL(HEAD), LD(R, X), LOOP,
         LABEL(BODY), ST(X, B), BR(CONT), LABEL(CONT), BR(HEAD), LABEL(MERGE));
    KEEP(VAR(X), DIAMOND, LABEL(LEFT), ST(X, A), BR(MERGE), LABEL(RIGHT), BR(MERGE),
         LABEL(MERGE), LD(R, X));
    KEEP(VAR(X), ST(X, A), OP(4, 61), BOOL, R, X);
    KEEP(VAR(X), ST(X, YES), LD(R, X));
    KEEP(VAR(X), OP(4, 62), X, B, 1, LD(R, X));
    KEEP(VAR(X), ST(X, B), OP(5, 61), INT, R, X, 1);
    KEEP(VAR(X), ST(X, B), OP(6, 61), INT, R, X, 3, 4);
    KEEP(OP(5, 59), PTR, X, 7, B, ST(X, A), LD(R, X));
#define ESCAPE(...) KEEP(VAR(X), ST(X, A), LD(R, X), __VA_ARGS__)
    ESCAPE(OP(5, 57), VOID, S, 90, X);
    ESCAPE(OP(5, 65), PTR, S, X, A);
    ESCAPE(OP(5, 66), PTR, S, X, B);
    ESCAPE(OP(5, 67), PTR, S, X, A);
    ESCAPE(OP(3, 63), 100, X);
    ESCAPE(OP(4, 64), X, 100, A);
    ESCAPE(OP(4, 83), PTR, S, X);
    ESCAPE(OP(5, 245), PTR, S, X, ENTRY);
    ESCAPE(OP(6, 169), PTR, S, YES, X, 100);
    ESCAPE(OP(6, 12), INT, S, GLSL, 5, X);
    ESCAPE(ST(100, X));
    ESCAPE(OP(3, 65000), X, A);
    ESCAPE(OP(3, 65000), B, R);
    ESCAPE(OP(6, 12), INT, S, 90, 1, R);
    ESCAPE(OP(1, 56), OP(5, 54), VOID, 90, 0, FN, LABEL(LEFT), LD(S, X));
#undef ESCAPE
#undef KEEP
#define PIN(...) do { start(m); PUT(__VA_ARGS__); body(m, 15); \
    PUT(VAR(X), ST(X, A), LD(R, X), END); expect(m, NULL, 0); } while (0)
    PIN(OP(3, 71), X, 0);
    PIN(OP(3, 71), R, 42);
    PIN(OP(3, 71), R, 0);
    PIN(OP(4, 332), X, 46, A);
    PIN(OP(4, 5632), R, 5635, 's');
    PIN(OP(4, 72), X, 0, 0);
    PIN(OP(2, 73), 88, OP(3, 74), 88, R);
    PIN(OP(2, 73), 88, OP(4, 75), 88, X, 0);
#undef PIN
}

static void literals(void) {
    Module in, want, *m = &in;
    // Result %1 collides with LocalSize, OpConstant, composite indices,
    // shuffle selectors and a switch case.
    start(m);
    body(m, 15);
    want = in;
#define USES(v) OP(5, 81), INT, S, PAIR, 1, OP(6, 82), VEC, T, v, PAIR, 1, \
    OP(7, 79), VEC, U, T, PAIR, 1, 0, OP(3, 247), MERGE, 0, OP(5, 251), v, RIGHT, 1, LEFT, \
    LABEL(LEFT), BR(MERGE), LABEL(RIGHT), BR(MERGE), LABEL(MERGE), END
    PUT(VAR(X), OP(5, 62), X, B, 2, 4, OP(6, 61), INT, 1, X, 2, 4, USES(1));
    m = &want;
    PUT(USES(B));
    expect(&in, &want, 1);
#undef USES
    m = &in;
    preamble(m, 11);  // Int64
    PUT(OP(4, 21), 90, 64, 0, OP(5, 43), 90, 91, R, X);
    body(m, 15);
    want = in;
#define SWITCH64 OP(3, 247), MERGE, 0, OP(6, 251), 91, RIGHT, R, X, LEFT, LABEL(LEFT)
    PUT(VAR(X), ST(X, A), SWITCH64, LD(R, X), OP(5, 128), INT, S, R, R, BR(MERGE),
        LABEL(RIGHT), BR(MERGE), LABEL(MERGE), END);
    m = &want;
    PUT(SWITCH64, OP(5, 128), INT, S, A, A, BR(MERGE), LABEL(RIGHT), BR(MERGE), LABEL(MERGE), END);
    expect(&in, &want, 1);
#undef SWITCH64
}

// Isolate the binary grammar from the type system. 0 = literal or result,
// 1 = rewritable reference, 2 = pinned reference. Include both Copy masks.
static void operand_layouts(void) {
    m2r_id ids[256] = {0};
    ids[GLSL].aux = 1;
#define ROLES(pattern, ...) do { \
    const uint32_t p[] = {__VA_ARGS__}; \
    uint8_t r[LEN(p)] = {0}; \
    CHECK(LEN(p) == sizeof(pattern) && LEN(p) == p[0] >> 16); \
    m2r_operands(ids, LEN(ids), p, r); \
    for (size_t i = 1; i < LEN(p); i++) CHECK(r[i] == pattern[i - 1] - '0'); \
} while (0)
    ROLES("200", OP(4, 8), 90, 2, 2);
    ROLES("200", OP(4, 71), 90, 33, 2);
    ROLES("202", OP(4, 332), 90, 46, 2);
    ROLES("0020", OP(5, 3), 2, 2, 90, 's');
    ROLES("200", OP(4, 6), 90, 2, 'x');
    ROLES("20222", OP(6, 331), MAIN, 38, 2, 2, 2);
    ROLES("000", OP(4, 50), INT, S, 2);
    ROLES("00201", OP(6, 12), INT, S, GLSL, 2, 2);
    ROLES("001101", OP(7, 88), INT, T, 91, 2, 2, 2);
    ROLES("0011101", OP(8, 96), INT, U, 91, 2, 2, 2, 2);
    ROLES("11101", OP(6, 99), 91, 2, 2, 2, 2);
    ROLES("110000", OP(7, 63), 100, 101, 2, 2, 2, 2);
    ROLES("1110000", OP(8, 64), 100, 101, 2, 2, 2, 2, 2);
    ROLES("00100", OP(6, 61), INT, 60, 100, 2, 2);
    ROLES("1100", OP(5, 62), 101, 2, 2, 2);
    ROLES("00101", OP(6, 349), INT, 61, A, 2, 2);
    ROLES("1100", OP(5, 246), MERGE, CONT, 8, 2);
    ROLES("10", OP(3, 247), MERGE, 2);
    ROLES("11100", OP(6, 250), YES, LEFT, RIGHT, 2, 2);
#undef ROLES
}

static void boundaries(void) {
    Module in, *m = &in;
    start(m);
    body(m, 14);
    PUT(VAR(X), ST(X, B), LD(R, X), END);
    allocations = 0;
    expect(m, NULL, 0);
    CHECK(!allocations);
    start(m);
    body(m, 15);
    PUT(VAR(X), ST(X, A), LD(R, X), END);
    for (size_t i = 0; i < in.n; i++) {
        uint32_t *out = NULL;
        size_t n = 0;
        CHECK(!nvn_vk_spirv_mem2reg(in.w, i, &out, &n) && !out && !n);
    }
    in.w[0] = 0;
    allocations = 0;
    expect(m, NULL, 0);
    CHECK(!allocations);
    in.w[0] = 0x07230203;
    const uint32_t bad[] = {0, 1, 7, 16, 0x10000, 0x3003f, 0xffffffff, 0xffff0000};
    for (size_t i = 0; i < in.n; i++) {
        for (size_t j = 0; j < LEN(bad); j++) {
            Module tmp = in;
            tmp.w[i] = bad[j];
            uint32_t *out = NULL;
            size_t n = 0;
            int rc = nvn_vk_spirv_mem2reg(tmp.w, tmp.n, &out, &n);
            CHECK(rc >= 0 && (rc ? out != NULL && n < tmp.n : out == NULL && n == 0));
            free(out);
        }
    }
    // OOM 注入：任一分配失败返回 <0、不泄出缓冲，调用方可原样保留原 SPIR-V 交驱动
    start(m);
    body(m, 15);
    PUT(VAR(X), ST(X, A), OP(3, 247), MERGE, 0, OP(4, 250), YES, LEFT, RIGHT,
        LABEL(LEFT), LD(R, X), BR(MERGE), LABEL(RIGHT), LD(S, X), BR(MERGE), LABEL(MERGE), END);
    allocations = 0;
    fail_at = 0;
    uint32_t *ok_out = NULL;
    size_t ok_n = 0;
    CHECK(nvn_vk_spirv_mem2reg(in.w, in.n, &ok_out, &ok_n) == 1 && ok_out && ok_n < in.n);
    free(ok_out);
    const unsigned total_allocs = allocations;
    CHECK(total_allocs > 0);
    for (unsigned k = 1; k <= total_allocs; k++) {
        allocations = 0;
        fail_at = k;
        uint32_t *oom_out = NULL;
        size_t oom_n = 0;
        CHECK(nvn_vk_spirv_mem2reg(in.w, in.n, &oom_out, &oom_n) < 0 && !oom_out && !oom_n);
    }
    fail_at = 0;
}

int main(void) {
    straight_line();
    control_flow();
    surviving_uses();
    volatile_member();
    reject_unsafe();
    literals();
    operand_layouts();
    boundaries();
    puts("PASS: SPIR-V Function mem2reg");
    return 0;
}
