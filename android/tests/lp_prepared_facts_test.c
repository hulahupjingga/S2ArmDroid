// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// Exercise the actual prepared publication and clone guards with independent request facts.
#ifndef LP_PREPARED_SHADER_SOURCE
#define LP_PREPARED_SHADER_SOURCE "../native/gfx_plat/nvk_shader.c"
#endif
#include LP_PREPARED_SHADER_SOURCE
#include "libpack_snum_cases.h"

static unsigned failures;
#define EXPECT(condition, ...) do { if (!(condition)) { \
    failures++; fprintf(stderr, "FAIL: " __VA_ARGS__); fputc('\n', stderr); \
} } while (0)

int lp_prepared_test_equal(const struct rp_prog *seed, const struct rp_prog *clone) {
    if (!clone) return 0;
    const struct entry *a = (const struct entry *)seed, *b = (const struct entry *)clone;
    struct rp_prog expected;
    memcpy(&expected, seed, sizeof expected);
    memcpy(expected.identity, clone->identity, sizeof expected.identity);
    return !memcmp(&expected, clone, sizeof expected) &&
        a->outputs_unknown == b->outputs_unknown &&
        a->outputs.components == b->outputs.components &&
        a->outputs.uint_locations == b->outputs.uint_locations &&
        a->outputs.sint_locations == b->outputs.sint_locations;
}

static void rejected(struct lp_memo *memo, struct lp_prepare *q, const char *what) {
    struct entry *clone = lp_prepared_clone(memo->prepared, q);
    EXPECT(!clone, "prepared rejects %s", what);
    entry_free(clone);
}

// 计算程序的出库版：分离表第 0 槽（字 90、cbuf 2）的纹素缓冲，声明类 × 事实类逐格核；图形阶段名的同坐标事实不算数。
static void compute_library_numeric(void) {
    static const char *const formats[] = {"R32Float", "R32Uint", "R32Sint"};
    for (unsigned declared = 0; declared < 3; declared++) for (unsigned fact = 0; fact < 3; fact++) {
        struct entry *e = calloc(1, sizeof *e);
        if (!e) { failures++; return; }
        e->prog.is_compute = 1; e->prog.lib_sourced = 1; e->prog.nent[0] = 1;
        e->prog.ent[0][0] = (nvn_gpu_layout_ent){.cls=NVN_GPU_RES_TBUF, .src_kind=NVN_RB_TBUF, .src_reg=128, .src_reg2=UINT16_MAX, .count=1};
        e->prog.dtt[0][0] = NVN_TEXTURE_TARGET_BUFFER + 1;
        e->prog.dcls[0][0] = (uint8_t)declared;
        struct s2a_compile_texture_src t = {.stage="vs", .handle=90, .cbuf_slot=2, .sampler_type="buffer", .format=formats[fact], .is_buffer=1, .separate=1, .array_length=1};
        EXPECT(lib_sampled_numeric(e, &t, 1) == -1 && !e->numeric_checked, "compute ignores a same-slot fact of another stage");
        t.stage = "cs";
        const int rc = lib_sampled_numeric(e, &t, 1);
        EXPECT(rc == (declared == fact) && e->numeric_checked == (declared == fact), "compute declared %u fact %s -> %d", declared, formats[fact], rc);
        // 存储图像（c2 图像槽 1 = 字 74）同样核；声明了具体格式的、图形阶段的不看
        e->numeric_checked = 0;
        e->prog.ent[0][0] = (nvn_gpu_layout_ent){.cls=NVN_GPU_RES_IMAGE_TBUF, .src_kind=NVN_RB_IMG, .src_reg=1, .count=1};
        EXPECT(lib_sampled_numeric(e, &t, 1) == -1, "compute storage image without a fact is unproven");
        t.handle = 74; t.cbuf_slot = -1;
        EXPECT(lib_sampled_numeric(e, &t, 1) == (declared == fact), "compute storage image declared %u fact %s", declared, formats[fact]);
        e->numeric_checked = 0; e->prog.difmt[0][0] = 33;
        EXPECT(lib_sampled_numeric(e, &t, 1) == 1, "explicit storage format is left to the dispatch view");
        e->numeric_checked = 0; e->prog.difmt[0][0] = 0; e->prog.is_compute = 0;
        EXPECT(lib_sampled_numeric(e, &t, 1) == 1, "graphics storage image is not checked");
        // 前一项证不出，后一项证出不符照样拒
        e->numeric_checked = 0; e->prog.is_compute = 1; e->prog.nent[0] = 2;
        e->prog.ent[0][1] = e->prog.ent[0][0]; e->prog.dtt[0][1] = e->prog.dtt[0][0]; e->prog.dcls[0][1] = e->prog.dcls[0][0];
        e->prog.ent[0][0].src_reg = 2;
        EXPECT(lib_sampled_numeric(e, &t, 1) == (declared == fact ? -1 : 0), "an unproven entry does not hide a later mismatch");
        free(e);
    }
}

// Same shader, source, slot and target. Only format differs. The same canonical
// encoder feeds disk lookup and the reflected-slot fact cache.
static void sampled_cache_keys(void) {
    const char *formats[] = {"R32Float", "R32Uint", "R32Sint"};
    uint8_t disk[3][32], selected[3][32], encoded[S2A_INPUT_IDENTITY_MAX];
    uint32_t mask[4] = {1};
    struct s2a_compile_graphics_src gfx = {0};
    struct s2a_compile_texture_src tex[32];
    for (unsigned i = 0; i < 32; i++) tex[i] = (struct s2a_compile_texture_src){
        .stage="vs", .handle=8+2*i, .cbuf_slot=-1, .sampler_type="2d", .format=formats[0],
        .normalized=1, .array_length=1};
    struct s2a_input_identity id = {.direct_abi=1, .translator_closure="test", .stage_mask=1,
        .source_present=1, .source_code_bytes={64}, .source_control_bytes={16},
        .gfx=&gfx, .textures=tex, .texture_count=32};
    char dir[] = "/tmp/s2a-sample-cache.XXXXXX";
    if (!mkdtemp(dir)) { failures++; return; }
    for (unsigned i = 0; i < 3; i++) {
        tex[0].format = formats[i];
        size_t n = 0;
        EXPECT(!s2a_input_identity_encode(&id, encoded, sizeof encoded, &n), "encode %s", formats[i]);
        sha256(encoded, n, disk[i]);
        EXPECT(fact_cache_hash(&id, mask, selected[i]), "fact key %s", formats[i]);
        for (unsigned j = 0; j < i; j++) {
            EXPECT(memcmp(disk[j], disk[i], 32), "separate disk keys %u/%u", j, i);
            EXPECT(memcmp(selected[j], selected[i], 32), "separate used-slot fact keys %u/%u", j, i);
        }
        EXPECT(!s2a_program_cache_store(dir, disk[i], (const uint8_t *)formats[i], strlen(formats[i]), NULL, 0),
               "store %s disk marker", formats[i]);
    }
    for (unsigned i = 0; i < 3; i++) {
        uint8_t *bytes = NULL;
        size_t len = 0;
        EXPECT(!s2a_program_cache_load(dir, disk[i], &bytes, &len, NULL, NULL, 0) &&
               len == strlen(formats[i]) && !memcmp(bytes, formats[i], len), "read %s disk marker", formats[i]);
        free(bytes);
        char hex[65], path[192];
        s2a_sha256_hex(disk[i], hex);
        snprintf(path, sizeof path, "%s/%s.program", dir, hex);
        unlink(path);
    }
    rmdir(dir);
    struct s2a_libpack_sampled_numeric facts[32];
    EXPECT(lp_sampled_facts(tex, 32, facts) == 1 && facts[0].stage == 0 && facts[0].handle == 8 &&
           facts[0].cbuf_slot == -1 && facts[0].cls == 3, "project only known integer facts");
    tex[1].handle = 8;
    EXPECT(!lp_sampled_facts(tex, 32, facts), "conflicting Float and Sint do not specialize a coordinate");
}

// libpack_vk_test verifies byte identity on refusal. Feed those same declarations
// through the real image index and final graphics admission check.
static void sampled_refusals(struct facts *f) {
    f->ntex = 1;
    f->tex[0] = (struct s2a_compile_texture_src){.stage="fs", .handle=8, .cbuf_slot=-1, .format="R32Uint"};
    for (enum snum_case mode = SN_IMPLICIT; mode < SN_COUNT; mode++) {
        uint32_t spv[320];
        struct fd_stage stage = {.spirv=(uint8_t *)spv, .spirv_bytes=snum_fragment(spv, mode)};
        struct entry e = {0};
        e.prog.lib_sourced = 1;
        e.prog.nent[1] = 1;
        e.prog.ent[1][0] = (nvn_gpu_layout_ent){.src_kind=NVN_RB_TEX, .count=1};
        sampled_decl(&stage, 0, 4, &e.prog.dtt[1][0], &e.prog.dcls[1][0], NULL);
        EXPECT(!lib_sampled_numeric_ok(&e, f) && !e.numeric_checked, "strict sampled refusal %d", mode);
        free(stage.images);
    }
}

int lp_prepared_facts_test(void) {
    sampled_cache_keys();
    // 同一个程序换任意一个池，原来固化的数组长度和上界都不能复用。
    struct lp_memo pool = {.tex_n = 77, .samp_n = 5}, ordinary = {0};
    struct s2a_libpack_gfx gfx = {.texture_array_length = 77, .sampler_array_length = 5};
    EXPECT(lp_memo_pool_matches(&pool, &gfx), "两种池长相同可复用");
    gfx.texture_array_length++;
    EXPECT(!lp_memo_pool_matches(&pool, &gfx), "贴图池换长必须重新特化");
    gfx.texture_array_length--;
    gfx.sampler_array_length++;
    EXPECT(!lp_memo_pool_matches(&pool, &gfx), "采样器池换长必须重新特化");
    EXPECT(lp_memo_pool_matches(&ordinary, &gfx), "不依赖整池数组时沿用模块");
    static const char *const formats[] = {"R8Unorm", "R8Uint", "R16Sint"};
    static const char *const same_class[] = {"Unknown", "R16Uint", "R8Sint"};
    static const uint8_t c1[256] = {0x12, 0x34}, other_c1[256] = {0x12, 0x56};
    struct work_snap *s = calloc(1, sizeof *s);
    if (!s) return 2;
    compute_library_numeric();
    sampled_refusals(&s->f);
    s->nst = 2;
    s->epoch = g_progs_epoch;
    s->views[0].c1 = c1;
    s->views[0].c1_bytes = sizeof c1;
    s->f.ntex = 1;
    struct s2a_compile_texture_src *t = &s->f.tex[0];
    const struct s2a_compile_texture_src valid = {
        .stage="fs", .handle=8, .cbuf_slot=-1, .sampler_type="2d", .normalized=1, .array_length=1,
    };
    uint8_t keys[6][8] = {{1}, {2}};
    struct lp_prepare variants[3] = {0};
    for (unsigned cls = 0; cls < 3; cls++) {
        struct entry *seed = calloc(1, sizeof *seed);
        if (!seed) { free(s); return 2; }
        prog_c1_take(&seed->prog, 0, c1, sizeof c1);
        seed->prog.lib_sourced = 1;
        seed->prog.nent[1] = 1;
        seed->prog.ent[1][0] = (nvn_gpu_layout_ent){.src_kind=NVN_RB_TEX, .count=1, .cls=NVN_GPU_RES_TEX_SAMP};
        seed->prog.dtt[1][0] = NVN_TEXTURE_TARGET_2D + 1;
        seed->prog.dcls[1][0] = cls ? cls : 3; // Float 的声明码是 3，整数声明码为 1 / 2。
        seed->outputs = (struct s2a_frag_outputs){.components=0xfff, .uint_locations=2, .sint_locations=4};
        seed->outputs_unknown = cls == 2;
        *t = valid;
        t->format = formats[cls];
        EXPECT(lib_sampled_numeric_ok(seed, &s->f) && seed->numeric_checked, "seed admits class %u", cls);
        struct lp_prepare q = {.snap=s, .options.fixed=1};
        struct s2a_libpack_sampled_numeric fact = {.stage=1, .handle=8, .cbuf_slot=-1, .cls=cls+1};
        gfx.sampled_numeric = cls ? &fact : NULL;
        gfx.sampled_numeric_count = cls != 0;
        lp_memo_key(q.memo_key, keys, 3, LIBPACK_ALIGNED, &gfx);
        lp_prepare_source_key(&q, NULL);
        EXPECT(!lp_memo_get_locked(q.memo_key, &s->pc), "cold memo for numeric class %u", cls);
        for (unsigned j = 0; j < cls; j++)
            EXPECT(memcmp(variants[j].source_key, q.source_key, 32), "source key separates %u from %u", cls, j);
        variants[cls] = q;
        struct lp_memo *memo = lp_memo_put_locked(q.memo_key, &s->pc, (const uint8_t *)"{}", 2);
        if (!memo) { entry_free(seed); free(s); return 2; }
        q.revision = memo->revision;
        lp_prepared_publish(&q, seed);
        EXPECT(memo->prepared && seed->prepared == memo->prepared, "seed publishes class %u", cls);

        t->format = same_class[cls];
        s->identity[0]++;
        struct entry *clone = lp_prepared_clone(memo->prepared, &q);
        EXPECT(clone && lp_prepared_test_equal(&seed->prog, &clone->prog) && !clone->numeric_checked &&
               lib_sampled_numeric_ok(clone, &s->f) && clone->numeric_checked,
               "prepared reuses same numeric class %s -> %s", formats[cls], same_class[cls]);
        entry_free(clone);
        for (unsigned next = 0; next < 3; next++) {
            if (next == cls) continue;
            t->format = formats[next];
            clone = lp_prepared_clone(memo->prepared, &q);
            EXPECT(!clone, "prepared rejects cross-class %s -> %s", formats[cls], formats[next]);
            entry_free(clone);
            struct entry cold = {.prog=seed->prog};
            EXPECT(!lib_sampled_numeric_ok(&cold, &s->f) && !cold.numeric_checked,
                   "cold LibPack rejects cross-class %s -> %s", formats[cls], formats[next]);
        }
        t->format = formats[cls];
        t->sampler_type = "3d"; rejected(memo, &q, "sampler_type");
        t->sampler_type = "2d";
        t->normalized = 0; rejected(memo, &q, "unnormalized texture");
        t->normalized = 1;
        t->separate = 1; rejected(memo, &q, "separate texture");
        t->separate = 0;
        t->is_buffer = 1; rejected(memo, &q, "texel buffer");
        t->is_buffer = 0;
        t->array_length = 2; rejected(memo, &q, "array_length");
        t->array_length = 1;
        t->format = "NotAnNVNFormat"; rejected(memo, &q, "unrecognized format");
        t->format = formats[cls];
        s->views[0].c1 = other_c1; rejected(memo, &q, "C1 contents");
        s->views[0].c1 = c1;
        s->views[0].c1_bytes--; rejected(memo, &q, "C1 length");
        s->views[0].c1_bytes++;
        q.source_key[0]++; rejected(memo, &q, "source key");
        entry_free(seed);
    }
    for (unsigned cls = 0; cls < 3; cls++) {
        struct lp_prepare *q = &variants[cls];
        struct lp_memo *memo = lp_memo_get_locked(q->memo_key, &s->pc);
        *t = valid;
        t->format = formats[cls];
        struct entry *e = memo ? lp_prepared_clone(memo->prepared, q) : NULL;
        EXPECT(e && e->prog.dcls[1][0] == (cls ? cls : 3) && lib_sampled_numeric_ok(e, &s->f),
               "memo retains prepared variant %s after other classes", formats[cls]);
        entry_free(e);
    }
    lp_memo_clear_locked();
    free(s);
    printf("sampled: %d strict refusals, 3 disk variants\n", SN_COUNT - SN_IMPLICIT);
    printf("prepared facts: 3 same-class, 6 cross-class, 27 shape/identity guards, failures=%u\n", failures);
    return failures ? 1 : 0;
}
