// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// GPL stage-split E2E Lavapipe + Khronos VVL + SyncVal test for GPL stage-independent
// descriptor sets (PRE {0,1} / FS {2,3}) + fixed canonical push constant range +
// per-stage ubo_dyn cap (Turnip maxDynUBO=16 -> 8/stage) + non-GPL zero regression.
#define main backend_fixture_main
#define nvn_plat_flag backend_fixture_flag
#include "t_backend_vk.c"
#undef nvn_plat_flag
#undef main

static int g_flag_stage_sets = -1; /* -1 = production default (1 only on drivers proven on device) */
static int g_flag_no_gpl = 0;

int nvn_plat_flag(const char *name, int dflt) {
    if (!strcmp(name, "nvk_gpl_stage_sets")) return g_flag_stage_sets >= 0 ? g_flag_stage_sets : dflt;
    if (!strcmp(name, "nvk_pipe_gpl") && g_flag_no_gpl) return 0;
    return backend_fixture_flag(name, dflt);
}

extern int nvn_vk_gpl_stage_sets_on(void);
extern void nvn_gpu_vk_test_gpl_last_key(unsigned part, uint8_t out[32]);
extern void nvn_gpu_vk_test_gpl_part_stats(unsigned part, uint64_t out[6]);
extern void nvn_gpu_vk_test_gpl_ubo_stats(uint64_t out[3]);
extern void nvn_gpu_vk_test_set_max_dyn_ubo(uint32_t limit);
extern void nvn_gpu_vk_test_set_ubo_limits(uint32_t per_stage, uint32_t per_set);
extern uint32_t fixture_pipe_nset(nvn_gpu_pipe p);
extern int fixture_pipe_gpl_stage_sets(nvn_gpu_pipe p);
extern int fixture_pipe_gpl_canon_push(nvn_gpu_pipe p);
extern uint8_t fixture_pipe_ndyn(nvn_gpu_pipe p, uint32_t set);
extern int fixture_pipe_pool(nvn_gpu_pipe p, unsigned st);
extern uint64_t nvn_vk_dbg_pset(int which);

static uint64_t g_sig;

static int finish_cmd(nvn_gpu_cmd cmd) {
    nvn_gpu_err err = {0};
    const uint64_t s = ++g_sig;
    const int ok = OK(nvn_gpu_cmd_commit(cmd, s, NULL, NULL, &err)) &&
                   OK(nvn_gpu_fence_wait(s, S2A_TEST_FENCE_NS, &err));
    CHECK(ok, "submit cmd: %s", err.why);
    return ok;
}

static int load_spv_shader(const char *dir, const char *name, nvn_gpu_stage stage,
                           const nvn_gpu_layout *lay, uint8_t key0, int no_gpl_stage_sets,
                           nvn_gpu_shader *out, void **mem) {
    char path[512];
    snprintf(path, sizeof path, "%s/%s.spv", dir, name);
    size_t sz = 0;
    *mem = read_file(path, &sz);
    if (!*mem) { CHECK(0, "read shader %s", path); return 0; }
    nvn_gpu_layout empty = {0};
    nvn_gpu_shader_src src = {0};
    src.key[0] = key0;
    src.stage = stage;
    src.no_gpl_stage_sets = no_gpl_stage_sets;
    src.kind = NVN_GPU_BLOB_SPIRV;
    src.entry = "main";
    src.blob = *mem;
    src.bytes = sz;
    src.layout = lay ? lay : &empty;
    nvn_gpu_err err = {0};
    if (!OK(nvn_gpu_shader_load(&src, out, &err))) {
        CHECK(0, "load shader %s: %s", name, err.why);
        return 0;
    }
    return 1;
}

static nvn_gpu_pipe make_gfx_pipe(nvn_gpu_shader vs, nvn_gpu_shader fs) {
    nvn_gpu_pipe_desc d;
    fill_gpipe_desc(&d, vs, fs, 0);
    nvn_gpu_pipe p = NULL;
    nvn_gpu_err err = {0};
    nvn_gpu_rc r = nvn_gpu_pipe_get(&d, NVN_GPU_PIPE_SYNC, &p, &err);
    CHECK(OK(r) && p != NULL, "create gfx pipe: %s", err.why);
    return p;
}

static int px_near(const uint8_t *px, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    return abs((int)px[0] - (int)r) <= 3 && abs((int)px[1] - (int)g) <= 3 &&
           abs((int)px[2] - (int)b) <= 3 && abs((int)px[3] - (int)a) <= 3;
}

static nvn_gpu_pool_table image_pool(nvn_gpu_view view, nvn_gpu_view dummy) {
    nvn_gpu_pool_item item = {.state = NVN_GPU_POOL_READY, .resource.view = view};
    nvn_gpu_pool_desc desc = {.kind = NVN_GPU_POOL_IMAGE, .count = 1, .items = &item, .dummy.view = dummy};
    nvn_gpu_pool_table table = NULL;
    nvn_gpu_err err = {0};
    CHECK(OK(nvn_gpu_pool_create(&desc, &table, &err)), "image pool: %s", err.why);
    return table;
}

static void bind_pools(nvn_gpu_cmd cmd, nvn_gpu_stage st, nvn_gpu_pool_table image, nvn_gpu_pool_table sampler) {
    nvn_gpu_err err = {0};
    nvn_gpu_bind(cmd, st, NULL, 0); // 清掉上个程序在相同 ent 上的普通绑定。
    CHECK(OK(nvn_gpu_pool_bind(cmd, st, 0, image, &err)), "stage %d image pool: %s", st, err.why);
    CHECK(OK(nvn_gpu_pool_bind(cmd, st, 1, sampler, &err)), "stage %d sampler pool: %s", st, err.why);
}

static void run_case(const char *shader_dir, const char *mode) {
    const int mode_on   = !strcmp(mode, "--gpl-sets-on");
    const int mode_off  = !strcmp(mode, "--gpl-sets-off");
    const int mode_nogpl = !strcmp(mode, "--no-gpl");

    nvn_gpu_caps caps = {0};
    nvn_gpu_caps_get(&caps);
    const uint64_t ubo_stride = caps.min_ubo_align > 256 ? caps.min_ubo_align : 256;

    // Simulate Turnip v32 maxDescriptorSetUniformBuffersDynamic = 16 in --gpl-sets-on mode
    if (mode_on) nvn_gpu_vk_test_set_max_dyn_ubo(16);

    CHECK(nvn_vk_gpl_stage_sets_on() == (mode_on ? 1 : 0),
          "gpl_stage_sets_on=%d want=%d (%s)", nvn_vk_gpl_stage_sets_on(), mode_on ? 1 : 0, mode);

    // Shaders (all authored at set=0, matching real S2Arm translated output)
    nvn_gpu_layout_ent ent_vsa[2] = {
        {.set = 0, .binding = 0, .cls = NVN_GPU_RES_UBO,  .access = NVN_GPU_ACC_R, .count = 1, .stages = 1u << NVN_GPU_SH_VS},
        {.set = 0, .binding = 1, .cls = NVN_GPU_RES_SSBO, .access = NVN_GPU_ACC_R, .count = 1, .stages = 1u << NVN_GPU_SH_VS},
    };
    nvn_gpu_layout lay_vsa = {.ent = ent_vsa, .nent = 2, .push_off = 0, .push_bytes = 16};

    nvn_gpu_layout_ent ent_vsb[2] = {
        {.set = 0, .binding = 0, .cls = NVN_GPU_RES_UBO, .access = NVN_GPU_ACC_R, .count = 1, .stages = 1u << NVN_GPU_SH_VS},
        {.set = 0, .binding = 2, .cls = NVN_GPU_RES_UBO, .access = NVN_GPU_ACC_R, .count = 1, .stages = 1u << NVN_GPU_SH_VS},
    };
    nvn_gpu_layout lay_vsb = {.ent = ent_vsb, .nent = 2, .push_off = 0, .push_bytes = 0};

    nvn_gpu_layout_ent ent_vsm[9];
    memset(ent_vsm, 0, sizeof ent_vsm);
    for (uint32_t i = 0; i < 9; i++) {
        ent_vsm[i] = (nvn_gpu_layout_ent){
            .set = 0, .binding = (uint16_t)i, .cls = NVN_GPU_RES_UBO,
            .access = NVN_GPU_ACC_R, .count = 1, .stages = 1u << NVN_GPU_SH_VS,
        };
    }
    nvn_gpu_layout lay_vsm = {.ent = ent_vsm, .nent = 9, .push_off = 0, .push_bytes = 0};

    nvn_gpu_layout_ent ent_fs[3] = {
        {.set = 0, .binding = 0, .cls = NVN_GPU_RES_UBO,      .access = NVN_GPU_ACC_R, .count = 1, .stages = 1u << NVN_GPU_SH_FS},
        {.set = 0, .binding = 1, .cls = NVN_GPU_RES_SSBO,     .access = NVN_GPU_ACC_R, .count = 1, .stages = 1u << NVN_GPU_SH_FS},
        {.set = 0, .binding = 3, .cls = NVN_GPU_RES_TEX_SAMP, .access = NVN_GPU_ACC_R, .count = 1, .stages = 1u << NVN_GPU_SH_FS},
    };
    nvn_gpu_layout lay_fs = {.ent = ent_fs, .nent = 3, .push_off = 16, .push_bytes = 16};

    // 3D-shape fixture: VS 2 sparse UBOs (0, 4) vs FS 3 sparse UBOs (1, 5, 9) with distinct sizes & sentinel at dense binding 2
    nvn_gpu_layout_ent ent_vs3d[2] = {
        {.set = 0, .binding = 0, .cls = NVN_GPU_RES_UBO, .access = NVN_GPU_ACC_R, .count = 1, .stages = 1u << NVN_GPU_SH_VS},
        {.set = 0, .binding = 4, .cls = NVN_GPU_RES_UBO, .access = NVN_GPU_ACC_R, .count = 1, .stages = 1u << NVN_GPU_SH_VS},
    };
    nvn_gpu_layout lay_vs3d = {.ent = ent_vs3d, .nent = 2, .push_off = 0, .push_bytes = 0};

    nvn_gpu_layout_ent ent_fs3d[3] = {
        {.set = 0, .binding = 1, .cls = NVN_GPU_RES_UBO, .access = NVN_GPU_ACC_R, .count = 1, .stages = 1u << NVN_GPU_SH_FS},
        {.set = 0, .binding = 5, .cls = NVN_GPU_RES_UBO, .access = NVN_GPU_ACC_R, .count = 1, .stages = 1u << NVN_GPU_SH_FS},
        {.set = 0, .binding = 9, .cls = NVN_GPU_RES_UBO, .access = NVN_GPU_ACC_R, .count = 1, .stages = 1u << NVN_GPU_SH_FS},
    };
    nvn_gpu_layout lay_fs3d = {.ent = ent_fs3d, .nent = 3, .push_off = 0, .push_bytes = 0};

    nvn_gpu_layout_ent ent_fsm[9];
    memset(ent_fsm, 0, sizeof ent_fsm);
    for (uint32_t i = 0; i < 9; i++) {
        ent_fsm[i] = (nvn_gpu_layout_ent){
            .set = 0, .binding = (uint16_t)i, .cls = NVN_GPU_RES_UBO,
            .access = NVN_GPU_ACC_R, .count = 1, .stages = 1u << NVN_GPU_SH_FS,
        };
    }
    nvn_gpu_layout lay_fsm = {.ent = ent_fsm, .nent = 9, .push_off = 0, .push_bytes = 0};

    nvn_gpu_shader sh_vsa = NULL, sh_vsb = NULL, sh_vsm = NULL, sh_fs = NULL;
    nvn_gpu_shader sh_vs3d = NULL, sh_fs3d = NULL, sh_fsm = NULL;
    void *m_vsa = NULL, *m_vsb = NULL, *m_vsm = NULL, *m_fs = NULL;
    void *m_vs3d = NULL, *m_fs3d = NULL, *m_fsm = NULL;
    nvn_gpu_shader vs_plain = NULL, vs_pool = NULL, fs_pool = NULL;
    void *m_plain = NULL, *m_vpool = NULL, *m_fpool = NULL;
    if (!load_spv_shader(shader_dir, "vs_a.vert", NVN_GPU_SH_VS, &lay_vsa, 1, 0, &sh_vsa, &m_vsa) ||
        !load_spv_shader(shader_dir, "vs_b.vert", NVN_GPU_SH_VS, &lay_vsb, 2, 0, &sh_vsb, &m_vsb) ||
        !load_spv_shader(shader_dir, "vs_many_ubo.vert", NVN_GPU_SH_VS, &lay_vsm, 3, 0, &sh_vsm, &m_vsm) ||
        !load_spv_shader(shader_dir, "fs_shared.frag", NVN_GPU_SH_FS, &lay_fs, 4, 0, &sh_fs, &m_fs) ||
        !load_spv_shader(shader_dir, "vs_3d.vert", NVN_GPU_SH_VS, &lay_vs3d, 5, 0, &sh_vs3d, &m_vs3d) ||
        !load_spv_shader(shader_dir, "fs_3d.frag", NVN_GPU_SH_FS, &lay_fs3d, 6, 0, &sh_fs3d, &m_fs3d) ||
        !load_spv_shader(shader_dir, "fs_many_ubo.frag", NVN_GPU_SH_FS, &lay_fsm, 7, 0, &sh_fsm, &m_fsm))
        goto done;

    // Build pipeline A: (vs_a, fs_shared)
    nvn_gpu_pipe p_a = make_gfx_pipe(sh_vsa, sh_fs);
    uint8_t fs_key_a[32] = {0}, fs_key_b[32] = {0}, fs_key_m[32] = {0};
    uint64_t fs_st[6] = {0};
    nvn_gpu_vk_test_gpl_last_key(2 /*GPL_FS*/, fs_key_a);
    nvn_gpu_vk_test_gpl_part_stats(2 /*GPL_FS*/, fs_st);
    if (!p_a) goto done;

    // Build pipeline B: (vs_b, fs_shared) — DIFFERENT VS bindings & push constants!
    nvn_gpu_pipe p_b = make_gfx_pipe(sh_vsb, sh_fs);
    nvn_gpu_vk_test_gpl_last_key(2 /*GPL_FS*/, fs_key_b);
    nvn_gpu_vk_test_gpl_part_stats(2 /*GPL_FS*/, fs_st);
    if (!p_b) goto done;

    if (mode_on) {
        CHECK(fixture_pipe_gpl_stage_sets(p_a) == 1 && fixture_pipe_gpl_canon_push(p_a) == 1 && fixture_pipe_nset(p_a) == 4,
              "p_a uses GPL 4-set stage split & canonical push");
        CHECK(fixture_pipe_gpl_stage_sets(p_b) == 1 && fixture_pipe_gpl_canon_push(p_b) == 1 && fixture_pipe_nset(p_b) == 4,
              "p_b uses GPL 4-set stage split & canonical push");
        CHECK(fixture_pipe_ndyn(p_a, 1) == 8 && fixture_pipe_ndyn(p_a, 3) == 8,
              "CANON_UBO8: p_a ndyn[1]=%u ndyn[3]=%u (want 8/8)",
              (unsigned)fixture_pipe_ndyn(p_a, 1), (unsigned)fixture_pipe_ndyn(p_a, 3));
        CHECK(fixture_pipe_ndyn(p_b, 1) == 8 && fixture_pipe_ndyn(p_b, 3) == 8,
              "CANON_UBO8: p_b ndyn[1]=%u ndyn[3]=%u (want 8/8)",
              (unsigned)fixture_pipe_ndyn(p_b, 1), (unsigned)fixture_pipe_ndyn(p_b, 3));
        CHECK(memcmp(fs_key_a, fs_key_b, 32) == 0,
              "CANON_UBO8: gpl_key(GPL_FS) is byte-for-byte EQUAL across VS_A (1 UBO) and VS_B (2 UBO)");
        CHECK(fs_st[1] == 1 && fs_st[2] == 1,
              "CANON_UBO8: GPL_FS reused (hit=%llu miss=%llu, want 1/1)",
              (unsigned long long)fs_st[1], (unsigned long long)fs_st[2]);
    } else if (mode_off) {
        CHECK(fixture_pipe_gpl_stage_sets(p_a) == 0 && fixture_pipe_gpl_canon_push(p_a) == 0 && fixture_pipe_nset(p_a) == 1,
              "GPL stage-split OFF: keeps legacy 1-set layout");
        CHECK(memcmp(fs_key_a, fs_key_b, 32) != 0,
              "GPL stage-split NEGATIVE CONTROL: gpl_key(GPL_FS) DIFFERS across VS_A and VS_B when stage-split is OFF");
        CHECK(fs_st[1] == 0 && fs_st[2] == 2,
              "GPL stage-split OFF: GPL_FS misses twice (hit=%llu miss=%llu, want 0/2)",
              (unsigned long long)fs_st[1], (unsigned long long)fs_st[2]);
    } else if (mode_nogpl) {
        CHECK(fixture_pipe_gpl_stage_sets(p_a) == 0 && fixture_pipe_gpl_canon_push(p_a) == 0 && fixture_pipe_nset(p_a) == 1,
              "NON-GPL: p_a zero regression (legacy set=0 layout, non-canonical push)");
        CHECK(fixture_pipe_gpl_stage_sets(p_b) == 0 && fixture_pipe_gpl_canon_push(p_b) == 0 && fixture_pipe_nset(p_b) == 1,
              "NON-GPL: p_b zero regression (legacy set=0 layout, non-canonical push)");
        CHECK(fs_st[0] == 0 && fs_st[1] == 0 && fs_st[2] == 0,
              "NON-GPL: GPL path completely bypassed (lookup=%llu)", (unsigned long long)fs_st[0]);
    }

    // Build pipeline M (PRE > N=8 static fallback), 3D-shape (VS 2 sparse UBOs + FS 3 sparse UBOs),
    // and pipeline FM (FS > N=8 static fallback)
    nvn_gpu_pipe p_m = NULL, p_3d = NULL, p_3d_alt = NULL, p_fm = NULL;
    if (mode_on) {
        p_m = make_gfx_pipe(sh_vsm, sh_fs);
        if (!p_m) goto done;
        nvn_gpu_vk_test_gpl_last_key(2 /*GPL_FS*/, fs_key_m);
        nvn_gpu_vk_test_gpl_part_stats(2 /*GPL_FS*/, fs_st);
        // Under max_dyn_ubo=16 (N=8): PRE set 1 (9 UBOs) falls back to static (ndyn[1]==0),
        // while FS set 3 (1 UBO) STAYS canonical dynamic (ndyn[3]==8).
        // Because FS library sees fs_dsl[1] = ndyn[1] ? CANON_PRE_DYN : NULL (H1 fix),
        // fs_key_m differs by that 1 bit from fs_key_a (set 3 dynamic base 0 vs 8).
        CHECK(fixture_pipe_gpl_stage_sets(p_m) && fixture_pipe_nset(p_m) == 4 &&
              fixture_pipe_ndyn(p_m, 1) == 0 && fixture_pipe_ndyn(p_m, 3) == 8,
              "PRE>N fallback: PRE(9 UBOs) static ndyn[1]=%u, FS(1 UBO) canonical ndyn[3]=%u",
              (unsigned)fixture_pipe_ndyn(p_m, 1), (unsigned)fixture_pipe_ndyn(p_m, 3));
        CHECK(memcmp(fs_key_a, fs_key_m, 32) != 0,
              "FS PRE-layout distinction: FS key distinguishes PRE-dynamic (CANON_PRE_DYN) vs PRE-static (NULL) for set 3 offset base");
        CHECK(fs_st[1] == 1 && fs_st[2] == 2,
              "CANON_UBO8: GPL_FS hit=1 miss=2 across {p_a, p_b, p_m} (got %llu/%llu)",
              (unsigned long long)fs_st[1], (unsigned long long)fs_st[2]);

        // 3D-shape pipeline: vs_3d (2 sparse UBOs) + fs_3d (3 sparse UBOs, distinct sizes)
        p_3d = make_gfx_pipe(sh_vs3d, sh_fs3d);
        if (!p_3d) goto done;
        uint8_t fs_key_3d[32] = {0}, fs_key_3d_alt[32] = {0};
        nvn_gpu_vk_test_gpl_last_key(2 /*GPL_FS*/, fs_key_3d);
        CHECK(fixture_pipe_ndyn(p_3d, 1) == 8 && fixture_pipe_ndyn(p_3d, 3) == 8,
              "3D-shape: ndyn[1]=%u ndyn[3]=%u (want 8/8)",
              (unsigned)fixture_pipe_ndyn(p_3d, 1), (unsigned)fixture_pipe_ndyn(p_3d, 3));
        // Pair fs_3d with vs_a (1 UBO) -> MUST reuse the exact same GPL_FS key as with vs_3d (2 UBOs)
        p_3d_alt = make_gfx_pipe(sh_vsa, sh_fs3d);
        if (!p_3d_alt) goto done;
        nvn_gpu_vk_test_gpl_last_key(2 /*GPL_FS*/, fs_key_3d_alt);
        CHECK(memcmp(fs_key_3d, fs_key_3d_alt, 32) == 0,
              "3D-shape: fs_3d key identical across vs_3d (2 UBO) and vs_a (1 UBO)");

        // FS > N=8 static fallback pipeline: vs_a (1 UBO -> CANON_PRE_DYN) + fs_many_ubo (9 UBOs -> static)
        p_fm = make_gfx_pipe(sh_vsa, sh_fsm);
        if (!p_fm) goto done;
        CHECK(fixture_pipe_ndyn(p_fm, 1) == 8 && fixture_pipe_ndyn(p_fm, 3) == 0,
              "FS>N fallback: PRE(1 UBO) canonical ndyn[1]=%u, FS(9 UBOs) static ndyn[3]=%u",
              (unsigned)fixture_pipe_ndyn(p_fm, 1), (unsigned)fixture_pipe_ndyn(p_fm, 3));

        // P2 #1: per-stage UBO limit fallback (maxPerStageDescriptorUniformBuffers < N=8 -> both stages fall back to static & count fallback)
        nvn_gpu_vk_test_set_ubo_limits(4, 0);
        nvn_gpu_pipe_desc d_lim;
        fill_gpipe_desc(&d_lim, sh_vsb, sh_fs3d, 0);
        nvn_gpu_pipe p_lim = NULL;
        nvn_gpu_err lerr = {0};
        CHECK(OK(nvn_gpu_pipe_get(&d_lim, NVN_GPU_PIPE_SYNC, &p_lim, &lerr)) && p_lim != NULL,
              "P2 per-stage UBO limit pipe: %s", lerr.why);
        if (p_lim) {
            CHECK(fixture_pipe_ndyn(p_lim, 1) == 0 && fixture_pipe_ndyn(p_lim, 3) == 0,
                  "P2 per-stage UBO limit<N: must fall back to static ndyn[1]=%u ndyn[3]=%u (want 0/0)",
                  (unsigned)fixture_pipe_ndyn(p_lim, 1), (unsigned)fixture_pipe_ndyn(p_lim, 3));
        }
        nvn_gpu_vk_test_set_ubo_limits(0, 0);

        nvn_gpu_vk_test_gpl_part_stats(2 /*GPL_FS*/, fs_st);
        uint64_t ust[3] = {0};
        nvn_gpu_vk_test_gpl_ubo_stats(ust);
        CHECK(ust[0] == 10 && ust[1] == 4,
              "ubo_dyn stats: ok=%llu(want 10) fallback=%llu(want 4: PRE>N + FS>N + 2x per-stage limit)",
              (unsigned long long)ust[0], (unsigned long long)ust[1]);
        printf("GPL_SETS_ON key_eq_ab=1 key_neq_am=1 key_eq_3d=1 fs_hit=%llu fs_miss=%llu ubo_ok=%llu ubo_fb=%llu dup=%llu\n",
               (unsigned long long)fs_st[1], (unsigned long long)fs_st[2],
               (unsigned long long)ust[0], (unsigned long long)ust[1], (unsigned long long)ust[2]);
    } else if (mode_off) {
        p_3d = make_gfx_pipe(sh_vs3d, sh_fs3d);
        printf("GPL_SETS_OFF key_neq_ab=1 fs_hit=%llu fs_miss=%llu\n",
               (unsigned long long)fs_st[1], (unsigned long long)fs_st[2]);
    } else if (mode_nogpl) {
        p_3d = make_gfx_pipe(sh_vs3d, sh_fs3d);
    }

    nvn_gpu_pipe pools[2] = {0};
    if (mode_on) {
        CHECK(nvn_vk_dbg_pset(3) == 1, "pool set off with GPL stage sets on (max_sets=%u)", caps.max_sets);
        // 按生产装载方的程序级决策给两段都置 no_gpl_stage_sets。纯 VS 重用分组程序 B 的同一份源和键。
        nvn_gpu_layout_ent ent[2] = {
            {.binding = 0, .cls = NVN_GPU_RES_TEX, .src_kind = NVN_RB_TEXP, .access = NVN_GPU_ACC_R, .count = 2},
            {.binding = 1, .cls = NVN_GPU_RES_SAMP, .src_kind = NVN_RB_SAMPP, .access = NVN_GPU_ACC_R, .count = 2},
        };
        nvn_gpu_layout lay = {.ent = ent, .nent = 2};
        ent[0].stages = ent[1].stages = 1u << NVN_GPU_SH_VS;
        if (!load_spv_shader(shader_dir, "vs_b.vert", NVN_GPU_SH_VS, &lay_vsb, 2, 1, &vs_plain, &m_plain) ||
            !load_spv_shader(shader_dir, "vs_pool.vert", NVN_GPU_SH_VS, &lay, 8, 1, &vs_pool, &m_vpool)) goto done;
        ent[0].stages = ent[1].stages = 1u << NVN_GPU_SH_FS;
        if (!load_spv_shader(shader_dir, "fs_pool.frag", NVN_GPU_SH_FS, &lay, 9, 1, &fs_pool, &m_fpool)) goto done;
        pools[0] = make_gfx_pipe(vs_plain, fs_pool);
        pools[1] = make_gfx_pipe(vs_pool, fs_pool);
        for (int i = 0; i < 2; i++) {
            if (!pools[i]) goto done;
            CHECK(!fixture_pipe_gpl_stage_sets(pools[i]) && fixture_pipe_nset(pools[i]) == 5 &&
                  fixture_pipe_pool(pools[i], NVN_GPU_SH_FS) && fixture_pipe_pool(pools[i], NVN_GPU_SH_VS) == i,
                  "pool pipe %d: expected merged set 4 with disjoint stage bindings", i);
        }
    }

    // E2E rendering + pixel-exact readback for mode_on and mode_nogpl (and mode_off!)
    enum { RT_W = 4, RT_H = 4, RT_BYTES = RT_W * RT_H * 4 };
    nvn_gpu_tex rt = make_tex(RT_W, RT_H, NVN_FORMAT_RGBA8, NVN_GPU_TEX_RENDER);
    nvn_gpu_tex src_tex = make_tex(2, 2, NVN_FORMAT_RGBA8, NVN_GPU_TEX_SAMPLED);
    nvn_gpu_view rt_view = rt ? make_view(rt) : NULL;
    nvn_gpu_view tex_view = src_tex ? make_view(src_tex) : NULL;
    samp_par sp; memset(&sp, 0, sizeof sp);
    nvn_gpu_samp samp = NULL;
    nvn_gpu_err serr = {0};
    CHECK(OK(nvn_gpu_samp_create(&sp, &samp, &serr)), "samp create: %s", serr.why);

    // Texture upload: constant (0, 0, 204, 255) -> (0.0, 0.0, 0.8, 1.0)
    uint8_t tex_px[2 * 2 * 4];
    for (int i = 0; i < 4; i++) { tex_px[i*4+0] = 0; tex_px[i*4+1] = 0; tex_px[i*4+2] = 204; tex_px[i*4+3] = 255; }
    nvn_gpu_buf tex_up = make_buf(sizeof tex_px, NVN_GPU_MEM_SHARED, tex_px);

    // Shared UBO: slot 0 = (0.8, 0.0, 0.0, 1.0), slot 1 = (0.0, 0.8, 0.0, 1.0)
    nvn_gpu_buf u_shared = make_buf(ubo_stride * 2, NVN_GPU_MEM_SHARED, NULL);
    const float u0[4] = {0.8f, 0.0f, 0.0f, 1.0f};
    const float u1[4] = {0.0f, 0.8f, 0.0f, 1.0f};
    memcpy(buf_cpu(u_shared), u0, sizeof u0);
    memcpy(buf_cpu(u_shared) + ubo_stride, u1, sizeof u1);

    // Extra UBO for vs_b: (0.0, 0.4, 0.0, 0.0)
    nvn_gpu_buf u_extra = make_buf(ubo_stride, NVN_GPU_MEM_SHARED, NULL);
    const float ue[4] = {0.0f, 0.4f, 0.0f, 0.0f};
    memcpy(buf_cpu(u_extra), ue, sizeof ue);

    // 9 UBOs for vs_many_ubo: each slot = (0.04, 0.08, 0.0, 0.0) -> sum = (0.36, 0.72, 0.0, 0.0)
    nvn_gpu_buf u_many = make_buf(ubo_stride * 9, NVN_GPU_MEM_SHARED, NULL);
    const float um[4] = {0.04f, 0.08f, 0.0f, 0.0f};
    for (int i = 0; i < 9; i++) memcpy(buf_cpu(u_many) + (uint64_t)i * ubo_stride, um, sizeof um);

    // 3D-shape UBO buffers (distinct buffers & offsets for VS vs FS so H1 cross-stage corruption is caught!)
    // VS: u_3d_v0 (16B) = (0.4, 0, 0), u_3d_v1 (32B, b at +16) = (0, 0.4, 0) -> v_col = (0.4, 0.4, 0)
    // FS: f0 (32B, c0 at +16) = (0.8, 0, 0), f1 (48B, c1 at +32) = (0, 0.8, 0), f2 (64B, sentinel at +48) = (0, 0, 0.8)
    // Expected 3D output: 0.25*(0.4,0.4,0) + 0.25*(0.8,0,0) + 0.25*(0,0.8,0) + 0.25*(0,0,0.8)
    //                   = (0.3, 0.3, 0.2) -> RGBA (77, 77, 51, 255)
    nvn_gpu_buf u_3d_vs = make_buf(ubo_stride * 2, NVN_GPU_MEM_SHARED, NULL);
    nvn_gpu_buf u_3d_fs = make_buf(ubo_stride * 3, NVN_GPU_MEM_SHARED, NULL);
    memset(buf_cpu(u_3d_vs), 0, ubo_stride * 2);
    memset(buf_cpu(u_3d_fs), 0, ubo_stride * 3);
    {
        const float va[4] = {0.4f, 0.0f, 0.0f, 1.0f};
        const float vb[4] = {0.0f, 0.4f, 0.0f, 1.0f};
        const float fc0[4] = {0.8f, 0.0f, 0.0f, 1.0f};
        const float fc1[4] = {0.0f, 0.8f, 0.0f, 1.0f};
        const float fsent[4] = {0.0f, 0.0f, 0.8f, 1.0f};
        memcpy(buf_cpu(u_3d_vs) + 0 * ubo_stride + 0, va, sizeof va);
        memcpy(buf_cpu(u_3d_vs) + 1 * ubo_stride + 16, vb, sizeof vb);
        memcpy(buf_cpu(u_3d_fs) + 0 * ubo_stride + 16, fc0, sizeof fc0);
        memcpy(buf_cpu(u_3d_fs) + 1 * ubo_stride + 32, fc1, sizeof fc1);
        memcpy(buf_cpu(u_3d_fs) + 2 * ubo_stride + 48, fsent, sizeof fsent);
    }

    // Shared SSBO: (0.0, 0.4, 0.0, 0.0)
    nvn_gpu_buf s_shared = make_buf(64, NVN_GPU_MEM_SHARED, NULL);
    const float sb[4] = {0.0f, 0.4f, 0.0f, 0.0f};
    memcpy(buf_cpu(s_shared), sb, sizeof sb);

    nvn_gpu_buf readback = make_buf(RT_BYTES * 8, NVN_GPU_MEM_SHARED, NULL);
    nvn_gpu_tex green = NULL;
    nvn_gpu_view green_view = NULL;
    nvn_gpu_buf green_up = NULL;
    nvn_gpu_pool_table vs_images = NULL, fs_images = NULL, samplers = NULL;
    if (mode_on) {
        const uint8_t px[] = {0, 204, 0, 255};
        green = make_tex(1, 1, NVN_FORMAT_RGBA8, NVN_GPU_TEX_SAMPLED);
        green_view = green ? make_view(green) : NULL;
        green_up = make_buf(sizeof px, NVN_GPU_MEM_SHARED, px);
        vs_images = image_pool(green_view, tex_view);
        fs_images = image_pool(tex_view, green_view);
        nvn_gpu_pool_item item = {.state = NVN_GPU_POOL_READY, .resource.samp = samp};
        nvn_gpu_pool_desc desc = {.kind = NVN_GPU_POOL_SAMPLER, .count = 1, .items = &item, .dummy.samp = samp};
        CHECK(OK(nvn_gpu_pool_create(&desc, &samplers, &serr)), "sampler pool: %s", serr.why);
        if (!vs_images || !fs_images || !samplers || !green_up) goto cleanup;
    }

    nvn_gpu_pass_desc pass = {.w = RT_W, .h = RT_H, .layers = 1, .ncolor = 1};
    pass.color[0] = (nvn_gpu_att){.view = rt_view, .load = NVN_GPU_LOAD_CLEAR, .store = NVN_GPU_STORE_STORE};
    const nvn_gpu_draw_args tri = {.prim = NVN_DRAW_PRIMITIVE_TRIANGLES, .count = 3, .instances = 1};

    nvn_gpu_cmd cmd = begin_cmd();
    nvn_gpu_copy_buf_tex(cmd, tex_up, 0, 2 * 4, sizeof tex_px, src_tex, 0, 0, NULL);
    if (mode_on) nvn_gpu_copy_buf_tex(cmd, green_up, 0, 4, 4, green, 0, 0, NULL);

    // Draw 1: p_a with u_shared@0 (0.8,0,0), vs_mul=(0.5,1,1,1), s_shared=(0,0.4,0), tex=(0,0,0.8), fs_add=(0.1,0,0,0)
    // v_col = (0.4, 0.4, 0)
    // o = 0.25*(0.4,0.4,0) + 0.25*(0.8,0,0) + 0.25*(0,0.4,0) + 0.25*(0,0,0.8) + (0.1,0,0)
    //   = (0.1+0.2+0.1, 0.1+0.1, 0.2) = (0.4, 0.2, 0.2) -> RGBA (102, 51, 51, 255)
    const float vs_mul[4] = {0.5f, 1.0f, 1.0f, 1.0f};
    const float fs_add[4] = {0.1f, 0.0f, 0.0f, 0.0f};
    nvn_gpu_binding bv_a0[2] = {
        {.ent = 0, .cls = NVN_GPU_RES_UBO,  .u.b = {.buf = u_shared, .off = 0, .len = 16}},
        {.ent = 1, .cls = NVN_GPU_RES_SSBO, .u.b = {.buf = s_shared, .off = 0, .len = 16}},
    };
    nvn_gpu_binding bf_0[3] = {
        {.ent = 0, .cls = NVN_GPU_RES_UBO,      .u.b = {.buf = u_shared, .off = 0, .len = 16}},
        {.ent = 1, .cls = NVN_GPU_RES_SSBO,     .u.b = {.buf = s_shared, .off = 0, .len = 16}},
        {.ent = 2, .cls = NVN_GPU_RES_TEX_SAMP, .u.ts = {.view = tex_view, .samp = samp}},
    };
    nvn_gpu_pass_begin(cmd, &pass);
    nvn_gpu_set_pipe(cmd, p_a);
    nvn_gpu_bind(cmd, NVN_GPU_SH_VS, bv_a0, 2);
    nvn_gpu_bind(cmd, NVN_GPU_SH_FS, bf_0, 3);
    nvn_gpu_push(cmd, NVN_GPU_SH_VS, 0, vs_mul, sizeof vs_mul);
    nvn_gpu_push(cmd, NVN_GPU_SH_FS, 16, fs_add, sizeof fs_add);
    nvn_gpu_draw(cmd, &tri);
    nvn_gpu_pass_end(cmd);
    nvn_gpu_copy_tex_buf(cmd, rt, 0, 0, NULL, readback, 0 * RT_BYTES, RT_W * 4, RT_BYTES);

    // Draw 2: p_a with DYNAMIC UBO OFFSET SWITCH to u_shared@ubo_stride (0, 0.8, 0) in BOTH VS & FS!
    // v_col = (0, 0.8, 0) * (0.5,1,1) + (0,0.4,0) = (0, 1.2, 0)
    // o = 0.25*(0,1.2,0) + 0.25*(0,0.8,0) + 0.25*(0,0.4,0) + 0.25*(0,0,0.8) + (0.1,0,0)
    //   = (0.1, 0.6, 0.2) -> RGBA (26, 153, 51, 255)
    nvn_gpu_binding bv_a1[2] = {
        {.ent = 0, .cls = NVN_GPU_RES_UBO,  .u.b = {.buf = u_shared, .off = ubo_stride, .len = 16}},
        {.ent = 1, .cls = NVN_GPU_RES_SSBO, .u.b = {.buf = s_shared, .off = 0, .len = 16}},
    };
    nvn_gpu_binding bf_1[3] = {
        {.ent = 0, .cls = NVN_GPU_RES_UBO,      .u.b = {.buf = u_shared, .off = ubo_stride, .len = 16}},
        {.ent = 1, .cls = NVN_GPU_RES_SSBO,     .u.b = {.buf = s_shared, .off = 0, .len = 16}},
        {.ent = 2, .cls = NVN_GPU_RES_TEX_SAMP, .u.ts = {.view = tex_view, .samp = samp}},
    };
    nvn_gpu_pass_begin(cmd, &pass);
    nvn_gpu_set_pipe(cmd, p_a);
    nvn_gpu_bind(cmd, NVN_GPU_SH_VS, bv_a1, 2);
    nvn_gpu_bind(cmd, NVN_GPU_SH_FS, bf_1, 3);
    nvn_gpu_push(cmd, NVN_GPU_SH_VS, 0, vs_mul, sizeof vs_mul);
    nvn_gpu_push(cmd, NVN_GPU_SH_FS, 16, fs_add, sizeof fs_add);
    nvn_gpu_draw(cmd, &tri);
    nvn_gpu_pass_end(cmd);
    nvn_gpu_copy_tex_buf(cmd, rt, 0, 0, NULL, readback, 1 * RT_BYTES, RT_W * 4, RT_BYTES);

    // Draw 3: p_b (VS_B + shared FS_X, reusing cached GPL_FS!)
    // v_col = u_shared@0 (0.8,0,0) + u_extra (0,0.4,0) = (0.8, 0.4, 0)
    // o = 0.25*(0.8,0.4,0) + 0.25*(0.8,0,0) + 0.25*(0,0.4,0) + 0.25*(0,0,0.8) + (0.1,0,0)
    //   = (0.5, 0.2, 0.2) -> RGBA (128, 51, 51, 255)
    nvn_gpu_binding bv_b[2] = {
        {.ent = 0, .cls = NVN_GPU_RES_UBO, .u.b = {.buf = u_shared, .off = 0, .len = 16}},
        {.ent = 1, .cls = NVN_GPU_RES_UBO, .u.b = {.buf = u_extra,  .off = 0, .len = 16}},
    };
    nvn_gpu_pass_begin(cmd, &pass);
    nvn_gpu_set_pipe(cmd, p_b);
    nvn_gpu_bind(cmd, NVN_GPU_SH_VS, bv_b, 2);
    nvn_gpu_bind(cmd, NVN_GPU_SH_FS, bf_0, 3);
    nvn_gpu_push(cmd, NVN_GPU_SH_FS, 16, fs_add, sizeof fs_add);
    nvn_gpu_draw(cmd, &tri);
    nvn_gpu_pass_end(cmd);
    nvn_gpu_copy_tex_buf(cmd, rt, 0, 0, NULL, readback, 2 * RT_BYTES, RT_W * 4, RT_BYTES);

    // Draw 3 和 4 的分组管线之间插两笔。FS 读蓝，VS 先用 B 的 UBO，再读绿。两段原始绑定号相同。
    if (mode_on) for (int i = 0; i < 2; i++) {
        nvn_gpu_pass_begin(cmd, &pass);
        nvn_gpu_set_pipe(cmd, pools[i]);
        if (i) bind_pools(cmd, NVN_GPU_SH_VS, vs_images, samplers);
        else nvn_gpu_bind(cmd, NVN_GPU_SH_VS, bv_b, 2);
        bind_pools(cmd, NVN_GPU_SH_FS, fs_images, samplers);
        nvn_gpu_draw(cmd, &tri);
        nvn_gpu_pass_end(cmd);
        nvn_gpu_copy_tex_buf(cmd, rt, 0, 0, NULL, readback, (6 + i) * RT_BYTES, RT_W * 4, RT_BYTES);
    }

    // Draw 4 (mode_on): p_m (PRE 9 static UBOs + FS 1 dynamic UBO!)
    // v_col = 9 * (0.04, 0.08, 0) = (0.36, 0.72, 0)
    // o = 0.25*(0.36,0.72,0) + 0.25*(0.8,0,0) + 0.25*(0,0.4,0) + 0.25*(0,0,0.8) + (0.1,0,0)
    //   = (0.09+0.2+0.1, 0.18+0.1, 0.2) = (0.39, 0.28, 0.2) -> RGBA (99, 71, 51, 255)
    if (mode_on && p_m) {
        nvn_gpu_binding bv_m[9];
        for (int i = 0; i < 9; i++) {
            bv_m[i] = (nvn_gpu_binding){
                .ent = (uint32_t)i, .cls = NVN_GPU_RES_UBO,
                .u.b = {.buf = u_many, .off = (uint64_t)i * ubo_stride, .len = 16},
            };
        }
        nvn_gpu_pass_begin(cmd, &pass);
        nvn_gpu_set_pipe(cmd, p_m);
        nvn_gpu_bind(cmd, NVN_GPU_SH_VS, bv_m, 9);
        nvn_gpu_bind(cmd, NVN_GPU_SH_FS, bf_0, 3);
        nvn_gpu_push(cmd, NVN_GPU_SH_FS, 16, fs_add, sizeof fs_add);
        nvn_gpu_draw(cmd, &tri);
        nvn_gpu_pass_end(cmd);
        nvn_gpu_copy_tex_buf(cmd, rt, 0, 0, NULL, readback, 3 * RT_BYTES, RT_W * 4, RT_BYTES);
    }

    // Draw 5 (all modes): 3D-shape (VS 2 sparse UBOs + FS 3 sparse UBOs with sentinel at dense binding 2)
    if (p_3d) {
        nvn_gpu_binding bv_3d[2] = {
            {.ent = 0, .cls = NVN_GPU_RES_UBO, .u.b = {.buf = u_3d_vs, .off = 0 * ubo_stride, .len = 16}},
            {.ent = 1, .cls = NVN_GPU_RES_UBO, .u.b = {.buf = u_3d_vs, .off = 1 * ubo_stride, .len = 32}},
        };
        nvn_gpu_binding bf_3d[3] = {
            {.ent = 0, .cls = NVN_GPU_RES_UBO, .u.b = {.buf = u_3d_fs, .off = 0 * ubo_stride, .len = 32}},
            {.ent = 1, .cls = NVN_GPU_RES_UBO, .u.b = {.buf = u_3d_fs, .off = 1 * ubo_stride, .len = 48}},
            {.ent = 2, .cls = NVN_GPU_RES_UBO, .u.b = {.buf = u_3d_fs, .off = 2 * ubo_stride, .len = 64}},
        };
        nvn_gpu_pass_begin(cmd, &pass);
        nvn_gpu_set_pipe(cmd, p_3d);
        nvn_gpu_bind(cmd, NVN_GPU_SH_VS, bv_3d, 2);
        nvn_gpu_bind(cmd, NVN_GPU_SH_FS, bf_3d, 3);
        nvn_gpu_draw(cmd, &tri);
        nvn_gpu_pass_end(cmd);
        nvn_gpu_copy_tex_buf(cmd, rt, 0, 0, NULL, readback, 4 * RT_BYTES, RT_W * 4, RT_BYTES);
    }

    // Draw 6 (mode_on): p_fm (PRE 1 canonical dyn UBO + FS 9 static UBOs!)
    // v_col = (0.4, 0.4, 0), s = 9*(0.04, 0.08, 0) = (0.36, 0.72, 0)
    // o = 0.25*(0.4,0.4,0) + 0.5*(0.36,0.72,0) = (0.28, 0.46, 0) -> RGBA (71, 117, 0, 255)
    if (mode_on && p_fm) {
        nvn_gpu_binding bf_m[9];
        for (int i = 0; i < 9; i++) {
            bf_m[i] = (nvn_gpu_binding){
                .ent = (uint32_t)i, .cls = NVN_GPU_RES_UBO,
                .u.b = {.buf = u_many, .off = (uint64_t)i * ubo_stride, .len = 16},
            };
        }
        nvn_gpu_pass_begin(cmd, &pass);
        nvn_gpu_set_pipe(cmd, p_fm);
        nvn_gpu_bind(cmd, NVN_GPU_SH_VS, bv_a0, 2);
        nvn_gpu_bind(cmd, NVN_GPU_SH_FS, bf_m, 9);
        nvn_gpu_push(cmd, NVN_GPU_SH_VS, 0, vs_mul, sizeof vs_mul);
        nvn_gpu_draw(cmd, &tri);
        nvn_gpu_pass_end(cmd);
        nvn_gpu_copy_tex_buf(cmd, rt, 0, 0, NULL, readback, 5 * RT_BYTES, RT_W * 4, RT_BYTES);
    }

    if (finish_cmd(cmd)) {
        const uint8_t *p0 = buf_cpu(readback) + 0 * RT_BYTES;
        const uint8_t *p1 = buf_cpu(readback) + 1 * RT_BYTES;
        const uint8_t *p2 = buf_cpu(readback) + 2 * RT_BYTES;
        CHECK(px_near(p0, 102, 51, 51, 255), "draw1 p_a@0 got (%u,%u,%u,%u) want (102,51,51,255)", p0[0], p0[1], p0[2], p0[3]);
        CHECK(px_near(p1, 26, 153, 51, 255), "draw2 p_a@dyn1 got (%u,%u,%u,%u) want (26,153,51,255)", p1[0], p1[1], p1[2], p1[3]);
        CHECK(px_near(p2, 128, 51, 51, 255), "draw3 p_b got (%u,%u,%u,%u) want (128,51,51,255)", p2[0], p2[1], p2[2], p2[3]);
        if (mode_on && p_m) {
            const uint8_t *p3 = buf_cpu(readback) + 3 * RT_BYTES;
            CHECK(px_near(p3, 99, 71, 51, 255), "draw4 p_m(9 static PRE UBO + canonical dyn FS UBO) got (%u,%u,%u,%u) want (99,71,51,255)", p3[0], p3[1], p3[2], p3[3]);
            // 0.25 × VS + 0.75 × FS。两张表的 dummy 互换，绑错阶段或采到表尾都能从颜色看出。
            const uint8_t want[2][3] = {{51, 26, 153}, {0, 51, 153}};
            for (int i = 0; i < 2; i++) for (int j = 0; j < RT_W * RT_H; j++) {
                const uint8_t *px = buf_cpu(readback) + (6 + i) * RT_BYTES + j * 4;
                CHECK(px_near(px, want[i][0], want[i][1], want[i][2], 255),
                      "pool pipe %d pixel %d got (%u,%u,%u,%u)", i, j, px[0], px[1], px[2], px[3]);
            }
            if (!g_fail) puts("GPL_SETS_POOL split -> FS -> VS+FS -> split");
        }
        if (p_3d) {
            const uint8_t *p4 = buf_cpu(readback) + 4 * RT_BYTES;
            CHECK(px_near(p4, 77, 77, 51, 255), "draw5 p_3d(3D-shape sentinel) got (%u,%u,%u,%u) want (77,77,51,255)", p4[0], p4[1], p4[2], p4[3]);
        }
        if (mode_on && p_fm) {
            const uint8_t *p5 = buf_cpu(readback) + 5 * RT_BYTES;
            CHECK(px_near(p5, 71, 117, 0, 255), "draw6 p_fm(canonical dyn PRE + 9 static FS UBO) got (%u,%u,%u,%u) want (71,117,0,255)", p5[0], p5[1], p5[2], p5[3]);
        }
    }

cleanup:
    if (samplers) nvn_gpu_pool_release(samplers);
    if (vs_images) nvn_gpu_pool_release(vs_images);
    if (fs_images) nvn_gpu_pool_release(fs_images);
    if (green_view) nvn_gpu_view_release(green_view);
    if (green) nvn_gpu_tex_release(green);
    if (green_up) nvn_gpu_buf_release(green_up, NULL, NULL);
    if (samp) nvn_gpu_samp_release(samp);
    if (rt_view) nvn_gpu_view_release(rt_view);
    if (tex_view) nvn_gpu_view_release(tex_view);
    if (rt) nvn_gpu_tex_release(rt);
    if (src_tex) nvn_gpu_tex_release(src_tex);
    if (tex_up) nvn_gpu_buf_release(tex_up, NULL, NULL);
    if (u_shared) nvn_gpu_buf_release(u_shared, NULL, NULL);
    if (u_extra) nvn_gpu_buf_release(u_extra, NULL, NULL);
    if (u_many) nvn_gpu_buf_release(u_many, NULL, NULL);
    if (u_3d_vs) nvn_gpu_buf_release(u_3d_vs, NULL, NULL);
    if (u_3d_fs) nvn_gpu_buf_release(u_3d_fs, NULL, NULL);
    if (s_shared) nvn_gpu_buf_release(s_shared, NULL, NULL);
    if (readback) nvn_gpu_buf_release(readback, NULL, NULL);

done:
    if (vs_plain) nvn_gpu_shader_release(vs_plain);
    if (vs_pool) nvn_gpu_shader_release(vs_pool);
    if (fs_pool) nvn_gpu_shader_release(fs_pool);
    free(m_plain); free(m_vpool); free(m_fpool);
    if (sh_vsa) nvn_gpu_shader_release(sh_vsa);
    if (sh_vsb) nvn_gpu_shader_release(sh_vsb);
    if (sh_vsm) nvn_gpu_shader_release(sh_vsm);
    if (sh_fs)  nvn_gpu_shader_release(sh_fs);
    if (sh_vs3d) nvn_gpu_shader_release(sh_vs3d);
    if (sh_fs3d) nvn_gpu_shader_release(sh_fs3d);
    if (sh_fsm)  nvn_gpu_shader_release(sh_fsm);
    free(m_vsa); free(m_vsb); free(m_vsm); free(m_fs);
    free(m_vs3d); free(m_fs3d); free(m_fsm);
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    const char *shader_dir = argv[1];
    const char *mode = argv[2];
    if (!strcmp(mode, "--gpl-sets-on")) {
        g_flag_stage_sets = 1; g_flag_no_gpl = 0; /* the layout under test; llvmpipe defaults to off */
    } else if (!strcmp(mode, "--gpl-sets-off")) {
        g_flag_stage_sets = 0; g_flag_no_gpl = 0;  /* explicit =0 troubleshooting & negative control */
    } else if (!strcmp(mode, "--no-gpl")) {
        g_flag_stage_sets = 1; g_flag_no_gpl = 1; /* forced on, but !use_gpl keeps it off */
        setenv("debug.s2a.nvk_pipe_gpl", "0", 1);
    } else {
        return 2;
    }

    char why[256] = {0};
    if (s2a_vk_device_create(&g_dev, why, sizeof why)) {
        fprintf(stderr, "create device failed: %s\n", why);
        return 2;
    }
    g_desc.host_device = &g_dev;
    g_desc.app_label = "gpl-stage-sets";
    if (!open_backend()) return 2;

    run_case(shader_dir, mode);

    nvn_gpu_err err = {0};
    CHECK(OK(nvn_gpu_close(S2A_TEST_FENCE_NS, &err)), "close backend: %s", err.why);
    CHECK(!s2a_vk_device_destroy(&g_dev, 1), "destroy device");
    printf("gpl-stage-sets %s: failures=%d\n", mode, g_fail);
    return g_fail ? 1 : 0;
}
