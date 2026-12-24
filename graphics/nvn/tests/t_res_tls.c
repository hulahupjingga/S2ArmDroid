// SPDX-License-Identifier: Apache-2.0
// 真回放路径加宿主后端替身，核线程内状态的初值与 AFBC 跨线程作废。
#define main replay_main
#include "t_nvn_replay.c"
#undef main

enum { REPLACEMENTS = 16, VIEW_ID = 40 };
struct worker_state {
    tex_t tex[REPLACEMENTS];
    atomic_int done;
    int initial[5], own[5], upgrades;
    uint64_t generation;
};

void test_res_tls_snapshot(int id, uint8_t dtt, int state[5]);
size_t test_res_vm_size(void);
int test_res_slot_owns(int slot, nvn_gpu_view view);

int nvn_gpu_tex_copy_storage(nvn_gpu_cmd c, nvn_gpu_tex src, nvn_gpu_tex dst) {
    return c && src && dst && src != dst;
}

int nvn_gpu_tex_view_format_upgrade(nvn_gpu_tex t, uint32_t format, int attachment) {
    (void)t; (void)format; (void)attachment;
    return 0;
}

static void *replace_storage(void *arg) {
    struct worker_state *w = arg;
    test_res_tls_snapshot(VIEW_ID, NVN_TEXTURE_TARGET_2D + 1, w->initial);
#ifdef S2A_REPLAY_LINKED
    struct rp_res_tls *ctx = rp_view_track_begin_ctx();
    rp_decl_where_ctx(ctx, 1, 19, NULL);
    struct rp_view_track track;
    (void)rp_view_track_end_ctx(ctx, &track);
#else
    rp_decl_where(1, 19, NULL);
#endif
    test_res_tls_snapshot(VIEW_ID, NVN_TEXTURE_TARGET_2D + 1, w->own);
    for (int i = 0; i < REPLACEMENTS; i++)
        w->upgrades += rp_tex_ensure_storage(&w->tex[i], &g_fake_cmd);
    w->generation = rp_tex_afbc_generation();
    atomic_store_explicit(&w->done, 1, memory_order_release);
    return NULL;
}

static void expect_state(const char *name, int condition) {
    if (!condition) printf("RED %s\n", name);
    CHECK(condition);
}

static void t_res_tls(void) {
    static const int initial[] = {-1, -1, -1, 0, -1};
    const uint8_t dtt = NVN_TEXTURE_TARGET_2D + 1;
    int before[5], after[5];
    test_res_tls_snapshot(VIEW_ID, dtt, before);
    expect_state("initial-sentinels", !memcmp(initial, before, sizeof initial));
    // struct vm_ent 含 8 个 64 位字段（含新增 dirty-log lser）+ 6 个 32 位字段 + 7 个 8 位字段 = 95B 有效载荷，8B 对齐后 96B。
    if (sizeof(void *) == 8) expect_state("memo-size", test_res_vm_size() == 96);

    nvn_be_sub_begin();
    res_fresh();
    tex_t sampled = mk_tex(8800, 0x10000, NVN_FORMAT_RGBA8, 16, 16, 1, 0);
    nvn_be_reg_tex(VIEW_ID, &sampled, NULL);
    rp_view_pin_begin();
    nvn_gpu_view first = rp_view_by_id_decl(VIEW_ID, dtt, 0, 0, &g_fake_cmd, NULL);
    expect_state("registered-view", first && rp_view_by_id_decl(VIEW_ID, dtt, 0, 0, &g_fake_cmd, NULL) == first);
#ifdef S2A_REPLAY_LINKED
    struct rp_res_tls *ctx = rp_view_track_begin_ctx();
    rp_decl_where_ctx(ctx, 4, 71, NULL);
    expect_state("ctx-view", rp_view_by_id_decl_ctx(ctx, VIEW_ID, dtt, 0, 0, &g_fake_cmd, NULL) == first);
    struct rp_view_track track;
    (void)rp_view_track_end_ctx(ctx, &track);
#else
    rp_decl_where(4, 71, NULL);
#endif
    test_res_tls_snapshot(VIEW_ID, dtt, before);
    expect_state("registered-slot", before[0] == -1 && before[4] == -1);
    expect_state("local-pin-location", before[1] == 4 && before[2] == 71 && before[3] == 1);

    struct worker_state worker = {0};
    for (int i = 0; i < REPLACEMENTS; i++)
        worker.tex[i] = mk_tex(9000 + (uint64_t)i, 0x20000 + i * 0x10000, NVN_FORMAT_RGBA8, 16, 16, 1, 0);
    const uint64_t gen = rp_tex_afbc_generation();
    uint64_t observed = gen;
    pthread_t th;
    if (pthread_create(&th, NULL, replace_storage, &worker)) {
        CHECK(0);
    } else {
        while (!atomic_load_explicit(&worker.done, memory_order_acquire)) {
            const uint64_t next = rp_tex_afbc_generation();
            if (next > observed) observed = next;
        }
        pthread_join(th, NULL);
        expect_state("thread-initial", !memcmp(initial, worker.initial, sizeof initial));
        expect_state("thread-location", worker.own[1] == 1 && worker.own[2] == 19 && worker.own[3] == 0);
        expect_state("real-storage-replacements", worker.upgrades == REPLACEMENTS && worker.generation == gen + REPLACEMENTS);
        const uint64_t after_gen = rp_tex_afbc_generation();
        printf("AFBC 跨线程代号：期望增加 %u → 增加 %llu\n", REPLACEMENTS, (unsigned long long)(after_gen - gen));
        expect_state("shared-afbc-generation", after_gen == gen + REPLACEMENTS && observed <= after_gen);
        test_res_tls_snapshot(VIEW_ID, dtt, after);
        expect_state("thread-isolation", !memcmp(before, after, sizeof before));
    }

    const uint8_t array_dtt = NVN_TEXTURE_TARGET_2D_ARRAY + 1;
    nvn_gpu_view array = rp_view_by_id_decl(VIEW_ID, array_dtt, 0, 0, &g_fake_cmd, NULL);
    expect_state("ring-view", array && array != first && rp_view_by_id_decl(VIEW_ID, array_dtt, 0, 0, &g_fake_cmd, NULL) == array);
    test_res_tls_snapshot(VIEW_ID, array_dtt, after);
    expect_state("ring-slot", after[4] == after[0] && test_res_slot_owns(after[0], array));
    rp_decl_where(-1, -1, NULL);
    rp_view_pin_end();
    test_res_tls_snapshot(VIEW_ID, dtt, after);
    expect_state("local-unpin", after[1] == -1 && after[2] == -1 && after[3] == 0 && rp_view_pin_pending() == 0);
#ifdef S2A_REPLAY_LINKED
    // 已有采样图走真实换底分支。永久缺用途只留空该槽，临时分配失败必须上报，两者都不能丢掉旧图。
    nvn_gpu_tex old = rp_tex_backend_by_serial(sampled.serial);
    nvn_gpu_view v = NULL;
    CHECK(old && !(old->d.usage & NVN_GPU_TEX_STORAGE));
    g_image_create_error = NVN_GPU_E_UNSUPPORTED;
    CHECK(!rp_image_pool_view(&sampled, NULL, &g_fake_cmd, &v) && !v && rp_tex_backend_by_serial(sampled.serial) == old);
    g_image_create_error = NVN_GPU_E_OOM;
    CHECK(rp_image_pool_view(&sampled, NULL, &g_fake_cmd, &v) && !v && rp_tex_backend_by_serial(sampled.serial) == old);
    g_image_create_error = 0;
    CHECK(!rp_image_pool_view(&sampled, NULL, &g_fake_cmd, &v) && v && v->of != old && (v->of->d.usage & NVN_GPU_TEX_STORAGE));
#endif
    nvn_be_sub_commit();
    fake_complete(NVN_GPU_DONE_OK);
    res_fresh();
}

// 仅这个替身提供换底。先核取视图前的存储，避免取视图自行恢复原图掩盖漏掉的恢复。
static void test_storage_proxy(const tex_t *t) {
    CHECK(rp_tex_ensure_storage(t, &g_fake_cmd));
    nvn_gpu_tex full = rp_tex_backend_by_serial(t->serial);
    CHECK(full && full->d.d.width == 256 && full->d.d.levels == 4 && (full->d.usage & NVN_GPU_TEX_STORAGE));
    expect_state("storage-proxy-restored", rp_tex_resolve(t, &g_fake_cmd) == full);
}

int main(void) {
    setenv("T_VIEW_MEMO", "1", 1);
    t_res_tls();
    t_decl_view_1d();
    g_caps_norender = g_caps_stor[0] = NVN_FORMAT_R8;   // 采样图可回收、可补存储用途，不走 AFBC
    CHECK(pool_reclaim_run(125, test_storage_proxy));
    g_caps_norender = ~0u; g_caps_stor[0] = 0;
    if (!g_fail) printf("✓ t_res_tls：%d 检查全过\n", g_checks);
    return g_fail != 0;
}
