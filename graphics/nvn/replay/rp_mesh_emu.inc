// SPDX-License-Identifier: Apache-2.0
// 任务 / 网格计算仿真（设备没有 VK_EXT_mesh_shader，DirectShaderCompiler 结果里的 meshEmu 节）。rp_draw.c 内联。
//   GPU 上跑：prepare 核写交换缓冲头；任务计算核写载荷 + 派生数；scan 核前缀和出网格组表与绘制参数；
//   网格计算核写顶点记录与索引（每网格组固定 MaxP*3 条索引，无三角形处写退化索引）；最后用生成的顶点着色器做普通索引间接绘制。
//   交换缓冲是回放自持的一块（懒建，会话内复用，每笔开始用 full barrier 与前一笔的顶点 / 索引读排开）。
#include "rp_mesh_emu_spv.h"
enum { MESH_EMU_XO_BYTES = 32 << 20, MESH_EMU_HEADER_WORDS = 64 };
static nvn_gpu_buf g_mesh_xo_buf;
static int g_mesh_xo_bad;
static struct { nvn_gpu_pipe prepare, scan; int bad; } g_mex;

static void mesh_emu_reset(void) {
    if (g_mesh_xo_buf) nvn_gpu_buf_release(g_mesh_xo_buf, NULL, NULL);
    g_mesh_xo_buf = NULL; g_mesh_xo_bytes = 0; g_mesh_xo_bad = 0;
    memset(&g_mex, 0, sizeof g_mex);
    g_mesh_xo = (nvn_gpu_slice){0}; g_mesh_emu_index_off = 0;
}
static int mesh_emu_xo_get(const void *rec) {
    if (g_mesh_xo_buf) return 1;
    if (g_mesh_xo_bad) return 0;
    nvn_gpu_err err = {0}; nvn_gpu_buf b = NULL;
    nvn_gpu_rc rc = nvn_gpu_buf_create(MESH_EMU_XO_BYTES, NVN_GPU_MEM_SHARED, NULL, &b, &err);
    if (!nvn_gpu_ok(rc) || !b) {
        if (nvn_unimpl("draw", "mesh_emu_exchange_alloc_failed", rec) == 1 && err.why[0]) nvn_plat_log(NVN_PLAT_LOG_RED, "draw", err.why);
        g_mesh_xo_bad = 1; return 0;
    }
    g_mesh_xo_buf = b; g_mesh_xo_bytes = MESH_EMU_XO_BYTES;
    return 1;
}
static nvn_gpu_pipe mesh_emu_make_pipe(const uint32_t *spv, size_t words, const nvn_gpu_layout_ent *ent, uint32_t nent,
                                       uint32_t push_bytes, const char *name, const void *rec) {
    nvn_gpu_layout lay; memset(&lay, 0, sizeof lay);
    lay.ent = ent; lay.nent = nent; lay.push_bytes = push_bytes; lay.id_src = "s2a-mesh-emu-helper";
    nvn_gpu_shader_src ss; memset(&ss, 0, sizeof ss);
    ss.stage = NVN_GPU_SH_CS; ss.kind = NVN_GPU_BLOB_SPIRV; ss.entry = "main"; ss.layout = &lay;
    ss.blob = spv; ss.bytes = words * sizeof(uint32_t);
    nvn_gpu_err err = {0}; nvn_gpu_stage_desc sd; memset(&sd, 0, sizeof sd);
    nvn_gpu_pipe pipe = NULL;
    if (nvn_gpu_ok(nvn_gpu_shader_load(&ss, &sd.sh, &err))) {
        if (!nvn_gpu_ok(nvn_gpu_cpipe_get(&sd, NVN_GPU_PIPE_SYNC, &pipe, &err))) pipe = NULL;
        nvn_gpu_shader_release(sd.sh);
    }
    if (!pipe) {
        if (nvn_unimpl("draw", name, rec) == 1 && err.why[0]) nvn_plat_log(NVN_PLAT_LOG_RED, "draw", err.why);
    }
    return pipe;
}
static int mesh_emu_helpers(const void *rec) {
    if (g_mex.prepare && g_mex.scan) return 1;
    if (g_mex.bad) return 0;
    nvn_gpu_layout_ent ent[2]; memset(ent, 0, sizeof ent);
    for (int i = 0; i < 2; i++) {
        ent[i].binding = (uint16_t)i; ent[i].cls = NVN_GPU_RES_SSBO; ent[i].count = 1; ent[i].stages = 1u << NVN_GPU_SH_CS;
        ent[i].access = i ? NVN_GPU_ACC_R : (NVN_GPU_ACC_R | NVN_GPU_ACC_W);
    }
    nvn_gpu_pipe prep = mesh_emu_make_pipe(rp_mesh_emu_prepare_spv, sizeof rp_mesh_emu_prepare_spv / sizeof rp_mesh_emu_prepare_spv[0], ent, 2, 40, "mesh_emu_prepare_pipeline", rec);
    nvn_gpu_layout_ent ent1[1]; memset(ent1, 0, sizeof ent1);
    ent1[0].binding = 0; ent1[0].cls = NVN_GPU_RES_SSBO; ent1[0].count = 1; ent1[0].stages = 1u << NVN_GPU_SH_CS; ent1[0].access = NVN_GPU_ACC_R | NVN_GPU_ACC_W;
    nvn_gpu_pipe scan = mesh_emu_make_pipe(rp_mesh_emu_scan_spv, sizeof rp_mesh_emu_scan_spv / sizeof rp_mesh_emu_scan_spv[0], ent1, 1, 0, "mesh_emu_scan_pipeline", rec);
    if (!prep || !scan) { g_mex.bad = 1; return 0; }
    g_mex.prepare = prep; g_mex.scan = scan;
    return 1;
}
static nvn_gpu_pipe mesh_emu_stage_pipe(nvn_gpu_cmd c, const struct rp_prog *sp, const void *rec) {
    (void)c;
    uint64_t key = (uint64_t)(uintptr_t)sp;
    nvn_gpu_pipe cp = nvn_hm_get(&g_cpipes, &key);
    if (cp) return cp;
    uint64_t bkey[2] = {(uint64_t)(uintptr_t)sp, (uint64_t)(uintptr_t)sp->sh[0]};
    if (nvn_hm_get(&g_cpipe_bad, bkey)) return NULL;
    nvn_gpu_stage_desc cs; memset(&cs, 0, sizeof cs); cs.sh = sp->sh[0]; nvn_gpu_err err = {0};
    rp_host_block_begin();
    const uint64_t lc0 = rp_fu_now();
    nvn_gpu_rc cr = nvn_gpu_cpipe_get(&cs, NVN_GPU_PIPE_SYNC, &cp, &err);
    lfs_add(LFS_CPIPE, lc0);
    rp_host_block_end();
    if (!nvn_gpu_ok(cr) || !cp) {
        if (nvn_unimpl("gpu", "mesh_emu_compute_pipeline", rec) == 1) nvn_plat_log(NVN_PLAT_LOG_RED, "gpu", err.why);
        if (cr.code != NVN_GPU_E_STOPPED) nvn_hm_put(&g_cpipe_bad, bkey, (void *)(uintptr_t)1);
        g_skips++;
        return NULL;
    }
    nvn_hm_put(&g_cpipes, &key, cp);
    return cp;
}
static void mesh_emu_bind_helper(nvn_gpu_cmd c, nvn_gpu_pipe pipe, nvn_gpu_buf xo, uint32_t xo_len,
                                 nvn_gpu_slice params, int with_params) {
    nvn_gpu_set_pipe(c, pipe);
    nvn_gpu_binding b[2]; memset(b, 0, sizeof b);
    b[0].ent = 0; b[0].cls = NVN_GPU_RES_SSBO; b[0].u.b.buf = xo; b[0].u.b.off = 0; b[0].u.b.len = xo_len;
    if (with_params) { b[1].ent = 1; b[1].cls = NVN_GPU_RES_SSBO; b[1].u.b.buf = params.buf; b[1].u.b.off = params.off; b[1].u.b.len = 32; }
    nvn_gpu_bind(c, NVN_GPU_SH_CS, b, with_params ? 2u : 1u);
}
static int mesh_emu_dispatch(nvn_gpu_cmd c, const struct rp_prog *gp, const p_draw *dr, const p_draw_idx *di, const void *rec) {
    struct rp_rec *const R = rp_rec_cur;
    (void)di;
    const struct rp_mesh_emu *me = gp ? gp->mesh_emu : NULL;
    if (!me || !me->present) { skip("mesh_emulation_missing", rec); return 0; }
    if (me->max_v < 1 || me->max_p < 1 || me->record_words < 4) { skip("mesh_emulation_invalid", rec); return 0; }
    if (!g_mesh_sl.buf) { skip("mesh_params_unprepared", rec); return 0; }
    if (!mesh_emu_xo_get(rec) || !mesh_emu_helpers(rec)) { skip("mesh_emu_helpers_unavailable", rec); return 0; }
    uint64_t budget = MESH_EMU_XO_BYTES / 4;
    uint64_t max_tasks = 0, task_words = 0;
    if (me->has_task) {
        uint64_t per_task = 1ull + (uint64_t)me->payload_words;
        uint64_t room = budget > MESH_EMU_HEADER_WORDS ? budget - MESH_EMU_HEADER_WORDS : 0;
        uint64_t fit = per_task > 0 ? room / (per_task + 1) : 0;
        if (fit < 1) { skip("mesh_emu_exchange_too_small", rec); return 0; }
        uint64_t hint = (dr && dr->ind) ? 4096u : (uint64_t)(dr ? dr->count : 0);
        if (hint > fit) hint = fit;
        if (hint > 4096u) hint = 4096u;
        if (hint < 1) hint = 1;
        max_tasks = hint; task_words = max_tasks * per_task;
    }
    uint64_t room = budget - MESH_EMU_HEADER_WORDS - task_words;
    uint64_t vper = me->prim_attrs ? (uint64_t)me->max_p * 3u : (uint64_t)me->max_v;
    uint64_t per_mesh = vper * (uint64_t)me->record_words + (uint64_t)me->max_p * 3u + (me->has_task ? 1u : 0u);
    uint64_t max_meshes = per_mesh ? room / per_mesh : 0;
    if (max_meshes > 65535u) max_meshes = 65535u;
    if (max_meshes < 1) { skip("mesh_emu_exchange_too_small", rec); return 0; }
    uint64_t count_off = MESH_EMU_HEADER_WORDS;
    uint64_t payload_off = (count_off + max_tasks + 3u) & ~3ull;
    uint64_t group_off = (payload_off + max_tasks * (uint64_t)me->payload_words + 3u) & ~3ull;
    uint64_t vertex_off = (group_off + (me->has_task ? max_meshes : 0) + 3u) & ~3ull;
    uint64_t index_off = (vertex_off + max_meshes * vper * (uint64_t)me->record_words + 3u) & ~3ull;
    uint64_t total_words = (index_off + max_meshes * (uint64_t)me->max_p * 3u + 3u) & ~3ull;
    if (total_words > budget) { skip("mesh_emu_exchange_too_small", rec); return 0; }
    uint32_t cfg[10] = {(uint32_t)count_off, (uint32_t)payload_off, (uint32_t)group_off, (uint32_t)max_tasks,
                        (uint32_t)max_meshes, me->payload_words, me->max_p, (uint32_t)vertex_off, (uint32_t)index_off,
                        (uint32_t)(me->has_task ? 0u : 1u)};
    rp_pass_flush(c);
    g_mesh_xo = (nvn_gpu_slice){.buf = g_mesh_xo_buf, .off = 0};
    g_mesh_emu_index_off = (uint32_t)index_off;
    nvn_gpu_barrier(c, 0);   // 上一笔绘制读过交换缓冲：先排开，再让本笔的 prepare 覆写
    rp_access_clear(&g_compute_access);
    mesh_emu_bind_helper(c, g_mex.prepare, g_mesh_xo_buf, g_mesh_xo_bytes, g_mesh_sl, 1);
    nvn_gpu_push(c, NVN_GPU_SH_CS, 0, cfg, sizeof cfg);
    nvn_gpu_dispatch(c, g_mex.prepare, 1, 1, 1, NULL, 0);
    nvn_gpu_barrier(c, NVN_BARRIER_INVALIDATE_SHADER_BIT);
    static nvn_gpu_view tv[2][RP_PROG_ENT_MAX];
    static nvn_gpu_samp ts[2][RP_PROG_ENT_MAX];
    static tex_t img_snap[2][RP_PROG_ENT_MAX];
    const tex_t *images[2][RP_PROG_ENT_MAX];
    memset(tv, 0, sizeof tv); memset(ts, 0, sizeof ts); memset(images, 0, sizeof images);
    int ok = 0;
    rp_view_pin_begin();
    nvn_gpu_pipe tp = NULL, mp = NULL;
    if (me->has_task) {
        const struct rp_prog *sp = &me->task;
        int no_retry = 1;
        const char *why = compute_views(c, &sp, NVN_GPU_SH_TCS, &no_retry, tv[0], ts[0], img_snap[0], images[0], rec);
        if (why) { if (why != k_cs_skipped) skip(why, rec); goto done; }
        for (uint32_t i = 0; i < sp->nent[0]; i++) if (images[0][i] && (sp->ent[0][i].access & NVN_GPU_ACC_W)) rp_tex_mark_gpu_written(images[0][i]);
        tp = mesh_emu_stage_pipe(c, &me->task, rec);
        if (!tp) goto done;
        { int gm_any = 0, gm_wr = 0;
          for (uint32_t i = 0; i < sp->nent[0]; i++) { uint8_t k = sp->ent[0][i].src_kind; if (k == NVN_RB_GMEM) gm_any = 1; else if (k == NVN_RB_GMEML) { gm_any = 1; gm_wr = 1; } }
          if (gm_any) { const char *why = gm_prepare(c, NVN_GPU_SH_CS, gm_wr); if (why) { skip(why, rec); goto done; } } }
        nvn_gpu_set_pipe(c, tp);
        g_pipe = NULL; g_pipe_cmd = NULL; rp_dirty_all();
        g_bind_vac = 1;
        { const int bound = bind_stage_at(R, c, &me->task, 0, NVN_GPU_SH_TCS, 0, tv[0], ts[0], NULL, rec);
          g_bind_vac = 0;
          if (!bound) goto done; }
        nvn_gpu_dispatch(c, tp, 0, 0, 0, g_mesh_xo_buf, 20 * 4);
        nvn_gpu_barrier(c, NVN_BARRIER_INVALIDATE_SHADER_BIT);
        mesh_emu_bind_helper(c, g_mex.scan, g_mesh_xo_buf, g_mesh_xo_bytes, g_mesh_sl, 0);
        nvn_gpu_dispatch(c, g_mex.scan, 1, 1, 1, NULL, 0);
        nvn_gpu_barrier(c, NVN_BARRIER_INVALIDATE_SHADER_BIT);
    }
    {
        const struct rp_prog *sp = &me->mesh;
        int no_retry = 1;
        const char *why = compute_views(c, &sp, NVN_GPU_SH_TES, &no_retry, tv[1], ts[1], img_snap[1], images[1], rec);
        if (why) { if (why != k_cs_skipped) skip(why, rec); goto done; }
        for (uint32_t i = 0; i < sp->nent[0]; i++) if (images[1][i] && (sp->ent[0][i].access & NVN_GPU_ACC_W)) rp_tex_mark_gpu_written(images[1][i]);
        mp = mesh_emu_stage_pipe(c, &me->mesh, rec);
        if (!mp) goto done;
        { int gm_any = 0, gm_wr = 0;
          for (uint32_t i = 0; i < sp->nent[0]; i++) { uint8_t k = sp->ent[0][i].src_kind; if (k == NVN_RB_GMEM) gm_any = 1; else if (k == NVN_RB_GMEML) { gm_any = 1; gm_wr = 1; } }
          if (gm_any) { const char *why = gm_prepare(c, NVN_GPU_SH_CS, gm_wr); if (why) { skip(why, rec); goto done; } } }
        nvn_gpu_set_pipe(c, mp);
        g_pipe = NULL; g_pipe_cmd = NULL; rp_dirty_all();
        g_bind_vac = 1;
        { const int bound = bind_stage_at(R, c, &me->mesh, 0, NVN_GPU_SH_TES, 0, tv[1], ts[1], NULL, rec);
          g_bind_vac = 0;
          if (!bound) goto done; }
        nvn_gpu_dispatch(c, mp, 0, 0, 0, g_mesh_xo_buf, 8 * 4);
        nvn_gpu_compute_to_graphics(c);
        ok = 1;
    }
done:
    for (int s = 0; s < 2; s++) {
        const struct rp_prog *sp = s == 0 ? &me->task : &me->mesh;
        if (s == 0 && !me->has_task) continue;
        for (uint32_t i = 0; i < sp->nent[0]; i++) if (texel_tmp(&sp->ent[0][i]) && tv[s][i]) nvn_gpu_view_release(tv[s][i]);
    }
    rp_view_pin_end();
    return ok;
}
