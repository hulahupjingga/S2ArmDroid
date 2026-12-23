// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// NVN2 一维任务/网格绘制。与库件包装和拉取 VS 共用同一份字偏移 ABI。
// 只有图形尾段进入普通绘制路径，计算段借用图形槽 3/4，不改写 rp_S。
#include "../../../android/native/direct/spirv_mesh_helpers.h"

static nvn_gpu_pipe mesh_schedule, mesh_expand;
// 按客体着色器对共享容量，与片元变体无关。散列表扩容会搬槽，段回调只带稳定的编号。
// 提交与完成可以并发。重开会话推进编号起点，迟到的旧回调既不解引用旧表，也不更新新表。
enum { MESH_GROUP_LIMIT = 65535 };
struct mesh_key { uint8_t ts[8], ms[8], has_task; };
struct mesh_need { uint32_t tasks, meshes; };
static pthread_mutex_t mesh_mu = PTHREAD_MUTEX_INITIALIZER;
static nvn_hmap mesh_keys = {.klen=sizeof(struct mesh_key)};
static struct mesh_need *mesh_seen;
static uint32_t mesh_base, mesh_cap;

static void mesh_reset(void) {
    mesh_schedule = mesh_expand = NULL;   // 管线归后端会话缓存，模块的装载引用当场交回
    pthread_mutex_lock(&mesh_mu);
    mesh_base += mesh_keys.n;
    free(mesh_keys.slots); nvn_hm_init(&mesh_keys, sizeof(struct mesh_key));
    free(mesh_seen); mesh_seen = NULL; mesh_cap = 0;
    pthread_mutex_unlock(&mesh_mu);
}

static int mesh_lookup(const struct rp_mesh *m, uint32_t *tag, struct mesh_need *need, const void *rec) {
    struct mesh_key key = {.has_task=!!m->ts};
    if (!rp_shader_stage_key(4, key.ms) || (m->ts && !rp_shader_stage_key(3, key.ts)))
        return skip("mesh_stage_key_missing", rec);
    pthread_mutex_lock(&mesh_mu);
    uint32_t id = (uint32_t)(uintptr_t)nvn_hm_get(&mesh_keys, &key);
    if (!id) {
        if (mesh_keys.n == mesh_cap) {
            uint32_t cap = mesh_cap ? mesh_cap * 2 : 64;
            struct mesh_need *v = cap > mesh_cap ? realloc(mesh_seen, (size_t)cap * sizeof *v) : NULL;
            if (!v) {
                pthread_mutex_unlock(&mesh_mu);
                return skip("mesh_history_alloc", rec);
            }
            mesh_seen = v; mesh_cap = cap;
        }
        id = mesh_keys.n + 1;
        mesh_seen[id - 1] = (struct mesh_need){0};
        nvn_hm_put(&mesh_keys, &key, (void *)(uintptr_t)id);
    }
    *need = mesh_seen[id - 1];
    *tag = mesh_base + id - 1;
    pthread_mutex_unlock(&mesh_mu);
    return 1;
}

static uint32_t mesh_capacity(uint32_t seen, uint32_t floor) {
    if (seen >= MESH_GROUP_LIMIT) return MESH_GROUP_LIMIT;
    uint32_t n = seen + (seen + 3) / 4;
    return n < floor ? floor : n > MESH_GROUP_LIMIT ? MESH_GROUP_LIMIT : n;
}
static void mesh_complete(const void *cpu, uint32_t tag) {
    const struct nvk_mesh_xo_hdr *h = cpu;
    pthread_mutex_lock(&mesh_mu);
    uint32_t i = tag - mesh_base;
    if (i >= mesh_keys.n) { pthread_mutex_unlock(&mesh_mu); return; }
    struct mesh_need *need = &mesh_seen[i];
    if (h->task_cap && h->requested > need->tasks) need->tasks = h->requested;
    if (h->actual_mesh_groups > need->meshes) need->meshes = h->actual_mesh_groups;
    pthread_mutex_unlock(&mesh_mu);
    if (h->guard_tripped) nvn_unimpl("draw", "mesh_loop_guard", NULL);
    if ((h->task_cap && h->requested > h->task_cap) || h->actual_mesh_groups > h->mesh_cap) {
        if (nvn_unimpl("draw", "mesh_exchange_clamped", NULL) == 1) {
            char msg[160];
            snprintf(msg, sizeof msg, "任务/网格组数超出交换缓冲：请求 %u，任务上限 %u，网格 %u/%u",
                     h->requested, h->task_cap, h->actual_mesh_groups, h->mesh_cap);
            nvn_plat_log(NVN_PLAT_LOG_RED, "draw", msg);
        }
    }
}

static nvn_gpu_pipe mesh_pipeline(nvn_gpu_shader sh, const uint64_t *key) {
    nvn_gpu_stage_desc sd = {.sh = sh};
    nvn_gpu_pipe pipe = NULL;
    nvn_gpu_err err = {0};
    rp_host_block_begin();
    nvn_gpu_rc rc = nvn_gpu_cpipe_get(&sd, NVN_GPU_PIPE_SYNC, &pipe, &err);
    rp_host_block_end();
    if (nvn_gpu_ok(rc)) return pipe;
    if (key && (rc.code == NVN_GPU_E_LAYOUT || rc.code == NVN_GPU_E_ARG || rc.code == NVN_GPU_E_UNSUPPORTED))
        nvn_hm_put(&g_cpipe_bad, key, (void *)(uintptr_t)1);
    nvn_plat_log(NVN_PLAT_LOG_RED, "draw", err.why);
    return NULL;
}
static nvn_gpu_pipe mesh_guest_pipeline(const struct rp_prog *pg) {
    uint64_t key = (uintptr_t)pg;
    nvn_gpu_pipe p = nvn_hm_get(&g_cpipes, &key);
    if (p) return p;
    const uint64_t bad[2] = {key, (uintptr_t)pg->sh[0]};
    if (nvn_hm_get(&g_cpipe_bad, bad)) return NULL;
    p = mesh_pipeline(pg->sh[0], bad);
    if (p) nvn_hm_put(&g_cpipes, &key, p);
    return p;
}
static int mesh_helper(int schedule) {
    nvn_gpu_pipe *pipe = schedule ? &mesh_schedule : &mesh_expand;
    if (*pipe) return 1;
    nvn_gpu_layout_ent entries[2] = {
        {.cls=NVN_GPU_RES_SSBO, .access=NVN_GPU_ACC_RW, .src_kind=NVN_RB_MESH_XO, .count=1, .stages=1u << NVN_GPU_SH_CS},
        {.cls=NVN_GPU_RES_SSBO, .access=NVN_GPU_ACC_R, .binding=1, .count=1, .stages=1u << NVN_GPU_SH_CS}
    };
    nvn_gpu_layout layout = {.ent=entries, .nent=schedule ? 2 : 1,
                             .push_bytes=schedule ? sizeof(struct nvk_mesh_schedule_push) : 0};
    nvn_gpu_shader_src src = {.stage=NVN_GPU_SH_CS, .kind=NVN_GPU_BLOB_SPIRV, .entry="main", .layout=&layout,
        .mesh_wrapped=1,   // 固定核的整组返回已经过验证，schedule 的扫描屏障不能套用客体 EXIT 修复
        .blob=schedule ? nvk_mesh_schedule_spv : nvk_mesh_expand_spv,
        .bytes=schedule ? sizeof nvk_mesh_schedule_spv : sizeof nvk_mesh_expand_spv};
    nvn_gpu_shader sh = NULL;
    nvn_gpu_err err = {0};
    if (!nvn_gpu_ok(nvn_gpu_shader_load(&src, &sh, &err)) || !sh) return 0;
    *pipe = mesh_pipeline(sh, NULL);
    nvn_gpu_shader_release(sh);
    return *pipe != NULL;
}

// 可知的直接组数必须整笔装下。间接和 TS 扩张量只能在 GPU 上读，交给 schedule 限幅。
// 每个切片的末尾保护字已计入 nvk_mesh_words，整笔（含 UINT32 索引）再向上对齐 16 字节。
static uint32_t mesh_layout(const struct rp_mesh *m, const p_draw *dr, struct mesh_need need, struct nvk_mesh_xo_hdr *h) {
    const nvn_gpu_caps *cap = caps_cached();
    uint64_t budget = 32u << 20;
    if (cap->max_ssbo_range < budget) budget = cap->max_ssbo_range;
    if (cap->max_buf_bytes && cap->max_buf_bytes < budget) budget = cap->max_buf_bytes;
    if (!dr->ind && (uint32_t)dr->count > MESH_GROUP_LIMIT) return 0;
    budget &= ~15ull;
    uint32_t tc = !m->ts ? 0 : dr->ind ? mesh_capacity(need.tasks, 64) : (uint32_t)dr->count;
    uint32_t mc = m->ts ? mesh_capacity(need.meshes, 256) : dr->ind ? mesh_capacity(need.meshes, 64) : (uint32_t)dr->count;
    if (!nvk_mesh_valid(m->ms) || (m->ts && !nvk_mesh_valid(m->ts))) return 0;
    uint64_t tw = m->ts ? nvk_mesh_words(m->ts) : 0;
    uint64_t mw = nvk_mesh_words(m->ms) + 3ull * m->ms->max_p + !!m->ts;
    uint64_t room = budget / 4;
    if (room <= NVK_MESH_HEADER_WORDS) return 0;
    room -= NVK_MESH_HEADER_WORDS;
    if (m->ts && dr->ind) {
        // 两个已见峰值能同时装下时，任务余量不能挤掉已经画得下的网格。
        if (need.meshes && need.meshes <= MESH_GROUP_LIMIT && need.tasks <= MESH_GROUP_LIMIT) {
            uint64_t reserve = need.meshes * mw + ((-need.meshes) & 3u);
            if (room >= need.tasks * tw + reserve && room < tc * tw + reserve)
                tc = (uint32_t)((room - reserve) / tw);
        }
        // 即使上一次任务数极大，也必须留出一个网格组及 map 对齐的空间。
        if (room <= mw + 3) return 0;
        if (tc > (room - mw - 3) / tw) tc = (uint32_t)((room - mw - 3) / tw);
    }
    if (room <= tc * tw) return 0;
    room -= tc * tw;
    if (dr->ind || m->ts) {
        if (mc > room / mw) mc = (uint32_t)(room / mw);
    }
    uint32_t words = nvk_mesh_xo_init(h, m->ts, m->ms, tc, mc, dr->ind ? 0 : (uint32_t)dr->first,
                                      dr->ind ? 0 : (uint32_t)dr->count);
    if (words > budget / 4 && mc && m->ts)   // map 之后的 16 字节对齐
        words = nvk_mesh_xo_init(h, m->ts, m->ms, tc, mc - 1, h->first, h->requested);
    if (!words || (uint64_t)words * 4 > budget) return 0;
    if (!m->ts && !dr->ind) {
        h->actual_mesh_groups = h->mesh_dispatch[0] = mc;
        h->mesh_dispatch[1] = h->mesh_dispatch[2] = h->draw[1] = 1;
    }
    return (words * 4 + 15) & ~15u;
}

static void mesh_barrier(nvn_gpu_cmd c, int indirect) {
    // INVALIDATE_SHADER 在后端发布给全部后续读（含索引、顶点读），间接取参另显式标记。
    nvn_gpu_barrier(c, NVN_BARRIER_INVALIDATE_SHADER_BIT | (indirect ? NVN_BARRIER_ORDER_INDIRECT_DATA_BIT : 0));
}
static void mesh_schedule_run(nvn_gpu_cmd c, const nvn_gpu_binding *xo, const nvn_gpu_binding *ind,
                              uint32_t mode, uint32_t word) {
    nvn_gpu_binding b[2] = {*xo, ind ? *ind : *xo};   // 扫描也需合法的 binding 1
    b[1].ent = 1;
    const struct nvk_mesh_schedule_push push = {mode, word};
    nvn_gpu_set_pipe(c, mesh_schedule);
    nvn_gpu_bind(c, NVN_GPU_SH_CS, b, 2);
    nvn_gpu_push(c, NVN_GPU_SH_CS, 0, &push, sizeof push);
    nvn_gpu_dispatch(c, mesh_schedule, 1, 1, 1, NULL, 0);
    mesh_barrier(c, 1);
}
// 保留解析完的描述符、临时视图与写回表；切管线后只重发绑定，不重新分配或登记客体写。
struct mesh_stage {
    struct mesh_bindings bindings;
    nvn_gpu_view tv[RP_PROG_ENT_MAX];
    tex_t snap[RP_PROG_ENT_MAX];
    const tex_t *images[RP_PROG_ENT_MAX];
    struct texel_copy wb[TWB_MAX];
    int nwb;
};
static void mesh_stage_end(struct mesh_stage *s, const struct rp_prog *pg) {
    for (uint32_t i = 0; i < pg->nent[0]; i++)
        if (texel_tmp(&pg->ent[0][i]) && s->tv[i]) nvn_gpu_view_release(s->tv[i]);
    rp_view_pin_end();
}
static int mesh_stage_prepare(struct mesh_stage *s, nvn_gpu_cmd c, const struct rp_prog *pg, int st,
                              nvn_gpu_pipe pipe, const nvn_gpu_binding *xo, struct mesh_texel_reads *reads, const void *rec) {
    nvn_gpu_samp ts[RP_PROG_ENT_MAX];
    uint64_t uboa[RP_PROG_ENT_MAX];
    int lib_retry = 0, gm = 0, writes = 0;
    const char *why = NULL;
    if (rp_rs_on()) rs_pre_compute(c, pg, st);
    for (uint32_t i = 0; i < pg->nent[0]; ++i) {
        const nvn_gpu_layout_ent *e = &pg->ent[0][i];
        if (e->src_kind == NVN_RB_GMEM || e->src_kind == NVN_RB_GMEML) gm = 1;
        if (e->src_kind == NVN_RB_GMEML) writes = 1;
        if (e->src_kind == NVN_RB_UBOA && (why = uboa_snapshot(e, st, &uboa[i]))) return skip(why, rec);
    }
    if (gm && (why = gm_prepare(c, NVN_GPU_SH_CS, writes))) return skip(why, rec);
    for (;;) {
        g_ntwb = 0;
        memset(s->tv, 0, sizeof s->tv); memset(ts, 0, sizeof ts); memset(s->images, 0, sizeof s->images);
        const uint64_t before = afbc_generation();
        rp_view_pin_begin();
        if (reads) reads->n = 0;
        g_mesh_reads = reads;
        why = compute_views(c, &pg, st, &lib_retry, s->tv, ts, s->snap, s->images, rec);
        g_mesh_reads = NULL;
        if (why || before == afbc_generation()) break;
        mesh_stage_end(s, pg);
    }
    s->nwb = g_ntwb;
    memcpy(s->wb, g_twb, g_ntwb * sizeof *g_twb);
    g_ntwb = 0;
    if (why) { if (why != k_cs_skipped) skip(why, rec); goto fail; }
    if (st == 4) nvn_gpu_set_pipe(c, pipe);
    if (!bind_stage_at(rp_rec_cur, c, pg, 0, st, 0, s->tv, ts, uboa, xo, &s->bindings, rec)) goto fail;
    if (nvn_gpu_cmd_record_ok && !nvn_gpu_cmd_record_ok(c)) { skip("mesh_bind_failed", rec); goto fail; }
    return 1;
fail:
    mesh_stage_end(s, pg);
    return 0;
}
static int mesh_rebind(const struct mesh_stage *s, nvn_gpu_cmd c, const struct rp_prog *pg, int st, nvn_gpu_pipe pipe,
                       const void *rec) {
    nvn_gpu_set_pipe(c, pipe);
    nvn_gpu_bind(c, NVN_GPU_SH_CS, s->bindings.b, s->bindings.n);
    if (s->bindings.npool && !bind_pools(c, pg, 0, st, NVN_GPU_SH_CS, rec)) return 0;
    if (nvn_gpu_cmd_record_ok && !nvn_gpu_cmd_record_ok(c)) return skip("mesh_bind_failed", rec);
    return 1;
}
static void mesh_stage_run(const struct mesh_stage *s, nvn_gpu_cmd c, const struct rp_prog *pg, int st, nvn_gpu_pipe pipe,
                           const nvn_gpu_binding *xo, uint32_t direct) {
    if (direct) nvn_gpu_dispatch(c, pipe, direct, 1, 1, NULL, 0);
    else nvn_gpu_dispatch(c, pipe, 0, 0, 0, xo->u.b.buf, xo->u.b.off +
                          (st == 3 ? offsetof(struct nvk_mesh_xo_hdr, task_dispatch) : offsetof(struct nvk_mesh_xo_hdr, mesh_dispatch)));
    for (uint32_t i = 0; i < pg->nent[0]; i++)
        if (s->images[i] && (pg->ent[0][i].access & NVN_GPU_ACC_W)) rp_tex_mark_gpu_written(s->images[i]);
    g_ntwb = s->nwb;
    memcpy(g_twb, s->wb, g_ntwb * sizeof *g_twb);
    texel_wb_flush(c);
    mesh_barrier(c, st == 4);
}

static uint32_t mesh_alignment(void) {
    const uint32_t al = caps_cached()->min_ssbo_align;
    return al > 16 ? al : 16;
}
static int mesh_guest_writes(const struct rp_prog *pg) {
    if (!pg) return 0;
    for (uint32_t i = 0; i < pg->nent[0]; ++i) {
        const nvn_gpu_layout_ent *e = &pg->ent[0][i];
        if (e->src_kind != NVN_RB_MESH_XO && (e->access & NVN_GPU_ACC_W)) return 1;
    }
    return 0;
}
static int mesh_prepare(nvn_gpu_cmd *cmd, const struct rp_prog *gp, const p_draw *dr, struct mesh_job *job, const void *rec) {
    const struct rp_mesh *m = gp->mesh;
    if (gp->attr_mask || !gp->sh[0] || !gp->sh[1] || !m->ms_prog || !m->ms_sh || m->ms_sh != m->ms_prog->sh[0] ||
        !m->ms_prog->is_compute || (m->ts && (!m->ts_prog || !m->ts_sh || m->ts_sh != m->ts_prog->sh[0] ||
                                              !m->ts_prog->is_compute))) return skip("mesh_program_incomplete", rec);
    struct nvk_mesh_xo_hdr h;
    struct mesh_need need = {0};
    uint32_t tag = 0;
    if (!mesh_lookup(m, &tag, &need, rec)) return 0;
    const uint32_t bytes = mesh_layout(m, dr, need, &h);
    if (!bytes) return skip("mesh_exchange_capacity", rec);
    nvn_gpu_pipe tp = m->ts ? mesh_guest_pipeline(m->ts_prog) : NULL, mp = mesh_guest_pipeline(m->ms_prog);
    if (!mp || (m->ts && !tp) || !mesh_helper(0) || ((m->ts || dr->ind) && !mesh_helper(1)))
        return skip("mesh_compute_pipeline", rec);
    // 切段必须在本笔第一次取暂存之前，后面图形、计算和完成观察全部用同一新段。
    struct rp_rec *const R = rp_rec_cur;
    if (R->mesh_seg != rp_seg_serial()) R->mesh_bytes = 0;
    if (R->mesh_bytes + bytes > (64ull << 20)) {
        if (!rp_mesh_cut || !(*cmd = rp_mesh_cut(*cmd))) return skip("mesh_segment_unavailable", rec);
        if (R->mesh_seg != rp_seg_serial()) R->mesh_bytes = 0;
    }
    nvn_gpu_cmd c = *cmd;
    nvn_gpu_slice sl;
    nvn_gpu_err err = {0};
    nvn_gpu_rc rc = nvn_gpu_arena_alloc(c, bytes, mesh_alignment(), &sl, &err);
    if (!nvn_gpu_ok(rc) || !sl.buf || !sl.cpu) {
        arena_fail_detail(rc, &err, bytes);
        return skip("mesh_exchange_alloc", rec);
    }
    R->mesh_seg = rp_seg_serial();
    R->mesh_bytes += bytes;   // 后面即使绑定失败，这片仍占到段末
    memcpy(sl.cpu, &h, sizeof h);
    if (nvn_gpu_arena_observe && !nvn_gpu_arena_observe(c, sl.cpu, tag, mesh_complete))
        return skip("mesh_exchange_observe", rec);
    job->xo = (nvn_gpu_binding){.cls=NVN_GPU_RES_SSBO, .u.b={.buf=sl.buf, .off=sl.off, .len=bytes}};
    job->ts = tp; job->ms = mp;
    job->pending = mesh_guest_writes(m->ts_prog) || mesh_guest_writes(m->ms_prog);
    job->draw = (nvn_gpu_draw_args){.prim=NVN_DRAW_PRIMITIVE_TRIANGLES, .instances=1, .itype=2,
        .ibuf=sl.buf, .ioff=sl.off + 4ull * h.index_base,
        .ind=sl.buf, .ind_off=sl.off + offsetof(struct nvk_mesh_xo_hdr, draw), .max_draws=1, .stride=20};
    return 1;
}

// 预绑定必须能拒绝无效的 MS，不能为此把读取 TS 结果的拷贝录到 TS 之前。
// 别名补齐可能又是池表或纹素副本的来源，按解析顺序排队。热片和跨段数不受布局项数限制。
struct mesh_copies {
    nvn_gpu_buf_copy *v;
    size_t n, cap;
    int failed;
};
int rp_mesh_defer_copy(nvn_gpu_buf_copy copy) {
    struct mesh_copies *q = rp_rec_cur->mesh_copies;
    if (!q) return 0;
    if (q->n == q->cap) {
        size_t cap = q->cap ? q->cap * 2 : 8;
        nvn_gpu_buf_copy *v = cap > q->cap && cap <= SIZE_MAX / sizeof *v ? realloc(q->v, cap * sizeof *v) : NULL;
        if (!v) { q->failed = 1; return 1; }
        q->v = v; q->cap = cap;
    }
    q->v[q->n++] = copy;
    return 1;
}

static int mesh_execute(nvn_gpu_cmd c, const struct rp_mesh *m, const p_draw *dr, const struct mesh_job *job, const void *rec) {
    struct rp_rec *const R = rp_rec_cur;
    const nvn_gpu_binding *xo = &job->xo;
    rp_pass_flush(c);   // 结束当前通道、落地挂起清除；普通绘制路径随后按 LOAD 续开
    if (rp_pass_is_open && rp_pass_is_open()) return skip("mesh_pass_open", rec);
    g_pipe = NULL; g_pipe_cmd = NULL; g_pipe_seg = 0; rp_dirty_all();
    uint32_t bar = rp_pass_take_barrier();
    if (bar || dr->ind || g_compute_access.n) {
        nvn_gpu_barrier(c, bar | NVN_BARRIER_INVALIDATE_SHADER_BIT);
        rp_access_clear(&g_compute_access);
    }
    if (dr->ind) {
        nvn_gpu_binding src = {.cls=NVN_GPU_RES_SSBO};
        uint64_t off;
        if ((dr->ind & 3) || !rp_buf_resolve(c, dr->ind, 8, &src.u.b.buf, &off) || (off & 3))
            return skip("mesh_indirect_unresolved", rec);
        const uint32_t pad = (uint32_t)(off % mesh_alignment());
        src.u.b.off = off - pad; src.u.b.len = pad + 8;
        if (src.u.b.len > caps_cached()->max_ssbo_range) return skip("mesh_indirect_range", rec);
        mesh_schedule_run(c, xo, &src, m->ts ? NVK_MESH_CLAMP_TASKS : NVK_MESH_ONLY_INDIRECT, pad / 4);
    }
    // 回放持提交锁。两组都备齐才派发；准备 TS 后再准备 MS，不能倒序取 UBO。
    static struct mesh_stage ts, ms;
    struct mesh_texel_reads reads;
    struct mesh_copies copies = {0};
    const int track = job->pending && rp_mesh_writes;
    if (track) rp_mesh_writes(RP_MESH_WRITE_BEGIN);
    if (m->ts && !mesh_stage_prepare(&ts, c, m->ts_prog, 3, job->ts, xo, NULL, rec)) goto cancel;
    if (m->ts) R->mesh_copies = &copies;
    const int ready = mesh_stage_prepare(&ms, c, m->ms_prog, 4, job->ms, xo, m->ts ? &reads : NULL, rec);
    R->mesh_copies = NULL;
    if (!ready) {
        if (m->ts) mesh_stage_end(&ts, m->ts_prog);
        goto cancel;
    }
    if (m->ts && (copies.failed || !mesh_rebind(&ts, c, m->ts_prog, 3, job->ts, rec))) {
        if (copies.failed) skip("mesh_copy_alloc", rec);
        mesh_stage_end(&ms, m->ms_prog);
        mesh_stage_end(&ts, m->ts_prog);
        goto cancel;
    }
    if (track) rp_mesh_writes(RP_MESH_WRITE_KEEP);
    int ok = 0;
    if (m->ts) {
        mesh_stage_run(&ts, c, m->ts_prog, 3, job->ts, xo, dr->ind ? 0 : (uint32_t)dr->count);
        mesh_schedule_run(c, xo, NULL, NVK_MESH_SCAN, 0);
        for (size_t i = 0; i < copies.n; ++i) {
            const nvn_gpu_buf_copy *r = &copies.v[i];
            nvn_gpu_copy_buf(c, r->src, r->soff, r->dst, r->doff, r->bytes);
        }
        for (unsigned i = 0; i < reads.n; ++i) {
            const struct texel_copy *r = &reads.v[i];
            nvn_gpu_copy_buf(c, r->src, r->src_off, r->sh, r->sh_off, r->bytes);
        }
        if (!mesh_rebind(&ms, c, m->ms_prog, 4, job->ms, rec)) goto done;
    }
    mesh_stage_run(&ms, c, m->ms_prog, 4, job->ms, xo, dr->ind || m->ts ? 0 : (uint32_t)dr->count);
    nvn_gpu_set_pipe(c, mesh_expand);
    nvn_gpu_bind(c, NVN_GPU_SH_CS, xo, 1);
    nvn_gpu_dispatch(c, mesh_expand, 0, 0, 0, xo->u.b.buf, xo->u.b.off + offsetof(struct nvk_mesh_xo_hdr, mesh_dispatch));
    mesh_barrier(c, 1);
    ok = 1;
done:
    free(copies.v);
    mesh_stage_end(&ms, m->ms_prog);
    if (m->ts) mesh_stage_end(&ts, m->ts_prog);
    return ok;
cancel:
    free(copies.v);
    if (track) rp_mesh_writes(RP_MESH_WRITE_CANCEL);
    return 0;
}
