// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// 间接绘制的四边形与四边形带（rp_draw.c 内联）。Vulkan 没有这两种图元，记录又多半由 GPU 在同一帧里写，CPU 展不了：
//   开通道之前用一小段计算把记录换成能画的形状（indirect_quads/convert.comp），这一笔改读换好的记录。
//     四边形（不带索引）→ 带索引的三角形列表，索引是共享的 0,1,2,0,2,3（顺序同 quad_expand），首顶点当基顶点；
//     四边形带 → 三角带，只丢掉零头的那个顶点（同直接绘制）。
// 派发不能在渲染通道里。逐笔换就是每笔先收一次通道，所以同 hz_build 那样往后前瞻，把后面的一起换好；
//   前瞻的停止条件（hz_pass_op）、作废条件（换命令 / 换段 / 主段里又录了写镜像的传输）和按顺序消费都与 hz 表相同，理由见那里。
#include "rp_indirect_quads_spv.h"
enum { IQ_MAX = 128, IQ_MAX_QUADS = 65536 };   // 共享索引盖住的四边形数，同 iOS SHARED_IB_N
enum { IQ_NONE = 0, IQ_QUADS = 1, IQ_STRIP = 2, IQ_MESH = 3 };
struct iq_ent { const void *rec; uint64_t ind; nvn_gpu_buf src; uint64_t soff; nvn_gpu_slice out; uint8_t kind, words; };
static struct { struct iq_ent e[IQ_MAX]; int n, cur; nvn_gpu_cmd c; uint64_t seg, wgen; } g_iq;
static struct { nvn_gpu_pipe pipe; nvn_gpu_buf ib; int bad; } g_iq_res;

// 这一笔要不要换记录。带索引的四边形要连索引一起展开，这里不做（调用方具名跳过）。
static int iq_kind(uint32_t prim, int indexed, int gs, int restart) {
    if (prim == 7 && !indexed) return IQ_QUADS;
    if (prim == 8 && !gs && !restart) return IQ_STRIP;
    if (prim == DM_PRIM_MESH_TASKS && !indexed) return IQ_MESH;   // NVN2 {count, first} → 8 字网格参数
    return IQ_NONE;
}
static void iq_reset(void) {   // 管线归后端缓存；缓冲是自己的
    if (g_iq_res.ib) nvn_gpu_buf_release(g_iq_res.ib, NULL, NULL);
    memset(&g_iq_res, 0, sizeof g_iq_res); memset(&g_iq, 0, sizeof g_iq);
}
static int iq_open(const void *rec) {
    if (g_iq_res.pipe) return 1;
    if (g_iq_res.bad) return 0;
    nvn_gpu_layout_ent ent[2]; memset(ent, 0, sizeof ent);
    for (int i = 0; i < 2; i++) {
        ent[i].binding = (uint16_t)i; ent[i].cls = NVN_GPU_RES_SSBO; ent[i].count = 1; ent[i].stages = 1u << NVN_GPU_SH_CS;
        ent[i].access = i ? NVN_GPU_ACC_W : NVN_GPU_ACC_R;
    }
    nvn_gpu_layout lay; memset(&lay, 0, sizeof lay); lay.ent = ent; lay.nent = 2; lay.push_bytes = 20;
    nvn_gpu_shader_src ss; memset(&ss, 0, sizeof ss);
    ss.stage = NVN_GPU_SH_CS; ss.kind = NVN_GPU_BLOB_SPIRV; ss.entry = "main"; ss.layout = &lay;
    ss.blob = rp_indirect_quads_spv; ss.bytes = sizeof rp_indirect_quads_spv;
    nvn_gpu_err err = {0}; nvn_gpu_stage_desc sd; memset(&sd, 0, sizeof sd);
    uint32_t *ix = NULL;
    if (nvn_gpu_ok(nvn_gpu_shader_load(&ss, &sd.sh, &err))) {
        if (!nvn_gpu_ok(nvn_gpu_cpipe_get(&sd, NVN_GPU_PIPE_SYNC, &g_iq_res.pipe, &err))) g_iq_res.pipe = NULL;
        nvn_gpu_shader_release(sd.sh);
    }
    if (g_iq_res.pipe && nvn_gpu_ok(nvn_gpu_buf_create(IQ_MAX_QUADS * 24u, NVN_GPU_MEM_SHARED, NULL, &g_iq_res.ib, &err)) && g_iq_res.ib)
        ix = (uint32_t *)(void *)nvn_gpu_buf_cpu(g_iq_res.ib);
    if (!ix) {
        if (nvn_unimpl("draw", "indirect_quads_convert_unavailable", rec) == 1 && err.why[0]) nvn_plat_log(NVN_PLAT_LOG_RED, "draw", err.why);
        iq_reset(); g_iq_res.bad = 1; return 0;
    }
    for (uint32_t q = 0; q < IQ_MAX_QUADS; q++) {
        uint32_t *d = ix + q * 6, v = q * 4;
        d[0] = v; d[1] = v + 1; d[2] = v + 2; d[3] = v; d[4] = v + 2; d[5] = v + 3;
    }
    return 1;
}
// 录一次换算：n 条记录、间隔 stride 字节。成功时 *out 是换好的记录（紧排）。管线由调用方先设好，屏障由调用方发。
static int iq_record(nvn_gpu_cmd c, int kind, uint32_t words, nvn_gpu_buf src, uint64_t soff, uint32_t n, uint64_t stride, nvn_gpu_slice *out, const void *rec) {
    const uint32_t al = caps_cached()->min_ssbo_align > 4 ? caps_cached()->min_ssbo_align : 4;
    const uint32_t ow = kind == IQ_QUADS ? 5 : kind == IQ_MESH ? 8 : words;
    nvn_gpu_err err = {0}; const uint64_t bytes = (uint64_t)n * ow * 4;
    nvn_gpu_rc rc = nvn_gpu_arena_alloc(c, bytes, al, out, &err);
    if (!nvn_gpu_ok(rc)) { arena_fail_detail(rc, &err, bytes); skip("arena_alloc_failed", rec); return 0; }
    const uint64_t pad = soff % al;   // 存储缓冲的绑定偏移要对齐：往前取整，余数进推送常量
    nvn_gpu_binding b[2]; memset(b, 0, sizeof b);
    b[0].cls = b[1].cls = NVN_GPU_RES_SSBO; b[1].ent = 1;
    b[0].u.b.buf = src; b[0].u.b.off = soff - pad; b[0].u.b.len = pad + (uint64_t)(n - 1) * stride + words * 4;
    b[1].u.b.buf = out->buf; b[1].u.b.off = out->off; b[1].u.b.len = bytes;
    const uint32_t job[5] = {(uint32_t)(pad / 4), (uint32_t)(stride / 4), words, kind == IQ_MESH ? 2 : kind == IQ_QUADS ? 0 : 1, IQ_MAX_QUADS};
    nvn_gpu_bind(c, NVN_GPU_SH_CS, b, 2);
    nvn_gpu_push(c, NVN_GPU_SH_CS, 0, job, sizeof job);
    nvn_gpu_dispatch(c, g_iq_res.pipe, n, 1, 1, NULL, 0);
    return 1;
}
// 从 rec 往后收后面也要换的单条间接绘制。几何阶段与重启是后面才绑的状态，按各自记录里看得到的图元收：多换一条只是白算，画的时候仍按那一笔自己的状态判。
static void iq_scan(const void *rec) {
    const uint8_t *p = rec;
    for (int k = 0; k < HZ_SCAN && g_iq.n < IQ_MAX; k++) {
        op_hdr h; memcpy(&h, p, sizeof h);
        if (h.size < 8 || (h.size & 7)) break;
        if (h.op == OP_JUMP) { const uint8_t *to; memcpy(&to, p + 8, 8); if (!to) break; p = to; continue; }
        if (h.op == OP_DRAW || h.op == OP_DRAW_IDX) {
            const int ix = h.op == OP_DRAW_IDX; uint64_t ind, skip_it; int32_t prim;
            if (ix) { p_draw_idx t; const p_draw_idx *d = draw_idx_rec(p + 8, h.size, &t); ind = d->ind; skip_it = d->mdi_cnt; prim = d->prim; }
            else { p_draw t; const p_draw *d = draw_rec(p + 8, h.size, &t); ind = d->ind; skip_it = d->mdi_cnt | d->tfc; prim = d->prim; }
            const int kind = ind && !skip_it ? iq_kind((uint32_t)prim, ix, 0, 0) : IQ_NONE;
            if (kind) g_iq.e[g_iq.n++] = (struct iq_ent){.rec = p, .ind = ind, .kind = (uint8_t)kind,
                                                         .words = kind == IQ_MESH ? 2 : ix ? 5 : 4};
        } else if (!hz_pass_op(h.op)) break;
        p += h.size;
    }
}
// 这一笔换好的记录。n / stride：带计数的一组（间隔 stride 字节），单条传 1 / 记录大小。0 = 不画（已具名记账）。会收通道。
static int iq_get(nvn_gpu_cmd c, const void *rec, uint64_t ind, int kind, uint32_t words, uint32_t n, uint64_t stride, int grouped, nvn_gpu_slice *out) {
    struct rp_rec *const R = rp_rec_cur;
    if (g_iq.n && g_iq.c == c && g_iq.seg == rp_seg_serial() && g_iq.wgen == rp_gpu_wr_gen && !grouped)
        for (int i = g_iq.cur; i < g_iq.n; i++) {
            const struct iq_ent *e = &g_iq.e[i];
            if (e->rec != rec) continue;
            if (e->ind != ind || e->kind != kind || e->words != words) break;
            nvn_gpu_buf b; uint64_t off;
            if (!rp_buf_resolve(c, ind, words * 4, &b, &off)) { skip("indirect_buffer_unresolved", rec); return 0; }
            if (g_iq.wgen != rp_gpu_wr_gen || g_iq.c != c || g_iq.seg != rp_seg_serial() || b != e->src || off != e->soff) break;   // 解析时同步了游戏改过的内容：重换
            g_iq.cur = i + 1; *out = e->out; return 1;
        }
    g_iq.n = g_iq.cur = 0;
    if (!iq_open(rec)) { g_skips++; return 0; }
    rp_pass_flush(c);
    if (!grouped && rec && rec == rp_draw_stream) iq_scan(rec);
    if (!g_iq.n || g_iq.e[0].rec != rec) { g_iq.e[0] = (struct iq_ent){.rec = rec, .ind = ind, .kind = (uint8_t)kind, .words = (uint8_t)words}; g_iq.n = 1; }
    // 先全部解析完（脏页同步会往主段录传输），再录派发
    static uint64_t ra[IQ_MAX], rl[IQ_MAX], ro[IQ_MAX]; static nvn_gpu_buf rb[IQ_MAX]; static unsigned char rok[IQ_MAX];
    for (int i = 0; i < g_iq.n; i++) { ra[i] = g_iq.e[i].ind; rl[i] = i ? g_iq.e[i].words * 4u : (uint64_t)(n - 1) * stride + words * 4; }
    rp_buf_resolve_multi(g_iq.n, ra, rl, rb, ro, rok);
    if (!rok[0] || (ro[0] & 3)) { g_iq.n = 0; skip("indirect_buffer_unresolved", rec); return 0; }
    nvn_gpu_set_pipe(c, g_iq_res.pipe);
    g_pipe = NULL; g_pipe_cmd = NULL; rp_dirty_all();   // 后端的当前管线换成了计算管线：这笔的管线与绑定全部重发（同 vac_dispatch）
    // 之前的写对换算可见：游戏待发的屏障与还没发布的计算写合成一道（同 vac_dispatch）
    { const uint32_t bar = rp_pass_take_barrier();
      if (bar || g_compute_access.n) { nvn_gpu_barrier(c, g_compute_access.n ? bar | NVN_BARRIER_INVALIDATE_SHADER_BIT : bar); rp_access_clear(&g_compute_access); } }
    int m = 0;
    for (int i = 0; i < g_iq.n; i++) {
        struct iq_ent e = g_iq.e[i];
        if (!rok[i] || (ro[i] & 3)) continue;   // 后面那笔解析不了：到时自己记账
        e.src = rb[i]; e.soff = ro[i];
        if (!iq_record(c, e.kind, e.words, e.src, e.soff, i ? 1 : n, i ? e.words * 4u : stride, &e.out, e.rec)) { if (!i) { g_iq.n = 0; return 0; } break; }
        g_iq.e[m++] = e;
    }
    nvn_gpu_compute_to_graphics(c);
    g_iq.n = grouped ? 0 : m; g_iq.cur = 1; g_iq.c = c; g_iq.seg = rp_seg_serial(); g_iq.wgen = rp_gpu_wr_gen;
    *out = g_iq.e[0].out;
    return 1;
}
