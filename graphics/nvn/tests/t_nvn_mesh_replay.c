// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// 真实命令流、状态、通道与缓冲解析。只在后端边界检查每笔调度及其绑定。
#define main replay_fixture_main
#define rp_shader_resolve fixture_resolve
#define nvn_gpu_shader_load fixture_load
#define nvn_gpu_shader_release fixture_release
#define nvn_gpu_cpipe_get fixture_cpipe
#define nvn_gpu_set_pipe fixture_set_pipe
#define nvn_gpu_arena_alloc fixture_alloc
#define nvn_gpu_dispatch fixture_dispatch
#define nvn_gpu_push fixture_push
#define nvn_gpu_barrier fixture_barrier
#define nvn_gpu_draw fixture_draw
#define nvn_gpu_copy_buf fixture_copy_buf
#define nvn_gpu_buf_write fixture_buf_write
#include "t_nvn_replay.c"
#undef nvn_gpu_buf_write
#undef nvn_gpu_copy_buf
static int apply_writes, raw_write, raw_cold, armed_stub;
enum { RAW_BYTE = 0x5c };
int nvn_dirty_protect_armed(const void *a, size_t n);
int nvn_dirty_protect_armed(const void *a, size_t n) { (void)a; (void)n; return armed_stub; }
void nvn_gpu_buf_write(nvn_gpu_cmd c, nvn_gpu_buf d, uint64_t off, const void *s, uint64_t n) {
    if (apply_writes && d->cpu && off + n <= d->bytes) memcpy(d->cpu + off, s, n);
    fixture_buf_write(c, d, off, s, n);
}
#undef nvn_gpu_draw
#undef nvn_gpu_push
#undef nvn_gpu_barrier
#undef nvn_gpu_dispatch
#undef nvn_gpu_arena_alloc
#undef nvn_gpu_set_pipe
#undef nvn_gpu_cpipe_get
#undef nvn_gpu_shader_release
#undef nvn_gpu_shader_load
#undef rp_shader_resolve
#undef main
#include "android/native/direct/spirv_mesh_xo.h"

enum { TASK, MESH, SCAN, EXPAND };
static struct nvn_gpu_shader_s shaders[4];
static struct nvn_gpu_pipe_s pipes[4];
static struct rp_prog graphics, stages[2];
static struct rp_mesh pair;
static uint8_t constants[2][256];
static struct nvk_mesh_meta task = {.kind=NVK_MESH_TS, .threads=32, .payload_bytes=16,
    .stage_memory={0,16,32,48}, .stage_memory_size=48};
static struct nvk_mesh_meta mesh = {.kind=NVK_MESH_MS, .threads=32, .payload_bytes=16,
    .stage_memory={0,16,32,544}, .stage_memory_size=552, .max_p=1, .max_v=3};
static int loads, drops, fail_helper, mesh_resolves, indirect, ordinary, draws, seq[8], ns;
static struct nvk_mesh_schedule_push options;
static uint64_t xo, prior, base_addr;
static int last_bar, fault, observers, observer_calls;
static uint32_t last_bits;
static struct {
    const void *cpu;
    uint32_t tag;
    nvn_gpu_arena_observer fn;
} pending[16];

// 大笔直接绘制使用独立的暂存块。记录分配当下已提交的笔数，防止先分配再切段。
enum { BATCH = 9, GROUPS = 28000 };
static struct nvn_gpu_buf_s large[BATCH];
static int allocated, first_commit, block_cut;
static int probe, dispatched[4], cs_writes;
static nvn_gpu_binding cs_out, ts_out, tes_in, ts_in, ms_in;
static uint64_t entry_version;
static int entry_bars, entry_order, reject_ms;
// 让后端替身在录制点执行拷贝，分别在派发点读数。提前录和漏掉重拷能独立报红。
enum { READ_NONE, READ_GMEM, READ_ALIAS, READ_TEXEL, TASK_BYTE = 0xa7 };
static int read_path, early_copies, ms_copies, cs_copies, ms_byte, cs_byte;
static nvn_gpu_buf early_srcs[16];
static nvn_gpu_binding ms_read;
void nvn_gpu_copy_buf(nvn_gpu_cmd c, nvn_gpu_buf src, uint64_t so, nvn_gpu_buf dst, uint64_t dest, uint64_t bytes) {
    if (!read_path) { fixture_copy_buf(c, src, so, dst, dest, bytes); return; }
    CHECK(c->live && !c->is_pre && !g_pass_open && src->cpu && dst->cpu);
    CHECK(so + bytes <= src->bytes && dest + bytes <= dst->bytes);
    if (!dispatched[TASK]) {
        if (early_copies < 16) early_srcs[early_copies] = src;
        early_copies++;
    } else if (!dispatched[MESH]) ms_copies++;
    else if (!cs_writes) cs_copies++;
    memmove(dst->cpu + dest, src->cpu + so, bytes);
}
// 模拟裸指针寻址。冷表只置访问位，热表通过行内差值访问同一个客体字节。
static int read_input(nvn_gpu_binding b, int cold) {
    if (read_path == READ_TEXEL) {
        const int st = NVN_GPU_SH_CS;
        CHECK(g_tbuf_bound[st].buf == &g_arena_buf && g_tbuf_bound[st].bytes == 16);
        return g_tbuf_bound[st].buf ? g_arena[g_tbuf_bound[st].off] : -1;
    }
    uint8_t *cpu = nvn_gpu_buf_cpu(b.u.b.buf);
    if (!cpu) return -1;
    if (read_path == READ_ALIAS) return cpu[b.u.b.off];
    const uint64_t addr = base_addr + 3 * PG;
    for (unsigned i = 1; i < 8192; ++i) {
        uint64_t row[3]; memcpy(row, cpu + i * 32, sizeof row);
        if (row[0] > addr) break;
        if (cold && row[0] == row[1] && addr < row[2]) {
            cpu[8192 * 32 + (i - 1) / 8] |= 1u << ((i - 1) % 8);
            return 0;
        }
        if (!cold && addr < row[1] && addr + row[2] < b.u.b.len) return cpu[addr + row[2]];
    }
    return -1;
}
static nvn_gpu_pipe current_pipe;
void nvn_gpu_set_pipe(nvn_gpu_cmd c, nvn_gpu_pipe p) {
    current_pipe = p;
    fixture_set_pipe(c, p);
}
int nvn_gpu_cmd_record_ok(nvn_gpu_cmd c) {
    (void)c;
    return !(reject_ms && current_pipe == &pipes[MESH]);
}
nvn_gpu_rc nvn_gpu_arena_alloc(nvn_gpu_cmd c, uint64_t bytes, uint32_t align, nvn_gpu_slice *out, nvn_gpu_err *err) {
    if (bytes < (1u << 20)) return fixture_alloc(c, bytes, align, out, err);
    CHECK(c->live && allocated < BATCH && bytes == 128 + GROUPS * (140 + 3) * 4);
    CHECK(g_main_commits - first_commit == (block_cut ? 0 : allocated / 4));
    if (allocated && !(allocated % 4)) memset(&g_last_dyn, 0, sizeof g_last_dyn);
    if (allocated >= BATCH) return (nvn_gpu_rc){NVN_GPU_E_OOM};
    nvn_gpu_buf b = &large[allocated++];
    b->bytes = bytes;
    b->cpu = malloc(bytes);
    if (!b->cpu) return (nvn_gpu_rc){NVN_GPU_E_OOM};
    *out = (nvn_gpu_slice){.buf=b, .cpu=b->cpu};
    return (nvn_gpu_rc){NVN_GPU_OK};
}

int nvn_gpu_arena_observe(nvn_gpu_cmd c, const void *cpu, uint32_t tag, nvn_gpu_arena_observer fn) {
    CHECK(c && cpu && fn && observers < 16);
    if (fault == 8 || observers >= 16) return 0;
    pending[observers].cpu = cpu;
    pending[observers].tag = tag;
    pending[observers++].fn = fn;
    return 1;
}
static void complete_mesh(void) {
    for (int i = 0; i < observers; ++i) {
        pending[i].fn(pending[i].cpu, pending[i].tag);
        ++observer_calls;
    }
    observers = 0;
}
void nvn_gpu_barrier(nvn_gpu_cmd c, uint32_t bits) {
    last_bits = bits;
    fixture_barrier(c, bits);
}

int rp_shader_resolve(const struct rp_shader_req *q, const struct rp_prog **out) {
    if (q->prim != DM_PRIM_MESH_TASKS) return fixture_resolve(q, out);
    mesh_resolves++;
    entry_version = rp_V.all;
    entry_bars = g_nbar;
    if (fault == 7) { *out = NULL; return -1; }
    *out = g_resolve_rc ? NULL : &graphics;
    return g_resolve_rc;
}
nvn_gpu_rc nvn_gpu_shader_load(const nvn_gpu_shader_src *s, nvn_gpu_shader *out, nvn_gpu_err *err) {
    (void)err;
    const nvn_gpu_layout *l = s->layout;
    CHECK(s->stage == NVN_GPU_SH_CS && s->mesh_wrapped && s->bytes > 1000 && l && (l->nent == 1 || l->nent == 2));
    CHECK(!l->ent[0].binding && l->ent[0].src_kind == NVN_RB_MESH_XO);
    CHECK(l->nent == 1 ? !l->push_bytes : l->ent[1].binding == 1 && l->push_bytes == 8);
    if (fail_helper) { *out = NULL; return (nvn_gpu_rc){NVN_GPU_E_OOM}; }
    loads++;
    *out = &shaders[l->nent == 1 ? EXPAND : SCAN];
    return (nvn_gpu_rc){NVN_GPU_OK};
}
void nvn_gpu_shader_release(nvn_gpu_shader s) { CHECK(s == &shaders[SCAN] || s == &shaders[EXPAND]); drops++; }
nvn_gpu_rc nvn_gpu_cpipe_get(const nvn_gpu_stage_desc *cs, int mode, nvn_gpu_pipe *out, nvn_gpu_err *err) {
    (void)mode; (void)err;
    for (int i = 0; i < 4; ++i) if (cs->sh == &shaders[i]) { *out = &pipes[i]; return (nvn_gpu_rc){NVN_GPU_OK}; }
    if (cs->sh == &g_fsh[0]) return fixture_cpipe(cs, mode, out, err);
    return (nvn_gpu_rc){NVN_GPU_E_ARG};
}
void nvn_gpu_push(nvn_gpu_cmd c, nvn_gpu_stage st, uint32_t off, const void *data, uint32_t bytes) {
    (void)c;
    CHECK(st == NVN_GPU_SH_CS && !off && bytes == 8 && !g_pass_open);
    memcpy(&options, data, sizeof options);
}
void nvn_gpu_dispatch(nvn_gpu_cmd c, nvn_gpu_pipe cp, uint32_t x, uint32_t y, uint32_t z, nvn_gpu_buf ind, uint64_t off) {
    if (cp == &g_fcpipe) {
        CHECK(probe && !g_pass_open && (g_ncb == 1 || raw_write));
        cs_out = g_cb[0]; cs_writes++;
        if (raw_write) {
            uint8_t *cpu = nvn_gpu_buf_cpu(cs_out.u.b.buf);
            const uint64_t addr = base_addr + 3 * PG;
            int hit = 0;
            for (unsigned i = 1; i < 8192; ++i) {
                uint64_t row[3]; memcpy(row, cpu + i * 32, sizeof row);
                if (row[0] <= addr && addr < row[1]) {
                    cpu[addr + row[2]] = RAW_BYTE;
                    cpu[8192 * 32 + 1024 + (i >> 3)] |= 1u << (i & 7);
                    hit = 1; break;
                }
            }
            CHECK(hit);
        } else if (read_path) cs_byte = read_input(cs_out, raw_cold);
        fixture_dispatch(c, cp, x, y, z, ind, off);
        return;
    }
    int op = (int)(cp - pipes);
    if (probe) {
        CHECK(!g_pass_open && c->live);
        dispatched[op]++;
        if (op == TASK) { ts_out = g_cb[0]; ts_in = g_cb[1]; }
        if (op == TASK && read_path) memset(ts_out.u.b.buf->cpu + ts_out.u.b.off, TASK_BYTE, ts_out.u.b.len);
        if (op == MESH) {
            ms_read = g_cb[0];
            if (read_path) ms_byte = read_input(ms_read, 0);
            ms_in = g_cb[1];
            if (x == GROUPS) CHECK(draws < allocated && g_cb[2].u.b.buf == &large[draws]);
        }
        fixture_dispatch(c, cp, x, y, z, ind, off);
        return;
    }
    if (!ns) {
        CHECK(rp_V.all != entry_version && rp_pso_dirty);
        if (indirect || entry_order) CHECK(g_nbar > entry_bars && (last_bits & NVN_BARRIER_INVALIDATE_SHADER_BIT));
        if (entry_order) CHECK(last_bits & NVN_BARRIER_ORDER_PRIMITIVES_BIT);
    }
    CHECK(!g_pass_open && g_pass_ends > 0 && ns < 8);
    if (ns >= 8) return;
    if (ns) {
        CHECK(g_nbar > last_bar && (last_bits & NVN_BARRIER_INVALIDATE_SHADER_BIT));
        if (ind) CHECK(last_bits & NVN_BARRIER_ORDER_INDIRECT_DATA_BIT);
    }
    last_bar = g_nbar;
    seq[ns++] = op;
    const int k = op == TASK || op == MESH ? 7 : 0;   // PR3 把 XO 追加到客体布局末尾
    CHECK(g_cb[k].u.b.buf == &g_arena_buf && g_cb[k].cls == NVN_GPU_RES_SSBO && g_cb[k].ent == k);
    if (ns == 1) xo = g_cb[k].u.b.off;
    CHECK(g_cb[k].u.b.off == xo && !(xo % 64) && !(g_cb[k].u.b.len % 16) && g_cb[k].u.b.len <= g_caps_max_ssbo);
    const struct nvk_mesh_xo_hdr *h = (const void *)(g_arena + xo);
    CHECK(h->max_p == 1 && h->max_v == 3 && h->mesh_slice_words == 140 && h->prim_word == 136);
    CHECK(h->index_base == h->mesh_slice_base + h->mesh_cap * 140 && !(h->mesh_slice_base % 4));
    CHECK(!h->guard_tripped && !h->draw[0] && h->requested == (indirect ? 0u : 2u) && h->first == (indirect ? 0u : 7u));
    CHECK((h->index_base + 3u * h->mesh_cap) * 4 <= g_cb[k].u.b.len);
    if (op == SCAN) {
        CHECK(g_ncb == 2 && g_cb[1].u.b.buf && !ind && x == 1 && y == 1 && z == 1);
        if (ns == 1) {
            CHECK(indirect && options.mode == (pair.ts ? NVK_MESH_CLAMP_TASKS : NVK_MESH_ONLY_INDIRECT));
            CHECK(g_cb[1].u.b.buf != &g_arena_buf && !(g_cb[1].u.b.off % 64) && options.indirect_word == 1);
            CHECK(g_cb[1].u.b.len == 12);
        } else CHECK(pair.ts && options.mode == NVK_MESH_SCAN);
    } else {
        if (op == EXPAND || indirect || (op == MESH && pair.ts)) {
            CHECK(!x && !y && !z && ind == &g_arena_buf && off == xo + (op == TASK ? 80 : 32));
        } else CHECK(!ind && x == 2 && y == 1 && z == 1);
        if (op == EXPAND) CHECK(g_ncb == 1);
        else {
            const int st = op + 3;
            CHECK(g_ncb == 8 && g_cb[1].u.b.len == 0xa00 && g_cb[2].u.b.len == 64);
            CHECK(g_arena[g_cb[2].u.b.off] == st);
            uint64_t a; memcpy(&a, g_arena + g_cb[1].u.b.off + (st == 3 ? 0x670 : 0x770) + 32, 8);
            CHECK(a == base_addr + st * PG && g_cb[3].u.b.len == 128);
            CHECK(g_cb[0].u.ts.view && g_cb[0].u.ts.samp && g_cb[0].u.ts.samp->x == (st == 3 ? 1 : 6));
            uint32_t tex, samp;
            CHECK(g_cb[4].u.b.len == 0xa00);
            memcpy(&tex, g_arena + g_cb[4].u.b.off + 0x168 + 2 * 8, sizeof tex);
            memcpy(&samp, g_arena + g_cb[4].u.b.off + 0x568 + 4 * 8, sizeof samp);
            CHECK(tex == 7 && samp == (unsigned)st << 20);
            CHECK(g_cb[5].u.b.len == NVN2_PUSH_BYTES && g_arena[g_cb[5].u.b.off] == 0xa0 + draws);
            CHECK(g_cb[6].u.b.len == 256 && g_cb[6].u.b.buf && g_cb[6].u.b.buf->cpu &&
                  g_cb[6].u.b.buf->cpu[g_cb[6].u.b.off + 254] == 0x50 + st);
            if (!indirect && pair.ts) CHECK(h->task_count == 2 && h->task_dispatch[0] == 2);
            if (!indirect && !pair.ts) CHECK(h->mesh_dispatch[0] == 2 && h->mesh_dispatch[1] == 1 && h->mesh_dispatch[2] == 1);
        }
    }
    fixture_dispatch(c, cp, x, y, z, ind, off);
}
void nvn_gpu_draw(nvn_gpu_cmd c, const nvn_gpu_draw_args *a) {
    if (probe) {
        CHECK(c->live && g_pass_open);
        if (a->ind) {
            CHECK(a->ibuf == a->ind && g_fb[0][0].u.b.buf == a->ind && g_fb[0][0].u.b.off + 52 == a->ind_off);
            if (allocated) {
                CHECK(g_last_dyn.nvp == 1 && g_last_dyn.vp[0][2] == 64 && g_last_dyn.vp[0][3] == 36);
                CHECK(g_last_dyn.has_sc && g_last_dyn.sc[0] == 3 && g_last_dyn.sc[1] == 5 &&
                      g_last_dyn.sc[2] == 16 && g_last_dyn.sc[3] == 12);
                CHECK(draws < allocated && a->ind == &large[draws] && a->ioff == 128 + GROUPS * 140 * 4);
                const struct nvk_mesh_xo_hdr *h = (const void *)a->ind->cpu;
                CHECK(h->mesh_dispatch[0] == GROUPS && h->mesh_cap == GROUPS);
            }
            draws++;
        } else {
            CHECK(a->prim == NVN_DRAW_PRIMITIVE_PATCHES && g_nfb[4] == 2);
            tes_in = g_fb[4][1]; ordinary++;
        }
        fixture_draw(c, a);
        return;
    }
    CHECK(g_pass_open && a->prim == 4 && g_last_pdesc.prim == 4);
    if (a->ind) {
        const struct nvk_mesh_xo_hdr *h = (const void *)(g_arena + xo);
        CHECK(g_nbar > last_bar && (last_bits & NVN_BARRIER_ORDER_INDIRECT_DATA_BIT));
        CHECK(last_bits & NVN_BARRIER_INVALIDATE_SHADER_BIT);
        CHECK(a->ibuf == &g_arena_buf && a->itype == 2 && a->ioff == xo + h->index_base * 4u);
        CHECK(a->ind == &g_arena_buf && a->ind_off == xo + 52 && !a->cnt && !g_last_pdesc.prim_restart);
        CHECK(g_nfb[0] == 1 && g_fb[0][0].u.b.buf == a->ibuf && g_fb[0][0].u.b.off == xo);
        CHECK(g_nfb[1] == 1 && g_fb[1][0].u.b.len == 2608 && g_last_pdesc.st[0].sh == graphics.sh[0]);
        CHECK(!g_last_pdesc.st[3].sh && !g_last_pdesc.st[4].sh);
        int i = 0;
        if (indirect) CHECK(seq[i++] == SCAN);
        if (pair.ts) { CHECK(seq[i++] == TASK); CHECK(seq[i++] == SCAN); }
        CHECK(seq[i++] == MESH); CHECK(seq[i++] == EXPAND); CHECK(ns == i);
        CHECK(!draws || prior != xo);
        ns = 0; draws++; prior = xo;
    } else {
        CHECK(!a->ibuf && g_last_pdesc.st[0].sh == &g_fsh[0] && !g_nfb[0]);
        ordinary++;
    }
    fixture_draw(c, a);
}
static void push(stream *s, int compute, int byte) {
    p_push_const *pc = put(s, OP_PUSH_CONST, sizeof *pc + 16);
    pc->compute = compute; pc->slot = 3; pc->size = 16;
    memset(pc + 1, byte, 16);
}
static void record_mesh(stream *s, int count) {
    p_draw *d = put(s, OP_DRAW, sizeof *d);
    d->prim = DM_PRIM_MESH_TASKS; d->instances = 1;
    if (indirect) d->ind = base_addr + PG + (fault == 9 ? 2 : 4);
    else { d->count = count; d->first = 7; }
}
// 使用真实阶段键。图形程序身份和着色器对可以独立变化。
static void bind_pair(stream *s, uint64_t ts, uint64_t ms) {
    static prog_t program = {.magic=MAGIC('P','R','O','G'), .nstage=2};
    program.serial++;
    g_snap_prog = &program; g_snap_ok = 3;
    memset(g_snap_stage, 0xff, sizeof g_snap_stage);
    g_snap_stage[0] = 3; g_snap_stage[1] = 4;
    memcpy(g_snap_keys[0], &ts, 8); memcpy(g_snap_keys[1], &ms, 8);
    p_bind_program_id *id = put(s, OP_BIND_PROGRAM, sizeof *id);
    id->prog = &program; id->serial = program.serial; id->stages = (ts ? 1 << 3 : 0) | (1 << 4);
}
static void begin_case(stream *s, int with_task, int mode, int failure) {
    fault = failure; observer_calls = 0;
    pass_fresh(); g_arena_used = 0; g_caps_min_ssbo = 64; g_caps_max_ssbo = failure == 2 ? 128 : 65536;
    rp_draw_same_force = mode; loads = drops = draws = ordinary = ns = mesh_resolves = 0;
    q_env(s);
    memset(stages, 0, sizeof stages);
    fail_helper = 0;
    base_addr = (uintptr_t)g_pmem;
    memset(g_pmem, 0, sizeof g_pmem); nvn_be_pool_add(g_pmem, sizeof g_pmem);
    graphics = g_fprog; graphics.sh[0] = &g_fsh[2]; graphics.mesh = &pair;
    graphics.support_bytes = 2608; graphics.nent[0] = graphics.nent[1] = 1;
    graphics.ent[0][0] = (nvn_gpu_layout_ent){.cls=NVN_GPU_RES_SSBO, .src_kind=NVN_RB_MESH_XO, .access=NVN_GPU_ACC_R, .count=1};
    graphics.ent[1][0] = (nvn_gpu_layout_ent){.cls=NVN_GPU_RES_UBO, .src_kind=NVN_RB_SUPPORT, .count=1};
    mesh.has_task = with_task;
    pair = (struct rp_mesh){.ms=&mesh, .ms_prog=&stages[1], .ms_sh=&shaders[MESH], .slice_words=140};
    if (with_task) { pair.ts=&task; pair.ts_prog=&stages[0]; pair.ts_sh=&shaders[TASK]; pair.task_slice_words=16; }
}
static void run_chain(int with_task, int mode, int failure) {
    stream s = {0};
    begin_case(&s, with_task, mode, failure);
    tex_t tex = mk_tex(7030, 0x4000, NVN_FORMAT_RGBA8, 4, 4, 1, 0);
    nvn_be_reg_tex(7, &tex, NULL);
    for (int j = 0; j < 2; ++j) {
        const int st = j + 3;
        struct rp_prog *p = &stages[j]; p->is_compute = 1; p->sh[0] = &shaders[j]; p->nent[0] = 8;
        memset(constants[j], 0x50 + st, sizeof constants[j]);
        p->c1_ok = 1; p->c1[0] = constants[j]; p->c1_len[0] = sizeof constants[j];
        p->ent[0][4] = (nvn_gpu_layout_ent){.cls=NVN_GPU_RES_UBO, .src_kind=NVN_RB_DRV2, .count=1};
        p->ent[0][5] = (nvn_gpu_layout_ent){.cls=NVN_GPU_RES_UBO, .src_kind=NVN_RB_PUSH, .src_reg=3, .count=1};
        p->ent[0][6] = (nvn_gpu_layout_ent){.cls=NVN_GPU_RES_UBO, .src_kind=NVN_RB_C1, .count=1};
        p->ent[0][7] = graphics.ent[0][0]; p->ent[0][7].access = NVN_GPU_ACC_RW;
        p->ent[0][1] = (nvn_gpu_layout_ent){.cls=NVN_GPU_RES_UBO, .src_kind=NVN_RB_DRV0, .count=1};
        p->ent[0][2] = (nvn_gpu_layout_ent){.cls=NVN_GPU_RES_UBO, .src_kind=NVN_RB_CBUF, .count=1};
        p->ent[0][3] = (nvn_gpu_layout_ent){.cls=NVN_GPU_RES_SSBO, .src_kind=NVN_RB_SBUFP, .src_reg=2, .access=NVN_GPU_ACC_R, .count=1};
        p->ent[0][0] = (nvn_gpu_layout_ent){.cls=NVN_GPU_RES_TEX_SAMP, .src_kind=NVN_RB_TEX, .src_reg=130, .src_reg2=4, .count=1};
        samp_par sp = {.ws=st == 3 ? 1 : 6}; nvn_be_reg_samp(st, &sp);
        p_bind_handles *b = put(&s, OP_BIND_TEX, sizeof *b); b->stage=st; b->first=130; b->n=1; b->h[0]=7;
        b = put(&s, OP_BIND_SAMP, sizeof *b); b->stage=st; b->first=4; b->n=1; b->h[0]=(uint64_t)st << 20;
        p_bind_buf *ub = put(&s, OP_BIND_UBO, sizeof *ub); ub->stage=st; ub->addr=base_addr + 64 * st; ub->size=64;
        g_pmem[64 * st] = (uint8_t)st;
        p_bind_buf *sb = put(&s, OP_BIND_SSBO, sizeof *sb); sb->stage=st; sb->index=2; sb->addr=base_addr + PG * st; sb->size=128;
    }
    q_draw(&s);
    bind_pair(&s, with_task, 2);
    push(&s, 1, 0xef);
    push(&s, 0, 0xa0);
    g_pipe_gets = 0;
    g_pipe_fail_nth = failure == 10 ? 2 : 0;
    if (failure == 10 || (!failure && mode == 0)) stages[1].ent[0][3].access = NVN_GPU_ACC_RW;
    fail_helper = failure == 3;
    if (failure == 4) g_arena_used = sizeof g_arena;
    if (failure == 5) graphics.mesh = NULL;
    entry_order = !indirect && !failure && mode == 1;
    if (entry_order) *(int32_t *)put(&s, OP_BARRIER, sizeof(int32_t)) = NVN_BARRIER_ORDER_PRIMITIVES_BIT;
    record_mesh(&s, failure == 1 ? 0 : failure == 6 ? 65536 : 2);
    if (!failure) {
        push(&s, 0, 0xa1);
        if (entry_order) *(int32_t *)put(&s, OP_BARRIER, sizeof(int32_t)) = NVN_BARRIER_ORDER_PRIMITIVES_BIT;
        record_mesh(&s, 2);
    }
    p_bind_program_id *unbind = put(&s, OP_BIND_PROGRAM, sizeof *unbind);
    unbind->stages = (1 << 3) | (1 << 4);
    q_draw(&s); end(&s); submit1(&s);
    if (!failure) {
        CHECK(observers == 2 && pending[0].cpu != pending[1].cpu && pending[1].cpu == g_arena + xo);
        CHECK(!observer_calls && !nvn_unimpl_kinds());
    }
    const int feedback = !failure && with_task && indirect && mode == 2;
    if (feedback && observers == 2) {
        struct nvk_mesh_xo_hdr *h = (void *)(g_arena + xo);
        h->guard_tripped = 1;
        h->requested = h->task_cap + 1;
        h->actual_mesh_groups = h->mesh_cap + 1;
    }
    complete_mesh();
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(ordinary == 2 && draws == (failure ? 0 : 2));
    if (!failure) {
        CHECK(loads == (with_task || indirect ? 2 : 1) && g_npd == 3 && g_pd[0].color[0].store == NVN_GPU_STORE_STORE);
        CHECK(g_pd[1].color[0].load == NVN_GPU_LOAD_LOAD && g_pd[2].color[0].load == NVN_GPU_LOAD_LOAD);
        CHECK(observer_calls == 2);
        CHECK(nvn_unimpl_count("draw", "mesh_exchange_clamped") == (unsigned)feedback);
        CHECK(nvn_unimpl_count("draw", "mesh_loop_guard") == (unsigned)feedback);
        CHECK(nvn_unimpl_kinds() == 2 * feedback);
    } else if (failure == 1) CHECK(!nvn_unimpl_kinds() && !mesh_resolves && !loads && g_npd == 1);
    else if (failure == 10) {
        CHECK(nvn_unimpl_count("gpu", "pipe_get") == 1);
        CHECK(!ns);    // 图形管线拒收前不能先执行会改写游戏缓冲的 TS/MS
    } else {
        const char *reasons[] = {NULL, NULL, "mesh_exchange_capacity", "mesh_compute_pipeline", "mesh_exchange_alloc",
                                 "program_unresolved", "mesh_exchange_capacity", "program_unresolved",
                                 "mesh_exchange_observe", "mesh_indirect_unresolved"};
        CHECK(nvn_unimpl_count("draw", reasons[failure]) == 1 && !ns);
    }
    g_pipe_fail_nth = 0;
    nvn_be_pool_del(g_pmem); pass_fresh();
    CHECK(loads == drops);
}
static void bind_buffer(stream *s, int op, int stage, uint64_t addr) {
    p_bind_buf *b = put(s, op, sizeof *b);
    b->stage = stage; b->addr = addr; b->size = 64;
}
static void begin_probe(stream *s, int with_task) {
    begin_case(s, with_task, 1, 0);
    probe = 1; indirect = cs_writes = allocated = 0;
    memset(dispatched, 0, sizeof dispatched);
    cs_out = ts_out = tes_in = ts_in = ms_in = (nvn_gpu_binding){0};
    g_caps_max_ssbo = 32u << 20;
    for (int j = 0; j < 2; j++) {
        struct rp_prog *p = &stages[j];
        p->is_compute = 1; p->sh[0] = &shaders[j]; p->nent[0] = 3;
        p->ent[0][0] = (nvn_gpu_layout_ent){.cls=NVN_GPU_RES_SSBO, .src_kind=NVN_RB_SBUFP, .access=NVN_GPU_ACC_R, .count=1};
        p->ent[0][1] = (nvn_gpu_layout_ent){.cls=NVN_GPU_RES_UBO, .src_kind=NVN_RB_CBUF, .count=1};
        p->ent[0][2] = graphics.ent[0][0]; p->ent[0][2].access = NVN_GPU_ACC_RW;
        bind_buffer(s, OP_BIND_SSBO, 3 + j, base_addr + PG * (3 + j));
        bind_buffer(s, OP_BIND_UBO, 3 + j, base_addr + 256 * (3 + j));
    }
}
static void finish_probe(stream *s) {
    end(s); submit1(s); complete_mesh(); fake_complete(NVN_GPU_DONE_OK);
}
static void end_probe(void) {
    nvn_be_pool_del(g_pmem); pass_fresh(); probe = 0; g_snap_prog = NULL;
    CHECK(loads == drops);
}
static int same_mirror(nvn_gpu_binding write, nvn_gpu_binding read) {
    return write.u.b.buf && write.u.b.buf != &g_arena_buf && write.u.b.buf == read.u.b.buf &&
           write.u.b.off == read.u.b.off && read.u.b.len == 64;
}
enum { TS_TO_MS, CS_TO_TS, CS_TO_MS, AFTER_TES, CS_ATOMICS, MS_REJECTED, MS_INVALID };
static void run_binding(int test) {
    stream s = {0};
    const int with_task = test != CS_TO_MS;
    begin_probe(&s, with_task);
    reject_ms = test == MS_REJECTED;
    const int auto_buf = g_buf_cpu_auto;
    const uint64_t x = base_addr + 6 * PG, y = base_addr + 3 * PG;
    bind_pair(&s, with_task, 2);
    if (test == CS_TO_TS || test == CS_TO_MS || test == AFTER_TES || test == MS_INVALID || reject_ms) {
        memset(&g_cprog, 0, sizeof g_cprog);
        g_cprog.is_compute = 1; g_cprog.sh[0] = &g_fsh[0]; g_cprog.nent[0] = 1;
        g_cprog.ent[0][0] = stages[0].ent[0][0]; g_cprog.ent[0][0].access = NVN_GPU_ACC_RW;
        bind_buffer(&s, OP_BIND_SSBO, NVN_GPU_SH_CS, test == MS_INVALID || reject_ms ? y - 64 : x);
        p_dispatch *dp = put(&s, OP_DISPATCH, sizeof *dp); dp->x = dp->y = dp->z = 1;
        bind_buffer(&s, OP_BIND_UBO, test == CS_TO_TS ? 3 : 4, x);
    }
    if (test == AFTER_TES) {
        // TES 与 MS 共用状态槽 4，布局项 1 在两者都是 UBO。上一笔 TES 读取 X，本笔 MS 必须读取 Y。
        static struct rp_tess_layout tl[2];
        g_caps_extra = NVN_GPU_CAP_TESSELLATION; g_caps_max_patch = 32;
        g_fprog.tess = tl; g_fprog.sh[3] = &g_fsh[3]; g_fprog.sh[4] = &g_fsh[4];
        g_fprog.nent[4] = 2;
        tl[1].ent[0] = tl[1].ent[1] = stages[MESH].ent[0][1];
        tl[1].ent[0].src_reg = 9;
        p_set_patch_size *ps = put(&s, OP_SET_PATCH_SIZE, sizeof *ps); ps->size = 4;
        p_draw *d = put(&s, OP_DRAW, sizeof *d); d->prim = NVN_DRAW_PRIMITIVE_PATCHES; d->count = 4; d->instances = 1;
    }
    if (test == TS_TO_MS || test == AFTER_TES || test == MS_INVALID || reject_ms) {
        stages[TASK].ent[0][0].access = NVN_GPU_ACC_RW;
        bind_buffer(&s, OP_BIND_UBO, 4, test == MS_INVALID ? 0x1000 : y);
    }
    if (test == CS_ATOMICS) {
        g_caps_writable_stages = (1u << NVN_GPU_SH_VS) | (1u << NVN_GPU_SH_FS) | (1u << NVN_GPU_SH_CS);
        g_buf_cpu_auto = 1;
        stages[TASK].ent[0][0] = stages[MESH].ent[0][0] =
            (nvn_gpu_layout_ent){.cls=NVN_GPU_RES_SSBO, .src_kind=NVN_RB_GMEM, .access=NVN_GPU_ACC_RW, .count=1};
    }
    record_mesh(&s, 2); end(&s); submit1(&s);
    if (test == MS_INVALID || reject_ms) {
        CHECK(cs_writes == 1 && rp_buf_gpu_pending(y - 64, 64));   // 前一笔紧邻的写回必须保留
        CHECK(!rp_buf_gpu_pending(y, 64));   // 未派发的 TS 不能留下会覆盖客体字节的写回
        CHECK(nvn_unimpl_count("draw", reject_ms ? "mesh_bind_failed" : "uniform_buffer_outside_pools") == 1);
        CHECK(!dispatched[TASK] && !dispatched[MESH] && !draws);
    } else {
        CHECK(draws == 1 && dispatched[MESH] == 1 && dispatched[TASK] == with_task);
        if (test == TS_TO_MS) CHECK(same_mirror(ts_out, ms_in));
        if (test == CS_TO_TS) CHECK(cs_writes == 1 && same_mirror(cs_out, ts_in));
        if (test == CS_TO_MS) CHECK(cs_writes == 1 && same_mirror(cs_out, ms_in));
        if (test == AFTER_TES) {
            CHECK(ordinary == 1 && same_mirror(cs_out, tes_in));
            CHECK(same_mirror(ts_out, ms_in) && !same_mirror(cs_out, ms_in));
        }
        if (test == CS_ATOMICS) CHECK(!nvn_unimpl_count("draw", "pool_map_stage_atomics_unsupported"));
        CHECK(!nvn_unimpl_count("draw", "uniform_gpu_pending_unprepared"));
    }
    complete_mesh(); fake_complete(NVN_GPU_DONE_OK);
    g_caps_extra = g_caps_max_patch = g_caps_writable_stages = 0;
    reject_ms = 0; g_buf_cpu_auto = auto_buf; end_probe();
}

static void run_order(int path, int follow) {
    static _Alignas(4096) uint8_t virt[2 * PG], phys[2 * PG];
    const uint64_t v = (uintptr_t)virt, p = (uintptr_t)phys;
    const int old = g_buf_cpu_auto;
    stream s = {0}; begin_probe(&s, 1);
    g_buf_cpu_auto = 1;
    if (path == READ_GMEM) {
        g_caps_writable_stages = 1u << NVN_GPU_SH_CS;
        stages[MESH].ent[0][0].src_kind = NVN_RB_GMEM;
        bind_pair(&s, 1, 2); record_mesh(&s, 2); end(&s); submit1(&s);
        read_path = path;
        CHECK(dispatched[MESH] == 1 && read_input(ms_read, 1) == 0);
        complete_mesh(); fake_complete(NVN_GPU_DONE_OK);
        memset(dispatched, 0, sizeof dispatched);
        draws = g_arena_used = s.n = 0;
        if (follow) {   // 先产生一张已有热片的旧表，再查新表不能在 TS 前继承即将被覆盖的数据。
            read_path = READ_NONE;
            bind_pair(&s, 1, 2); record_mesh(&s, 2); finish_probe(&s);
            memset(dispatched, 0, sizeof dispatched);
            draws = g_arena_used = s.n = 0;
        }
    } else if (path == READ_ALIAS) {
        // TS 绑定横跨两段互换的虚拟页，MS 和 CS 读第一页尾部对应的物理地址。
        memset(virt, 0, sizeof virt); memset(phys, 0, sizeof phys);
        nvn_be_pool_add(phys, sizeof phys); nvn_be_pool_add(virt, sizeof virt);
        CHECK(rp_buf_alias_set(v, PG, p + PG) && rp_buf_alias_set(v + PG, PG, p));
        p_bind_buf *b = put(&s, OP_BIND_SSBO, sizeof *b);
        b->stage = 3; b->addr = v + 0xc00; b->size = 0x800;
        b = put(&s, OP_BIND_SSBO, sizeof *b);
        b->stage = 4; b->addr = p + 0x1c00; b->size = 0x400;
    } else {
        static pool_t pool;
        pool.mem = g_pmem; pool.size = sizeof g_pmem;
        g_caps_min_texel = 16;
        tex_t t = mk_tex(88803, 0, NVN_FORMAT_R32UI, 4, 1, 1, 0);
        t.d.target = NVN_TEXTURE_TARGET_BUFFER; t.off = 3 * PG + 4; t.mem = g_pmem + t.off; t.pool = &pool;
        nvn_tex_layout(&t.d, &t.L); nvn_be_set_tex_pool_n(8); nvn_be_reg_tex(3, &t, NULL);
        stages[MESH].ent[0][0] = (nvn_gpu_layout_ent){.cls=NVN_GPU_RES_TBUF, .src_kind=NVN_RB_TBUF,
            .src_reg2=UINT16_MAX, .access=NVN_GPU_ACC_R, .count=1};
        stages[MESH].dtt[0][0] = NVN_TEXTURE_TARGET_BUFFER + 1; stages[MESH].dcls[0][0] = 1;
        p_bind_handles *b = put(&s, OP_BIND_TEX, sizeof *b); b->stage = 4; b->n = 1; b->h[0] = 3;
    }
    stages[TASK].ent[0][0].access = NVN_GPU_ACC_RW;
    bind_pair(&s, 1, 2); record_mesh(&s, 2);
    if (follow) {
        memset(&g_cprog, 0, sizeof g_cprog);
        g_cprog.is_compute = 1; g_cprog.sh[0] = &g_fsh[0]; g_cprog.nent[0] = 1;
        g_cprog.ent[0][0] = stages[MESH].ent[0][0];
        *(int32_t *)put(&s, OP_BARRIER, sizeof(int32_t)) =
            NVN_BARRIER_ORDER_PRIMITIVES_BIT | NVN_BARRIER_INVALIDATE_SHADER_BIT;
        if (path == READ_ALIAS) {
            p_bind_buf *b = put(&s, OP_BIND_SSBO, sizeof *b);
            b->stage = NVN_GPU_SH_CS; b->addr = p + 0x1c00; b->size = 0x400;
        }
        p_dispatch *dp = put(&s, OP_DISPATCH, sizeof *dp); dp->x = dp->y = dp->z = 1;
    }
    read_path = path;
    early_copies = ms_copies = cs_copies = 0; ms_byte = cs_byte = -1;
    end(&s); submit1(&s);
    printf("mesh %s follow=%d copies(pre/ms/cs)=%d/%d/%d bytes(ms/cs)=%d/%d\n",
           path == READ_GMEM ? "gmem" : path == READ_ALIAS ? "alias" : "texel",
           follow, early_copies, ms_copies, cs_copies, ms_byte, cs_byte);
    CHECK(dispatched[TASK] == 1 && dispatched[MESH] == 1 && draws == 1 && cs_writes == follow);
    // 允许槽间 gm_inherit 拷贝在 TS 前录，但严禁源自 TS 写镜像的拷贝提前到 TS 派发前。
    int early_ts_src = 0;
    for (int i = 0; i < early_copies && i < 16; ++i) early_ts_src += (early_srcs[i] == ts_out.u.b.buf);
    CHECK(!early_ts_src && (path == READ_GMEM ? 1 : !early_copies) && ms_copies == 1 && ms_byte == TASK_BYTE);
    if (follow) CHECK(cs_copies == 1 && cs_byte == TASK_BYTE && ms_read.u.b.buf == cs_out.u.b.buf);
    CHECK(!nvn_unimpl_kinds());
    complete_mesh(); fake_complete(NVN_GPU_DONE_OK);
    if (path == READ_ALIAS) {
        CHECK(rp_buf_alias_set(v, sizeof virt, 0));
        nvn_be_pool_del(virt); nvn_be_pool_del(phys);
    }
    read_path = READ_NONE; g_caps_min_texel = g_caps_writable_stages = 0; g_buf_cpu_auto = old;
    end_probe();
}

// 同笔 TS、MS 的暂记不能相互吞掉。TS 填两个旧登记之间的空隙，MS 在末端追加。
static void run_merge_bridge(void) {
    extern int rp_test_gw_get(uint64_t, int, uint64_t *, uint64_t *);
    const int old = g_buf_cpu_auto;
    stream s = {0}; begin_probe(&s, 1); g_buf_cpu_auto = 1;
    const uint64_t addr = base_addr + 3 * PG;
    stages[TASK].ent[0][0].access = stages[MESH].ent[0][0].access = NVN_GPU_ACC_RW;
    bind_buffer(&s, OP_BIND_SSBO, 3, addr + 64);
    bind_buffer(&s, OP_BIND_SSBO, 4, addr + 192);
    bind_pair(&s, 1, 2); record_mesh(&s, 2); end(&s);
    nvn_be_sub_begin();
    CHECK(rp_post_gpu_write(addr, 64) && rp_post_gpu_write(addr + 128, 64) && rp_test_gw_live() == 2);
    nvn_be_exec(s.b); nvn_be_sub_commit();
    uint64_t off, len;
    CHECK(draws == 1 && dispatched[TASK] == 1 && dispatched[MESH] == 1 && !nvn_unimpl_kinds());
    CHECK(rp_test_gw_get(base_addr, 0, &off, &len) == 1 && off == 3 * PG && len == 256);
    g_land_copies = 0; g_land_copied = 0;
    complete_mesh(); fake_complete(NVN_GPU_DONE_OK);
    CHECK(!rp_test_gw_live() && g_land_copies == 1 && g_land_copied == 256);
    g_buf_cpu_auto = old; end_probe();
}

static void run_merge(int reject) {
    const int old = g_buf_cpu_auto;
    stream s = {0}; begin_probe(&s, reject);
    g_buf_cpu_auto = 1; reject_ms = reject;
    stages[TASK].ent[0][0].access = stages[MESH].ent[0][0].access = NVN_GPU_ACC_RW;
    bind_pair(&s, reject, 2);
    const int n = reject ? 1 : 12;
    for (int i = 0; i < n; i++) record_mesh(&s, 2);
    end(&s); submit1(&s);
    CHECK(!dispatched[TASK] && dispatched[MESH] == (reject ? 0 : n) && draws == dispatched[MESH]);
    const int live = rp_test_gw_live();
    CHECK(live == !reject);
    g_land_copies = 0; g_land_copied = 0;
    complete_mesh(); fake_complete(NVN_GPU_DONE_OK);
    printf("mesh writes reject=%d registrations=%d copies=%d bytes=%llu\n",
           reject, live, g_land_copies, (unsigned long long)g_land_copied);
    CHECK(!rp_test_gw_live() && g_land_copies == !reject && g_land_copied == (reject ? 0u : 64u));
    reject_ms = 0; g_buf_cpu_auto = old; end_probe();
}

struct feedback { nvn_gpu_arena_observer fn; uint32_t tag; };
static void *feedback_worker(void *arg) {
    const struct feedback *f = arg;
    const struct nvk_mesh_xo_hdr h = {.task_cap=250, .requested=200};
    for (int i = 0; i < 1000; i++) f->fn(&h, f->tag);
    return NULL;
}
static void run_capacity(void) {
    stream init = {0}; begin_probe(&init, 1); finish_probe(&init);
    indirect = 1;
    nvn_gpu_arena_observer old_fn = NULL;
    uint32_t old_tag = 0;
    // 两份程序低字节相同，各需 200 任务组，网格组数不同。再换 MS 键验证键对的另一半。
    for (int frame = 0; frame < 4; frame++) for (int i = 0; i < 3; i++) {
        stream s = {0}; g_arena_used = 0;
        uint64_t id = 0x11 + (i << 8) + ((uint64_t)frame << 32);
        memcpy(graphics.identity, &id, sizeof id);
        bind_pair(&s, i == 1 ? 0x111 : 0x11, i == 2 ? 0x122 : 0x22);
        record_mesh(&s, 2); end(&s); submit1(&s);
        CHECK(observers == 1);
        if (observers == 1) {
            struct nvk_mesh_xo_hdr *h = (void *)pending[0].cpu;
            CHECK(h->task_cap == (frame ? 250u : 64u));
            CHECK(h->mesh_cap == (frame ? 300u + 25u * i : 256u));
            if (!frame && !i) { old_fn = pending[0].fn; old_tag = pending[0].tag; }
            h->requested = 200; h->actual_mesh_groups = frame == 1 ? 1 : 240 + 20 * i;
        }
        complete_mesh(); fake_complete(NVN_GPU_DONE_OK);
    }
    CHECK(draws == 12 && nvn_unimpl_count("draw", "mesh_exchange_clamped") == 3);
    // 跨过初始散列表和高水位数组的扩容点，再读回第一项。
    struct feedback f = {old_fn, old_tag};
    pthread_t worker;
    int started = old_fn && !pthread_create(&worker, NULL, feedback_worker, &f);
    CHECK(started);
    for (int i = 0; i < 70; i++) {
        stream s = {0}; g_arena_used = 0;
        bind_pair(&s, 0x11, 0x1000 + i); record_mesh(&s, 2); finish_probe(&s);
    }
    if (started) CHECK(!pthread_join(worker, NULL));
    for (int reset = 0; reset < 2; reset++) {
        stream s = {0}; g_arena_used = 0;
        if (reset) { end_probe(); begin_probe(&s, 1); indirect = 1; }
        bind_pair(&s, 0x11, 0x22); record_mesh(&s, 2); end(&s); submit1(&s);
        CHECK(observers == 1 && old_fn);
        if (observers) CHECK(((const struct nvk_mesh_xo_hdr *)pending[0].cpu)->task_cap == (reset ? 64u : 250u));
        complete_mesh(); fake_complete(NVN_GPU_DONE_OK);
    }
    // 模拟旧会话迟到的完成通知，不可把旧的峰值写入复用同一数组下标的新程序。
    const struct nvk_mesh_xo_hdr late = {.task_cap=200, .requested=200};
    if (old_fn) old_fn(&late, old_tag);
    stream again = {0}; g_arena_used = 0;
    record_mesh(&again, 2); end(&again); submit1(&again);
    CHECK(observers == 1 && ((const struct nvk_mesh_xo_hdr *)pending[0].cpu)->task_cap == 64);
    complete_mesh(); fake_complete(NVN_GPU_DONE_OK);
    end_probe();
}
static void run_cut_guards(void) {
    stream s = {0}; pass_fresh();
    // 通道外只报「不在通道内」仍可切。剩下的时间线值要留给强制提交。
    nvn_be_sub_begin();
    g_fake_cut_why = 1;
    int base = g_main_commits;
    CHECK(rp_mesh_cut(&g_fake_cmd) == &g_fake_cmd && g_main_commits == base + 1);
    g_fake_cut_why = -1;
    for (int i = 1; i < 48; i++) {
        CHECK(rp_pre_cmd() == &g_fake_pre && rp_pre_flush() == rp_sub_fence() - 64 + i + 1);
        fake_complete(NVN_GPU_DONE_OK);
    }
    CHECK(rp_mesh_cut(&g_fake_cmd) == &g_fake_cmd && g_main_commits == base + 1);
    nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK);
    // 同一通道内用完所有遮挡槽，必须保留最后一槽，不能切掉再重开。
    q_env(&s); q_counter(&s, OP_RESET_COUNTER, NVN_COUNTER_TYPE_SAMPLES_PASSED, NULL);
    q_draw(&s); end(&s); submit1(&s); fake_complete(NVN_GPU_DONE_OK);
    nvn_be_sub_begin(); nvn_be_exec(s.b);
    for (int i = 1; i < FAKE_OCC_SLOTS; ++i) { rp_occl_pause(&g_fake_cmd); rp_occl_draw(&g_fake_cmd); }
    CHECK(g_fake_cmd.occ_cur == FAKE_OCC_SLOTS - 1);
    base = g_main_commits;
    CHECK(rp_mesh_cut(&g_fake_cmd) == &g_fake_cmd && g_main_commits == base);
    CHECK(g_fake_cmd.occ_cur == FAKE_OCC_SLOTS - 1 && !nvn_unimpl_kinds());
    nvn_be_sub_commit(); fake_complete(NVN_GPU_DONE_OK); pass_fresh();
}
static void run_batch(int borrowed) {
    stream s = {0}; begin_probe(&s, 0); bind_pair(&s, 0, 2);
    // 每笔 16,016,128 字节，64 MiB 放四笔，第五、第九笔分配前必须已经提交。
    first_commit = g_main_commits; g_gdraws = g_ncd = 0;
    g_rcond = 1; block_cut = borrowed; g_fake_cut_why = borrowed ? 4 : 0;
    area_scissor(&s, 3, 5, 16, 12);
    // 第一段写的两份时间戳在本次提交内按零比较。若切段丢了登记，会误画额外一笔。
    uint64_t values[4] = {1, 0, 2, 0};
    q_counter(&s, OP_REPORT_COUNTER, NVN_COUNTER_TYPE_TIMESTAMP, values);
    q_counter(&s, OP_REPORT_COUNTER, NVN_COUNTER_TYPE_TIMESTAMP, values + 2);
    for (int i = 0; i < BATCH; i++) record_mesh(&s, GROUPS);
    p_render_cond *rc = put(&s, OP_RENDER_COND, sizeof *rc);
    rc->mode = 1; rc->addr = (uintptr_t)values;
    record_mesh(&s, 2);
    finish_probe(&s);
    CHECK(allocated == BATCH && draws == BATCH && dispatched[MESH] == BATCH && dispatched[EXPAND] == BATCH);
    printf("mesh batch borrowed=%d commits=%d draws=%d\n", borrowed, g_ncd, draws);
    if (borrowed) CHECK(g_ncd == 1 && g_cd[0] == BATCH);
    else CHECK(g_ncd == 3 && g_cd[0] == 4 && g_cd[1] == 8 && g_cd[2] == 9);
    g_fake_cut_why = -1; block_cut = g_rcond = 0;
    CHECK(observer_calls == BATCH && !nvn_unimpl_kinds());
    for (int i = 0; i < allocated; i++) free(large[i].cpu);
    end_probe();
}

static void run_inherit(int arm, int landed, int same) {
    static _Alignas(4096) uint8_t other[2 * PG];
    const int old = g_buf_cpu_auto;
    stream s = {0}; begin_probe(&s, arm != 2); g_buf_cpu_auto = 1; apply_writes = 1; armed_stub = 1;
    g_caps_writable_stages = 1u << NVN_GPU_SH_CS;
    stages[MESH].ent[0][0].src_kind = NVN_RB_GMEM;
    memset(&g_cprog, 0, sizeof g_cprog);
    g_cprog.is_compute = 1; g_cprog.sh[0] = &g_fsh[0]; g_cprog.nent[0] = 1;
    g_cprog.ent[0][0] = (nvn_gpu_layout_ent){.cls=NVN_GPU_RES_SSBO, .src_kind=NVN_RB_GMEM, .access=NVN_GPU_ACC_RW, .count=1};
    p_dispatch *dp = put(&s, OP_DISPATCH, sizeof *dp); dp->x = dp->y = dp->z = 1;
    end(&s); read_path = READ_GMEM; raw_cold = 1; submit1(&s); raw_cold = 0;
    fake_complete(NVN_GPU_DONE_OK);
    stream a = {0};
    g_cprog.nent[0] = 2;
    g_cprog.ent[0][1] = (nvn_gpu_layout_ent){.cls=NVN_GPU_RES_SSBO, .src_kind=NVN_RB_GMEML, .access=NVN_GPU_ACC_RW, .count=1, .binding=1};
    dp = put(&a, OP_DISPATCH, sizeof *dp); dp->x = dp->y = dp->z = 1;
    end(&a); raw_write = 1;
    if (same) { nvn_be_sub_begin(); nvn_be_exec(a.b); } else submit1(&a);
    raw_write = 0; read_path = READ_NONE;
    if (landed) fake_complete(NVN_GPU_DONE_OK);
    if (same) nvn_be_pool_add(other, sizeof other);
    stream b = {0}; g_cprog.nent[0] = 1; cs_writes = 0; memset(dispatched, 0, sizeof dispatched);
    if (arm) { bind_pair(&b, arm == 1, 2); record_mesh(&b, 2); }
    *(int32_t *)put(&b, OP_BARRIER, sizeof(int32_t)) =
        NVN_BARRIER_ORDER_PRIMITIVES_BIT | NVN_BARRIER_INVALIDATE_SHADER_BIT;
    dp = put(&b, OP_DISPATCH, sizeof *dp); dp->x = dp->y = dp->z = 1;
    end(&b);
    read_path = READ_GMEM; ms_byte = cs_byte = -1; early_copies = ms_copies = cs_copies = 0;
    if (same) { nvn_be_exec(b.b); nvn_be_sub_commit(); } else submit1(&b);
    CHECK(cs_byte == RAW_BYTE && (!arm || ms_byte == RAW_BYTE) && !nvn_unimpl_kinds());
    complete_mesh(); fake_complete(NVN_GPU_DONE_OK);
    CHECK(g_pmem[3 * PG] == RAW_BYTE);
    if (same) nvn_be_pool_del(other);
    read_path = READ_NONE; apply_writes = 0; armed_stub = 0; g_caps_writable_stages = 0; g_buf_cpu_auto = old; end_probe();
}

int main(void) {
    rp_perf_refresh();
    for (int mode = 0; mode < 3; mode++)
        for (indirect = 0; indirect <= 1; indirect++)
            for (int ts = 0; ts < 2; ts++) run_chain(ts, mode, 0);
    indirect = 0;
    for (int failure = 1; failure <= 8; failure++) run_chain(0, 1, failure);
    run_chain(1, 1, 10);
    indirect = 1; run_chain(1, 2, 9);
    for (int i = TS_TO_MS; i <= MS_INVALID; i++) run_binding(i);
    run_capacity();
    for (int follow = 0; follow <= 1; ++follow) {
        run_order(READ_GMEM, follow); run_order(READ_ALIAS, follow);
    }
    run_order(READ_TEXEL, 0);
    for (int landed = 1; landed >= 0; --landed)
        for (int arm = 0; arm < 3; ++arm) run_inherit(arm, landed, 0);
    for (int arm = 0; arm < 3; ++arm) run_inherit(arm, 0, 1);
    run_merge(0); run_merge(1); run_merge_bridge();
    run_cut_guards();
    run_batch(0); run_batch(1);
    printf("mesh replay: %d checks, %d failures\n", g_checks, g_fail);
    return !!g_fail;
}
