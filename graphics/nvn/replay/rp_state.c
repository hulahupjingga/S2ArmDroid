// 状态类命令的落地（对齐 nvn_mtl.m state_op @10374、state_reset @7222、bind_stages @7177、bb_fresh / bh_fresh @6478）。
#include "rp_state.h"
#include "rp_res.h"
#include "rp_shader.h"
#include "nvn_plat.h"
#include "nvn_unimpl.h"
#include <string.h>

struct rp_state rp_S;
uint64_t rp_tex_sep_gen[6];
struct rp_target rp_R;
uint8_t rp_pso_dirty, rp_dss_dirty, rp_args_dirty[6], rp_args_ubo[6];
uint8_t rp_bind_dirty[6], rp_ubo_facts_live;
static int ubo_dirty_split = -1;

static inline int ubo_dirty_split_for_apply(int live) {
    if (ubo_dirty_split >= 0) return ubo_dirty_split;
    const int enabled = nvn_plat_flag("nvk_ubo_dirty_split", 1) == 1;
    if (live) ubo_dirty_split = enabled;
    return enabled;
}
int rp_ubo_dirty_split_on(void) { return ubo_dirty_split_for_apply(1); }
static uint64_t g_push_seq;
struct rp_ver rp_V; static uint64_t g_ver_seq;
#define VER(f) (rp_V.f = ++g_ver_seq)
static void ver_all_tex(void) { for (int i = 0; i < 6; i++) { VER(tex[i]); VER(samp[i]); } }

int nvn_dpool_base(const void *pool, int tex);   // hle_nvn.c：描述符池的编号在宿主表里的起点

static void args_dirty_all(void) { memset(rp_args_dirty, 1, sizeof rp_args_dirty); }
void rp_dirty_all(void) { rp_pso_dirty = rp_dss_dirty = 1; args_dirty_all(); VER(all); }

// 着色器来源消费的「当前有效图形阶段」与各阶段的键：OP_BIND_PROGRAM 按阶段窄化后的结果。
//   *_of 取任一份状态（推演用它自己那份），不带后缀的取回放状态 rp_S。
uint32_t rp_shader_graphics_stages_of(const struct rp_state *S) {
    uint32_t m = 0;
    for (int st = 0; st < 5; st++) if (S->bser[st]) m |= 1u << st;
    return m;
}
int rp_shader_stage_key_of(const struct rp_state *S, unsigned st, uint8_t key[8]) {
    if (st > 4 || !S->bser[st] || !(S->skey_ok >> st & 1)) return 0;
    if (key) memcpy(key, S->skey[st], 8);
    return 1;
}
uint32_t rp_shader_graphics_stages(void) { return rp_shader_graphics_stages_of(&rp_S); }
int rp_shader_stage_key(unsigned st, uint8_t key[8]) { return rp_shader_stage_key_of(&rp_S, st, key); }

// 只在有大池且登记纪元变化时取锁。先读纪元再取最高号，并发的新登记最晚下一笔可见。
// 图形和计算共用这份快照；即使是派发先消费升档，也要让下一笔绘制重取程序。
static uint64_t g_pool_gen;
static int pool_length_update(struct rp_state *S, int samp, enum rp_pool_query query) {
    const int n = samp ? S->samp_pool_n : S->tex_pool_n;
    const int base = samp ? S->samp_base : S->tex_base;
    uint16_t *len = samp ? &S->samp_effective : &S->tex_effective;
    const int max_id = rp_pool_max_id(samp, base, n >= 0xffff ? n : 0, query);
    const uint16_t next = n >= 0xffff ? rp_pool_bucket(samp, max_id) : 0;
    uint8_t *overflow = samp ? &S->samp_pool_overflow : &S->tex_pool_overflow;
    const int over = n >= 0xffff && rp_pool_overflow(samp, max_id);
    const int changed = *len != next || *overflow != over;
    *len = next; *overflow = over;
    return changed;
}
int rp_pool_lengths_refresh(struct rp_state *S) {
    const int live = S == &rp_S;
    if (live) {
        const uint64_t gen = rp_tex_reg_gen();
        if (gen == g_pool_gen) return 0;
        g_pool_gen = gen;
    }
    const enum rp_pool_query query = live ? RP_POOL_REFRESH : RP_POOL_PEEK;
    int changed = 0;
    if (S->tex_pool_n >= 0xffff) changed |= pool_length_update(S, 0, query);
    if (S->samp_pool_n >= 0xffff) changed |= pool_length_update(S, 1, query);
    if (live && changed) { rp_pso_dirty = 1; args_dirty_all(); ver_all_tex(); }
    return changed;
}

// 变换反馈状态代号：进程内单调（rp_state_reset 清零 rp_S 后也不会和清零前记下的代号撞上）
static uint64_t g_tf_gen_ctr;
void rp_state_reset(void) {
    ubo_dirty_split = -1; g_pool_gen = UINT64_MAX;
    memset(rp_args_ubo, 0, sizeof rp_args_ubo);
    memset(&rp_S, 0, sizeof rp_S); memset(&rp_R, 0, sizeof rp_R); ver_all_tex(); for (int i = 0; i < 6; i++) { VER(ubo[i]); VER(ssbo[i]); VER(img[i]); } VER(vbuf); VER(dyn); for (int i = 0; i < 6; i++) rp_tex_sep_gen[i]++;
    for (int i = 0; i < 8; i++) rp_S.blend[i] = (blend_st){.target = (unsigned)i, .src_rgb = NVN_BLEND_FUNC_ONE, .dst_rgb = NVN_BLEND_FUNC_ZERO, .src_a = NVN_BLEND_FUNC_ONE, .dst_a = NVN_BLEND_FUNC_ZERO, .eq_rgb = NVN_BLEND_EQUATION_ADD, .eq_a = NVN_BLEND_EQUATION_ADD};
    rp_S.color = (color_st){0, NVN_LOGIC_OP_COPY, NVN_ALPHA_FUNC_ALWAYS}; rp_S.chmask.mask = 0xffffffffu;
    rp_S.ms.enable = 1;
    rp_S.poly = (poly_st){NVN_FACE_NONE, NVN_FRONT_FACE_CCW, NVN_POLYGON_MODE_FILL, 0};
    rp_S.ds = (ds_st){0, 1, NVN_DEPTH_FUNC_LESS, 0, NVN_STENCIL_FUNC_ALWAYS, NVN_STENCIL_FUNC_ALWAYS, 1, 1, 1, 1, 1, 1};
    rp_S.patch_size = 3;
    rp_S.st_vmask[0] = rp_S.st_vmask[1] = rp_S.st_wmask[0] = rp_S.st_wmask[1] = 0xff; rp_S.dr[1] = 1;
    rp_dirty_all();
}

// 状态类命令落进 S / R。live = 1：就是回放的 rp_S / rp_R，同时立脏位、换版本号、记未接（原 rp_state_op 的全部行为）；
//   live = 0（推演，rp_state_apply）：只改 S / R，不写任何全局（脏位、版本号、代号、推送序号、未接计数）也不写录制；
//   *chg（可空）按位并上：RP_CHG_PIPE = 改了管线描述或选程序用得到的状态（回放立 rp_pso_dirty / 图形阶段 rp_args_dirty，下一笔重取管线）；
//   RP_CHG_DSS = 改了深度模板状态（回放立 rp_dss_dirty：绘制不消费它，只在下一次开通道时重取管线，见 rp_pass.c pass_begin_colors 末尾）。
#define LIVE(x) do { if (live) { x; } } while (0)
#define VERL(f) LIVE(rp_V.f = ++g_ver_seq)
#define PSO_DIRTY() do { if (live) rp_pso_dirty = 1; if (chg) *chg |= RP_CHG_PIPE; } while (0)
#define DSS_DIRTY() do { if (live) rp_dss_dirty = 1; if (chg) *chg |= RP_CHG_DSS; } while (0)
#define ARGS(st) do { const int st_ = (st); if (live) rp_args_dirty[st_] = 1; if (chg && st_ < 3) *chg |= RP_CHG_PIPE; } while (0)
#define ARGS_ALL() do { if (live) args_dirty_all(); if (chg) *chg |= RP_CHG_PIPE; } while (0)
#define LIVE_UNIMPL(...) LIVE(nvn_unimpl(__VA_ARGS__))
static __attribute__((noinline)) void state_bind_program(struct rp_state *S, int live, uint8_t *chg,
                                                         const void *a, uint32_t size) {
    p_bind_program t;
    const p_bind_program *bp = bind_program_rec(a, size, &t);
    // 客体程序内存可在录制后释放，回放只保留录制时的序号和键。
    uint64_t ser = bp->prog ? bp->snap.serial : 0;
    // 程序实际有哪些阶段的着色器：快照的 stage_of[]（同旧 vk_record.c 的取法），nstage 是着色器项数。
    // 取不到（快照缺 / 有认不出的阶段）时 known=0，沿用旧规则（本次掩码照单全收），留给绘制时按名字报。
    uint32_t prog_st = 0; int prog_known = 0;
    if (bp->snap.nstage > 0) {
        uint32_t m = 0; int ok = 1;
        for (uint32_t i = 0; i < bp->snap.nstage && i < 6u; i++) {
            unsigned st = bp->stage_of[i];
            if (st > 5) { ok = 0; break; }
            m |= 1u << st;
        }
        if (ok) { prog_st = m; prog_known = 1; }
    }
    // 各阶段的着色器键：记录里的 keys 按程序的着色器数组序，stage_of 给出每一项是哪个 NVN 阶段
    for (int i = 0; i < 6; i++) { unsigned st = bp->stage_of[i]; if (st > 5 || !(bp->stages >> st & 1)) continue;
        if (bp->kok >> i & 1) { memcpy(S->skey[st], bp->keys[i], 8); S->skey_ok |= (uint8_t)(1u << st); } else S->skey_ok &= (uint8_t)~(1u << st); }
    for (int st = 0; st < 6; st++) if ((bp->stages >> st & 1) && !ser) S->skey_ok &= (uint8_t)~(1u << st);   // 解绑
    if (bp->stages & 0x20) { if (S->cser != ser) ARGS_ALL(); S->cser = ser; }
    if (bp->stages & 0x1f) {
        int ch = 0;
        for (int st = 0; st < 5; st++) {
            if (!(bp->stages >> st & 1)) continue;   // 本次掩码没覆盖的阶段：保留原绑定（NVN 按阶段绑定）
            if (prog_known && !(prog_st >> st & 1)) {
                if (st < 2) continue;   // 顶点 / 片元不能被关：程序没有就保留原绑定（同 iOS bind_stages）
                if (S->bser[st]) ch = 1;   // 几何 / 细分：程序没有就解绑旧程序（同 iOS）
                S->bser[st] = 0; S->skey_ok &= (uint8_t)~(1u << st);
                continue;
            }
            if (S->bser[st] != ser) ch = 1;
            S->bser[st] = ser;
        }
        if (ch) { PSO_DIRTY(); ARGS_ALL(); }
    }
}

static inline void state_bind_buf(struct rp_state *S, int live, uint8_t *chg, uint32_t op, const p_bind_buf *b) {
    if ((unsigned)b->stage >= 6 || (unsigned)b->index >= 16) return;
    p_bind_buf *d = op == OP_BIND_UBO ? &S->ubo[b->stage][b->index] : &S->ssbo[b->stage][b->index];
    if (d->stage == b->stage && d->index == b->index && d->addr == b->addr && d->size == b->size) return;
    const int bind_only = op == OP_BIND_UBO && !rp_ubo_facts_live && (d->size != 0) == (b->size != 0);   // 常量缓冲只换地址 / 长度、有没有绑不变
    if (op == OP_BIND_UBO) VERL(ubo[b->stage]); else VERL(ssbo[b->stage]);
    *d = *b;
    if (op == OP_BIND_UBO && b->stage < RP_PROG_STAGES && ubo_dirty_split_for_apply(live)) LIVE(rp_args_ubo[b->stage] = 1);
    else if (bind_only) LIVE(rp_bind_dirty[b->stage] = 1);
    else ARGS(b->stage);
}

static __attribute__((noinline)) void state_bind_buf_deferred(struct rp_state *S, int live, uint8_t *chg,
                                                              uint32_t op, const p_bind_buf *b) {
    const NVNbufferRange *r = (const NVNbufferRange *)(uintptr_t)b->addr;
    const p_bind_buf resolved = {b->stage & ~BIND_BUF_DEFER, b->index, r ? nvn_ga2ca(r->address) : 0, r ? r->size : 0};
    state_bind_buf(S, live, chg, op, &resolved);
}

static inline int state_write_handles(uint64_t *dst, const uint64_t *src, int n) {
    int changed = 0;
    for (int i = 0; i < n; i++) {
        if (dst[i] == src[i]) continue;
        dst[i] = src[i]; changed = 1;
    }
    return changed;
}

static inline void state_bind_handles(struct rp_state *S, int live, uint8_t *chg, uint32_t op, const p_bind_handles *b) {
    const int stage = b->stage, first = b->first, n = b->n;
    const unsigned limit = op == OP_BIND_TEX ? RP_NTEX : op == OP_BIND_SAMP ? 128 : 32;
    if ((unsigned)stage >= 6 || (unsigned)n > limit || (unsigned)first > limit - (unsigned)n) {
        if (op == OP_BIND_IMG) LIVE_UNIMPL("rec", "bind_img_out_of_range", b);
        return;
    }
    if (op == OP_BIND_SAMP) {
        for (int i = 0; i < n; i++) {
            const int slot = first + i;
            if (!S->samp_bound[stage][slot] || S->samp[stage][slot] != b->h[i]) { ARGS(stage); VERL(samp[stage]); }
            S->samp_bound[stage][slot] = 1; S->samp[stage][slot] = b->h[i];
        }
    } else if (op == OP_BIND_TEX) {
        if (!state_write_handles(&S->tex[stage][first], b->h, n)) return;
        ARGS(stage); VERL(tex[stage]);
        if (first + n > NVN_SEPTEX_SLOT0) LIVE(rp_tex_sep_gen[stage]++);
    } else if (state_write_handles(&S->img[stage][first], b->h, n)) {
        ARGS(stage); VERL(img[stage]);
    }
}

// 真回放更新录制里的句柄；推演在私有副本解包，留给真回放再读游戏内存。
static __attribute__((noinline)) void state_bind_handles_deferred(struct rp_state *S, int live, uint8_t *chg,
                                                                  uint32_t op, const p_bind_handles *b) {
    p_bind_handles tmp;
    p_bind_pool_bases bases; memcpy(&bases, b->h + b->n, sizeof bases);
    uint64_t *h = live ? (uint64_t *)b->h : tmp.h;
    memcpy(h, (const void *)(uintptr_t)b->src, sizeof *h * (size_t)b->n);
    for (int i = 0; i < b->n; i++) {
        const uint64_t tid = h[i] & 0xfffff, sid = h[i] >> 20;
        h[i] = (tid + (uint64_t)bases.tbase) | ((sid || op == OP_BIND_SAMP) ? sid + (uint64_t)bases.sbase : 0) << 20;
    }
    if (!live) {
        tmp.stage = b->stage; tmp.first = b->first; tmp.n = b->n;
        b = &tmp;
    }
    state_bind_handles(S, live, chg, op, b);
}

// 按调用点的固定字节数判等，保留记录的位模式。
static inline int state_copy_changed(void *dst, const void *src, size_t n) {
    if (!memcmp(dst, src, n)) return 0;
    memcpy(dst, src, n);
    return 1;
}

// 已经存的是规范格式。原字相同即可跳过；不同时 RGBX 和 RGB 仍可能等价。
// 完整组一次比较 16 字节，尾部逐项读。数量已变或前面已有实变时，余下只转换和写入，
// 不再比较旧状态（数量增加时新增项也没有有效的旧值）。
static inline int attr_group(va_st *dst, const uint32_t *src, unsigned n, int changed) {
    va_st at[4];
    const size_t bytes = n * sizeof *at;
    if (!changed && !memcmp(dst, src, bytes)) return 0;
    memcpy(at, src, bytes);
    for (unsigned i = 0; i < n; i++) at[i].fmt = nvn_vattr_fmt_canon(at[i].fmt);
    changed = changed || memcmp(dst, at, bytes);
    memcpy(dst, at, bytes);
    return changed;
}

static int state_apply(struct rp_state *S, struct rp_target *R, int live, uint8_t *chg, uint32_t op, const void *a, uint32_t size) {
    switch (op) {
        case OP_SCISSOR: if (!R->has_sc || memcmp(&R->sc, a, sizeof R->sc)) VERL(dyn);
            R->sc = *(const p_scissor *)a; R->has_sc = 1; return 1;
        case OP_PUSH_CONST: case OP_PUSH_CONST_PTR: { if (!live) return 1;   // 推送常量不进管线描述、不参与选程序：推演不碰
            const p_push_const *pc = a; int c = pc->compute ? 1 : 0;
            const void *src = op == OP_PUSH_CONST ? (const void *)(pc + 1) : (const void *)(uintptr_t)((const p_push_const_ptr *)a)->data;
            if (pc->offset + pc->size > NVN2_PUSH_BYTES || !src) return 1;
            memcpy(S->push[c][pc->slot & (NVN2_PUSH_SLOTS - 1)] + pc->offset, src, pc->size); S->push_ver[c][pc->slot & (NVN2_PUSH_SLOTS - 1)] = ++g_push_seq;
            if (c) ARGS(5); else LIVE(memset(rp_bind_dirty, 1, 5));   // 图形：推送常量不参与选程序，只要重发绑定
            return 1; }
        case OP_SET_TEX_POOL: case OP_SET_SAMP_POOL: { int tex = op == OP_SET_TEX_POOL, b = nvn_dpool_base(((const p_set_pool *)a)->pool, tex);
            if (b != (tex ? S->tex_base : S->samp_base)) { if (tex) S->tex_base = b; else S->samp_base = b; ARGS_ALL(); LIVE(ver_all_tex()); }
            const dpool_t *dp = ((const p_set_pool *)a)->pool;
            int *declared = tex ? &S->tex_pool_n : &S->samp_pool_n;
            const int old = *declared, n = dp ? dp->n : 0;
            *declared = n;
            const int step = (old >= 0xffff || n >= 0xffff) && pool_length_update(S, !tex, live ? RP_POOL_BIND : RP_POOL_PEEK);
            if (old != n || step) { PSO_DIRTY(); LIVE(ver_all_tex()); }
            return 1; }
        case OP_BIND_PROGRAM: state_bind_program(S, live, chg, a, size); return 1;
        case OP_BIND_STATE: {
            p_bind_state b; memcpy(&b, a, sizeof b); nvn_state_canon(b.kind, b.bytes);   // 不是状态的位不进 rp_S / 管线描述
            int changed;
            switch (b.kind) {
                case 0: { blend_st bs; memcpy(&bs, b.bytes, sizeof bs);
                    changed = state_copy_changed(&S->blend[bs.target], b.bytes, sizeof bs); break; }
                case 1: changed = state_copy_changed(&S->color, b.bytes, sizeof S->color); break;
                case 2: changed = state_copy_changed(&S->chmask, b.bytes, sizeof S->chmask); break;
                case 3: changed = state_copy_changed(&S->ms, b.bytes, sizeof S->ms); break;
                case 4: changed = state_copy_changed(&S->poly, b.bytes, sizeof S->poly); break;
                case 5: changed = state_copy_changed(&S->ds, b.bytes, sizeof S->ds); break;
                default: return 1;
            }
            if (changed) {
                if (b.kind == 4 || b.kind == 5) VERL(dyn);
                if (b.kind == 5) DSS_DIRTY(); else PSO_DIRTY();
            }
            return 1; }
        case OP_BIND_VATTR: {
            const p_bind_vattr *b = a;
            if ((unsigned)b->n > NVN_VATTR_MAX) return 1;
            int changed = S->nattr != b->n, i = 0;
            for (; i + 4 <= b->n; i += 4) changed = attr_group(&S->attr[i], &b->st[i], 4, changed);
            for (; i < b->n; i++) changed = attr_group(&S->attr[i], &b->st[i], 1, changed);
            if (changed) { S->nattr = b->n; PSO_DIRTY(); VERL(vbuf); }
            return 1; }
        case OP_BIND_VSTREAM: {
            const p_bind_vstream *b = a;
            if ((unsigned)b->n > 16) return 1;
            int changed = S->nstream != b->n;
            for (int i = 0; i < b->n; i++)
                changed |= state_copy_changed(&S->stream[i], &b->st[i], sizeof S->stream[i]);
            if (changed) { S->nstream = b->n; PSO_DIRTY(); VERL(vbuf); }
            return 1; }
        case OP_BIND_VBUF: {
            if (size - 8 == sizeof(p_bind_vbuf_single)) {
                const p_bind_vbuf_single *b = a;
                if ((unsigned)b->first < 16) {
                    NVNbufferRange *d = &S->vbuf[b->first];
                    if (d->address != b->addr || d->size != b->size) {
                        d->address = b->addr; d->size = b->size; VERL(vbuf);
                    }
                }
            } else {
                const p_bind_vbuf *b = a;
                if (b->n < 0 || b->n > 16 || (unsigned)b->first > 16u - (unsigned)b->n) return 1;
                int changed = 0;
                for (int i = 0; i < b->n; i++) {
                    NVNbufferRange *d = &S->vbuf[b->first + i];
                    if (d->address == b->r[i].address && d->size == b->r[i].size) continue;
                    *d = b->r[i]; changed = 1;
                }
                if (changed) VERL(vbuf);
            }
            return 1; }
        case OP_BIND_UBO: case OP_BIND_SSBO: {
            const p_bind_buf *b = a;
            if (b->stage & BIND_BUF_DEFER) state_bind_buf_deferred(S, live, chg, op, b);
            else state_bind_buf(S, live, chg, op, b);
            return 1; }
        case OP_BIND_TEX1: {
            const p_bind_tex1 *b1 = a;
            const int stage = b1->stage, slot = b1->slot & ~BIND_TEX1_AT;
            if ((unsigned)stage >= 6 || (unsigned)slot >= RP_NTEX) return 1;
            const uint64_t h = bind_tex1_handle(b1);
            if (S->tex[stage][slot] != h) {
                S->tex[stage][slot] = h; ARGS(stage); VERL(tex[stage]);
                if (slot >= NVN_SEPTEX_SLOT0) LIVE(rp_tex_sep_gen[stage]++);
            }
            return 1; }
        case OP_BIND_TEX: case OP_BIND_SAMP: case OP_BIND_IMG: {
            const p_bind_handles *b = a;
            if ((unsigned)b->n > 32) {
                if (op == OP_BIND_TEX) LIVE_UNIMPL("rec", "bind_tex_count_overwritten", a);
                return 1;
            }
            if (b->defer && b->src && b->n) state_bind_handles_deferred(S, live, chg, op, b);
            else state_bind_handles(S, live, chg, op, b);
            return 1; }
        case OP_STENCIL: { const p_stencil *b = a;
            if (b->which != 2) DSS_DIRTY();
            VERL(dyn);   // 模板三个动态量：命令来得少，不逐项比
            for (int f = 0; f < 2; f++) if (b->face & (1 << f)) { if (b->which == 0) S->st_vmask[f] = (uint32_t)b->value_mask; else if (b->which == 1) S->st_wmask[f] = (uint32_t)b->mask; else S->st_ref[f] = (uint32_t)b->ref; }
            return 1; }
        case OP_POLY_OFFSET: if (memcmp(&S->po, a, sizeof S->po)) VERL(dyn);
            S->po = *(const p_poly_offset *)a; return 1;
        case OP_VIEWPORTS: { const p_viewports *b = a; if (b->first < 0 || b->n < 0 || b->first + b->n > 16) return 1;
            for (int i = 0; i < b->n; i++) { if (memcmp(S->vp[b->first + i], b->v[i], 16)) VERL(dyn); memcpy(S->vp[b->first + i], b->v[i], 16); }
            if (!S->has_vp) VERL(dyn);
            S->has_vp = 1; return 1; }
        case OP_DEPTH_RANGE: { const p_depth_range *b = a; if (memcmp(&S->dr[0], &b->n, 4) || memcmp(&S->dr[1], &b->f, 4)) VERL(dyn); S->dr[0] = b->n; S->dr[1] = b->f; return 1; }
        case OP_DEPTH_CLAMP: { int on = ((const p_depth_clamp *)a)->on; if ((on != 0) != (S->depth_clamp != 0)) PSO_DIRTY();   // 原生接口里深度夹取是管线状态
            S->depth_clamp = on; return 1; }
        case OP_VP_SWIZZLE: {
            const p_vp_swizzle *b = a;
            if ((unsigned)b->n > 16 || (unsigned)b->first > 16u - (unsigned)b->n) return 1;
            int changed = 0;
            for (int i = 0; i < b->n; i++)
                changed |= state_copy_changed(S->vp_sw[b->first + i], b->sw[i], sizeof b->sw[i]);
            if (changed) VERL(dyn);
            return 1; }
        case OP_BLEND_COLOR: if (memcmp(S->blend_color, ((const p_blend_color *)a)->rgba, 16)) VERL(dyn);
            memcpy(S->blend_color, ((const p_blend_color *)a)->rgba, 16); return 1;
        case OP_TF_BIND: { const p_tf_bind *b = a; if (b->index >= 0 && b->index < 4) { S->tf[b->index] = *b; S->tf_reset |= 1u << b->index; S->tf_gen = ++g_tf_gen_ctr; } return 1; }
        case OP_TF_STATE: { const p_tf_state *b = a;
            if (b->what == 0) { S->tf_on = 1; S->tf_ctl = b->ctl; memset(S->tf_off, 0, sizeof S->tf_off); S->tf_reset = 0xF; } else S->tf_on = b->what == 3;
            S->tf_gen = ++g_tf_gen_ctr;
            return 1; }
        case OP_PRIM_RESTART: { const p_prim_restart *r = a;
            if ((r->on != 0) != (S->restart.on != 0)) PSO_DIRTY();
            S->restart = *r; return 1; }
        case OP_ALPHA_REF: { float r = ((const p_alpha_ref *)a)->ref;   // 透明测试开着时参考值是着色器编译事实：变了要重新取程序
            if (r != S->alpha_ref) { S->alpha_ref = r; if (S->color.alpha_func >= 1 && S->color.alpha_func <= 7) PSO_DIRTY(); }
            return 1; }
        case OP_SET_PATCH_SIZE: { int sz = ((const p_set_patch_size *)a)->size;
            if (sz > 0 && sz <= 32 && sz != S->patch_size) { S->patch_size = sz; PSO_DIRTY(); } return 1; }
        case OP_RAST_DISCARD: { int on = ((const p_rast_discard *)a)->on;
            if ((on != 0) != (S->rast_discard != 0)) PSO_DIRTY();
            S->rast_discard = on; return 1; }
        default: return 0;
    }
}
#undef LIVE_UNIMPL
#undef ARGS_ALL
#undef ARGS
#undef DSS_DIRTY
#undef PSO_DIRTY
#undef VERL
#undef LIVE
int rp_state_op(uint32_t op, const void *a, uint32_t size) { return state_apply(&rp_S, &rp_R, 1, NULL, op, a, size); }
int rp_state_apply(struct rp_state *S, struct rp_target *R, uint32_t op, const void *a, uint32_t size, uint8_t *chg) { return state_apply(S, R, 0, chg, op, a, size); }
