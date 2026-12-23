// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// 前缀走等价性：同一条提交流，「串行全量回放」与「前缀走 + skip_defer 回放」留下的状态与回写账必须逐字相同。
// 这是并行录制者（前缀快照起跑 + skip_defer）契约的宿主证明；变异负对照见 rp_prefix_mutation_test.py。
// 红行标记：RED P1-state / P2-rc / P3-sub / P4-wait / P5-fence。
#define main replay_other_tests_main
#include "t_nvn_replay.c"
#undef main
#include "rp_rec.h"

void rp_prefix_walk(const uint8_t *q);
void rp_exec_set_skip_defer(int on);
void rp_prefix_test_rc(int *skip, int *active, uint32_t *npend, uint32_t *occ_n);
void rp_prefix_test_sync(uint64_t *published);
void rp_prefix_test_bind_sync(void *s);
void rp_prefix_test_sub(int *n, int *noe, int *ngw);

static volatile uint32_t g_ev;
static sync_t g_sy;
static uint64_t g_ts_dst[4];   // 条件渲染比较两份 16 字节报告（addr 和 addr + 16）。

static void build(stream *s, tex_t *rt) {
    q_env(s);
    const tex_t *cs[1] = {rt};
    put_set_rt_n(s, cs, 1, NULL);
    q_draw(s);
    q_counter(s, OP_REPORT_COUNTER, NVN_COUNTER_TYPE_TIMESTAMP, g_ts_dst);
    p_render_cond *rc = put(s, OP_RENDER_COND, sizeof *rc);
    rc->mode = 0;
    rc->addr = (uint64_t)(uintptr_t)g_ts_dst;
    q_draw(s);
    uint8_t *r = put(s, OP_SIGNAL_EVENT, 16);
    volatile uint32_t *pv = &g_ev;
    uint32_t m = 0, v = 7;
    memcpy(r, &pv, 8);
    memcpy(r + 8, &m, 4);
    memcpy(r + 12, &v, 4);
    r = put(s, OP_FENCE_SYNC, 16);   // {同步对象, 活表代号}：夹具的同步对象视为已 nvnSyncInitialize
    sync_t *ps = &g_sy;
    const uint64_t sg = sync_reg(ps);
    memcpy(r, &ps, 8);
    memcpy(r + 8, &sg, 8);
    r = put(s, OP_WAIT_SYNC, 8);
    memcpy(r, &ps, 8);
    put_set_rt_n(s, cs, 1, NULL);
    q_draw(s);
    end(s);
}

// 观察点：rp_S 的绑定/状态槽 + 条件渲染账 + 本提交回写账
static void snap(struct rp_state *st, int *skip, int *active, uint32_t *npend, uint32_t *occn, int *n, int *noe, int *ngw) {
    *st = rp_S;
    rp_prefix_test_rc(skip, active, npend, occn);
    rp_prefix_test_sub(n, noe, ngw);
}
static int same_state(const struct rp_state *a, const struct rp_state *b) {
    return !memcmp(a->skey, b->skey, sizeof a->skey) && !memcmp(a->tex, b->tex, sizeof a->tex) && !memcmp(a->ubo, b->ubo, sizeof a->ubo) &&
           !memcmp(a->ssbo, b->ssbo, sizeof a->ssbo) && !memcmp(a->blend, b->blend, sizeof a->blend) && !memcmp(a->vp, b->vp, sizeof a->vp) &&
           a->ds.dt == b->ds.dt && a->ds.dw == b->ds.dw && a->color.blend_en == b->color.blend_en;
}

int main(void) {
    g_rcond = 1;   // 条件渲染开：rc_note 路径才走到，变异才看得见
    tex_t rt = mk_tex(77001, 0, NVN_FORMAT_RGBA8, 64, 64, 1, 0);
    nvn_be_tex_init(&rt);

    // A：串行全量
    stream a = {0};
    build(&a, &rt);
    nvn_be_sub_begin();
    nvn_be_exec(a.b);
    struct rp_state sa;
    int ask, aact, an, anoe, angw;
    uint32_t anp, aocc;
    snap(&sa, &ask, &aact, &anp, &aocc, &an, &anoe, &angw);
    uint64_t afence = 0;
    rp_prefix_test_sync(&afence);
    nvn_be_sub_commit();
    const uint64_t w0 = un_cnt("wait_sync_unpublished");

    // B：前缀走 + skip_defer 回放（并行录制者契约）
    rp_state_reset();
    stream b = {0};
    build(&b, &rt);
    rp_prefix_test_bind_sync(&g_sy);
    static struct rp_rec w;   // 并行录制者用自己那份录制上下文（skip_defer 只许 worker 设，缺省实例上设会终止）
    rp_rec_init(&w);
    rp_rec_install(&w);
    nvn_be_sub_begin();
    rp_prefix_walk(b.b);
    rp_exec_set_skip_defer(1);
    nvn_be_exec(b.b);
    rp_exec_set_skip_defer(0);
    struct rp_state sb;
    int bskip, bact, bn, bnoe, bngw;
    uint32_t bnp, bocc;
    snap(&sb, &bskip, &bact, &bnp, &bocc, &bn, &bnoe, &bngw);
    uint64_t bfence = nvn_be_sub_commit();
    rp_rec_install(NULL);
    uint64_t bpub = 0;
    rp_prefix_test_sync(&bpub);

    CHECK(same_state(&sa, &sb));
    if (!same_state(&sa, &sb)) printf("RED P1-state：前缀走+skip_defer 的绑定/状态槽与串行不一致\n");
    CHECK(ask == bskip && aact == bact && anp == bnp && aocc == bocc);
    if (ask != bskip || aact != bact || anp != bnp || aocc != bocc) printf("RED P2-rc：条件渲染账不一致（串行 skip%d active%d npend%u occ%u vs 前缀 skip%d active%d npend%u occ%u）\n", ask, aact, anp, aocc, bskip, bact, bnp, bocc);
    CHECK(an == bn && anoe == bnoe && angw == bngw);
    if (an != bn || anoe != bnoe || angw != bngw) printf("RED P3-sub：回写账不一致（串行 n%d noe%d ngw%d vs 前缀 n%d noe%d ngw%d）\n", an, anoe, angw, bn, bnoe, bngw);
    CHECK(un_cnt("wait_sync_unpublished") == w0);
    if (un_cnt("wait_sync_unpublished") != w0) printf("RED P4-wait：skip_defer 回放见到未发布栅栏\n");
    CHECK(bpub == bfence);
    if (bpub != bfence) printf("RED P5-fence：前缀走发布的段栅栏值 %llu ≠ 本提交栅栏 %llu\n", (unsigned long long)bpub, (unsigned long long)bfence);
    printf("t_rp_prefix：%d 项检查，%d 项红\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
