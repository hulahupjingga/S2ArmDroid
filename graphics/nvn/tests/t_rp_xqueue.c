// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// 复用回放替身，刻意把提交和完成分开。事件值不能提前写回，已排队的信号却必须能唤醒队列。
#define nvn_gpu_fence_wait fixture_fence_wait
#define nvn_gpu_cmd_commit fixture_commit
#define nvn_plat_flag fixture_flag
#define main replay_other_tests_main
#include "t_nvn_replay.c"
#undef main
#undef nvn_plat_flag
#undef nvn_gpu_cmd_commit
#undef nvn_gpu_fence_wait
static int g_xq_chunks;
int nvn_plat_flag(const char *name, int dflt) {
    if (!strcmp(name, "nvk_par_chunks")) return g_xq_chunks;
    return fixture_flag(name, dflt);
}
#include "rp_rec.h"

// HLE 入口直接取自 hle_nvn.c（nvn_replay.mk），不接异步提交线程或 GL 队列。
static pthread_mutex_t submit_mu = PTHREAD_MUTEX_INITIALIZER;
static void xq_lock(void) { pthread_mutex_lock(&submit_mu); }
static void xq_unlock(void) { pthread_mutex_unlock(&submit_mu); }
static void aq_sync_drain_if_deferred(const void *s) { (void)s; }
static void nvn_sync_dropped_note(void) {}
static void sync_ext_queue_wait(const sync_t *s) { (void)s; }
static int sync_ext_wait(const sync_t *s, uint64_t ns, int *ext) { (void)s; (void)ns; return *ext = 0; }
static uint64_t g_nvn_qws_n, g_nvn_qws_unfenced;
static _Atomic uint64_t g_syncwait_blocks;
#define LOG(...) ((void)0)
#define NVN(name, ret, ...) static ret h_##name(__VA_ARGS__)
#include "rp_xqueue_hle.inc"
#undef NVN
#undef LOG

static NVNqueue qa, qb, qc;
static void event(stream *s, volatile uint32_t *p, uint32_t mode, uint32_t v) {
    uint8_t *a = put(s, OP_SIGNAL_EVENT, 16);
    memcpy(a, &p, 8);
    memcpy(a + 8, &mode, 4);
    memcpy(a + 12, &v, 4);
}
static void submit(void *q, stream *s) {
    uint64_t h = (uintptr_t)s->b;
    nvn_be_submit(q, &h, 1);
}
static void t_order(void) {
    volatile uint32_t gate = 0, tail = 0;
    stream a = {0}, b = {0}, c = {0};
    event(&a, &gate, NVN_EV_WAIT, 7);
    event(&a, &tail, 1, 1);
    end(&a);
    event(&b, &gate, 0, 7);
    end(&b);
    event(&c, &gate, NVN_EV_WAIT, 7);
    event(&c, &tail, 1, 2);
    end(&c);
    nvn_be_event_gpu_recorded(&gate);
    submit(&qa, &a);
    CHECK(nvn_be_xq_any());
    CHECK(rp_S.patch_size == 3);   // 本局第一笔就停靠，外层仍应保留 NVN 初值。
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(tail == 0);
    int before = g_main_commits;
    submit(&qb, &b);
    CHECK(!nvn_be_xq_any() && g_main_commits == before + 2);
    submit(&qc, &c);
    CHECK(!nvn_be_xq_any() && gate == 0 && tail == 0);
    fake_complete_first(1);
    CHECK(gate == 7 && tail == 0);
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(tail == 3);
}

void rp_prefix_test_rc(int *skip, int *active, uint32_t *npend, uint32_t *occ_n);
static void branch_to(stream *s, uint32_t op, stream *dst) {
    uint64_t h = (uintptr_t)dst->b;
    memcpy(put(s, op, 8), &h, 8);
}
// 在恢复段交给后端时观察 A。返回调用方后，应当看到 B 的状态。
static int watch_resume, saw_resume;
nvn_gpu_rc nvn_gpu_cmd_commit(nvn_gpu_cmd c, uint64_t signal, nvn_gpu_done_fn done, void *u, nvn_gpu_err *err) {
    if (watch_resume && !c->is_pre && ++saw_resume == 2) {
        int skip, active; uint32_t np, occ;
        rp_prefix_test_rc(&skip, &active, &np, &occ);
        CHECK(skip && active && np == 1 && rp_occl_active());
        CHECK(rp_S.alpha_ref == 0.25f && rp_R.sc.w == 16 && rp_S.rast_discard);
        CHECK(rp_pass_slot_tex(0) && rp_pass_slot_tex(0)->serial == g_qrt.serial);
    }
    return fixture_commit(c, signal, done, u, err);
}
static void check_graphics(void) {
    int skip, active; uint32_t np, occ;
    rp_prefix_test_rc(&skip, &active, &np, &occ);
    CHECK(!skip && !active && !np && !rp_occl_active());
    CHECK(rp_S.alpha_ref == 0.75f && rp_R.sc.w == 32 && !rp_S.rast_discard);
    CHECK(rp_pass_slot_tex(0) && rp_pass_slot_tex(0)->serial == 202);
}
static void t_nested(void) {
    pass_fresh();
    g_rcond = 1; g_tick = 123;
    stream a = {0}, call = {0}, inner = {0}, jump = {0}, last = {0}, b = {0};
    uint64_t ts[4] = {0};
    volatile uint32_t gate = UINT32_MAX - 1, mark = 0;
    tex_t other = mk_tex(202, 0, NVN_FORMAT_RGBA8, 64, 36, 1, 0);
    put_set_rt(&b, &other, NULL);
    ((p_scissor *)put(&b, OP_SCISSOR, sizeof(p_scissor)))->w = 32;
    ((p_alpha_ref *)put(&b, OP_ALPHA_REF, sizeof(p_alpha_ref)))->ref = 0.75f;
    end(&b);
    submit(&qb, &b);
    fake_complete(NVN_GPU_DONE_OK);
    check_graphics();
    q_env(&a);
    p_scissor *sc = put(&a, OP_SCISSOR, sizeof *sc); sc->w = sc->h = 16;
    ((p_alpha_ref *)put(&a, OP_ALPHA_REF, sizeof(p_alpha_ref)))->ref = 0.25f;
    q_draw(&a);
    q_counter(&a, OP_REPORT_COUNTER, NVN_COUNTER_TYPE_TIMESTAMP, ts);
    ((p_render_cond *)put(&a, OP_RENDER_COND, sizeof(p_render_cond)))->mode = 3;
    ((p_rast_discard *)put(&a, OP_RAST_DISCARD, sizeof(p_rast_discard)))->on = 1;
    q_counter(&a, OP_RESET_COUNTER, NVN_COUNTER_TYPE_SAMPLES_PASSED, NULL);
    branch_to(&a, OP_CALL, &call);
    branch_to(&call, OP_CALL, &inner);
    branch_to(&inner, OP_JUMP, &jump);
    event(&jump, &gate, NVN_EV_WAIT | 1, 0);
    q_draw(&jump);   // 仍在条件渲染禁用区内
    event(&jump, &mark, 0, 10); end(&jump);
    event(&call, &mark, NVN_EV_WAIT, 10); event(&call, &mark, 1, 2); end(&call);
    event(&a, &mark, NVN_EV_WAIT, 12); event(&a, &mark, 1, 4); end(&a);
    event(&last, &mark, NVN_EV_WAIT, 16); event(&last, &mark, 1, 8); end(&last);
    uint64_t h[] = {(uintptr_t)a.b, (uintptr_t)last.b};
    int draws = g_gdraws;
    nvn_be_submit(&qa, h, 2);
    CHECK(nvn_be_xq_any() && g_gdraws == draws + 1);
    CHECK(!rp_pass_is_open() && !rp_tex_clear_active && !g_fake_cmd.live && !rp_rec_cur->ret_n);
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(mark == 0 && ts[1] == 123);
    h[1] = 0;   // 句柄数组只借到 submit 返回
    check_graphics();
    b.n = 0;
    event(&b, &gate, 1, 3); end(&b);
    watch_resume = 1;
    submit(&qb, &b);
    watch_resume = 0;
    CHECK(!nvn_be_xq_any() && gate == UINT32_MAX - 1 && mark == 0);
    CHECK(saw_resume == 2 && g_gdraws == draws + 1);
    check_graphics();
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(mark == 24 && gate == 1);
    g_rcond = 0;
    pass_fresh();
}

static void cpu_signal(volatile uint32_t *val, uint32_t v) {
    __atomic_store_n(val, v, __ATOMIC_SEQ_CST);
    nvn_be_event_written(val);
    if (nvn_be_xq_any()) nvn_be_xq_resume_ready();
}
// A1 已经恢复并排空，A2 才提交。此时调用方仍保留自己的状态，A2 只发绘制。
enum tail_action { TAIL_NEXT, TAIL_FINALIZE, TAIL_SHUTDOWN };
static void t_tail(int queue_wait, enum tail_action reuse) {
    pass_fresh();
    stream a = {0}, owner = {0}, next = {0};
    volatile uint32_t gate = 0;
    sync_t s = {0};
    if (queue_wait) {
        sync_reg(&s);
        event(&owner, &gate, NVN_EV_WAIT, 1); end(&owner);
        submit(&qb, &owner);
        CHECK(nvn_be_xq_fence(&qb, &s) && h_nvnQueueWaitSync(&qa, (NVNsync *)&s));
    } else event(&a, &gate, NVN_EV_WAIT, 1);
    tex_t target = mk_tex(301, 0, NVN_FORMAT_RGBA8, 64, 36, 1, 0);
    q_env(&a); put_set_rt(&a, &target, NULL);
    p_scissor *sc = put(&a, OP_SCISSOR, sizeof *sc); sc->w = 48; sc->h = 36;
    ((p_alpha_ref *)put(&a, OP_ALPHA_REF, sizeof(p_alpha_ref)))->ref = 0.625f;
    q_draw(&a); end(&a);
    int draws = g_gdraws, reds = g_red_lines;
    submit(&qa, &a);
    CHECK(nvn_be_xq_any() && g_gdraws == draws);
    cpu_signal(&gate, 1);
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(!nvn_be_xq_any() && !rp_pass_slot_tex(0) && g_gdraws == draws + 1);
    if (queue_wait && reuse == TAIL_NEXT) {
        // A2 还没来，A 又单独等了一道栅栏。该等待本身不应消费掉 A1 的状态。
        cpu_signal(&gate, 0);
        submit(&qb, &owner);
        CHECK(nvn_be_xq_fence(&qb, &s) && h_nvnQueueWaitSync(&qa, (NVNsync *)&s));
        cpu_signal(&gate, 1);
        fake_complete(NVN_GPU_DONE_OK);
        CHECK(!nvn_be_xq_any() && !rp_pass_slot_tex(0));
    }
    if (queue_wait) sync_unreg(&s);
    if (reuse == TAIL_FINALIZE) h_nvnQueueFinalize(&qa);
    else if (reuse == TAIL_SHUTDOWN) CHECK(!nvn_be_shutdown_session());
    else q_draw(&next);
    end(&next);
    submit(&qa, &next);
    fake_complete(NVN_GPU_DONE_OK);
    const tex_t *rt = rp_pass_slot_tex(0);
    printf("A2 %s reuse=%d alpha=%.3f scissor=%d RT=%llu draws=%d reds=%d %s\n",
           queue_wait ? "QueueWaitSync" : "event", reuse, rp_S.alpha_ref, rp_R.sc.w,
           (unsigned long long)(rt ? rt->serial : 0), g_gdraws - draws, g_red_lines - reds,
           g_red_lines == reds ? "" : g_last_red);
    if (reuse != TAIL_NEXT) CHECK(!rt && rp_S.alpha_ref == 0 && rp_R.sc.w == 0);
    else {
        CHECK(rp_S.alpha_ref == 0.625f && rp_R.sc.w == 48 && rt && rt->serial == 301);
        CHECK(g_gdraws == draws + 2);
    }
    CHECK(g_red_lines == reds);
    pass_fresh();
}

struct owed_waiter {
    sync_t *s;
    _Atomic int started;
    int owed, ret, published;
    uint64_t f;
};
static void *wait_owed(void *arg) {
    struct owed_waiter *w = arg;
    w->owed = nvn_be_xq_owed(w->s, NULL);
    atomic_store(&w->started, 1);
    w->ret = nvn_be_xq_owed_wait(w->s, 2000000000ull);
    w->published = sync_published(w->s, &w->f);
    return NULL;
}
static void start_waiter(struct owed_waiter *w, pthread_t *thread) {
    CHECK(!pthread_create(thread, NULL, wait_owed, w));
    while (!atomic_load(&w->started)) sched_yield();
}
static void t_owed(void) {
    stream a = {0}, a2 = {0}, c = {0};
    volatile uint32_t gate = 0, mark = 0;
    event(&a, &gate, NVN_EV_WAIT, 1); event(&a, &mark, 0, 1); end(&a);
    event(&a2, &gate, NVN_EV_WAIT, 2); event(&a2, &mark, 1, 4); end(&a2);
    event(&c, &mark, 1, 2); end(&c);
    sync_t s = {0}, later = {0}, gone = {0};
    sync_reg(&s); sync_reg(&later); sync_reg(&gone);
    sync_publish(&s, 42);
    nvn_be_event_written(&gate);
    submit(&qa, &a);
    CHECK(nvn_be_xq_fence(&qa, &s) && !sync_published(&s, NULL));
    void *owner = NULL;
    CHECK(nvn_be_xq_owed(&s, &owner) && owner == &qa);
    CHECK(!nvn_be_xq_owed_wait(&s, 0) && !nvn_be_xq_owed_wait(&s, 1000000));
    submit(&qa, &a2);   // C 在 A2 提交之后才等 A1；等当前队尾会多等一道闸。
    int accepted = h_nvnQueueWaitSync(&qc, (NVNsync *)&s);
    printf("QueueWaitSync owed=%d\n", accepted);
    CHECK(accepted && !g_nvn_qws_unfenced);
    int before = g_main_commits;
    submit(&qc, &c);
    CHECK(g_main_commits == before);
    CHECK(nvn_be_xq_fence(&qa, &later));
    CHECK(nvn_be_xq_fence(&qa, &gone));
    pthread_t thread;
    struct owed_waiter forget = {.s = &gone};
    start_waiter(&forget, &thread);
    h_nvnSyncFinalize((NVNsync *)&gone);
    CHECK(!pthread_join(thread, NULL));
    CHECK(forget.owed && forget.ret && !forget.published && !nvn_be_xq_owed(&gone, NULL));
    sync_reg(&gone);
    struct owed_waiter publish = {.s = &s};
    start_waiter(&publish, &thread);
    g_watch_sync = &s;
    cpu_signal(&gate, 1);
    g_watch_sync = NULL;
    CHECK(!pthread_join(thread, NULL));
    CHECK(publish.owed && publish.ret && publish.published && publish.f == g_pend[1].signal);
    CHECK(!g_watch_pub_at_commit && !nvn_be_xq_owed(&s, NULL));
    CHECK(nvn_be_xq_any() && nvn_be_xq_owed(&later, NULL) && !sync_published(&later, NULL));
    fake_complete(NVN_GPU_DONE_OK);
    printf("A1 + C before A2: mark=%u\n", mark);
    CHECK(mark == 3);   // C 只等第一道栅栏，不能被 A 后加的第二笔等待阻塞
    cpu_signal(&gate, 2);
    CHECK(!nvn_be_xq_any() && sync_published(&later, NULL) && !sync_published(&gone, NULL));
    CHECK(!nvn_be_xq_fence(&qa, &gone) && nvn_be_xq_owed_wait(&later, 0));
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(mark == 7);
    sync_unreg(&s); sync_unreg(&gone); sync_unreg(&later);
}

// 轮询只观察，阻塞等真实已交的段时才推进替身 GPU。
nvn_gpu_rc nvn_gpu_fence_wait(uint64_t v, uint64_t ns, nvn_gpu_err *err) {
    if (ns && g_npend && v > g_fdone) fake_complete(NVN_GPU_DONE_OK);
    return fixture_fence_wait(v, ns, err);
}
struct hle_waiter { NVNsync *sync; _Atomic int done; int result; };
static void *wait_hle(void *arg) {
    struct hle_waiter *w = arg;
    w->result = h_nvnSyncWait(w->sync, 100000000);
    atomic_store(&w->done, 1);
    return NULL;
}
static void t_recorded(int queued) {
    volatile uint32_t gate = 0, mark = 0;
    stream a = {0}, second = {0}, call = {0}, jump = {0};
    NVNsync sync = {0}, gone = {0};
    sync_t *s = (sync_t *)&sync;
    sync_reg(s); sync_reg(&gone);
    if (!queued) sync_publish(s, 0);
    event(&a, &gate, NVN_EV_WAIT, 1);
    stream *work = queued ? &second : &a;
    branch_to(work, OP_CALL, &call);
    branch_to(&call, OP_JUMP, &jump);
    event(&jump, &mark, 0, 1);
    put_fence(&jump, s);
    put_fence(&jump, (sync_t *)&gone);
    // 本片的栅栏不能等第二道闸，更不能把整个提交末尾的栅栏提前发布。
    event(&jump, &gate, NVN_EV_WAIT, 2);
    event(&jump, &mark, 1, 2); end(&jump);
    end(&a); end(&second);
    submit(&qa, &a);
    if (queued) submit(&qa, &second);
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(nvn_be_xq_owed(&gone, NULL));
    h_nvnSyncFinalize(&gone);
    sync_reg(&gone);
    sync_t tail = {0}; sync_reg(&tail); CHECK(nvn_be_xq_fence(&qa, &tail));
    void *owner = NULL;
    int poll = h_nvnSyncWait(&sync, 0);
    CHECK(poll == NVN_SYNC_WAIT_RESULT_TIMEOUT_EXPIRED);
    CHECK(nvn_be_xq_owed(s, &owner) && owner == &qa && !sync_published(s, NULL));
    pthread_t thread;
    struct hle_waiter w = {.sync = &sync};
    uint64_t blocks = atomic_load(&g_syncwait_blocks);
    CHECK(!pthread_create(&thread, NULL, wait_hle, &w));
    while (!atomic_load(&w.done) && atomic_load(&g_syncwait_blocks) == blocks) sched_yield();
    int early = atomic_load(&w.done);
    CHECK(!early && mark == 0);
    g_watch_sync = s; g_watch_pub_at_commit = -1;
    cpu_signal(&gate, 1);
    CHECK(!pthread_join(thread, NULL));
    g_watch_sync = NULL;
    printf("OP_FENCE_SYNC %s: poll=%d early=%d result=%d mark=%u\n",
           queued ? "queued fresh" : "parked reused", poll, early, w.result, mark);
    CHECK(w.result == NVN_SYNC_WAIT_RESULT_CONDITION_SATISFIED && mark == 1);
    uint64_t f = 0;
    CHECK(!g_watch_pub_at_commit && !nvn_be_xq_owed(s, NULL) && sync_published(s, &f) && f == nvn_be_last_fence());
    CHECK(nvn_be_xq_owed(&tail, NULL) && !sync_published(&tail, NULL));
    CHECK(!sync_published((sync_t *)&gone, NULL) && !nvn_be_xq_owed(&gone, NULL));
    cpu_signal(&gate, 2);
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(mark == 3 && s->fence == f && tail.fence > f && !nvn_be_xq_any());
    h_nvnSyncFinalize(&sync); h_nvnSyncFinalize(&gone); sync_unreg(&tail);
}
static void t_recorded_point(void) {
    // 同一笔提交两次停靠。C 等第一段中的命令栅栏，不应等 A 的第二个 WAIT。
    volatile uint32_t gate = 0, mark = 0;
    stream a = {0}, c = {0};
    sync_t first = {0}, later = {0};
    sync_reg(&first); sync_reg(&later);
    event(&a, &gate, NVN_EV_WAIT, 1);
    event(&a, &mark, 0, 1); put_fence(&a, &first);
    event(&a, &gate, NVN_EV_WAIT, 2); put_fence(&a, &later); end(&a);
    event(&c, &mark, 1, 2); end(&c);
    submit(&qa, &a);
    CHECK(h_nvnQueueWaitSync(&qc, (NVNsync *)&first));
    submit(&qc, &c);
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(!mark);
    // 别的队列又给 later 围栏。重停时不能夺回它，迟到的回放也不能覆盖它。
    CHECK(!nvn_be_xq_fence(&qb, &later));
    sync_publish(&later, 42);
    cpu_signal(&gate, 1);
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(mark == 3 && nvn_be_xq_any() && !nvn_be_xq_owed(&first, NULL));
    CHECK(!nvn_be_xq_owed(&later, NULL) && later.fence == 42);
    cpu_signal(&gate, 2);
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(!nvn_be_xq_any() && later.fence == 42);
    sync_unreg(&first); sync_unreg(&later);
}

static void cmd_wait(stream *s, const sync_t *sync) {
    memcpy(put(s, OP_WAIT_SYNC, sizeof sync), &sync, sizeof sync);
}
static void t_cmd_wait(int recorded) {
    // 等 A1 的栅栏，A 后面的第二道闸无关。分别覆盖同一提交内的记录和队尾栅栏。
    volatile uint32_t gate = 0, order = 0, rest = 0;
    stream a = {0}, later = {0}, c = {0}, call = {0}, jump = {0}, last = {0};
    sync_t s = {0}, done = {0}; sync_reg(&s); sync_reg(&done);
    event(&a, &gate, NVN_EV_WAIT, 1);
    event(&a, &order, 0, 100);
    if (recorded) put_fence(&a, &s);
    event(recorded ? &a : &later, &gate, NVN_EV_WAIT, 2);
    end(&a); end(&later);
    submit(&qa, &a);
    if (!recorded) {
        CHECK(nvn_be_xq_fence(&qa, &s));
        submit(&qa, &later);
    }
    for (int i = 0; i < 18; i++) put(&c, OP_BARRIER, 4);
    branch_to(&c, OP_CALL, &call);
    branch_to(&call, OP_JUMP, &jump);
    cmd_wait(&jump, &s);
    event(&jump, &order, 1, 1); end(&jump);
    event(&c, &rest, 1, 2); end(&c);
    event(&last, &rest, 1, 4); put_fence(&last, &done); end(&last);
    uint64_t h[] = {(uintptr_t)c.b, (uintptr_t)last.b};
    int reds = g_red_lines;
    nvn_unimpl_reset();
    g_xq_chunks = 2;
    nvn_be_submit(&qc, h, 2);
    g_xq_chunks = 0;
    h[1] = 0;
    CHECK(!rp_split_current_plan() && !rp_rec_cur->ret_n);
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(!order && !rest && nvn_be_xq_owed(&done, NULL) && !sync_published(&done, NULL));
    uint32_t early = order;
    cpu_signal(&gate, 1); fake_complete(NVN_GPU_DONE_OK);
    printf("OP_WAIT_SYNC %s early=%u order=%u rest=%u reds=%d %s\n", recorded ? "recorded" : "tail",
           early, order, rest, g_red_lines - reds, g_red_lines == reds ? "" : g_last_red);
    CHECK(nvn_be_xq_any() && order == 101 && rest == 6);
    CHECK(sync_published(&s, NULL) && sync_published(&done, NULL) && done.fence > s.fence);
    CHECK(g_red_lines == reds && !nvn_unimpl_count("sync", "wait_sync_unpublished"));
    cpu_signal(&gate, 2); fake_complete(NVN_GPU_DONE_OK);
    CHECK(!nvn_be_xq_any() && order == 101 && rest == 6);
    sync_unreg(&s); sync_unreg(&done);
}
static void t_cmd_cycle(int fences_only) {
    // A 等事件，B 等 A 的栅栏。若事件来自 CPU，A 醒后又等 B 的栅栏，形成纯栅栏环。
    volatile uint32_t gate = 0, mark = 0;
    stream a = {0}, b = {0};
    sync_t s = {0}, t = {0}; sync_reg(&s); sync_reg(&t);
    event(&a, &gate, NVN_EV_WAIT, 1);
    if (fences_only) cmd_wait(&a, &t);
    event(&a, &mark, 1, 1); put_fence(&a, &s); end(&a);
    cmd_wait(&b, &s);
    if (!fences_only) event(&b, &gate, 0, 1);
    event(&b, &mark, 1, 2); put_fence(&b, &t); end(&b);
    int reds = g_red_lines;
    nvn_unimpl_reset();
    submit(&qa, &a); submit(&qb, &b);
    if (fences_only) {
        CHECK(nvn_be_xq_owed(&t, NULL) && g_red_lines == reds);
        cpu_signal(&gate, 1);
    }
    fake_complete(NVN_GPU_DONE_OK);
    printf("OP_WAIT_SYNC cycle %s mark=%u reds=%d %s\n", fences_only ? "sync" : "mixed", mark, g_red_lines - reds, g_last_red);
    CHECK(!nvn_be_xq_any() && mark == 3 && sync_published(&s, NULL) && sync_published(&t, NULL));
    CHECK(g_red_lines == reds + 1 && strstr(g_last_red, "cycle") && !nvn_unimpl_count("sync", "wait_sync_unpublished"));
    sync_unreg(&s); sync_unreg(&t);
}

static void t_mixed_cycle(void) {
    // B 等 A 的栅栏，C 等 B 的事件，A 所需的信号最后才排到 C 后面。
    volatile uint32_t x = 0, y = 0;
    stream a = {0}, b = {0}, c = {0}, last = {0};
    sync_t s = {0}; sync_reg(&s);
    event(&a, &x, NVN_EV_WAIT, 1); end(&a);
    event(&b, &y, 0, 1); end(&b);
    event(&c, &y, NVN_EV_WAIT, 1); end(&c);
    event(&last, &x, 0, 1); end(&last);
    int reds = g_red_lines;
    submit(&qa, &a);
    CHECK(nvn_be_xq_fence(&qa, &s) && h_nvnQueueWaitSync(&qb, (NVNsync *)&s));
    submit(&qb, &b); submit(&qc, &c);
    CHECK(g_red_lines == reds && nvn_be_xq_any());
    submit(&qc, &last);
    CHECK(!nvn_be_xq_any() && g_red_lines == reds + 1 && strstr(g_last_red, "cycle"));
    nvn_be_xq_flush(&qc, "test cleanup");
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(x == 1 && y == 1 && sync_published(&s, NULL));
    sync_unreg(&s);
}

static void t_many_signals(void) {
    // A 发 65 个不同事件，但不发 Y。A → B 没有反向依赖，不能因信号表满而判环。
    volatile uint32_t x = 0, y = 0, values[65] = {0};
    stream a = {0}, b = {0};
    sync_t s = {0}; sync_reg(&s);
    event(&a, &x, NVN_EV_WAIT, 1);
    for (int i = 0; i < 65; i++) event(&a, &values[i], 0, 1);
    put_fence(&a, &s); end(&a);
    event(&b, &y, NVN_EV_WAIT, 1); event(&b, &x, 0, 1); end(&b);
    int reds = g_red_lines;
    submit(&qa, &a); submit(&qb, &b);
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(g_red_lines == reds && !x && !values[64] && nvn_be_xq_owed(&s, NULL));
    cpu_signal(&y, 1);
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(x && values[64] && sync_published(&s, NULL) && !nvn_be_xq_any());
    sync_unreg(&s);
}

static void t_cycle3(void) {
    volatile uint32_t x = 0, y = 0, z = 0;
    stream a = {0}, b = {0}, c = {0};
    event(&a, &x, NVN_EV_WAIT, 1); event(&a, &y, 0, 1); end(&a);
    event(&b, &y, NVN_EV_WAIT, 1); event(&b, &z, 0, 1); end(&b);
    event(&c, &z, NVN_EV_WAIT, 1); event(&c, &x, 0, 1); end(&c);
    int reds = g_red_lines;
    submit(&qa, &a); submit(&qb, &b);
    CHECK(g_red_lines == reds && nvn_be_xq_any());
    submit(&qc, &c);
    CHECK(!nvn_be_xq_any() && g_red_lines == reds + 1 && strstr(g_last_red, "cycle"));
    nvn_be_xq_flush(&qc, "test cleanup");
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(x == 1 && y == 1 && z == 1);
}
static void t_finalize(void) {
    stream a = {0};
    volatile uint32_t gate = 0, mark = 0;
    event(&a, &gate, NVN_EV_WAIT, 1); event(&a, &mark, 0, 1); end(&a);
    sync_t s = {0}; sync_reg(&s);
    submit(&qa, &a);
    CHECK(nvn_be_xq_fence(&qa, &s));
    h_nvnQueueFinalize(&qa);
    CHECK(!nvn_be_xq_any() && !nvn_be_xq_owed(&s, NULL) && sync_published(&s, NULL));
    CHECK(strstr(g_last_red, "QueueFinalize"));
    nvn_be_xq_flush(&qa, "test cleanup");
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(mark == 1);
    sync_unreg(&s);
}

static void t_release(void) {
    volatile uint32_t x = 0, y = 0, mark = 0;
    stream a = {0}, b = {0}, nested = {0}, more = {0};
    event(&a, &x, NVN_EV_WAIT, 1);
    branch_to(&a, OP_CALL, &nested); end(&a);
    event(&nested, &y, 0, 1); end(&nested);
    event(&b, &y, NVN_EV_WAIT, 1); end(&b);
    event(&more, &x, 0, 1); end(&more);
    uint64_t h[] = {(uintptr_t)b.b, (uintptr_t)more.b};
    int reds = g_red_lines;
    submit(&qa, &a);
    nvn_be_submit(&qb, h, 2);
    CHECK(!nvn_be_xq_any() && g_red_lines == reds + 1 && strstr(g_last_red, "cycle"));
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(x == 1 && y == 1);
    cpu_signal(&x, 1); cpu_signal(&y, 1);
    stream parked = {0}, empty = {0};
    event(&parked, &x, NVN_EV_WAIT, 8); event(&parked, &mark, 1, 1);
    event(&parked, &y, NVN_EV_WAIT, 8); event(&parked, &mark, 1, 2); end(&parked);
    end(&empty);
    submit(&qa, &parked);
    for (int i = 0; i < 255; i++) { submit(&qb, &empty); fake_complete(NVN_GPU_DONE_OK); }
    CHECK(nvn_be_xq_any() && mark == 0);
    submit(&qb, &empty);
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(nvn_be_xq_any() && mark == 1 && strstr(g_last_red, "256"));
    cpu_signal(&y, 8);
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(!nvn_be_xq_any() && mark == 3);
    cpu_signal(&x, 8); cpu_signal(&x, 1);
    stream twice = {0}, c = {0};
    event(&twice, &x, NVN_EV_WAIT, 9);
    event(&twice, &y, NVN_EV_WAIT, 9); event(&twice, &mark, 0, 10); end(&twice);
    event(&c, &mark, 1, 1); end(&c);
    submit(&qa, &twice);
    sync_t barrier = {0}; sync_reg(&barrier);
    CHECK(nvn_be_xq_fence(&qa, &barrier) && h_nvnQueueWaitSync(&qc, (NVNsync *)&barrier));
    submit(&qc, &c);
    nvn_be_xq_flush(&qc, "QueueFinish");
    CHECK(!nvn_be_xq_any() && strstr(g_last_red, "QueueFinish"));
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(mark == 11);
    sync_unreg(&barrier);
    cpu_signal(&x, 9); cpu_signal(&y, 9);
}

static void t_shutdown(void) {
    stream a = {0}, b = {0};
    volatile uint32_t gate = 0, pending = 0, tail = 0;
    event(&a, &gate, NVN_EV_WAIT, 2); event(&a, &tail, 1, 1); end(&a);
    event(&b, &pending, 1, 1); end(&b);
    submit(&qa, &a);
    submit(&qa, &a);
    sync_t s = {0}; sync_reg(&s);
    CHECK(nvn_be_xq_fence(&qa, &s) && nvn_be_xq_any());
    CHECK(h_nvnQueueWaitSync(&qc, (NVNsync *)&s));
    submit(&qc, &a);
    submit(&qb, &b);
    CHECK(nvn_be_shutdown_session() == 0);
    CHECK(!nvn_be_xq_any() && !nvn_be_xq_owed(&s, NULL) && !sync_published(&s, NULL));
    stream check = {0};
    event(&check, &pending, NVN_EV_WAIT, 1); event(&check, &tail, 1, 8); end(&check);
    submit(&qc, &check);
    CHECK(nvn_be_xq_any());
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(pending == 0 && tail == 0);
    cpu_signal(&gate, 2);
    cpu_signal(&pending, 1);
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(!nvn_be_xq_any() && tail == 8 && !sync_published(&s, NULL));
    sync_unreg(&s);
    nvn_be_shutdown_session();
}

static void t_prefix(void) {
    stream a = {0}, inner = {0};
    volatile uint32_t gate = 0, mark = 0;
    uint64_t report[2] = {0};
    sync_t s = {0}; sync_reg(&s);
    event(&a, &gate, 0, UINT32_MAX);
    branch_to(&a, OP_CALL, &inner);
    event(&inner, &gate, 1, 3);
    event(&inner, &gate, NVN_EV_WAIT, 2); end(&inner);
    event(&a, &mark, 1, 3);
    q_counter(&a, OP_REPORT_COUNTER, NVN_COUNTER_TYPE_TIMESTAMP, report);
    put_fence(&a, &s); end(&a);
    int reds = g_red_lines;
    static struct rp_rec worker;
    rp_rec_init(&worker);
    rp_rec_install(&worker);
    nvn_be_sub_begin();
    rp_prefix_walk(a.b);
    CHECK(!sync_published(&s, NULL) && !worker.ret_n && !worker.skip_defer);
    rp_exec_set_skip_defer(1);
    nvn_be_exec(a.b);
    CHECK(worker.skip_defer && !worker.ret_n);
    rp_exec_set_skip_defer(0);
    uint64_t f = nvn_be_sub_commit(), pub = 0;
    rp_rec_install(NULL);
    CHECK(sync_published(&s, &pub) && pub == f && !report[1]);
    CHECK(g_red_lines == reds && !nvn_be_xq_any() && !gate && !mark);
    g_tick = 234; fake_complete(NVN_GPU_DONE_OK);
    CHECK(gate == 2 && mark == 3 && report[1] == 234);
    sync_unreg(&s);

    // 直接回放没有队列：未满足时只在前缀走报一次红，worker 不得重放事件。
    stream unmet = {0};
    event(&unmet, &gate, NVN_EV_WAIT, 9);
    event(&unmet, &mark, 1, 4); end(&unmet);
    nvn_be_event_gpu_recorded(&gate);
    rp_rec_install(&worker);
    nvn_be_sub_begin();
    rp_prefix_walk(unmet.b);
    rp_exec_set_skip_defer(1);
    nvn_be_exec(unmet.b);
    rp_exec_set_skip_defer(0);
    nvn_be_sub_commit();
    rp_rec_install(NULL);
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(g_red_lines == reds + 1 && strstr(g_last_red, "直接回放") && mark == 7);
    CHECK(!rp_rec_cur->skip_defer && !nvn_be_xq_any());

    // 够切两块的流，嵌套 WAIT 使整条列表保持串行，不能预发等待后的命令。
    stream split = {0}, wait = {0};
    g_xq_chunks = 2;
    for (int i = 0; i < 18; i++) put(&split, OP_BARRIER, 4);
    branch_to(&split, OP_CALL, &wait);
    event(&split, &mark, 1, 8); end(&split);
    end(&wait);
    submit(&qa, &split);
    CHECK(rp_split_current_plan() != NULL);
    fake_complete(NVN_GPU_DONE_OK);
    wait.n = 0; event(&wait, &gate, NVN_EV_WAIT, 3); end(&wait);
    submit(&qa, &split);
    CHECK(!rp_split_current_plan() && nvn_be_xq_any());
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(mark == 15);
    cpu_signal(&gate, 3); fake_complete(NVN_GPU_DONE_OK);
    CHECK(mark == 23 && !nvn_be_xq_any());
    g_xq_chunks = 0;
}
static void t_pending(void) {
    // WRITE 覆盖头一笔加，ADD 并入同段及前段；部分落地之后两笔 ADD 都不能再算。
    volatile uint32_t val = 11, tail = 0;
    stream a = {0}, b = {0}, c = {0}, d = {0};
    event(&a, &val, 1, 10);
    event(&a, &val, 0, UINT32_MAX);
    event(&a, &val, 1, 3); end(&a);
    event(&b, &val, 1, 5); event(&b, &val, NVN_EV_WAIT, 7); end(&b);
    event(&c, &val, NVN_EV_WAIT, 7); event(&c, &tail, 1, 1); end(&c);
    submit(&qa, &a); submit(&qb, &b); submit(&qc, &c);
    CHECK(!nvn_be_xq_any() && val == 11 && tail == 0);
    fake_complete_first(1); submit(&qc, &c);
    CHECK(!nvn_be_xq_any() && val == 2 && tail == 0);
    fake_complete_first(1); submit(&qc, &c);
    CHECK(!nvn_be_xq_any() && val == 7 && tail == 0);
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(tail == 3);

    // EQUAL 不接受更大的值。差恰为 2^31 时 GEQUAL_WRAP 不满足。
    event(&d, &val, NVN_EV_WAIT, 6);
    event(&d, &val, NVN_EV_WAIT | 1, 0x80000006u);
    event(&d, &tail, 1, 4); end(&d);
    submit(&qc, &d);
    CHECK(nvn_be_xq_any());
    sync_t s = {0}; sync_reg(&s);
    CHECK(nvn_be_xq_fence(&qc, &s));
    cpu_signal(&val, 6);
    CHECK(nvn_be_xq_any() && nvn_be_xq_owed(&s, NULL));
    a.n = 0;
    event(&a, &val, 0, 5); end(&a);   // 差 0x7fffffff，满足
    submit(&qa, &a);
    CHECK(!nvn_be_xq_any() && sync_published(&s, NULL));
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(tail == 7 && val == 5);
    sync_unreg(&s);

    // 失败的提交没有写，不能留下一个虚假的预测值。
    b.n = 0; event(&b, &val, 1, 5); end(&b);
    submit(&qb, &b);
    fake_complete(NVN_GPU_DONE_FAILED);
    CHECK(val == 5);
    stream failed = {0};
    event(&failed, &val, NVN_EV_WAIT, 10); end(&failed);
    submit(&qc, &failed);
    CHECK(nvn_be_xq_any());
    cpu_signal(&val, 10);
    CHECK(!nvn_be_xq_any());
    fake_complete(NVN_GPU_DONE_OK);
}

static void t_worker(void) {
    // CPU 线程可接手恢复。在装了 worker 的线程上，整笔 submit 仍是 defer 的唯一所有者。
    static struct rp_rec worker;
    rp_rec_init(&worker);
    rp_rec_install(&worker);
    rp_exec_set_skip_defer(1);
    volatile uint32_t gate = 0, mark = 0;
    stream a = {0};
    event(&a, &gate, NVN_EV_WAIT, 1); event(&a, &mark, 1, 1); end(&a);
    submit(&qa, &a);
    CHECK(nvn_be_xq_any() && worker.skip_defer && !worker.ret_n && !worker.sub);
    cpu_signal(&gate, 1);
    CHECK(worker.skip_defer && !worker.ret_n && !worker.cmd);
    rp_exec_set_skip_defer(0);
    rp_rec_install(NULL);
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(!nvn_be_xq_any() && mark == 1 && !rp_rec_cur->skip_defer);
}
static void t_late(void) {
    // 闭环的信号可以在两条队列都已停靠之后才提交。
    volatile uint32_t x = 0, y = 0;
    stream a = {0}, b = {0}, more = {0};
    event(&a, &x, NVN_EV_WAIT, 1); event(&a, &y, 0, 1); end(&a);
    event(&b, &y, NVN_EV_WAIT, 1); end(&b);
    event(&more, &x, 0, 1); end(&more);
    submit(&qa, &a); submit(&qb, &b);
    CHECK(nvn_be_xq_any());
    int reds = g_red_lines;
    submit(&qb, &more);
    CHECK(!nvn_be_xq_any() && g_red_lines == reds + 1 && strstr(g_last_red, "cycle"));
    fake_complete(NVN_GPU_DONE_OK);
    CHECK(x == 1 && y == 1);
    cpu_signal(&x, 1); cpu_signal(&y, 1);
    fake_complete(NVN_GPU_DONE_OK);

    // 同步对象被另一队列重新围栏，不能在原队列恢复时写回旧欠账。
    cpu_signal(&x, 0);
    sync_t s = {0}; sync_reg(&s);
    submit(&qa, &a);
    CHECK(nvn_be_xq_fence(&qa, &s));
    CHECK(!nvn_be_xq_fence(&qb, &s) && !nvn_be_xq_owed(&s, NULL));
    sync_publish(&s, 123);
    cpu_signal(&x, 1);
    CHECK(s.fence == 123);
    fake_complete(NVN_GPU_DONE_OK);
    sync_unreg(&s);
}
int main(void) {
    rp_perf_refresh();
    t_order();
    t_nested();
    t_tail(0, TAIL_NEXT); t_tail(1, TAIL_NEXT);
    t_tail(1, TAIL_FINALIZE); t_tail(0, TAIL_SHUTDOWN);
    t_owed();
    t_recorded(0); t_recorded(1);
    t_recorded_point();
    t_cmd_wait(0); t_cmd_wait(1);
    t_cmd_cycle(0); t_cmd_cycle(1);
    t_cycle3();
    t_mixed_cycle();
    t_many_signals();
    t_finalize();
    t_release();
    t_shutdown();
    t_prefix();
    t_pending();
    t_worker();
    t_late();
    CHECK(!nvn_be_shutdown_session());
    printf("t_rp_xqueue: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail != 0;
}
