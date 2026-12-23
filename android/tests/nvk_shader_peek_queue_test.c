// SPDX-License-Identifier: Apache-2.0
// 与 shader_input_sig_test 一样直接编入生产实现。先填满两条队列，再由一个真实取库线程逐项出队。
#include "../native/gfx_plat/nvk_shader.c"
#include <assert.h>

#define CAP 1024   // 宏而非匿名枚举：与 nvk_shader.c 的匿名枚举比较，gcc -Wenum-compare 会报错（门禁 Linux）
static _Atomic int callbacks;
static void cancelled(void *ctx, const struct rp_prog *p) {
    assert(!p);
    ++*(int *)ctx;
}
static struct work_snap *alpha_snap(void) {
    struct work_snap *s = calloc(1, sizeof *s);
    assert(s);
    s->epoch = g_progs_epoch;
    s->exact_alpha.compare = "Less";
    s->exact_alpha.identity[0] = 1;
    return s;
}
static void queue_done(void *ctx, const struct rp_prog *p) {
    const int i = atomic_load(&callbacks);
    assert(!p && (uintptr_t)ctx == (uintptr_t)i);   // 通知优先，各自 FIFO
    assert(rp_shader_peek_fetch_busy() == (i < 2 * CAP - 1));   // 最后一笔正在执行，已经不算排队
    atomic_fetch_add(&callbacks, 1);
}

int shader_peek_queue_test(void) {
    assert(PEEK_FETCH_Q == CAP && PEEK_NOTIFY_Q == CAP && PEEK_SUB_MAX == 128);
    assert(sizeof g_pf_queued / sizeof g_pf_queued[0] == CAP);
    assert(sizeof g_pf_used / sizeof g_pf_used[0] == CAP / 64);
    assert(!rp_shader_peek_fetch_busy());
    uint8_t id[32] = {0};
    int cancelled_count = 0;
    assert(!peek_sub_add_locked(id, g_progs_epoch, cancelled, &cancelled_count, alpha_snap()));
    nvk_shader_stop();
    rp_shader_reset();
    assert(cancelled_count == 1 && !nvk_shader_open());
    const uint64_t old = g_progs_epoch + 1;   // 模拟已失效的作业，不访问编译器
    struct peek_sub detached[128];
    for (int i = 0; i < 128; i++) assert(!peek_sub_add_locked(id, old, queue_done, NULL, NULL));
    assert(peek_sub_add_locked(id, old, queue_done, NULL, NULL) < 0);
    assert(peek_subs_detach_locked(id, detached, 128) == 128);

    g_pf_started = 1;   // 暂缓自动起线程，容量与出队顺序不受调度影响
    g_pf_head = g_pf_nhead = CAP - 6;   // 两条环都跨尾
    for (uintptr_t i = 0; i < CAP; i++)
        assert(!pf_notify_push(id, old, 0, queue_done, (void *)i));
    assert(pf_notify_push(id, old, 0, queue_done, NULL) < 0);
    assert(rp_shader_peek_fetch_busy());   // 只有通知
    for (int i = 0; i < CAP; i++) {
        struct work_snap *snap = calloc(1, sizeof *snap);
        assert(snap);
        memcpy(snap->identity + 28, &i, sizeof i);
        int slot = pf_queued_add_locked(snap->identity, old);
        assert(slot >= 0 && pf_queued_find_locked(snap->identity, old) == slot);
        assert(pf_queued_find_locked(snap->identity, old + 1) < 0);
        struct peek_fetch_job job = {.snap = snap, .epoch = old, .qslot = slot,
                                     .done = queue_done, .ctx = (void *)(uintptr_t)(CAP + i)};
        assert(!pf_push(job, &g_pf_full));
    }
    pf_queued_drop_locked(CAP - 1, id, old);   // 身份不符
    const int last = CAP - 1;
    memcpy(id + 28, &last, sizeof last);
    pf_queued_drop_locked(last, id, old + 1);   // 旧回调不能撤掉同槽新会话的身份
    assert(pf_queued_find_locked(id, old) == last);
    assert(pf_queued_add_locked(id, old) < 0);
    assert(pf_push((struct peek_fetch_job){0}, &g_pf_full) < 0 && atomic_load(&g_pf_full) == 1);
    // 出队时别人已认领：把原作业的快照交给订阅槽。撤销时精确身份无处入队，只回调一次。
    struct work_snap *s = alpha_snap();
    uint8_t canonical[32] = {0};
    int transferred = 0;
    assert(inflight_claim_locked(canonical, 1) == 1);
    assert(!peek_fetch_one(&s, g_progs_epoch, -1, cancelled, &cancelled_count, &transferred));
    assert(transferred && !s);
    inflight_abort(canonical);
    assert(cancelled_count == 2 && atomic_load(&g_pf_full) == 2);
    pthread_t t;
    assert(!pthread_create(&t, NULL, peek_fetch_main, NULL));
    pthread_detach(t);
    while (atomic_load(&callbacks) < 2 * CAP) usleep(1000);
    assert(!rp_shader_peek_fetch_busy());
    for (int w = 0; w < CAP / 64; w++) assert(!g_pf_used[w]);
    puts("peek queue: 1024 notifications + 1024 fetches, 128 subscriptions, busy -> idle OK");
    return 0;
}
