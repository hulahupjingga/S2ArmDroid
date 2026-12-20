// SPDX-License-Identifier: Apache-2.0
// 与 shader_input_sig_test 一样直接编入生产实现。先填满两条队列，再由一个真实取库线程逐项出队。
#include "../native/gfx_plat/nvk_shader.c"
#include <assert.h>

#define CAP 1024   // 宏而非匿名枚举：与 nvk_shader.c 的匿名枚举比较，gcc -Wenum-compare 会报错（门禁 Linux）
static _Atomic int callbacks;
static _Thread_local int demand_worker;
void nvk_pipe_demand_worker_enter(void) { demand_worker++; }
static void queue_done(void *ctx, const struct rp_prog *p) {
    assert(demand_worker == 1);
    const int i = atomic_load(&callbacks);
    assert(!p && (uintptr_t)ctx == (uintptr_t)i);   // 通知优先，各自 FIFO
    assert(rp_shader_peek_fetch_busy() == (i < 2 * CAP - 1));   // 最后一笔正在执行，已经不算排队
    atomic_fetch_add(&callbacks, 1);
}

// 两组身份仅末字节不同。回调里重入同一身份，验证旧批次不会误摘新订阅。
enum { WRITERS = 8 };
static const uint8_t ids[2][32] = {{0}, {[31] = 1}};
static _Atomic int seen[CAP + 1];
static void cancelled(void *ctx, const struct rp_prog *p) {
    const uintptr_t i = (uintptr_t)ctx;
    assert(!p && i <= CAP && atomic_fetch_add(&seen[i], 1) == 0);
    if (i == 0) {
        pthread_mutex_lock(&g_progs_mu);
        assert(!peek_sub_add_locked(ids[0], g_progs_epoch, cancelled, (void *)(uintptr_t)CAP));
        pthread_mutex_unlock(&g_progs_mu);
    }
}
static void *subscribe(void *arg) {
    for (uintptr_t i = (uintptr_t)arg; i < CAP; i += WRITERS) {
        pthread_mutex_lock(&g_progs_mu);
        assert(!peek_sub_add_locked(ids[i & 1], g_progs_epoch, cancelled, (void *)i));
        pthread_mutex_unlock(&g_progs_mu);
    }
    return NULL;
}
static void subscriptions(void) {
    pthread_t t[WRITERS];
    for (uintptr_t i = 0; i < WRITERS; i++) assert(!pthread_create(&t[i], NULL, subscribe, (void *)i));
    for (int i = 0; i < WRITERS; i++) assert(!pthread_join(t[i], NULL));
    struct peek_batch batch;
    pthread_mutex_lock(&g_progs_mu);
    for (int w = 0; w < CAP / 64; w++) assert(g_sub_used[w] == UINT64_MAX);
    assert(peek_sub_add_locked(ids[0], g_progs_epoch, cancelled, NULL) < 0);
    const int n = peek_subs_detach_locked(ids[0], &batch);
    assert(n == 64);
    pthread_mutex_unlock(&g_progs_mu);
    peek_subs_dispatch(&batch, n, 0, g_progs_epoch);
    for (int i = 0; i < CAP; i++) assert(atomic_load(&seen[i]) == !(i & 1));
    assert(!atomic_load(&seen[CAP]));
    // 换代必须恰好撤销另一组 512 笔和回调内新增的 1 笔，且在锁外回调。
    rp_shader_reset();
    for (int i = 0; i <= CAP; i++) assert(atomic_load(&seen[i]) == 1);
    for (int w = 0; w < CAP / 64; w++) assert(!g_sub_used[w] && !g_sub_reserved[w]);
}

int shader_peek_queue_test(void) {
    assert(PEEK_FETCH_Q == CAP && PEEK_NOTIFY_Q == CAP && PEEK_SUB_MAX == CAP);
    assert(sizeof g_pf_queued / sizeof g_pf_queued[0] == CAP);
    assert(sizeof g_pf_used / sizeof g_pf_used[0] == CAP / 64);
    assert(!rp_shader_peek_fetch_busy());
    subscriptions();
    uint8_t id[32] = {0};
    const uint64_t old = g_progs_epoch + 1;   // 模拟已失效的作业，不访问编译器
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
    pthread_t t;
    assert(!pthread_create(&t, NULL, peek_fetch_main, NULL));
    pthread_detach(t);
    while (atomic_load(&callbacks) < 2 * CAP) usleep(1000);
    assert(!rp_shader_peek_fetch_busy());
    for (int w = 0; w < CAP / 64; w++) assert(!g_pf_used[w]);
    puts("peek queue: 1024 notifications + 1024 fetches, 1024 subscriptions + reentry/reset, busy -> idle OK");
    return 0;
}
