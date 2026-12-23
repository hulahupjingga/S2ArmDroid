// SPDX-License-Identifier: Apache-2.0
#include <stdatomic.h>
#include <string.h>

// 名额只跨驱动调用。查表、等待同配方建者、发布与回收均在闸外，等待者不挡建者。
// g_gate_mu 不与会话锁、在途表锁、GPL 表锁嵌套；会话关闭等 pipe_calls_active 归零后才能重开。
static pthread_mutex_t g_gate_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_gate_cv = PTHREAD_COND_INITIALIZER;
static int g_gate_closing, g_fg_active, g_bg_active, g_bg_waiting, g_bg_limit = 3;
static int g_gate_sampling;
static _Atomic uint64_t g_draw_last_end;   // 规范预热让路尾窗，只看本局

enum pipe_priority { PIPE_CANCELLED, PIPE_WARM, PIPE_DEMAND, PIPE_FG };
static inline enum pipe_priority pipe_priority_for(int warm, int demand) {
    return warm ? PIPE_WARM : demand ? PIPE_DEMAND : PIPE_FG;
}

// 节点由等待线程持有，只在等待期间挂入链表。配方用在途表的相等判据，GPL 子库用段号和完整键。
// 队列里只含尚未准入的建者；等待结果的线程只传递优先级，不占名额。
struct pipe_gate_job {
    enum pipe_priority priority;
    const void *recipe;
    const uint8_t *key;
    unsigned part;
    struct pipe_gate_job *next;
};
static struct pipe_gate_job *g_gate_queue, *g_gate_joins;
static void pipe_gate_remove(struct pipe_gate_job **list, struct pipe_gate_job *job) {
    while (*list && *list != job) list = &(*list)->next;
    if (*list) *list = job->next;
}
static void pipe_gate_join(struct pipe_gate_job *job, int begin) {
    pthread_mutex_lock(&g_gate_mu);
    if (begin && !g_gate_closing) {
        job->next = g_gate_joins;
        g_gate_joins = job;
    } else if (!begin) {
        pipe_gate_remove(&g_gate_joins, job);
    }
    if (g_bg_waiting) pthread_cond_broadcast(&g_gate_cv);
    pthread_mutex_unlock(&g_gate_mu);
}
// 仅覆盖 nvk_pp_wait 一次有界等待；包括出队后尚未到闸的时间，超时或失败也要撤销。
static inline void pipe_gate_waiting_for(const void *recipe) {
    static _Thread_local struct pipe_gate_job wait;
    if (recipe) wait = (struct pipe_gate_job){.priority = PIPE_FG, .recipe = recipe};
    pipe_gate_join(&wait, recipe != NULL);
}
static enum pipe_priority pipe_recipe_priority(const struct pipe_gate_job *job) {
    enum pipe_priority p = job->priority;
    if (job->recipe && p != PIPE_FG)
        for (const struct pipe_gate_job *w = g_gate_joins; w; w = w->next)
            if (!w->key && w->priority > p && pi_eq(w->recipe, job->recipe)) p = w->priority;
    return p;
}
static enum pipe_priority pipe_gate_priority(const struct pipe_gate_job *job) {
    enum pipe_priority p = pipe_recipe_priority(job);
    // A 等配方 B，B 又在等预热的 GPL 子库 C：A 的优先级也传到 C。
    if (job->key && p != PIPE_FG)
        for (const struct pipe_gate_job *w = g_gate_joins; w; w = w->next) {
            if (!w->key || w->part != job->part || memcmp(w->key, job->key, 32)) continue;
            enum pipe_priority inherited = pipe_recipe_priority(w);
            if (inherited > p) p = inherited;
        }
    return p;
}
static int pipe_gate_blocked(enum pipe_priority p) {
    if (p == PIPE_FG) return 0;
    if (g_bg_active >= g_bg_limit) return 1;
    if (p == PIPE_DEMAND) return 0;
    if (g_fg_active) return 1;
    // 广播后的抢锁顺序不保证优先级，预热还须让给未醒的急活（含刚被提档的建者）。
    for (struct pipe_gate_job *q = g_gate_queue; q; q = q->next)
        if (pipe_gate_priority(q) > PIPE_WARM) return 1;
    return 0;
}

static inline void pipe_compile_gate_open(int override_limit) {
    pthread_mutex_lock(&g_gate_mu);
    g_gate_closing = 0;
    atomic_store_explicit(&g_draw_last_end, 0, memory_order_relaxed);
    g_bg_limit = override_limit > 0 ? override_limit : 3;
    g_gate_sampling = override_limit <= 0;
    pthread_mutex_unlock(&g_gate_mu);
}
static inline void pipe_compile_gate_close(void) {
    pthread_mutex_lock(&g_gate_mu);
    g_gate_closing = 1;
    // 待定表的有界等待在 pipe_calls_active 之外，跨局迟到的撤销只摘自身。
    g_gate_joins = NULL;
    g_gate_sampling = 0;
    pthread_cond_broadcast(&g_gate_cv);
    pthread_mutex_unlock(&g_gate_mu);
}
static inline int pipe_gate_stopped(void) {
    pthread_mutex_lock(&g_gate_mu);
    int stopped = g_gate_closing;
    pthread_mutex_unlock(&g_gate_mu);
    return stopped;
}
static enum pipe_priority pipe_compile_gate_enter(struct pipe_gate_job job) {
    pthread_mutex_lock(&g_gate_mu);
    g_gate_sampling = 0;   // 真编译到达，丢弃可能混入其他负载的探针样本
    enum pipe_priority p = pipe_gate_priority(&job);
    if (!g_gate_closing && pipe_gate_blocked(p)) {
        job.next = g_gate_queue;
        g_gate_queue = &job;
        g_bg_waiting++;
        do {
            pthread_cond_wait(&g_gate_cv, &g_gate_mu);
            p = pipe_gate_priority(&job);
        } while (!g_gate_closing && pipe_gate_blocked(p));
        g_bg_waiting--;
        pipe_gate_remove(&g_gate_queue, &job);
    }
    if (g_gate_closing) p = PIPE_CANCELLED;
    else if (p == PIPE_FG) g_fg_active++;
    else g_bg_active++;
    pthread_mutex_unlock(&g_gate_mu);
    return p;   // 用实际获准的档位归还；等待者可能已超时离开
}
static void pipe_compile_gate_leave(enum pipe_priority permit) {
    pthread_mutex_lock(&g_gate_mu);
    if (permit == PIPE_FG) g_fg_active--;
    else g_bg_active--;
    if (g_bg_waiting) pthread_cond_broadcast(&g_gate_cv);
    pthread_mutex_unlock(&g_gate_mu);
}
static inline int pipe_gate_pick(int cores, double tp_ratio, double cpu_inf) {
    if (cores < 4 || !(tp_ratio >= 1.25 && cpu_inf > 0 && cpu_inf <= 1.85)) return 3;
    return cores < 7 ? cores - 2 : 5;
}
