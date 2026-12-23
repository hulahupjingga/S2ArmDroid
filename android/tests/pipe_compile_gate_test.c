// SPDX-License-Identifier: Apache-2.0
// 与后端同一份准入逻辑和在途表。显式挡住建者，等待状态变化，不拿执行时间推断先后。
#include "nvn_pipe_flight.h"
#include <string.h>
static int pi_eq(const void *a, const void *b) { return *(const int *)a == *(const int *)b; }
#include "backend_vulkan_pipe_gate.inc"
static enum pipe_priority enter(enum pipe_priority p) { return pipe_compile_gate_enter((struct pipe_gate_job){.priority = p}); }
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define CHECK(c, msg) do { if (!(c)) { fprintf(stderr, "FAIL %s\n", msg); exit(1); } } while (0)
static void tick(void) { nanosleep(&(struct timespec){.tv_nsec = 1000000}, NULL); }
static int waiting(void) {
    pthread_mutex_lock(&g_gate_mu);
    int n = g_bg_waiting;
    pthread_mutex_unlock(&g_gate_mu);
    return n;
}
struct job { enum pipe_priority priority; _Atomic int in, release, cancelled; };
static void *hold(void *arg) {
    struct job *j = arg;
    enum pipe_priority permit = enter(j->priority);
    if (!permit) { atomic_store(&j->cancelled, 1); return NULL; }
    atomic_store(&j->in, 1);
    while (!atomic_load(&j->release)) tick();
    pipe_compile_gate_leave(permit);
    return NULL;
}
static void expect(struct job *j, int queued, const char *reason) {
    for (int i = 0; i < 2000 && !atomic_load(&j->in) && !atomic_load(&j->cancelled) &&
         (!queued || !waiting()); ++i) tick();
    CHECK(queued ? waiting() && !atomic_load(&j->in) : atomic_load(&j->in), reason);
}
static void finish(pthread_t t, struct job *j) {
    atomic_store(&j->release, 1);
    CHECK(!pthread_join(t, NULL), "join");
}
static void three_classes(void) {
    struct job warm = {.priority = PIPE_WARM}, demand = {.priority = PIPE_DEMAND};
    pthread_t a, b;
    pipe_compile_gate_open(1);
    CHECK(enter(PIPE_FG), "foreground starts");
    CHECK(!pthread_create(&a, NULL, hold, &warm), "queue warm");
    expect(&warm, 1, "foreground blocks new background");
    CHECK(!pthread_create(&b, NULL, hold, &demand), "start demand");
    expect(&demand, 0, "demand runs alongside foreground");
    CHECK(waiting() == 1, "warm still queued");
    pipe_compile_gate_leave(PIPE_FG);
    finish(b, &demand);
    expect(&warm, 0, "warm resumes after demand");
    finish(a, &warm);

    // 预热先排队，同一名额释放时必须先给后到的首遇。
    warm = (struct job){.priority = PIPE_WARM};
    demand = (struct job){.priority = PIPE_DEMAND};
    CHECK(enter(PIPE_WARM), "fill last slot");
    CHECK(!pthread_create(&a, NULL, hold, &warm), "queue warm first");
    expect(&warm, 1, "warm behind cap");
    CHECK(!pthread_create(&b, NULL, hold, &demand), "queue demand second");
    for (int i = 0; i < 2000 && waiting() != 2; i++) tick();
    CHECK(waiting() == 2, "demand obeys shared cap");
    // 在同一锁内模拟刚释放名额、两条线程都未醒的瞬间，避免负对照依赖调度器碰巧先唤醒谁。
    pthread_mutex_lock(&g_gate_mu);
    g_bg_active--;
    CHECK(pipe_gate_blocked(PIPE_WARM) && !pipe_gate_blocked(PIPE_DEMAND), "queued demand owns next slot");
    g_bg_active++;
    pthread_mutex_unlock(&g_gate_mu);
    pipe_compile_gate_leave(PIPE_WARM);
    expect(&demand, 0, "demand wakes before warm");
    CHECK(!atomic_load(&warm.in), "warm cannot steal released slot");
    finish(b, &demand);
    expect(&warm, 0, "warm eventually runs");
    finish(a, &warm);
}
static nvk_pf flight;
static int key = 10, handle;
static void *builder(void *unused) {
    (void)unused;
    CHECK(nvk_pf_enter(&flight, &key, pi_eq, &handle) == 1, "builder owns recipe");
    const int ok = pipe_compile_gate_enter((struct pipe_gate_job){.priority = PIPE_WARM, .recipe = &key});
    if (ok) pipe_compile_gate_leave(ok);
    nvk_pf_publish(&flight, handle, ok ? &key : NULL, ok ? 0 : -1, "stopped");
    return NULL;
}
static void same_recipe(int closing) {
    pthread_t t;
    pipe_compile_gate_open(1);
    CHECK(enter(PIPE_FG), "other foreground enters");
    CHECK(!pthread_create(&t, NULL, builder, NULL), "start builder");
    for (int i = 0; i < 2000 && !waiting(); i++) tick();
    CHECK(waiting() == 1, "foreground blocks new background");
    int waiter;
    CHECK(nvk_pf_enter(&flight, &key, pi_eq, &waiter) == 2, "same recipe joins");
    // 前台不交还自己的名额。提档要能让同配方建者直接通过，关闸则必须发布失败。
    int copy = key;
    struct pipe_gate_job join = {.priority = PIPE_FG, .recipe = &copy};
    if (closing) pipe_compile_gate_close();
    else pipe_gate_join(&join, 1);
    for (int i = 0; i < 2000 && waiting(); i++) tick();
    CHECK(!waiting(), closing ? "close wakes builder" : "foreground join promotes matching builder");
    void *obj = NULL;
    CHECK(nvk_pf_wait(&flight, waiter, &obj, NULL, 0) == (closing ? -1 : 0), "builder result");
    CHECK(obj == (closing ? NULL : &key), "shared object");
    if (!closing) pipe_gate_join(&join, 0);
    pipe_compile_gate_leave(PIPE_FG);
    CHECK(!pthread_join(t, NULL), "join builder");
}
int main(void) {
    CHECK(pipe_gate_pick(8, 1.25, 1.85) == 5 && pipe_gate_pick(6, 2, 1) == 4, "threshold and core bound");
    CHECK(pipe_gate_pick(8, 1.24, 1) == 3 && pipe_gate_pick(8, 1.5, 1.86) == 3 &&
          pipe_gate_pick(3, 2, 1) == 3 && pipe_gate_pick(8, 2, 0) == 3, "reject weak samples");
    pipe_compile_gate_open(0);
    CHECK(g_bg_limit == 3, "safe default");
    for (int limit = 1; limit <= 5; limit++) {
        pipe_compile_gate_open(limit);
        struct job bg[6] = {0}, fg = {.priority = PIPE_FG};
        pthread_t t[6], front;
        for (int i = 0; i <= limit; i++) {
            bg[i].priority = PIPE_WARM;
            CHECK(!pthread_create(&t[i], NULL, hold, bg + i), "start background");
            expect(bg + i, i == limit, "background cap");
        }
        CHECK(!pthread_create(&front, NULL, hold, &fg), "start foreground");
        expect(&fg, 0, "foreground bypass");
        for (int i = 0; i < limit; i++) finish(t[i], bg + i);
        CHECK(waiting() == 1 && !atomic_load(&bg[limit].in), "foreground has priority");
        finish(front, &fg);
        expect(bg + limit, 0, "resume");
        finish(t[limit], bg + limit);
        CHECK(!g_fg_active && !g_bg_active && !waiting(), "balanced slots");
    }
    three_classes();
    nvk_pf_init(&flight, sizeof key);
    same_recipe(0);
    same_recipe(1);
    CHECK(!enter(PIPE_WARM) && !enter(PIPE_DEMAND) && !enter(PIPE_FG), "reject late compiles");
    pipe_compile_gate_open(0);
    CHECK(enter(PIPE_WARM), "reopen");
    pipe_compile_gate_leave(PIPE_WARM);
    // 同配方提档不可波及旁路配方或带入下一局。旧等待者迟到的撤销不能摘掉新等待者。
    int other = 11;
    struct pipe_gate_job old = {.priority = PIPE_FG, .recipe = &key};
    struct pipe_gate_job work = {.priority = PIPE_DEMAND, .recipe = &other};
    pipe_gate_join(&old, 1);
    CHECK(pipe_compile_gate_enter(work) == PIPE_DEMAND, "unrelated recipe stays demand");
    pipe_compile_gate_leave(PIPE_DEMAND);
    pipe_compile_gate_close();
    pipe_compile_gate_open(1);
    work.recipe = &key;
    CHECK(pipe_compile_gate_enter(work) == PIPE_DEMAND, "no cross-session promotion");
    pipe_compile_gate_leave(PIPE_DEMAND);
    pipe_gate_waiting_for(&key);
    pipe_gate_join(&old, 0);
    CHECK(pipe_compile_gate_enter(work) == PIPE_FG, "old withdrawal cannot clear new wait");
    pipe_gate_waiting_for(NULL);
    pipe_compile_gate_leave(PIPE_FG);
    CHECK(!g_fg_active && !g_bg_active && !g_gate_joins && !g_gate_queue, "balanced after promotion");
    puts("PASS pipe gate: limits 1..5, FG > demand > warm, same-recipe promotion, cancel, reopen");
    return 0;
}
