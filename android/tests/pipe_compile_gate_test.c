// SPDX-License-Identifier: Apache-2.0
// 与后端同一份准入逻辑和在途表。显式挡住建者，等待状态变化，不拿执行时间推断先后。
#include "nvn_pipe_flight.h"
#include "backend_vulkan_pipe_gate.inc"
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
struct job { int bg; _Atomic int in, release, cancelled; };
static void *hold(void *arg) {
    struct job *j = arg;
    if (!pipe_compile_gate_enter(j->bg)) { atomic_store(&j->cancelled, 1); return NULL; }
    atomic_store(&j->in, 1);
    while (!atomic_load(&j->release)) tick();
    pipe_compile_gate_leave(j->bg);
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
static nvk_pf flight;
static int key = 10, handle;
static int eq(const void *a, const void *b) { return *(const int *)a == *(const int *)b; }
static void *builder(void *unused) {
    (void)unused;
    CHECK(nvk_pf_enter(&flight, &key, eq, &handle) == 1, "builder owns recipe");
    const int ok = pipe_compile_gate_enter(1);
    if (ok) pipe_compile_gate_leave(1);
    nvk_pf_publish(&flight, handle, ok ? &key : NULL, ok ? 0 : -1, "stopped");
    return NULL;
}
static void same_recipe(int closing) {
    pthread_t t;
    pipe_compile_gate_open(1);
    CHECK(pipe_compile_gate_enter(0), "other foreground enters");
    CHECK(!pthread_create(&t, NULL, builder, NULL), "start builder");
    for (int i = 0; i < 2000 && !waiting(); i++) tick();
    CHECK(waiting() == 1, "foreground blocks new background");
    int waiter;
    CHECK(nvk_pf_enter(&flight, &key, eq, &waiter) == 2, "same recipe joins");
    // 等同配方的前台不进闸。关闭时另一个前台尚未离开，后台仍须立即发布失败。
    if (closing) pipe_compile_gate_close();
    else pipe_compile_gate_leave(0);
    for (int i = 0; i < 2000 && waiting(); i++) tick();
    CHECK(!waiting(), closing ? "close wakes builder" : "foreground leave wakes builder");
    void *obj = NULL;
    CHECK(nvk_pf_wait(&flight, waiter, &obj, NULL, 0) == (closing ? -1 : 0), "builder result");
    CHECK(obj == (closing ? NULL : &key), "shared object");
    if (closing) pipe_compile_gate_leave(0);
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
        struct job bg[6] = {0}, fg = {0};
        pthread_t t[6], front;
        for (int i = 0; i <= limit; i++) {
            bg[i].bg = 1;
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
    nvk_pf_init(&flight, sizeof key);
    same_recipe(0);
    same_recipe(1);
    CHECK(!pipe_compile_gate_enter(1), "reject late background");
    pipe_compile_gate_open(0);
    CHECK(pipe_compile_gate_enter(1), "reopen");
    pipe_compile_gate_leave(1);
    puts("PASS pipe gate: thresholds, limits 1..5, foreground priority, same-recipe join, close, reopen");
    return 0;
}
