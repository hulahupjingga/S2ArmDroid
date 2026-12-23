// nvn_vk_pipe_demand 宿主集成测：fake 建管线驱动 demand 后台线程。
// 覆盖：kick→PENDING→后台建→READY；后台失败；不同着色器配方隔离；超时 stop 保留 worker 并阻止重启，回收后可安全重开。
#include "../../runtime/include/s2a_mono_wait.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "nvn_backend.h"
#include "nvn_plat.h"
#include "rp_shader.h"
#include "nvn_vk_pipe_demand.h"

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static nvn_gpu_pipe g_installed;
static nvn_gpu_pipe_desc g_inst_desc;
static int g_has_inst;
static int g_fail_next;
static int g_build_calls;
static int g_try_cached_enable, g_try_cached_calls;
static nvn_gpu_pipe g_try_cached_pipe;
static int g_probe_hold, g_probe_entered;
static int g_gate_hold, g_gate_entered;
static int g_allow_submit_build;
static int g_gate_prim = -1;             // >=0：闸只扣这一种 prim（其余直接建）
static int g_in_flight, g_max_in_flight; // 同时在 nvn_gpu_pipe_get 里的条数
static uint32_t g_order[32];             // 进 nvn_gpu_pipe_get 的先后（按 prim）
static int g_order_n;
static _Atomic int g_last_build_worker = -1;   // 由 fake 后端在 g_mu 内写，用例另一线程读
extern void nvn_vk_pipe_demand_test_worker_pause(int on);
static pthread_cond_t g_cv = PTHREAD_COND_INITIALIZER;
int nvn_vk_pipe_try_cached(const nvn_gpu_pipe_desc *d, const uint8_t identity[32], nvn_gpu_pipe *out) {
    (void)identity;
    (void)d;
    if (out) *out = NULL;
    pthread_mutex_lock(&g_mu);
    g_try_cached_calls++;
    while (g_probe_hold) {
        g_probe_entered = 1;
        pthread_cond_broadcast(&g_cv);
        pthread_cond_wait(&g_cv, &g_mu);
    }
    int hit = g_try_cached_enable && g_try_cached_pipe != NULL;
    if (hit && out) *out = g_try_cached_pipe;
    pthread_mutex_unlock(&g_mu);
    return hit;
}

int nvn_gpu_pipe_lookup(const nvn_gpu_pipe_desc *d, nvn_gpu_pipe *out) {
    if (out) *out = NULL;
    pthread_mutex_lock(&g_mu);
    int hit = g_has_inst && d && memcmp(d, &g_inst_desc, sizeof *d) == 0;
    if (hit && out) *out = g_installed;
    pthread_mutex_unlock(&g_mu);
    return hit;
}
static int pi_eq(const void *a, const void *b) { return !memcmp(a, b, sizeof(nvn_gpu_pipe_desc)); }
#include "backend_vulkan_pipe_gate.inc"
void nvk_pipe_demand_waiting(const nvn_gpu_pipe_desc *d) {
    pipe_gate_waiting_for(d);
}
static _Thread_local int demand_worker;
void nvk_pipe_demand_worker_enter(void) { demand_worker = 1; }
nvn_gpu_rc nvn_gpu_pipe_get(const nvn_gpu_pipe_desc *d, int mode, nvn_gpu_pipe *out, nvn_gpu_err *err) {
    (void)mode;
    enum pipe_priority permit = pipe_compile_gate_enter((struct pipe_gate_job){
        .priority = pipe_priority_for(0, demand_worker), .recipe = d});
    if (!permit) return (nvn_gpu_rc){NVN_GPU_E_STOPPED};
    pipe_compile_gate_leave(permit);
    pthread_mutex_lock(&g_mu);
    g_build_calls++;
    if (g_order_n < 32 && d) g_order[g_order_n++] = d->prim;
    if (++g_in_flight > g_max_in_flight) g_max_in_flight = g_in_flight;
    pthread_cond_broadcast(&g_cv);
    while (g_gate_hold && (g_gate_prim < 0 || (d && d->prim == (uint32_t)g_gate_prim))) {
        g_gate_entered = 1;
        pthread_cond_broadcast(&g_cv);
        pthread_cond_wait(&g_cv, &g_mu);
    }
    g_in_flight--;
    int fail = g_fail_next || (!demand_worker && !g_allow_submit_build);
    g_last_build_worker = demand_worker;
    nvn_gpu_pipe built = (nvn_gpu_pipe)(uintptr_t)(0x9000 + g_build_calls);
    if (!fail) { g_inst_desc = *d; g_installed = built; g_has_inst = 1; }
    if (out) *out = fail ? NULL : built;
    pthread_mutex_unlock(&g_mu);
    nvn_gpu_rc r; r.code = fail ? NVN_GPU_E_COMPILE : NVN_GPU_OK;
    if (fail && err) snprintf(err->why, sizeof err->why, "fake compile fail");
    return r;
}
int nvn_plat_flag(const char *name, int dflt) { if (!strcmp(name, "nvk_pipe_async")) return 1; return dflt; }
static _Atomic int g_start_denial_logs;
static char g_last_start_denial[160];
void nvn_plat_log(int level, const char *cls, const char *text) {
    if (level != NVN_PLAT_LOG_WARN || !cls || strcmp(cls, "pipe-demand") != 0 || !text) return;
    snprintf(g_last_start_denial, sizeof g_last_start_denial, "%s", text);
    atomic_fetch_add_explicit(&g_start_denial_logs, 1, memory_order_release);
}
static struct rp_prog g_prog;
int rp_shader_prog_borrow(const uint8_t identity[32], const struct rp_prog **out) { (void)identity; if (out) *out = &g_prog; return 1; }
void rp_shader_prog_return(const uint8_t identity[32]) { (void)identity; }

static int fails;
#define CHECK(c, m) do { if (!(c)) { printf("FAIL: %s (line %d)\n", m, __LINE__); fails++; } } while (0)

static void set_ident(uint8_t *id, uint8_t v) { memset(id, v, 32); }
// 墙钟只用两种方式：下沿（定时器不会提前到）和防挂死的期限。期限只在事件一直不来时才触发，
// 负载再重也只会让等待变长、不会让它误红；「有没有排进第二次等待」「是不是走了超时返回」这类上沿一律按事件计数判。
enum { HANG_MS = 60000 };
static uint64_t mono_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }
static int wait_gate_entered(uint32_t ms) {
    struct timespec until; clock_gettime(CLOCK_MONOTONIC, &until);
    until.tv_sec += (time_t)(ms / 1000); until.tv_nsec += (long)(ms % 1000) * 1000000L;
    if (until.tv_nsec >= 1000000000L) { until.tv_sec++; until.tv_nsec -= 1000000000L; }
    pthread_mutex_lock(&g_mu);
    while (!g_gate_entered) if (s2a_cond_wait_mono(&g_cv, &g_mu, &until) != 0) break;
    int entered = g_gate_entered;
    pthread_mutex_unlock(&g_mu);
    return entered;
}
static void gate_release(void) {
    pthread_mutex_lock(&g_mu); g_gate_hold = 0; g_gate_prim = -1; pthread_cond_broadcast(&g_cv); pthread_mutex_unlock(&g_mu);
}
static int wait_in_flight(int want, uint32_t ms) {
    struct timespec until; clock_gettime(CLOCK_MONOTONIC, &until);
    until.tv_sec += (time_t)(ms / 1000); until.tv_nsec += (long)(ms % 1000) * 1000000L;
    if (until.tv_nsec >= 1000000000L) { until.tv_sec++; until.tv_nsec -= 1000000000L; }
    pthread_mutex_lock(&g_mu);
    while (g_in_flight < want) if (s2a_cond_wait_mono(&g_cv, &g_mu, &until) != 0) break;
    int got = g_in_flight;
    pthread_mutex_unlock(&g_mu);
    return got >= want;
}
static int wait_probe_entered(uint32_t ms) {
    struct timespec until; clock_gettime(CLOCK_MONOTONIC, &until);
    until.tv_sec += (time_t)(ms / 1000); until.tv_nsec += (long)(ms % 1000) * 1000000L;
    if (until.tv_nsec >= 1000000000L) { until.tv_sec++; until.tv_nsec -= 1000000000L; }
    pthread_mutex_lock(&g_mu);
    while (!g_probe_entered) if (s2a_cond_wait_mono(&g_cv, &g_mu, &until) != 0) break;
    int entered = g_probe_entered;
    pthread_mutex_unlock(&g_mu);
    return entered;
}
static void probe_release(void) {
    pthread_mutex_lock(&g_mu); g_probe_hold = 0; pthread_cond_broadcast(&g_cv); pthread_mutex_unlock(&g_mu);
}
struct kick_thread_arg {
    const nvn_gpu_pipe_desc *desc;
    const uint8_t *ident;
    int rc;
    nvn_gpu_pipe pipe;
    _Atomic int done;
};
static void *kick_thread_main(void *opaque) {
    struct kick_thread_arg *arg = opaque;
    arg->rc = nvn_vk_pipe_demand_kick(arg->desc, arg->ident, &arg->pipe);
    atomic_store_explicit(&arg->done, 1, memory_order_release);
    return NULL;
}
struct wait_thread_arg {
    const nvn_gpu_pipe_desc *desc;
    const uint8_t *ident;
    uint32_t wait_ms;
    int rc;
    nvn_gpu_pipe pipe;
    _Atomic int done;
};
static void *wait_thread_main(void *opaque) {
    struct wait_thread_arg *arg = opaque;
    char why[128] = "";
    arg->rc = nvn_vk_pipe_demand_wait(arg->desc, arg->ident, arg->wait_ms, &arg->pipe, why, sizeof why);
    atomic_store_explicit(&arg->done, 1, memory_order_release);
    return NULL;
}
static int wait_demand_idle(uint32_t ms) {
    uint64_t end = mono_ns() + (uint64_t)ms * 1000000ull;
    do {
        if (nvn_vk_pipe_demand_quiescent()) return 1;
        struct timespec ts = {0, 1000000L}; nanosleep(&ts, NULL);
    } while (mono_ns() < end);
    return nvn_vk_pipe_demand_quiescent();
}
static int wait_lifecycle_busy(uint32_t ms) {
    uint64_t end = mono_ns() + (uint64_t)ms * 1000000ull;
    do {
        if (nvn_vk_pipe_demand_test_lifecycle_busy()) return 1;
        struct timespec ts = {0, 1000000L}; nanosleep(&ts, NULL);
    } while (mono_ns() < end);
    return nvn_vk_pipe_demand_test_lifecycle_busy();
}
struct start_thread_arg { _Atomic int done; };
static void *start_thread_main(void *opaque) {
    struct start_thread_arg *arg = opaque;
    nvn_vk_pipe_demand_start();
    atomic_store_explicit(&arg->done, 1, memory_order_release);
    return NULL;
}
struct stop_thread_arg { _Atomic int done; uint64_t elapsed_ms; };
static void *stop_thread_main(void *opaque) {
    struct stop_thread_arg *arg = opaque;
    uint64_t start = mono_ns();
    nvn_vk_pipe_demand_stop();
    arg->elapsed_ms = (mono_ns() - start) / 1000000ull;
    atomic_store_explicit(&arg->done, 1, memory_order_release);
    return NULL;
}

struct claim_thread_arg {
    const nvn_gpu_pipe_desc *desc;
    const uint8_t *ident;
    nvn_gpu_pipe pipe;
    int rc;
    char why[128];
};
static void *claim_thread_main(void *opaque) {
    struct claim_thread_arg *arg = opaque;
    arg->rc = nvn_vk_pipe_demand_claim(arg->desc, arg->ident, &arg->pipe, arg->why, sizeof arg->why);
    return NULL;
}

static void check_claim_lifecycle(void) {
    nvn_vk_pipe_demand_start();
    nvn_vk_pipe_demand_test_worker_pause(1);
    nvn_gpu_pipe_desc desc = {0};
    desc.st[0].sh = g_prog.sh[0];
    desc.prim = 27;
    uint8_t ident[32]; set_ident(ident, 0xD3);
    pthread_mutex_lock(&g_mu);
    g_fail_next = 0; g_gate_hold = 1; g_gate_entered = 0;
    pthread_mutex_unlock(&g_mu);
    nvn_gpu_pipe pipe = NULL;
    CHECK(nvn_vk_pipe_demand_kick(&desc, ident, &pipe) == NVK_DEMAND_PENDING, "claim lifecycle: queued behind paused worker");

    struct claim_thread_arg claim = { .desc = &desc, .ident = ident };
    pthread_t submit_thread;
    int submit_started = pthread_create(&submit_thread, NULL, claim_thread_main, &claim) == 0;
    CHECK(submit_started, "claim lifecycle: create submit thread");
    int entered = submit_started && wait_gate_entered(HANG_MS);
    CHECK(entered, "claim lifecycle: submit thread reached build gate while worker is paused");
    if (!entered) {
        gate_release();
        if (submit_started) pthread_join(submit_thread, NULL);
        nvn_vk_pipe_demand_stop();
        return;
    }

    const uint64_t timeouts = nvn_vk_pipe_demand_test_stop_timeouts();
    struct stop_thread_arg stopper = {0};
    pthread_t stop_thread;
    int stop_started = pthread_create(&stop_thread, NULL, stop_thread_main, &stopper) == 0;
    CHECK(stop_started, "claim lifecycle: create stop thread");
    if (stop_started) {
        int busy = 0;
        for (uint64_t end = mono_ns() + (uint64_t)HANG_MS * 1000000ull;
             !atomic_load_explicit(&stopper.done, memory_order_acquire) && mono_ns() < end;) {
            if ((busy = nvn_vk_pipe_demand_test_lifecycle_busy())) break;
            struct timespec ts = {0, 1000000L}; nanosleep(&ts, NULL);
        }
        CHECK(busy, "claim lifecycle: stop holds lifecycle serialization");
        if (busy) {
            CHECK(!nvn_vk_pipe_demand_quiescent(), "claim lifecycle: concurrent stop is not quiescent");
            nvn_vk_pipe_demand_start();
        }
        for (uint64_t end = mono_ns() + (uint64_t)HANG_MS * 1000000ull;
             !atomic_load_explicit(&stopper.done, memory_order_acquire) && mono_ns() < end;) {
            struct timespec ts = {0, 1000000L}; nanosleep(&ts, NULL);
        }
        int stop_done = atomic_load_explicit(&stopper.done, memory_order_acquire);
        CHECK(stop_done, "claim lifecycle: stop returns while claimed build stays held");
        if (!stop_done) gate_release();
        pthread_join(stop_thread, NULL);
    }
    CHECK(nvn_vk_pipe_demand_test_stop_timeouts() == timeouts + 1, "claim lifecycle: held claimed build triggers stop timeout");
    for (uint64_t end = mono_ns() + (uint64_t)HANG_MS * 1000000ull;
         nvn_vk_pipe_demand_worker_count() != 0 && mono_ns() < end;) {
        struct timespec ts = {0, 1000000L}; nanosleep(&ts, NULL);
    }
    CHECK(nvn_vk_pipe_demand_worker_count() == 0, "claim lifecycle: background worker exited independently of claim");
    CHECK(!nvn_vk_pipe_demand_quiescent(), "claim lifecycle: worker exit does not quiesce a claimed build");
    nvn_vk_pipe_demand_start();
    struct nvn_pipe_demand_stats stats;
    nvn_vk_pipe_demand_stats(&stats);
    CHECK(nvn_vk_pipe_demand_worker_count() == 0 && stats.kicked == 1, "claim lifecycle: restart preserves old generation while claim is held");
    CHECK(nvn_vk_pipe_demand_pending() == 1, "claim lifecycle: claimed build remains pending until released");

    gate_release();
    pthread_join(submit_thread, NULL);
    nvn_vk_pipe_demand_stats(&stats);
    CHECK(claim.rc == 2 && claim.pipe == NULL && claim.why[0], "claim lifecycle: stopped claimant returns failure with a reason and no pipeline");
    CHECK(g_last_build_worker == 0 && stats.published == 0, "claim lifecycle: retired submit-thread build does not publish");
    CHECK(nvn_vk_pipe_demand_pending() == 0, "claim lifecycle: completion drains pending");
    CHECK(nvn_vk_pipe_demand_quiescent(), "claim lifecycle: completion allows quiescence");
    nvn_vk_pipe_demand_start();
    CHECK(nvn_vk_pipe_demand_worker_count() == 1, "claim lifecycle: new generation starts after claim completes");
    nvn_vk_pipe_demand_stop();
    printf("claimed-build stop: %llu ms (reading only)\n", (unsigned long long)stopper.elapsed_ms);
}

enum demand_event { DEMAND_WORKER_START, DEMAND_WORKER_EXIT, DEMAND_BACKEND_RELEASE };
static int demand_events_safe(const enum demand_event *events, size_t count) {
    int active = 0;
    for (size_t i = 0; i < count; i++) {
        if (events[i] == DEMAND_WORKER_START) {
            if (active) return 0;
            active = 1;
        } else if (events[i] == DEMAND_WORKER_EXIT) {
            if (!active) return 0;
            active = 0;
        } else if (events[i] == DEMAND_BACKEND_RELEASE && active) {
            return 0;
        }
    }
    return active == 0;
}

static int wait_cold(const nvn_gpu_pipe_desc *desc, const uint8_t id[32], const uint8_t shader[32],
                     nvn_gpu_pipe *out) {
    for (uint64_t end = mono_ns() + 2000000000ull; mono_ns() < end;) {
        int state = nvn_vk_pipe_demand_cold_kick(desc, id, shader, out);
        if (state != NVK_DEMAND_PENDING) return state;
        const struct timespec delay = {0, 1000000L};
        nanosleep(&delay, NULL);
    }
    return NVK_DEMAND_PENDING;
}

static void check_cold_pair(void) {
    static const struct rp_cold_proof variant = {
        .fragment = (nvn_gpu_shader)(uintptr_t)0x62, .variant_sha = {0x71},
    };
    uint8_t id[32], stale[32];
    set_ident(id, 0x63);
    set_ident(stale, 0x72);
    g_prog.sh[0] = (nvn_gpu_shader)(uintptr_t)0x60;
    g_prog.sh[1] = (nvn_gpu_shader)(uintptr_t)0x61;
    g_prog.cold = &variant;
    nvn_gpu_pipe_desc a = {0};
    a.st[0].sh = g_prog.sh[0];
    a.st[1].sh = g_prog.sh[1];
    a.prim = 4;
    nvn_gpu_pipe_desc b = a;
    b.st[1].sh = variant.fragment;
    nvn_gpu_pipe orig = NULL, pruned = NULL, again = NULL;
    CHECK(nvn_vk_pipe_demand_kick(&a, id, &orig) == NVK_DEMAND_PENDING, "original queues");
    CHECK(nvn_vk_pipe_demand_wait(&a, id, 2000, &orig, NULL, 0) == 0 && orig, "original is ready");
    CHECK(wait_cold(&b, id, variant.variant_sha, &pruned) == NVK_DEMAND_READY && pruned && pruned != orig,
          "same program and PSO recipe preserve a disjoint cold handle");
    CHECK(nvn_vk_pipe_demand_kick(&a, id, &again) == NVK_DEMAND_READY && again == orig,
          "the pure A demand key still resolves after building B");
    CHECK(nvn_gpu_pipe_lookup(&b, &again) && again == pruned, "worker compiled the exact variant shader");
    b.prim = 3;
    CHECK(wait_cold(&b, id, stale, &again) == NVK_DEMAND_FAILED && !again,
          "a mismatched variant cannot produce a pipeline");
}

static void check_urgent_workers(void) {
    char why[128] = "";
    nvn_gpu_pipe cached = NULL, out = NULL;
    // 1) 急活新任务插队：worker 被 B 占住，依次入普通 N1/N2 再入急活 U1 → fresh=1 且 U1 先于 N1/N2 构建
    {
        nvn_vk_pipe_demand_stop();
        CHECK(wait_demand_idle(HANG_MS), "urgent-new: idle before start");
        nvn_vk_pipe_demand_test_set_workers(1);
        nvn_vk_pipe_demand_start();
        nvn_gpu_pipe_desc dB = {0}, dN1 = {0}, dN2 = {0}, dU1 = {0};
        dB.st[0].sh = (nvn_gpu_shader)(uintptr_t)0x61; dB.prim = 100;
        dN1.st[0].sh = (nvn_gpu_shader)(uintptr_t)0x61; dN1.prim = 101;
        dN2.st[0].sh = (nvn_gpu_shader)(uintptr_t)0x61; dN2.prim = 102;
        dU1.st[0].sh = (nvn_gpu_shader)(uintptr_t)0x61; dU1.prim = 103;
        uint8_t idB[32], idN1[32], idN2[32], idU1[32];
        set_ident(idB, 0xA1); set_ident(idN1, 0xA2); set_ident(idN2, 0xA3); set_ident(idU1, 0xA4);
        pthread_mutex_lock(&g_mu);
        g_has_inst = 0; g_fail_next = 0; g_gate_hold = 1; g_gate_prim = -1; g_gate_entered = 0; g_order_n = 0;
        pthread_mutex_unlock(&g_mu);
        CHECK(nvn_vk_pipe_demand_kick(&dB, idB, &cached) == NVK_DEMAND_PENDING, "urgent-new: kick blocker");
        CHECK(wait_gate_entered(HANG_MS), "urgent-new: blocker occupies worker");
        CHECK(nvn_vk_pipe_demand_kick(&dN1, idN1, &cached) == NVK_DEMAND_PENDING, "urgent-new: kick N1");
        CHECK(nvn_vk_pipe_demand_kick(&dN2, idN2, &cached) == NVK_DEMAND_PENDING, "urgent-new: kick N2");
        int fresh = -1;
        CHECK(nvn_vk_pipe_demand_kick_urgent(&dU1, idU1, &cached, &fresh) == NVK_DEMAND_PENDING && fresh == 1,
              "urgent-new: kick_urgent sets fresh=1 for new urgent item");
        gate_release();
        CHECK(nvn_vk_pipe_demand_wait(&dU1, idU1, 2000, &out, why, sizeof why) == 0 && out != NULL, "urgent-new: U1 builds");
        CHECK(nvn_vk_pipe_demand_wait(&dN1, idN1, 2000, &out, why, sizeof why) == 0 && out != NULL, "urgent-new: N1 builds");
        CHECK(nvn_vk_pipe_demand_wait(&dN2, idN2, 2000, &out, why, sizeof why) == 0 && out != NULL, "urgent-new: N2 builds");
        pthread_mutex_lock(&g_mu);
        int ok_order = g_order_n == 4 && g_order[0] == 100 && g_order[1] == 103 && g_order[2] == 101 && g_order[3] == 102;
        pthread_mutex_unlock(&g_mu);
        CHECK(ok_order, "urgent-new: U1 runs ahead of queued N1/N2");
    }
    // 2) 急活原地升档：N2 已在普通队列排队，再 kick_urgent(N2) → fresh=0、urgent_ups+1、N2 先于 N1 构建
    {
        nvn_gpu_pipe_desc dB = {0}, dN1 = {0}, dN2 = {0};
        dB.st[0].sh = (nvn_gpu_shader)(uintptr_t)0x62; dB.prim = 200;
        dN1.st[0].sh = (nvn_gpu_shader)(uintptr_t)0x62; dN1.prim = 201;
        dN2.st[0].sh = (nvn_gpu_shader)(uintptr_t)0x62; dN2.prim = 202;
        uint8_t idB[32], idN1[32], idN2[32];
        set_ident(idB, 0xB1); set_ident(idN1, 0xB2); set_ident(idN2, 0xB3);
        uint64_t ups0 = nvn_vk_pipe_demand_urgent_ups();
        pthread_mutex_lock(&g_mu);
        g_has_inst = 0; g_fail_next = 0; g_gate_hold = 1; g_gate_prim = -1; g_gate_entered = 0; g_order_n = 0;
        pthread_mutex_unlock(&g_mu);
        CHECK(nvn_vk_pipe_demand_kick(&dB, idB, &cached) == NVK_DEMAND_PENDING, "urgent-promote: kick blocker");
        CHECK(wait_gate_entered(HANG_MS), "urgent-promote: blocker occupies worker");
        CHECK(nvn_vk_pipe_demand_kick(&dN1, idN1, &cached) == NVK_DEMAND_PENDING, "urgent-promote: kick N1");
        CHECK(nvn_vk_pipe_demand_kick(&dN2, idN2, &cached) == NVK_DEMAND_PENDING, "urgent-promote: kick N2");
        int fresh = -1;
        CHECK(nvn_vk_pipe_demand_kick_urgent(&dN2, idN2, &cached, &fresh) == NVK_DEMAND_PENDING && fresh == 0,
              "urgent-promote: promoting existing queued item sets fresh=0");
        CHECK(nvn_vk_pipe_demand_urgent_ups() == ups0 + 1, "urgent-promote: urgent_ups increments by 1");
        gate_release();
        CHECK(nvn_vk_pipe_demand_wait(&dN2, idN2, 2000, &out, why, sizeof why) == 0 && out != NULL, "urgent-promote: N2 builds");
        CHECK(nvn_vk_pipe_demand_wait(&dN1, idN1, 2000, &out, why, sizeof why) == 0 && out != NULL, "urgent-promote: N1 builds");
        pthread_mutex_lock(&g_mu);
        int ok_order = g_order_n == 3 && g_order[0] == 200 && g_order[1] == 202 && g_order[2] == 201;
        pthread_mutex_unlock(&g_mu);
        CHECK(ok_order, "urgent-promote: promoted N2 runs ahead of N1");
    }
    {   // 3) kick_peek：跳过同步 try_cached、进普通队（不插队到急活之前），并支持后续 kick_urgent 原地升档
        nvn_gpu_pipe_desc dB = {0}, dN1 = {0}, dP2 = {0};
        dB.st[0].sh = (nvn_gpu_shader)(uintptr_t)0x63; dB.prim = 300;
        dN1.st[0].sh = (nvn_gpu_shader)(uintptr_t)0x63; dN1.prim = 301;
        dP2.st[0].sh = (nvn_gpu_shader)(uintptr_t)0x63; dP2.prim = 302;
        uint8_t idB[32], idN1[32], idP2[32];
        set_ident(idB, 0xC1); set_ident(idN1, 0xC2); set_ident(idP2, 0xC3);
        uint64_t ups0 = nvn_vk_pipe_demand_urgent_ups();
        pthread_mutex_lock(&g_mu);
        g_has_inst = 0; g_fail_next = 0; g_gate_hold = 1; g_gate_prim = -1; g_gate_entered = 0; g_order_n = 0;
        g_try_cached_enable = 1; g_try_cached_pipe = (nvn_gpu_pipe)(uintptr_t)0xDEAD;
        int tc0 = g_try_cached_calls;
        pthread_mutex_unlock(&g_mu);
        CHECK(nvn_vk_pipe_demand_kick(&dB, idB, &cached) == NVK_DEMAND_PENDING || cached != NULL, "kick-peek: kick blocker");
        // blocker may hit try_cached when g_try_cached_enable=1; disable try_cached for blocker so it occupies worker, then re-enable for kick_peek
        pthread_mutex_lock(&g_mu); g_try_cached_enable = 0; g_try_cached_pipe = NULL; pthread_mutex_unlock(&g_mu);
        nvn_gpu_pipe_desc dB2 = {0}; dB2.st[0].sh = (nvn_gpu_shader)(uintptr_t)0x63; dB2.prim = 305;
        uint8_t idB2[32]; set_ident(idB2, 0xC5);
        CHECK(nvn_vk_pipe_demand_kick(&dB2, idB2, &cached) == NVK_DEMAND_PENDING, "kick-peek: kick real blocker");
        CHECK(wait_gate_entered(HANG_MS), "kick-peek: real blocker occupies worker");
        CHECK(nvn_vk_pipe_demand_kick(&dN1, idN1, &cached) == NVK_DEMAND_PENDING, "kick-peek: kick N1 into normal queue");
        pthread_mutex_lock(&g_mu);
        g_try_cached_enable = 1; g_try_cached_pipe = (nvn_gpu_pipe)(uintptr_t)0xDEAD;
        tc0 = g_try_cached_calls;
        pthread_mutex_unlock(&g_mu);
        int fresh = -1;
        CHECK(nvn_vk_pipe_demand_kick_peek(&dP2, idP2, &cached, &fresh) == NVK_DEMAND_PENDING && fresh == 1 && !cached,
              "kick-peek: bypasses try_cached and enters normal queue with fresh=1");
        pthread_mutex_lock(&g_mu);
        int tc1 = g_try_cached_calls;
        g_try_cached_enable = 0; g_try_cached_pipe = NULL;
        pthread_mutex_unlock(&g_mu);
        CHECK(tc1 == tc0, "kick-peek: zero try_cached invocations on submit thread");
        fresh = -1;
        CHECK(nvn_vk_pipe_demand_kick_urgent(&dP2, idP2, &cached, &fresh) == NVK_DEMAND_PENDING && fresh == 0,
              "kick-peek: kick_urgent promotes queued peek item in place (fresh=0)");
        CHECK(nvn_vk_pipe_demand_urgent_ups() == ups0 + 1, "kick-peek: urgent_ups increments on promotion");
        gate_release();
        CHECK(nvn_vk_pipe_demand_wait(&dP2, idP2, 2000, &out, why, sizeof why) == 0 && out != NULL, "kick-peek: P2 builds");
        CHECK(nvn_vk_pipe_demand_wait(&dN1, idN1, 2000, &out, why, sizeof why) == 0 && out != NULL, "kick-peek: N1 builds");
        pthread_mutex_lock(&g_mu);
        int ok_order = g_order_n == 3 && g_order[0] == 305 && g_order[1] == 302 && g_order[2] == 301;
        pthread_mutex_unlock(&g_mu);
        CHECK(ok_order, "kick-peek: promoted P2 runs ahead of N1");
    }
    // 4) 多 worker 并发（workers=3）：3 条配方同时进 nvn_gpu_pipe_get
    {
        nvn_vk_pipe_demand_stop();
        CHECK(wait_demand_idle(HANG_MS), "multi-worker: idle before 3-worker start");
        nvn_vk_pipe_demand_test_set_workers(3);
        nvn_vk_pipe_demand_start();
        CHECK(nvn_vk_pipe_demand_worker_count() == 3, "multi-worker: spawns 3 workers");
        nvn_gpu_pipe_desc d[3]; uint8_t id[3][32];
        pthread_mutex_lock(&g_mu);
        g_has_inst = 0; g_fail_next = 0; g_gate_hold = 1; g_gate_prim = -1; g_gate_entered = 0;
        g_in_flight = 0; g_max_in_flight = 0;
        pthread_mutex_unlock(&g_mu);
        for (int i = 0; i < 3; i++) {
            memset(&d[i], 0, sizeof d[i]);
            d[i].st[0].sh = (nvn_gpu_shader)(uintptr_t)0x64;
            d[i].prim = (uint32_t)(400 + i);
            set_ident(id[i], (uint8_t)(0xD1 + i));
            CHECK(nvn_vk_pipe_demand_kick(&d[i], id[i], &cached) == NVK_DEMAND_PENDING, "multi-worker: kick item");
        }
        CHECK(wait_in_flight(3, 2000), "multi-worker: 3 workers enter pipe_get concurrently");
        pthread_mutex_lock(&g_mu); int mif = g_max_in_flight; pthread_mutex_unlock(&g_mu);
        CHECK(mif == 3, "multi-worker: max_in_flight reaches 3");
        gate_release();
        for (int i = 0; i < 3; i++) {
            CHECK(nvn_vk_pipe_demand_wait(&d[i], id[i], 2000, &out, why, sizeof why) == 0 && out != NULL,
                  "multi-worker: item builds cleanly");
        }
        CHECK(nvn_vk_pipe_demand_pending() == 0, "multi-worker: pending returns to 0");
    }
    // 4b) 发布即出计数：worker 建完后停 50 ms 再回去取活（测试钩子），等方醒来立刻读首遇在编，必须已不含这笔。
    //   计数若在发布之后才减（12-17 门禁 ASan 遍时红时绿的根因），这里每次都读到 1
    {
        nvn_vk_pipe_demand_test_set_after_build_ms(50);
        nvn_gpu_pipe_desc d1; uint8_t id1[32];
        memset(&d1, 0, sizeof d1);
        d1.st[0].sh = (nvn_gpu_shader)(uintptr_t)0x64;
        d1.prim = 450u;
        set_ident(id1, 0xE1);
        CHECK(nvn_vk_pipe_demand_kick(&d1, id1, &cached) == NVK_DEMAND_PENDING, "publish-order: kick item");
        CHECK(nvn_vk_pipe_demand_wait(&d1, id1, 2000, &out, why, sizeof why) == 0 && out != NULL, "publish-order: item builds");
        CHECK(nvn_vk_pipe_demand_pending() == 0, "publish-order: pending already excludes a published build");
        nvn_vk_pipe_demand_test_set_after_build_ms(0);
    }
    // 5) 多 worker 部分超时停局：2 worker 中仅 1 个卡闸，stop 超时回收空闲 worker，滞留 worker 退出前拒绝重叠 start
    {
        nvn_vk_pipe_demand_stop();
        CHECK(wait_demand_idle(HANG_MS), "partial-stop: idle before 2-worker start");
        nvn_vk_pipe_demand_test_set_workers(2);
        nvn_vk_pipe_demand_start();
        CHECK(nvn_vk_pipe_demand_worker_count() == 2, "partial-stop: spawns 2 workers");
        nvn_gpu_pipe_desc dStuck = {0};
        dStuck.st[0].sh = (nvn_gpu_shader)(uintptr_t)0x65; dStuck.prim = 500;
        uint8_t idStuck[32]; set_ident(idStuck, 0xE9);
        pthread_mutex_lock(&g_mu);
        g_has_inst = 0; g_fail_next = 0; g_gate_hold = 1; g_gate_prim = 500; g_gate_entered = 0;
        pthread_mutex_unlock(&g_mu);
        uint64_t tmo0 = nvn_vk_pipe_demand_test_stop_timeouts();
        CHECK(nvn_vk_pipe_demand_kick(&dStuck, idStuck, &cached) == NVK_DEMAND_PENDING, "partial-stop: kick stuck item");
        CHECK(wait_gate_entered(HANG_MS), "partial-stop: 1 worker enters stuck gate");
        nvn_vk_pipe_demand_stop();
        CHECK(nvn_vk_pipe_demand_test_stop_timeouts() == tmo0 + 1, "partial-stop: stop records timeout");
        CHECK(nvn_vk_pipe_demand_worker_count() == 1, "partial-stop: idle worker reaped while 1 stuck worker remains");
        CHECK(!nvn_vk_pipe_demand_quiescent(), "partial-stop: not quiescent while stuck worker lives");
        nvn_vk_pipe_demand_start();
        CHECK(nvn_vk_pipe_demand_worker_count() == 1, "partial-stop: start refuses overlap while stuck worker lives");
        gate_release();
        CHECK(wait_demand_idle(HANG_MS), "partial-stop: quiescent after stuck worker released");
        CHECK(nvn_vk_pipe_demand_worker_count() == 0, "partial-stop: all workers reaped");
        nvn_vk_pipe_demand_start();
        CHECK(nvn_vk_pipe_demand_worker_count() == 2, "partial-stop: fresh 2-worker pool starts cleanly after reap");
        nvn_vk_pipe_demand_test_set_workers(0);
    }
}

int main(void) {
    const enum demand_event safe_order[] = {DEMAND_WORKER_START, DEMAND_WORKER_EXIT, DEMAND_BACKEND_RELEASE};
    const enum demand_event release_while_active[] = {DEMAND_WORKER_START, DEMAND_BACKEND_RELEASE, DEMAND_WORKER_EXIT};
    const enum demand_event overlapping_workers[] = {DEMAND_WORKER_START, DEMAND_WORKER_START, DEMAND_WORKER_EXIT, DEMAND_WORKER_EXIT};
    CHECK(demand_events_safe(safe_order, sizeof safe_order / sizeof safe_order[0]), "synthetic normal lifecycle order accepted");
    CHECK(!demand_events_safe(release_while_active, sizeof release_while_active / sizeof release_while_active[0]), "synthetic negative control rejects backend release while worker active");
    CHECK(!demand_events_safe(overlapping_workers, sizeof overlapping_workers / sizeof overlapping_workers[0]), "synthetic negative control rejects overlapping workers");
    nvn_vk_pipe_demand_test_set_on(0);
    uint64_t denials_before = nvn_vk_pipe_demand_test_start_lock_denials();
    int logs_before = atomic_load_explicit(&g_start_denial_logs, memory_order_acquire);
    nvn_vk_pipe_demand_start();
    CHECK(nvn_vk_pipe_demand_test_start_lock_denials() == denials_before, "disabled demand start does not count a lock denial");
    CHECK(atomic_load_explicit(&g_start_denial_logs, memory_order_acquire) == logs_before, "disabled demand start emits no diagnostic");
    CHECK(nvn_vk_pipe_demand_worker_count() == 0, "disabled demand start creates no worker");
    nvn_vk_pipe_demand_test_set_on(1);
    pthread_mutex_lock(&g_mu); g_allow_submit_build = 1; pthread_mutex_unlock(&g_mu);   // 等待偷活：提交线程偷活时 fake 后端也要能建
    int start_lifecycle_lock = nvn_vk_pipe_demand_test_lock_lifecycle();
    CHECK(start_lifecycle_lock == 0, "test holds g_stop_mu for denied-start case");
    if (start_lifecycle_lock == 0) {
        struct start_thread_arg start_arg = {0};
        pthread_t start_thread;
        if (pthread_create(&start_thread, NULL, start_thread_main, &start_arg) == 0) {
            uint64_t deadline = mono_ns() + 1000000000ull;
            while (!atomic_load_explicit(&start_arg.done, memory_order_acquire) && mono_ns() < deadline) {
                struct timespec ts = {0, 1000000L}; nanosleep(&ts, NULL);
            }
            CHECK(atomic_load_explicit(&start_arg.done, memory_order_acquire), "enabled start returns while g_stop_mu remains held");
            CHECK(nvn_vk_pipe_demand_test_start_lock_denials() == denials_before + 1, "denied start increments the monotonic counter once");
            CHECK(atomic_load_explicit(&g_start_denial_logs, memory_order_acquire) == logs_before + 1, "denied start emits one warning");
            CHECK(strstr(g_last_start_denial, "g_stop_mu trylock failed rc=") != NULL && strstr(g_last_start_denial, "denials=1") != NULL, "warning names the failed trylock and cumulative count");
            CHECK(nvn_vk_pipe_demand_worker_count() == 0, "denied start creates no worker");
            nvn_vk_pipe_demand_test_unlock_lifecycle();
            pthread_join(start_thread, NULL);
        } else {
            CHECK(0, "create enabled start contention thread");
            nvn_vk_pipe_demand_test_unlock_lifecycle();
        }
    }
    memset(&g_prog, 0, sizeof g_prog);
    g_prog.sh[0] = (nvn_gpu_shader)(uintptr_t)0x1;
    g_prog.sh[1] = (nvn_gpu_shader)(uintptr_t)0x2;
    nvn_vk_pipe_demand_start();
    CHECK(nvn_vk_pipe_demand_worker_count() == 1, "initial worker is tracked");

    uint8_t idA[32], idC[32], idB[32];
    set_ident(idA, 0xA1); set_ident(idC, 0xC3); set_ident(idB, 0xB2);

    nvn_gpu_pipe_desc a; memset(&a, 0, sizeof a);
    a.st[0].sh = g_prog.sh[0]; a.st[1].sh = g_prog.sh[1]; a.prim = 3;

    nvn_gpu_pipe cached = NULL, out = NULL; char why[128];
    // 闸满且 worker 已出队，提交线程接不回来。等本配方要能直接提档，不依赖预热归还名额。
    pipe_compile_gate_open(1);
    struct pipe_gate_job warm = {.priority = PIPE_WARM};
    CHECK(pipe_compile_gate_enter(warm) == PIPE_WARM, "warm fills gate");
    int k = nvn_vk_pipe_demand_kick(&a, idA, &cached);
    CHECK(k == NVK_DEMAND_PENDING, "first kick PENDING");
    int waiting = 0;
    for (int i = 0; i < 2000 && !waiting; i++) {
        pthread_mutex_lock(&g_gate_mu);
        waiting = g_bg_waiting;
        pthread_mutex_unlock(&g_gate_mu);
        if (!waiting) nanosleep(&(struct timespec){.tv_nsec = 1000000}, NULL);
    }
    CHECK(waiting == 1, "worker queued at compile gate");
    int w = nvn_vk_pipe_demand_wait(&a, idA, 2000, &out, why, sizeof why);
    CHECK(!w && out, "foreground wait promotes worker before warm releases");
    pipe_compile_gate_leave(PIPE_WARM);
    if (w) w = nvn_vk_pipe_demand_wait(&a, idA, 2000, &out, why, sizeof why);
    pipe_compile_gate_open(0);
    CHECK(w == 0 && out != NULL, "wait READY after background build");
    nvn_gpu_pipe hit = NULL;
    CHECK(nvn_gpu_pipe_lookup(&a, &hit) && hit == out, "lookup hits after build");
    CHECK(nvn_vk_pipe_demand_state(&a, idA, &cached) == NVK_DEMAND_READY, "state READY");

    // worker 停在出队前，claim 才接手；键要完全匹配，普通 wait 不能摘队。
    nvn_vk_pipe_demand_test_worker_pause(1);
    uint8_t idS[32]; set_ident(idS, 0x5B);
    nvn_gpu_pipe_desc st = a; st.prim = 5;
    nvn_gpu_pipe sc = NULL;
    CHECK(nvn_vk_pipe_demand_claim(&st, idS, &sc, why, sizeof why) == 1 && !sc && !why[0], "claim returns 1 for an empty queue");
    CHECK(nvn_vk_pipe_demand_kick(&st, idS, &sc) == NVK_DEMAND_PENDING, "claim: kick queues while worker paused");
    CHECK(nvn_vk_pipe_demand_claim(&st, idB, &sc, why, sizeof why) == 1 && !sc && nvn_vk_pipe_demand_pending() == 1,
          "claim returns 1 for a different program identity without consuming the queued job");
    struct nvn_pipe_demand_stats cl0, cl1; nvn_vk_pipe_demand_stats(&cl0);
    CHECK(nvn_vk_pipe_demand_claim(&st, idS, &sc, why, sizeof why) == 0 && sc && !why[0] && g_last_build_worker == 0,
          "claim returns 0 and the submit-thread pipeline when the job is queued");
    nvn_vk_pipe_demand_stats(&cl1);
    CHECK(cl1.claimed == cl0.claimed + 1, "a successful claim counts once in stats.claimed (the on-device proof that claiming ran)");
    CHECK(nvn_vk_pipe_demand_claim(&st, idS, &sc, why, sizeof why) == 1 && !sc,
          "claim returns 1 after the job has already been taken");

    pthread_mutex_lock(&g_mu); g_fail_next = 1; pthread_mutex_unlock(&g_mu);
    uint8_t idFail[32]; set_ident(idFail, 0x5D);
    nvn_gpu_pipe_desc sf = a; sf.prim = 7;
    CHECK(nvn_vk_pipe_demand_kick(&sf, idFail, &sc) == NVK_DEMAND_PENDING, "claim failure: kick queues while worker paused");
    CHECK(nvn_vk_pipe_demand_claim(&sf, idFail, &sc, why, sizeof why) == 2 && !sc && !strcmp(why, "fake compile fail"),
          "claim returns 2 with the driver's error when the build fails");
    CHECK(nvn_vk_pipe_demand_state(&sf, idFail, &sc) == NVK_DEMAND_FAILED, "failed claim publishes failure for other waiters");
    nvn_vk_pipe_demand_stats(&cl0);
    CHECK(cl0.claimed == cl1.claimed, "empty, mismatched and failed claims do not count in stats.claimed");
    pthread_mutex_lock(&g_mu); g_fail_next = 0; g_last_build_worker = -1; pthread_mutex_unlock(&g_mu);

    uint8_t idS0[32]; set_ident(idS0, 0x5C);
    nvn_gpu_pipe_desc st0 = a; st0.prim = 6;
    nvn_gpu_pipe sc0 = NULL;
    CHECK(nvn_vk_pipe_demand_kick(&st0, idS0, &sc0) == NVK_DEMAND_PENDING, "wait: kick queues while worker paused");
    int sw0 = nvn_vk_pipe_demand_wait(&st0, idS0, 20, &sc0, why, sizeof why);
    CHECK(sw0 == 1 && !sc0 && g_last_build_worker == -1 && nvn_vk_pipe_demand_pending() == 1,
          "regular wait times out and leaves the queued job for the worker");
    nvn_vk_pipe_demand_test_worker_pause(0);
    CHECK(nvn_vk_pipe_demand_wait(&st0, idS0, 2000, &sc0, why, sizeof why) == 0 && sc0 && g_last_build_worker == 1,
          "regular wait receives the worker result after unpause");
    // 发布先于 worker 的 pending 递减，等旧任务结清再检查下组 claim 的计数。
    for (uint64_t end = mono_ns() + (uint64_t)HANG_MS * 1000000ull;
         nvn_vk_pipe_demand_pending() != 0 && mono_ns() < end;) {
        struct timespec ts = {0, 1000000L}; nanosleep(&ts, NULL);
    }

    // 并发/锁序回归：worker 连续停住，提交线程连续接手 8 条不同管线。
    pthread_mutex_lock(&g_mu); g_last_build_worker = -1; pthread_mutex_unlock(&g_mu);
    nvn_vk_pipe_demand_test_worker_pause(1);
    int claim_ok = 1;
    for (int i = 0; i < 8; i++) {
        uint8_t idR[32]; set_ident(idR, (uint8_t)(0x70 + i));
        nvn_gpu_pipe_desc sr = a; sr.prim = (uint8_t)(16 + i);
        nvn_gpu_pipe rp = NULL;
        if (nvn_vk_pipe_demand_kick(&sr, idR, &rp) != NVK_DEMAND_PENDING) { claim_ok = 0; break; }
        if (nvn_vk_pipe_demand_claim(&sr, idR, &rp, why, sizeof why) != 0 || !rp || g_last_build_worker != 0) { claim_ok = 0; break; }
    }
    CHECK(claim_ok && nvn_vk_pipe_demand_pending() == 0, "claim: eight queued jobs build on submit and drain pending");
    nvn_vk_pipe_demand_test_worker_pause(0);

    k = nvn_vk_pipe_demand_kick(&a, idA, &cached);
    CHECK(k == NVK_DEMAND_READY && cached == out, "second kick READY from cache");

    // P0 回归：状态/格式相同、仅着色器句柄不同 → 必须各自建，不得串管线
    nvn_gpu_pipe outA = out;
    nvn_gpu_pipe_desc c; memset(&c, 0, sizeof c);
    c.st[0].sh = (nvn_gpu_shader)(uintptr_t)0x11; c.st[1].sh = (nvn_gpu_shader)(uintptr_t)0x22; c.prim = 3;
    int kc = nvn_vk_pipe_demand_kick(&c, idC, &cached);
    CHECK(kc == NVK_DEMAND_PENDING, "diff-shader rename kick must be PENDING (not READY from A)");
    nvn_gpu_pipe outC = NULL;
    int wc = nvn_vk_pipe_demand_wait(&c, idC, 2000, &outC, why, sizeof why);
    CHECK(wc == 0 && outC != NULL, "diff-shader wait READY");
    CHECK(outC != outA, "P0: diff-shader recipe must NOT get A's pipeline object");

    // 后台失败
    pthread_mutex_lock(&g_mu); g_fail_next = 1; g_has_inst = 0; pthread_mutex_unlock(&g_mu);
    nvn_gpu_pipe_desc b; memset(&b, 0, sizeof b); b.st[0].sh = g_prog.sh[0]; b.prim = 4;
    k = nvn_vk_pipe_demand_kick(&b, idB, &cached);
    CHECK(k == NVK_DEMAND_PENDING, "fail-recipe kick PENDING");
    w = nvn_vk_pipe_demand_wait(&b, idB, 2000, &out, why, sizeof why);
    CHECK(w == 2 && out == NULL, "wait FAILED with why");
    CHECK(why[0] != 0, "failure carries why text");

    nvn_vk_pipe_demand_stop();
    CHECK(nvn_vk_pipe_demand_quiescent(), "completed worker is reaped after stop");
    struct nvn_pipe_demand_stats settled;
    nvn_vk_pipe_demand_stats(&settled);
    CHECK(settled.published >= 2, "published stats retain admitted pipeline results");
    CHECK(nvn_vk_pipe_demand_worker_count() == 0, "completed worker count returns to zero");

    check_claim_lifecycle();
    nvn_vk_pipe_demand_start();
    CHECK(nvn_vk_pipe_demand_worker_count() == 1, "new generation owns one worker");
    nvn_gpu_pipe_desc slow; memset(&slow, 0, sizeof slow);
    slow.st[0].sh = (nvn_gpu_shader)(uintptr_t)0x31; slow.prim = 8;
    uint8_t idSlow[32]; set_ident(idSlow, 0xD4);
    pthread_mutex_lock(&g_mu); g_fail_next = 0; g_has_inst = 0; g_gate_hold = 1; g_gate_entered = 0; pthread_mutex_unlock(&g_mu);
    k = nvn_vk_pipe_demand_kick(&slow, idSlow, &cached);
    CHECK(k == NVK_DEMAND_PENDING, "gated build kick PENDING");
    if (!wait_gate_entered(HANG_MS)) {
        CHECK(0, "fake build reaches deterministic gate");
        gate_release(); nvn_vk_pipe_demand_stop(); wait_demand_idle(HANG_MS);
        printf("%s (%d failures, builds=%d)\n", fails ? "RED" : "GREEN", fails, g_build_calls);
        return fails ? 1 : 0;
    }
    CHECK(nvn_vk_pipe_demand_claim(&slow, idSlow, &cached, why, sizeof why) == 1 && !cached && !why[0],
          "claim leaves an already dequeued job with the worker");

    nvn_gpu_pipe_desc queued; memset(&queued, 0, sizeof queued);
    queued.st[0].sh = (nvn_gpu_shader)(uintptr_t)0x32; queued.prim = 9;
    uint8_t idQueued[32]; set_ident(idQueued, 0xD5);
    CHECK(nvn_vk_pipe_demand_kick(&queued, idQueued, &cached) == NVK_DEMAND_PENDING, "second gated job queues behind active build");
    CHECK(nvn_vk_pipe_demand_pending() == 2, "first-use pending = 1 building + 1 queued");

    struct nvn_pipe_demand_stats before, after;
    nvn_vk_pipe_demand_stats(&before);
    CHECK(before.published == 0, "held generation has no published result before stop");
    int lifecycle_lock = nvn_vk_pipe_demand_test_lock_lifecycle();
    CHECK(lifecycle_lock == 0, "test holds lifecycle serialization for busy-stop case");
    const uint64_t busy_before = nvn_vk_pipe_demand_test_stop_busy_returns();
    struct stop_thread_arg busy_arg = {0};
    pthread_t busy_thread;
    int busy_started = pthread_create(&busy_thread, NULL, stop_thread_main, &busy_arg) == 0;
    CHECK(busy_started, "create busy-lifecycle stop thread");
    if (busy_started) {
        // 锁还在测试手里时 stop 就必须返回：排队等锁的实现在这里一直等不到 done
        for (uint64_t end = mono_ns() + (uint64_t)HANG_MS * 1000000ull;
             !atomic_load_explicit(&busy_arg.done, memory_order_acquire) && mono_ns() < end;) {
            struct timespec ts = {0, 1000000L}; nanosleep(&ts, NULL);
        }
        CHECK(atomic_load_explicit(&busy_arg.done, memory_order_acquire), "stop returns while lifecycle serialization is still held");
    }
    if (lifecycle_lock == 0) nvn_vk_pipe_demand_test_unlock_lifecycle();
    if (busy_started) pthread_join(busy_thread, NULL);
    CHECK(nvn_vk_pipe_demand_test_stop_busy_returns() == busy_before + 1, "stop publishes without waiting when lifecycle serialization is busy");
    CHECK(nvn_vk_pipe_demand_kick(&queued, idQueued, &cached) == NVK_DEMAND_NONE, "busy-lifecycle stop closes queue admission");
    CHECK(nvn_vk_pipe_demand_pending() == 1, "stop drops the queued job from first-use pending, the held build stays counted");

    const uint64_t timeouts0 = nvn_vk_pipe_demand_test_stop_timeouts();
    struct stop_thread_arg stop_arg = {0};
    pthread_t stop_thread;
    uint64_t stop_ms;
    if (pthread_create(&stop_thread, NULL, stop_thread_main, &stop_arg) == 0) {
        int lifecycle_busy = wait_lifecycle_busy(HANG_MS);
        CHECK(lifecycle_busy, "first stop holds lifecycle serialization while waiting");
        if (lifecycle_busy) {
            const uint64_t busy0 = nvn_vk_pipe_demand_test_stop_busy_returns(), deny0 = nvn_vk_pipe_demand_test_start_lock_denials();
            nvn_vk_pipe_demand_stop();
            CHECK(nvn_vk_pipe_demand_test_stop_busy_returns() == busy0 + 1, "concurrent stop returns instead of queuing another bounded wait");
            nvn_vk_pipe_demand_start();
            CHECK(nvn_vk_pipe_demand_test_start_lock_denials() == deny0 + 1, "start returns instead of queuing behind stop");
            CHECK(!nvn_vk_pipe_demand_quiescent(), "quiescence is conservatively false while lifecycle serialization is busy");
            CHECK(nvn_vk_pipe_demand_worker_count() == 1, "concurrent lifecycle calls retain the single worker");
        }
        for (uint64_t end = mono_ns() + (uint64_t)HANG_MS * 1000000ull;
             !atomic_load_explicit(&stop_arg.done, memory_order_acquire) && mono_ns() < end;) {
            struct timespec ts = {0, 1000000L}; nanosleep(&ts, NULL);
        }
        CHECK(atomic_load_explicit(&stop_arg.done, memory_order_acquire), "first bounded stop completes while build is held");
        if (!atomic_load_explicit(&stop_arg.done, memory_order_acquire)) gate_release();   // 等待无界的实现：放开 build 才能回收线程，不让测试挂死
        pthread_join(stop_thread, NULL);
        stop_ms = stop_arg.elapsed_ms;
    } else {
        CHECK(0, "create concurrent stop thread");
        uint64_t stop_start = mono_ns();
        nvn_vk_pipe_demand_stop();
        stop_ms = (mono_ns() - stop_start) / 1000000ull;
    }
    // 下沿：有界等待至少等足 500 次 1 ms（定时器不会提前到）。上沿不看墙钟：build 一直被扣住，
    //   stop 能返回本身就说明等待有界；返回的路径必须是「到点未退、保留归属」那一条（超时计数 +1）。
    CHECK(stop_ms >= 450, "bounded stop waits for the build before giving up");
    CHECK(nvn_vk_pipe_demand_test_stop_timeouts() == timeouts0 + 1, "stop stays bounded while build is held (takes the timeout path)");
    printf("held-build stop: %llu ms (reading only)\n", (unsigned long long)stop_ms);
    CHECK(!nvn_vk_pipe_demand_quiescent(), "timed-out stop retains live worker ownership");
    CHECK(nvn_vk_pipe_demand_worker_count() == 1, "timed-out worker remains active");
    int builds_held = g_build_calls;
    nvn_vk_pipe_demand_start();
    CHECK(nvn_vk_pipe_demand_worker_count() == 1, "refused restart does not create a second worker");
    nvn_vk_pipe_demand_stats(&after);
    CHECK(!nvn_vk_pipe_demand_quiescent(), "start cannot replace the live worker");
    CHECK(after.kicked == before.kicked && g_build_calls == builds_held, "refused restart does not reset state or create a worker");
    CHECK(nvn_vk_pipe_demand_kick(&slow, idSlow, &cached) == NVK_DEMAND_NONE, "stop keeps queue admission closed");

    pthread_mutex_lock(&g_mu); g_fail_next = 1; pthread_mutex_unlock(&g_mu);
    gate_release();
    CHECK(wait_demand_idle(HANG_MS), "late worker completion is joined before close/restart");
    CHECK(nvn_vk_pipe_demand_pending() == 0, "first-use pending returns to zero after the held build finishes");
    pthread_mutex_lock(&g_mu); int builds_after_stop = g_build_calls; pthread_mutex_unlock(&g_mu);
    CHECK(builds_after_stop == builds_held, "busy-lifecycle stop discards queued work behind active build");
    CHECK(nvn_vk_pipe_demand_worker_count() == 0, "reaped worker count returns to zero");
    nvn_vk_pipe_demand_stats(&after);
    CHECK(after.published == before.published, "stopped generation does not increment published stats");
    CHECK(nvn_vk_pipe_demand_state(&slow, idSlow, &cached) == NVK_DEMAND_NONE, "stopped generation does not publish late result");
    nvn_vk_pipe_demand_stop();
    nvn_vk_pipe_demand_start();
    CHECK(nvn_vk_pipe_demand_worker_count() == 1, "restarted generation owns one worker");
    nvn_gpu_pipe_desc next; memset(&next, 0, sizeof next);
    next.st[0].sh = (nvn_gpu_shader)(uintptr_t)0x41; next.prim = 9;
    uint8_t idNext[32]; set_ident(idNext, 0xE5);
    pthread_mutex_lock(&g_mu); g_fail_next = 0; pthread_mutex_unlock(&g_mu);
    CHECK(nvn_vk_pipe_demand_kick(&next, idNext, &cached) == NVK_DEMAND_PENDING, "restart after reap accepts new work");
    CHECK(nvn_vk_pipe_demand_wait(&next, idNext, 2000, &out, why, sizeof why) == 0 && out != NULL, "restarted generation builds successfully");
    check_cold_pair();
    {   // cache_control 非阻塞直出正控与 cold_kick 旁路负控
        nvn_gpu_pipe_desc cp; memset(&cp, 0, sizeof cp);
        cp.st[0].sh = (nvn_gpu_shader)(uintptr_t)0x51; cp.prim = 4;
        uint8_t idC[32], shaC[32]; set_ident(idC, 0xF1); set_ident(shaC, 0xF2);
        struct nvn_pipe_demand_stats s0, s1;
        nvn_vk_pipe_demand_stats(&s0);
        pthread_mutex_lock(&g_mu);
        g_try_cached_enable = 1;
        g_try_cached_pipe = (nvn_gpu_pipe)(uintptr_t)0xCAFE;
        int c0 = g_try_cached_calls;
        int b0 = g_build_calls;
        pthread_mutex_unlock(&g_mu);
        nvn_gpu_pipe got_c = NULL;
        CHECK(nvn_vk_pipe_demand_kick(&cp, idC, &got_c) == NVK_DEMAND_READY && got_c == (nvn_gpu_pipe)(uintptr_t)0xCAFE,
              "try_cached hit returns READY immediately without background kick");
        nvn_vk_pipe_demand_stats(&s1);
        CHECK(s1.kicked == s0.kicked && s1.cache_hits == s0.cache_hits + 1 && g_build_calls == b0 && g_try_cached_calls == c0 + 1,
              "try_cached hit increments cache_hits and does not wake worker");
        int c_before_cold = g_try_cached_calls;
        nvn_gpu_pipe got_cold = NULL;
        CHECK(nvn_vk_pipe_demand_cold_kick(&cp, idC, shaC, &got_cold) == NVK_DEMAND_PENDING && !got_cold,
              "cold_kick bypasses foreground try_cached probe");
        CHECK(g_try_cached_calls == c_before_cold, "cold_kick does not invoke nvn_vk_pipe_try_cached");
        pthread_mutex_lock(&g_mu); g_try_cached_enable = 0; g_try_cached_pipe = NULL; pthread_mutex_unlock(&g_mu);
    }
    {   // 在途合并后置探测：同配方未命中进后台、编译完成前连续 kick N 次，try_cached 只调 1 次且 dedup 涨 N-1
        nvn_gpu_pipe_desc dd; memset(&dd, 0, sizeof dd);
        dd.st[0].sh = (nvn_gpu_shader)(uintptr_t)0x52; dd.prim = 5;
        uint8_t idD[32]; set_ident(idD, 0xF3);
        pthread_mutex_lock(&g_mu);
        g_try_cached_enable = 0; g_try_cached_pipe = NULL;
        g_has_inst = 0; g_fail_next = 0;
        g_gate_hold = 1; g_gate_entered = 0;
        int c0 = g_try_cached_calls;
        pthread_mutex_unlock(&g_mu);
        struct nvn_pipe_demand_stats s0, s1;
        nvn_vk_pipe_demand_stats(&s0);
        nvn_gpu_pipe p = NULL;
        CHECK(nvn_vk_pipe_demand_kick(&dd, idD, &p) == NVK_DEMAND_PENDING && !p,
              "dedup-probe: first miss queues background build");
        CHECK(wait_gate_entered(HANG_MS), "dedup-probe: background worker enters build gate");
        const int extra = 5;
        for (int i = 0; i < extra; i++) {
            p = (nvn_gpu_pipe)(uintptr_t)0x1;
            CHECK(nvn_vk_pipe_demand_kick(&dd, idD, &p) == NVK_DEMAND_PENDING && !p,
                  "dedup-probe: repeat kick while in-flight stays PENDING");
        }
        pthread_mutex_lock(&g_mu); int c1 = g_try_cached_calls; pthread_mutex_unlock(&g_mu);
        nvn_vk_pipe_demand_stats(&s1);
        CHECK(c1 == c0 + 1, "dedup-probe: try_cached invoked only once across N kicks");
        CHECK(s1.kicked == s0.kicked + 1, "dedup-probe: kicked increments only once");
        CHECK(s1.dedup == s0.dedup + (uint64_t)extra, "dedup-probe: dedup increments by N-1");
        gate_release();
        CHECK(nvn_vk_pipe_demand_wait(&dd, idD, 2000, &p, why, sizeof why) == 0 && p != NULL,
              "dedup-probe: background build completes cleanly after gate release");
    }
    {   // BUILDER 在 g_life_mu 锁外探测命中时：并发 follower 不阻塞、不重复探测，命中后正确发布并唤醒等待者
        nvn_gpu_pipe_desc ph; memset(&ph, 0, sizeof ph);
        ph.st[0].sh = (nvn_gpu_shader)(uintptr_t)0x53; ph.prim = 6;
        uint8_t idH[32]; set_ident(idH, 0xF4);
        pthread_mutex_lock(&g_mu);
        g_try_cached_enable = 1;
        g_try_cached_pipe = (nvn_gpu_pipe)(uintptr_t)0xBEEF;
        g_has_inst = 0;
        g_probe_hold = 1; g_probe_entered = 0;
        int c0 = g_try_cached_calls, b0 = g_build_calls;
        pthread_mutex_unlock(&g_mu);
        struct nvn_pipe_demand_stats s0, s1;
        nvn_vk_pipe_demand_stats(&s0);
        struct kick_thread_arg karg = { .desc = &ph, .ident = idH };
        pthread_t kth;
        int k_started = pthread_create(&kth, NULL, kick_thread_main, &karg) == 0;
        CHECK(k_started, "concurrent-probe-hit: create builder kick thread");
        if (k_started) {
            CHECK(wait_probe_entered(HANG_MS), "concurrent-probe-hit: builder reaches try_cached gate");
            // 锁外探测：同配方并发 kick 必须立即以 FOLLOW/dedup 返回（若锁内探测会在此死锁）
            struct kick_thread_arg farg = { .desc = &ph, .ident = idH };
            pthread_t fth;
            int f_started = pthread_create(&fth, NULL, kick_thread_main, &farg) == 0;
            CHECK(f_started, "concurrent-probe-hit: create follower kick thread");
            if (f_started) {
                for (uint64_t end = mono_ns() + 1000000000ull;
                     !atomic_load_explicit(&farg.done, memory_order_acquire) && mono_ns() < end;) {
                    struct timespec ts = {0, 1000000L}; nanosleep(&ts, NULL);
                }
                CHECK(atomic_load_explicit(&farg.done, memory_order_acquire),
                      "concurrent-probe-hit: follower kick does not block while builder probes");
                if (!atomic_load_explicit(&farg.done, memory_order_acquire)) probe_release();
                pthread_join(fth, NULL);
                CHECK(farg.rc == NVK_DEMAND_PENDING && !farg.pipe,
                      "concurrent-probe-hit: follower sees PENDING during in-flight probe");
            }
            struct wait_thread_arg warg = { .desc = &ph, .ident = idH, .wait_ms = 5000 };
            pthread_t wth;
            int w_started = pthread_create(&wth, NULL, wait_thread_main, &warg) == 0;
            CHECK(w_started, "concurrent-probe-hit: create waiter thread");
            struct timespec settle = {0, 5000000L}; nanosleep(&settle, NULL);
            probe_release();
            pthread_join(kth, NULL);
            if (w_started) pthread_join(wth, NULL);
            CHECK(karg.rc == NVK_DEMAND_READY && karg.pipe == (nvn_gpu_pipe)(uintptr_t)0xBEEF,
                  "concurrent-probe-hit: builder returns READY with cached pipe");
            if (w_started) {
                CHECK(warg.rc == 0 && warg.pipe == (nvn_gpu_pipe)(uintptr_t)0xBEEF,
                      "concurrent-probe-hit: concurrent waiter wakes with published cached pipe");
            }
            // 已发布 READY 后再 kick，从待定表直出且不重复调 try_cached
            nvn_gpu_pipe again = NULL;
            CHECK(nvn_vk_pipe_demand_kick(&ph, idH, &again) == NVK_DEMAND_READY && again == (nvn_gpu_pipe)(uintptr_t)0xBEEF,
                  "concurrent-probe-hit: subsequent kick hits published READY entry");
            pthread_mutex_lock(&g_mu); int c1 = g_try_cached_calls, b1 = g_build_calls; pthread_mutex_unlock(&g_mu);
            nvn_vk_pipe_demand_stats(&s1);
            CHECK(c1 == c0 + 1 && b1 == b0, "concurrent-probe-hit: single try_cached call and zero background builds");
            CHECK(s1.cache_hits == s0.cache_hits + 1 && s1.dedup >= s0.dedup + 1,
                  "concurrent-probe-hit: cache_hits +1 and follower counted as dedup");
        }
        pthread_mutex_lock(&g_mu); g_try_cached_enable = 0; g_try_cached_pipe = NULL; g_probe_hold = 0; pthread_mutex_unlock(&g_mu);
    }
    check_urgent_workers();
    nvn_vk_pipe_demand_stop();
    CHECK(nvn_vk_pipe_demand_quiescent(), "final stop leaves no joinable worker");
    CHECK(nvn_vk_pipe_demand_worker_count() == 0, "final stop leaves no active worker");
    printf("%s (%d failures, builds=%d)\n", fails ? "RED" : "GREEN", fails, g_build_calls);
    return fails ? 1 : 0;
}
