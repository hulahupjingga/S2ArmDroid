// 首用管线后台构建（安卓新回放层）。合同见 nvn_vk_pipe_demand.h。
#include "nvn_vk_pipe_demand.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#include "nvn_pipe_pend.h"
#include "nvn_vk_thread.h"   // 会进驱动编译器的线程显式开大栈
#include "nvn_plat.h"     // nvn_plat_flag（debug.s2a.*）
#include "rp_shader.h"    // rp_shader_prog_borrow/return / struct rp_prog
#include "nvn_plat.h"     // 已有；nvn_plat_log / nvn_plat_flag
// 弱引用 s2a_fu_rt_reset（nvn_first_use.c 提供；android/tools/nvn_vk_pipe_demand_test.sh 不链它）
// 弱引用 nvn_vk_pipe_try_cached（backend_vulkan.c 提供；android/tools/nvn_vk_pipe_demand_test.sh 与 nvk_pipe_async_draw_test.sh 可不链后端）
void s2a_fu_rt_reset(void) __attribute__((weak));   // 首用 fresh/seen 历史清表（nvn_first_use.c；弱引用，宿主缺实现就跳过）
int nvn_vk_pipe_try_cached(const nvn_gpu_pipe_desc *d, const uint8_t identity[32], nvn_gpu_pipe *out) __attribute__((weak));
// 弱引用 s2a_compile_worker_recommended_slots（direct/compile_worker.c 提供。真构建必有：与本文件同在 LinkSources.cmake 的 nvk 清单，安卓 s2arm_android 与鸿蒙直连后端都整份链；仅为 nvn_vk_pipe_demand_test / nvk_pipe_async_draw_test 等宿主单测，缺了按 1 条）
unsigned s2a_compile_worker_recommended_slots(void) __attribute__((weak));   // 大核数 − 1（按 CPU 容量档，上限 8），与推演取库线程同一个槽数

#define DEM_MAX NVK_PP_MAX
#define DEM_STAGES 5
#define NVK_DEMAND_MAX_WORKERS 4

enum { DEM_Q_NONE = 0, DEM_Q_NORMAL = 1, DEM_Q_URGENT = 2 };   // 任务在哪条队（g_q_mu 下读写）

// 待定键：管线描述（阶段着色器句柄置空）＋ 程序内容身份。必须带身份，见头文件「关键」。
struct dem_key {
    nvn_gpu_pipe_desc desc;
    uint8_t ident[32], variant_sha[32];
};
struct dem_job {
    int used;
    nvn_gpu_pipe_desc desc;   // st[].sh 置空；后台线程用借到的程序填
    uint8_t ident[32];
    uint8_t stagemask, cold;
    uint8_t variant_sha[32];
    uint64_t gen;             // 入队时的会话代号：停局后迟到的结果按它丢弃
    uint64_t key_hash;        // 偷活扫描的预筛：哈希不符不必还原整条 dem_key
    uint8_t qstate;           // DEM_Q_*
};
struct dem_worker {
    pthread_t th;
    _Atomic int active;       // 1 = 已创建、尚未 pthread_join
    _Atomic int done;         // 1 = 线程主体即将返回
};

static nvk_pp g_pp;
static _Atomic int g_pp_init;
static _Atomic int g_running, g_accepting, g_stop;
static _Atomic int g_steal_active;   // 在 g_q_mu 下接管，构建和结果交接完成后才释放会话归属
#if defined(S2A_NVN_PIPE_DEMAND_TEST)
static _Atomic int g_workers;
static _Atomic int g_test_workers;
static _Atomic int g_test_after_build_ms;
#endif
static struct dem_worker g_w[NVK_DEMAND_MAX_WORKERS];
static pthread_mutex_t g_q_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_q_cv = PTHREAD_COND_INITIALIZER;
static pthread_mutex_t g_life_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_stop_mu = PTHREAD_MUTEX_INITIALIZER;
static int q[DEM_MAX], qh, qn;      // 普通队
static int uq[DEM_MAX], uqh, uqn;   // 优先队（急活）：worker 先取这里
// 首遇在编（s2a_warm_progress 的 pending_first）：已入队（uqn + qn）＋ worker / 提交线程正在建的活。入队 +1、建完 −1、
//   停局丢弃队列时减去丢掉的条数；改队长的地方都在 g_q_mu 下同步改它，读的一侧只读这个原子量（任何线程、不取锁）
static _Atomic long g_pend;
static _Atomic uint64_t g_urgent_ups;
static struct dem_job g_jobs[DEM_MAX];
static struct nvn_pipe_demand_stats g_st;   // 原子累加
static _Atomic uint64_t g_start_lock_denials;
// 停局走了哪条路（只计数，供宿主测试按事件判，不按墙钟）：
//   busy = 另一个 stop 正持着生命周期锁，本次只关入口；timeout = 等待到点，仍有 worker 或偷活在途
static _Atomic uint64_t g_stop_busy_returns, g_stop_timeouts;
#if defined(S2A_NVN_PIPE_DEMAND_TEST)
static _Atomic int g_test_on = -1;
static _Atomic int g_test_worker_pause;
void nvn_vk_pipe_demand_test_worker_pause(int on) { atomic_store_explicit(&g_test_worker_pause, on != 0, memory_order_release); }
#endif
// 会话代号：每次 start / stop 加一。迟到的结果不会发布进下一局的待定表。
static _Atomic uint64_t g_gen;
static _Atomic int g_fu_reflection;
int nvk_fu_reflect_on(void) { return atomic_load_explicit(&g_fu_reflection, memory_order_relaxed); }
static int dem_gen_live(uint64_t gen) { return atomic_load_explicit(&g_gen, memory_order_acquire) == gen; }
// 一笔活结束（建成 / 失败）：先从首遇在编计数里减掉，再发布。等方从发布醒来时计数已不含这笔；
//   原先 worker / 提交线程在 dem_build 返回后才减，等方能读到「已建成但还在编」（12-17 门禁 ASan 遍读到 1）
static void dem_publish(uint64_t gen, int h, void *obj, int code, const char *why) {
    atomic_fetch_sub_explicit(&g_pend, 1, memory_order_release);
    pthread_mutex_lock(&g_life_mu);   // start 在这把锁下换代 + reset：判代号与发布之间不会插进换代
    if (atomic_load_explicit(&g_accepting, memory_order_acquire) && dem_gen_live(gen)) {
        nvk_pp_publish(&g_pp, h, obj, code, why);
        __atomic_fetch_add(&g_st.published, 1, __ATOMIC_RELAXED);
    }
    pthread_mutex_unlock(&g_life_mu);
}

static int dem_eq(const void *a, const void *b) { return memcmp(a, b, sizeof(struct dem_key)) == 0; }
static uint64_t dem_hash(const struct dem_key *k) {
    const uint8_t *p = (const uint8_t *)k; uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < sizeof *k; i++) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

int nvn_vk_pipe_demand_on(void) {
#if defined(S2A_NVN_PIPE_DEMAND_TEST)
    int test_on = atomic_load_explicit(&g_test_on, memory_order_acquire);
    if (test_on >= 0) return test_on;
#endif
    static int v = -1;
    if (v < 0) v = nvn_plat_flag("nvk_pipe_async", 1) ? 1 : 0;   // 缺省开（同 iOS）：首遇管线后台建、有界等待，玩家不因同步建管线卡帧
    return v;
}
uint32_t nvk_fu_item_ms(void)   { static int v = -2; if (v == -2) v = nvn_plat_flag("fu_item_ms", 2000); return v > 0 ? (uint32_t)v : 0; }
uint32_t nvk_fu_frame_ms(void)  { static int v = -2; if (v == -2) v = nvn_plat_flag("fu_frame_ms", 100); return v > 0 ? (uint32_t)v : 0; }
uint32_t nvk_fu_unsafe_ms(void) { static int v = -2; if (v == -2) v = nvn_plat_flag("fu_unsafe_ms", 10000); return v > 0 ? (uint32_t)v : 0; }

static int dem_want_workers(void) {
    int n = 0;
#if defined(S2A_NVN_PIPE_DEMAND_TEST)
    n = atomic_load_explicit(&g_test_workers, memory_order_acquire);
#endif
    // 缺省条数 = 推演取库 / 现编的槽数（大核数 − 1，上限 NVK_DEMAND_MAX_WORKERS）：首遇推演一次踢出一批管线，单条后台建时整批串行，
    //   提交线程最后还是要接手。只占提交本来就停着等的那段时间（站定段没有首遇，后台线程全闲）。debug.s2a.nvk_pipe_workers 显式给值照旧优先
    if (n <= 0) n = nvn_plat_flag("nvk_pipe_workers", s2a_compile_worker_recommended_slots ? (int)s2a_compile_worker_recommended_slots() : 1);
    return n < 1 ? 1 : (n > NVK_DEMAND_MAX_WORKERS ? NVK_DEMAND_MAX_WORKERS : n);
}

// 环形队（g_q_mu 下）：尾插、头取、按句柄摘出（摘出后保持其余顺序）
static void q_push_locked(int *ring, int *head, int *len, int h) { ring[(*head + *len) % DEM_MAX] = h; (*len)++; }
static int q_pop_locked(int *ring, int *head, int *len) { int h = ring[*head]; *head = (*head + 1) % DEM_MAX; (*len)--; return h; }
static void q_cut_locked(int *ring, int head, int *len, int k) {
    for (int m = k; m < *len - 1; m++) ring[(head + m) % DEM_MAX] = ring[(head + m + 1) % DEM_MAX];
    (*len)--;
}
static int q_remove_locked(int *ring, int head, int *len, int h) {
    for (int k = 0; k < *len; k++) if (ring[(head + k) % DEM_MAX] == h) { q_cut_locked(ring, head, len, k); return 1; }
    return 0;
}
static void q_drop_all_locked(void) {   // 停局 / 换局：两条队未开工的活全丢
    atomic_fetch_sub_explicit(&g_pend, (long)(uqn + qn), memory_order_relaxed);
    for (int k = 0; k < uqn; k++) g_jobs[uq[(uqh + k) % DEM_MAX]].qstate = DEM_Q_NONE;
    for (int k = 0; k < qn; k++) g_jobs[q[(qh + k) % DEM_MAX]].qstate = DEM_Q_NONE;
    uqn = qn = 0;
}

static void dem_key(const nvn_gpu_pipe_desc *d, const uint8_t ident[32], struct dem_key *k) {
    memset(k, 0, sizeof *k);
    k->desc = *d;
    for (int st = 0; st < DEM_STAGES; st++) k->desc.st[st].sh = NULL;
    memcpy(k->ident, ident, 32);
}

static int dem_build_fail(uint64_t gen, int h, int code, const char *message, char *why, size_t why_cap) {
    __atomic_fetch_add(&g_st.failed, 1, __ATOMIC_RELAXED);
    dem_publish(gen, h, NULL, code, message);
    if (why && why_cap) snprintf(why, why_cap, "%s", message);
    return 2;
}

static int dem_build(int h, nvn_gpu_pipe *out, char *why, size_t why_cap) {
    struct dem_job j = g_jobs[h];   // 入队前写好，取到后独占读
    g_jobs[h].used = 0;
    if (!dem_gen_live(j.gen)) { atomic_fetch_sub_explicit(&g_pend, 1, memory_order_release); return 2; }   // 上一局的活：不建、不发布
    const struct rp_prog *prog = NULL;
    int br = rp_shader_prog_borrow(j.ident, &prog);
    if (br == 0) {
        return dem_build_fail(j.gen, h, NVN_GPU_E_COMPILE, "程序还没发布（借用失败；下一笔现场建）", why, why_cap);
    }
    if (br < 0 || !prog) {
        return dem_build_fail(j.gen, h, NVN_GPU_E_STOPPED, "程序借用不可用（停局 / 借用表满）", why, why_cap);
    }
    if (j.cold && (!prog->cold || memcmp(prog->cold->variant_sha, j.variant_sha, sizeof j.variant_sha))) {
        rp_shader_prog_return(j.ident);
        return dem_build_fail(j.gen, h, NVN_GPU_E_COMPILE, "cold fragment identity changed", why, why_cap);
    }
    nvn_gpu_pipe_desc pd = j.desc;
    for (int st = 0; st < DEM_STAGES; st++) pd.st[st].sh = (j.stagemask >> st & 1u) ? prog->sh[st] : NULL;
    if (j.cold) pd.st[NVN_GPU_SH_FS].sh = prog->cold->fragment;
    nvn_gpu_pipe pipe = NULL;
    nvn_gpu_err err = {0};
    nvn_gpu_rc r = nvn_gpu_pipe_get(&pd, NVN_GPU_PIPE_SYNC, &pipe, &err);
    rp_shader_prog_return(j.ident);
    if (nvn_gpu_ok(r) && pipe) {
        __atomic_fetch_add(&g_st.built, 1, __ATOMIC_RELAXED);
        dem_publish(j.gen, h, pipe, 0, NULL);
        if (out) *out = pipe;
        return 0;
    }
    return dem_build_fail(j.gen, h, r.code ? r.code : NVN_GPU_E_COMPILE,
                          err.why[0] ? err.why : "后台建管线失败", why, why_cap);
}

struct dem_worker_arg { struct dem_worker *w; uint64_t gen; };
static struct dem_worker_arg g_warg[NVK_DEMAND_MAX_WORKERS];

// 弱引用 s2a_capacity_child（capacity_affinity.cpp 提供。安卓真构建必有：同进 s2arm_android（host 清单）；鸿蒙按平台不带：鸿蒙不改亲和（只有调试开关 DEBUG_S2A_PIN 会改），没有要放回的窄掩码；仅为 nvn_vk_pipe_demand_test / pipe-cache-ctl 等宿主单测）
void s2a_capacity_child(void) __attribute__((weak));
static void *dem_main(void *arg) {
    if (s2a_capacity_child) s2a_capacity_child();   // 起线程的是收窄过的角色线程，先放回宽掩码（同 peek_fetch_main）
    nvk_pipe_demand_worker_enter();
    struct dem_worker *w = ((struct dem_worker_arg *)arg)->w;
    const uint64_t mine = ((struct dem_worker_arg *)arg)->gen;
    for (;;) {
        pthread_mutex_lock(&g_q_mu);
        while (uqn + qn == 0 && !atomic_load_explicit(&g_stop, memory_order_acquire) && dem_gen_live(mine)) pthread_cond_wait(&g_q_cv, &g_q_mu);
        if (!dem_gen_live(mine) || (atomic_load_explicit(&g_stop, memory_order_acquire) && uqn + qn == 0)) { pthread_mutex_unlock(&g_q_mu); break; }
#if defined(S2A_NVN_PIPE_DEMAND_TEST)
        while (atomic_load_explicit(&g_test_worker_pause, memory_order_acquire) && dem_gen_live(mine) &&
               !atomic_load_explicit(&g_stop, memory_order_acquire)) {
            pthread_mutex_unlock(&g_q_mu);
            struct timespec ts = {0, 1000000L}; nanosleep(&ts, NULL);
            pthread_mutex_lock(&g_q_mu);
        }
        if (uqn + qn == 0) { pthread_mutex_unlock(&g_q_mu); continue; }
#endif
        int h = uqn > 0 ? q_pop_locked(uq, &uqh, &uqn) : q_pop_locked(q, &qh, &qn);
        g_jobs[h].qstate = DEM_Q_NONE;
        pthread_mutex_unlock(&g_q_mu);
        dem_build(h, NULL, NULL, 0);   // 在编计数在 dem_build 里（发布前）减
#if defined(S2A_NVN_PIPE_DEMAND_TEST)
        { int ms = atomic_load_explicit(&g_test_after_build_ms, memory_order_acquire);
          if (ms > 0) { struct timespec ts = {ms / 1000, (long)(ms % 1000) * 1000000L}; nanosleep(&ts, NULL); } }
#endif
    }
#if defined(S2A_NVN_PIPE_DEMAND_TEST)
    atomic_fetch_sub_explicit(&g_workers, 1, memory_order_release);
#endif
    atomic_store_explicit(&w->done, 1, memory_order_release);
    return NULL;
}

static int dem_all_workers_done(void) {
    for (int i = 0; i < NVK_DEMAND_MAX_WORKERS; i++)
        if (atomic_load_explicit(&g_w[i].active, memory_order_acquire) && !atomic_load_explicit(&g_w[i].done, memory_order_acquire)) return 0;
    return 1;
}

// 回收已退出的 worker；全部回收完才清 g_running（滞留的 worker 保持 joinable，下次再收）
static void dem_reap_locked(void) {
    if (!atomic_load_explicit(&g_running, memory_order_acquire)) return;
    int left = 0;
    for (int i = 0; i < NVK_DEMAND_MAX_WORKERS; i++) {
        if (!atomic_load_explicit(&g_w[i].active, memory_order_acquire)) continue;
        if (atomic_load_explicit(&g_w[i].done, memory_order_acquire) && pthread_join(g_w[i].th, NULL) == 0) {
            atomic_store_explicit(&g_w[i].active, 0, memory_order_release);
            atomic_store_explicit(&g_w[i].done, 0, memory_order_release);
            continue;
        }
        left = 1;
    }
    if (!left) atomic_store_explicit(&g_running, 0, memory_order_release);
}

void nvn_vk_pipe_demand_start(void) {
    if (!nvn_vk_pipe_demand_on()) return;
    int lock_rc = pthread_mutex_trylock(&g_stop_mu);
    if (lock_rc != 0) {
        uint64_t denials = atomic_fetch_add_explicit(&g_start_lock_denials, 1, memory_order_relaxed) + 1;
        char msg[160];
        snprintf(msg, sizeof msg, "nvn_vk_pipe_demand_start skipped: g_stop_mu trylock failed rc=%d denials=%llu",
                 lock_rc, (unsigned long long)denials);
        nvn_plat_log(NVN_PLAT_LOG_WARN, "pipe-demand", msg);
        return;
    }
    pthread_mutex_lock(&g_life_mu);
    dem_reap_locked();
    // 停局有界等待超时后，若 claim 计数尚未归零，紧接着的 start() 直接返回。
    // 本局不会再启动后台 worker，后续绘制回退同步构建。
    if (atomic_load_explicit(&g_running, memory_order_acquire) ||
        atomic_load_explicit(&g_steal_active, memory_order_acquire) != 0) {
        pthread_mutex_unlock(&g_life_mu);
        pthread_mutex_unlock(&g_stop_mu);
        return;
    }
    const uint64_t gen = atomic_fetch_add_explicit(&g_gen, 1, memory_order_acq_rel) + 1;
    if (!atomic_load_explicit(&g_pp_init, memory_order_acquire)) { nvk_pp_init(&g_pp, sizeof(struct dem_key)); atomic_store_explicit(&g_pp_init, 1, memory_order_release); }
    else nvk_pp_reset(&g_pp);
    if (s2a_fu_rt_reset) s2a_fu_rt_reset();   // 跨会话：清 fresh/seen 历史，别依赖帧号单调
    memset(&g_st, 0, sizeof g_st);
    atomic_store_explicit(&g_urgent_ups, 0, memory_order_relaxed);
    pthread_mutex_lock(&g_q_mu);
    q_drop_all_locked();
    uqh = qh = 0;
    memset(g_jobs, 0, sizeof g_jobs);
    pthread_mutex_unlock(&g_q_mu);
    atomic_store_explicit(&g_stop, 0, memory_order_release);
    atomic_store_explicit(&g_accepting, 0, memory_order_release);
#if defined(S2A_NVN_PIPE_DEMAND_TEST)
    atomic_store_explicit(&g_test_worker_pause, 0, memory_order_release);
#endif
    atomic_store_explicit(&g_fu_reflection, nvn_plat_flag("nvk_fu_reflect_safe", 1) == 1, memory_order_relaxed);
    const int want = dem_want_workers();
    int started = 0;
    for (int i = 0; i < want; i++) {
        g_warg[i] = (struct dem_worker_arg){ &g_w[i], gen };
        atomic_store_explicit(&g_w[i].done, 0, memory_order_release);
        atomic_store_explicit(&g_w[i].active, 1, memory_order_release);
#if defined(S2A_NVN_PIPE_DEMAND_TEST)
        atomic_fetch_add_explicit(&g_workers, 1, memory_order_release);
#endif
        if (nvk_driver_thread_create(&g_w[i].th, dem_main, &g_warg[i], 0) != 0) {   // 按需建管线：会进驱动编译器
            atomic_store_explicit(&g_w[i].active, 0, memory_order_release);
#if defined(S2A_NVN_PIPE_DEMAND_TEST)
            atomic_fetch_sub_explicit(&g_workers, 1, memory_order_release);
#endif
            break;   // 建了几条用几条
        }
        started++;
    }
    if (started == 0) {
        atomic_store_explicit(&g_stop, 1, memory_order_release);
        pthread_mutex_unlock(&g_life_mu);
        pthread_mutex_unlock(&g_stop_mu);
        return;
    }
    atomic_store_explicit(&g_running, 1, memory_order_release);
    atomic_store_explicit(&g_accepting, 1, memory_order_release);
    pthread_mutex_unlock(&g_life_mu);
    pthread_mutex_unlock(&g_stop_mu);
}

void nvn_vk_pipe_demand_stop(void) {
    int owns_wait = pthread_mutex_trylock(&g_stop_mu) == 0;
    pthread_mutex_lock(&g_life_mu);
    pthread_mutex_lock(&g_q_mu);
    atomic_store_explicit(&g_accepting, 0, memory_order_release);
    atomic_store_explicit(&g_stop, 1, memory_order_release);
    atomic_fetch_add_explicit(&g_gen, 1, memory_order_acq_rel);
    q_drop_all_locked();   // 丢弃两条队里尚未开工的活；已取走的活保留会话归属
    pthread_cond_broadcast(&g_q_cv);
    pthread_mutex_unlock(&g_q_mu);
    int running = atomic_load_explicit(&g_running, memory_order_acquire);
    pthread_mutex_unlock(&g_life_mu);
    if (!owns_wait) { atomic_fetch_add_explicit(&g_stop_busy_returns, 1, memory_order_relaxed); return; }
    // 停局与偷活在队列锁下交接；入口关闭后只需等已取走的活完成。
    int done = 0;
    for (int i = 0; i < 500; i++) {
        if ((!running || dem_all_workers_done()) &&
            atomic_load_explicit(&g_steal_active, memory_order_acquire) == 0) { done = 1; break; }
        struct timespec ts = {0, 1000000L}; nanosleep(&ts, NULL);
    }
    pthread_mutex_lock(&g_life_mu);
    dem_reap_locked();   // 到点也先收已退出的那几条，滞留的留到下次
    pthread_mutex_unlock(&g_life_mu);
    if (!done) atomic_fetch_add_explicit(&g_stop_timeouts, 1, memory_order_relaxed);
    pthread_mutex_unlock(&g_stop_mu);
}

int nvn_vk_pipe_demand_quiescent(void) {
    if (pthread_mutex_trylock(&g_stop_mu) != 0) return 0;
    if (pthread_mutex_trylock(&g_life_mu) != 0) {
        pthread_mutex_unlock(&g_stop_mu);
        return 0;
    }
    dem_reap_locked();
    int idle = !atomic_load_explicit(&g_running, memory_order_acquire) &&
               atomic_load_explicit(&g_steal_active, memory_order_acquire) == 0;
    pthread_mutex_unlock(&g_life_mu);
    pthread_mutex_unlock(&g_stop_mu);
    return idle;
}

#if defined(S2A_NVN_PIPE_DEMAND_TEST)
int nvn_vk_pipe_demand_worker_count(void) {
    return atomic_load_explicit(&g_workers, memory_order_acquire);
}

uint64_t nvn_vk_pipe_demand_test_start_lock_denials(void) {
    return atomic_load_explicit(&g_start_lock_denials, memory_order_acquire);
}

uint64_t nvn_vk_pipe_demand_test_stop_busy_returns(void) {
    return atomic_load_explicit(&g_stop_busy_returns, memory_order_acquire);
}

uint64_t nvn_vk_pipe_demand_test_stop_timeouts(void) {
    return atomic_load_explicit(&g_stop_timeouts, memory_order_acquire);
}

void nvn_vk_pipe_demand_test_set_on(int on) {
    atomic_store_explicit(&g_test_on, on ? 1 : 0, memory_order_release);
}

void nvn_vk_pipe_demand_test_set_after_build_ms(int ms) { atomic_store_explicit(&g_test_after_build_ms, ms, memory_order_release); }
void nvn_vk_pipe_demand_test_set_workers(int n) {
    atomic_store_explicit(&g_test_workers, n, memory_order_release);
}

int nvn_vk_pipe_demand_test_lifecycle_busy(void) {
    if (pthread_mutex_trylock(&g_stop_mu) != 0) return 1;
    pthread_mutex_unlock(&g_stop_mu);
    return 0;
}

int nvn_vk_pipe_demand_test_lock_lifecycle(void) {
    return pthread_mutex_lock(&g_stop_mu);
}

void nvn_vk_pipe_demand_test_unlock_lifecycle(void) {
    pthread_mutex_unlock(&g_stop_mu);
}
#endif

static int dem_kick(const nvn_gpu_pipe_desc *d, const uint8_t prog_identity[32],
                    const uint8_t *variant_sha, nvn_gpu_pipe *cached, int urgent, int try_cached, int *fresh) {
    if (cached) *cached = NULL;
    if (fresh) *fresh = 0;
    urgent = urgent && !variant_sha;   // 冷片段变体从不进优先队
    if (!d || !prog_identity) return NVK_DEMAND_NONE;
    if (nvn_gpu_pipe_lookup(d, cached)) return NVK_DEMAND_READY;
    if (!nvn_vk_pipe_demand_on()) return NVK_DEMAND_NONE;
    pthread_mutex_lock(&g_life_mu);
    if (!atomic_load_explicit(&g_accepting, memory_order_acquire) ||
        !atomic_load_explicit(&g_running, memory_order_acquire)) {
        pthread_mutex_unlock(&g_life_mu);
        return NVK_DEMAND_NONE;
    }

    // 只产生 VS/FS/GS：带 TCS/TES 的描述本层不建，回退 SYNC（不静默截阶段）。
    uint8_t mask = 0;
    for (int st = 0; st < DEM_STAGES; st++) if (d->st[st].sh) mask |= (uint8_t)(1u << st);
    if (mask & ~0x7u) { pthread_mutex_unlock(&g_life_mu); return NVK_DEMAND_NONE; }

    struct dem_key key; dem_key(d, prog_identity, &key);
    if (variant_sha) memcpy(key.variant_sha, variant_sha, sizeof key.variant_sha);
    int h = -1;
    int r = nvk_pp_enter(&g_pp, &key, dem_eq, &h);
    if (r == NVK_PP_ENTER_FOLLOW) {
        void *obj = NULL; int code = 0; char why[NVK_PP_WHY];
        int st = nvk_pp_state(&g_pp, &key, dem_eq, &obj, &code, why, sizeof why);
        if (st == NVK_PP_READY) { if (cached) *cached = (nvn_gpu_pipe)obj; pthread_mutex_unlock(&g_life_mu); return NVK_DEMAND_READY; }
        if (st == NVK_PP_FAILED) { pthread_mutex_unlock(&g_life_mu); return NVK_DEMAND_FAILED; }
        if (st == NVK_PP_COMPILING) {
            if (urgent && h >= 0 && h < DEM_MAX) {   // 同键还在普通队排队：原地升到优先队（不重复入队）
                pthread_mutex_lock(&g_q_mu);
                // 出队时已在队锁内清 qstate；此后 used 归建管线线程，不得并发读取。
                if (g_jobs[h].qstate == DEM_Q_NORMAL && q_remove_locked(q, qh, &qn, h)) {
                    q_push_locked(uq, &uqh, &uqn, h);
                    g_jobs[h].qstate = DEM_Q_URGENT;
                    atomic_fetch_add_explicit(&g_urgent_ups, 1, memory_order_relaxed);
                    pthread_cond_signal(&g_q_cv);
                }
                pthread_mutex_unlock(&g_q_mu);
            }
            __atomic_fetch_add(&g_st.dedup, 1, __ATOMIC_RELAXED); pthread_mutex_unlock(&g_life_mu); return NVK_DEMAND_PENDING;
        }
        pthread_mutex_unlock(&g_life_mu);
        return NVK_DEMAND_NONE;
    }
    if (r != NVK_PP_ENTER_BUILDER) { __atomic_fetch_add(&g_st.full, 1, __ATOMIC_RELAXED); pthread_mutex_unlock(&g_life_mu); return NVK_DEMAND_NONE; }

    struct dem_job *j = &g_jobs[h];
    if (j->used) { nvk_pp_abandon(&g_pp, h); pthread_mutex_unlock(&g_life_mu); return NVK_DEMAND_NONE; }
    const uint64_t gen = atomic_load_explicit(&g_gen, memory_order_acquire);

    // 仅本配方首次成为 BUILDER 且允许同步探测时在 g_life_mu 锁外探测驱动 VkPipelineCache；
    // 已在途的后续重复 kick 在上面 FOLLOW 分支直接计 dedup 返回 PENDING，绝不重复探测。
    if (try_cached && !variant_sha && nvn_vk_pipe_try_cached) {
        pthread_mutex_unlock(&g_life_mu);
        nvn_gpu_pipe hit = NULL;
        int cached_ok = nvn_vk_pipe_try_cached(d, prog_identity, &hit);
        pthread_mutex_lock(&g_life_mu);
        const int live = atomic_load_explicit(&g_accepting, memory_order_acquire) &&
                         atomic_load_explicit(&g_running, memory_order_acquire) &&
                         dem_gen_live(gen);
        if (cached_ok && hit) {
            if (live) {
                nvk_pp_publish(&g_pp, h, hit, 0, NULL);
                __atomic_fetch_add(&g_st.published, 1, __ATOMIC_RELAXED);
                __atomic_fetch_add(&g_st.cache_hits, 1, __ATOMIC_RELAXED);
                if (cached) *cached = hit;
                pthread_mutex_unlock(&g_life_mu);
                return NVK_DEMAND_READY;
            }
            pthread_mutex_unlock(&g_life_mu);
            return NVK_DEMAND_NONE;
        }
        if (!live) {
            pthread_mutex_unlock(&g_life_mu);
            return NVK_DEMAND_NONE;
        }
        j = &g_jobs[h];
        if (j->used) { nvk_pp_abandon(&g_pp, h); pthread_mutex_unlock(&g_life_mu); return NVK_DEMAND_NONE; }
    }

    j->used = 1;
    j->desc = *d;
    for (int st = 0; st < DEM_STAGES; st++) j->desc.st[st].sh = NULL;
    memcpy(j->ident, prog_identity, 32);
    j->stagemask = (uint8_t)(mask & 0x7u);
    j->cold = variant_sha != NULL;
    memcpy(j->variant_sha, key.variant_sha, sizeof j->variant_sha);
    j->gen = gen;
    j->key_hash = dem_hash(&key);

    pthread_mutex_lock(&g_q_mu);
    if (urgent ? uqn == DEM_MAX : (qn == DEM_MAX || (variant_sha && qn >= 8))) {
        pthread_mutex_unlock(&g_q_mu);
        nvk_pp_abandon(&g_pp, h);
        j->used = 0;
        __atomic_fetch_add(&g_st.full, 1, __ATOMIC_RELAXED);
        pthread_mutex_unlock(&g_life_mu);
        return NVK_DEMAND_NONE;
    }
    if (urgent) q_push_locked(uq, &uqh, &uqn, h); else q_push_locked(q, &qh, &qn, h);
    j->qstate = urgent ? DEM_Q_URGENT : DEM_Q_NORMAL;
    atomic_fetch_add_explicit(&g_pend, 1, memory_order_relaxed);
    pthread_cond_signal(&g_q_cv);
    pthread_mutex_unlock(&g_q_mu);
    if (fresh) *fresh = 1;
    __atomic_fetch_add(&g_st.kicked, 1, __ATOMIC_RELAXED);
    pthread_mutex_unlock(&g_life_mu);
    return NVK_DEMAND_PENDING;
}

int nvn_vk_pipe_demand_kick(const nvn_gpu_pipe_desc *d, const uint8_t prog_identity[32], nvn_gpu_pipe *cached) {
    return dem_kick(d, prog_identity, NULL, cached, 0, 1, NULL);
}

int nvn_vk_pipe_demand_kick_urgent(const nvn_gpu_pipe_desc *d, const uint8_t prog_identity[32], nvn_gpu_pipe *cached, int *fresh) {
    return dem_kick(d, prog_identity, NULL, cached, 1, 1, fresh);
}

int nvn_vk_pipe_demand_kick_peek(const nvn_gpu_pipe_desc *d, const uint8_t prog_identity[32], nvn_gpu_pipe *cached, int *fresh) {
    return dem_kick(d, prog_identity, NULL, cached, 0, 0, fresh);
}

uint64_t nvn_vk_pipe_demand_urgent_ups(void) { return atomic_load_explicit(&g_urgent_ups, memory_order_relaxed); }

int nvn_vk_pipe_demand_cold_kick(const nvn_gpu_pipe_desc *d, const uint8_t prog_identity[32],
                                const uint8_t variant_sha[32], nvn_gpu_pipe *cached) {
    return variant_sha ? dem_kick(d, prog_identity, variant_sha, cached, 0, 0, NULL) : NVK_DEMAND_NONE;
}

// 只给单测看队里状态：产品不调它（它按「去句柄描述 + 身份」交回，不核着色器，同身份换程序时会交回旧管线，产品路径用 kick / wait 加交回核对）
#if defined(S2A_NVN_PIPE_DEMAND_TEST)
int nvn_vk_pipe_demand_state(const nvn_gpu_pipe_desc *d, const uint8_t prog_identity[32], nvn_gpu_pipe *cached) {
    if (cached) *cached = NULL;
    if (!d || !prog_identity) return NVK_DEMAND_NONE;
    if (nvn_gpu_pipe_lookup(d, cached)) return NVK_DEMAND_READY;
    if (!nvn_vk_pipe_demand_on() || !atomic_load_explicit(&g_accepting, memory_order_acquire)) return NVK_DEMAND_NONE;
    struct dem_key key; dem_key(d, prog_identity, &key);
    void *obj = NULL; int code = 0; char why[NVK_PP_WHY];
    int st = nvk_pp_state(&g_pp, &key, dem_eq, &obj, &code, why, sizeof why);
    if (st == NVK_PP_READY) { *cached = (nvn_gpu_pipe)obj; return NVK_DEMAND_READY; }
    if (st == NVK_PP_FAILED) return NVK_DEMAND_FAILED;
    if (st == NVK_PP_COMPILING) return NVK_DEMAND_PENDING;
    return NVK_DEMAND_NONE;
}
#endif

static int dem_claim_queued(const struct dem_key *key, uint64_t gen) {
    int h = -1;
    const uint64_t key_hash = dem_hash(key);
    pthread_mutex_lock(&g_q_mu);
    if (!atomic_load_explicit(&g_accepting, memory_order_acquire) ||
        atomic_load_explicit(&g_stop, memory_order_acquire) || !dem_gen_live(gen)) {
        pthread_mutex_unlock(&g_q_mu);
        return -1;
    }
    for (int pass = 0; pass < 2 && h < 0; pass++) {   // 先优先队、后普通队
        int *ring = pass ? q : uq, head = pass ? qh : uqh, *len = pass ? &qn : &uqn;
        for (int k = 0; k < *len; k++) {
            int i = ring[(head + k) % DEM_MAX];
            struct dem_job *j = &g_jobs[i];
            if (!j->used || j->cold || j->key_hash != key_hash) continue;
            struct dem_key jk; dem_key(&j->desc, j->ident, &jk);
            if (!dem_eq(key, &jk)) continue;
            atomic_fetch_add_explicit(&g_steal_active, 1, memory_order_relaxed);
            q_cut_locked(ring, head, len, k);
            j->qstate = DEM_Q_NONE;
            h = i; break;
        }
    }
    pthread_mutex_unlock(&g_q_mu);
    return h;
}

int nvn_vk_pipe_demand_claim(const nvn_gpu_pipe_desc *d, const uint8_t prog_identity[32], nvn_gpu_pipe *out, char *why, size_t why_cap) {
    if (why && why_cap) why[0] = 0;
    if (!out) return 1;
    *out = NULL;
    if (!d || !prog_identity) return 1;
    const uint64_t gen = atomic_load_explicit(&g_gen, memory_order_acquire);
    struct dem_key key; dem_key(d, prog_identity, &key);
    int h = dem_claim_queued(&key, gen);
    if (h < 0) return 1;

    int ret = dem_build(h, out, why, why_cap);   // 在编计数在 dem_build 里（发布前）减
    if (!dem_gen_live(gen)) {
        *out = NULL;
        if (why && why_cap) snprintf(why, why_cap, "会话已停止");
        ret = 2;
    }
    if (ret == 0) {   // 接手建成：计数，第 1、2、4、8… 次打一行（真机局据此证明接手真的发生过）
        uint64_t n = __atomic_add_fetch(&g_st.claimed, 1, __ATOMIC_RELAXED);
        if (!(n & (n - 1))) {
            char msg[96]; snprintf(msg, sizeof msg, "接手排队中的管线当场建成（提交线程 / 推演取库线程）：本局第 %llu 次", (unsigned long long)n);
            nvn_plat_log(NVN_PLAT_LOG_INFO, "pipe-demand", msg);
        }
    }
    atomic_fetch_sub_explicit(&g_steal_active, 1, memory_order_release);
    return ret;
}

int nvn_vk_pipe_demand_wait(const nvn_gpu_pipe_desc *d, const uint8_t prog_identity[32], uint32_t wait_ms, nvn_gpu_pipe *out, char *why, size_t why_cap) {
    if (out) *out = NULL;
    if (why && why_cap) why[0] = 0;
    if (!d || !prog_identity) return 3;
    if (nvn_gpu_pipe_lookup(d, out)) return 0;
    if (!nvn_vk_pipe_demand_on() || !atomic_load_explicit(&g_accepting, memory_order_acquire)) return 3;
    struct dem_key key; dem_key(d, prog_identity, &key);
    void *obj = NULL; int code = 0;
    if (wait_ms) nvk_pipe_demand_waiting(d);
    int w = nvk_pp_wait(&g_pp, &key, dem_eq, wait_ms, &obj, &code, why, why_cap);
    if (wait_ms) nvk_pipe_demand_waiting(NULL);
    if (w == NVK_PP_WAIT_READY) { *out = (nvn_gpu_pipe)obj; return 0; }
    if (w == NVK_PP_WAIT_FAILED) return 2;
    if (w == NVK_PP_WAIT_TIMEOUT) { __atomic_fetch_add(&g_st.timeouts, 1, __ATOMIC_RELAXED); return 1; }
    return 3;
}

void nvn_vk_pipe_demand_mark(const nvn_gpu_pipe_desc *d, const uint8_t prog_identity[32], int is_stuck) {
    if (!d || !prog_identity || !atomic_load_explicit(&g_pp_init, memory_order_acquire)) return;
    struct dem_key key; dem_key(d, prog_identity, &key);
    nvk_pp_mark(&g_pp, &key, dem_eq, is_stuck);
}
int nvn_vk_pipe_demand_marks(const nvn_gpu_pipe_desc *d, const uint8_t prog_identity[32], int *late, int *stuck) {
    if (late) *late = 0;
    if (stuck) *stuck = 0;
    if (!d || !prog_identity || !atomic_load_explicit(&g_pp_init, memory_order_acquire)) return 0;
    struct dem_key key; dem_key(d, prog_identity, &key);
    return nvk_pp_marks(&g_pp, &key, dem_eq, late, stuck);
}

long nvn_vk_pipe_demand_pending(void) { return atomic_load_explicit(&g_pend, memory_order_acquire); }

void nvn_vk_pipe_demand_stats(struct nvn_pipe_demand_stats *out) {
    if (!out) return;
    memset(out, 0, sizeof *out);
    out->kicked = __atomic_load_n(&g_st.kicked, __ATOMIC_RELAXED);
    out->dedup = __atomic_load_n(&g_st.dedup, __ATOMIC_RELAXED);
    out->published = __atomic_load_n(&g_st.published, __ATOMIC_RELAXED);
    out->built = __atomic_load_n(&g_st.built, __ATOMIC_RELAXED);
    out->failed = __atomic_load_n(&g_st.failed, __ATOMIC_RELAXED);
    out->timeouts = __atomic_load_n(&g_st.timeouts, __ATOMIC_RELAXED);
    out->full = __atomic_load_n(&g_st.full, __ATOMIC_RELAXED);
    out->cache_hits = __atomic_load_n(&g_st.cache_hits, __ATOMIC_RELAXED);
    out->claimed = __atomic_load_n(&g_st.claimed, __ATOMIC_RELAXED);
}
