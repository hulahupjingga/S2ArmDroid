// 预热调度：见 nvn_warm.h 的合同。一个后台线程按「先程序、后管线」的顺序把清单喂完。
#include "../../../runtime/include/s2a_mono_wait.h"
#include "nvn_warm_burst.h"
#include "nvn_warm.h"
#include "nvn_diag.h"
#include "nvn_vk_prog_warm.h"
#include "nvn_vk_gfx_warm.h"
#include "nvn_vk_pipe_warm.h"
#include "nvn_vk_pipe_demand.h"   // 首遇在编（s2a_warm_progress 的 pending_first）
#include "nvn_vk_driver_cache.h"  // 驱动管线缓存成批提前写出（warm_tick_plc）
#include "nvn_plat.h"
#include "nvn_vk_thread.h"   // 会进驱动编译器的线程显式开大栈
#include "../../../graphics/nvn/gfx/nvn/nvn_warm.h"   // 宿主读的进度结构 s2a_warm_state 与速率窗口（两端同一份）

#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#define WARM_RETRY 8            // 在途重试槽（程序等编译、管线等程序）
#define WARM_BACKOFF_MAX_MS 80
#define WARM_TICK_MS 5          // 没活可做时一轮的睡眠粒度
#define WARM_LOG_MS 5000        // 进度日志间隔
#define WARM_PROG_RETRY_MS 20000   // 程序：编译在途最多等这么久（iOS 的编译服务同样可能十秒级）
#define WARM_PIPE_RETRY_MS 5000    // 管线：等程序发布，正常只差毫秒级
#define WARM_SAVE_MS 30000          // 定期落盘：进程被强杀时最后一次 Stop 不会来，清单不能只靠收尾写
#define WARM_FIRST_SAVE_MS 10000    // 第一次定期落盘（本局前面的记录先落地，别都压在 30 秒之后）
#define WARM_BURST_QUIET_MS 2000    // 成批新配方后：安静这么久（没再收新配方）就落盘，不等 30 秒周期（nvn_warm_burst.h）
#define WARM_BURST_GAP_MS 5000      // 离上次落盘至少这么久
#define WARM_BURST_MIN 16           // 自上次落盘新收至少这么多条才算一批
#define WARM_IDLE_MS 250            // 清单做完之后线程留在原地等 Stop 的睡眠粒度（它还要负责定期落盘）
// Stop 的统一截止（nvn_warm.h 合同：交互调用方只等 ≤500 毫秒；会话硬界限 700 毫秒，见 nvk_session.h）。
// 三段各自有上限，加起来不越过统一截止：① 等线程走到退出点 ② 后台构建静默 ③ 等清单落盘完成。
#define WARM_STOP_BUDGET_MS 500
#define WARM_STOP_JOIN_MS 150
#define WARM_STOP_QUIESCE_MS 100

enum { W_IDLE = 0, W_RUNNING = 1, W_STOPPING = 2 };
enum { WHY_DONE = 0, WHY_STOP = 1, WHY_OFF = 2, WHY_NONE = 3 };


// 线程名：Linux / 安卓是 (线程, 名字)，苹果只能给自己起名（宿主单测在 macOS 上编这个文件）
static void warm_thread_name(const char *name) {
#ifdef __APPLE__
    pthread_setname_np(name);
#else
    pthread_setname_np(pthread_self(), name);
#endif
}

// 后台预热线程放进 capacity_affinity 的中小核组：预热只是提前做关键路径上本来就要做的编译，不能占顶核
//   （真机 #3270：温控降频后 submit_cpu 翻倍，预热线程还在大核上抢核）。弱链接：宿主单测 / 不链亲和表的构建跳过；
//   之后建出来的 GPL 预热工作线程继承这里的掩码，名字也归 capacity_affinity 的 background 分类。
// 弱引用 s2a_capacity_pin_little（capacity_affinity.cpp 提供；android/tools/nvn_warm_test.sh 宿主单测不链）
static void warm_pin_little(void) {
    extern void s2a_capacity_pin_little(void) __attribute__((weak));
    if (s2a_capacity_pin_little) s2a_capacity_pin_little();
}

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_exit = PTHREAD_COND_INITIALIZER;   // 预热线程退出时广播（收尾用有界等待，不依赖 pthread_timedjoin_np：bionic 要 _GNU_SOURCE）
static pthread_t g_th;
static int g_state = W_IDLE;      // 受 g_mu
static int g_live;                // 线程还在跑（受 g_mu）
static int g_on = -1;
static int g_alias_first = 1;
static int64_t g_t0;
static _Atomic uint64_t g_prog_built, g_prog_failed, g_pipe_built, g_pipe_failed;
static _Atomic uint64_t g_prog_retry_drop, g_pipe_retry_drop;   // 在途重试槽满（WARM_RETRY）导致的丢弃数
static _Atomic uint64_t g_alias_built, g_alias_other;   // 同内容组变体程序：发布了 / 没发布（交了编译服务或取不到，留给真实绘制首遇）
static _Atomic int g_why = WHY_DONE;
static _Atomic int g_retired;     // Stop 之后不再起线程
// 停局路径的状态（语义见 nvk_warm_stop）：
//   g_wake   请停唤醒：预热线程的每一段睡眠都可被打断（留驻循环 250 毫秒的粒度会直接吃掉 Stop 预算）；
//   g_save_mu 落盘归属：周期落盘与停局落盘都经 warm_persist，同一把锁串行（同一 owner 的两次 save 不交错）；
//   g_saved  本次停局的清单已落盘。Stop 线程**只等这个标志**，自己绝不做文件 IO。
static pthread_cond_t g_wake = PTHREAD_COND_INITIALIZER;
static pthread_mutex_t g_save_mu = PTHREAD_MUTEX_INITIALIZER;
static _Atomic int g_saved;
static int g_thread_joinable;     // g_th 可以 join（detach 之后为 0）；受 g_mu
static int g_stop_requested;      // 已发布过停局请求：落盘执行者只选一次；受 g_mu
static int g_stop_finished;       // 已判定「静默 + 落盘完成」：重复 Stop 直接返回 0；受 g_mu
static _Atomic unsigned g_detached;   // 预算内没退出 → detach 交还的次数（读数）
// 宿主读的进度（s2a_warm_progress，口径同 iOS nvn_mtl.m）：phase / why / total / 开始时刻由预热线程写，done 是四个累计之和，
//   速率来自一个小环（读的一侧和预热线程都采样，g_wp_mu 下）。安卓首帧不等预热，有清单就一开始在后台（WARM_BG + WARM_WHY_CONFIG，
//   同 iOS DM_PSO_PREPARE=0 那一支）；清单跑完 WARM_DONE；没有清单 / 开关关 / 还在载入清单时 WARM_NONE
static _Atomic int g_wp_phase = WARM_NONE, g_wp_why = WARM_WHY_NONE;
static _Atomic long g_wp_total, g_gfx_done, g_gfx_total;   // g_gfx_total：离线库规范配方预热总份数（进度行）
static _Atomic uint64_t g_wp_t0;   // 纳秒，0 = 还没开始
static pthread_mutex_t g_wp_mu = PTHREAD_MUTEX_INITIALIZER;
static warm_ring g_wp_ring;

struct retry_time { int64_t first_ms, next_ms; unsigned delay_ms; };
struct prog_retry { struct nvk_prog_rec rec; struct retry_time time; };
struct pipe_retry { struct nvk_pipe_rec rec; struct retry_time time; };
static struct prog_retry g_pretry[WARM_RETRY];   // 只有预热线程碰，delay_ms 为 0 表示空槽
static struct pipe_retry g_qretry[WARM_RETRY];

static int64_t warm_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static uint64_t warm_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

// 本局预热集里已经有结论的行数（建好 / 失败；在途重试的不算，等它有结论）
static long warm_rows_done(void) {
    return (long)(atomic_load(&g_prog_built) + atomic_load(&g_prog_failed) + atomic_load(&g_pipe_built) + atomic_load(&g_pipe_failed)) + atomic_load(&g_gfx_done);
}
static double wp_sample(uint64_t now, long done) {
    pthread_mutex_lock(&g_wp_mu);
    warm_ring_add(&g_wp_ring, now, done);
    double r = warm_ring_rate(&g_wp_ring, now, done, WARM_RATE_WIN_NS);
    pthread_mutex_unlock(&g_wp_mu);
    return r;
}

static int warm_on(void) {
    if (g_on < 0) g_on = nvn_plat_flag("nvk_warm", 1);
    return g_on;
}

static int warm_stopping(void) {
    pthread_mutex_lock(&g_mu);
    int s = g_state == W_STOPPING;
    pthread_mutex_unlock(&g_mu);
    return s;
}

// 在 g_mu 上按毫秒限时等 g_exit（调用方持 g_mu）。返回 1 = 到点。
// 不依赖 pthread_timedjoin_np：bionic 要 _GNU_SOURCE，宿主与设备两边都要能编。
static int warm_wait_flag_locked(uint32_t ms) {
    struct timespec dl;
    clock_gettime(CLOCK_MONOTONIC, &dl);
    dl.tv_sec += ms / 1000;
    dl.tv_nsec += (long)(ms % 1000) * 1000000L;
    if (dl.tv_nsec >= 1000000000L) { dl.tv_sec++; dl.tv_nsec -= 1000000000L; }
    return s2a_cond_wait_mono(&g_exit, &g_mu, &dl) == ETIMEDOUT;
}

// 预热线程的睡眠一律走这里：Stop 一到就立刻醒（否则要等满一个睡眠粒度，那段延迟会直接吃掉
// Stop 的 500 毫秒统一截止）。返回 1 = 已请停，调用方应尽快走到退出点。线程：[预热线程]。
static int warm_sleep_or_stop(uint32_t ms) {
    struct timespec dl;
    clock_gettime(CLOCK_MONOTONIC, &dl);
    dl.tv_sec += ms / 1000;
    dl.tv_nsec += (long)(ms % 1000) * 1000000L;
    if (dl.tv_nsec >= 1000000000L) { dl.tv_sec++; dl.tv_nsec -= 1000000000L; }
    pthread_mutex_lock(&g_mu);
    while (g_state != W_STOPPING)
        if (s2a_cond_wait_mono(&g_wake, &g_mu, &dl) == ETIMEDOUT) break;
    int stop = g_state == W_STOPPING;
    pthread_mutex_unlock(&g_mu);
    return stop;
}

static void warm_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void warm_log(const char *fmt, ...) {
    char b[1536];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    nvn_plat_log(NVN_PLAT_LOG_INFO, "warm", b);
}

// 验收读数：真实 draw 有没有取到预建对象（draw_hits）、有没有「预热过却仍自备」（draw_miss）。
static void warm_progress(const char *tag) {
    struct nvk_prog_warm_stats ps;
    struct nvk_pipe_warm_stats qs;
    memset(&ps, 0, sizeof ps);
    memset(&qs, 0, sizeof qs);
    nvk_prog_warm_stats(&ps);
    nvk_pipe_warm_stats(&qs);
    struct nvk_pipe_creation_stats psos[NVK_PIPE_CREATION_BUCKETS];
    const enum nvk_pipe_feedback_mode feedback = nvn_vk_pipe_creation_stats(psos);
    const char *mode = feedback == NVK_PIPE_FEEDBACK_ON ? "on" :
                       feedback == NVK_PIPE_FEEDBACK_OFF ? "off" : "unavailable";
    static const char *const names[NVK_PIPE_CREATION_BUCKETS] = {
        [NVK_PIPE_GFX_WARM] = "gfx_warm", [NVK_PIPE_COMPUTE_WARM] = "compute_warm",
        [NVK_PIPE_GFX_DRAW] = "gfx_draw", [NVK_PIPE_COMPUTE_DRAW] = "compute_draw",
    };
    // 每桶固定 7 列，含 64 位计数的最坏长度也可容纳。
    char line[704];
    size_t used = 0;
    for (unsigned i = 0; i < NVK_PIPE_CREATION_BUCKETS; i++) {
        const struct nvk_pipe_creation_stats *p = &psos[i];
        used += (size_t)snprintf(line + used, sizeof line - used,
                                 " %s=%" PRIu64 "/%" PRIu64 "/%" PRIu64 "/%" PRIu64 "/%" PRIu64 "/%" PRIu64 "/%" PRIu64,
                                 names[i], p->created, p->valid, p->no_feedback, p->app_hit,
                                 p->driver_ns, p->driver_p95_le_ns, p->wall_ns);
    }
    const uint64_t prog_sched_failed = atomic_load(&g_prog_failed);
    const uint64_t pipe_sched_failed = atomic_load(&g_pipe_failed);
    const uint64_t prog_failed = prog_sched_failed > ps.failed ? prog_sched_failed : ps.failed;
    const uint64_t pipe_failed = pipe_sched_failed > qs.failed ? pipe_sched_failed : qs.failed;
    warm_log("nvk warm %s: 程序 载入 %llu / 记录 %llu / 建 %llu / 失败 %llu / 本局 draw 命中 %llu 自备 %llu（剩 %llu）；"
             "管线 载入 %llu / 记录 %llu / 建 %llu / 失败 %llu / draw 命中 %llu / 标签命中 %llu（剩 %llu）；同内容组的变体程序 发布 %llu / 没发布 %llu（剩 %d）；"
             "重试溢出丢弃 程序 %llu / 管线 %llu；离线库规范配方预热 %lld / %lld 份；%lld 毫秒"
             "；PSO feedback=%s（created/valid/no_feedback/app_hit/driver_ns/p95_le_ns/wall_ns）%s",
             tag,
             (unsigned long long)ps.loaded, (unsigned long long)ps.recorded, (unsigned long long)ps.built,
             (unsigned long long)prog_failed, (unsigned long long)ps.draw_hits, (unsigned long long)ps.draw_miss,
             (unsigned long long)ps.pending,
             (unsigned long long)qs.loaded, (unsigned long long)qs.recorded, (unsigned long long)qs.built,
             (unsigned long long)pipe_failed, (unsigned long long)qs.draw_hits, (unsigned long long)qs.tag_hits, (unsigned long long)qs.pending,
             (unsigned long long)atomic_load(&g_alias_built), (unsigned long long)atomic_load(&g_alias_other), nvk_prog_warm_alias_pending(),
             (unsigned long long)atomic_load(&g_prog_retry_drop), (unsigned long long)atomic_load(&g_pipe_retry_drop),
             (long long)atomic_load(&g_gfx_done), (long long)atomic_load(&g_gfx_total),
             (long long)(g_t0 ? warm_now_ms() - g_t0 : 0), mode, line);
}

static void warm_lane_log(const char *phase, int complete) {
    if (!diag_on(NVN_DIAG_LONGFRAME)) return;
    struct nvk_pipe_warm_stats recipe;
    struct nvk_lane_counts lane = {0};
    nvk_pipe_warm_stats(&recipe);
    nvn_vk_lane_counts(&lane);
    warm_log("nvk cache_lane phase=%s complete=%d save_ok=%" PRIu64 " saved_bytes=%" PRIu64
             " saved_entries=%" PRIu64 " save_fail=%" PRIu64 " loaded_disk=%" PRIu64
             " warm_draw_hit=%" PRIu64 " warm_draw_miss=%" PRIu64 " live_shader_translate=%" PRIu64
             " pso_first_use=%" PRIu64 " pso_first_use_ns=%" PRIu64 " pso_feedback_unknown=%" PRIu64,
             phase, complete,
             recipe.save_ok, recipe.saved_bytes, recipe.saved_entries, recipe.save_fail, recipe.loaded_disk,
             lane.warm_draw_hit, lane.warm_draw_miss, nvk_shader_live_translations(),
             lane.pso_first_use, lane.pso_first_use_ns, lane.pso_feedback_unknown);
}

// 唯一的落盘入口：周期落盘与停局落盘都走这里、同一把锁（同一 owner 的两次 save 不交错写同一个临时文件）。
// 线程：[预热线程] 或 [一次性 saver]，**绝不在 Stop 调用线程上**——写文件 / fsync / rename / 目录 fsync
// 都没有截止参数，放在交互线程上就是复核里 900 毫秒的 Stop（会话 700 毫秒硬界限会因此被顶穿）。
static void warm_persist(int stopping, const char *tag) {
    int saved = 0;
    pthread_mutex_lock(&g_save_mu);
    if (stopping) {
        nvk_prog_warm_save();
        nvk_pipe_warm_save();
    } else {
        saved = nvk_prog_warm_save_periodic();
        saved |= nvk_pipe_warm_save_periodic();
    }
    pthread_mutex_unlock(&g_save_mu);
    if (!stopping) warm_lane_log("periodic", 0);
    if (!stopping && !saved) return;
    struct nvk_prog_warm_stats ps;
    struct nvk_pipe_warm_stats qs;
    memset(&ps, 0, sizeof ps);
    memset(&qs, 0, sizeof qs);
    nvk_prog_warm_stats(&ps);
    nvk_pipe_warm_stats(&qs);
    warm_log("nvk warm %s落盘：程序记录 %llu 条、管线记录 %llu 条", tag,
             (unsigned long long)ps.recorded, (unsigned long long)qs.recorded);
}

// 协调线程每轮调一次：到 30 秒周期就定期落盘；没到但「自上次落盘清单新内容成了一批、且安静了」就提前落一次
//   新内容 = 程序清单载荷变更（stats.changed：新收 / 改写，只碰热度的不算）+ 管线新配方（stats.recorded：只在清单里没有时加）。
//   两份都算：安卓上有的游戏管线配方整局只有二十来条，新内容几乎全在程序清单（真机一局 30 秒内新增上千条），只数管线就永远凑不成一批
//   （bench / 玩家直接杀进程没有停局：进新区域那一批首遇管线若落在最后一个 30 秒里，下一局清单里没有它们，照样现建、照样卡）。
//   两种落盘都把 burst.saved 推到当时的条数。成批那次一定打一行（真机按这一行的时刻和条数核成批首遇落了盘）。
struct warm_save_clock { int64_t next_save, last_save; int burst_on; struct warm_burst burst; struct warm_burst plc; int64_t plc_kick; struct warm_burst draw; };

// 弱链接：宿主单测只链本文件时没有后端，不叫
int nvn_gpu_vk_pipe_cache_status(struct nvk_driver_cache_status *out, int measure) __attribute__((weak));
int nvn_gpu_vk_pipe_cache_kick(void) __attribute__((weak));

// 驱动管线缓存（VkPipelineCache）成批即写。后端只在「建管线那一刻」判局中补写（比上次多 64 条且距上次 ≥ 30 秒），
//   进程在两次之间被杀，最后不到 30 秒里建的管线全丢：12-16 vivo 冷局最后一次局中写出在 32 条绘制路径计算管线之前 2 秒，
//   下一局这些计算管线只命中驱动缓存 2/36，预热照样编 7 秒（驱动缓存 23621945 字节 = 冷局最后那次写出）。
// 判据数的是「绘制路径」新建（游戏首遇、提交线程等着编的那些：贵、丢了下一局又卡）：本局累计 ≥ 4 条没叫过、距上次叫 ≥ 5 秒，就叫。
//   不数预热线程建的：冷局图形预热整局一直在建（vivo pb_C2：640 条贯穿 180 秒），数总数就永远等不到「安静」——第一版这样写，真机一次没叫过。
//   不要求「这批安静」：首遇一批前后拖十几秒、后面还零星跟着（vivo pb_C4：计算 2→32 条 18:56:45→59，图形绘制路径 64 条到 59.9，
//   08.4 被强杀），等安静就落空——第二版这样写，那一批一份没写进去。所以只按 5 秒节流：一批进行中每 5 秒写一份，最后一份距批尾不超过 5 秒。
//   取数据与写盘都在后台写盘线程上，不怕和提交线程建管线并发；绘制路径新建一局约百条，写出次数有界。
//   叫的时候后端把本局所有没写出的（含预热建的）一并写出。基线跟本协调线程叫过的那次走。
#define WARM_PLC_DRAW_MIN 4
#ifndef WARM_PLC_QUIET_MS
#define WARM_PLC_QUIET_MS 0     // 负对照（宿主单测）编成 2000 = 第二版「等安静」
#endif
static uint64_t warm_draw_builds(void) {
    struct nvk_pipe_creation_stats pc[NVK_PIPE_CREATION_BUCKETS];
    (void)nvn_vk_pipe_creation_stats(pc);
    return pc[NVK_PIPE_GFX_DRAW].created + pc[NVK_PIPE_COMPUTE_DRAW].created;
}
static void warm_tick_plc(int64_t now, struct warm_save_clock *sv) {
    struct nvk_driver_cache_status st;
    if (!sv->burst_on || !nvn_gpu_vk_pipe_cache_status || !nvn_gpu_vk_pipe_cache_kick) return;
    if (!nvn_gpu_vk_pipe_cache_status(&st, 0) || !st.persistent || st.saving) return;
    const uint64_t draws = warm_draw_builds();   // 驱动缓存判据输入（单测负对照按这行改成 st.created）
    if (!warm_burst_due(&sv->plc, draws, now, sv->plc_kick, WARM_PLC_QUIET_MS, WARM_BURST_GAP_MS, WARM_PLC_DRAW_MIN)) return;
    sv->plc_kick = now;
    const int kicked = nvn_gpu_vk_pipe_cache_kick();
    if (kicked)
        warm_log("nvk warm 驱动管线缓存已派发成批提前写出：绘制路径新建 %llu 条（上次叫时 %llu 条），本局经缓存建出 %llu 条（上次写出时 %llu 条），不等下一条新管线",
                 (unsigned long long)draws, (unsigned long long)sv->plc.saved,
                 (unsigned long long)st.created, (unsigned long long)st.committed);
    if (kicked || st.committed >= st.created) warm_burst_saved(&sv->plc, draws);   // 后端已全写出也算：不每 5 秒空叫
}
// gpl = 这一处要连带落 GPL 子库清单（忙循环；空闲分支每轮自己落，传 0）
static void warm_tick_save(int64_t now, struct warm_save_clock *sv, struct nvk_gfx_warm_plan *gfx, int gpl) {
    struct nvk_prog_warm_stats ps;
    struct nvk_pipe_warm_stats qs;
    memset(&ps, 0, sizeof ps);
    memset(&qs, 0, sizeof qs);
    nvk_prog_warm_stats(&ps);
    nvk_pipe_warm_stats(&qs);
    const uint64_t news = ps.changed + qs.recorded;
    warm_tick_plc(now, sv);
    // 预热清单同样按「绘制路径新建」成批落盘（判据同驱动缓存那条：≥ 4 条、距上次落盘 ≥ 5 秒、不等安静）。下面那条按清单新内容、
    //   要安静 2 秒的，在首遇一批拖十几秒、后面零星跟着时等不到：12-16 vivo 冷局本局记了 110 条管线配方，最后一次落盘（30 秒定期）
    //   只有 21 条，强杀后下一局清单只读到 21 条，那一批首遇照样在绘制路径现建。
    const uint64_t draws = warm_draw_builds();
    if (now >= sv->next_save) {
        sv->next_save = now + WARM_SAVE_MS;
        warm_persist(0, "定期");
    } else if (sv->burst_on && warm_burst_due(&sv->draw, draws, now, sv->last_save, WARM_PLC_QUIET_MS, WARM_BURST_GAP_MS, WARM_PLC_DRAW_MIN)) {
        sv->next_save = now + WARM_SAVE_MS;
        warm_persist(0, "绘制路径新建后");
        warm_log("nvk warm 绘制路径新建后清单提前落盘：绘制路径新建 %llu 条（上次落盘时 %llu 条），清单新内容 %llu 条（程序 %llu、管线 %llu）",
                 (unsigned long long)draws, (unsigned long long)sv->draw.saved, (unsigned long long)news,
                 (unsigned long long)ps.changed, (unsigned long long)qs.recorded);
    } else if (sv->burst_on && warm_burst_due(&sv->burst, news, now, sv->last_save, WARM_BURST_QUIET_MS, WARM_BURST_GAP_MS, WARM_BURST_MIN)) {
        sv->next_save = now + WARM_SAVE_MS;
        warm_persist(0, "成批新配方后");
        warm_log("nvk warm 成批新配方提前落盘：本局清单新内容 %llu 条（程序 %llu、管线 %llu；上次落盘时 %llu 条），不等 30 秒周期",
                 (unsigned long long)news, (unsigned long long)ps.changed, (unsigned long long)qs.recorded, (unsigned long long)sv->burst.saved);
    } else {
        return;
    }
    sv->last_save = now;
    warm_burst_saved(&sv->burst, news);
    warm_burst_saved(&sv->draw, draws);
    nvk_gfx_warm_persist(gfx);
    if (gpl) nvk_gpl_warm_persist();
}

// 停局落盘：由落盘者（预热线程退出前 / 一次性 saver）调用；完成后置标志并唤醒 Stop 的等待者。
// Stop 侧只等 g_saved，不做任何文件动作。
static void warm_persist_stop(void) {
    warm_persist(1, "停局");
    atomic_store(&g_saved, 1);
    pthread_mutex_lock(&g_mu);
    pthread_cond_broadcast(&g_exit);
    pthread_mutex_unlock(&g_mu);
}

static struct retry_time retry_start(void) {
    const int64_t now = warm_now_ms();
    return (struct retry_time){now, now + WARM_TICK_MS, WARM_TICK_MS};
}
static int pretry_push(const struct nvk_prog_rec *r) {
    for (int i = 0; i < WARM_RETRY; i++)
        if (!g_pretry[i].time.delay_ms) { g_pretry[i].rec = *r; g_pretry[i].time = retry_start(); return 0; }
    return -1;
}
static int qretry_push(const struct nvk_pipe_rec *r) {
    for (int i = 0; i < WARM_RETRY; i++)
        if (!g_qretry[i].time.delay_ms) { g_qretry[i].rec = *r; g_qretry[i].time = retry_start(); return 0; }
    return -1;
}

// 每轮从上次尝试的下一槽起，尚未发布不算进展，继续找其它到期任务。
// 返回 1 = 一笔落定，0 = 已空，-1 = 尚有在途，交回主循环走可中断等待和定期保存。
static int warm_retry(int program, unsigned *cursor) {
    const unsigned start = *cursor;
    const int limit = program ? WARM_PROG_RETRY_MS : WARM_PIPE_RETRY_MS;
    int pending = 0;
    for (unsigned n = 0; n < WARM_RETRY; n++) {
        const unsigned i = (start + n) % WARM_RETRY;
        struct retry_time *t = program ? &g_pretry[i].time : &g_qretry[i].time;
        if (!t->delay_ms) continue;
        pending = -1;
        if (warm_now_ms() < t->next_ms) continue;
        if (warm_stopping()) break;
        *cursor = (i + 1) % WARM_RETRY;
        const int rc = program ? nvk_prog_warm_build(&g_pretry[i].rec) : nvk_pipe_warm_build(&g_qretry[i].rec);
        const int64_t now = warm_now_ms();
        if (rc == 1 && now - t->first_ms < limit) {
            if (t->delay_ms < WARM_BACKOFF_MAX_MS) t->delay_ms *= 2;
            t->next_ms = now + t->delay_ms;
            if (t->next_ms > t->first_ms + limit) t->next_ms = t->first_ms + limit;
            continue;
        }
        t->delay_ms = 0;
        if (program) atomic_fetch_add(rc ? &g_prog_failed : &g_prog_built, 1);
        else atomic_fetch_add(rc ? &g_pipe_failed : &g_pipe_built, 1);
        return 1;
    }
    return pending;
}

// 清单加载：本局 profile / 编译闭包可能还没冻结（provider activate 的顺序），最多重试约 10 秒。
// 之后仍拿不到按「本局没有清单」处理：拿不到上下文不是清单坏了，不拿它当失败重试到底。
static int warm_load(void) {
    for (int i = 0; i < 100; i++) {
        if (warm_stopping()) return -1;
        int np = nvk_prog_warm_load();
        int nq = nvk_pipe_warm_load();
        if (np >= 0 || nq >= 0) {
            // 真机读数：程序清单逐条重算身份花了多久（首帧前等待之前，就在这一段里）
            struct nvk_prog_warm_stats ps; nvk_prog_warm_stats(&ps);
            warm_log("nvk warm 清单：程序 %d 条、管线 %d 条；重算身份 %llu 条，耗时 %llu 毫秒%s", np, nq,
                     (unsigned long long)ps.reident_n, (unsigned long long)ps.reident_ms, ps.other_device ? "（文件是别的设备 / 接口版本记的）" : "");
            return np + nq;
        }
        (void)warm_sleep_or_stop(100);
    }
    return -2;
}

static void warm_leave(void) {
    pthread_mutex_lock(&g_mu);
    g_live = 0;
    g_state = W_IDLE;
    pthread_cond_broadcast(&g_exit);
    pthread_mutex_unlock(&g_mu);
}

// 没有预热线程替我们落盘时（开关关闭 / 线程起不来 / 本局从未 start）的一次性落盘者。
// detached：Stop 只按预算等 g_saved，到点就交还，不 join 它；它退出前一定把清单写完。
static void *warm_saver_main(void *unused) {
    (void)unused;
    warm_thread_name("nvk-warm-save");
    warm_pin_little();
    warm_persist_stop();
    return NULL;
}

// 预热线程唯一的退出路径：停局。先落盘、置完成标志、再报告退出——清单落盘归本线程，
// Stop 线程只等标志（见 nvk_warm_stop）。「清单跑完」不清退（留驻做定期落盘，见 warm_main 的
// drained 分支），所以这里只由 Stop 触发。线程：[预热线程]。
static void warm_exit_stop(void) {
    atomic_store(&g_why, WHY_STOP);
    warm_progress("收工（Stop）");
    warm_persist_stop();
    warm_leave();
}

static int warm_gfx_stopping(void *unused) {
    (void)unused;
    return warm_stopping();
}

static void *warm_main(void *unused) {
    (void)unused;
    {   // 让出游戏线程：预热只是把关键路径上本来就要做的活提前，不跟游戏抢核（iOS 后台预热同样降 QoS）
        setpriority(PRIO_PROCESS, 0, 5);
        warm_thread_name("nvk-warm");
        warm_pin_little();
    }
    g_t0 = warm_now_ms();
    atomic_store(&g_wp_t0, warm_now_ns());
    struct nvk_gfx_warm_plan *gfx = NULL;
    int gpl_warm_active = 0, gpl_warm_sealed = 0;
    int loaded = warm_load();
    if (loaded == -1) {   // 载入重试期间就收到 Stop：照常落盘退出（清单落盘归本线程）
        warm_log("nvk warm：载入清单时收到 Stop，清单没载入");
        goto stopped;
    }
    if (loaded < 0) {
        // 拿不到清单不是清单坏了，也不清退：本局真实 draw 还在记录新身份，定期落盘要靠这条线程，
        // Stop 时的清单落盘也要靠它（没有线程替它，那一步就只能回到 Stop 调用线程上做）。
        atomic_store(&g_why, WHY_NONE);
        warm_log("nvk warm：本局没有可用清单（%d），不预热，只做定期落盘", loaded);
    }
    // 先做上一局真用过的清单，最后才做包内配方：配方是整包的、冷编可达数分钟（真机 01002B00111A2000 有 1600 条以上，7 分钟没做完），
    //   排在前面时清单整局轮不到，玩家走到的场景照样当场编。新装的第一局没有清单，直接从配方开始。
    //   配方期间照常定期落盘，进程被强杀也不丢本局前面的记录。
    // 成批新配方后尽快落盘（nvn_warm_burst.h；开关 nvk_warm_burst_save，缺省 1，局内只读一次）
    struct warm_save_clock sv = { .next_save = g_t0 + WARM_FIRST_SAVE_MS, .last_save = warm_now_ms(),
                                  .burst_on = nvn_plat_flag("nvk_warm_burst_save", 1) != 0 };
    int gfx_count = 0, gfx_at = -1;   // -1 = 包内配方还没打开（上一局清单做完才打开）
    struct nvk_prog_rec pr;
    struct nvk_pipe_rec qr;
    // 本局预热集在开局就冻结：只做「上一局落盘、这一局载入」的那批。本局新记录的身份会继续进清单
    // （下一局才用），但不再扩预热集——否则游戏每帧都在产生新身份，预热线程会跟着游戏无限跑，
    // 跟它抢核（真机第二次启动：预热到 105 秒还在跑，帧率 22.6 → 18.0）。
    int prog_budget = loaded < 0 ? 0 : nvk_prog_warm_pending();
    int pipe_budget = loaded < 0 ? 0 : nvk_pipe_warm_pending();
    int alias_budget = loaded < 0 ? 0 : nvk_prog_warm_alias_pending();   // 同内容组的变体程序（清单 rec.alias，开局冻结）：代表与管线都取完才取
    // 清单冻结后、第一次发布程序前启动。标记已命中或两种来源均为空时不建池。
    gpl_warm_active = nvk_gpl_warm_start(prog_budget > 0 || alias_budget > 0, warm_gfx_stopping, NULL);
    unsigned pcursor = 0, qcursor = 0;
    int prog_done = loaded < 0 ? 1 : 0, drained = 0;
    if (loaded >= 0) {   // 进度：本局预热集（开局冻结的这批）就是宿主看到的 total
        atomic_store(&g_wp_total, (long)prog_budget + pipe_budget);
        atomic_store(&g_wp_why, WARM_WHY_CONFIG);
        atomic_store(&g_wp_phase, WARM_BG);
    }
    int64_t last_log = warm_now_ms();
    for (;;) {
        if (warm_stopping()) goto stopped;
        int did = 0;
        // 清单做完了不是「线程退休」：本局还在不断记录新的身份/配方，定期落盘要靠这条线程
        // （bench / 玩家直接杀进程时不会有 Stop，只有这里的周期性 save 能把记录留下来）。
        if (drained) goto idle;
        // 第一遍：程序清单按记录顺序做（热点在前由清单自己保证）。
        if (!prog_done) {
            if (prog_budget <= 0) prog_done = 1;   // 本局预热集做完（本局新记录不再扩集）
            else if (nvk_prog_warm_take(&pr)) {
                prog_budget--;
                int rc = nvk_prog_warm_build(&pr);
                did = 1;
                if (rc == 0) atomic_fetch_add(&g_prog_built, 1);
                else if (rc == 1) {
                    if (pretry_push(&pr)) {
                        atomic_fetch_add(&g_prog_retry_drop, 1);
                        atomic_fetch_add(&g_prog_failed, 1);
                    }
                } else atomic_fetch_add(&g_prog_failed, 1);
            } else {
                prog_done = 1;
            }
        }
        // 第二遍：等编译在途的程序（同身份，编译服务里正在做）。
        int programs_ready = 0;
        if (!did && prog_done) {
            const int progress = warm_retry(1, &pcursor);
            did = progress > 0;
            programs_ready = progress == 0;
        }
        // 变体程序先行（debug.s2a.nvk_warm_alias_first=1，缺省开）：代表程序完成后、管线开始前发布全部变体，
        // 避免引用变体的管线借用失败（rc=1）占满重试槽空等 5 秒并静默丢弃。
        if (!did && programs_ready && g_alias_first && alias_budget > 0) {
            if (nvk_prog_warm_take_alias(&pr)) {
                alias_budget--;
                atomic_fetch_add(nvk_prog_warm_build(&pr) == 0 ? &g_alias_built : &g_alias_other, 1);
                did = 1;
            } else alias_budget = 0;
        }
        // 第三遍：管线（代表程序与变体程序全部发布之后才开始，顺序由这份循环保证）。
        if (!did && programs_ready && (!g_alias_first || alias_budget <= 0)) {
            if (gpl_warm_active && !gpl_warm_sealed) {
                // programs-v6 与变体均已送完：封口 GPL warm 队列（0-file 冷局立即 skip=no_pairs，有 TSV 对则续跑）
                nvk_gpl_warm_seal();
                gpl_warm_sealed = 1;
            }
            if (pipe_budget > 0 && nvk_pipe_warm_take(&qr)) {
                pipe_budget--;
                int rc = nvk_pipe_warm_build(&qr);
                did = 1;
                if (rc == 0) atomic_fetch_add(&g_pipe_built, 1);
                else if (rc == 1) {
                    if (qretry_push(&qr)) {
                        atomic_fetch_add(&g_pipe_retry_drop, 1);
                        atomic_fetch_add(&g_pipe_failed, 1);
                    }
                } else atomic_fetch_add(&g_pipe_failed, 1);
            } else pipe_budget = 0;   // 冻结计划已取尽，不再等本局新记录
        }
        int pipes_ready = 0;
        if (!did && programs_ready) {
            const int progress = warm_retry(0, &qcursor);
            did = progress > 0;
            pipes_ready = progress == 0;
        }
        // 旧顺序回退（debug.s2a.nvk_warm_alias_first=0）：代表与管线都已取走才做变体程序。
        if (!did && programs_ready && !g_alias_first && pipe_budget <= 0 && alias_budget > 0) {
            if (nvk_prog_warm_take_alias(&pr)) {
                alias_budget--;
                atomic_fetch_add(nvk_prog_warm_build(&pr) == 0 ? &g_alias_built : &g_alias_other, 1);
                did = 1;
            } else alias_budget = 0;
        }
        if (!did) {
            // 每槽按单调钟到期。不能按空转轮数截断，否则退避等待也会消耗重试预算。
            const int list_done = programs_ready && pipes_ready && pipe_budget <= 0 && alias_budget <= 0;
            if (list_done && gfx_at < 0) {
                if (loaded >= 0) warm_progress("清单完成");
                gfx_at = 0;
                gfx_count = nvk_gfx_warm_begin(&gfx, warm_gfx_stopping, NULL);
                // 配方交并行预热池多路建（nvk_gpl_warm.inc；路数与让路见 nvn_warm.h 头注），本线程只等它建完再收尾落盘
                if (gfx_count && nvk_gpl_warm_canon(gfx, (size_t)gfx_count, warm_gfx_stopping, NULL)) {
                    gpl_warm_active = 1;   // 停局时 nvk_gpl_warm_stop 先收齐各路，计划才释放
                    atomic_fetch_add(&g_wp_total, gfx_count);
                    atomic_store(&g_gfx_total, (long)gfx_count);
                    atomic_store(&g_wp_why, WARM_WHY_CONFIG);
                    atomic_store(&g_wp_phase, WARM_BG);
                } else {
                    nvk_gfx_hints_close();
                    gfx_count = 0;
                }
            }
            if (list_done && gfx_at < gfx_count) {
                size_t built = 0;
                const int idle = nvk_gpl_warm_canon_poll(&built);
                atomic_store(&g_gfx_done, (long)built);
                if (idle) {   // 1 = 池里各路都退了；-1 = 池已不在（只有停局会撤池）
                    nvk_gfx_hints_close();
                    gfx_at = gfx_count;
                    did = 1;
                    if ((long)built >= gfx_count && !warm_stopping()) { nvk_gfx_warm_finished(gfx); nvk_gfx_warm_persist(gfx); }
                } else (void)warm_sleep_or_stop(WARM_IDLE_MS);   // 池在建：每 250 毫秒看一次进度，照常定期落盘
            } else if (list_done) { drained = 1; atomic_store(&g_why, WHY_DONE); warm_progress("全部完成"); }
            if (drained) atomic_store(&g_wp_phase, WARM_DONE);
            if (!drained && !did) (void)warm_sleep_or_stop(WARM_TICK_MS);
        }
        {
            int64_t now = warm_now_ms();
            if (!drained) (void)wp_sample(warm_now_ns(), warm_rows_done());   // 没人读时速率窗口也往前走（同 iOS）
            if (!drained && now - last_log >= WARM_LOG_MS) { last_log = now; warm_progress("进度"); }
            // 定期落盘：玩家直接杀进程时没有 Stop，本局记录靠这一步落盘（文件有界，原子写；
            // 只有载荷变更才写盘，热度可等停局保存）。成批新配方安静后提前落一次（warm_tick_save）。
            warm_tick_save(now, &sv, gfx, gpl_warm_active);
        }
        continue;
idle:
        if (gpl_warm_active && !gpl_warm_sealed) {
            nvk_gpl_warm_seal();
            gpl_warm_sealed = 1;
        }
        if (gpl_warm_active) nvk_gpl_warm_persist();
        if (!did) {
            (void)warm_sleep_or_stop(WARM_IDLE_MS);
            warm_tick_save(warm_now_ms(), &sv, gfx, 0);
        }
    }
stopped:
    if (gpl_warm_active) nvk_gpl_warm_stop();
    nvk_gfx_warm_end(gfx);
    nvk_gfx_hints_release();
    warm_exit_stop();
    return NULL;
}

void nvk_warm_start(void) {
    if (!warm_on()) { nvk_gfx_hints_close(); atomic_store(&g_why, WHY_OFF); return; }
    pthread_mutex_lock(&g_mu);
    if (g_state != W_IDLE || g_live || atomic_load(&g_retired)) { pthread_mutex_unlock(&g_mu); return; }
    nvk_gfx_hints_open();
    memset(g_pretry, 0, sizeof g_pretry);
    memset(g_qretry, 0, sizeof g_qretry);
    g_alias_first = nvn_plat_flag("nvk_warm_alias_first", 1) != 0;
    atomic_store(&g_prog_retry_drop, 0);
    atomic_store(&g_pipe_retry_drop, 0);
    atomic_store(&g_why, WHY_DONE);
    g_state = W_RUNNING;
    g_live = 1;
    int rc = nvk_driver_thread_create(&g_th, warm_main, NULL, 0);   // 预热建管线：会进驱动编译器
    if (rc) {
        nvk_gfx_hints_close();
        g_live = 0;
        g_state = W_IDLE;
        pthread_mutex_unlock(&g_mu);
        nvn_plat_log(NVN_PLAT_LOG_RED, "warm", "nvk warm：预热线程起不来（本局不预热，首次使用照旧同步准备）");
        return;
    }
    g_thread_joinable = 1;   // Stop 成功路径要 join；超时路径改成 detach（见 nvk_warm_stop）
    pthread_mutex_unlock(&g_mu);
    warm_log("nvk warm：预热线程已起（debug.s2a.nvk_warm=1；设 0 关；alias_first=%d）", g_alias_first);
}

// 停局。**有界且绝不做文件 IO**（nvn_warm.h 合同）：交互调用方只等「静默 + 清单落盘完成」，
// 统一截止 WARM_STOP_BUDGET_MS；落盘归预热线程（它退出前做）或一次性 saver，本线程只等标志。
//
// 生命周期/线程：由会话 Stop 的调用线程（交互路径）调用，可能被重复调用（幂等）：
//   0 = 已静默且清单落盘完成（重复调用直接 0）；1 = 预算内没完成（后台继续收尾，旧文件保留）。
// 到期还没退的线程一律 detach 交还：不留僵尸、不无界 join；迟到结果由各 owner 的停局判定丢弃。
int nvk_warm_stop(void) {
    const int64_t t0 = warm_now_ms();
    const int64_t deadline = t0 + WARM_STOP_BUDGET_MS;
    pthread_mutex_lock(&g_mu);
    if (g_stop_finished) { pthread_mutex_unlock(&g_mu); return 0; }   // 幂等：已经收干净
    const int first = !g_stop_requested;
    g_stop_requested = 1;
    if (g_state == W_RUNNING) g_state = W_STOPPING;
    const int live = g_live;
    const pthread_t th = g_th;
    if (first) atomic_store(&g_saved, 0);   // 本次停局的落盘完成标志只置一次
    pthread_cond_broadcast(&g_wake);        // 唤醒留驻循环（250 毫秒的睡眠粒度会吃掉预算）
    // 没有任何预热线程可替我们落盘（开关关闭 / 线程起不来 / 本局从未 start）：起一次性 saver。
    const int spawn_saver = first && !live;
    pthread_mutex_unlock(&g_mu);

    int saver_ok = 1;
    if (spawn_saver) {
        nvk_gfx_hints_release();   // 还没 start 就停局，初始化期间也可能已经收过提示
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        pthread_t st;
        int cr = pthread_create(&st, &attr, warm_saver_main, NULL);
        pthread_attr_destroy(&attr);
        if (cr) {
            saver_ok = 0;
            // 预算优先：落盘者起不来也不在本线程做文件 IO（那就是复核的 900 毫秒），如实报红、不假装落盘。
            nvn_plat_log(NVN_PLAT_LOG_RED, "warm", "nvk warm：停局落盘线程起不来（本次 Stop 不落盘，旧文件保留）");
        }
    }
    // ① 等预热线程走到退出点（清单落盘在它的退出路径里）：最多 WARM_STOP_JOIN_MS。
    int exited = !live;
    if (live) {
        const int64_t lim = t0 + WARM_STOP_JOIN_MS;
        pthread_mutex_lock(&g_mu);
        while (g_live) {
            int64_t left = lim - warm_now_ms();
            if (left <= 0) break;
            if (warm_wait_flag_locked((uint32_t)left)) break;
        }
        exited = !g_live;
        pthread_mutex_unlock(&g_mu);
    }
    // ② 后台构建在途收拢（有界）：线程已退出时只剩别的后台路径，通常立刻返回。
    const int quiet = nvk_shader_warm_quiesce(WARM_STOP_QUIESCE_MS) == 0;
    // ③ 等清单落盘完成：只等标志、不碰文件；慢盘在这里被统一截止裁掉（旧文件保留、后台继续写）。
    pthread_mutex_lock(&g_mu);
    while (!atomic_load(&g_saved)) {
        int64_t left = deadline - warm_now_ms();
        if (left <= 0) break;
        if (warm_wait_flag_locked((uint32_t)left)) break;
    }
    const int saved = atomic_load(&g_saved);
    pthread_mutex_unlock(&g_mu);
    const int ok = saved && quiet && saver_ok;
    // ④ 线程处置：退出了就 join，没退出就 detach 交还（两种都不留僵尸、都不无界等）。
    pthread_mutex_lock(&g_mu);
    int join_now = 0, detach_now = 0;
    if (g_thread_joinable) {
        g_thread_joinable = 0;
        if (g_live) detach_now = 1; else join_now = 1;
    }
    if (ok) g_stop_finished = 1;
    pthread_mutex_unlock(&g_mu);
    if (detach_now) {
        (void)pthread_detach(th);                   // 交还：线程退出时自己回收资源，不等它（它退出前仍会落盘）
        atomic_fetch_add(&g_detached, 1);
    } else if (join_now) {
        (void)pthread_join(th, NULL);               // g_live==0：线程已走到退出路径末尾，join 不阻塞
    }
    atomic_store(&g_retired, 1);   // Stop 之后不再起线程（与改前一致：本局不再预热）
    warm_log("nvk warm 停局：耗时 %lld 毫秒、线程退出 %s、清单落盘 %s、后台静默 %s、detach 累计 %u",
             (long long)(warm_now_ms() - t0), exited ? "是" : "否", saved ? "完成" : "未完成",
             quiet ? "完成" : "未完成", atomic_load(&g_detached));
    if (!ok)
        nvn_plat_log(NVN_PLAT_LOG_RED, "warm",
                     "【红】nvk warm 停局：没在 500 毫秒统一截止内完成（清单没落盘、旧文件保留、后台线程继续收尾；"
                     "这一段占用会话 700 毫秒硬界限）");
    warm_progress("收尾");
    warm_lane_log("final", ok);
    return ok ? 0 : 1;
}


int nvk_warm_active(void) {
    pthread_mutex_lock(&g_mu);
    int a = g_live;
    pthread_mutex_unlock(&g_mu);
    return a;
}

// 宿主读的进度（graphics/nvn/gfx/nvn/nvn_warm.h 的合同，与 iOS 同名同义）：任何线程，O(1)，只读原子量和一个小环，不碰回放 / 出图线程。
//   pending_first：首遇管线后台队列里已入队 + 正在建的条数（nvn_vk_pipe_demand.c；安卓首遇管线是排队后台建、有界等待，等不到就跳过这一笔）。
//   首遇的程序（着色器）在提交线程上同步准备、不跳过绘制，不计入。与 phase 无关，没有清单时也照填
int s2a_warm_progress(s2a_warm_state *o) {
    if (!o) return 0;
    const uint64_t now = warm_now_ns(), t0 = atomic_load(&g_wp_t0);
    const long done = warm_rows_done();
    *o = (s2a_warm_state){atomic_load(&g_wp_phase), atomic_load(&g_wp_why), atomic_load(&g_wp_total), done, 0,
                          t0 && now > t0 ? (double)(now - t0) / 1e9 : 0, nvn_vk_pipe_demand_pending()};
    if (o->phase == WARM_FRONT || o->phase == WARM_BG) o->rate = wp_sample(now, done);
    return 1;
}

void nvk_warm_totals(struct nvk_warm_totals *out) {
    if (!out) return;
    memset(out, 0, sizeof *out);
    out->prog_built = atomic_load(&g_prog_built);
    out->prog_failed = atomic_load(&g_prog_failed);
    out->pipe_built = atomic_load(&g_pipe_built);
    out->pipe_failed = atomic_load(&g_pipe_failed);
    out->ms = g_t0 ? (uint64_t)(warm_now_ms() - g_t0) : 0;
    out->why = atomic_load(&g_why);
}
