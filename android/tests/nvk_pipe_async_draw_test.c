// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// 新回放层「首用管线异步」的绘制级宿主用例：真 rp_draw.c / rp_pass.c（取管线、skip_safe、fresh / seen 标记）+ 真 nvn_vk_pipe_demand.c /
// nvn_pipe_pend.c（后台建管线、待定表、项标）+ 真 nvn_first_use.c（判定表、帧预算），后端与平台件用 t_nvn_replay.c 的替身。
// 建管线换成可控替身：按调用顺序给每次后台建一个闸（放行 / 延时放行 / 一直挡），建出的管线对象各不相同、记下自己的描述，
// 设管线时能核「这一笔拿到的是不是为它建的那条」。
// 期望值只从合同来（docs/设计_管线首用异步与跳过.md §2–3、nvn_first_use.h 的判定表、iOS pso_pend 语义），不读被测实现的输出：
//   可跳 = 不写 storage、不开 TF、每个目标本帧整张清过且近两帧画过；可跳的笔在帧预算内等、等不到就跳；
//   不可跳的笔按 unsafe 上限等，0 = 不设限；late 只挡可跳的笔，stuck 挡一切；预算按单调钟扣、每帧重置；
//   停局后在途的结果不得发布进下一局。
// 运行：nvk_pipe_async_draw_test main | unbounded（两组开关值各一个进程：开关值在进程内只读一次）。
#define main replay_fixture_main
#define nvn_gpu_pipe_get fixture_pipe_get
#define nvn_gpu_set_pipe fixture_set_pipe
#define nvn_plat_flag fixture_plat_flag
#define nvn_gpu_draw fixture_draw
#define nvn_gpu_cpipe_get fixture_cpipe_get
#define nvn_prog_snap_get fixture_prog_snap_get
#define rp_shader_resolve fixture_shader_resolve
#define rp_shader_resolve_compute fixture_resolve_compute
#include "../../graphics/nvn/tests/t_nvn_replay.c"
#undef rp_shader_resolve_compute
#undef rp_shader_resolve
#undef nvn_prog_snap_get
#undef nvn_gpu_cpipe_get
#undef nvn_gpu_draw
#undef nvn_plat_flag
#undef nvn_gpu_set_pipe
#undef nvn_gpu_pipe_get
#undef main

#include <pthread.h>
#include <time.h>
#include <stdatomic.h>
#include "nvn_vk_pipe_demand.h"
#include "nvn_first_use.h"

int nvn_plat_flag(const char *name, int dflt);
void nvk_pipe_demand_worker_enter(void) {}
void nvk_pipe_demand_waiting(const nvn_gpu_pipe_desc *d) { (void)d; }
nvn_gpu_rc nvn_gpu_pipe_get(const nvn_gpu_pipe_desc *d, int mode, nvn_gpu_pipe *out, nvn_gpu_err *err);
void nvn_gpu_set_pipe(nvn_gpu_cmd c, nvn_gpu_pipe p);
void nvn_gpu_draw(nvn_gpu_cmd c, const nvn_gpu_draw_args *a);
int nvn_gpu_pipe_lookup(const nvn_gpu_pipe_desc *d, nvn_gpu_pipe *out);
void nvn_vk_pipe_demand_test_worker_pause(int on);
uint64_t rp_fu_claim_count(void);

// ---------- 开关：两组值（进程参数选） ----------
static int g_reflect_override, g_claim_override;
void rp_lf_split_take(uint64_t out[4]);   // rp_draw.c 长帧拆账：0 取程序、1 建图形管线、2 建计算管线、3 等后台（墙钟纳秒，取走清零）
static int g_peek;   // 首遇推演（nvk_fu_peek）：推演用例打开
static int g_item_ms = 20, g_frame_ms = 100, g_unsafe_ms = 300;
int nvn_plat_flag(const char *name, int dflt) {
    if (!strcmp(name, "nvk_fu_reflect_safe")) return g_reflect_override < 0 ? dflt : g_reflect_override;
    if (!strcmp(name, "nvk_fu_peek")) return g_peek;
    if (!strcmp(name, "nvk_pipe_async")) return 1;
    if (!strcmp(name, "nvk_fu_claim")) return g_claim_override < 0 ? dflt : g_claim_override;
    if (!strcmp(name, "fu_item_ms")) return g_item_ms;
    if (!strcmp(name, "fu_frame_ms")) return g_frame_ms;
    if (!strcmp(name, "fu_unsafe_ms")) return g_unsafe_ms;
    return fixture_plat_flag(name, dflt);
}

static uint64_t now_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }
static void sleep_ms(unsigned ms) { struct timespec t = {(time_t)(ms / 1000), (long)(ms % 1000) * 1000000L}; nanosleep(&t, NULL); }

// ---------- 建管线替身：后端缓存 + 按调用序号的闸 ----------
enum { MAXP = 512, GATE_OPEN = 0, GATE_HOLD = 1 };   // 单次大提交用例（c_peek_big_submit）一次就 200 条
struct fpipe { struct nvn_gpu_pipe_s s; nvn_gpu_pipe_desc d; int session; };
static struct fpipe g_p[MAXP]; static int g_np;
static pthread_mutex_t g_bmu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_bcv = PTHREAD_COND_INITIALIZER;
static int g_gate[MAXP];          // 第 k 次后台建（从 0 数）的闸；缺省放行
static int g_bg_builds, g_fg_builds, g_bg_entered;
static int g_session = 1;         // 当前「后端会话」号：建出的管线带上它，设管线时核不能用上一局的
static pthread_t g_main;
static void gate_reset(void) { pthread_mutex_lock(&g_bmu); memset(g_gate, 0, sizeof g_gate); g_bg_builds = g_fg_builds = g_bg_entered = 0; pthread_mutex_unlock(&g_bmu); }
static void gate_hold(int k) { pthread_mutex_lock(&g_bmu); g_gate[k] = GATE_HOLD; pthread_mutex_unlock(&g_bmu); }
static void gate_open(int k) { pthread_mutex_lock(&g_bmu); g_gate[k] = GATE_OPEN; pthread_cond_broadcast(&g_bcv); pthread_mutex_unlock(&g_bmu); }
static int bg_entered(void) { pthread_mutex_lock(&g_bmu); int n = g_bg_entered; pthread_mutex_unlock(&g_bmu); return n; }
static int same_desc(const nvn_gpu_pipe_desc *a, const nvn_gpu_pipe_desc *b) { return !memcmp(a, b, sizeof *a); }
nvn_gpu_rc nvn_gpu_pipe_get(const nvn_gpu_pipe_desc *d, int mode, nvn_gpu_pipe *out, nvn_gpu_err *err) {
    (void)mode; if (err) memset(err, 0, sizeof *err);
    const int bg = !pthread_equal(pthread_self(), g_main);
    pthread_mutex_lock(&g_bmu);
    const int sess = g_session;   // 开建时的会话：卡在闸里跨过停局的那条仍属于上一局（真后端里它用的是上一局的着色器与设备对象）
    if (bg) { int k = g_bg_entered++; while (k < MAXP && g_gate[k] == GATE_HOLD) pthread_cond_wait(&g_bcv, &g_bmu); g_bg_builds++; }
    else g_fg_builds++;
    struct fpipe *p = NULL;
    for (int i = 0; i < g_np && !p; i++) if (g_p[i].session == sess && same_desc(&g_p[i].d, d)) p = &g_p[i];
    if (!p && g_np < MAXP) { p = &g_p[g_np++]; p->d = *d; p->session = sess; }
    pthread_mutex_unlock(&g_bmu);
    *out = p ? &p->s : NULL;
    return (nvn_gpu_rc){p ? NVN_GPU_OK : NVN_GPU_E_OOM};
}
int nvn_gpu_pipe_lookup(const nvn_gpu_pipe_desc *d, nvn_gpu_pipe *out) {
    pthread_mutex_lock(&g_bmu);
    struct fpipe *p = NULL;
    for (int i = 0; i < g_np && !p; i++) if (g_p[i].session == g_session && same_desc(&g_p[i].d, d)) p = &g_p[i];
    pthread_mutex_unlock(&g_bmu);
    if (out) *out = p ? &p->s : NULL;
    return p != NULL;
}
static const struct fpipe *g_last_set; static int g_bad_draw;
static int g_alt_sh, g_foreign_draw;   // 同身份换程序用例：本帧程序换用另一组着色器句柄；画下去的管线不是按本帧程序的着色器建的就记一次   // 画下去的这一笔用的管线不是为它的图元建的 / 是上一局的
// 推演用例：设过的管线依次记下；后端调用序列摘要（设管线的整份描述 + 绘制参数，按调用顺序混进去）
static const struct fpipe *g_set_log[64]; static int g_nset; static uint64_t g_trace;
static uint64_t trace_mix(uint64_t h, const void *p, size_t n) { const uint8_t *b = p; for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; } return h; }
void nvn_gpu_set_pipe(nvn_gpu_cmd c, nvn_gpu_pipe p) {
    g_last_set = (const struct fpipe *)p;
    if (g_nset < 64) g_set_log[g_nset++] = g_last_set;
    if (g_last_set) g_trace = trace_mix(g_trace, &g_last_set->d, sizeof g_last_set->d);
    fixture_set_pipe(c, p);
}
void nvn_gpu_draw(nvn_gpu_cmd c, const nvn_gpu_draw_args *a) {
    if (!g_last_set || g_last_set->session != g_session || g_last_set->d.prim != a->prim) g_bad_draw++;
    if (g_last_set && (g_last_set->d.st[0].sh != g_fprog.sh[0] || g_last_set->d.st[1].sh != g_fprog.sh[1])) g_foreign_draw++;
    g_trace = trace_mix(g_trace, a, sizeof *a);
    fixture_draw(c, a);
}

// ---------- 程序借用替身：只认当前程序的身份 ----------
static int g_borrows, g_returns;
int rp_shader_prog_borrow(const uint8_t identity[32], const struct rp_prog **out) {
    // q_env 每帧重填程序，后台借用要看到稳定的那一份。
    static _Thread_local struct rp_prog snapshot;
    pthread_mutex_lock(&g_bmu);
    snapshot = g_fprog;
    pthread_mutex_unlock(&g_bmu);
    if (memcmp(identity, snapshot.identity, 32)) { *out = NULL; return 0; }
    __atomic_fetch_add(&g_borrows, 1, __ATOMIC_RELAXED); *out = &snapshot; return 1;
}
void rp_shader_prog_return(const uint8_t identity[32]) { (void)identity; __atomic_fetch_add(&g_returns, 1, __ATOMIC_RELAXED); }

// ---------- 一帧：清目标（可选）→ 可选绑 SSBO / 开 TF → 若干笔绘制；返回这次提交的墙钟（毫秒） ----------
enum { F_CLEAR = 1, F_SSBO = 2, F_TF = 4, F_READONLY = 8, F_STORAGE = 16, F_QUERY = 32, F_OCC = 64 };
static int prim_count(int prim) { return prim == 0 ? 1 : (prim == 1 || prim == 3) ? 2 : 3; }
static double run_frame(uint64_t frame, int flags, const int *prims, int n) {
    nvn_be_set_frame(frame);
    pthread_mutex_lock(&g_bmu);
    stream s = {0}; q_env(&s);
    if (g_alt_sh) { g_fprog.sh[0] = &g_fsh[2]; g_fprog.sh[1] = &g_fsh[3]; }   // 同身份、另一组着色器（出库版撤下后现编版以同一身份发布）
    if (flags & F_READONLY) g_fprog.fu_readonly_stages = 3;
    if (flags & F_STORAGE) {
        g_fprog.fu_readonly_stages = 1;
        g_fprog.fu_storage_stages = 2;
    }
    memset(g_fprog.identity, 0, sizeof g_fprog.identity); g_fprog.identity[0] = 0x5a; g_fprog.identity[31] = 0xa5;   // 有内容身份才走异步
    pthread_mutex_unlock(&g_bmu);
    if (flags & F_QUERY) q_counter(&s, OP_RESET_COUNTER, NVN_COUNTER_TYPE_SAMPLES_PASSED, NULL);
    if (flags & F_CLEAR) { p_clear_color *cc = put(&s, OP_CLEAR_COLOR, sizeof *cc); cc->index = 0; cc->mask = 0xf; cc->rgba[3] = 1; }
    if (flags & F_SSBO) { p_bind_buf *b = put(&s, OP_BIND_SSBO, sizeof *b); b->stage = 1; b->index = 0; b->addr = 0x10000; b->size = 64; }
    if (flags & F_TF) { p_tf_state *t = put(&s, OP_TF_STATE, sizeof *t); t->what = 0; }
    if (flags & F_OCC) q_counter(&s, OP_RESET_COUNTER, NVN_COUNTER_TYPE_SAMPLES_PASSED, NULL);   // 复位遮挡计数：之后的笔在计数段里
    for (int i = 0; i < n; i++) { p_draw *d = put(&s, OP_DRAW, sizeof *d); d->prim = (uint32_t)prims[i]; d->count = (uint32_t)prim_count(prims[i]); d->instances = 1; }
    end(&s);
    const uint64_t t0 = now_ns(); submit1(&s); const double ms = (double)(now_ns() - t0) / 1e6;
    fake_complete(NVN_GPU_DONE_OK);
    return ms;
}
static const int TRI[] = {4};
// 后台建完第 k 次（从 0 数）为止：按事件等，不设墙钟上限（挂死交门禁分组超时）
static int wait_bg_built(int k) { for (;;) { pthread_mutex_lock(&g_bmu); int b = g_bg_builds; pthread_mutex_unlock(&g_bmu); if (b > k) return 1; sleep_ms(1); } }
// 放闸后等结果真发布进待取表（需求模块 published 涨过放闸前的值）再画下一帧：后台建好（g_bg_builds）在发布之前，
//   中间若下一帧先到，那笔管线还挂着「卡住」标记，同管线直接跳过（0 ms），用例 6 就红在「建好后照画」。
//   一台测试主机上 16 路并跑：只等建好 80 次红 16 次（全在 :212，现场 gdraws=0、第 2 帧 0 ms、built=1）；等发布 128 次全绿。
static uint64_t demand_published(void) { struct nvn_pipe_demand_stats st; nvn_vk_pipe_demand_stats(&st); return st.published; }
static int open_and_wait_published(int k) {
    const uint64_t p0 = demand_published();
    gate_open(k);
    if (!wait_bg_built(k)) return 0;
    while (demand_published() <= p0) sleep_ms(1);   // 按事件等发布，不设墙钟上限
    return 1;
}
// 等待超时次数（需求模块：一笔按上限等、到点没建好 = 1 次）。「第二笔不再等」「不按首用等」按这个计数判，不量墙钟
static uint64_t demand_timeouts(void) { struct nvn_pipe_demand_stats st; nvn_vk_pipe_demand_stats(&st); return st.timeouts; }
// 等到就放闸：提交线程进入「等后台建好」时（rp_draw.c 在 nvn_vk_pipe_demand_wait 之前调宿主阻塞段 nvn_plat_host_block_begin），
//   当场放第 k 次的闸。原先用定时线程 60 / 80 / 400 ms 后放，拿墙钟赌两件先后：放闸线程不晚过 unsafe 上限（晚了这笔超时跳过）、
//   提交线程在放闸前已开始计时（晚了量到的 ms 不足）——负载高时都会输（12-11 main 门禁先红后绿）。现在按事件，先后由代码定
static _Atomic int g_open_on_wait = -1;
static _Atomic unsigned g_waits;   // 提交线程进入宿主阻塞段（等后台建 / 现场建）的次数
void nvn_plat_host_block_begin(void) {
    if (!pthread_equal(pthread_self(), g_main)) return;
    atomic_fetch_add(&g_waits, 1);
    const int k = atomic_exchange(&g_open_on_wait, -1);
    if (k >= 0) gate_open(k);
}
void nvn_plat_host_block_end(void) {}
static void open_on_wait(int k) { atomic_store(&g_open_on_wait, k); }
// 首用等待按「为什么不可跳」分类的读数（rp_draw.c rp_fu_wait_count；下标同那里的 RP_FU_NO_*）：「等到建好才画」判的是这一笔
//   按哪条不可跳的理由在等——判定错成可跳时理由会变成 0（可跳），断言就红。原先靠「60 ms 放闸晚于单项上限」间接拦，现在直接看判定
uint64_t rp_fu_wait_count(int why);
enum { FU_OK = 0, FU_STORAGE = 1, FU_STEADY = 3, FU_OCCL = 5 };
static void session_begin(void) {
    pass_fresh(); g_gdraws = 0; g_bad_draw = 0; g_last_set = NULL; gate_reset();
    pthread_mutex_lock(&g_bmu); g_session++; pthread_mutex_unlock(&g_bmu);
    nvn_vk_pipe_demand_start();
    CHECK(nvn_vk_pipe_demand_worker_count() == 1);   // 前提：本局后台 worker 真起来了（没起来时被测的笔会走前台同步建，后面的断言全错位）
}
// 停局 + 放开所有闸 + 按事件等旧 worker 真退出：产品的 stop 只有界等 worker（卡在闸里的那条要等放闸后才退出），
//   不等它退出就进下一个用例，下一局 start 会因旧 worker 还在跑而不启动（负载高时 11-21 车道偶发红在用例 6）
static void session_end(void) {
    nvn_vk_pipe_demand_stop(); for (int k = 0; k < MAXP; k++) gate_open(k);
    while (!nvn_vk_pipe_demand_quiescent()) sleep_ms(1);
}
// 目标先画两帧（三角形，后台建、闸开着）：第 3 帧起这张目标「近两帧画过」
static void steady_target(void) {
    CHECK(run_frame(1, F_CLEAR, TRI, 1) >= 0 && g_gdraws == 1);
    CHECK(run_frame(2, F_CLEAR, TRI, 1) >= 0 && g_gdraws == 2);
}
static int g_case_fail;
#define CASE_BEGIN() int f0_ = g_fail
#define CASE_END(name) do { printf("%s %s\n", g_fail == f0_ ? "通" : "【红】", name); if (g_fail != f0_) g_case_fail++; } while (0)

// 1) 可跳的笔（目标本帧清过、近两帧画过、不写 storage）：后台还没建好 → 等到单项上限就跳，不画；同一管线再来一笔：late 项标，直接跳不再等。
//    闸放开、建好之后：下一帧画出来，用的是后台为它建的那条（提交线程没自己建）。
static void c_steady_skip(void) {
    CASE_BEGIN(); session_begin(); steady_target();
    const int k = bg_entered(); gate_hold(k);
    const int pts2[] = {0, 0};
    const uint64_t to0 = demand_timeouts();
    const double ms = run_frame(3, F_CLEAR, pts2, 2);
    CHECK(g_gdraws == 2);                                         // 两笔都跳了
    CHECK(ms >= g_item_ms - 2);                                   // 第一笔等满单项上限（下界：负载只会更长）
    CHECK(demand_timeouts() == to0 + 1);                          // 第二笔 late、不再等：只有第一笔那一次超时
    CHECK(open_and_wait_published(k));
    const int fg0 = g_fg_builds;
    const int pts1[] = {0};
    run_frame(4, F_CLEAR, pts1, 1);
    CHECK(g_gdraws == 3 && g_bad_draw == 0 && g_fg_builds == fg0);
    session_end(); CASE_END("可跳的笔：等满单项上限后跳过、late 后同管线直接跳、建好后下一帧照画");
}
// 1b) 同一程序身份换了一组着色器（出库版被绑定核对拒收或输出核对撤下，现编版以同一身份发布）：首遇队列按「描述去句柄 + 身份」认活，
//    手里那条是按旧着色器建的。期望：第二帧画下去的管线是按新着色器建的（布局项顺序可能不同，配错就是「绑定项类别 != 布局」整段失败）。
uint64_t rp_fu_foreign_count(void);
static void c_same_ident_new_shaders(void) {
    CASE_BEGIN(); session_begin();
    run_frame(1, F_CLEAR, TRI, 1);
    CHECK(g_gdraws == 1 && g_foreign_draw == 0 && g_last_set && g_last_set->d.st[0].sh == &g_fsh[0]);
    const uint64_t f0 = rp_fu_foreign_count();
    g_alt_sh = 1;
    run_frame(2, F_CLEAR, TRI, 1);
    g_alt_sh = 0;
    CHECK(g_gdraws == 2);
    CHECK(g_foreign_draw == 0);                                              // 没拿旧着色器的管线画
    CHECK(g_last_set && g_last_set->d.st[0].sh == &g_fsh[2] && g_last_set->d.st[1].sh == &g_fsh[3]);
    printf("同身份换着色器：画错管线 %d 笔，队列交回被拒 %llu 次\n", g_foreign_draw, (unsigned long long)(rp_fu_foreign_count() - f0));
    g_foreign_draw = 0;
    session_end(); CASE_END("同身份换着色器：不用首遇队列里按旧着色器建的管线");
}
// 2) 目标第一帧（没有近两帧画过的证据）：不可跳，一直等到后台建好才画（等的时长 ≥ 放闸时刻）。
static void c_first_frame_waits(void) {
    CASE_BEGIN(); session_begin();
    const int k = bg_entered(); gate_hold(k);
    const unsigned w0 = atomic_load(&g_waits); const uint64_t to0 = demand_timeouts(), why0 = rp_fu_wait_count(FU_STEADY), ok0 = rp_fu_wait_count(FU_OK); open_on_wait(k);
    run_frame(1, F_CLEAR, TRI, 1);
    CHECK(g_gdraws == 1 && g_bad_draw == 0);
    CHECK(atomic_load(&g_waits) > w0 && demand_timeouts() == to0);   // 真进了等待、没超时：等到建好才画
    CHECK(rp_fu_wait_count(FU_STEADY) == why0 + 1 && rp_fu_wait_count(FU_OK) == ok0);   // 按「目标近两帧没画」不可跳在等
    session_end(); CASE_END("首帧目标：不跳，等到建好再画");
}
// 3) 绑了存储缓冲（可能写 storage）：目标虽然满足清过 + 近两帧画过，也不可跳，等到建好才画。
static void c_ssbo_waits(void) {
    CASE_BEGIN(); session_begin(); steady_target();
    const int k = bg_entered(); gate_hold(k);
    const unsigned w0 = atomic_load(&g_waits); const uint64_t to0 = demand_timeouts(), why0 = rp_fu_wait_count(FU_STORAGE), ok0 = rp_fu_wait_count(FU_OK); open_on_wait(k);
    const int pts1[] = {0};
    run_frame(3, F_CLEAR | F_SSBO, pts1, 1);
    CHECK(g_gdraws == 3 && g_bad_draw == 0);
    CHECK(atomic_load(&g_waits) > w0 && demand_timeouts() == to0);
    CHECK(rp_fu_wait_count(FU_STORAGE) == why0 + 1 && rp_fu_wait_count(FU_OK) == ok0);   // 按「写 storage」不可跳在等
    session_end(); CASE_END("绑了 SSBO：不跳，等到建好再画");
}
// 3b) 正在计遮挡（复位了 SAMPLES_PASSED 之后的笔）：目标虽然满足清过 + 近两帧画过，也不可跳，等到建好才画——跳了游戏读到的计数偏低。
//     前两帧也带同样的复位：本局第一次碰计数器那一下不计（first_reset_not_counted），到第 3 帧计数段已声明
static void c_occl_waits(void) {
    CASE_BEGIN(); session_begin();
    CHECK(run_frame(1, F_CLEAR | F_OCC, TRI, 1) >= 0 && g_gdraws == 1);
    CHECK(run_frame(2, F_CLEAR | F_OCC, TRI, 1) >= 0 && g_gdraws == 2);
    const int k = bg_entered(); gate_hold(k);
    const unsigned w0 = atomic_load(&g_waits); const uint64_t to0 = demand_timeouts(), why0 = rp_fu_wait_count(FU_OCCL), ok0 = rp_fu_wait_count(FU_OK); open_on_wait(k);
    const int pts1[] = {0};
    run_frame(3, F_CLEAR | F_OCC, pts1, 1);
    CHECK(g_gdraws == 3 && g_bad_draw == 0);
    CHECK(atomic_load(&g_waits) > w0 && demand_timeouts() == to0);
    CHECK(rp_fu_wait_count(FU_OCCL) == why0 + 1 && rp_fu_wait_count(FU_OK) == ok0);   // 按「正在计遮挡」不可跳在等
    session_end(); CASE_END("正在计遮挡：不跳，等到建好再画");
}
// 4) 开着变换反馈：不能算成「首用跳过」。新层整笔按未接 transform_feedback_active 具名拒画（在取管线之前），不进后台建、不计首用跳过。
static void c_tf_not_fu_skip(void) {
    CASE_BEGIN(); session_begin(); steady_target();
    const int k = bg_entered(); gate_hold(k);
    const uint64_t tf0 = nvn_unimpl_count("draw", "transform_feedback_active");
    const int pts1[] = {0};
    const uint64_t to0 = demand_timeouts();
    run_frame(3, F_CLEAR | F_TF, pts1, 1);
    CHECK(g_gdraws == 2 && nvn_unimpl_count("draw", "transform_feedback_active") == tf0 + 1);
    CHECK(bg_entered() == k && demand_timeouts() == to0);        // 没交后台建，也没按首用等（一次等待超时都没有）
    { stream e = {0}; p_tf_state *tt = put(&e, OP_TF_STATE, sizeof *tt); tt->what = 1; end(&e); submit1(&e); fake_complete(NVN_GPU_DONE_OK); }
    session_end(); CASE_END("开着 TF：按未接具名拒画，不算首用跳过、不交后台建");
}
// 5) 帧预算按单调钟扣：同一帧里 5 条不同的新管线都可跳；单项上限 item，预算 frame。
//    期望：这一帧等待合计不超过帧预算（加一个时钟粒度的余量），5 笔都跳；下一帧预算重置，没打项标（预算裁短的）那条又能等满单项上限。
static void c_frame_budget(void) {
    CASE_BEGIN(); session_begin(); steady_target();
    g_claim_override = 1;
    const uint64_t claims = rp_fu_claim_count();
    const int fg = g_fg_builds;
    nvn_vk_pipe_demand_test_worker_pause(1);
    const int five[] = {0, 1, 3, 5, 6};
    const uint64_t to0 = demand_timeouts();
    const double ms = run_frame(3, F_CLEAR, five, 5);
    CHECK(g_gdraws == 2);
    CHECK(ms >= g_frame_ms - 3);                                  // 5 笔各可等 item、合计超过预算：预算一定用满（下界）
    // 预算 frame = 100、单项 item = 30：至多前 4 笔真等（30 + 30 + 30 + 剩下的 10），第 5 笔没预算不等；预算失效时 5 笔都等 = 5 次。
    //   负载高时单笔等得更久、预算更早用完，超时只会更少，所以判「≤ 4」
    CHECK(demand_timeouts() - to0 <= 4);
    const int last[] = {6};
    const uint64_t to1 = demand_timeouts();
    const double ms2 = run_frame(4, F_CLEAR, last, 1);           // 第 5 条在上一帧是「预算用完」跳的，不打 late：新一帧照常等满单项上限
    CHECK(g_gdraws == 2 && ms2 >= g_item_ms - 2 && demand_timeouts() == to1 + 1);
    CHECK(rp_fu_claim_count() == claims && g_fg_builds == fg);    // 等待预算仍控制可跳笔，即使不可跳笔的接手已启用
    g_claim_override = 0;
    session_end(); CASE_END("帧预算：单调钟扣、用完即跳、下一帧重置");
}

// 扣住出队，消除 claim 与 worker 谁先取到的竞态；关闭时必须由常规等待保留队列项。
static void c_claim(int setting) {
    CASE_BEGIN(); session_begin();
    g_claim_override = setting;
    nvn_vk_pipe_demand_test_worker_pause(1);
    const uint64_t claims = rp_fu_claim_count(), timeouts = demand_timeouts(), published = demand_published();
    uint64_t sp0[4]; rp_lf_split_take(sp0);   // 长帧拆账清零
    run_frame(1, F_CLEAR, TRI, 1);
    uint64_t sp[4]; rp_lf_split_take(sp);
    if (setting != 0) {
        CHECK(sp[1] > 0 && sp[3] == 0);                           // 长帧拆账：接手当场建记进「建图形管线」，没有等后台
        CHECK(rp_fu_claim_count() == claims + 1 && g_fg_builds == 1 && bg_entered() == 0);
        CHECK(g_gdraws == 1 && g_bad_draw == 0 && demand_timeouts() == timeouts);
        CHECK(nvn_vk_pipe_demand_pending() == 0);
    } else {
        CHECK(rp_fu_claim_count() == claims && g_fg_builds == 0 && bg_entered() == 0);
        CHECK(g_gdraws == 0 && demand_timeouts() == timeouts + 1);
        CHECK(sp[3] > 0 && sp[1] == 0);                           // 长帧拆账：关接手时等后台记进「等后台」，提交线程没建
        CHECK(nvn_vk_pipe_demand_pending() == 1);
        nvn_vk_pipe_demand_test_worker_pause(0);
        while (demand_published() <= published) sleep_ms(1);
        run_frame(2, F_CLEAR, TRI, 1);
        CHECK(g_gdraws == 1 && g_bad_draw == 0 && g_fg_builds == 0 && bg_entered() == 1);
    }
    nvn_vk_pipe_demand_test_worker_pause(0);
    g_claim_override = 0;
    session_end();
    printf("首用接手：override=%d\n", setting);
    CASE_END(setting == 0 ? "不可跳的笔：关闭接手，常规等待后由后台建" : "不可跳的笔：接手队中管线并当场建成");
}
// 6) 不可跳的笔按 unsafe 上限等，等满就跳并打 stuck；同管线再来一笔（同样不可跳）立即跳；放闸建好后下一帧画出来。
static void c_stuck_cap(void) {
    CASE_BEGIN(); session_begin();
    const int k = bg_entered(); gate_hold(k);
    const int tri2[] = {4, 4};
    const uint64_t to0 = demand_timeouts();
    const double ms = run_frame(1, F_CLEAR, tri2, 2);
    CHECK(g_gdraws == 0);
    CHECK(ms >= g_unsafe_ms - 3);                                 // 第一笔等满上限（下界）
    CHECK(demand_timeouts() == to0 + 1);                          // 第二笔 stuck、不再等：只有第一笔那一次超时
    CHECK(open_and_wait_published(k));
    run_frame(2, F_CLEAR, TRI, 1);
    CHECK(g_gdraws == 1 && g_bad_draw == 0);
    session_end(); CASE_END("不可跳的笔：等满 unsafe 上限后跳过、stuck 后同管线直接跳、建好后照画");
}
// 7) 停局时在途构建超出有界等待：旧 worker 保持归属，不能启动下一局 worker；旧线程退出后才允许重启。
static void c_stop_discards(void) {
    CASE_BEGIN(); session_begin();
    const int k0 = bg_entered(); gate_hold(k0);
    run_frame(1, F_CLEAR, TRI, 1);
    CHECK(g_gdraws == 0);
    nvn_vk_pipe_demand_stop();
    CHECK(!nvn_vk_pipe_demand_quiescent());                        // 超时仍保留旧的可 join worker
    CHECK(nvn_vk_pipe_demand_worker_count() == 1);
    nvn_vk_pipe_demand_start();
    CHECK(nvn_vk_pipe_demand_worker_count() == 1);                  // 不创建重叠 worker
    CHECK(bg_entered() == k0 + 1);
    gate_open(k0);
    while (!nvn_vk_pipe_demand_quiescent()) sleep_ms(1);            // 按事件等旧 worker 退出，不设墙钟上限
    CHECK(nvn_vk_pipe_demand_worker_count() == 0);
    pass_fresh(); g_gdraws = 0; g_bad_draw = 0; g_last_set = NULL;
    pthread_mutex_lock(&g_bmu); g_session++; pthread_mutex_unlock(&g_bmu);
    nvn_vk_pipe_demand_start();
    run_frame(1, F_CLEAR, TRI, 1);
    CHECK(g_gdraws == 1 && g_bad_draw == 0);
    CHECK(bg_entered() == k0 + 2);                                 // 旧 worker 退出后才构建新一代
    session_end(); CASE_END("停局：旧 worker 未退出前不重启，回收后下一局再建");
}
// 8)（unbounded 组：fu_unsafe_ms = 0 = 不设限）不可跳的笔一直等到建好再画，不按某个分片超时跳过。
static void c_unbounded(void) {
    CASE_BEGIN(); session_begin();
    const int k = bg_entered(); gate_hold(k);
    const unsigned w0 = atomic_load(&g_waits); const uint64_t to0 = demand_timeouts(), why0 = rp_fu_wait_count(FU_STEADY); open_on_wait(k);
    run_frame(1, F_CLEAR, TRI, 1);
    CHECK(g_gdraws == 1 && g_bad_draw == 0);
    CHECK(atomic_load(&g_waits) > w0 && demand_timeouts() == to0 && rp_fu_wait_count(FU_STEADY) == why0 + 1);   // 不设限：按不可跳进了等待、等到有结果，不当超时
    session_end(); CASE_END("unsafe 上限 0（不设限）：一直等到建好再画");
}

// ---------- 首遇推演（rp_draw.c rp_peek.inc，nvk_fu_peek）----------
// 替身：着色器来源的推演入口照真解析给同一份程序（真解析替身 rp_shader_resolve 给的也是 g_fprog）；队列里排着的提交由用例给。
static int g_peek_prog = 1;
int rp_shader_peek(const struct rp_state *S, const struct rp_shader_req *q, const struct rp_prog **out) {
    (void)S; (void)q; *out = g_peek_prog ? &g_fprog : NULL; return g_peek_prog ? 0 : 1;
}
// 取库替身（nvk_shader.c rp_shader_peek_fetch 的合同）：「离线库里有」（g_lib_has）就在另一条线程上回调 done(ctx, 程序)，没有回调 NULL；
//   真解析替身 rp_shader_resolve 给的也是 g_fprog（= 回放到这笔时按「已发布」命中的那份）
static int g_lib_has = 1; static int g_fetch_calls; static _Atomic int g_fetch_done;   // 取库替身：交了几笔 / 回调跑完几笔
static _Atomic int g_fetch_busy;
int rp_shader_peek_fetch_busy(void) { return atomic_load(&g_fetch_busy); }
struct fake_fetch { void (*done)(void *, const struct rp_prog *); void *ctx; int has; };
static void *fake_fetch_main(void *a) { struct fake_fetch f = *(struct fake_fetch *)a; free(a); sleep_ms(2); f.done(f.ctx, f.has ? &g_fprog : NULL); atomic_fetch_add(&g_fetch_done, 1); return NULL; }
int rp_shader_peek_fetch(const struct rp_state *S, const struct rp_shader_req *q, void (*done)(void *, const struct rp_prog *), void *ctx) {
    (void)S; (void)q; g_fetch_calls++;
    struct fake_fetch *f = malloc(sizeof *f); if (!f) return -1;
    f->done = done; f->ctx = ctx; f->has = g_lib_has;
    pthread_t t; if (pthread_create(&t, NULL, fake_fetch_main, f)) { free(f); return -1; }
    pthread_detach(t); return 0;
}
static uint64_t g_aq_fake[16]; static int g_naq_fake;
int nvn_aq_peek(uint64_t *out, int cap) { int n = g_naq_fake < cap ? g_naq_fake : cap; memcpy(out, g_aq_fake, (size_t)n * sizeof *out); return n; }
uint64_t rp_peek_count(int c);   // rp_peek.inc 读数：6 踢出、7 后端已有、8 在建、9 程序不在手、18 交后台取库、100 取库后踢出、101 取库回调 NULL
void rp_peek_submit(const uint64_t *h, int n);
void rp_peek_on_shader_miss(void);
static int g_miss_trigger, g_miss_seen_kicks;
int rp_shader_resolve(const struct rp_shader_req *q, const struct rp_prog **out) {
    if (g_miss_trigger == 1) {
        g_miss_trigger = 2;
        const uint64_t k0 = rp_peek_count(6);
        rp_peek_on_shader_miss();
        g_miss_seen_kicks = (int)(rp_peek_count(6) - k0);
    }
    return fixture_shader_resolve(q, out);
}
static void peek_prog(void) {   // 同 q_env 的程序（不带属性、不带绑定、写全部颜色分量），有内容身份才走首遇异步
    pthread_mutex_lock(&g_bmu);
    memset(&g_fprog, 0, sizeof g_fprog); for (int st = 0; st < RP_PROG_INLINE_STAGES; ++st) for (int i = 0; i < RP_PROG_ENT_MAX; ++i) g_fprog.ent[st][i].src_reg2 = UINT16_MAX;
    g_fprog.sh[0] = &g_fsh[0]; g_fprog.sh[1] = &g_fsh[1]; g_fprog.color_out_mask = 0xffffffffu;
    g_fprog.identity[0] = 0x5a; g_fprog.identity[31] = 0xa5;
    pthread_mutex_unlock(&g_bmu);
}
static void put_rt2(stream *s, const tex_t *c0, const tex_t *c1, const tex_t *depth) {   // 两个颜色槽（c1 可空）+ 深度（可空）的紧凑记录，快照放在记录里
    p_set_rt r; memset(&r, 0, sizeof r); r.n = c1 ? 2 : 1; r.color[0] = c0; r.color[1] = c1; r.depth = depth;
    uint8_t *a = put(s, OP_SET_RT, set_rt_size(&r)); p_set_rt_c *h = set_rt_put(a, &r);
    const tex_t **pt = (const tex_t **)(h + 1); tex_t *snap = (tex_t *)(a + set_rt_snap_off(h)); uint32_t k = 0;
    if (c0) { snap[k] = *c0; pt[k] = &snap[k]; k++; }
    if (c1) { snap[k] = *c1; pt[k] = &snap[k]; k++; }
    if (depth) { snap[k] = *depth; pt[k] = &snap[k]; }
}
static void put_vp(stream *s) { p_viewports *vp = put(s, OP_VIEWPORTS, sizeof *vp); vp->n = 1; vp->v[0][2] = 64; vp->v[0][3] = 36; }
static void put_draw(stream *s, int prim) { p_draw *d = put(s, OP_DRAW, sizeof *d); d->prim = (uint32_t)prim; d->count = (uint32_t)prim_count(prim); d->instances = 1; }
static tex_t g_pk_c8, g_pk_c8b, g_pk_d24, g_pk_c16;
static uint64_t g_defer_src[1] = {7};   // 延后贴图句柄在「游戏内存」里的值（贴图号 7）
// 用例 1 / 2 的命令流：目标 RGBA8 + D24S8 →（延后绑一张贴图）→ 开混合 → 画 → 改深度比较 → 整屏清色 → 画 → 换目标 RGBA16F → 画。
//   改深度比较之后的整屏清色：回放只在开通道时才因深度模板状态变过重取管线（rp_pass.c pass_begin_colors 末尾），同一通道里只改深度模板
//   不重取（沿用上一条管线），所以要让第二笔开新通道，三笔才各是一条配方
static void peek_stream(stream *s) {
    peek_prog();
    g_pk_c8 = mk_tex(201, 0x100000, NVN_FORMAT_RGBA8, 64, 36, 1, 0);
    g_pk_d24 = mk_tex(202, 0x140000, NVN_FORMAT_DEPTH24_STENCIL8, 64, 36, 1, 0);
    g_pk_c16 = mk_tex(203, 0x180000, NVN_FORMAT_RGBA16F, 64, 36, 1, 0);
    put_rt2(s, &g_pk_c8, NULL, &g_pk_d24); put_vp(s);
    { p_bind_handles *b = put(s, OP_BIND_TEX, sizeof *b); b->stage = 1; b->first = 0; b->n = 1; b->defer = 1; b->src = (uint64_t)(uintptr_t)g_defer_src;
      const p_bind_pool_bases pb = {3, 0}; memcpy(b->h + 1, &pb, sizeof pb); }   // 回放到这条时读 g_defer_src、加池起点 3
    blend_st bl; memset(&bl, 0, sizeof bl); bl.target = 0; bl.src_rgb = NVN_BLEND_FUNC_SRC_ALPHA; bl.dst_rgb = NVN_BLEND_FUNC_ONE_MINUS_SRC_ALPHA;
    bl.src_a = NVN_BLEND_FUNC_ONE; bl.dst_a = NVN_BLEND_FUNC_ZERO; bl.eq_rgb = NVN_BLEND_EQUATION_ADD; bl.eq_a = NVN_BLEND_EQUATION_ADD;
    put_state(s, 0, &bl, sizeof bl);
    color_st cs; memset(&cs, 0, sizeof cs); cs.blend_en = 1; cs.logic_op = NVN_LOGIC_OP_COPY; cs.alpha_func = NVN_ALPHA_FUNC_ALWAYS; put_state(s, 1, &cs, sizeof cs);
    put_draw(s, 4);
    ds_st ds; memset(&ds, 0, sizeof ds); ds.dt = 1; ds.dw = 1; ds.df = NVN_DEPTH_FUNC_GEQUAL; ds.sf_f = ds.sf_b = NVN_STENCIL_FUNC_ALWAYS; put_state(s, 5, &ds, sizeof ds);
    { p_clear_color *cc = put(s, OP_CLEAR_COLOR, sizeof *cc); cc->index = 0; cc->mask = 0xf; }
    put_draw(s, 4);
    put_rt2(s, &g_pk_c16, NULL, NULL);
    put_draw(s, 4);
    end(s);
}
// 打开推演窗口：一帧首帧目标上一笔不可跳的首遇绘制（接手当场建之前记一次接手、开 1 秒窗口）
static void peek_open_window(void) {
    g_claim_override = 1;
    CHECK(run_frame(1, F_CLEAR, TRI, 1) >= 0 && g_gdraws == 1 && g_bad_draw == 0);
}
static int wait_published(uint64_t p) { while (demand_published() < p) sleep_ms(1); return 1; }   // 按事件等，不设墙钟上限（只等真踢出去的条数：负对照少踢时不挂死）
static int set_log_from(int np0, int n) {   // 设过的 n 条管线都是 g_p[np0 ..) 里后台为推演建的那几条，且各不相同
    if (g_nset != n) return 0;
    for (int i = 0; i < n; i++) {
        const int at = (int)(g_set_log[i] - g_p);
        if (at < np0 || at >= np0 + n) return 0;
        for (int j = 0; j < i; j++) if (g_set_log[j] == g_set_log[i]) return 0;
    }
    return 1;
}
// P1) 推演踢出的配方 = 真绘制的配方（逐字节）：三笔各一条（混合、深度比较、目标格式各不同）。推演之后后台建好，真回放三笔都从后端缓存命中
//     （后端按整份描述逐字节查，查到的就是推演踢出、后台建的那几条），提交线程没自己建、没接手。
//     推演不写录制：延后句柄记录的字节推演前后相同。负对照 S2A_PA_NEG=peek_state（推演不处理状态命令）：踢出数与「没自己建」都红
static void c_peek_three(void) {
    CASE_BEGIN(); g_peek = 1; session_begin(); peek_open_window();
    stream s = {0}; peek_stream(&s);
    nvn_be_set_frame(2);
    pthread_mutex_lock(&g_bmu); const int np0 = g_np; const int bg0 = g_bg_builds, fg0 = g_fg_builds; pthread_mutex_unlock(&g_bmu);
    const uint64_t k0 = rp_peek_count(6), c0 = rp_fu_claim_count(), p0 = demand_published(); const int d0 = g_gdraws;
    static uint8_t snap[sizeof s.b]; memcpy(snap, s.b, s.n);
    const uint64_t h = (uint64_t)(uintptr_t)s.b;
    rp_peek_submit(&h, 1);
    CHECK(rp_peek_count(6) == k0 + 3);                            // 推演踢出 3 条
    CHECK(!memcmp(snap, s.b, s.n));                               // 推演一个字节都没写录制
    CHECK(wait_published(p0 + (rp_peek_count(6) - k0)));
    g_nset = 0;
    submit1(&s); fake_complete(NVN_GPU_DONE_OK);
    pthread_mutex_lock(&g_bmu); const int bg1 = g_bg_builds, fg1 = g_fg_builds, np1 = g_np; pthread_mutex_unlock(&g_bmu);
    printf("推演三笔：踢出 %llu、后台建 %d、前台建 %d、接手 %llu、设管线 %d 次（读数）\n", (unsigned long long)(rp_peek_count(6) - k0), bg1 - bg0, fg1 - fg0,
           (unsigned long long)(rp_fu_claim_count() - c0), g_nset);
    CHECK(fg1 == fg0 && rp_fu_claim_count() == c0);              // 真绘制没自己建、没接手
    CHECK(bg1 == bg0 + 3 && np1 == np0 + 3);                      // 后台正好建了推演踢的 3 条，没有第 4 条配方
    CHECK(g_gdraws == d0 + 3 && g_bad_draw == 0);                 // 三笔都画了，用的是为它的图元建的
    CHECK(set_log_from(np0, 3));                                  // 三笔各用推演那 3 条里的一条（逐字节同配方）
    CHECK(np1 >= np0 + 3 && g_p[np0].d.dfmt == NVN_FORMAT_DEPTH24_STENCIL8 && g_p[np0 + 2].d.cfmt[0] == NVN_FORMAT_RGBA16F && !g_p[np0 + 2].d.dfmt);
    session_end(); g_peek = 0; g_claim_override = 0; CASE_END("首遇推演：踢出 3 条配方，真绘制逐字节命中、不自己建、不接手");
}
// P2) 推演之后的真回放与关推演逐字节相同：回放状态 rp_S、后端调用序列（设管线的整份描述 + 绘制参数，按顺序）。
//     负对照 S2A_PA_NEG=peek_write（推演写回录制：延后句柄改写记录）：「推演没写录制」红
static void c_peek_identical(void) {
    CASE_BEGIN();
    static struct rp_state st[2]; uint64_t tr[2] = {0, 0}; int dr[2] = {0, 0};
    for (int pass = 0; pass < 2; pass++) {
        g_peek = pass == 0; session_begin(); peek_open_window();
        stream s = {0}; peek_stream(&s);
        nvn_be_set_frame(2);
        if (g_peek) {
            static uint8_t snap[sizeof s.b]; memcpy(snap, s.b, s.n);
            const uint64_t h = (uint64_t)(uintptr_t)s.b, p0 = demand_published(), k0 = rp_peek_count(6);
            rp_peek_submit(&h, 1);
            CHECK(!memcmp(snap, s.b, s.n));
            CHECK(wait_published(p0 + (rp_peek_count(6) - k0)) && rp_peek_count(6) == k0 + 3);
        }
        const int d0 = g_gdraws; g_trace = 1469598103934665603ull;
        submit1(&s); fake_complete(NVN_GPU_DONE_OK);
        memcpy(&st[pass], &rp_S, sizeof rp_S); tr[pass] = g_trace; dr[pass] = g_gdraws - d0;
        CHECK(g_bad_draw == 0);
        session_end();
    }
    g_peek = 0; g_claim_override = 0;
    CHECK(dr[0] == 3 && dr[1] == 3);
    CHECK(!memcmp(&st[0], &st[1], sizeof st[0]));                // 回放状态逐字节相同
    CHECK(tr[0] == tr[1]);                                        // 后端调用序列相同
    CHECK(st[0].tex[1][0] == 7 + 3);                              // 延后句柄照回放时读（贴图号 7 + 池起点 3）
    CASE_END("首遇推演：开 / 关推演，真回放的回放状态与后端调用序列逐字节相同");
}
// P3) 超集通道：第一笔只写槽 0，同一通道里后面一笔写槽 0、1。真回放第一笔开通道就挂两槽（规划往后看），配方里槽 1 有格式；
//     推演同样往后规划，踢出的第一条配方带槽 1 的格式，真回放命中。负对照 S2A_PA_NEG=peek_plan（推演只按本笔的槽）：红
static void c_peek_superset(void) {
    CASE_BEGIN(); g_peek = 1; session_begin(); peek_open_window();
    stream s = {0}; peek_prog();
    g_pk_c8 = mk_tex(211, 0x100000, NVN_FORMAT_RGBA8, 64, 36, 1, 0);
    g_pk_c8b = mk_tex(212, 0x140000, NVN_FORMAT_RGBA8, 64, 36, 1, 0);
    g_pk_c16 = mk_tex(213, 0x180000, NVN_FORMAT_RGBA16F, 64, 36, 1, 0);
    put_rt2(&s, &g_pk_c8, &g_pk_c16, NULL); put_vp(&s);
    chmask_st m0 = {0x000fu}, m1 = {0x00ffu};
    put_state(&s, 2, &m0, sizeof m0); put_draw(&s, 4);
    put_state(&s, 2, &m1, sizeof m1); put_draw(&s, 4);
    end(&s);
    nvn_be_set_frame(2);
    pthread_mutex_lock(&g_bmu); const int np0 = g_np, fg0 = g_fg_builds; pthread_mutex_unlock(&g_bmu);
    const uint64_t k0 = rp_peek_count(6), p0 = demand_published(), c0 = rp_fu_claim_count();
    const uint64_t h = (uint64_t)(uintptr_t)s.b;
    rp_peek_submit(&h, 1);
    CHECK(wait_published(p0 + (rp_peek_count(6) - k0)) && rp_peek_count(6) == k0 + 2);
    pthread_mutex_lock(&g_bmu);
    const int first_ok = g_np >= np0 + 2 && g_p[np0].d.chmask.mask == 0x000fu && g_p[np0].d.cfmt[0] == NVN_FORMAT_RGBA8 && g_p[np0].d.cfmt[1] == NVN_FORMAT_RGBA16F;
    pthread_mutex_unlock(&g_bmu);
    CHECK(first_ok);                                              // 第一笔的配方：只写槽 0，但通道挂两槽（槽 1 有格式）
    g_nset = 0; const int d0 = g_gdraws;
    submit1(&s); fake_complete(NVN_GPU_DONE_OK);
    pthread_mutex_lock(&g_bmu); const int fg1 = g_fg_builds; pthread_mutex_unlock(&g_bmu);
    CHECK(fg1 == fg0 && rp_fu_claim_count() == c0 && g_gdraws == d0 + 2 && g_bad_draw == 0 && set_log_from(np0, 2));
    session_end(); g_peek = 0; g_claim_override = 0; CASE_END("首遇推演：超集通道按往后规划的挂法求配方（后面会写的槽带格式）");
}
// P4) 跨提交：提交 A 设目标、开混合、画一笔三角形；队列里排着的提交 B 只画一笔线（状态全靠 A 留下的）。推演 A 时接着推到 B，
//     B 那笔的配方带着 A 的目标与混合；之后真回放 A、B 都命中。负对照 S2A_PA_NEG=peek_queue（不看排着的提交）：红
static void c_peek_queued(void) {
    CASE_BEGIN(); g_peek = 1; session_begin(); peek_open_window();
    stream a = {0}; peek_prog();
    g_pk_c8 = mk_tex(221, 0x100000, NVN_FORMAT_RGBA8, 64, 36, 1, 0);
    put_rt2(&a, &g_pk_c8, NULL, NULL); put_vp(&a);
    color_st cs; memset(&cs, 0, sizeof cs); cs.blend_en = 1; cs.logic_op = NVN_LOGIC_OP_COPY; cs.alpha_func = NVN_ALPHA_FUNC_ALWAYS; put_state(&a, 1, &cs, sizeof cs);
    put_draw(&a, 4); end(&a);
    stream b = {0}; put_draw(&b, 1); end(&b);
    nvn_be_set_frame(2);
    g_aq_fake[0] = 0; g_aq_fake[1] = (uint64_t)(uintptr_t)b.b; g_naq_fake = 2;   // 队列：提交分隔 + B 的命令列表
    pthread_mutex_lock(&g_bmu); const int np0 = g_np, fg0 = g_fg_builds; pthread_mutex_unlock(&g_bmu);
    const uint64_t k0 = rp_peek_count(6), p0 = demand_published(), c0 = rp_fu_claim_count();
    const uint64_t ha = (uint64_t)(uintptr_t)a.b;
    rp_peek_submit(&ha, 1);
    g_naq_fake = 0;
    CHECK(wait_published(p0 + (rp_peek_count(6) - k0)) && rp_peek_count(6) == k0 + 2);
    pthread_mutex_lock(&g_bmu);
    const int line_ok = g_np >= np0 + 2 && g_p[np0 + 1].d.prim == 1 && (g_p[np0 + 1].d.color.blend_en & 1u) && g_p[np0 + 1].d.cfmt[0] == NVN_FORMAT_RGBA8;
    pthread_mutex_unlock(&g_bmu);
    CHECK(line_ok);                                               // B 那笔线的配方：接着 A 的目标与混合
    g_nset = 0; const int d0 = g_gdraws;
    submit1(&a); submit1(&b); fake_complete(NVN_GPU_DONE_OK);
    pthread_mutex_lock(&g_bmu); const int fg1 = g_fg_builds; pthread_mutex_unlock(&g_bmu);
    CHECK(fg1 == fg0 && rp_fu_claim_count() == c0 && g_gdraws == d0 + 2 && g_bad_draw == 0 && set_log_from(np0, 2));
    session_end(); g_peek = 0; g_claim_override = 0; CASE_END("首遇推演：跨提交接着上一次提交的状态，队列里排着的提交也推到");
}

// P5) 同一通道里只改深度模板状态，回放也重取管线；推演跟着求出新配方（第二笔开深度测试 GEQUAL），真回放两笔都命中、不自己建。
//     负对照 S2A_PA_NEG=peek_dss（推演沿用修前「只改深度模板不求新配方」）：红
static void c_peek_dss(void) {
    CASE_BEGIN(); g_peek = 1; session_begin(); peek_open_window();
    stream s = {0}; peek_prog();
    g_pk_c8 = mk_tex(231, 0x100000, NVN_FORMAT_RGBA8, 64, 36, 1, 0);
    g_pk_d24 = mk_tex(232, 0x140000, NVN_FORMAT_DEPTH24_STENCIL8, 64, 36, 1, 0);
    put_rt2(&s, &g_pk_c8, NULL, &g_pk_d24); put_vp(&s);
    put_draw(&s, 4);
    ds_st ds; memset(&ds, 0, sizeof ds); ds.dt = 1; ds.dw = 1; ds.df = NVN_DEPTH_FUNC_GEQUAL; ds.sf_f = ds.sf_b = NVN_STENCIL_FUNC_ALWAYS; put_state(&s, 5, &ds, sizeof ds);
    put_draw(&s, 4);   // 同一通道（没清、没换目标）
    end(&s);
    nvn_be_set_frame(2);
    pthread_mutex_lock(&g_bmu); const int np0 = g_np, fg0 = g_fg_builds; pthread_mutex_unlock(&g_bmu);
    const uint64_t k0 = rp_peek_count(6), p0 = demand_published(), c0 = rp_fu_claim_count();
    const uint64_t h = (uint64_t)(uintptr_t)s.b;
    rp_peek_submit(&h, 1);
    CHECK(wait_published(p0 + (rp_peek_count(6) - k0)) && rp_peek_count(6) == k0 + 2);
    pthread_mutex_lock(&g_bmu);
    const int ds_ok = g_np >= np0 + 2 && g_p[np0 + 1].d.ds.dt == 1 && g_p[np0 + 1].d.ds.df == NVN_DEPTH_FUNC_GEQUAL;
    pthread_mutex_unlock(&g_bmu);
    CHECK(ds_ok);                                                 // 第二条配方带新的深度状态
    g_nset = 0; const int d0 = g_gdraws;
    submit1(&s); fake_complete(NVN_GPU_DONE_OK);
    pthread_mutex_lock(&g_bmu); const int fg1 = g_fg_builds; pthread_mutex_unlock(&g_bmu);
    CHECK(fg1 == fg0 && rp_fu_claim_count() == c0 && g_gdraws == d0 + 2 && g_bad_draw == 0 && set_log_from(np0, 2));
    CHECK(g_nset == 2 && g_set_log[1]->d.ds.dt == 1);             // 回放第二笔重取了管线，用的是深度测试开着的那条
    session_end(); g_peek = 0; g_claim_override = 0; CASE_END("首遇推演：通道内只改深度模板（回放也重取管线），推演求出新配方");
}
// P6) 程序不在手（本局第一次出现）：推演交后台取库，取库替身里有 → 回调里求配方、按急活踢，踢进队就在取库线程上当场建；
//     建管线 worker 全程暂停，两条照样建成发布、「取库线程当场建成」计 2（不排在 worker 后面）。回放到这两笔时程序已发布、管线已建，
//     不自己建、不接手。库里没有 → 回调 NULL，不踢。负对照 S2A_PA_NEG=peek_fetch（推演不取库）：踢出数与「没自己建」都红；
//     S2A_PA_NEG=peek_build（取到后只踢不建，修前）：worker 停着就发布不了，「取库线程建成」红
// 有积压时同样踢出两笔，但等到专职 worker 恢复才发布。按回调完成计数检查，不能靠等几毫秒猜。
static void c_peek_fetch(int busy) {
    atomic_store(&g_fetch_busy, busy);
    CASE_BEGIN(); g_peek = 1; session_begin(); peek_open_window();
    stream s = {0}; peek_prog();
    g_pk_c8 = mk_tex(241, 0x100000, NVN_FORMAT_RGBA8, 64, 36, 1, 0);
    put_rt2(&s, &g_pk_c8, NULL, NULL); put_vp(&s);
    color_st cs; memset(&cs, 0, sizeof cs); cs.blend_en = 1; cs.logic_op = NVN_LOGIC_OP_COPY; cs.alpha_func = NVN_ALPHA_FUNC_ALWAYS; put_state(&s, 1, &cs, sizeof cs);
    put_draw(&s, 4); put_draw(&s, 1);   // 两笔两条配方（三角形 / 线）
    end(&s);
    nvn_be_set_frame(2);
    pthread_mutex_lock(&g_bmu); const int np0 = g_np, fg0 = g_fg_builds; pthread_mutex_unlock(&g_bmu);
    const uint64_t f0 = rp_peek_count(18), kf0 = rp_peek_count(100), nl0 = rp_peek_count(101), p0 = demand_published(), c0 = rp_fu_claim_count();
    const uint64_t b0 = rp_peek_count(104);
    g_peek_prog = 0; g_lib_has = 1;
    nvn_vk_pipe_demand_test_worker_pause(1);
    const uint64_t h = (uint64_t)(uintptr_t)s.b;
    rp_peek_submit(&h, 1);
    const uint64_t fetched = rp_peek_count(18) - f0;
    while (atomic_load(&g_fetch_done) < g_fetch_calls) sleep_ms(1);
    atomic_store(&g_fetch_busy, 0);
    const uint64_t built_here = rp_peek_count(104) - b0, pub_paused = demand_published() - p0;
    nvn_vk_pipe_demand_test_worker_pause(0);
    printf("推演取库 busy=%d：worker 暂停期间取库线程当场建成 %llu 条、发布 %llu 条（读数）\n", busy, (unsigned long long)built_here, (unsigned long long)pub_paused);
    if (busy) CHECK(built_here == 0 && pub_paused == 0);
    else CHECK(built_here == 2 && pub_paused >= 2);
    g_peek_prog = 1;
    printf("推演取库：交后台 %llu 笔、取到后踢出 %llu、取不到 %llu（读数）\n", (unsigned long long)fetched, (unsigned long long)(rp_peek_count(100) - kf0), (unsigned long long)(rp_peek_count(101) - nl0));
    CHECK(fetched == 2 && rp_peek_count(100) == kf0 + 2);         // 两笔都交了后台、取到后都踢出
    CHECK(wait_published(p0 + (rp_peek_count(100) - kf0)));
    g_nset = 0; const int d0 = g_gdraws;
    submit1(&s); fake_complete(NVN_GPU_DONE_OK);
    pthread_mutex_lock(&g_bmu); const int fg1 = g_fg_builds; pthread_mutex_unlock(&g_bmu);
    CHECK(fg1 == fg0 && rp_fu_claim_count() == c0 && g_gdraws == d0 + 2 && g_bad_draw == 0 && set_log_from(np0, 2));
    // 库里没有：回调 NULL，不踢
    stream s2 = {0}; put_draw(&s2, 0); end(&s2);   // 点：第三条配方
    nvn_be_set_frame(3);
    const uint64_t kf1 = rp_peek_count(100), nl1 = rp_peek_count(101), f1 = rp_peek_count(18);
    g_peek_prog = 0; g_lib_has = 0;
    const uint64_t h2 = (uint64_t)(uintptr_t)s2.b;
    rp_peek_submit(&h2, 1);
    while (rp_peek_count(101) - nl1 < rp_peek_count(18) - f1) sleep_ms(1);
    g_peek_prog = 1; g_lib_has = 1;
    CHECK(rp_peek_count(18) == f1 + 1 && rp_peek_count(101) == nl1 + 1 && rp_peek_count(100) == kf1);
    session_end(); g_peek = 0; g_claim_override = 0; CASE_END("首遇推演：程序不在手交后台取库，取到后求配方踢出；库里没有不踢");
}

// P7) 前台现编前触发推演（rp_peek_on_shader_miss）：第一笔在 rp_shader_resolve 里触发，跳过第一笔自身，把同次提交后面的第 2、3 笔立刻踢给后台
static void c_peek_shader_miss(void) {
    CASE_BEGIN(); g_peek = 1; g_claim_override = 1; session_begin();
    stream s = {0}; peek_stream(&s);
    nvn_be_set_frame(2);
    g_miss_trigger = 1; g_miss_seen_kicks = 0;
    const uint64_t k0 = rp_peek_count(6);
    submit1(&s); fake_complete(NVN_GPU_DONE_OK);
    printf("着色器现编前推演：第一笔解析内踢出 %d 条，累计踢出 %llu 条（读数）\n", g_miss_seen_kicks, (unsigned long long)(rp_peek_count(6) - k0));
    CHECK(g_miss_trigger == 2);
    CHECK(g_miss_seen_kicks == 2);   // 第 1 笔自身被 skip_first 跳过，只提前踢出后面的第 2、3 笔
    g_miss_trigger = 0; session_end(); g_peek = 0; g_claim_override = 0;
    CASE_END("首遇推演：前台现编前触发推演跳过当前绘制，提前并行踢出同提交后续配方");
}
// 可跳（期望 2 笔）：闸一直扣着，这笔必等满单项上限后跳过，放闸交 session_end。原先定时 80 ms 放闸，
//   赌「20 ms 的单项等待一定在 80 ms 前回来」：负载高时等待被拖过 80 ms，闸已放、后台建好，这笔就画了（12-11 main 42c8e2adf 门禁红 draws=3、复跑绿）。
//   不可跳（期望 3 笔）：等到就放（open_on_wait），不赌定时线程不晚过 unsafe 上限
static void c_reflect(int proof, int expected_draws) {
    CASE_BEGIN(); session_begin();
    steady_target();
    const int k = bg_entered(); gate_hold(k);
    const uint64_t ok0 = rp_fu_wait_count(FU_OK);
    if (expected_draws == 3) open_on_wait(k);
    const int pts[] = {0};
    run_frame(3, F_CLEAR | F_SSBO | proof, pts, 1);
    atomic_store(&g_open_on_wait, -1);   // 可跳那组不放闸：撤掉，不留给下一个用例
    CHECK(rp_fu_wait_count(FU_OK) == ok0 + (expected_draws == 2));   // 判成可跳的恰好是期望 2 笔的那组
    CHECK(g_gdraws == expected_draws && g_bad_draw == 0);
    printf("首用反射：override=%d proof=%d draws=%d expected=%d\n", g_reflect_override, proof, g_gdraws, expected_draws);
    session_end(); CASE_END("首用反射实际判决");
}

// P7) 单次大提交：一次提交里 N 笔各一条新配方（混合因子两两组合 × 三角形 / 线），远超一次推演的踢出上限（PK_KICK_MAX 64）、
//     取库上限（PK_FETCH_MAX 128）。同一次提交里每次接手当场建之前，推演从上次截断处接着推，整次提交的配方都踢给后台 / 交后台取库。
//     12-17 真机：一次提交 131 条新管线，推演一帧只推一次，截断后整次提交不再续推，提交线程串行建 83 秒。
//     fetch = 1：推演时程序都不在手（本局第一次出现），走交后台取库、取到后踢出（同真机那帧：程序不在手 190 笔）。
//     读数判：推演踢出（取库：交后台取库）至少 N − 8 笔——修前一帧至多推两次（提交开头 + 第一次接手）= 两批。
//     负对照 S2A_PA_NEG=peek_resume（接手时不接着推）：红
static void c_peek_big_submit(int fetch) {
    CASE_BEGIN(); g_peek = 1; session_begin(); peek_open_window();
    enum { N = 200, L = 8 };   // 一次提交 L 条命令列表（测试流一条 4 KiB，放不下 N 笔）
    static stream s[L]; memset(s, 0, sizeof s); peek_prog();
    g_pk_c8 = mk_tex(251 + fetch * 2, 0x100000, NVN_FORMAT_RGBA8, 64, 36, 1, 0);
    put_rt2(&s[0], &g_pk_c8, NULL, NULL); put_vp(&s[0]);
    color_st cs; memset(&cs, 0, sizeof cs); cs.blend_en = 1; cs.logic_op = NVN_LOGIC_OP_COPY; cs.alpha_func = NVN_ALPHA_FUNC_ALWAYS; put_state(&s[0], 1, &cs, sizeof cs);
    for (int i = 0; i < N; i++) {
        stream *l = &s[i * L / N];   // 混合因子 1..10 两两组合 100 种 × 三角形 / 线：N 笔 N 条配方
        blend_st bl; memset(&bl, 0, sizeof bl); bl.target = 0;
        bl.src_rgb = 1u + (unsigned)i % 10u; bl.dst_rgb = 1u + (unsigned)(i / 10) % 10u;
        bl.src_a = NVN_BLEND_FUNC_ONE; bl.dst_a = NVN_BLEND_FUNC_ZERO; bl.eq_rgb = NVN_BLEND_EQUATION_ADD; bl.eq_a = NVN_BLEND_EQUATION_ADD;
        put_state(l, 0, &bl, sizeof bl);
        put_draw(l, i < N / 2 ? 4 : 1);
    }
    uint64_t hs[L];
    for (int j = 0; j < L; j++) { end(&s[j]); CHECK(s[j].n + 64 <= sizeof s[j].b); hs[j] = (uint64_t)(uintptr_t)s[j].b; }
    nvn_be_set_frame(2);
    const uint64_t k0 = rp_peek_count(6), f0 = rp_peek_count(18), r0 = rp_peek_count(17), kf0 = rp_peek_count(100);
    const uint64_t c0 = rp_fu_claim_count(); const int d0 = g_gdraws;
    pthread_mutex_lock(&g_bmu); const int fg0 = g_fg_builds; pthread_mutex_unlock(&g_bmu);
    g_peek_prog = !fetch; g_lib_has = 1;
    nvn_be_submit(NULL, hs, L); fake_complete(NVN_GPU_DONE_OK);   // 提交开头推一次（窗口里），之后每次接手当场建之前接着推
    const uint64_t fetched = rp_peek_count(18) - f0;
    while (atomic_load(&g_fetch_done) < g_fetch_calls) sleep_ms(1);   // 取库回调全部跑完再收尾（按事件等；回调里配方已在建的既不算踢出也不算 NULL）
    g_peek_prog = 1;
    pthread_mutex_lock(&g_bmu); const int fg1 = g_fg_builds; pthread_mutex_unlock(&g_bmu);
    const uint64_t kicked = rp_peek_count(6) - k0;
    printf("单次大提交（%s）：%d 笔，推演踢出 %llu、交后台取库 %llu、取到后踢出 %llu、接着推 %llu 次、接手 %llu、提交线程建 %d、画 %d 笔、错画 %d（读数）\n",
           fetch ? "程序不在手" : "程序在手", N, (unsigned long long)kicked, (unsigned long long)fetched, (unsigned long long)(rp_peek_count(100) - kf0),
           (unsigned long long)(rp_peek_count(17) - r0), (unsigned long long)(rp_fu_claim_count() - c0), fg1 - fg0, g_gdraws - d0, g_bad_draw);
    CHECK(g_gdraws == d0 + N && g_bad_draw == 0);                 // 每笔都画了、用的是为它的图元建的
    if (fetch) CHECK(fetched >= N - 8);                           // 整次提交的程序都交了后台取库
    else CHECK(kicked >= N - 8);                                  // 整次提交的配方都踢给了后台
    CHECK(rp_peek_count(17) > r0);                                // 是接着截断处推到的
    session_end(); g_peek = 0; g_claim_override = 0;
    CASE_END(fetch ? "首遇推演：单次大提交里程序不在手的笔，接手时接着推、整次提交都交后台取库" : "首遇推演：单次大提交里每次接手接着截断处推，整次提交的配方都踢给后台");
}

// ---------- 首遇推演·计算（12-17）：计算管线只按着色器建键，程序到手就能在后台建 ----------
// 替身：程序快照按序号 1000 + i 给计算着色器键 c0 i；真解析 / 推演取程序都按键给第 i 份程序（各自的着色器）；
//   建计算管线按着色器去重（同后端 cpipe_find_locked + nvk_pf：同一条在建的等它），记下在哪条线程建的。
//   提交线程自己建第一条之前先等推演交出的后台活跑完（「提交线程建一条的工夫，后台把后面的都建了」的确定版，不靠睡眠赛跑）
enum { CSK = 10 };
static int fail_cs_get;
static int g_cs_case; static struct rp_prog g_csp[CSK]; static struct nvn_gpu_shader_s g_cssh[CSK]; static struct fpipe g_cspipe[CSK]; static prog_t g_csprog[CSK];   // g_cspipe 同图形替身的形状：设管线替身按 fpipe 读描述
static int g_cs_built[CSK], g_cs_busy[CSK], g_cs_fg, g_cs_bg; static int g_csf_calls; static _Atomic int g_csf_done;
static int cs_index(const struct rp_state *S) { return (S->skey_ok >> 5 & 1) && S->skey[5][0] == 0xc0 && S->skey[5][1] < CSK ? S->skey[5][1] : -1; }
const prog_t *nvn_prog_snap_get(uint64_t serial, uint8_t keys[6][8], uint8_t *ok, uint8_t stage[6]) {
    if (!g_cs_case || serial < 1000 || serial >= 1000 + CSK) return fixture_prog_snap_get(serial, keys, ok, stage);
    const int i = (int)(serial - 1000);
    if (keys) { memset(keys, 0, 6 * 8); keys[0][0] = 0xc0; keys[0][1] = (uint8_t)i; }
    if (ok) *ok = 1;
    if (stage) { memset(stage, 0xff, 6); stage[0] = 5; }
    g_csprog[i].serial = serial; g_csprog[i].nstage = 1;
    return &g_csprog[i];
}
int rp_shader_resolve_compute(const struct rp_prog **out) {
    const int i = g_cs_case ? cs_index(&rp_S) : -1;
    if (i < 0) return fixture_resolve_compute(out);
    *out = &g_csp[i]; return 0;
}
nvn_gpu_rc nvn_gpu_cpipe_get(const nvn_gpu_stage_desc *cs, int mode, nvn_gpu_pipe *out, nvn_gpu_err *err) {
    int i = -1; for (int k = 0; k < CSK; k++) if (cs->sh == &g_cssh[k]) i = k;
    if (!g_cs_case || i < 0) return fixture_cpipe_get(cs, mode, out, err);
    if (fail_cs_get) return (nvn_gpu_rc){NVN_GPU_E_COMPILE};
    const int bg = !pthread_equal(pthread_self(), g_main);
    if (!bg) for (int w = 0; w < 2000 && atomic_load(&g_csf_done) < g_csf_calls; w++) sleep_ms(1);
    pthread_mutex_lock(&g_bmu);
    while (g_cs_busy[i]) pthread_cond_wait(&g_bcv, &g_bmu);
    if (!g_cs_built[i]) {
        g_cs_busy[i] = 1; pthread_mutex_unlock(&g_bmu); sleep_ms(2); pthread_mutex_lock(&g_bmu);
        g_cs_busy[i] = 0; g_cs_built[i]++; if (bg) g_cs_bg++; else g_cs_fg++;
        pthread_cond_broadcast(&g_bcv);
    }
    pthread_mutex_unlock(&g_bmu);
    *out = &g_cspipe[i].s; return (nvn_gpu_rc){NVN_GPU_OK};
}
// 后台备脏页记录变体（rp_peek.inc pk_cs_done → nvn_gpu_cpipe_prepare_dirty）：记每条计算管线备了几次、在哪条线程上备的
static _Atomic int g_cs_dirty[CSK], g_cs_dirty_fg, g_cs_dirty_bad;
void nvn_gpu_cpipe_prepare_dirty(nvn_gpu_pipe p) {
    int i = -1; for (int k = 0; k < CSK; k++) if (p == &g_cspipe[k].s) i = k;
    if (i < 0) { atomic_fetch_add(&g_cs_dirty_bad, 1); return; }
    if (!g_cs_built[i]) atomic_fetch_add(&g_cs_dirty_bad, 1);   // 基础管线还没建就备变体：不对
    if (pthread_equal(pthread_self(), g_main)) atomic_fetch_add(&g_cs_dirty_fg, 1);
    atomic_fetch_add(&g_cs_dirty[i], 1);
}
struct fake_cfetch { void (*done)(void *, const struct rp_prog *); void *ctx; int i; };
static struct fake_cfetch held_cs[8];
static int hold_cs, held_n, reject_cs;
static void *fake_cfetch_main(void *a) { struct fake_cfetch f = *(struct fake_cfetch *)a; free(a); f.done(f.ctx, &g_csp[f.i]); atomic_fetch_add(&g_csf_done, 1); return NULL; }
int rp_shader_peek_compute(const struct rp_state *S, void (*done)(void *, const struct rp_prog *), void *ctx, rp_cs_claim_fn claim) {
    const int i = cs_index(S);
    if (i < 0) return -1;
    if (claim && !claim(ctx, g_csp[i].identity)) return -1;
    if (hold_cs) {
        if (reject_cs || held_n == 8) return -1;
        held_cs[held_n++] = (struct fake_cfetch){done, ctx, i};
        return 0;
    }
    struct fake_cfetch *f = malloc(sizeof *f); if (!f) return -1;
    f->done = done; f->ctx = ctx; f->i = i;
    pthread_t t; if (pthread_create(&t, NULL, fake_cfetch_main, f)) { free(f); return -1; }
    pthread_detach(t); g_csf_calls++; return 0;
}
// 控制完成次序，不靠线程调度。相同短键、规范身份只差最后一个字节。
static void c_peek_cs_retry(void) {
    CASE_BEGIN(); g_peek = g_cs_case = hold_cs = 1; session_begin(); peek_open_window();
    stream s = {0};
    p_bind_program_id *id = put(&s, OP_BIND_PROGRAM, sizeof *id);
    id->prog = &g_csprog[0]; id->serial = 1000; id->stages = 0x20;
    p_dispatch *dp = put(&s, OP_DISPATCH, sizeof *dp); dp->x = dp->y = dp->z = 1;
    end(&s);
    const uint64_t h = (uint64_t)(uintptr_t)s.b;
    nvn_be_set_frame(2);
    held_n = 0;
    reject_cs = 1; rp_peek_submit(&h, 1); reject_cs = 0;
    rp_peek_submit(&h, 1); rp_peek_submit(&h, 1);
    CHECK(held_n == 1);
    if (held_n == 1) held_cs[0].done(held_cs[0].ctx, NULL);
    rp_peek_submit(&h, 1);
    CHECK(held_n == 2);   // 异步取库失败可重试
    fail_cs_get = 1;
    if (held_n == 2) held_cs[1].done(held_cs[1].ctx, &g_csp[0]);
    fail_cs_get = 0;
    rp_peek_submit(&h, 1);
    CHECK(held_n == 3);   // 基础管线创建失败可重试
    g_csp[0].identity[31] = 1;
    rp_peek_submit(&h, 1);
    CHECK(held_n == 4);   // 同一着色器的另一份输入事实
    if (held_n == 4) {
        held_cs[3].done(held_cs[3].ctx, &g_csp[0]);
        held_cs[2].done(held_cs[2].ctx, NULL);
        rp_peek_submit(&h, 1);
        CHECK(held_n == 4);   // 后到的失败不能撤销另一身份的成功
    }
    g_csp[0].identity[31] = 0;
    session_end();

    // 两局的第一笔占同一槽。旧局的失败回调必须不能撤掉新局在建的票。
    held_n = 0;
    for (int run = 0; run < 2; ++run) {
        session_begin(); peek_open_window(); nvn_be_set_frame(2);
        rp_peek_submit(&h, 1);
        if (!run) session_end();
    }
    CHECK(held_n == 2);
    if (held_n == 2) {
        held_cs[0].done(held_cs[0].ctx, NULL);
        rp_peek_submit(&h, 1);
        CHECK(held_n == 2);   // 旧局回调不能释放新局在建的同一身份
        held_cs[1].done(held_cs[1].ctx, &g_csp[0]);
    }
    session_end(); g_peek = g_cs_case = hold_cs = 0;
    CASE_END("计算推演：同短键不同输入、取库和建管线失败都能重试");
}
// 张量核网络识别替身（nvk_shader.c rp_shader_cs_tensor）：计算短键 c0 <g_tensor_net> 那份当带 HMMA 的网络层，别的都认得、不是网络。
static int g_tensor_net = -1;
int rp_shader_cs_tensor(const uint8_t key[8], unsigned cls[3]) {
    cls[0] = key[0] == 0xc0 && key[1] == g_tensor_net ? 16u : 0u; cls[1] = cls[2] = 0;
    return 1;
}
// #3130：一次提交 CSK 次派发里有一份是张量核网络层（真派发由 rp_tensor.inc 接走、永不执行）。首遇推演不该交它去取库 / 现编
//   （取不到执行版就后台现编，HMMA 必被拒、白编还留失败项）。期望（不跑被测实现手算）：推演交后台 CSK-1 次、建 CSK-1 条、网络那份 0 条；
//   派发 CSK-1 次（网络层不派发）；提交线程一条都不建。负对照：去掉 rp_peek.inc 那一行 tensor_net → 交后台 CSK 次，红在第一条。
static void c_peek_tensor(void) {
    CASE_BEGIN(); g_peek = 1; g_cs_case = 1; session_begin(); peek_open_window();
    g_tensor_net = 3;
    for (int i = 0; i < CSK; i++) {
        memset(&g_csp[i], 0, sizeof g_csp[i]); g_csp[i].is_compute = 1; g_csp[i].sh[0] = &g_cssh[i]; g_csp[i].identity[0] = 0xc6; g_csp[i].identity[1] = (uint8_t)i;
        g_cs_built[i] = g_cs_busy[i] = 0; atomic_store(&g_cs_dirty[i], 0);
    }
    g_cs_fg = g_cs_bg = 0; g_csf_calls = 0; atomic_store(&g_csf_done, 0);
    stream st = {0};
    for (int i = 0; i < CSK; i++) {
        p_bind_program_id *id = put(&st, OP_BIND_PROGRAM, sizeof *id); id->prog = &g_csprog[i]; id->serial = 1000 + (uint64_t)i; id->stages = 0x20;
        p_dispatch *dp = put(&st, OP_DISPATCH, sizeof *dp); dp->x = dp->y = dp->z = 1;
    }
    end(&st);
    nvn_be_set_frame(2);
    const int n0 = g_ndisp;
    submit1(&st); fake_complete(NVN_GPU_DONE_OK);
    while (atomic_load(&g_csf_done) < g_csf_calls) sleep_ms(1);
    int built = 0; for (int i = 0; i < CSK; i++) built += g_cs_built[i];
    printf("计算推演·张量网络层：%d 次派发，推演交后台 %d、建 %d（网络那份 %d）、提交线程建 %d（读数）\n", g_ndisp - n0, g_csf_calls, built, g_cs_built[3], g_cs_fg);
    CHECK(g_csf_calls == CSK - 1);                       // 网络层不交推演取库 / 现编
    CHECK(g_cs_built[3] == 0 && built == CSK - 1);       // 网络层一条管线都不建
    CHECK(g_ndisp - n0 == CSK - 1 && g_cs_fg == 0);      // 网络层不派发；其余全在后台建好
    g_tensor_net = -1;
    session_end(); g_peek = 0; g_cs_case = 0;
    CASE_END("首遇推演·计算：张量核网络层不交后台取库 / 现编（#3130）");
}
// 一次提交 CSK 次派发、各用一份新计算着色器（推演开：提交线程一条都不建，全在后台建；关：全在提交线程建）。每条只建一次、每次派发都派了。
//   mode 0 关、1 开（先由一帧图形接手开窗口：提交开头那次推演就推到派发）、2 开但没有窗口（只有计算管线首遇能触发推演）
static void c_peek_compute(int mode) {
    const int on = mode != 0;
    CASE_BEGIN(); g_peek = on; g_cs_case = 1; session_begin(); if (mode == 1) peek_open_window(); else g_claim_override = 1;
    for (int i = 0; i < CSK; i++) {
        memset(&g_csp[i], 0, sizeof g_csp[i]); g_csp[i].is_compute = 1; g_csp[i].sh[0] = &g_cssh[i]; g_csp[i].identity[0] = 0xc5; g_csp[i].identity[1] = (uint8_t)i;
        g_cs_built[i] = g_cs_busy[i] = 0; atomic_store(&g_cs_dirty[i], 0);
    }
    atomic_store(&g_cs_dirty_fg, 0); atomic_store(&g_cs_dirty_bad, 0);
    g_cs_fg = g_cs_bg = 0; g_csf_calls = 0; atomic_store(&g_csf_done, 0);
    stream st = {0};
    for (int i = 0; i < CSK; i++) {
        p_bind_program_id *id = put(&st, OP_BIND_PROGRAM, sizeof *id); id->prog = &g_csprog[i]; id->serial = 1000 + (uint64_t)i; id->stages = 0x20;
        p_dispatch *dp = put(&st, OP_DISPATCH, sizeof *dp); dp->x = dp->y = dp->z = 1;
    }
    end(&st);
    nvn_be_set_frame(2);
    const int n0 = g_ndisp; uint64_t sp0[4]; rp_lf_split_take(sp0);
    submit1(&st); fake_complete(NVN_GPU_DONE_OK);
    while (atomic_load(&g_csf_done) < g_csf_calls) sleep_ms(1);   // 推演交出的后台活跑完再核（按事件等）
    uint64_t sp[4]; rp_lf_split_take(sp);
    int built = 0, once = 1; for (int i = 0; i < CSK; i++) { built += g_cs_built[i]; once &= g_cs_built[i] == 1; }
    printf("计算推演（%s）：%d 次派发，推演交后台 %d、后台建 %d、提交线程建 %d、提交拆账 建计算管线 %.1f 毫秒（读数）\n",
           mode == 0 ? "关" : mode == 1 ? "开" : "开·无窗口", g_ndisp - n0, g_csf_calls, g_cs_bg, g_cs_fg, sp[2] / 1e6);
    CHECK(g_ndisp - n0 == CSK && built == CSK && once);           // 每次派发都派了；每条计算管线只建一次
    if (on) CHECK(g_cs_fg == 0 && g_cs_bg == CSK);                // 推演开：全在后台建，提交线程一条都不建（无窗口时靠第一次派发的计算管线首遇触发推演）
    else CHECK(g_cs_fg == CSK && g_cs_bg == 0 && g_csf_calls == 0);
    int dprep = 1; for (int i = 0; i < CSK; i++) dprep &= atomic_load(&g_cs_dirty[i]) == on;
    // 推演开：每条后台建好的计算管线，同一条后台线程接着备一次脏页记录变体（提交线程 0 次、先建基础再备）；关：推演不备（提交线程按原路自己建）
    CHECK(dprep && atomic_load(&g_cs_dirty_fg) == 0 && atomic_load(&g_cs_dirty_bad) == 0);
    CHECK(sp[2] > 0);                                             // 长帧拆账：派发取计算管线的墙钟记进「建计算管线」
    session_end(); g_peek = 0; g_cs_case = 0; g_claim_override = 0;
    CASE_END(mode == 0 ? "首遇推演关：计算管线照旧在提交线程建" : mode == 1 ? "首遇推演·计算：一次提交里的新计算着色器全交后台取程序、建计算管线，提交线程不建" : "首遇推演·计算：没有图形接手时，计算管线首遇自己触发推演");
}

int main(int argc, char **argv) {
    g_main = pthread_self();
    const char *mode = argc > 1 ? argv[1] : "main";
    if (!strcmp(mode, "unbounded")) { g_item_ms = 20; g_frame_ms = 100; g_unsafe_ms = 0; c_unbounded(); }
    else if (!strcmp(mode, "reflect-default")) {
        g_reflect_override = -1;
        c_reflect(F_READONLY, 2);
        c_reflect(F_STORAGE, 3);
        c_reflect(0, 3);
        c_reflect(F_READONLY | F_QUERY, 3);
        g_reflect_override = 0;
        c_reflect(F_READONLY, 3);
    } else {
        g_item_ms = 30; g_frame_ms = 100; g_unsafe_ms = 300;
        c_steady_skip(); c_same_ident_new_shaders(); c_first_frame_waits(); c_ssbo_waits(); c_occl_waits(); c_tf_not_fu_skip(); c_frame_budget(); c_stuck_cap(); c_stop_discards();
        c_claim(-1); c_claim(1); c_claim(0);
        c_peek_three(); c_peek_identical(); c_peek_superset(); c_peek_queued(); c_peek_dss(); c_peek_fetch(0); c_peek_fetch(1); c_peek_shader_miss();
        c_peek_big_submit(0); c_peek_big_submit(1);
        c_peek_compute(0); c_peek_compute(1); c_peek_compute(2); c_peek_cs_retry(); c_peek_tensor();
    }
    CHECK(g_borrows == g_returns);
    printf("nvk_pipe_async_draw（%s）：%d 项检查，%d 项红，%d 个用例红\n", mode, g_checks, g_fail, g_case_fail);
    return g_fail ? 1 : 0;
}
