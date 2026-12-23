// 跨队列事件顺序（nvn_mtl.m nvn_xqueue.inc nvn_be_submit）：直接包含生产 nvn_mtl.m，在真 Metal 队列上回放手写的记录流（两条「NVN 队列」用两个不透明指针代表）。
// 期望按 NVN 语义手写，与实现无关：WaitEvent 之后的命令在 GPU 上排在满足它的那笔 SignalEvent 之后执行，不管两条队列谁先提交。
// 数据依赖用池内存上的「填充 / 拷贝」表示（11-07 时之笛：图形队列画半分辨率深度后发信号，计算队列等这个信号再读深度算阴影）：
//   ① 计算队列先提交「等 E=1 → 拷 D→X」，图形队列后提交「填 D=0x22 → 发 E=1」：X = 0x22（改前计算先跑，读到 D 的旧值 0x11）
//   ② 同一条队列在停住期间又提交「拷 X→Z」：排在停住的部分后面，Z = 0x22（不能先跑读到 X 的旧值）
//   ③ 等待在 CALL 进去的子列表里：子列表余下的、调用方 CALL 之后的、这次提交别的句柄，按原顺序接着回放：W = 0x44、V = 0x44
//   ④ 停住期间 QueueFenceSync 拿的栅栏欠着：没发布（SyncWait 看不到完成）；信号回放后发布，等它的栅栏完成时停住的拷贝已落地
//   ⑤ 互等（负对照）：A「等 X → 发 Y」、B「等 Y → 发 X」：B 停住会成环 → B 不停、照旧立即放行并记一次成环（报红），两边都在 2 秒内完成，X = Y = 1，不死锁
//      （「2 秒内」是墙钟，只在计时档判：S2A_TEST_TIMING=1，nvn_timing 组；死锁本身由 settle 5 秒等不到判）
//   ⑥ 保险：等一个永远没人发的信号 → 别的队列再提交 256 次后强制放行，停住的拷贝落地
//   ⑦ 停住时的回放状态带到接着回放的那段：等待之前 BindProgram / SetRenderTargets 记下的 S / R 在接着回放时原样恢复（不被中间别的队列的提交改掉）
//   ⑧ 状态里的顶点缓冲是已提交但停住的命令依赖：停住期间来宾 Finalize 内存池，接着回放仍能解析当时的缓冲；没在快照里的地址仍取不到
//   ⑨ CPU 写的事件（马车世界）：A 等 C，B 后提交；CPU 等到 B 的栅栏才写 C → B 不排在 A 的等待后面（超时放行 0 次），A 在 CPU 写之后拷到 B 的值
//   ⑩ 停在 CPU 写的事件上时被上屏 / QueueFinish 放行：GPU 上仍等这个事件（不抢跑），CPU 写后完成
#include "nvn_protos.h"
extern void *h_nvnBootstrapLoader(const char *name);
#include <stddef.h>
#include <stdint.h>
// 本夹具直接包含 nvn_mtl.m，不链宿主 dsh_miss.inc；#871 的网格源码缓存不在这些场景里，给可被真实现覆盖的弱桩。
__attribute__((weak)) int dm_shader_vpad_cached_mesh(const uint8_t key[8], uint32_t mask, char *path, size_t n) {
    (void)key; (void)mask; (void)path; (void)n;
    return -1;
}
#include "nvn_mtl_view.h"   // nvn_mtl.m 的声明视图（tools/nvn_mtl_view.py）：nvn_mtl.m 编一次、各单测共用，链 $(NVN_MTL_VIEW_LIB)
// 池注销按回放顺序（nvn_mtl.m pool_reap）：nvn_be_pool_del 只打标记，再回放完一次提交才真正下表；本用例测的是真正下表之后，这里直接走过两次提交再收割
static void reap(void) { pthread_mutex_lock(&g_mu); g_sub_serial += 2; pool_reap(0, 0); pthread_mutex_unlock(&g_mu); }
static unsigned checks, failures;
#define REQUIRE(c) do { if (!(c)) { fprintf(stderr, "FAIL setup %s:%d: %s\n", __FILE__, __LINE__, #c); exit(1); } } while (0)
#define VERIFY(c, ...) do { checks++; int ok_ = !!(c); if (!ok_) failures++; printf("%s ", ok_ ? "PASS" : "FAIL"); printf(__VA_ARGS__); putchar('\n'); fflush(stdout); } while (0)
static int timing_on(void) { const char *e = getenv("S2A_TEST_TIMING"); return e && *e == '1'; }   // 墙钟上沿只在计时档判（S2A_TEST_TIMING=1，runtime/tests/mk/nvn_timing.mk 组；主组只判事件 / 计数）
// 记录流拼装：每条记录 {op, size} + 载荷
typedef struct { uint8_t b[4096]; size_t n; } stream;
static void put(stream *s, uint32_t op, const void *pl, uint32_t n) { op_hdr h = {op, 8 + n}; REQUIRE(s->n + h.size + 8 <= sizeof s->b); memcpy(s->b + s->n, &h, 8); if (n) memcpy(s->b + s->n + 8, pl, n); s->n += h.size; }
static void ev(stream *s, volatile uint32_t *val, uint32_t mode, uint32_t v) { struct { volatile uint32_t *val; uint32_t m, v; } p = {val, mode, v}; put(s, OP_SIGNAL_EVENT, &p, 16); }
static void wait_eq(stream *s, volatile uint32_t *val, uint32_t v) { ev(s, val, NVN_EV_WAIT | 0, v); }
static void fill(stream *s, uint8_t *dst, uint64_t n, uint32_t v) { p_clear_buf c = {(uint64_t)(uintptr_t)dst, n, v, 0}; put(s, OP_CLEAR_BUF, &c, sizeof c); }
static void copy(stream *s, const uint8_t *src, uint8_t *dst, uint64_t n) { uint64_t p[3] = {(uint64_t)(uintptr_t)src, (uint64_t)(uintptr_t)dst, n}; put(s, OP_COPY_B2B, p, 24); }
static void call(stream *s, const stream *t) { uint64_t p = (uint64_t)(uintptr_t)t->b; put(s, OP_CALL, &p, 8); }
static void end(stream *s) { put(s, OP_END, NULL, 0); }
static uint64_t submit(void *q, stream *const *v, int n) { uint64_t h[8]; REQUIRE(n <= 8); for (int i = 0; i < n; i++) h[i] = (uint64_t)(uintptr_t)v[i]->b; static uint64_t frame = 1; nvn_be_set_frame(++frame); nvn_be_submit(q, h, n); return nvn_be_last_fence(); }
static int settle(void) { return nvn_be_wait(nvn_be_last_fence(), 5000000000ull); }
int main(void) { @autoreleasepool {
    setvbuf(stdout, NULL, _IOLBF, 0); alarm(120);
    setenv("DM_NVN_ENC_THREAD", "0", 0); setenv("DM_PRESENT_LINK", "0", 1);
    mtl_init(); state_reset();
    uint8_t *pool = NULL; REQUIRE(!posix_memalign((void **)&pool, 65536, 1 << 20)); memset(pool, 0, 1 << 20); nvn_be_pool_add(pool, 1 << 20);
    uint8_t *D = pool, *X = pool + 4096, *Z = pool + 8192, *W = pool + 12288, *V = pool + 16384, *P = pool + 20480;
    static queue_t QA, QB;   // 两条队列（全零：没有设备，hle 的每段钩子照常走）
    // ①②
    memset(D, 0x11, 4096); memset(X, 0, 4096); memset(Z, 0, 4096);
    static volatile uint32_t E; E = 0; nvn_be_event_gpu_recorded(&E);   // 录制时知道 E 由 GPU 侧信号写（hle 在录 SignalEvent 时调）
    static stream a1, a2, b1; a1.n = a2.n = b1.n = 0;
    wait_eq(&a1, &E, 1); copy(&a1, D, X, 4096); end(&a1);
    copy(&a2, X, Z, 4096); end(&a2);
    fill(&b1, D, 4096, 0x22222222u); ev(&b1, &E, 0, 1); end(&b1);
    uint64_t p0 = g_xq_parks;
    stream *va[] = {&a1}, *va2[] = {&a2}, *vb[] = {&b1};
    submit(&QA, va, 1); submit(&QA, va2, 1); submit(&QB, vb, 1);
    int ok = settle();
    VERIFY(ok && X[0] == 0x22 && X[4095] == 0x22, "① 计算队列先提交、等图形队列后发的信号：X = %#x（期望 0x22，改前 0x11），停住 %llu 次，完成 %d", X[0], (unsigned long long)(g_xq_parks - p0), ok);
    VERIFY(Z[0] == 0x22 && Z[4095] == 0x22, "② 停住期间同队列再提交：排在后面，Z = %#x（期望 0x22）", Z[0]);
    // ③ 等待在子列表里
    memset(D, 0x33, 4096); memset(W, 0, 4096); memset(V, 0, 4096);
    static volatile uint32_t E3; E3 = 0; nvn_be_event_gpu_recorded(&E3);
    static stream sub, a3, a3b, b3; sub.n = a3.n = a3b.n = b3.n = 0;
    wait_eq(&sub, &E3, 1); copy(&sub, D, W, 4096); end(&sub);
    call(&a3, &sub); copy(&a3, W, V, 2048); end(&a3);
    copy(&a3b, W, V + 2048, 2048); end(&a3b);
    fill(&b3, D, 4096, 0x44444444u); ev(&b3, &E3, 0, 1); end(&b3);
    stream *v3[] = {&a3, &a3b}, *vb3[] = {&b3};
    submit(&QA, v3, 2); submit(&QB, vb3, 1); ok = settle();
    VERIFY(ok && W[0] == 0x44 && V[0] == 0x44 && V[2047] == 0x44 && V[2048] == 0x44 && V[4095] == 0x44,
           "③ 等待在 CALL 的子列表里：子列表余下 W = %#x、调用方 CALL 之后 V[0] = %#x、同次提交下一个句柄 V[2048] = %#x（期望都 0x44）", W[0], V[0], V[2048]);
    // ④ 欠着的栅栏
    memset(D, 0x55, 4096); memset(P, 0, 4096);
    static volatile uint32_t E4; E4 = 0; nvn_be_event_gpu_recorded(&E4);
    static stream a4, b4; a4.n = b4.n = 0; wait_eq(&a4, &E4, 1); copy(&a4, D, P, 4096); end(&a4); fill(&b4, D, 4096, 0x66666666u); ev(&b4, &E4, 0, 1); end(&b4);
    stream *v4[] = {&a4}, *vb4[] = {&b4};
    submit(&QA, v4, 1);
    static sync_t sy; memset(&sy, 0, sizeof sy); sy.magic = MAGIC('S', 'Y', 'N', 'C'); sync_reg(&sy);   // = nvnSyncInitialize（登记进宿主活表）
    int owed = nvn_be_xq_fence(&QA, &sy); void *who = NULL; int owed2 = nvn_be_xq_owed(&sy, &who);
    VERIFY(owed && owed2 && who == &QA && !sync_published(&sy, NULL), "④ 停住时拿的栅栏欠着：欠 %d / 查得到 %d、欠在 A %d、没发布 %d", owed, owed2, who == &QA, !sync_published(&sy, NULL));
    submit(&QB, vb4, 1);
    uint64_t sf = 0; int pub = sync_published(&sy, &sf), waited = pub && nvn_be_wait(sf, 5000000000ull);
    VERIFY(pub && waited && P[0] == 0x66 && !nvn_be_xq_owed(&sy, NULL), "④ 信号回放后发布：发布 %d、栅栏完成 %d、那时 P = %#x（期望 0x66）、不再欠 %d", pub, waited, P[0], !nvn_be_xq_owed(&sy, NULL));
    // ④b / ④c 欠着的栅栏，游戏随后 nvnSyncFinalize 并释放（#3265 / D-7S5W）：之后放行 parked 工作时，宿主只认活表，不得再写这块内存。
    //   这里 Finalize 只做摘表（sync_unreg），不撤欠表——拦写靠的就是活表核代号（nvn_obj.h sync_publish_gen）。
    //   ④b 块已被堆重用（+0 是空闲链加密指针）：一个字节都不动；④c 同一块又 Initialize 成新同步对象：旧欠账不得写到新对象上。
    //   反证：sync_publish_gen 不核表 → ④b +4 被写 1；只核在表不核代号 → ④c 新对象 fenced 被写 1
    for (int k = 0; k < 2; k++) {
        static volatile uint32_t E4b; E4b = 0; nvn_be_event_gpu_recorded(&E4b);
        static stream a4b, b4b; a4b.n = b4b.n = 0; wait_eq(&a4b, &E4b, 1); copy(&a4b, D, P, 64); end(&a4b); ev(&b4b, &E4b, 0, 1); end(&b4b);
        stream *v4b[] = {&a4b}, *vb4b[] = {&b4b};
        submit(&QA, v4b, 1);
        static uint8_t blk[64] __attribute__((aligned(16))); memset(blk, 0xA5, sizeof blk); sync_t *dead = (sync_t *)(void *)blk;
        memset(dead, 0, sizeof *dead); dead->magic = SYNC_MAGIC; sync_reg(dead);
        const int owed_b = nvn_be_xq_fence(&QA, dead);
        sync_unreg(dead);   // = nvnSyncFinalize 的摘表
        if (!k) { memset(blk, 0xA5, sizeof blk); memcpy(blk, &(uint64_t){0x4077293255f21dd3ull}, 8); }   // 游戏释放、这块进了堆的空闲链（#3265 那一块的正确值）
        else { memset(dead, 0, sizeof *dead); dead->magic = SYNC_MAGIC; sync_reg(dead); }                 // 同一块又分配成新同步对象并 Initialize
        uint8_t want_b[64]; memcpy(want_b, blk, sizeof want_b);
        const uint64_t d0 = __atomic_load_n(&g_sync_dropped[SYNC_SRC_XQ][k], __ATOMIC_RELAXED);
        submit(&QB, vb4b, 1); const int ok_b = settle();
        const int dropped = __atomic_load_n(&g_sync_dropped[SYNC_SRC_XQ][k], __ATOMIC_RELAXED) == d0 + 1;
        VERIFY(owed_b && ok_b && dropped && memcmp(blk, want_b, sizeof blk) == 0,
               "④%c Finalize 后%s，放行 parked 工作：曾欠 %d、做完 %d、拦下计数 +1 %d、那块内存没被写 %d（+4 = %#x，期望 %s；被写会成 1）",
               k ? 'c' : 'b', k ? "同址又初始化成新对象" : "块被堆重用", owed_b, ok_b, dropped, memcmp(blk, want_b, sizeof blk) == 0,
               *(uint32_t *)(void *)(blk + 4), k ? "0（新对象未围栏）" : "0x40772932 原样");
        if (k) sync_unreg(dead);
    }
    // ⑤ 互等（负对照）
    static volatile uint32_t EX, EY; EX = EY = 0; nvn_be_event_gpu_recorded(&EX); nvn_be_event_gpu_recorded(&EY);
    static stream a5, b5; a5.n = b5.n = 0; wait_eq(&a5, &EX, 1); ev(&a5, &EY, 0, 1); end(&a5); wait_eq(&b5, &EY, 1); ev(&b5, &EX, 0, 1); end(&b5);
    stream *v5[] = {&a5}, *vb5[] = {&b5};
    uint64_t c0 = g_xq_cycles; uint64_t t0 = bp_now();
    submit(&QA, v5, 1); submit(&QB, vb5, 1); ok = settle(); double ms = (bp_now() - t0) / 1e6;
    VERIFY(ok && EX == 1 && EY == 1 && g_xq_cycles == c0 + 1 && (!timing_on() || ms < 2000) && g_nxq == 0,
           "⑤ 互等：成环 %llu 次（期望 1，报红）、%.0f ms 完成 %d、X = %u Y = %u（期望 1 / 1）、停住的队列剩 %d（期望 0，不死锁）", (unsigned long long)(g_xq_cycles - c0), ms, ok, EX, EY, g_nxq);
    // ⑥ 保险
    memset(D, 0x77, 4096); memset(P, 0, 4096);
    static volatile uint32_t E6; E6 = 0; nvn_be_event_gpu_recorded(&E6);
    static stream a6, nop; a6.n = nop.n = 0; wait_eq(&a6, &E6, 1); copy(&a6, D, P, 4096); end(&a6); end(&nop);
    stream *v6[] = {&a6}, *vn[] = {&nop};
    uint64_t f0 = g_xq_forced; submit(&QA, v6, 1);
    int parked = g_nxq == 1; for (int i = 0; i < 300 && g_nxq; i++) submit(&QB, vn, 1);
    ok = settle();
    VERIFY(parked && ok && P[0] == 0x77 && g_xq_forced == f0 + 1 && g_nxq == 0, "⑥ 永远等不到：停住 %d、强制放行 %llu 次（期望 1）、P = %#x（期望 0x77）", parked, (unsigned long long)(g_xq_forced - f0), P[0]);
    // ⑦ 状态带过停住点
    static volatile uint32_t E7; E7 = 0; nvn_be_event_gpu_recorded(&E7);
    static stream a7, b7; a7.n = b7.n = 0; wait_eq(&a7, &E7, 1); end(&a7); ev(&b7, &E7, 0, 1); end(&b7);
    stream *v7[] = {&a7}, *vb7[] = {&b7};
    state_reset(); S.alpha_ref = 0.25f; S.patch_size = 7; R.has_sc = 1; R.sc.x = 11;
    submit(&QA, v7, 1);   // 停住：存下 alpha_ref 0.25 / patch 7 / 剪裁 x 11
    state_reset(); S.alpha_ref = 0.75f; S.patch_size = 3; R.has_sc = 0;   // 中间别的队列的状态
    static float seen_ref; static int seen_patch, seen_sc;
    // 接着回放的那段在 A 的流末尾（END）读不到状态：用 B 发信号之后、A 接着回放完之后的全局状态看（A 那段是最后回放的）
    submit(&QB, vb7, 1); seen_ref = S.alpha_ref; seen_patch = S.patch_size; seen_sc = R.has_sc ? (int)R.sc.x : -1; settle();
    VERIFY(seen_ref == 0.25f && seen_patch == 7 && seen_sc == 11, "⑦ 接着回放时恢复停住时的状态：alpha_ref %.2f（期望 0.25）、patch %d（期望 7）、剪裁 x %d（期望 11）", seen_ref, seen_patch, seen_sc);
    // ⑧ 直接核 xq_state_save / load 的资源寿命：真队列路径也只通过这两个函数携带停住点。
    uint8_t *vp = NULL; REQUIRE(!posix_memalign((void **)&vp, 65536, 65536)); memset(vp, 0x5a, 65536); nvn_be_pool_add(vp, 65536);
    state_reset(); S.vbuf[5] = (NVNbufferRange){(uint64_t)(uintptr_t)(vp + 4096), 34720};
    NSUInteger deferred0 = g_deferred.count;
    void *saved = xq_state_save(); nvn_be_pool_del(vp); reap(); state_reset(); xq_state_load(saved);
    void *mb = NULL; uint64_t mo = 0, gpu = 0, avail = 0;
    int held = gpu_addr_want(S.vbuf[5].address, 1, S.vbuf[5].size, &mb, &mo, &gpu, &avail);
    VERIFY(held && mb && mo == 4096 && avail >= S.vbuf[5].size,
           "⑧ 停住状态持有顶点缓冲：内存池 Finalize 后恢复 slot 5 仍可解析 %d、偏移 %llu（期望 4096）、可用 %llu 字节",
           held, (unsigned long long)mo, (unsigned long long)avail);
    void *saved2 = xq_state_save(); xq_state_deactivate(); xq_state_free(saved); state_reset(); xq_state_load(saved2);
    mb = NULL; mo = gpu = avail = 0;
    int transferred = gpu_addr_want(S.vbuf[5].address, 1, S.vbuf[5].size, &mb, &mo, &gpu, &avail);
    VERIFY(transferred && mb && mo == 4096 && avail >= S.vbuf[5].size,
           "⑧ 再次停住：已 Finalize 池的持有从旧快照转给新快照 %d（期望 1），旧快照释放后仍可解析", transferred);
    void *other = NULL; uint64_t oo = 0, og = 0, oa = 0;
    int leaked = gpu_addr_want((uint64_t)(uintptr_t)vp + 60000, 1, 1, &other, &oo, &og, &oa);
    VERIFY(!leaked, "⑧ 负对照：同一已 Finalize 池里没被 slot 5 快照覆盖的地址仍不可解析 %d（期望 0）", leaked);
    xq_state_deactivate(); xq_state_free(saved2);
    pthread_mutex_lock(&g_xq_bhold_mu); int holds_left = g_xq_nbhold; pthread_mutex_unlock(&g_xq_bhold_mu);
    VERIFY(!holds_left && g_deferred.count == deferred0 + 1,
           "⑧ 生命周期收尾：暂停持有剩 %d（期望 0），池缓冲在最后一次回放之后进入延后释放 %ld 次（期望 1）",
           holds_left, (long)(g_deferred.count - deferred0));
    // ⑨ CPU 写的事件（12-18 马车世界 D-MN9Q / D-V4D3）：游戏 CPU 清零事件 C；队列 A 提交「等 C=1 → 拷 D→Y」，队列 B 随后提交「填 D=0x66」并拿栅栏 fB；
    //    CPU 先等 fB 完成再写 C=1（游戏看到别的队列的工作做完才写事件）。NVN 语义：两条队列并行，B 不排在 A 的等待后面，fB 自己完成；CPU 写 C 后 A 接着跑，拷到 B 填的值。
    //    判据按计数和数据：超时放行 0 次、Y = 0x66（改前 A 在唯一的 Metal 队列上等票号，B 排在它后面：CPU 等 fB 一直等到超时放行，放行 1 次，A 先拷走旧值 Y = 0x55）
    g_evw_timeout_ms = 3000;
    uint8_t *Y = pool + 24576, *Y2 = pool + 28672; memset(D, 0x55, 4096); memset(Y, 0, 4096); memset(Y2, 0, 4096);
    static volatile uint32_t C; C = 0; nvn_be_event_written(&C);   // 游戏 CPU 写过这个事件（nvnEventSignal 清零的后端路径）
    static stream a9, b9; a9.n = b9.n = 0;
    wait_eq(&a9, &C, 1); copy(&a9, D, Y, 4096); end(&a9);
    fill(&b9, D, 4096, 0x66666666u); end(&b9);
    uint64_t fo9 = g_evw_forced;
    stream *va9[] = {&a9}, *vb9[] = {&b9};
    submit(&QA, va9, 1); const uint64_t fB = submit(&QB, vb9, 1);
    const int gotB = nvn_be_wait(fB, 5000000000ull);
    const uint64_t forced_at_b = g_evw_forced - fo9;
    C = 1; nvn_be_event_written(&C); if (nvn_be_xq_any()) nvn_be_xq_resume_ready();   // hle ev_signal 的写后两步（单线程，不取提交锁）
    int ok9 = settle();
    VERIFY(gotB && forced_at_b == 0, "⑨ CPU 写的事件：B 的栅栏不排在 A 的等待后面，完成 %d、CPU 等到它之前超时放行 %llu 次（期望 0，改前 1）", gotB, (unsigned long long)forced_at_b);
    VERIFY(ok9 && Y[0] == 0x66 && Y[4095] == 0x66 && g_evw_forced == fo9, "⑨ CPU 写 C 之后 A 接着跑：Y = %#x（期望 0x66，改前 0x55），完成 %d，超时放行共 %llu 次（期望 0）", Y[0], ok9, (unsigned long long)(g_evw_forced - fo9));
    // ⑩ 停在 CPU 写的事件上时 CPU 要这条队列的工作（上屏 / QueueFinish：nvn_be_xq_flush）：放行回放，但等待仍在 GPU 上守着（同改前），不让 A 抢在 CPU 写之前拷走
    //    负对照窗口 300 ms 内 Y2 仍是 0；CPU 写 C2 后完成、Y2 = 0x77，超时放行 0 次
    memset(D, 0x77, 4096);
    static volatile uint32_t C2; C2 = 0; nvn_be_event_written(&C2);
    static stream a10; a10.n = 0; wait_eq(&a10, &C2, 1); copy(&a10, D, Y2, 4096); end(&a10);
    uint64_t fo10 = g_evw_forced;
    stream *va10[] = {&a10}; submit(&QA, va10, 1);
    nvn_be_xq_flush(&QA, "test ⑩ present");
    const uint64_t f10 = nvn_be_last_fence(); const int early = nvn_be_wait(f10, 300000000ull);
    const uint8_t y2_early = Y2[0];
    C2 = 1; nvn_be_event_written(&C2); if (nvn_be_xq_any()) nvn_be_xq_resume_ready();
    int ok10 = settle();
    VERIFY(!early && y2_early == 0, "⑩ 放行回放后 GPU 仍守着 CPU 写的事件：300 ms 内完成 %d（期望 0）、Y2 = %#x（期望 0）", early, y2_early);
    VERIFY(ok10 && Y2[0] == 0x77 && g_evw_forced == fo10, "⑩ CPU 写 C2 后完成 %d、Y2 = %#x（期望 0x77）、超时放行 %llu 次（期望 0）", ok10, Y2[0], (unsigned long long)(g_evw_forced - fo10));
    // 连续两笔提交各有独立等待。上屏只放行第一笔，第二笔仍须等自己的事件。
    static volatile uint32_t e1, e2;
    static stream first, second;
    nvn_be_event_gpu_recorded(&e1); nvn_be_event_gpu_recorded(&e2);
    wait_eq(&first, &e1, 1); fill(&first, D, 64, 0x55555555); end(&first);
    wait_eq(&second, &e2, 1); fill(&second, D, 64, 0x66666666); end(&second);
    stream *vfirst[] = {&first}, *vsecond[] = {&second};
    submit(&QA, vfirst, 1); submit(&QA, vsecond, 1);
    nvn_be_xq_flush(&QA, "test present");
    REQUIRE(settle());
    VERIFY(nvn_be_xq_any() && D[0] == 0x55, "上屏只放行第一笔，第二笔仍停靠 %d，D = %#x", nvn_be_xq_any(), D[0]);
    e2 = 1; nvn_be_event_written(&e2); nvn_be_xq_resume_ready();
    VERIFY(settle() && !nvn_be_xq_any() && D[0] == 0x66, "第二道信号后继续，D = %#x", D[0]);
    // ⑪ 从真实 HLE 入口等待欠账；Finalize 强制推进后若又碰到 WAIT，也不能留下队列指针。
    static volatile uint32_t e11;
    static stream a11, a12, c11;
    static NVNqueue qc;
    nvn_be_event_gpu_recorded(&e11);
    wait_eq(&a11, &e11, 1); end(&a11);
    wait_eq(&a12, &e11, 2); fill(&a12, D, 64, 0x88888888); end(&a12);
    copy(&c11, D, P, 64); end(&c11);
    stream *va11[] = {&a11}, *va12[] = {&a12}, *vc11[] = {&c11};
    submit(&QA, va11, 1); submit(&QA, va12, 1);
    REQUIRE(nvn_be_xq_fence(&QA, &sy));
    NVNT_nvnQueueWaitSync wait_sync = (NVNT_nvnQueueWaitSync)h_nvnBootstrapLoader("nvnQueueWaitSync");
    NVNT_nvnQueueFinalize finalize = (NVNT_nvnQueueFinalize)h_nvnBootstrapLoader("nvnQueueFinalize");
    REQUIRE(wait_sync && finalize);
    uint64_t before = nvn_be_last_fence();
    int accepted = wait_sync(&qc, (NVNsync *)&sy);
    submit(&qc, vc11, 1);
    VERIFY(accepted && before == nvn_be_last_fence(), "⑪ QueueWaitSync 欠账返回 %d，后续拷贝未提交", accepted);
    finalize((NVNqueue *)&QA);
    int drained = !nvn_be_xq_any() && !nvn_be_xq_owed(&sy, NULL);
    VERIFY(drained && settle() && P[0] == 0x88, "⑪ QueueFinalize 连续两次等待排空 %d，等待方读到 %#x", drained, P[0]);
    sync_unreg(&sy);
    if (failures) { printf("✗ t_nvn_xqueue：%u 项里 %u 项不符\n", checks, failures); return 1; }
    printf("✓ t_nvn_xqueue：%u 项全过（跨队列事件顺序：等待之后的命令排在满足它的信号之后；同队列后续提交排队；子列表 / 多句柄接着回放；欠着的栅栏；互等报红不死锁；保险放行；状态带过停住点及顶点缓冲寿命；CPU 写的事件也停队列、不让别的队列排在 GPU 等待后面）\n", checks);
    return 0;
} }
