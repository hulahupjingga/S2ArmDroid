#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1   // open/fsync/mkdir/rename 在严格 -std=c11 下也要可见（同 compile_worker.c）
#endif
// 程序预热清单（nvn_vk_prog_warm.h 的实现）：跨会话保存「本机真实用过的程序内容身份」，
// 开局由预热线程按 uses 热点顺序把程序提前读盘 / 解析 / 建设备对象并发布到 g_progs。
//
// 本文件只做清单本身（纯逻辑 + 文件层，无 GPU、无 Vulkan 类型）：读/写/去重/有界/排序/有效性过滤。
// 真正「按记录发布程序」的 nvk_prog_warm_build 与收尾静默 nvk_shader_warm_quiesce 在
// android/native/gfx_plat/nvk_shader.c（它们要拿 g_progs、build() 与后端着色器装载）。
//
// 线程：note 在提交线程（真实 resolve 成功后）；load/take/pending/save 由预热线程调用（Lead 的
// nvn_warm.c，先程序后管线）；stats/contains 任意线程。内部一把清单锁保护全部可变状态；落盘另有一把
// 串行锁（30 秒定期落盘与收尾落盘可能相撞），写盘用临时文件 + fsync + rename + 目录 fsync。
//
// 有效性：清单是游戏侧输入，不因翻译器 / 设备 / 接口版本整份拒（12-02 定：内容一样的东西不能因为我们自己过度防御的校验失效；
// 定：编译产物失效照拒，游戏侧输入不许因版本 / 设备整份拒）。每条带规范输入原文（闭包空串、profile 摘要与 directABI 置 0），
// 载入时填回本局闭包、本机 profile 摘要与 directABI 重算身份；解不开的条目逐条丢。文件头另记写入方的设备键（profile 原文去掉
// translatorClosure / profileHash 两个值后的 SHA-256）、directABI、完整 profile 摘要与闭包摘要前 8 字节：宿主只拿来标注统计，
// 出包工具（vk_warm_nowindow.py）配对用。整份拒只剩读不懂的情形：magic / 版本 / 结构 / 校验和。
// 条目的阶段键只作日志/定位：开局 source_store 还是空的，预热不依赖它（c1 随记录落盘）。
//
// 有界：上限 debug.s2a.nvk_warm_max（缺省 8192 条，一条 88 字节头 + 各阶段 c1 整段 + 规范输入原文）。满了淘汰 uses 最低
// （同 uses 淘汰最久没用）的一条，不拒绝新条目：热点优先才让常见路线先安全。
// 缺省为什么是 8192：真机同进程 45 秒里出现 4430 个不同身份；世界场景一条路线（站着、前走、折返、转视角，约 6 分钟）
// 一局出现 6533 个。缺省 4096 时只有走动才会用到的程序排在 uses 低位被挤掉，每次走进新区域都要在回放线程上
// 读盘 / 现场编；读数见 docs/坑记录.md「预热清单上限 4096 → 8192」一条。
#include "direct/installed_seed.h"
#include "nvn_vk_prog_warm.h"
#include "nvn_vk_warm_options.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "nvn_plat.h"
#include "direct/compile_request.h"
#include "direct/input_identity.h"
#include "../../../runtime/src/s2a_sha256.h"

// 一款一份、固定名（不再按翻译器闭包分文件：身份载入时按本机 + 本局闭包重算）。旧版本的文件（programs-v*.bin 里不是本版名字的）落盘成功后删掉。
#define NVK_PROG_WARM_NAME "programs-v6.bin"
#define NVK_PROG_WARM_OLD_PREFIX "programs-v"
#define NVK_PROG_WARM_MAGIC 0x31575053u     // "SPW1" little-endian：S P W 1
#define NVK_PROG_WARM_VERSION 6u            // 6：条目头第 4 个状态字节改为分位标志（位 0 变体、位 1 VS 深度重映射）。
                                            //   5：该字节只记变体，不具备重映射事实，整份按「旧版清单」作废重采
#define NVK_PROG_WARM_HDR_FIELDS 92u        // magic4 版本4 条目头大小4 条数4 profile32 ABI4 闭包摘要8 设备键32（后四项都是写入方的，宿主只作标注）
#define NVK_PROG_WARM_SUM 8u                // 末尾 FNV-1a 64
enum {
    REC_KEYS = 36,
    REC_C1_OK = REC_KEYS + NVK_PROG_REC_STAGES * 8,
    REC_LP_OK = REC_C1_OK + 1,
    REC_LP_SSBO_WINDOW = REC_LP_OK + 1,
    REC_FLAGS = REC_LP_SSBO_WINDOW + 1,   // 标志字节（v6 起分位）：位 0 = 同内容组的变体（rec.alias），位 1 = VS 深度重映射（rec.lp_zremap），其余位非 0 的条目过滤
    REC_C1_LEN = REC_C1_OK + 4,
    REC_USES = REC_C1_LEN + NVK_PROG_REC_STAGES * 4,
    REC_LAST_USE = REC_USES + 4,
    NVK_PROG_WARM_ENTRY = REC_LAST_USE + 8,   // 112 字节 + 有效阶段按顺序补齐到 4 字节的 c1，
                                              //   再接规范输入原文：长度4 + 字节（补齐到 4 字节；闭包空串、profile 摘要与 directABI 置 0，identity 是写入方本局的身份）
};
enum { REC_FLAG_ALIAS = 1u << 0, REC_FLAG_LP_ZREMAP = 1u << 1, REC_FLAGS_KNOWN = REC_FLAG_ALIAS | REC_FLAG_LP_ZREMAP };
static uint8_t rec_flags(const struct nvk_prog_rec *r) {
    return (uint8_t)((r->alias ? REC_FLAG_ALIAS : 0u) | (r->lp_zremap ? REC_FLAG_LP_ZREMAP : 0u));
}
#define NVK_PROG_WARM_FILE_MAX (128u << 20) // 读文件的体积硬顶（8192 条 × 平均 c1 约 1 KB + 规范输入约 1–2 KB ≈ 25 MB；硬顶留余量，超了整份拒）
#define NVK_PROG_WARM_ABS_MAX 16384u        // 上限的硬顶（flag 调再大也不超过它）
#define NVK_PROG_WARM_DEFAULT_MAX 8192      // 缺省上限（真机走一圈 6533 个身份；一条约 0.9 KB + 规范输入原文（顶点 + 片元 64 条贴图事实时 1.6 KB），满表约 20 MB）
#define NVK_PROG_WARM_MAX_PATH 640

// c1 只读副本：只追加、按内容去重、进程内不释放。记录按值拷给预热线程 / 冻结快照 / 落盘排序，指针一直有效，
//   不随会话复位作废（复位后预热线程手上残留的记录也不会读到释放过的内存）。量级 = 本进程见过的不同 c1 的总字节（几 MB）。
static pthread_mutex_t g_c1_mu = PTHREAD_MUTEX_INITIALIZER;
static struct { uint64_t h; uint32_t len; uint8_t *p; } *g_c1v;
static uint32_t g_c1n, g_c1cap, *g_c1tab, g_c1tab_n;   // g_c1tab：开放寻址表，值 = 下标 + 1（0 = 空）
static uint64_t c1_hash(const uint8_t *p, uint32_t len) {
    uint64_t h = 1469598103934665603ull ^ len;
    for (uint32_t i = 0; i < len; i++) { h ^= p[i]; h *= 1099511628211ull; }
    return h ? h : 1;
}
static int c1_tab_put(uint32_t idx) {   // 调用方持 g_c1_mu；表至少半空
    uint32_t m = g_c1tab_n - 1, i = (uint32_t)g_c1v[idx].h & m;
    while (g_c1tab[i]) i = (i + 1) & m;
    g_c1tab[i] = idx + 1;
    return 0;
}
static const uint8_t *c1_intern(const uint8_t *p, uint32_t len) {
    if (!p || len < NVK_PROG_REC_C1_MIN || len > NVK_PROG_REC_C1_MAX) return NULL;
    const uint64_t h = c1_hash(p, len);
    pthread_mutex_lock(&g_c1_mu);
    if (g_c1tab_n) {
        for (uint32_t m = g_c1tab_n - 1, i = (uint32_t)h & m; g_c1tab[i]; i = (i + 1) & m) {
            uint32_t k = g_c1tab[i] - 1;
            if (g_c1v[k].h == h && g_c1v[k].len == len && !memcmp(g_c1v[k].p, p, len)) { const uint8_t *r = g_c1v[k].p; pthread_mutex_unlock(&g_c1_mu); return r; }
        }
    }
    if (g_c1n == g_c1cap) {
        uint32_t cap = g_c1cap ? g_c1cap * 2 : 256;
        void *v = realloc(g_c1v, (size_t)cap * sizeof *g_c1v);
        if (!v) { pthread_mutex_unlock(&g_c1_mu); return NULL; }
        g_c1v = v; g_c1cap = cap;
    }
    if ((uint64_t)(g_c1n + 1) * 2 > g_c1tab_n) {   // 装载率 ≤ 1/2：翻倍重建
        uint32_t n = g_c1tab_n ? g_c1tab_n * 2 : 512;
        uint32_t *t = calloc(n, sizeof *t);
        if (!t) { pthread_mutex_unlock(&g_c1_mu); return NULL; }
        free(g_c1tab); g_c1tab = t; g_c1tab_n = n;
        for (uint32_t k = 0; k < g_c1n; k++) c1_tab_put(k);
    }
    uint8_t *q = malloc(len);
    if (!q) { pthread_mutex_unlock(&g_c1_mu); return NULL; }
    memcpy(q, p, len);
    g_c1v[g_c1n].h = h; g_c1v[g_c1n].len = len; g_c1v[g_c1n].p = q;
    c1_tab_put(g_c1n++);
    pthread_mutex_unlock(&g_c1_mu);
    return q;
}
// 把记录里有效阶段的 c1 换成本模块的只读副本；长度越界 / 指针空 / 内存不足的阶段清掉有效位（那一段按没捕获处理，同 build 的判据）。
static void rec_intern_c1(struct nvk_prog_rec *r) {
    for (int st = 0; st < NVK_PROG_REC_STAGES; st++) {
        const uint8_t *q = (r->c1_ok & (1u << st)) ? c1_intern(r->c1[st], r->c1_len[st]) : NULL;
        if (!q) { r->c1_ok &= (uint8_t)~(1u << st); r->c1[st] = NULL; r->c1_len[st] = 0; }
        else r->c1[st] = q;
    }
}
static uint32_t pad4(uint32_t n) { return (n + 3u) & ~3u; }

// 一条清单记录。rec.input 恒为 NULL（调用方的指针不留）；blank 是本条自己的规范输入存盘形式（闭包空串、profile 摘要置 0，
//   malloc，随淘汰 / reset 释放）：每个身份一份、互不相同，不进 c1 那种按内容去重的常驻副本（一局几万个身份，常驻就只涨不落）。
struct slot {
    struct nvk_prog_rec rec;
    uint64_t last_use_rank;
    uint64_t note_version;
    uint8_t *blank;
    struct nvk_prog_canon_input *canon;
    uint32_t blank_len;
};
static void slot_payload_free(struct slot *s) {
    free(s->blank);
    free(s->canon);
}
// 载入时身份改算的映射（旧 → 新，只存不同的；按旧身份排序，二分查）。管线清单据此把引用换成本局身份。
struct idmap { uint8_t old_id[32], new_id[32]; };

static struct {
    pthread_mutex_t mu;
    struct slot *v;
    uint32_t n, cap;
    // 本局预热集：load 时冻结的一份不可变快照（身份 + 阶段键 + C1）。运行期的 note / 淘汰 / 热点排序只写 g.v、
    // 只影响下一局清单，**绝不改这份快照**——否则 take 的游标会走在「正在被 qsort / 淘汰的数组」上，同一身份
    // 被取两次、另一个身份永远漏掉（外部复核 prog_order_probe / pipe_order_probe 复现的 A→A）。
    struct nvk_prog_rec *plan;
    uint32_t plan_n, plan_i;
    uint32_t plan_a0, plan_ai;          // 变体尾档：plan[plan_a0, plan_n) 是 rec.alias = 1 的条目（代表与管线之后再做），plan_ai 是它的游标；plan_i 只走到 plan_a0
    uint32_t limit;
    int payload_dirty;            // 新条目或载荷变化，定期写
    int heat_dirty;               // 使用次数与最近序号，随载荷或停局写
    int have_facts;               // 载入过本局有效性事实（save 的头需要它）
    uint8_t profile_sha[32];
    int32_t direct_abi;
    uint8_t closure_sha[32];
    uint8_t device_key[32];
    struct idmap *map;            // 本局 load 收下的条目里身份改算过的（旧 → 新），reset 释放
    uint32_t map_n;
    int map_ready;                // 1 = 本局 load 已定（映射可查）；与 seed_state >= 0 同时置位
    uint64_t max_rank;
    uint64_t note_gen, note_version;
    uint64_t reset_seq;           // 只由会话 reset 推进；锁外读盘不能跨会话提交
    // 随包种子（首局预热，nvn_vk_prog_warm.h「随包种子」）：-1 = 本局还没定（load 没走到能定的那一步）；
    // 0 = 本局没用随包种子（有本机清单 / 包里没带 / 坏了）；1 = 用了，seed_dir 是那一对种子所在目录（管线种子同目录）
    int seed_state;
    char seed_dir[NVK_PROG_WARM_MAX_PATH];
    struct nvk_prog_warm_stats st;
} g = { .mu = PTHREAD_MUTEX_INITIALIZER, .limit = NVK_PROG_WARM_DEFAULT_MAX, .seed_state = -1 };
// 落盘串行：预热线程的 30 秒定期写与收尾写不并发（否则两个临时文件抢同一个 rename 目标）。
static pthread_mutex_t g_save_mu = PTHREAD_MUTEX_INITIALIZER;

static void warm_sha256(const void *p, size_t n, uint8_t out[32]) {
    s2a_sha256 c; s2a_sha256_init(&c); s2a_sha256_update(&c, p, n); s2a_sha256_final(&c, out);
}
static uint64_t fnv1a64(const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
static int identity_zero(const uint8_t id[32]) {
    uint8_t acc = 0;
    for (int i = 0; i < 32; i++) acc |= id[i];
    return acc == 0;
}
// 清单条目的结构合法性（profile/ABI/闭包在 load 里整份判）。
static int rec_well_formed(const struct nvk_prog_rec *r) {
    if (!r || identity_zero(r->identity)) return 0;
    const uint32_t slots = r->stage_mask == 32u ? 1u : r->stage_mask;   // CS 仍用记录槽 0
    if ((r->stage_mask != 32u && !s2a_direct_graphics_stage_span(slots)) || (r->c1_ok & ~slots)) return 0;
    const int alpha = r->lp_ok == NVK_LP_ALPHA_RECORD;
    if (alpha && r->stage_mask != 3u && r->stage_mask != 7u) return 0;
    if (r->lp_ssbo_window && (r->lp_ssbo_window != 1 || (!alpha && r->lp_ok != 2))) return 0;
    if (r->lp_zremap && (r->lp_zremap != 1 || (!alpha && (r->lp_ok != 2 || r->lp_ssbo_window)) ||
                         (r->stage_mask != 0x1u && r->stage_mask != 0x3u))) return 0;
    for (int st = 0; st < NVK_PROG_REC_STAGES; st++)
        if ((r->c1_ok & (1u << st)) && (!r->c1[st] || r->c1_len[st] < NVK_PROG_REC_C1_MIN || r->c1_len[st] > NVK_PROG_REC_C1_MAX)) return 0;
    return 1;
}
static void ix_clear_locked(void);   // 身份索引（见 find_locked 上方）
static void stats_reset(void) { memset(&g.st, 0, sizeof g.st); }
static void reset_locked(void) {
    g.reset_seq++;
    g.note_gen++;
    for (uint32_t i = 0; i < g.n; i++) slot_payload_free(&g.v[i]);
    free(g.v); g.v = NULL;
    free(g.map); g.map = NULL; g.map_n = 0; g.map_ready = 0;
    free(g.plan); g.plan = NULL;
    g.n = g.cap = 0;
    ix_clear_locked();
    g.plan_n = g.plan_i = g.plan_a0 = g.plan_ai = 0;
    g.limit = 0;   // 下一局（或下一个 load）按当时的 flag 重读上限
    g.payload_dirty = g.heat_dirty = 0; g.have_facts = 0; g.max_rank = 0;
    memset(g.profile_sha, 0, sizeof g.profile_sha); memset(g.closure_sha, 0, sizeof g.closure_sha); memset(g.device_key, 0, sizeof g.device_key);
    g.direct_abi = 0;
    g.seed_state = -1; g.seed_dir[0] = 0;
    stats_reset();
}
static int ensure_cap_locked(uint32_t need) {
    if (need <= g.cap) return 0;
    uint32_t cap = g.cap ? g.cap : 64;
    while (cap < need) cap *= 2;
    struct slot *v = (struct slot *)realloc(g.v, (size_t)cap * sizeof *v);
    if (!v) return -1;
    g.v = v; g.cap = cap;
    return 0;
}
// 设备键：profile 原文去掉 "translatorClosure" 与 "profileHash" 两个字符串值（键名留着）后的 SHA-256。
//   profile 原文是编译器按「设备 caps + 翻译器闭包」合成的（graphics/tools/direct/compiler/DirectProfileCompose.cs），
//   profileHash 又是对含闭包的正文算的：整份摘要随翻译器变，拿它核清单就等于又按闭包整份作废。两个值之外的都是设备能力与接口事实。
//   值里不允许转义（闭包 / profileHash 的字符集都没有引号与反斜杠）；找不到或带转义就不去（结果只会更保守：键里带着那个值）。
static void device_key_of(const char *json, size_t n, uint8_t out[32]) {
    static const char *const keys[2] = { "\"translatorClosure\"", "\"profileHash\"" };
    size_t cut_at[2], cut_n[2]; int cuts = 0;
    for (int k = 0; k < 2; k++) {
        const size_t kl = strlen(keys[k]);
        for (size_t i = 0; i + kl <= n; i++) {
            if (memcmp(json + i, keys[k], kl)) continue;
            size_t j = i + kl;
            while (j < n && (json[j] == ' ' || json[j] == '\t' || json[j] == '\r' || json[j] == '\n')) j++;
            if (j >= n || json[j] != ':') break;
            j++;
            while (j < n && (json[j] == ' ' || json[j] == '\t' || json[j] == '\r' || json[j] == '\n')) j++;
            if (j >= n || json[j] != '"') break;
            size_t v = ++j;
            while (j < n && json[j] != '"' && json[j] != '\\') j++;
            if (j >= n || json[j] != '"') break;
            cut_at[cuts] = v; cut_n[cuts] = j - v; cuts++;
            break;
        }
    }
    if (cuts == 2 && cut_at[1] < cut_at[0]) {
        size_t t = cut_at[0]; cut_at[0] = cut_at[1]; cut_at[1] = t;
        t = cut_n[0]; cut_n[0] = cut_n[1]; cut_n[1] = t;
    }
    s2a_sha256 c; s2a_sha256_init(&c);
    size_t at = 0;
    for (int k = 0; k < cuts; k++) { s2a_sha256_update(&c, json + at, cut_at[k] - at); at = cut_at[k] + cut_n[k]; }
    s2a_sha256_update(&c, json + at, n - at);
    s2a_sha256_final(&c, out);
}
// 本局有效性事实：provider 还没就绪（activate 之前）返回 -1，由调用方决定重试还是先不写。
//   closure（可为 NULL）：本局闭包原文的拷贝，载入时重算身份用。
static int fetch_facts(uint8_t profile_sha[32], uint8_t closure_sha[32], uint8_t device_key[32], int32_t *abi,
                       char closure[S2A_INPUT_IDENTITY_CLOSURE_MAX], struct s2a_direct_compile_context *context) {
    struct s2a_direct_compile_context pc;
    memset(&pc, 0, sizeof pc);
    if (s2a_direct_provider_compile_context(&pc) || !pc.profile_json || !pc.profile_bytes ||
        !pc.translator_closure || !pc.translator_closure[0] || strlen(pc.translator_closure) >= S2A_INPUT_IDENTITY_CLOSURE_MAX) return -1;
    warm_sha256(pc.profile_json, pc.profile_bytes, profile_sha);
    warm_sha256(pc.translator_closure, strlen(pc.translator_closure), closure_sha);
    device_key_of(pc.profile_json, pc.profile_bytes, device_key);
    if (closure) snprintf(closure, S2A_INPUT_IDENTITY_CLOSURE_MAX, "%s", pc.translator_closure);
    if (context) *context = pc;
    *abi = pc.direct_abi;
    return 0;
}
// 本局清单路径（固定名）。0 = 好；-1 = 路径过长
static int warm_path(char *out, size_t n, const char *dir) {
    return snprintf(out, n, "%s/" NVK_PROG_WARM_NAME, dir) >= (int)n ? -1 : 0;
}
// 随包种子目录（每款只出一份，固定名）：<安装 revision 根>/shaders/direct/warm-vk/seed
//   （revision 根与出包预编库同一个来源：环境变量 S2A_SHADER_REVISION_ROOT，nvk_shader.c libpack_fetch）。
//   不按设备 / 翻译器分：清单是游戏侧输入，哪台设备、哪版翻译器记的都按本机 profile + 本局闭包重算身份（12-02 定）。
//   管线种子没有自己的有效性头，靠同目录配对。0 = 拼好；-1 = 没有 revision 根 / 路径过长（= 没有随包种子）
#define NVK_PROG_WARM_SEED_DIR "shaders/direct/warm-vk/seed"
static int seed_dir_of(char *out, size_t n) {
    const char *root = getenv("S2A_SHADER_REVISION_ROOT");
    if (!root || !root[0]) return -1;
    return snprintf(out, n, "%s/" NVK_PROG_WARM_SEED_DIR, root) >= (int)n ? -1 : 0;
}

// 仅作缺件归因：种子目录在、程序清单不在（只放了管线 / 补件）才打一行；连目录都没有就是包里没带种子，走常规提示。
static void seed_missing_warning(const char *seed_dir) {
    int fd = s2a_installed_seed_open_dir(seed_dir);
    if (fd < 0) return;
    close(fd);
    nvn_plat_log(NVN_PLAT_LOG_WARN, "warm", "【黄】程序清单随包种子不用：warm_seed_program_missing 种子目录内程序清单缺失");
}

// 落盘成功后删掉旧版本的清单文件（programs-v1.bin、programs-v1-<闭包>.bin）：新格式不读它们，留着只占盘。
static void warm_drop_old(const char *dir) {
    DIR *d = opendir(dir); if (!d) return;
    const size_t pl = sizeof NVK_PROG_WARM_OLD_PREFIX - 1;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        const size_t n = strlen(e->d_name);
        if (n < pl + 4 || strncmp(e->d_name, NVK_PROG_WARM_OLD_PREFIX, pl) || strcmp(e->d_name + n - 4, ".bin") ||
            !strcmp(e->d_name, NVK_PROG_WARM_NAME)) continue;
        char pth[NVK_PROG_WARM_MAX_PATH];
        if (snprintf(pth, sizeof pth, "%s/%s", dir, e->d_name) < (int)sizeof pth) unlink(pth);
    }
    closedir(d);
}
static uint32_t warm_limit(void) {
    int v = nvn_plat_flag("nvk_warm_max", NVK_PROG_WARM_DEFAULT_MAX);
    if (v < 1) return 1;
    if ((unsigned)v > NVK_PROG_WARM_ABS_MAX) return NVK_PROG_WARM_ABS_MAX;
    return (uint32_t)v;
}
static int rank_ref_cmp(const void *pa, const void *pb) {
    const struct slot *a = *(struct slot * const *)pa;
    const struct slot *b = *(struct slot * const *)pb;
    return (a->last_use_rank > b->last_use_rank) - (a->last_use_rank < b->last_use_rank);
}
// Rebase only the ranks, keeping slot order and preserving equal ranks. Old v1
// wall-clock values are ordered, not interpreted as time. `refs` has n slots.
static uint64_t rebase_ranks(struct slot *v, uint32_t n, struct slot **refs, uint64_t start) {
    if (!n) return start;
    for (uint32_t i = 0; i < n; i++) refs[i] = &v[i];
    qsort(refs, n, sizeof *refs, rank_ref_cmp);
    uint64_t prev = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint64_t old = refs[i]->last_use_rank;
        if (i == 0 || old != prev) start++;
        refs[i]->last_use_rank = start;
        prev = old;
    }
    return start;
}
// uses 降序；同 uses 用 last_use 降序（谁最近用过谁先）；再同按 identity 升序，保证同一份清单两次落盘逐字节一致。
// 落盘排序只排一份下标表，不动 g.v：本局实时表可能正被 note / 淘汰改（虽然都在锁里，就地 qsort 会让
// 「这一份快照」和「take 看到的东西」分家，外部复核就是这个 repro 的根因之一）。
static const struct slot *g_cmp_base;
static int slot_cmp_idx(const void *pa, const void *pb) {
    const struct slot *a = &g_cmp_base[*(const uint32_t *)pa], *b = &g_cmp_base[*(const uint32_t *)pb];
    if (a->rec.uses != b->rec.uses) return a->rec.uses < b->rec.uses ? 1 : -1;
    if (a->last_use_rank != b->last_use_rank) return a->last_use_rank < b->last_use_rank ? 1 : -1;
    return memcmp(a->rec.identity, b->rec.identity, 32);
}
static int slot_cmp(const void *pa, const void *pb) {
    const struct slot *a = (const struct slot *)pa, *b = (const struct slot *)pb;
    if (a->rec.uses != b->rec.uses) return a->rec.uses < b->rec.uses ? 1 : -1;
    if (a->last_use_rank != b->last_use_rank) return a->last_use_rank < b->last_use_rank ? 1 : -1;
    return memcmp(a->rec.identity, b->rec.identity, 32);
}
// 身份 → 下标索引（g.mu 下读写）。find_locked 原先线性扫 g.v，而每取一次程序 note、contains 各查一遍：
//   11-26 一款大型开放世界游戏室外一局约 3 万个身份，回放线程上 nvk_prog_warm_note 自身 2.7%、contains 0.4%。
//   开放寻址，表项 = 下标 + 1（0 = 空），表长保持 ≥ 2 × 条目数；删除用回移，不留墓碑。
//   g_ix_ok 为 0（建表时内存不足）时 find_locked 退回线性扫，结果不变；下一次增删时再试着重建。
static uint32_t *g_ix, g_ix_n; static int g_ix_ok;
static uint32_t ix_home(const uint8_t id[32]) { uint32_t h; memcpy(&h, id, 4); return h & (g_ix_n - 1); }   // 身份是 SHA-256，前 4 字节已经均匀
static void ix_clear_locked(void) { free(g_ix); g_ix = NULL; g_ix_n = 0; g_ix_ok = 0; }
static void ix_rebuild_locked(void) {
    uint32_t want = 64;
    while (want < 2u * g.n + 2u) want *= 2;
    uint32_t *t = (uint32_t *)calloc(want, sizeof *t);
    free(g_ix); g_ix = t; g_ix_n = t ? want : 0; g_ix_ok = t != NULL;
    if (!t) return;
    for (uint32_t i = 0; i < g.n; i++) {
        uint32_t j = ix_home(g.v[i].rec.identity);
        while (g_ix[j]) j = (j + 1) & (g_ix_n - 1);
        g_ix[j] = i + 1;
    }
}
static void ix_add_locked(uint32_t idx) {   // g.v[idx] 已写好、g.n 已含它
    if (!g_ix_ok || 2u * g.n + 2u > g_ix_n) { ix_rebuild_locked(); return; }
    uint32_t j = ix_home(g.v[idx].rec.identity);
    while (g_ix[j]) j = (j + 1) & (g_ix_n - 1);
    g_ix[j] = idx + 1;
}
static void ix_del_locked(uint32_t idx) {   // g.v[idx] 还是要删的那个身份
    if (!g_ix_ok) return;
    const uint32_t m = g_ix_n - 1;
    uint32_t i = ix_home(g.v[idx].rec.identity);
    while (g_ix[i] && g_ix[i] != idx + 1) i = (i + 1) & m;
    if (!g_ix[i]) { g_ix_ok = 0; return; }   // 表与数组对不上：不猜，退回线性扫，下次增删时重建
    g_ix[i] = 0;
    for (uint32_t j = (i + 1) & m; g_ix[j]; j = (j + 1) & m) {   // 回移：j 的家位不在 (i, j] 之内的，挪到空位 i
        const uint32_t k = ix_home(g.v[g_ix[j] - 1].rec.identity);
        if (i <= j ? (i < k && k <= j) : (i < k || k <= j)) continue;
        g_ix[i] = g_ix[j]; g_ix[j] = 0; i = j;
    }
}
static int find_locked(const uint8_t identity[32], uint32_t *at) {
    if (g_ix_ok) {
        for (uint32_t j = ix_home(identity); g_ix[j]; j = (j + 1) & (g_ix_n - 1))
            if (!memcmp(g.v[g_ix[j] - 1].rec.identity, identity, 32)) { if (at) *at = g_ix[j] - 1; return 1; }
        return 0;
    }
    for (uint32_t i = 0; i < g.n; i++)
        if (!memcmp(g.v[i].rec.identity, identity, 32)) { if (at) *at = i; return 1; }
    return 0;
}

// ---------------- 读 ----------------
static int read_file(const char *path, int installed, uint8_t **out, size_t *out_len) {
    *out = NULL; *out_len = 0;
    int fd = installed ? s2a_installed_seed_open(path) : open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) || !S_ISREG(st.st_mode)) { close(fd); errno = EINVAL; return -1; }
    // 上限按硬顶算：上一次会话的 nvk_warm_max 可能比本局大，文件更大也要能读，读后按本局上限截。
    size_t cap = NVK_PROG_WARM_FILE_MAX;
    if (st.st_size < (off_t)NVK_PROG_WARM_HDR_FIELDS || (uint64_t)st.st_size > (uint64_t)cap) { close(fd); errno = EFBIG; return -1; }
    uint8_t *buf = (uint8_t *)malloc((size_t)st.st_size);
    if (!buf) { close(fd); errno = ENOMEM; return -1; }
    size_t off = 0, want = (size_t)st.st_size;
    while (off < want) {
        ssize_t n = read(fd, buf + off, want - off);
        if (n < 0) { if (errno == EINTR) continue; free(buf); close(fd); return -1; }
        if (n == 0) { free(buf); close(fd); errno = EIO; return -1; }   // 短读：文件在脚下被改
        off += (size_t)n;
    }
    close(fd);
    *out = buf; *out_len = want;
    return 0;
}
static uint32_t get_u32(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}
static uint64_t get_u64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= (uint64_t)p[i] << (8 * i);
    return v;
}

// ---------------- 规范输入 ----------------
// 存盘形式：闭包空串、profile 摘要置 0、directABI 置 0（这三项是本机 / 本局事实，载入时填本局的）；其余是游戏侧事实，原样
//   （编码器的输出本身逐字节规范）。
static int blank_check(const struct s2a_input_identity *id) {   // 1 = 是存盘形式
    if (!id->translator_closure || id->translator_closure[0] || id->direct_abi) return 0;
    for (int i = 0; i < 32; i++) if (id->profile_sha[i]) return 0;
    return 1;
}
// note 用的解码 / 编码存储（≈ 66 KB + 16 KB，不放栈上）。只在身份第一次进表时用。
static pthread_mutex_t g_note_dec_mu = PTHREAD_MUTEX_INITIALIZER;
static struct s2a_input_identity_decoded g_note_dec;
static uint8_t g_note_enc[S2A_INPUT_IDENTITY_MAX];
// 调用方给的规范输入 → 存盘形式（malloc）。先核 SHA-256(input) == identity：对不上就是调用方给错了原文（下一局会按错的输入重算身份），不记。
// 0 = 好；-1 = 没给 / 对不上 / 解不开 / 内存不足（*why 写原因）
static int blank_of(const struct nvk_prog_rec *r, uint8_t **out, uint32_t *out_len, const char **why) {
    *out = NULL; *out_len = 0;
    if (!r->input || !r->input_len || r->input_len > S2A_INPUT_IDENTITY_MAX) { *why = "没有规范输入原文"; return -1; }
    uint8_t sha[32];
    warm_sha256(r->input, r->input_len, sha);
    if (memcmp(sha, r->identity, 32)) { *why = "规范输入原文的 SHA-256 与身份不符"; return -1; }
    int rc = -1;
    size_t len = 0;
    pthread_mutex_lock(&g_note_dec_mu);
    if (s2a_input_identity_decode(r->input, r->input_len, &g_note_dec, NULL, 0)) *why = "规范输入原文解不开";
    else if (g_note_dec.id.stage_mask != r->stage_mask) *why = "规范输入的阶段掩码与记录不符";
    else {
        g_note_dec.id.translator_closure = "";
        memset(g_note_dec.id.profile_sha, 0, sizeof g_note_dec.id.profile_sha);
        g_note_dec.id.direct_abi = 0;
        if (s2a_input_identity_encode(&g_note_dec.id, g_note_enc, sizeof g_note_enc, &len)) *why = "规范输入换存盘形式时编码失败";
        else if (!(*out = (uint8_t *)malloc(len))) *why = "内存不足";
        else { memcpy(*out, g_note_enc, len); *out_len = (uint32_t)len; rc = 0; }
    }
    pthread_mutex_unlock(&g_note_dec_mu);
    return rc;
}
// 存盘形式 → 本局身份：填回本局闭包、本机 profile 摘要与 directABI 重新编码、算 SHA-256。核：解得开、确是存盘形式、阶段掩码与记录一致。
// 0 = 好；-1 = 对不上（这条丢掉）
static int reident(struct s2a_input_identity_decoded *d, uint8_t enc[S2A_INPUT_IDENTITY_MAX], const uint8_t *blank, uint32_t len,
                   uint32_t stage_mask, int32_t abi, const char *closure, const uint8_t profile_sha[32], uint8_t out[32], size_t *n) {
    if (s2a_input_identity_decode(blank, len, d, NULL, 0) || !blank_check(&d->id) ||
        d->id.stage_mask != stage_mask) return -1;
    d->id.translator_closure = closure;
    d->id.direct_abi = abi;
    memcpy(d->id.profile_sha, profile_sha, 32);
    if (s2a_input_identity_encode(&d->id, enc, S2A_INPUT_IDENTITY_MAX, n)) return -1;
    warm_sha256(enc, *n, out);
    return 0;
}
static int idmap_cmp(const void *a, const void *b) { return memcmp(((const struct idmap *)a)->old_id, ((const struct idmap *)b)->old_id, 32); }
static void free_slots(struct slot *v, uint32_t n) { for (uint32_t i = 0; i < n; i++) slot_payload_free(&v[i]); }
// 本局身份 → 本局规范输入原文（存盘形式填回本局闭包 / profile / directABI 重编码，并核 SHA-256 = 身份）。给事实复用登记预热发布的程序用：
//   提交线程要按「基键 + 编译器探查过的事实」把预热那份程序登记成可复用的变体（nvk_shader.c fact_warm_note），得有这份程序的完整输入。
//   1 = 写进 out（*out_len 字节）；0 = 清单里没有这个身份 / 存盘形式对不上本局身份 / 本局事实还没就绪。
int nvk_prog_warm_input(const uint8_t identity[32], uint8_t *out, size_t cap, size_t *out_len) {
    if (!identity || !out || !out_len || cap < S2A_INPUT_IDENTITY_MAX) return 0;
    uint8_t *blank = NULL; uint32_t blen = 0, sm = 0;
    pthread_mutex_lock(&g.mu);
    uint32_t at;
    if (find_locked(identity, &at) && g.v[at].blank && g.v[at].blank_len && (blank = malloc(g.v[at].blank_len))) {
        memcpy(blank, g.v[at].blank, g.v[at].blank_len); blen = g.v[at].blank_len; sm = g.v[at].rec.stage_mask;
    }
    pthread_mutex_unlock(&g.mu);
    if (!blank) return 0;
    uint8_t psha[32], csha[32], dkey[32], now[32]; int32_t abi = 0;
    char closure[S2A_INPUT_IDENTITY_CLOSURE_MAX];
    struct s2a_input_identity_decoded *d = malloc(sizeof *d);
    size_t n = 0;
    int ok = d && !fetch_facts(psha, csha, dkey, &abi, closure, NULL) &&
             !reident(d, out, blank, blen, sm, abi, closure, psha, now, &n) && !memcmp(now, identity, 32);
    if (ok) *out_len = n;   // reident 写进 out 的编码长度
    free(d); free(blank);
    return ok;
}


int nvk_prog_warm_load(void) {
    pthread_mutex_lock(&g.mu);
    uint64_t reset_seq = g.reset_seq;
    pthread_mutex_unlock(&g.mu);
    // 本局有效性事实：拿不到（provider 还没激活）就返回 -1 让调度器重试，不拿“没有清单”糊弄过去。
    const char *dir = nvn_plat_dir(NVN_PLAT_DIR_CACHE);
    if (!dir || !dir[0]) return -1;
    uint8_t profile_sha[32], closure_sha[32], device_key[32];
    char closure[S2A_INPUT_IDENTITY_CLOSURE_MAX];
    int32_t direct_abi = 0;
    struct s2a_direct_compile_context pc;
    if (fetch_facts(profile_sha, closure_sha, device_key, &direct_abi, closure, &pc)) return -1;
    const int canon = nvn_plat_flag("nvk_prog_canon_key", 1) != 0;
    const int32_t pc_abi = direct_abi;

    char path[NVK_PROG_WARM_MAX_PATH];
    if (warm_path(path, sizeof path, dir)) {   // 路径过长：本局没有清单，种子也不用（定下来，管线那边不用再等）
        pthread_mutex_lock(&g.mu); if (g.reset_seq == reset_seq) { g.seed_state = 0; g.map_ready = 1; } pthread_mutex_unlock(&g.mu);
        return 0;
    }
    uint8_t *buf = NULL; size_t len = 0;
    // 采集局的记录只来自本局实际绘制；历史配方不能作普通程序的管线真值。
    int capture = nvk_warm_capture_enabled();
    int rf = capture ? -1 : read_file(path, 0, &buf, &len);
    int e = capture ? ENOENT : rf ? errno : 0;
    // 首局（本机还没有清单）：读随包种子。有本机清单一律用本机的，种子不读。
    // 读不动、坏或不属于本局要给原因，按「本局没有清单」继续。包内没有种子走常规提示。
    int from_seed = 0, missing_seed = 0;
    char seed_dir[NVK_PROG_WARM_MAX_PATH] = "", seed_file[NVK_PROG_WARM_MAX_PATH] = "";
    if (!capture && rf && e == ENOENT && !seed_dir_of(seed_dir, sizeof seed_dir)) {
        if (snprintf(seed_file, sizeof seed_file, "%s/" NVK_PROG_WARM_NAME, seed_dir) < (int)sizeof seed_file) {
            uint8_t *sb = NULL; size_t sl = 0;
            int sr = read_file(seed_file, 1, &sb, &sl), se = sr ? errno : 0;
            if (!sr) { buf = sb; len = sl; rf = 0; e = 0; from_seed = 1; }
            else if (se == ENOENT) missing_seed = 1;
            else {
                char m[200]; snprintf(m, sizeof m, "【黄】程序清单随包种子读不动（%d），本局不用种子", se);
                nvn_plat_log(NVN_PLAT_LOG_WARN, "warm", m);
            }
        }
    }
    if (rf) {
        pthread_mutex_lock(&g.mu);
        const int report_seed_miss = missing_seed && g.reset_seq == reset_seq && g.seed_state < 0;
        if (g.reset_seq == reset_seq && !g.have_facts) {
            g.have_facts = 1; memcpy(g.profile_sha, profile_sha, 32); g.direct_abi = pc_abi; memcpy(g.closure_sha, closure_sha, 32);
            memcpy(g.device_key, device_key, 32);
        }
        if (g.reset_seq == reset_seq) { g.seed_state = 0; g.map_ready = 1; }
        pthread_mutex_unlock(&g.mu);
        if (report_seed_miss) seed_missing_warning(seed_dir);
        if (e == ENOENT) {
            nvn_plat_log(NVN_PLAT_LOG_INFO, "warm", "程序清单：目录里还没有本机清单 " NVK_PROG_WARM_NAME "（保留本局记录）");
            return 0;
        }
        { char m[192]; snprintf(m, sizeof m, "【红】程序清单读取失败（%d），整份拒绝", e); nvn_plat_log(NVN_PLAT_LOG_RED, "warm", m); }
        return 0;
    }
    // 整份校验：magic / 版本 / 条目大小 / 条数 / 长度 / FNV，任一不符就不喂给运行时。
    int mismatch = 0;   // 1 = 文件本身好、只是不属于本局（换版本 / 换设备是正常情形，打黄不打红）
    const char *bad = NULL;
    uint32_t count = 0;
    if (len < (size_t)NVK_PROG_WARM_HDR_FIELDS + NVK_PROG_WARM_SUM) bad = "文件太短";
    else if (get_u32(buf) != NVK_PROG_WARM_MAGIC) bad = "magic 不符";
    else if (get_u32(buf + 4) < NVK_PROG_WARM_VERSION) { bad = "旧版清单，作废重采"; mismatch = 1; }   // 换版后的正常情形：打黄，不算坏
    else if (get_u32(buf + 4) != NVK_PROG_WARM_VERSION) bad = "版本不符";
    else if (get_u32(buf + 8) != NVK_PROG_WARM_ENTRY) bad = "条目大小不符";
    else {
        count = get_u32(buf + 12);
        if (count > NVK_PROG_WARM_ABS_MAX) bad = "条数超过硬顶";
        else {   // 变长条目：逐条走一遍，每条的 c1 长度在 [MIN, MAX]、规范输入长度在 (0, S2A_INPUT_IDENTITY_MAX]、合计正好落到校验和之前
            uint64_t off = NVK_PROG_WARM_HDR_FIELDS, end = (uint64_t)len - NVK_PROG_WARM_SUM;
            for (uint32_t i = 0; i < count && !bad; i++) {
                if (off + NVK_PROG_WARM_ENTRY > end) { bad = "长度与条数不符"; break; }
                const uint8_t *e = buf + off; off += NVK_PROG_WARM_ENTRY;
                for (int st = 0; st < NVK_PROG_REC_STAGES && !bad; st++) {
                    if (!(e[REC_C1_OK] & (1u << st))) { if (get_u32(e + REC_C1_LEN + 4 * st)) bad = "条目 c1 长度与有效位不符"; continue; }
                    uint32_t cl = get_u32(e + REC_C1_LEN + 4 * st);
                    if (cl < NVK_PROG_REC_C1_MIN || cl > NVK_PROG_REC_C1_MAX) bad = "条目 c1 长度越界";
                    else if (off + pad4(cl) > end) bad = "长度与条数不符";
                    else off += pad4(cl);
                }
                if (bad) break;
                if (off + 4 > end) { bad = "长度与条数不符"; break; }
                const uint32_t il = get_u32(buf + off);
                if (!il || il > S2A_INPUT_IDENTITY_MAX) bad = "条目规范输入长度越界";
                else if (off + 4 + pad4(il) > end) bad = "长度与条数不符";
                else off += 4 + pad4(il);
            }
            if (!bad && off != end) bad = "长度与条数不符";
            if (!bad && get_u64(buf + len - NVK_PROG_WARM_SUM) != fnv1a64(buf, len - NVK_PROG_WARM_SUM)) bad = "FNV 校验不符";
        }
    }
    // 文件头的设备键 / directABI 只作标注：清单是游戏侧输入，别的设备、别的接口版本记的也照收，下面逐条按本机重算身份
    //   （12-02 定：编译产物失效照拒，游戏侧输入不许因版本 / 设备整份拒）。
    const int other_device = !bad && (memcmp(buf + 60, device_key, 32) || (int32_t)get_u32(buf + 48) != pc_abi);
    // 逐条（锁外：重算身份要解码 + 编码 + SHA-256，几千条不能压着提交线程的 note）：结构合法性；规范输入按本局闭包重算身份；
    //   本局上限内按文件顺序（= 热点降序）保留。超过本局上限的（上次上限更大）按 rejected 记。
    uint32_t usable = 0, filtered = 0, input_bad = 0, remapped = 0, map_n = 0;
    uint32_t limit = warm_limit();
    uint32_t keep_cap = bad ? 0 : count < limit ? count : limit;
    struct slot *disk = keep_cap ? (struct slot *)calloc(keep_cap, sizeof *disk) : NULL;
    struct idmap *map = !bad && count ? (struct idmap *)malloc((size_t)count * sizeof *map) : NULL;
    struct s2a_input_identity_decoded *dec = !bad && count ? (struct s2a_input_identity_decoded *)malloc(sizeof *dec) : NULL;
    uint8_t *enc = !bad && count ? (uint8_t *)malloc(S2A_INPUT_IDENTITY_MAX) : NULL;
    if (!bad && count && ((keep_cap && !disk) || !map || !dec || !enc)) {
        free(disk); free(map); free(dec); free(enc); free(buf);
        nvn_plat_log(NVN_PLAT_LOG_RED, "warm", "【红】程序清单载入：内存不足，本局不预热（稍后重试）");
        return -1;
    }
    size_t eoff = NVK_PROG_WARM_HDR_FIELDS;   // 整份校验已走过一遍，这里按同样的步长取
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    uint32_t reident_n = 0;
    for (uint32_t i = 0; i < count && !bad; i++) {
        const uint8_t *e = buf + eoff; eoff += NVK_PROG_WARM_ENTRY;
        struct slot s;
        memset(&s, 0, sizeof s);
        memcpy(s.rec.identity, e, 32);
        s.rec.stage_mask = get_u32(e + 32);
        memcpy(s.rec.keys, e + REC_KEYS, sizeof s.rec.keys);
        s.rec.c1_ok = e[REC_C1_OK];
        s.rec.lp_ok = e[REC_LP_OK];   // 3 = 运行时透明测试，2 = 含存储对齐判据，旧清单里的 1 当不可用
        s.rec.lp_ssbo_window = e[REC_LP_SSBO_WINDOW];
        const uint8_t flags = e[REC_FLAGS];
        s.rec.alias = (flags & REC_FLAG_ALIAS) != 0;
        s.rec.lp_zremap = (flags & REC_FLAG_LP_ZREMAP) != 0;
        for (int st = 0; st < NVK_PROG_REC_STAGES; st++) {
            if (!(s.rec.c1_ok & (1u << st))) continue;
            s.rec.c1_len[st] = get_u32(e + REC_C1_LEN + 4 * st); s.rec.c1[st] = buf + eoff; eoff += pad4(s.rec.c1_len[st]);
        }
        s.rec.uses = get_u32(e + REC_USES);
        s.last_use_rank = get_u64(e + REC_LAST_USE);
        const uint32_t il = get_u32(buf + eoff);
        const uint8_t *blank = buf + eoff + 4;
        eoff += 4 + pad4(il);
        if ((flags & ~REC_FLAGS_KNOWN) || !rec_well_formed(&s.rec)) { filtered++; continue; }
        uint8_t now_id[32];
        size_t encoded_len = 0;
        reident_n++;
        if (reident(dec, enc, blank, il, s.rec.stage_mask, pc_abi, closure, profile_sha, now_id, &encoded_len)) { input_bad++; continue; }
        const int alpha = dec->id.gfx && dec->gfx.alpha_test_compare && !strcmp(dec->gfx.alpha_test_compare, NVK_LP_ALPHA_COMPARE);
        if (alpha != (s.rec.lp_ok == NVK_LP_ALPHA_RECORD) || (alpha && dec->id.transform_feedback_enabled)) {
            input_bad++; continue;
        }
        s.rec.depth_neg1 = dec->id.gfx && dec->id.gfx->has_depth_mode && dec->id.gfx->depth_mode;
        // v6 深度重映射只能来自没有 Xfb 的 near=-w 程序。
        if (s.rec.lp_zremap && (dec->id.transform_feedback_enabled || !s.rec.depth_neg1)) { input_bad++; continue; }
        if (memcmp(now_id, s.rec.identity, 32)) {   // 换了翻译器（或 profile 里闭包那两项）：身份改算，记下映射给管线清单
            memcpy(map[map_n].old_id, s.rec.identity, 32); memcpy(map[map_n].new_id, now_id, 32); map_n++;
            memcpy(s.rec.identity, now_id, 32);
            remapped++;
        }
        if (s.rec.stage_mask != 32u) {
            s.rec.texture_array_length = dec->id.texture_array_length;
            s.rec.sampler_array_length = dec->id.sampler_array_length;
            s.rec.draw.topology = nvk_topology_from_name(dec->gfx.topology);
            for (unsigned j = 0; j < 8; j++)
                nvk_warm_output_type(&s.rec.draw, j, dec->gfx.fragment_output_types[j]);
            for (unsigned j = 0; j < 32; j++)
                nvk_warm_attr_type(&s.rec.draw, j, dec->gfx.attribute_types[j]);
        }
        if (usable == keep_cap) { filtered++; continue; }   // 本局上限比文件小：更冷的丢掉
        const uint8_t c1_had = s.rec.c1_ok;
        rec_intern_c1(&s.rec);   // 指针换成本模块的副本（buf 马上释放）
        if (s.rec.c1_ok != c1_had || !(s.blank = (uint8_t *)malloc(il))) { filtered++; continue; }   // 内存不足拷不下：这条不收，不发布缺 c1 的程序
        memcpy(s.blank, blank, il); s.blank_len = il;
        if (canon && encoded_len && s.rec.stage_mask != 32u) {
            s.canon = malloc(sizeof *s.canon + encoded_len);
            if (s.canon) {
                *s.canon = (struct nvk_prog_canon_input){.session = pc.session, .generation = pc.generation,
                                                        .len = (uint32_t)encoded_len};
                memcpy(s.canon->identity, now_id, 32);
                memcpy(s.canon->bytes, enc, encoded_len);
            }
        }
        disk[usable++] = s;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const uint64_t reident_ms = (uint64_t)((t1.tv_sec - t0.tv_sec) * 1000 + (t1.tv_nsec - t0.tv_nsec) / 1000000);
    free(dec); free(enc);
    if (map_n > 1) qsort(map, map_n, sizeof *map, idmap_cmp);
    if (usable) qsort(disk, usable, sizeof *disk, slot_cmp);
    pthread_mutex_lock(&g.mu);
    if (g.reset_seq != reset_seq || (g.have_facts &&
        (memcmp(g.profile_sha, profile_sha, 32) || g.direct_abi != pc_abi ||
         memcmp(g.closure_sha, closure_sha, 32)))) {
        pthread_mutex_unlock(&g.mu); free_slots(disk, usable); free(disk); free(map); free(buf); return 0;
    }
    if (!g.have_facts) {
        g.have_facts = 1; memcpy(g.profile_sha, profile_sha, 32); g.direct_abi = pc_abi; memcpy(g.closure_sha, closure_sha, 32);
        memcpy(g.device_key, device_key, 32);
    }
    g.seed_state = 0;   // 走到这里本局就定了：下面只有「种子整份收下」才改成 1
    g.map_ready = 1;
    if (bad) {
        pthread_mutex_unlock(&g.mu);
        free(buf);
        if (from_seed) {   // 随包种子坏 / 不属于本局：锦上添花，打黄一行、不用，不算本机清单坏
            char m[288]; snprintf(m, sizeof m, "【黄】程序清单随包种子不用：%s（%u 条）；本局按没有清单走，首遇照常准备", bad, (unsigned)count);
            nvn_plat_log(NVN_PLAT_LOG_WARN, "warm", m);
            return 0;
        }
        { char m[288]; snprintf(m, sizeof m, "%s程序清单整份拒绝：%s（%u 条）", mismatch ? "【黄】" : "【红】", bad, (unsigned)count);
          nvn_plat_log(mismatch ? NVN_PLAT_LOG_WARN : NVN_PLAT_LOG_RED, "warm", m); }
        return 0;
    }
    // 事务提交：当前局记录优先，磁盘按热点填空位。重合身份保留当前元数据，
    // uses 取较大值，不把可能已保存过的同一段历史再相加。
    uint32_t cap = g.n + usable;
    if (cap > limit) cap = limit;
    if (cap < g.n) cap = g.n;
    struct slot *merged = cap ? (struct slot *)malloc((size_t)cap * sizeof *merged) : NULL;
    struct nvk_prog_rec *plan = usable ? (struct nvk_prog_rec *)malloc((size_t)usable * sizeof *plan) : NULL;
    struct slot **refs = cap ? (struct slot **)malloc((size_t)cap * sizeof *refs) : NULL;
    if ((cap && (!merged || !refs)) || (usable && !plan)) {
        free(merged); free(plan); free(refs);
        pthread_mutex_unlock(&g.mu); free_slots(disk, usable); free(disk); free(map); free(buf); return 0;
    }
    uint32_t n = g.n, plan_n = 0, loaded = 0;
    if (n) memcpy(merged, g.v, (size_t)n * sizeof *merged);
    int cs = nvn_plat_flag("nvk_compute_warm", 1);
    for (uint32_t i = 0; i < usable; i++) {
        uint32_t at;
        // writer 的磁盘条目身份唯一（改算是单射：存盘形式不同 → 编码不同）；只需与 load 前的本局记录查重，
        // 不再扫描刚合入的磁盘项，空本局的常见启动路径保持线性。
        if (!find_locked(disk[i].rec.identity, &at)) {
            if (n >= limit) { filtered++; slot_payload_free(&disk[i]); continue; }
            at = n;
            disk[i].note_version = ++g.note_version;
            merged[n++] = disk[i];
        } else {
            if (merged[at].rec.uses < disk[i].rec.uses) merged[at].rec.uses = disk[i].rec.uses;
            // 本局记录已带自己的存盘形式；发布材料仍来自这次按本局参数改算过的磁盘记录。
            free(disk[i].blank);
            free(merged[at].canon);
            merged[at].canon = disk[i].canon;
        }
        // 冻结集仅来自本次接纳的磁盘条目，不把本局新 note 送去额外编译。
        if (cs || merged[at].rec.stage_mask != 32u) {
            plan[plan_n] = merged[at].rec;
            // 本局 note 可能先到；准备参数仍以本次解码、核对过身份的磁盘输入为准。
            plan[plan_n].texture_array_length = disk[i].rec.texture_array_length;
            plan[plan_n].sampler_array_length = disk[i].rec.sampler_array_length;
            plan[plan_n].draw = disk[i].rec.draw;
            plan[plan_n++].depth_neg1 = disk[i].rec.depth_neg1;
        }
        loaded++;
    }
    // 计算程序排最前（稳定，其余保持热点顺序）：计算程序后记、uses 小，原样排在几千条图形之后；它的管线是最贵的那种
    //   （单条 7–8 秒），管线预热要等程序发布才建得了，程序这一层也得先走到它（nvn_vk_pipe_warm.c 同理）。
    uint32_t plan_cs = 0;
    if (cs) for (uint32_t i = 0; i < plan_n; i++) if (plan[i].stage_mask == 32u) {
        struct nvk_prog_rec r = plan[i];
        memmove(plan + plan_cs + 1, plan + plan_cs, (size_t)(i - plan_cs) * sizeof *plan);
        plan[plan_cs++] = r;
    }
    // 变体（rec.alias）稳定挪到尾档：代表（含最前面的计算程序）先做、管线靠代表建；变体在管线之后由 take_alias 取，不拖首帧
    uint32_t plan_a0 = 0;
    for (uint32_t i = 0; i < plan_n; i++) if (!plan[i].alias) {
        struct nvk_prog_rec r = plan[i];
        memmove(plan + plan_a0 + 1, plan + plan_a0, (size_t)(i - plan_a0) * sizeof *plan);
        plan[plan_a0++] = r;
    }
    if (plan_cs > plan_a0) plan_cs = plan_a0;
    // Loaded history and pre-load live notes are distinct domains. Normalize
    // each in order, placing live notes after disk without affecting the plan.
    uint64_t max_rank = n > g.n ? rebase_ranks(merged + g.n, n - g.n, refs, 0) : 0;
    max_rank = rebase_ranks(merged, g.n, refs, max_rank);
    free(refs);
    free(disk);
    g.note_gen++;
    free(g.v); g.v = merged; g.n = n; g.cap = cap;
    ix_rebuild_locked();
    free(g.plan); g.plan = plan; g.plan_n = plan_n; g.plan_i = 0; g.plan_a0 = g.plan_ai = plan_a0;
    free(g.map); g.map = map; g.map_n = map_n;
    g.limit = limit; g.max_rank = max_rank;
    g.st.loaded = loaded;
    g.st.rejected = filtered + input_bad;
    g.st.remapped = remapped;
    g.st.input_bad = input_bad;
    g.st.reident_n = reident_n;
    g.st.reident_ms = reident_ms;
    g.st.other_device = (uint64_t)other_device;
    if (from_seed) { g.seed_state = 1; snprintf(g.seed_dir, sizeof g.seed_dir, "%s", seed_dir); }
    // recorded / 脏位 / 构建与命中统计属于本局，不因读取成功或失败清零。
    pthread_mutex_unlock(&g.mu);
    free(buf);
    if (input_bad) {
        char m[200];
        snprintf(m, sizeof m, "【黄】程序清单：%u 条的规范输入解不开 / 与记录对不上，丢掉（其余照收）", (unsigned)input_bad);
        nvn_plat_log(NVN_PLAT_LOG_WARN, "warm", m);
    }
    {
        char m[512];   // 中文格式串 + 两段可选说明最长约 365 字节（256 时 -Werror=format-truncation 编不过）
        snprintf(m, sizeof m, "程序清单%s：可用 %u 条（上限 %u，过滤 %u 条，规范输入坏 %u 条），重算身份 %u 条 %llu 毫秒、与文件里记的不同 %u 条%s，热点优先；计算程序 %u 条排最前；同内容组的变体 %u 条排在管线之后",
                 from_seed ? "（随包种子，本机还没有清单）" : "",
                 (unsigned)loaded, (unsigned)limit, (unsigned)filtered, (unsigned)input_bad, (unsigned)reident_n, (unsigned long long)reident_ms,
                 (unsigned)remapped, other_device ? "（文件是别的设备 / 接口版本记的，照收）" : "", (unsigned)plan_cs, (unsigned)(plan_n - plan_a0));
        nvn_plat_log(NVN_PLAT_LOG_INFO, "warm", m);
    }
    return (int)loaded;
}

// 只走开局冻结的快照：与 note / 淘汰 / 落盘排序完全解耦（快照不可变，所以这里不需要持锁读内容，
// 只用锁保护游标）。返回 1 = 取到；0 = 本局快照取完。
int nvk_prog_warm_take(struct nvk_prog_rec *out) {
    if (!out) return 0;
    pthread_mutex_lock(&g.mu);
    int have = g.plan_i < g.plan_a0;
    if (have) { *out = g.plan[g.plan_i]; g.plan_i++; }
    pthread_mutex_unlock(&g.mu);
    return have;
}
// 变体尾档：代表全部取完之后才给（调度先走代表与管线），按热点序。返回 1 = 取到。
int nvk_prog_warm_take_alias(struct nvk_prog_rec *out) {
    if (!out) return 0;
    pthread_mutex_lock(&g.mu);
    int have = g.plan_i >= g.plan_a0 && g.plan_ai < g.plan_n;
    if (have) { *out = g.plan[g.plan_ai]; g.plan_ai++; }
    pthread_mutex_unlock(&g.mu);
    return have;
}
int nvk_prog_warm_alias_pending(void) {
    pthread_mutex_lock(&g.mu);
    uint32_t pending = g.plan_ai < g.plan_n ? g.plan_n - g.plan_ai : 0;
    pthread_mutex_unlock(&g.mu);
    return (int)pending;
}

int nvk_prog_warm_pending(void) {
    pthread_mutex_lock(&g.mu);
    uint32_t pending = g.plan_i < g.plan_a0 ? g.plan_a0 - g.plan_i : 0;
    pthread_mutex_unlock(&g.mu);
    return (int)pending;
}

int nvk_prog_warm_seed_dir(char *out, size_t n) {
    pthread_mutex_lock(&g.mu);
    int s = g.seed_state;
    if (out && n) { if (s == 1) snprintf(out, n, "%s", g.seed_dir); else out[0] = 0; }
    pthread_mutex_unlock(&g.mu);
    return s;
}

int nvk_prog_warm_remap(const uint8_t old_id[32], uint8_t new_id[32]) {
    if (!old_id || !new_id) return 0;
    pthread_mutex_lock(&g.mu);
    int r = g.map_ready ? 0 : -1;
    const struct idmap *m = NULL;
    if (!r && g.map_n) {
        struct idmap key; memcpy(key.old_id, old_id, 32);
        m = (const struct idmap *)bsearch(&key, g.map, g.map_n, sizeof *g.map, idmap_cmp);
    }
    if (m) { memcpy(new_id, m->new_id, 32); r = 1; }
    else memmove(new_id, old_id, 32);
    pthread_mutex_unlock(&g.mu);
    return r;
}

struct nvk_prog_canon_input *nvk_prog_warm_take_input(const uint8_t identity[32], struct nvk_prog_rec *rec) {
    pthread_mutex_lock(&g.mu);
    uint32_t at;
    struct nvk_prog_canon_input *input = NULL;
    if (find_locked(identity, &at)) {
        input = g.v[at].canon;
        g.v[at].canon = NULL;
        if (input && rec) *rec = g.v[at].rec;
    }
    pthread_mutex_unlock(&g.mu);
    return input;
}

int nvk_prog_warm_contains(const uint8_t identity[32]) {
    if (!identity) return 0;
    pthread_mutex_lock(&g.mu);
    int found = find_locked(identity, NULL);
    pthread_mutex_unlock(&g.mu);
    return found;
}

// ---------------- 记 ----------------
static void touch_locked(struct slot *s) {
    if (s->rec.uses != UINT32_MAX) s->rec.uses++;
    s->last_use_rank = ++g.max_rank;
    g.st.recorded++;
    g.heat_dirty = 1;
}
int nvk_prog_warm_touch(const uint8_t identity[32]) {
    uint32_t at = 0;
    pthread_mutex_lock(&g.mu);
    const int have = g.n && g.max_rank != UINT64_MAX && find_locked(identity, &at);
    if (have) touch_locked(&g.v[at]);
    pthread_mutex_unlock(&g.mu);
    return have;
}

static int note_meta_equal(const struct nvk_prog_rec *a, const struct nvk_prog_rec *b) {
    return a->stage_mask == b->stage_mask && a->lp_ok == b->lp_ok &&
           a->lp_ssbo_window == b->lp_ssbo_window && a->alias == b->alias &&
           a->lp_zremap == b->lp_zremap && !memcmp(a->keys, b->keys, sizeof a->keys);
}
static int note_c1_resident(const struct nvk_prog_rec *a, const struct nvk_prog_rec *b) {
    const uint32_t stages = a->stage_mask == 32u ? 1u : a->stage_mask;
    if ((a->c1_ok & stages) != stages || a->c1_ok != b->c1_ok) return 0;
    for (unsigned st = 0; st < NVK_PROG_REC_STAGES; st++)
        if ((a->c1_ok & (1u << st)) &&
            (a->c1_len[st] != b->c1_len[st] || !a->c1[st] || !b->c1[st] ||
             (a->c1[st] != b->c1[st] && memcmp(a->c1[st], b->c1[st], a->c1_len[st]))))
            return 0;
    return 1;
}

int nvk_prog_warm_prove(struct nvk_prog_note_proof *out, const struct nvk_prog_rec *rec, const uint8_t rep[32]) {
    *out = (struct nvk_prog_note_proof){0};
    uint32_t at = 0, rat = 0;
    const int alias = memcmp(rec->identity, rep, 32) != 0;
    pthread_mutex_lock(&g.mu);
    const int have = rec->alias == alias && find_locked(rec->identity, &at) &&
                     (!alias || find_locked(rep, &rat)) &&
                     note_meta_equal(&g.v[at].rec, rec) && note_c1_resident(&g.v[at].rec, rec);
    if (have) {
        *out = (struct nvk_prog_note_proof){
            .generation = g.note_gen, .version = g.v[at].note_version, .slot = at,
            .rep_version = alias ? g.v[rat].note_version : 0, .rep_slot = rat,
        };
    }
    pthread_mutex_unlock(&g.mu);
    return have;
}

int nvk_prog_warm_touch_proven(const struct nvk_prog_note_proof *proof, const struct nvk_prog_rec *rec, const uint8_t rep[32]) {
    if (!proof->version) return 0;
    const int alias = memcmp(rec->identity, rep, 32) != 0;
    pthread_mutex_lock(&g.mu);
    const uint32_t at = proof->slot, rat = proof->rep_slot;
    const int have = g.note_gen == proof->generation && at < g.n &&
                     g.v[at].note_version == proof->version &&
                     !memcmp(g.v[at].rec.identity, rec->identity, 32) &&
                     rec->alias == alias && note_meta_equal(&g.v[at].rec, rec) &&
                     g.max_rank < UINT64_MAX - alias &&
                     (!alias || (rat < g.n && g.v[rat].note_version == proof->rep_version &&
                                 !memcmp(g.v[rat].rec.identity, rep, 32)));
    if (have) {
        if (alias) touch_locked(&g.v[rat]);
        touch_locked(&g.v[at]);
    }
    pthread_mutex_unlock(&g.mu);
    return have;
}
void nvk_prog_warm_note(const struct nvk_prog_rec *rec_in) {
    if (!rec_in || !rec_well_formed(rec_in)) return;
    struct nvk_prog_rec copy = *rec_in; const struct nvk_prog_rec *rec = &copy;
    copy.input = NULL; copy.input_len = 0;   // 调用方的规范输入只在本次调用期间有效：表里只存自己的存盘形式
    rec_intern_c1(&copy);   // 调用方的 c1 只在本次调用期间有效：换成本模块的只读副本（锁外做，拷贝不占清单锁）
    // 身份第一次进表才要存盘形式（解码 + 编码，锁外做）；已有的只加使用，不重复做。
    uint8_t *blank = NULL; uint32_t blank_len = 0;
    pthread_mutex_lock(&g.mu);
    const int known = find_locked(rec->identity, NULL);
    pthread_mutex_unlock(&g.mu);
    if (!known) {
        const char *why = "";
        if (blank_of(rec_in, &blank, &blank_len, &why)) {
            static _Atomic unsigned said;
            if (atomic_fetch_add(&said, 1) < 4) {
                char m[200];
                snprintf(m, sizeof m, "【红】程序清单不记这一条：%s（身份 %02x%02x%02x%02x…）", why, rec->identity[0], rec->identity[1], rec->identity[2], rec->identity[3]);
                nvn_plat_log(NVN_PLAT_LOG_RED, "warm", m);
            }
            pthread_mutex_lock(&g.mu); g.st.input_bad++; pthread_mutex_unlock(&g.mu);
            return;
        }
    }
    pthread_mutex_lock(&g.mu);
    if (!g.cap && ensure_cap_locked(64)) { pthread_mutex_unlock(&g.mu); free(blank); return; }
    if (!g.limit) g.limit = warm_limit();
    if (g.max_rank == UINT64_MAX) {
        struct slot **refs = g.n ? (struct slot **)malloc((size_t)g.n * sizeof *refs) : NULL;
        if (g.n && !refs) { pthread_mutex_unlock(&g.mu); free(blank); return; }
        g.max_rank = rebase_ranks(g.v, g.n, refs, 0);
        free(refs);
    }
    uint64_t rank = ++g.max_rank;
    uint32_t at = 0;
    if (find_locked(rec->identity, &at)) {
        struct slot *s = &g.v[at];
        if (s->rec.uses != 0xFFFFFFFFu) s->rec.uses++;
        s->last_use_rank = rank;
        int payload_changed = !note_meta_equal(&s->rec, rec);
        s->rec.stage_mask = rec->stage_mask; s->rec.lp_ok = rec->lp_ok;   // 同身份即同状态：旧清单读来的 0 在这里刷新
        s->rec.lp_ssbo_window = rec->lp_ssbo_window;
        s->rec.alias = rec->alias;   // 按本局谁先发布定代表（预热先发布代表，一般不变）
        s->rec.lp_zremap = rec->lp_zremap;
        memcpy(s->rec.keys, rec->keys, sizeof s->rec.keys);
        // 缺失的 c1 不覆盖旧值。有效段已在锁外按内容驻留，同地址就是相同字节。
        for (int st = 0; st < NVK_PROG_REC_STAGES; st++)
            if ((rec->c1_ok & (1u << st)) && s->rec.c1[st] != rec->c1[st]) {
                s->rec.c1[st] = rec->c1[st]; s->rec.c1_len[st] = rec->c1_len[st];
                s->rec.c1_ok |= (uint8_t)(1u << st);
                payload_changed = 1;
            }
        if (payload_changed) {
            s->note_version = ++g.note_version;
            g.st.changed++;
            g.payload_dirty = 1;
        }
        g.st.recorded++;
        g.heat_dirty = 1;
        pthread_mutex_unlock(&g.mu);
        free(blank);   // 锁外查时还没有、此刻已有（别的线程先记了）：用表里那份
        return;
    }
    if (!blank) {   // 锁外查时已有、此刻被淘汰了：这一笔不补记（下一次用到再记）
        pthread_mutex_unlock(&g.mu);
        return;
    }
    uint32_t limit = g.limit;
    if (limit < 1) limit = 1;
    if (g.n >= limit) {
        // 满了淘汰最冷的一条（uses 最低；同 uses 最久没用），不拒绝新条目：热点优先。
        //   计算程序保底不淘汰（每局几十条，它的管线单条要建 7–8 秒；图形程序流转快，满表时别让它们把计算项挤掉），
        //   全表都是计算程序时（实际碰不到）照旧挑最冷的。
        //   变体先于代表淘汰（代表是管线预热要借的，变体只省首遇现载）：第 0 遍只看变体。
        uint32_t cold = UINT32_MAX;
        for (int pass = 0; pass < 3 && cold == UINT32_MAX; pass++)
            for (uint32_t i = 0; i < g.n; i++) {
                if (pass == 0 && !g.v[i].rec.alias) continue;
                if (pass == 1 && g.v[i].rec.stage_mask == 32u) continue;
                if (cold == UINT32_MAX || g.v[i].rec.uses < g.v[cold].rec.uses ||
                    (g.v[i].rec.uses == g.v[cold].rec.uses && g.v[i].last_use_rank < g.v[cold].last_use_rank))
                    cold = i;
            }
        ix_del_locked(cold);
        slot_payload_free(&g.v[cold]);
        g.v[cold] = (struct slot){ .rec = *rec, .last_use_rank = rank, .note_version = ++g.note_version, .blank = blank, .blank_len = blank_len };
        g.st.changed++;
        ix_add_locked(cold);
        g.v[cold].rec.uses = rec->uses ? rec->uses : 1;
        g.st.recorded++;
        g.payload_dirty = 1;
        pthread_mutex_unlock(&g.mu);
        return;
    }
    if (ensure_cap_locked(g.n + 1)) { pthread_mutex_unlock(&g.mu); free(blank); return; }
    g.v[g.n] = (struct slot){ .rec = *rec, .last_use_rank = rank, .note_version = ++g.note_version, .blank = blank, .blank_len = blank_len };
    g.st.changed++;
    if (!g.v[g.n].rec.uses) g.v[g.n].rec.uses = 1;
    g.n++;
    ix_add_locked(g.n - 1);
    g.st.recorded++;
    g.payload_dirty = 1;
    pthread_mutex_unlock(&g.mu);
}

void nvk_prog_warm_stat_build(int rc) {
    pthread_mutex_lock(&g.mu);
    if (rc == 0) g.st.built++;
    else if (rc == 1) g.st.retried++;
    else g.st.failed++;
    pthread_mutex_unlock(&g.mu);
}
void nvk_prog_warm_stat_draw_hit(void) { pthread_mutex_lock(&g.mu); g.st.draw_hits++; pthread_mutex_unlock(&g.mu); }
void nvk_prog_warm_stat_draw_miss(void) { pthread_mutex_lock(&g.mu); g.st.draw_miss++; pthread_mutex_unlock(&g.mu); }

void nvk_prog_warm_stats(struct nvk_prog_warm_stats *out) {
    if (!out) return;
    pthread_mutex_lock(&g.mu);
    *out = g.st;
    out->pending = (g.plan_i < g.plan_a0 ? g.plan_a0 - g.plan_i : 0) + (g.plan_ai < g.plan_n ? g.plan_n - g.plan_ai : 0);
    pthread_mutex_unlock(&g.mu);
}

void nvk_prog_warm_reset(void) {
    pthread_mutex_lock(&g.mu);
    reset_locked();
    pthread_mutex_unlock(&g.mu);
}

// ---------------- 写 ----------------
static void put_u8(uint8_t **p, uint8_t v) { (*p)[0] = v; *p += 1; }
static void put_u32(uint8_t **p, uint32_t v) {
    (*p)[0] = (uint8_t)v; (*p)[1] = (uint8_t)(v >> 8); (*p)[2] = (uint8_t)(v >> 16); (*p)[3] = (uint8_t)(v >> 24);
    *p += 4;
}
static void put_u64(uint8_t **p, uint64_t v) {
    for (int i = 0; i < 8; i++) (*p)[i] = (uint8_t)(v >> (8 * i));
    *p += 8;
}
// 临时文件 → 文件 fsync → rename → 目录 fsync（两次 fsync，最多）。失败返回 -1，目标文件保持旧内容。
static int write_atomic(const char *dir, const char *path, const uint8_t *buf, size_t len) {
    char tmp[NVK_PROG_WARM_MAX_PATH + 32];
    if (snprintf(tmp, sizeof tmp, "%s.tmp.%ld", path, (long)getpid()) >= (int)sizeof tmp) return -1;
    {   // 目录由自己建（同 nvn_vk_pipe_warm.c pw_write_atomic：程序全从出包预编库取时没有现场编替它建目录）
        char d[NVK_PROG_WARM_MAX_PATH + 32]; snprintf(d, sizeof d, "%s", dir);
        if (mkdir(d, 0700) != 0 && errno == ENOENT) { char *up = strrchr(d, '/'); if (up && up != d) { *up = 0; (void)mkdir(d, 0700); *up = '/'; } (void)mkdir(d, 0700); }
    }
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return -1;
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, buf + off, len - off);
        if (n < 0) { if (errno == EINTR) continue; close(fd); unlink(tmp); return -1; }
        if (n == 0) { close(fd); unlink(tmp); errno = EIO; return -1; }
        off += (size_t)n;
    }
    if (fsync(fd)) { close(fd); unlink(tmp); return -1; }
    if (close(fd)) { unlink(tmp); return -1; }
    if (rename(tmp, path)) { unlink(tmp); return -1; }
    int dfd = open(dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0) return -1;              // 目标已可见：如实报失败，不回滚（同 program_cache 的约定）
    int rc = fsync(dfd);
    close(dfd);
    return rc ? -1 : 0;
}

static int prog_warm_save(int periodic) {
    pthread_mutex_lock(&g_save_mu);
    uint8_t *buf = NULL;
    size_t len = 0;
    int payload_dirty, heat_dirty;
    uint64_t reset_seq;
    char dir[NVK_PROG_WARM_MAX_PATH] = "", path[NVK_PROG_WARM_MAX_PATH] = "";
    {
        pthread_mutex_lock(&g.mu);
        if ((!g.payload_dirty && (periodic || !g.heat_dirty)) || !g.n) {
            pthread_mutex_unlock(&g.mu);
            pthread_mutex_unlock(&g_save_mu);
            return 0;
        }
        if (!g.have_facts) {   // note 可能早于 load（提交线程先记一笔）：落盘时再取一次会话事实
            uint8_t ps[32], cs[32], dk[32];
            int32_t abi = 0;
            if (!fetch_facts(ps, cs, dk, &abi, NULL, NULL)) {
                memcpy(g.profile_sha, ps, 32); memcpy(g.closure_sha, cs, 32); memcpy(g.device_key, dk, 32); g.direct_abi = abi; g.have_facts = 1;
            }
        }
        if (!g.have_facts) { pthread_mutex_unlock(&g.mu); pthread_mutex_unlock(&g_save_mu); return 0; }
        const char *d = nvn_plat_dir(NVN_PLAT_DIR_CACHE);
        if (!d || !d[0] || snprintf(dir, sizeof dir, "%s", d) >= (int)sizeof dir ||
            warm_path(path, sizeof path, dir)) {
            pthread_mutex_unlock(&g.mu);
            pthread_mutex_unlock(&g_save_mu);
            return 0;
        }
        len = (size_t)NVK_PROG_WARM_HDR_FIELDS + NVK_PROG_WARM_SUM;
        for (uint32_t i = 0; i < g.n; i++) {
            len += NVK_PROG_WARM_ENTRY;
            for (int st = 0; st < NVK_PROG_REC_STAGES; st++) if (g.v[i].rec.c1_ok & (1u << st)) len += pad4(g.v[i].rec.c1_len[st]);
            len += 4 + pad4(g.v[i].blank_len);
        }
        buf = (uint8_t *)malloc(len);
        if (!buf) { pthread_mutex_unlock(&g.mu); pthread_mutex_unlock(&g_save_mu); nvn_plat_log(NVN_PLAT_LOG_RED, "warm", "【红】程序清单落盘：内存不足，本局不写"); return 0; }
        // 落盘顺序 = 下局预热带顺序：uses 降序、同 uses 最近用过的先。排的是下标表（副本），不改 g.v。
        uint32_t *idx = (uint32_t *)malloc((size_t)g.n * sizeof *idx);
        if (!idx) {
            free(buf);
            pthread_mutex_unlock(&g.mu);
            pthread_mutex_unlock(&g_save_mu);
            nvn_plat_log(NVN_PLAT_LOG_RED, "warm", "【红】程序清单落盘：排序下标分配失败（保留旧文件，下次再写）");
            return 0;
        }
        for (uint32_t i = 0; i < g.n; i++) idx[i] = i;
        g_cmp_base = g.v;
        qsort(idx, g.n, sizeof *idx, slot_cmp_idx);
        g_cmp_base = NULL;
        uint8_t *p = buf;
        put_u32(&p, NVK_PROG_WARM_MAGIC);
        put_u32(&p, NVK_PROG_WARM_VERSION);
        put_u32(&p, NVK_PROG_WARM_ENTRY);
        put_u32(&p, g.n);
        memcpy(p, g.profile_sha, 32); p += 32;
        put_u32(&p, (uint32_t)g.direct_abi);
        memcpy(p, g.closure_sha, 8); p += 8;
        memcpy(p, g.device_key, 32); p += 32;
        for (uint32_t i = 0; i < g.n; i++) {
            const struct slot *s = &g.v[idx[i]];
            memcpy(p, s->rec.identity, 32); p += 32;
            put_u32(&p, s->rec.stage_mask);
            memcpy(p, s->rec.keys, sizeof s->rec.keys); p += sizeof s->rec.keys;
            put_u8(&p, s->rec.c1_ok); put_u8(&p, s->rec.lp_ok); put_u8(&p, s->rec.lp_ssbo_window); put_u8(&p, rec_flags(&s->rec));   // 标志字节：变体 / 深度重映射各占一位
            for (int st = 0; st < NVK_PROG_REC_STAGES; st++) put_u32(&p, (s->rec.c1_ok & (1u << st)) ? s->rec.c1_len[st] : 0);
            put_u32(&p, s->rec.uses);
            put_u64(&p, s->last_use_rank);
            for (int st = 0; st < NVK_PROG_REC_STAGES; st++) {
                if (!(s->rec.c1_ok & (1u << st))) continue;
                const uint32_t cl = s->rec.c1_len[st];
                memcpy(p, s->rec.c1[st], cl); memset(p + cl, 0, pad4(cl) - cl); p += pad4(cl);
            }
            put_u32(&p, s->blank_len);
            memcpy(p, s->blank, s->blank_len); memset(p + s->blank_len, 0, pad4(s->blank_len) - s->blank_len); p += pad4(s->blank_len);
        }
        free(idx);
        payload_dirty = g.payload_dirty;
        heat_dirty = g.heat_dirty;
        reset_seq = g.reset_seq;
        g.payload_dirty = g.heat_dirty = 0;   // 写期间的新变化由下一次保存接手
        pthread_mutex_unlock(&g.mu);
    }
    uint8_t *checksum = buf + len - NVK_PROG_WARM_SUM;
    put_u64(&checksum, fnv1a64(buf, len - NVK_PROG_WARM_SUM));
    int rc = write_atomic(dir, path, buf, len);
    free(buf);
    if (!rc) warm_drop_old(dir);
    if (rc) {
        pthread_mutex_lock(&g.mu);
        if (g.reset_seq == reset_seq) {
            g.payload_dirty |= payload_dirty;
            g.heat_dirty |= heat_dirty;
        }
        pthread_mutex_unlock(&g.mu);
    }
    pthread_mutex_unlock(&g_save_mu);
    if (rc) {
        nvn_plat_log(NVN_PLAT_LOG_RED, "warm", "【红】程序清单落盘失败（保留旧文件，下次再写）");
    }
    return rc == 0;
}

void nvk_prog_warm_save(void) { (void)prog_warm_save(0); }
int nvk_prog_warm_save_periodic(void) { return prog_warm_save(1); }
