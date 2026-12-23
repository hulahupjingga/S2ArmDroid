// 程序预热清单：本机玩这款游戏真实用过的「程序内容身份」（跨会话、设备侧增长）。下次开局由预热线程
// 提前完成读盘 / 离线库取 → 解析 → 建后端着色器与绑定布局，发布到来源缓存（g_progs），真实 draw 直接
// 命中；取不到的照旧走同步路径，绘制语义不变（不跳过任何绘制）。
//
// 蓝本：iOS graphics/nvn/gfx/nvn/nvn_mtl.m 的 warm_start / warm_prepare（:9097 / :8973，清单预热在后台、
// 首帧不挡）与 pso_user.tsv（设备侧增长）。差别：iOS 一行 = 一条 Metal PSO；这里程序与管线分开记，
// 因为 Vulkan 的程序对象（着色器模块 + 绑定布局）与管线对象分别由两边 owner 持有（见 nvn_vk_pipe_warm.h）。
//
// 身份：S2AI1 v3 规范输入的 SHA-256，也就是来源缓存（g_progs）的键，等于 struct rp_prog.identity。
// session / generation / request_id 是传输身份，换一局就变，不进清单（方案 §5.5.2 第 8 条：拿它们当
// 盘上键会让预热永远不命中）。
// 文件：<nvk_session_cache_dir()>/programs-v6.bin（一款一份，固定名；该目录已经是 <state>/direct-cache/nvn-vk，不要再套一层）。
// magic + 版本 + 条目大小 + 条数 + FNV-1a 校验；损坏 / 超限 / 短读一律整份拒绝，绝不喂给运行时。写：临时文件 + fsync + rename + 目录 fsync。
// 换翻译器不作废（12-02 定：内容一样的东西不能因为我们自己的校验失效）：每条带「规范输入原文」，其中翻译器闭包编成空串、
//   profile 摘要置 0；读清单时逐条填回本局闭包与 profile 摘要重新编码、算 SHA-256，得到本局身份（换了翻译器身份就跟着换）。
//   旧身份 → 新身份的映射留给管线清单（nvk_prog_warm_remap）。设备 / directABI 也不核（文件头的设备键只作标注）：
//   清单是游戏侧输入，按本机 profile 摘要与 directABI 一样重算（12-02 定）。
// 线程：note 在提交线程（真实 resolve 成功后）；load/take/build/pending/save 由预热线程（Lead 的
// nvn_warm.c）调用；stats 任意线程。
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "nvn_vk_warm_draw.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NVK_PROG_REC_STAGES 5
#define NVK_PROG_REC_C1_MIN 0x100     // c1 完整判据，与 source_store / build 同源（views[st].c1_bytes >= 0x100 才算捕获）
#define NVK_PROG_REC_C1_MAX 0x10000   // 单阶段 c1 上限，与 source_store 接受的 c1 范围上限同源

// 一条记录：身份 + 阶段掩码 + 各阶段 8 字节源键 + 各阶段 c1 常量段。
//   · 源键：sha256(control‖code) 的前 8 字节，只作日志/定位；
//   · c1：解析该程序时随源快照捕获的常量段（nvk_shader.c build() 逐字节拷进 rp_prog.c1）。必须随记录落盘：
//     开局预热时游戏还没 ProgramSetShaders（source_store 是空的），拿不到 views；而 rp_draw.c 对带 C1
//     绑定的程序在 c1_ok 位不齐时直接跳过绘制（"c1_segment_not_captured"），所以预热产品必须与真实
//     解析的产品逐位一致——照抄当时的 c1，不重新解释控制段。
//   · uses：本机真实使用次数（note 命中同一身份时 +1）。清单落盘按 uses 降序、同 uses 按使用顺序
//     从新到旧，预热带照这个顺序做：热点先准备好（真机 45 秒里出现了 4430 个不同身份，全量预热
//     不现实，热点优先才让常见路线先安全）。
// 单独的身份与 lp_ok 取值。旧读取器不会把运行时透明测试程序按普通 FS 预热。
#define NVK_LP_ALPHA_COMPARE "RuntimeAlpha"
#define NVK_LP_ALPHA_RECORD 3
struct nvk_prog_rec {
    uint8_t identity[32];                   // = SHA-256(input)（note 时由模块核对，不符不记）
    uint32_t stage_mask;                    // 图形阶段掩码，或 32 = 计算阶段
    uint8_t keys[NVK_PROG_REC_STAGES][8];
    uint8_t c1_ok;                          // 位 i = 阶段 i 的 c1 完整（口径同 views[st].c1_bytes >= 0x100）
    uint8_t lp_ok;                          // 2 = 普通出包库，3 = 运行时透明测试，旧的 0/1 保守走现编
    uint8_t lp_ssbo_window;                 // 非对齐程序已用过带窗口补偿的库，预热也必须核对补偿合同
    uint8_t alias;                          // 1 = 同内容组的变体（不是代表）：代表与管线之后再预热发布（省真实绘制首遇时的读盘 + 建程序）
    uint8_t lp_zremap;                      // 本次命中经过 VS 深度重映射；预热按同一合同取件
    uint8_t depth_neg1;                      // 冻结预热计划从规范输入取出，不另写盘
    // c1 整段（位 st 有效时 c1_len[st] 在 [MIN, MAX]）。只截前 0x100 字节会让预热建出后段全 0 的程序、以同一身份发布给真实绘制
    //   （八方旅人调色 LUT 读到第 2304 字节 → 场景整幅黑）。指针：note 的调用方传自己的字节（只在调用期间读）；
    //   清单里的记录（take 拿到的、note 存下的）指向本模块的只读副本——只追加、按内容去重、进程内不释放，记录按值拷贝随便传。
    uint32_t c1_len[NVK_PROG_REC_STAGES];
    const uint8_t *c1[NVK_PROG_REC_STAGES];
    uint32_t uses;                          // 只用于排序/淘汰，不进身份
    // 规范输入原文（S2AI1，s2a_input_identity_encode 的输出，identity 就是它的 SHA-256）：只在 note 时由调用方给，只在调用期间读。
    //   清单只在身份第一次进表时用它（换成闭包空串、profile 摘要与 directABI 置 0 的形式存一份，供下一局按当时的本机与翻译器重算身份）；
    //   take 拿到的记录这里是 NULL。没有它（或解不开、与 identity 对不上）的 note 不进表。
    const uint8_t *input;
    uint32_t input_len;
    // 只从已有的规范输入恢复，不改变预热清单的落盘格式。
    uint32_t texture_array_length, sampler_array_length;
    struct nvk_warm_draw draw;  // 仅载入计划使用，从已解码规范输入提取
};

// 读清单：不按翻译器 / 设备 / directABI 整份拒（文件头设备键只作标注），逐条按本机 profile + 本局闭包重算身份，
// 规范输入解不开的条目丢掉（计入 rejected，打一行黄）。
// 不检查 source_store（开局它本来就是空的——c1 已经随记录落盘，预热不依赖游戏先装载源）。
// 返回本次接纳的磁盘条数；<0 = 目录/provider 未就绪。只由预热线程调用一次。
// 缺失、读失败、整份拒绝均保留本局记录/冻结集/统计；跨 reset 的读取不提交。
// 成功时当前记录优先，磁盘按热点填余位；重合身份保留当前元数据，uses 取 max，
// 不累加可能重叠的历史。本局新 note 不加入冻结预热集，磁盘重合项用合并后的记录。
// v1 的 64 位最近使用字段继续兼容旧时间戳，仅保留相对顺序。当前局的 note 比载入历史更新。
int nvk_prog_warm_load(void);

// 随包种子（首局预热）：本机还没有清单时，load 改读包里带的同名种子
//   <S2A_SHADER_REVISION_ROOT>/shaders/direct/warm-vk/seed/programs-v6.bin（每款一份、固定目录名 seed：不按设备 / 翻译器分）。
//   种子就是一台安卓真机跑局落下的本清单（同一格式、同一份整份校验，身份载入时按本机重算），出包时由
//   graphics/tools/direct/vk_warm_seed.py 收进包；跑局知识里的苹果管线键换不出这里的身份（身份含设备 profile、纹理与绘制事实，
//   c1 是现场捕获的），所以种子只能来自安卓真机。有本机清单一律不读种子；种子不在 / 坏只打一行，本局按没有清单走。
//   收下种子后本局落盘照常写本机路径：第二局起读本机清单，不再读种子。
// 本局随包种子的状态（管线清单据此决定读不读同目录的管线种子）：
//   -1 = 本局还没定（load 还没走到能定的那一步，调用方稍后再问）；0 = 本局没用随包种子；1 = 用了，out 写入种子目录。
int nvk_prog_warm_seed_dir(char *out, size_t n);

// 载入时的身份换算（管线清单用：它按程序身份引用程序）：-1 = 本局程序清单还没定（稍后再问）；
//   1 = old 是清单里记的旧身份、本局身份不同，new_id 写本局身份；0 = 不用换（new_id 写 old）。线程：[任意]。
int nvk_prog_warm_remap(const uint8_t old_id[32], uint8_t new_id[32]);

// 载入时已重算 SHA 的本局规范输入。只有暖发布取走所有权，未取走的随清单槽释放。
struct nvk_prog_canon_input {
    uint64_t session, generation;
    uint8_t identity[32];
    uint32_t len;
    uint8_t bytes[];
};
struct nvk_prog_canon_input *nvk_prog_warm_take_input(const uint8_t identity[32], struct nvk_prog_rec *rec);

// 预热带游标：1 = 取到一条（游标推进）；0 = 没有更多。
int nvk_prog_warm_take(struct nvk_prog_rec *out);
int nvk_prog_warm_pending(void);
int nvk_prog_warm_take_alias(struct nvk_prog_rec *out);   // 变体尾档：代表全部取完后按热点序给；1 = 取到
int nvk_prog_warm_alias_pending(void);

// 准备一条并发布（返回前结果已对真实 draw 可见，要么已发布要么失败）：
//   0 = 已发布到 g_progs（同身份早已发布也算 0）
//   1 = 需要现场编译且已交给编译服务，稍后重试（本条目没发布）
//  -1 = 失败（已计数；本局不再重试该条）
// 线程：[后台]（预热线程）。不得编码命令、不得碰 rp_S。
int nvk_prog_warm_build(const struct nvk_prog_rec *rec);

// 真实 resolve 成功后记录一条（提交线程）：带上当次源快照的 c1 与 uses=1。去重（identity 已有则
// uses++、刷新记录）与有界（上限按 uses 淘汰最冷的一条；`debug.s2a.nvk_warm_max` 可改，缺省 8192、硬顶 16384）。
void nvk_prog_warm_note(const struct nvk_prog_rec *rec);
int nvk_prog_warm_touch(const uint8_t identity[32]);   // 清单里有这个身份就加一次使用（不改内容）：1 = 有

// 证明绑定到调用方的不可变程序对象。prove 校验槽内载荷；touch 不再读取 C1 字节，调用方仍传同一份不可变 C1。
struct nvk_prog_note_proof {
    uint64_t generation, version, rep_version;
    uint32_t slot, rep_slot;
    uint64_t source_c1[NVK_PROG_REC_STAGES]; // 从源后补的 C1 绑定到实际捕获的条目版本
};
int nvk_prog_warm_prove(struct nvk_prog_note_proof *out, const struct nvk_prog_rec *rec, const uint8_t rep[32]);
int nvk_prog_warm_touch_proven(const struct nvk_prog_note_proof *proof, const struct nvk_prog_rec *rec, const uint8_t rep[32]);

// 同步落盘（Stop / 会话收尾）。失败只计数，不影响收尾。
void nvk_prog_warm_save(void);
int nvk_prog_warm_save_periodic(void);   // 只写有载荷变化的清单，成功落盘返回 1

// 预热线程退出后收拢后台在途工作（后台构建/发布一律不得越过这一步进会话收尾）。
// 返回 0 = 已静；1 = 预算内没静（已记红，调用方按保留会话处理）。线程：收尾线程。
uint64_t nvk_shader_live_translations(void); // 图形和计算现场翻译执行次数，含被编译器拒绝的尝试
int nvk_shader_warm_quiesce(uint32_t budget_ms);

struct nvk_prog_warm_stats {
    uint64_t loaded;      // 最近成功 load 接纳的磁盘条数（含与本局记录重合项）
    uint64_t rejected;    // 最近成功 load 逐条过滤/容量排除的条数；整份失败不改统计
    uint64_t recorded;    // 本局 note 收下的条数
    uint64_t changed;     // 本局 note 改了清单载荷的次数（新收 / 载荷改写 / 顶掉冷条目；只碰热度的不算）：成批落盘按它数新内容（nvn_warm.c）
    uint64_t built;       // 预热带发布成功的条数
    uint64_t failed;      // 预热带失败的条数
    uint64_t retried;     // 返回 1 等待编译的条数
    uint64_t pending;     // 还没有处理完的条数
    uint64_t draw_hits;   // 真实 draw 命中「预建」程序对象的次数（验收用）
    uint64_t draw_miss;   // 真实 draw 没命中、自己同步准备的次数（同一身份预热过却仍 miss 的证据）
    uint64_t remapped;    // 最近成功 load 里身份按本局翻译器 / profile 改算后与文件里记的不同的条数
    uint64_t input_bad;   // 最近成功 load 里规范输入解不开 / 与记录对不上而丢掉的条数（也计在 rejected 里）
    uint64_t reident_n;   // 最近成功 load 逐条重算身份的条数（含解不开的）
    uint64_t reident_ms;  // 上面那段重算花的毫秒（预热线程，首帧前；真机读数）
    uint64_t other_device;// 1 = 文件头的设备键 / directABI 与本机不同（只作标注，照收）
};
void nvk_prog_warm_stats(struct nvk_prog_warm_stats *out);

// ---- 实现补充（nvk_shader.c 与宿主回归用；不改上面的签名）----

// stats.draw_hits 口径（实现约定）：每份「预建程序」第一次被真实 draw 采用时 +1，**不是每笔绘制**；
// 快路径命中不计数。所以它就是「本局有多少份预建程序真的被用上」，不会随绘制笔数放大。
// 本局清单里是否有这个身份（已载入的可用条目 + 本局 note 收下的）。1 = 有。
// 真实 draw 用它区分「清单里有、本局却没被预热发布」（draw_miss）与「清单里本来没有的新程序」
// ——后者是新程序，不是预热失败，不能算 miss。线程：[任意]。
int nvk_prog_warm_contains(const uint8_t identity[32]);
// 本局身份 → 本局规范输入原文（S2AI1 编码，SHA-256 = identity）。1 = 有；0 = 没有 / 对不上 / 本局事实未就绪。cap 至少 S2A_INPUT_IDENTITY_MAX。
int nvk_prog_warm_input(const uint8_t identity[32], uint8_t *out, size_t cap, size_t *out_len);

// 预热带一条的结果记账（nvk_prog_warm_build 自己调，调度器不用调）：
// rc = 0 → built++，1 → retried++，-1 → failed++。
void nvk_prog_warm_stat_build(int rc);
// 真实 draw 的验收计数：返回的程序是预热发布的 / 清单里有却没命中、本笔自己同步准备。线程：[提交]。
void nvk_prog_warm_stat_draw_hit(void);
void nvk_prog_warm_stat_draw_miss(void);

// 清掉本局清单状态（已载入条目、游标、本局记录与统计）。rp_shader_reset 调用；盘上文件不动。
// 同进程换游戏或再开一局必须调用；load() 不清场，只合并当前局。
void nvk_prog_warm_reset(void);


#ifdef __cplusplus
}
#endif
