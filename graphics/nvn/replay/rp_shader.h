// 回放核心 ↔ 着色器来源的接口。
// 核心只知道「给这一笔绘制的事实，要这组阶段的后端着色器和它的绑定布局」；翻译、离线库、跨局缓存、现场编译都在来源那一侧。
// 来源的实现不在核心里：现在在 android/native/gfx_plat/nvk_shader.c（它用的编译链零件搬进共用目录后，这个实现跟着搬，鸿蒙共用）。
#pragma once
#include "nvn_backend.h"

enum { RP_PROG_STAGES = 5, RP_PROG_INLINE_STAGES = 3, RP_PROG_ENT_MAX = 128, RP_BIND_MAX = 512 };   // 0 顶点 1 片元 2 几何 3 细分控制 4 细分求值
enum { RP_MESH_TASK = 1, RP_MESH_MESH = 2, RP_MESH_EMU = 4 };
// 句柄放在游戏用户常量缓冲里的绑定（NVN_RB_TEXU / NVN_RB_TBUFU，语义照 iOS nvn_refl.h / nvn_mtl.m ubo_packed）的来源。
//   一个字：用户常量槽 reg 的字节 off 处的 32 位字；sid = 它是采样器号（读出后左移 20）；pair = 同一 Ryujinx 句柄的另一半
//   （pair_reg / pair_off 处的字，pair_sid 时左移 20），两半相或 = 打包句柄：低 20 位纹理号、高 12 位采样器号。
struct rp_uword { uint8_t reg, sid, pair, pair_sid, pair_reg; uint16_t off, pair_off; };
// 一项的完整来源：tex = 贴图句柄字；samp_kind = 组合采样的采样器来源（0 = 着色器没有采样器半边；NVN_RB_SAMPU = samp 处的字；
//   NVN_RB_SAMPI = 常量采样器号 samp_reg；NVN_RB_SAMP = NVN 采样器槽 samp_reg 绑的句柄）。布局项的 src_reg2 = 本表下标。
//   SAMPI 有两种口径，用 samp_pool 分开（不挤进 samp_reg 的某一位：samp_reg 的 16 位全是号）：
//     samp_pool = 0：宿主登记的采样器号原值（离线库 {"source":"id"}，iOS 口径），不加采样器池起点；
//     samp_pool = 1：着色器里的立即数采样器池下标（#1594 片 3，类型 3 句柄，硬件的 12 位采样器号），采样器号 = 贴图字高 12 位 | samp_reg
//                    （Ryujinx ReadPackedId；字高位为 0 时就是 samp_reg），登记号 = 采样器号 + 当前采样器池起点，
//                    与 NVN_RB_SAMPU 读出的句柄高 12 位、c2 常量采样器（布局项 src_reg2 的 NVN_GPU_SAMP2_CONST）同口径。
struct rp_usrc { struct rp_uword tex, samp; uint8_t samp_kind; uint16_t samp_reg; uint8_t samp_pool; };
enum { RP_PROG_USRC_MAX = 64 };
// Optional verified fragment specialization. Its owner is the shader source.
struct rp_cold_proof {
    nvn_gpu_shader fragment;
    uint8_t variant_sha[32];
    uint32_t fragment_ent, first_word, stride_words, count;
    uint32_t prefix_ent, prefix_byte, prefix_mask;
};
struct rp_tess_layout {
    nvn_gpu_layout_ent ent[RP_PROG_ENT_MAX];
    uint8_t dtt[RP_PROG_ENT_MAX], dcls[RP_PROG_ENT_MAX], difmt[RP_PROG_ENT_MAX];
};
// 每阶段两字，words 的第 w 位标出非空字。按低位到高位遍历即原布局顺序。
struct rp_draw_slots {
    uint64_t bits[RP_PROG_STAGES * 2];
    unsigned words;
};
struct rp_draw_plan {
    struct rp_draw_slots sb, ub, indirect, texture, temporary;
    uint8_t has_img_write, complex_texture;
};
struct rp_mesh_emu;
struct rp_prog {
    nvn_gpu_shader sh[RP_PROG_STAGES];                        // 0 顶点 1 片元 2 几何 3 细分控制 4 细分求值
    nvn_gpu_layout_ent ent[RP_PROG_INLINE_STAGES][RP_PROG_ENT_MAX];  // 与交给后端装载的布局同一份：核心按 src_kind / src_reg 逐项绑定
    uint8_t dtt[RP_PROG_INLINE_STAGES][RP_PROG_ENT_MAX];             // 声明目标 + 1；0 = 未知，沿用登记视图
    uint8_t dcls[RP_PROG_INLINE_STAGES][RP_PROG_ENT_MAX];            // 0 float，1 uint，2 sint，3 depth 比较
    uint8_t difmt[RP_PROG_INLINE_STAGES][RP_PROG_ENT_MAX];           // 存储图像声明的 SPIR-V Image Format（0 = Unknown；计算阶段与图形阶段的 imageBuffer 填，见 nvk_shader.c sampled_decl）
    uint8_t sampler_unused[RP_PROG_INLINE_STAGES][RP_PROG_ENT_MAX];   // 已从 SPIR-V 证明该组合描述符不读取采样器
    struct rp_tess_layout *tess;   // 仅有 TCS/TES 的程序持有两阶段的绑定表
    // 取图倍率证明只供片元阶段读写，按片元布局下标存一份。
    uint8_t rs_norm[RP_PROG_ENT_MAX];         // 内部分辨率（rp_rscale.h）：这一项读缩放的贴图读得对的证明。1 = 只按归一化坐标采样（没有取纹素、尺寸查询）；
                                                              //   2 = 取纹素 / 查尺寸都经过 Ryujinx 的倍率辅助函数，倍率槽见 rs_si。只在内部分辨率开着时给片元阶段填；0 = 没证明，被它读就退回原尺寸
    uint8_t rs_si[RP_PROG_ENT_MAX];           // rs_norm == 2 时：支持缓冲 render_scale / render_scale_y 的下标（1..72），回放按所绑贴图的存储比例写
    uint32_t nent[RP_PROG_STAGES];
    uint8_t mesh;                                             // NVN2 任务 / 网格程序：位 0 = 任务阶段（3 槽），位 1 = 网格阶段（4 槽）
    uint32_t support_bytes;                                   // NVN_RB_SUPPORT 那一项的缓冲长度
    uint32_t attr_mask;                                       // 顶点着色器实际读的属性位
    uint32_t color_out_mask;                                  // 片元着色器写了哪些输出分量：每个颜色目标 4 位（RGBA）。没有片元阶段 / 不知道 = 全 1
    const uint8_t *c1[RP_PROG_STAGES]; uint32_t c1_len[RP_PROG_STAGES]; uint8_t c1_ok;   // NVN_RB_C1：着色器自带的常量段，整段（位 i = 阶段 i 有；长度至少 0x100，
    // 回放线程专用 C1 落位（零表）：0 未落 / 1 已落 slab / 2 永久回退；epoch 防会话收尾 / 结构体拷贝后读旧句柄；sig = 首尾签名。
    uint64_t c1_epoch; uint8_t c1_state[RP_PROG_STAGES]; nvn_gpu_buf c1_buf[RP_PROG_STAGES]; uint64_t c1_off[RP_PROG_STAGES]; uint64_t c1_sig[RP_PROG_STAGES];
    const void *c1_src[RP_PROG_STAGES];   // 落位时的源指针：结构体拷贝后换同长、同首尾签名的另一块缓冲也必须失配
                                                              //   着色器按 vec4 下标可读到整段末尾——八方旅人调色 LUT 读到 2304 字节；iOS nvn_mtl.m c1_store 同样整段，专用缓冲 64 KB）
                                                              //   存储至少有 c1_len 向上补齐到 16 字节那么长（补齐部分为 0），绑定按补齐后的长度
    uint32_t spill_bytes;                                     // 计算：共享内存溢出缓冲每个线程组的字节数（NVN_RB_SPILL 项）；0 = 没有
    // 最终模块的存储副作用。两位均未设置表示未证明。
    uint8_t fu_readonly_stages, fu_storage_stages;
    uint8_t is_compute;                                       // 计算程序：只有 sh[0] / ent[0]，绑定取 NVN 阶段 5 的状态
    uint8_t binst_unread;                                     // 位 i = 阶段 i 已证不读 c0 + 0x644（编译器 c0Reads）：间接绘制不用把 GPU 侧的 base instance 拷进它的驱动段。0 = 读或未知（照旧拷）
    uint8_t z_raw;                                            // 顶点出口 z 原样（不随深度模式改写，出包预编库的程序）：near = -w 时管线设裁剪深度 [-1, 1]
    uint8_t lib_sourced;                                      // 来自出包预编库（libpack）。绑定核对发现声明与实际绑定不符时，rp_shader_lib_reject 据此走现编回退
    uint8_t lib_bad;                                          // 这份程序身份已按绑定核对拒收：解析路径（含事实复用 / 结果合并）绕过它，下次取现编版
    uint8_t adv_blend;                                        // 片元自算颜色目标 0 的高级混合（布局里有 NVN_RB_FBC 目标快照）：管线对目标 0 不再混合（rp_draw.c）
    uint8_t layer_sel;                                        // 选层折叠（设备没有几何着色器，几何阶段被翻译器折掉）：这笔按目标层数逐层画，每层单层附件、片元特化 1026 = 层号（rp_draw）
    uint8_t layer_out;                                        // 顶点 / 几何阶段写渲染目标层号（BuiltIn Layer）：这笔按分层通道画，图元按层号落到附件对应层（iOS nvn_mtl.m layer_out → renderTargetArrayLength）
    struct rp_usrc usrc[RP_PROG_USRC_MAX]; uint32_t nusrc;    // NVN_RB_TEXU / TBUFU 项的句柄来源（布局项 src_reg2 指向这里）
    // 内容身份：S2AI1 v3 规范输入的 SHA-256，也就是来源缓存（g_progs）的键。管线配方与跨会话预热清单
    // 用它跨会话定位「同一份程序」；全 0 = 没有身份（失败项 / 还没算出来），这种程序不进任何清单。
    uint8_t identity[32];
    // 预热清单里代表这组着色器句柄的身份：后端按内容共用句柄，许多身份（只差绑定事实）共用同一组句柄、建出来是同一条管线，
    // 清单只记第一个发布的那个；全 0 = 就用 identity（没有可代表的：还没发布 / 失败项 / 单测替身）。
    uint8_t warm_identity[32];
    const struct rp_cold_proof *cold;
    const struct rp_vac *vac;                                 // 顶点存储拆分（编译结果 vertexCompute）：这笔绘制之前派发的计算版；NULL = 没有。来源持有，随程序释放
    struct rp_mesh_emu *mesh_emu;                             // 任务 / 网格计算仿真（设备没有 VK_EXT_mesh_shader）：任务 / 网格计算版与交换缓冲参数；来源持有，随程序释放
    struct rp_draw_plan draw;
    uint64_t read_mask[RP_PROG_STAGES][2];                    // 位 i = 布局项 i 参与「计算写之后逐项找读」的扫描：有读访问位或常量缓冲项
    uint8_t read_mask_ready;                                  // 1 = 绘制分组、读位图与存储访问事实已按最终布局算好
    uint16_t sbo_ssbo_mask[RP_PROG_STAGES], sbo_ssbo_prew[RP_PROG_STAGES];
    uint8_t sbo_ssbo_stages, sbo_wany, shader_writes;
    uint8_t sbo_ordered;                                      // 每阶段的有效 SSBO 槽严格升序，可按位图保留登记顺序
};
// 任务 / 网格计算仿真：任务 / 网格阶段各是一份计算程序（sh[0] 为 GLCompute SPIR-V、ent[0] 为计算布局）；
//   交换缓冲尺寸由这些事实算：每任务组 payload_words 字载荷，每网格组 max_v / max_p 个顶点 / 图元，
//   顶点记录每条 record_words 字；prim_attrs 时每三角形展开成 3 条记录。
struct rp_mesh_emu {
    uint8_t present, has_task, prim_attrs;
    uint32_t payload_words, max_v, max_p, record_words;
    struct rp_prog task;   // has_task 时有效
    struct rp_prog mesh;
};
// 按最终布局算 read_mask（程序发布后布局不再变；注册 / 编译完成时调一次）。
void rp_prog_read_mask_update(struct rp_prog *p) __attribute__((weak));   // 宿主链接替身可不链 rp_draw.c
static inline const nvn_gpu_layout_ent *rp_prog_ent(const struct rp_prog *p, unsigned st) {
    return st < RP_PROG_INLINE_STAGES ? p->ent[st] : p->tess[st - RP_PROG_INLINE_STAGES].ent;
}
static inline const uint8_t *rp_prog_dtt(const struct rp_prog *p, unsigned st) {
    return st < RP_PROG_INLINE_STAGES ? p->dtt[st] : p->tess[st - RP_PROG_INLINE_STAGES].dtt;
}
static inline const uint8_t *rp_prog_dcls(const struct rp_prog *p, unsigned st) {
    return st < RP_PROG_INLINE_STAGES ? p->dcls[st] : p->tess[st - RP_PROG_INLINE_STAGES].dcls;
}
static inline const uint8_t *rp_prog_difmt(const struct rp_prog *p, unsigned st) {
    return st < RP_PROG_INLINE_STAGES ? p->difmt[st] : p->tess[st - RP_PROG_INLINE_STAGES].difmt;
}
// 顶点存储拆分的计算版（Ryujinx 顶点转计算）：程序只有 sh[0] / ent[0]（is_compute），绑定按顶点阶段（NVN 阶段 0）的状态取、绑到计算管线；
//   ent 里 src_kind = NVN_RB_VAC 的三项是保留位（src_reg 0 vb_info / 1 vertex_output / 2 索引缓冲纹理）。local：SPIR-V 的 LocalSize；out_bytes：每顶点输出字节数
struct rp_vac { struct rp_prog prog; uint32_t local[3]; uint32_t out_bytes; int atomic; };   // atomic：计算版里有原子
struct rp_shader_req {
    uint32_t prim;              // NVNdrawPrimitive
    int rt_count;               // 当前颜色目标个数
    uint32_t rt_format[8];      // 各颜色目标的 NVN 格式（视图改了格式的取视图的）；0 = 空槽
    // 仅在提交线程发现现编结果尚未就绪时调用。可暂缓则返回 1 并写入预算所属帧（S2Harmony #288 首遇建管线不卡出帧；安卓的着色器来源不读，留空即不推迟）。
    int (*compile_defer_frame)(uint64_t *frame);
};
// 当前绘制生效的图形阶段（bit = NVN 阶段 0..4）与各阶段的着色器键。核心按「程序实际有哪些阶段」
// 窄化后的结果（同 iOS bind_stages：VS/FS 不能被关，GS/TCS/TES 程序没有就解绑）；着色器来源只消费这份结果。
uint32_t rp_shader_graphics_stages(void);
int rp_shader_stage_key(unsigned st, uint8_t key[8]);   // 1 = 该阶段已绑定且有键；0 = 没绑定 / 键缺失
struct rp_state;
uint32_t rp_shader_graphics_stages_of(const struct rp_state *S);               // 同上两条，取给定的那份状态（推演用自己那份）
int rp_shader_stage_key_of(const struct rp_state *S, unsigned st, uint8_t key[8]);
// 取当前回放状态（rp_S）下这笔绘制的程序。0 = 得到；1 = 还没好，跳过这笔；-1 = 取不到（已记账）。线程：[提交]。
int rp_shader_resolve(const struct rp_shader_req *q, const struct rp_prog **out);
// 推演（rp_draw.c 首遇管线预读）：状态 S（调用方自己那份，不是 rp_S）下这笔绘制会取到的程序，只认已经在手的：
//   快表命中、已发布、事实复用别名、已采用的非窗口种子。不现编、不读盘、不取离线库、不认领在途、不记预热清单 / 采用 / 读数、不打日志，
//   也不读写回放状态的摘要备忘（那些备忘按代号对回放状态，换一份状态会配错）。0 = 得到；1 = 不在手（推演跳过这笔）；-1 = 取不到。线程：[提交]
int rp_shader_peek(const struct rp_state *S, const struct rp_shader_req *q, const struct rp_prog **out);
// 推演遇到「程序不在手」（rp_shader_peek 返回 1）：提交线程捕获快照，交后台线程按回放同一先后取结果字节（离线库 → 跨局缓存 → 出包预编库，
//   不现编），建好按身份发布，再在那条后台线程上调 done(ctx, 程序)（取不到 / 换代给 NULL）。done 期间程序有借用，回调返回后不许再用它。
//   0 = 已交后台（done 一定会被调且只调一次）；非 0 = 没交（已发布 / 在途 / 算不出身份 / 队列满），done 不会被调。线程：[提交]
int rp_shader_peek_fetch(const struct rp_state *S, const struct rp_shader_req *q, void (*done)(void *ctx, const struct rp_prog *p), void *ctx);
int rp_shader_peek_fetch_busy(void);   // 仍有待取或待通知任务；不计已出队的回调
void rp_shader_peek_fetch_stats(uint64_t *got, uint64_t *miss, uint64_t *full);   // 读数：后台取到 / 取不到 / 队列满没交的次数（累计）
// 推演（计算）：状态 S 下这次派发会取到的计算程序（在手的、不在手的都交推演取库线程；不在手的按预热取法取库、取不到就地现编（nvk_peek_live）后发布），
//   取到后在那条线程上借给 done（NULL = 取不到）。只读回放状态。0 = 交上，-1 = 没交。安卓 / 鸿蒙实现（nvk_shader.c）
// claim 在提交线程拿到与取库相同的完整身份后、入队前调用。返回 0 不入队。
// 未入队时 ctx 仍归调用方；入队后交给 done，回调可能早于本函数返回。
typedef int (*rp_cs_claim_fn)(void *ctx, const uint8_t identity[32]);
int rp_shader_peek_compute(const struct rp_state *S, void (*done)(void *ctx, const struct rp_prog *p), void *ctx,
                           rp_cs_claim_fn claim);
void rp_shader_peek_compute_stats(uint64_t *got, uint64_t *miss, uint64_t *full);   // 读数：计算推演 取到 / 取不到 / 队列满没交（累计）
// 取当前回放状态下计算阶段（NVN 阶段 5）绑着的程序。返回值同上。
int rp_shader_resolve_compute(const struct rp_prog **out);
// 张量核超分网络顶替（rp_tensor.inc）的两件来源侧零件，都不现编、不装着色器、不建管线（安卓实现在 nvk_shader.c；回放核心按弱符号调，缺实现 = 不顶替）：
//   rp_shader_cs_tensor：计算阶段键 key 的源快照（游戏原始代码区）按 tensor_rules.h 的 s2a_tensor_classify 认，cls = {HMMA, 带符号平方, sRGB 门限} 条数。
//     1 = 有完整的 NVN2 源快照、cls 已填（cls[0] = 0 即不是网络）；0 = 没有源快照 / 不是 NVN2 程序。线程：[提交]
//   rp_shader_reflect_compute：当前回放状态下计算阶段程序的绑定反射。程序已在来源缓存里就给它；否则只从在手的结果字节（离线库 → 跨局缓存 → 出包预编库）解析绑定；
//     出包预编库只取绑定表，不核存储窗口变体 / SPIR-V 能力 / 计算共享内存上限这些执行闸（这份程序不会被执行）。
//     0 = 得到（*out 只有 ent[0] / nent[0] / dtt / dcls / difmt / usrc 可用，sh[0] 可能为空，到 rp_shader_reset 前有效）；-1 = 在手的来源里没有（不现编）。线程：[提交]
int rp_shader_cs_tensor(const uint8_t key[8], unsigned cls[3]);
int rp_shader_reflect_compute(const struct rp_prog **out);
uint64_t rp_shader_compile_ns(void);   // 现场编译墙钟合计（纳秒，进程累计），长帧行「现编毫秒」
uint64_t rp_shader_compiled_programs(void);   // 前台解析取得的设备现编程序；每份程序一笔
struct rp_shader_live_compile_stats {
    uint64_t enqueued, wait_ns, pending, fallback, timeout;
    uint64_t compiled, compile_ns, compile_max_ns;   // 编译线程这段时间跑完的份数（成败都算）/ 合计耗时 / 最长一份（排队等候不算）
};
void rp_shader_live_compile_take(struct rp_shader_live_compile_stats *out);   // 着色器来源实现（鸿蒙）；安卓没有，回放侧按弱符号不打日志
// 程序的内容身份（见 struct rp_prog.identity）。1 = 有；0 = 没有（p 为空 / 失败项 / 计算旧路径没记）。
// 线程：[任意]（只读，不加锁）。生命周期：p 有效期间有效。
int rp_shader_prog_identity(const struct rp_prog *p, uint8_t out[32]);
// 按内容身份取已发布到来源缓存的程序：1 = 有；0 = 还没发布 / 这份身份不在本局。
// 给预热后台线程按管线配方找程序用（建管线要拿程序阶段的着色器句柄）。
// 线程：[后台]。生命周期：借用指针，到会话收尾（rp_shader_reset）前有效：取到之后不允许再等编译。
int rp_shader_prog_by_identity(const uint8_t identity[32], const struct rp_prog **out);

// 程序借用：后台消费者（管线预热、预取）从 rp_shader_prog_by_identity 拿到 rp_prog* 之后，整段使用期间
// 必须持有借用。收尾（rp_shader_reset）与预热静默判据都等借用归零才允许释放程序记录：代际判断只能决定
// 「迟到结果还能不能安装」，不能证明对象仍存活。
//   1 = 借到（*out 有效，跨线程只读）；0 = 这个身份还没发布；-1 = 会话已停 / 参数问题。
int rp_shader_prog_borrow(const uint8_t identity[32], const struct rp_prog **out);
void rp_shader_prog_return(const uint8_t identity[32]);
int  rp_shader_prog_borrowed(void);   // 当前未归还的借用数（静默 / 收尾判据）
// 绑定核对（声明 vs 实际绑定）在绘制 / 派发时失败：这份程序若是出库版（lib_sourced），把它的身份标记
// 为「不再取出包库、不再按已发布项 / 别名命中」——调用方再调一次 resolve 即得现编版（同一笔换程序重新绑定）。
//   1 = 已标记，值得重取；0 = 不是出库版（没有可退的替代，照旧具名跳过）。线程：[提交]。
int rp_shader_lib_reject(const struct rp_prog *p);
void rp_shader_reset(void);     // 会话收尾：放掉全部着色器
// 事实复用（#1187）别名表与变体表的项数之和：rp_shader_reset 之后必须为 0（单测据此判清空，不靠悬空别名解引用的未定义行为）
unsigned rp_shader_fact_entries(void);
// 游戏常量缓冲里的贴图句柄指向没登记的号、按默认描述符给了编译事实的次数（信息计数，不是未接；会话收尾清零）。#1594 片 4
uint64_t rp_shader_ubo_default_fact_count(void);
