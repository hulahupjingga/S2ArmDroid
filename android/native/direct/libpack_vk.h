// #1434 安卓离线 Vulkan 直连着色器库：包内 <资源根>/shaders/direct/b-<链>-vk/ 的 LibPack 容器
//   （lib.idx + lib.NNN.pak，与 iOS 同一种容器——共用核在 graphics/nvn/lib_pack_core.inc，
//   POSIX 段在这里：键的 _b.json 种类 1 + _b.spv 种类 52 分片段；几何键按输入图元 _vg<t>.json 112+t + _vg<t>.spv 120+t）。
// 读法与 iOS 同键：NVN 每阶段 8 字节控制键（state->keys[idx]，文件名前 16 位 hex）→ lp_find。
//   _b.json 是逐键单阶段的反射（dsh 批翻链，Metal/Vulkan 共用同一份），_b.spv 是同键 Vulkan 产物
//   （绑定号已按 arg_id×6+阶段号烘焙：vs 0 / gs 3 / ps 4 / cs 5，DshVk.BindToArgIds）。
//   几何着色器没有 Metal 对应物：_vg<t>.json 是 DshVk.CompileGeometry 照 .spv 写的同格式反射，t = 输入图元（点 0 / 线 1 / 三角 3）。
// 命中判据：键的 _b.json 与 _b.spv 都在、_b.json 的 dm_ctl == 键 hex、stage 是本段阶段、
//   _b.spv 是合法 SPIR-V 头；合成的 s2a-direct-program-v1/v2 字节再走 nvn_vk_first_draw 的
//   parse_program 同一套接受——命中不等于可绘制（与 offline_library.h 同一口径）。
// 计数口径：hit = 全部阶段都拿到并合成通过；miss = 包不在/键不在/缺 json 或 spv/
//   程序含 vk 库不出的阶段（tcs/tes）/ 几何程序而设备没开 geometryShader 或输入图元没有那一份（邻接）；
//   reject = 容器坏/段越界/json 损坏/键不符/绑定翻译不出的 kind/几何程序写视口号（不静默丢弃）。
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "spirv_mesh_xo.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    S2A_LIBPACK_HIT = 0,      // 全部阶段都有，程序字节已合成
    S2A_LIBPACK_MISS = 1,     // 容器不在、某键某段不在、或阶段在库外出路（tcs/tes、没开 geometryShader 的几何）
    S2A_LIBPACK_REJECT = -1,  // 找到了但不可接受：容器坏/段坏/json 坏/键不符/绑定种类译不出
    S2A_LIBPACK_INVALID = -2, // 调用方参数错
    S2A_LIBPACK_RETRY = -3,   // 仅 mesh_v1：I/O、内存或不能证明为确定性拒收；不得记入负缓存
};

// 没走出库 / 拒收的原因码（计算取库诊断按码分类，不再从报错文本里找字眼：改文案不会把原因悄悄归错类）。
//   UNALIGNED：存储缓冲非对齐被对齐闸拒（闸在调用方，库件只有对齐变体；库本身不会返回它）；
//   SHARED_LIMIT：spill 程序的 Workgroup 字节数超设备 maxComputeSharedMemorySize，出库拒；
//   REFLECT：SPIR-V 反射 / 能力核拒（不是 SPIR-V、用了设备不开的能力、描述符与声明对不上、装饰读不出）；
//   OTHER：其余拒收（_b.json 损坏 / 键不符 / 绑定种类译不出 / 内存不足等）。
enum s2a_libpack_why {
    S2A_LIBPACK_WHY_NONE = 0,
    S2A_LIBPACK_WHY_UNALIGNED = 1,
    S2A_LIBPACK_WHY_SHARED_LIMIT = 2,
    S2A_LIBPACK_WHY_REFLECT = 3,
    S2A_LIBPACK_WHY_OTHER = 4,
};

struct s2a_libpack;   // 不透明句柄（lp_pack 本体在 .c 里，句柄由 open 分配/close 释放）

// 打开 <dir>（应形如 …/shaders/direct/b-<DMSH_CHAIN>-vk）：lib.idx 核头 + 链版本核（dmsh_chain.h）。
// 返回 1 = 容器开着；0 = 没有 lib.idx（不报红，由调用方决定）；-1 = 容器坏（报红）。
// 成功时 *out 为 malloc 的句柄，调用方 s2a_libpack_close 释放。
int s2a_libpack_open(struct s2a_libpack **out, const char *dir);
void s2a_libpack_close(struct s2a_libpack *lp);
// 这份库里有多少：记录条数、分片数（与 iOS「direct library container」行同口径）、着色器支数（SPIR-V 段数，含几何的各输入图元版）
void s2a_libpack_counts(const struct s2a_libpack *lp, uint32_t *records, uint32_t *shards, uint32_t *shaders);

// 资源根（<revision>）下的出包预编库和本版合不合：引擎开库（nvk_shader.c libpack_for_locked）与 App 扫库
//   （NativeBridge.libraryState → GameLibrary 标「需更新」）共用这一处判据，不各写一份。
//   起因（12-08）：库目录名带链号 b-<DMSH_CHAIN>-vk，App 更新换了链号后按新名找不到旧库，整库静默现编，游戏页也不提示。
//   库件里不存 profileHash / translatorClosure（合成时取本局现值，见 s2a_libpack_program_v1），所以链号是唯一会随 App 变的闸。
// dir 回填本版要的目录；STALE 时 stale 回填找到的那个旧库目录名（如 b-0123456789ab-vk）。
// out 非空且返回 OPEN 时交出打开的句柄（调用方 close）；out 为空只判不留。
#include "s2a_libpack_state.h"   // S2A_LIBPACK_ROOT_*（公开给平台壳的那一半）
int s2a_libpack_open_root(struct s2a_libpack **out, const char *root, char *dir, size_t dir_size,
                          char *stale, size_t stale_size);

// 这把键的库件 _b.json 里「句柄在游戏用户常量缓冲」的贴图坐标（tex_ubo / tbuf_ubo：reg = cbuf − 3、off = 字节偏移），
//   换成编译器 MISSING_FACT 的同一坐标口径（cbufSlot = reg + 3、handle = off / 4），去重后写进 cbuf[] / word[]，最多 cap 个。
//   出包时翻译器已解出这些坐标；宿主现编前照它补事实，就不用每份着色器先失败一次再学（12-08 安卓实机：一局 39 个坐标被报缺 733 次）。
//   返回坐标个数；-1 = 库里没有这把键（或参数错）。句柄数组（msl_type array<…>）不种，照旧按编译器报缺学。
int s2a_libpack_ubo_texture_coords(const struct s2a_libpack *lp, const uint8_t key[8], uint8_t *cbuf, uint16_t *word, int cap);

// Proof that a binding is a scalar combined image sampler in the reflected module.
int s2a_libpack_single_combined(const uint8_t *spv, size_t n, uint32_t set, uint32_t binding);

// 单段读取：键 + 种类 → 调用方 free 的独立对齐副本。分片在打开时只读映射到关库；未映射的片仍可按段读取。
// 同一打开句柄可并发读。关库前由调用方结束所有读取；已返回的副本可在关库后继续使用。
// 返回 0 hit / 1 miss（键或种类不在）/ -1 reject（容器/分片/越界坏）。
int s2a_libpack_get(const struct s2a_libpack *lp, const uint8_t key[8], unsigned kind,
                    uint8_t **bytes, size_t *len, char *why, size_t why_size);

// Ordinary _b.spv section, with the same ownership as s2a_libpack_get.
int s2a_libpack_get_base_spirv(const struct s2a_libpack *lp, const uint8_t key[8], uint8_t **bytes, size_t *len);

// 程序命中：keys[6][8] + stages 位图（只有 vs 0x1、vs+fs 0x3 或 vs+fs+gs 0x7）→ 合成的 s2a-direct-program-v1/v2 字节（malloc，调用方 free）。
//   每阶段取 _b.json + _b.spv：绑定号 = arg_id×6+阶段号（与 .spv 内烘焙的一致），kind 桶照
//   _b.json 的语义种类译：cbuf→uniform、tex/samp_tex→texture、img→image、sbuf 系→storage、
//   support→support(stage="program")；…Smplr / samp* 不另出描述符行。独立 c2 采样器按 v2 附在纹理的 samp_slot；
//   宿主辅助（uvx/lb/ubolen/sbsize/geometry/drvcb/c1）→ uniform/storage 无 guest 槽。
//   任一键缺段/坏段 → 整个程序 MISS/REJECT（半程序不命中）。identity 段由调用方给
//   （direct_abi/profile_hash/translator_closure——与现编 request 同源）。
/* 片元 .spv 的输出映射（同现编结果 info.fragmentOutputMap：每个颜色目标 4 位，第 c 分量 = 位 4×location + c）。
 * 0 = 推出；-1 = 读不懂（数组输出、location ≥ 8 等），调用方不出这一项（消费端按全写）。 */
struct s2a_frag_outputs {
    uint32_t components; // nibble per location
    uint8_t uint_locations, sint_locations;
};
int s2a_libpack_spv_frag_interface(const uint8_t *spv, size_t n, struct s2a_frag_outputs *out);
int s2a_libpack_spv_frag_outputs(const uint8_t *spv, size_t n, uint32_t *map);
struct s2a_libpack_color_outputs {
    uint32_t write_components;   // 四位一槽，仅包括实绑附件和打开的颜色通道
    uint8_t uint_locations, sint_locations, unknown_locations;
};
// LibPack 合成所需的本局事实。旧对齐库可省略设备事实，几何库还需要拓扑和 profile。
//   topology：绘制图元名，与现编请求 graphicsState.topology 同源（nvk_input_topology：Points / Lines / Triangles / …Adjacency）；
//   profile_json：本局 effective profile（s2a_direct_compile_context.profile_json），取 capabilities.supportsGeometryShader，
//   与现编 profile.Caps.SupportsGeometryShader 同一判据：没开 = miss。
struct s2a_libpack_gfx {
    const char *topology;
    uint64_t attr_types;         // 每位置 2 位：0 Float / 1 Uint / 2 Sint / 3 未知（不检查）；attr_types_valid 为 1 时校验顶点段输入数值类
    int attr_types_valid;        // 1 = attr_types 来自本笔真实顶点属性格式（顶点格式与着色器输入类型不匹配是 Vulkan 未定义行为）
    const char *profile_json;
    size_t profile_bytes;
    uint32_t storage_alignment;   // 后端实际的 minStorageBufferOffsetAlignment
    int zremap;                  // 只改最后一级 VS 的 Position.z，片元库件原样
    int require_ssbo_window;      // 本次绑定需要经验证的窗口合同
    const struct s2a_libpack_color_outputs *color_outputs; // NULL：预热等尚无实绑附件事实的调用方
    int speculative;             // Canon-only reads do not enter draw-time LibPack counters.
    int static_c0_reads;          // 从图形库模块提取静态驱动常量读集（会话开关）
    int reflect_only;             // 只要绑定表、模块不执行（张量核网络顶替，nvk_shader.c rp_shader_reflect_compute）：不核「能不能在本设备上跑」的三道闸——
                                  //   存储窗口变体（require_ssbo_window 也不看）、SPIR-V 能力核、计算共享内存上限；绑定表的合成与核对照旧
    // 编译请求里已冻结的两种池长。预热时若没有来源，整池程序留给首次绘制解析。
    uint32_t texture_array_length, sampler_array_length;
    int *uses_pool_arrays;         // 可选输出，仅在图形库件命中时使用，供缓存核对池长
};
uint64_t s2a_libpack_vs_depth_patches(void);
int s2a_libpack_profile_geometry_shader(const char *profile_json, size_t profile_bytes);
int s2a_libpack_profile_vertex_stores(const char *profile_json, size_t profile_bytes);   // 档案 supportsVertexStoreAndAtomics；没有 = 1
uint64_t s2a_libpack_vertex_stores_refused(void);   // 顶点段写存储、设备不支持而拒收（改由现编拆分）的库件段数
/* 能力核（见 .c）：删掉模块用不上的 Float64 / Int64 能力声明（本后端设备从不启用 shaderFloat64 / shaderInt64），
 * 真用到 64 位浮点 / 整型或声明 Int64Atomics 就拒。0 = 可用（*n 可能变小）；-1 = 拒，why 以具名原因开头
 * （fp64_type_used / int64_type_used / int64_atomics_used）。 */
int s2a_libpack_spv_admit_caps(uint8_t *spv, size_t *n, char *why, size_t why_size);
int s2a_libpack_program_v1(const struct s2a_libpack *lp, const uint8_t keys[6][8], uint32_t stages,
                           const struct s2a_libpack_gfx *gfx,
                           uint32_t direct_abi, const char *profile_hash, const char *translator_closure,
                           uint8_t **json, size_t *json_len, char *why, size_t why_size);

// 一个图形阶段用到的存储缓冲槽（调用方据此把「存储缓冲绑定不对齐」收窄到程序真用到的那几个槽）。
//   nvn = NVN 阶段号（vs 0 / fs 1 / gs 2）；topology = 本笔绘制的输入图元名（Points / Lines / Triangles，几何段按它挑 _vg<t>.json，
//   口径同 s2a_libpack_program_v1；vs / fs 不看，可传 NULL）。
//   返回 0 = 读到了，*slots 的位 i = 这一段用 NVN 存储缓冲槽 i（0..15），0 位 = 一个存储缓冲都没用；
//   返回 1 = 说不准，*slots 清零、调用方不许把它当「一个槽都没用」：库里没有这一键 / 这一段读不出 / dm_ctl 或阶段对不上 /
//   有 sbuf 以外的存储种类（或库不认得的绑定种类）/ sbuf 槽号 ≥ 16 / 几何输入图元没有那一份 / 这一段的 .spv 取不到或读不懂。
//   返回 2 = 同样说不准（*slots 清零，调用方照 1 处理），原因单列：这一段的 .spv 声明了 PhysicalStorageBufferAddresses 能力
//   （着色器可以按 64 位地址直接读写内存，不经描述符，也就不经 rp_S.ssbo 的槽，_b.json 的绑定表不是它碰得到的全部存储）。
//   依据：图形库件只认 kind "sbuf"（libpack_vk.c lp_emit_bindings：别的存储种类图形侧没有消费端认的出处，整份拒收、走现编），
//   所以 sbuf 的 reg 集合 = 合成出的 storage 绑定的 nvnSlot 集合 = rp_draw 按 rp_S.ssbo[阶段][槽] 绑的那几个槽。
//   只读：不动 hits / misses / rejects 三个计数（它们只记真正的合成）。
int s2a_libpack_stage_sbuf_slots(const struct s2a_libpack *lp, const uint8_t key[8], unsigned nvn, const char *topology, uint32_t *slots);

// 计算程序命中：单个 cs 键（rp_S.skey[5]）→ kind "compute" 的 s2a-direct-program-v1/v2（malloc，调用方 free），
//   按 nvn_vk_program_parse_compute 的合同合成：绑定号 = arg_id×6+5、每条 count 1、storage 带 cbSlot/cbOffset
//   出处与 rw、c0 驱动常量段挂 slot 0；c0Reads / supportReads 写 null（_b.json 给不出，解析器认可的「未知」），
//   hasUnalignedStorageBuffer 由模块固化结果决定；无掩码的模块写 false。设备与窗口要求通过 gfx 传入。
//   shared_limit = 本设备 maxComputeSharedMemorySize：_b.json 带 spill 标记（批翻链 MSL 侧 32K 阈值溢出事实）
//   时核 _b.spv 的 Workgroup 字节数，超出的程序出库即拒（其 .spv 未做溢出改写，建不出计算管线）。
//   reason（可空）：没取到 / 拒收的原因码（enum s2a_libpack_why）。诊断只按码分类，why 文本只给人看、改文案不影响归类；
//   命中（返回 S2A_LIBPACK_HIT）和「库里没有这一键」（MISS）时是 S2A_LIBPACK_WHY_NONE，只有拒收（REJECT）才带码。
int s2a_libpack_compute_v1(const struct s2a_libpack *lp, const uint8_t key[8],
                           uint32_t direct_abi, const char *profile_hash, const char *translator_closure,
                           uint32_t shared_limit, const struct s2a_libpack_gfx *gfx,
                           uint8_t **json, size_t *json_len, char *why, size_t why_size, int *reason);

// TS/MS 在库里和 CS 一样用 6*arg_id+5，FS 用 6*arg_id+4。set 0 binding 0
// 留给包装器与拉取 VS 的 dm_xo，宿主建布局时追加，绝不写进客体绑定表。
enum { S2A_MESH_XO_BINDING = 0 };
struct s2a_mesh_source {
    const uint8_t *key, *control;
    size_t control_bytes;
    const uint8_t *code;   // MS 的逐图元 SPH 相对完整代码区定位
    size_t code_bytes;
};
struct s2a_mesh_module { uint8_t *json; size_t len; };
struct s2a_libpack_mesh {
    struct s2a_mesh_module task, mesh, graphics;
    struct nvk_mesh_meta ts, ms;
    struct nvk_mesh_component vertex[132], primitive[128]; // ms 指向本对象的数组，不按值搬移
};
// 整份成功才交出三个程序。ts 可空；失败时 out 清零。调用方用 s2a_libpack_mesh_free 释放。
int s2a_libpack_mesh_v1(const struct s2a_libpack *lp, const struct s2a_mesh_source *ts,
                        const struct s2a_mesh_source *ms, const uint8_t fs[8], const struct s2a_libpack_gfx *gfx,
                        uint32_t direct_abi, const char *profile_hash, const char *translator_closure,
                        uint32_t shared_limit, struct s2a_libpack_mesh *out, char *why, size_t why_size);
void s2a_libpack_mesh_free(struct s2a_libpack_mesh *out);

uint64_t s2a_libpack_hits(void);
uint64_t s2a_libpack_misses(void);
uint64_t s2a_libpack_rejects(void);
uint64_t s2a_libpack_caps_stripped(void);   // 删过用不上的 Float64 / Int64 能力声明的模块条数（libpack_caps_stripped）
uint64_t s2a_libpack_interlock_dropped(void);   // 真有互锁临界区、去掉互锁照常画的模块条数（libpack_interlock_dropped；本后端从不启用 VK_EXT_fragment_shader_interlock）

#ifdef __cplusplus
}
#endif
