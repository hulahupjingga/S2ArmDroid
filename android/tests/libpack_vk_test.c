// #1434 宿主回归：离线 Vulkan 直连库（LibPack）POSIX 段读器 + _b.json→v1 适配（native/direct/libpack_vk.c）。
//
// 反例基线（任一成立，运行时就会把不属于本键/已被破坏的字节当命中采纳）：
//   * 把“lib.idx 在/记录在”当命中，不核 dm_ctl、stage、SPIR-V 头；
//   * _b.json 的 bindings 逐字段不核对（arg_id→binding=arg×6+阶段号、tex reg→句柄表字偏移、
//     Smplr/samp* 半边不出行、cbuf→slot+3、sbuf→nvnSlot、宿主辅助无 guest 槽）；
//   * 缺段/坏段/段越界静默当缺席——miss 与 reject 必须分清，reject 不许冒充命中；
//   * 缺 v1 必填字段（storage rw、uniform slot）的合成字节能被 first_draw 判据接受。
// 夹具在 mkdtemp 里现写 lib.idx + lib.000.pak（与 iOS 同一种容器），记录按 (key,kind) 升序。
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "direct/libpack_vk.h"
#include "nvn/nvn_vk_program_result.h"
#include "libpack_texture_spirv.h"
#include "../../graphics/third_party/spirv_cross/spirv.h"
#include "../../graphics/nvn/gfx/nvn/include/nvn.h"

static int fails;
#define CHECK(cond, what) do { if (!(cond)) { printf("FAIL: %s\n", (what)); fails++; } } while (0)

#define CHAIN "0be3f28548fd"   // 与 graphics/nvn/gfx/nvn/dmsh_chain.h DMSH_CHAIN 同值

#define TMPL_CAP 320   // main() 里临时目录模板 tmpl 的容量（拼出来超长时 main 直接退出）
// g_dir 依次放 tmpl、tmpl/bad、tmpl/buffer：按最长的「tmpl + "/buffer"」给够，snprintf 不会截断。
static char g_dir[TMPL_CAP + 32];   // the template plus the longest per-case suffix ("/sepsamp<int>", "/sup<int>"): gcc -Wformat-truncation checks it

static void wr(void *dst, const void *src, size_t n, size_t *at) { memcpy((uint8_t *)dst + *at, src, n); *at += n; }
static void wr32(void *dst, uint32_t v, size_t *at) { wr(dst, &v, 4, at); }
static void wr64(void *dst, uint64_t v, size_t *at) { wr(dst, &v, 8, at); }

// 一条记录 → 24 字节（u64 key; u8 kind; u8 shard; u16 0; u32 len; u64 off）
struct trec { uint64_t key; uint8_t kind, shard; uint32_t len; uint64_t off; };
static int trec_cmp(const void *a, const void *b) {
    const struct trec *x = a, *y = b;
    if (x->key != y->key) return x->key < y->key ? -1 : 1;
    return x->kind < y->kind ? -1 : x->kind > y->kind;
}
// 写 <g_dir>/lib.000.pak（段字节顺序拼接）与 lib.idx；recs[i].off 按拼接回填。
static int mk_pack(struct trec *recs, uint32_t n, const uint8_t *payloads[], size_t plens[], uint32_t nshard) {
    char p[400];
    snprintf(p, sizeof p, "%s/lib.000.pak", g_dir);
    FILE *f = fopen(p, "wb");
    if (!f) return -1;
    uint64_t off = 0;
    for (uint32_t i = 0; i < n; i++) { recs[i].shard = 0; recs[i].off = off; fwrite(payloads[i], 1, plens[i], f); off += plens[i]; }
    fclose(f);
    qsort(recs, n, sizeof *recs, trec_cmp);
    uint8_t idx[48 + 16 + 24 * 128];
    size_t at = 0;
    wr(idx, "S2ALIB\0\0", 8, &at);
    wr32(idx, 1, &at); wr32(idx, n, &at); wr32(idx, nshard ? nshard : 1, &at); wr32(idx, 0, &at);
    char chain[12] = {0}; memcpy(chain, CHAIN, 12);
    wr(idx, chain, 12, &at); memset(idx + at, 0, 48 - at); at = 48;
    for (uint32_t s = 0; s < (nshard ? nshard : 1); s++) { wr64(idx, s == 0 ? off : 0, &at); wr64(idx, 0, &at); }
    for (uint32_t i = 0; i < n; i++) {
        wr64(idx, recs[i].key, &at); idx[at++] = recs[i].kind; idx[at++] = recs[i].shard;
        idx[at++] = 0; idx[at++] = 0;
        wr32(idx, recs[i].len, &at); wr64(idx, recs[i].off, &at);
    }
    snprintf(p, sizeof p, "%s/lib.idx", g_dir);
    f = fopen(p, "wb");
    if (!f) return -1;
    fwrite(idx, 1, at, f);
    fclose(f);
    return 0;
}

static const char *VS_JSON =
    "{\"key\":\"0123456789abcdef_b\",\"stage\":\"vs\",\"dm_ctl\":\"0123456789abcdef\",\"bindings\":["
    "{\"msl_name\":\"vp_c3\",\"kind\":\"cbuf\",\"reg\":0,\"arg_id\":0},"
    "{\"msl_name\":\"vp_s0\",\"kind\":\"sbuf\",\"index\":0,\"reg\":7,\"rw\":true,\"arg_id\":1},"
    "{\"msl_name\":\"vp_t_tcb_8\",\"kind\":\"tex\",\"reg\":5,\"arg_id\":2},"
    "{\"msl_name\":\"vp_t_tcb_8Smplr\",\"kind\":\"samp_tex\",\"reg\":5,\"arg_id\":3},"
    "{\"msl_name\":\"vp_c4\",\"kind\":\"cbuf\",\"reg\":1,\"arg_id\":4},"
    "{\"msl_name\":\"gal_ubo_len\",\"kind\":\"ubolen\",\"arg_id\":5}],"
    "\"vertex_inputs\":[{\"location\":1},{\"location\":3}]}";

static const char *PS_JSON =
    "{\"key\":\"1032547698badcfe_b\",\"stage\":\"ps\",\"dm_ctl\":\"1032547698badcfe\",\"bindings\":["
    "{\"msl_name\":\"fp_c3\",\"kind\":\"cbuf\",\"reg\":0,\"arg_id\":0},"
    "{\"msl_name\":\"fp_t_sep\",\"kind\":\"tex\",\"reg\":128,\"arg_id\":1},"
    "{\"msl_name\":\"fp_i0\",\"kind\":\"img\",\"reg\":2,\"arg_id\":2}]}";

// 同一个片元键，分离贴图带采样器半边：samp_tex（Dsh.cs 句柄类型 0：采样器就是同一个字）给槽；
//   samp（分离采样器槽 3）v1 表达不了，不给槽（消费端如实拒，不按同字高位绑错采样器）
static const char *PS_SAMPTEX_JSON =
    "{\"key\":\"1032547698badcfe_b\",\"stage\":\"ps\",\"dm_ctl\":\"1032547698badcfe\",\"bindings\":["
    "{\"msl_name\":\"fp_c3\",\"kind\":\"cbuf\",\"reg\":0,\"arg_id\":0},"
    "{\"msl_name\":\"fp_t_sep\",\"kind\":\"tex\",\"reg\":128,\"arg_id\":1},"
    "{\"msl_name\":\"fp_t_sepSmplr\",\"kind\":\"samp_tex\",\"reg\":128,\"arg_id\":3},"
    "{\"msl_name\":\"fp_i0\",\"kind\":\"img\",\"reg\":2,\"arg_id\":2}]}";
static const char *PS_SEPSAMP_JSON =
    "{\"key\":\"1032547698badcfe_b\",\"stage\":\"ps\",\"dm_ctl\":\"1032547698badcfe\",\"bindings\":["
    "{\"msl_name\":\"fp_c3\",\"kind\":\"cbuf\",\"reg\":0,\"arg_id\":0},"
    "{\"msl_name\":\"fp_t_sep\",\"kind\":\"tex\",\"reg\":128,\"arg_id\":1},"
    "{\"msl_name\":\"fp_t_sepSmplr\",\"kind\":\"samp\",\"reg\":3,\"arg_id\":3},"
    "{\"msl_name\":\"fp_i0\",\"kind\":\"img\",\"reg\":2,\"arg_id\":2}]}";
// 0x1056805A: 类型 1，c2 字 90（分离贴图 #128）与 c2 字 346（分离采样器 #0）。
static const char *PS_SEPSAMP_C2_JSON =
    "{\"key\":\"1032547698badcfe_b\",\"stage\":\"ps\",\"dm_ctl\":\"1032547698badcfe\",\"bindings\":["
    "{\"msl_name\":\"fp_c3\",\"kind\":\"cbuf\",\"reg\":0,\"arg_id\":0},"
    "{\"msl_name\":\"fp_t_cb196610_1056805A\",\"kind\":\"tex\",\"reg\":128,\"arg_id\":1},"
    "{\"msl_name\":\"fp_t_cb196610_1056805ASmplr\",\"kind\":\"samp\",\"reg\":0,\"arg_id\":3},"
    "{\"msl_name\":\"fp_i0\",\"kind\":\"img\",\"reg\":2,\"arg_id\":2}]}";

static const char *VS_BUFFER_JSON =
    "{\"key\":\"0123456789abcdef_b\",\"stage\":\"vs\",\"dm_ctl\":\"0123456789abcdef\",\"bindings\":["
    "{\"msl_name\":\"vp_c3\",\"kind\":\"cbuf\",\"reg\":0,\"arg_id\":0},"
    "{\"msl_name\":\"vp_s0\",\"kind\":\"sbuf\",\"index\":0,\"reg\":7,\"rw\":true,\"arg_id\":1},"
    "{\"msl_name\":\"vp_t_tcb_8\",\"kind\":\"tbuf\",\"reg\":5,\"arg_id\":2},"
    "{\"msl_name\":\"vp_t_tcb_8Smplr\",\"kind\":\"samp_tex\",\"reg\":5,\"arg_id\":3},"
    "{\"msl_name\":\"vp_c4\",\"kind\":\"cbuf\",\"reg\":1,\"arg_id\":4},"
    "{\"msl_name\":\"gal_ubo_len\",\"kind\":\"ubolen\",\"arg_id\":5}],"
    "\"vertex_inputs\":[{\"location\":1},{\"location\":3}]}";

// 计算键：c0 驱动常量段 / 用户 cbuf / 三种存储来源 / 组合纹理 + 采样器半边 / support / Metal 专用 ubolen，
//   外加一条拿不到 guest 映射的 gmem_map（另一键，用来核「如实拒」）。arg_id 0..7 → binding = arg×6+5。
static const char *CS_JSON =
    "{\"key\":\"c0c1c2c3c4c5c6c7_b\",\"stage\":\"cs\",\"dm_ctl\":\"c0c1c2c3c4c5c6c7\",\"bindings\":["
    "{\"msl_name\":\"cp_c0\",\"kind\":\"drvcb\",\"bank\":0,\"arg_id\":0},"
    "{\"msl_name\":\"cp_c4\",\"kind\":\"cbuf\",\"reg\":1,\"arg_id\":1},"
    "{\"msl_name\":\"cp_s0\",\"kind\":\"sbuf\",\"index\":0,\"reg\":2,\"rw\":true,\"arg_id\":2},"
    "{\"msl_name\":\"cp_s1\",\"kind\":\"sbuf_ubo\",\"index\":1,\"reg\":1,\"off\":32,\"rw\":false,\"arg_id\":3},"
    "{\"msl_name\":\"cp_s2\",\"kind\":\"ubo_ptr\",\"index\":2,\"reg\":3,\"rw\":true,\"arg_id\":4},"
    "{\"msl_name\":\"cp_t_tcb_8\",\"kind\":\"tex\",\"reg\":4,\"arg_id\":5},"
    "{\"msl_name\":\"cp_t_tcb_8Smplr\",\"kind\":\"samp_tex\",\"reg\":4,\"arg_id\":6},"
    "{\"msl_name\":\"support_buffer\",\"kind\":\"support\",\"arg_id\":7},"
    "{\"msl_name\":\"gal_ubo_len\",\"kind\":\"ubolen\",\"arg_id\":8}]}";
// 计算推常量：drvcb bank 24 = NVN2 推常量槽 0（c[24]）→ uniform slot 24（合同 24..31，layout_ent 映 NVN_RB_PUSH）
static const char *CS_PUSH_JSON =
    "{\"key\":\"e0e1e2e3e4e5e6e7_b\",\"stage\":\"cs\",\"dm_ctl\":\"e0e1e2e3e4e5e6e7\",\"bindings\":["
    "{\"msl_name\":\"cp_c24\",\"kind\":\"drvcb\",\"bank\":24,\"arg_id\":0}]}";
static const char *CS_GMEM_JSON =
    "{\"key\":\"d0d1d2d3d4d5d6d7_b\",\"stage\":\"cs\",\"dm_ctl\":\"d0d1d2d3d4d5d6d7\",\"bindings\":["
    "{\"msl_name\":\"cp_s0\",\"kind\":\"gmem_map\",\"index\":0,\"rw\":true,\"arg_id\":0}]}";
// 最小合法 SPIR-V 头（magic / 1.0 / generator 0 / bound 1 / schema 0）：计算解析只核头；纹理分类证不出时按 source 缺省当普通纹理
static const uint32_t CS_SPV[5] = { 0x07230203u, 0x00010000u, 0u, 1u, 0u };

// 计算键 .spv 声明 support_buffer（绑定 47、组 0）而 _b.json 不列 support（11-18 扫 13 份按款预编库：一款开放世界游戏 72 个计算程序里
//   52 个 .spv 用到 support_buffer、_b.json 不列）：只含 OpName + 两条 OpDecorate，lp_spv_bindings 只读这三样
static const char *CS_NOSUP_JSON =
    "{\"key\":\"e0e1e2e3e4e5e6e7_b\",\"stage\":\"cs\",\"dm_ctl\":\"e0e1e2e3e4e5e6e7\",\"bindings\":["
    "{\"msl_name\":\"cp_c0\",\"kind\":\"drvcb\",\"bank\":0,\"arg_id\":0}]}";
static const uint32_t CS_SUP_SPV[] = {
    0x07230203u, 0x00010000u, 0u, 3u, 0u,
    0x00060005u, 2u, 0x70707573u, 0x5f74726fu, 0x66667562u, 0x00007265u,   // OpName %2 "support_buffer"
    0x00040047u, 2u, 33u, 47u,                                             // OpDecorate %2 Binding 47
    0x00040047u, 2u, 34u, 0u,                                              // OpDecorate %2 DescriptorSet 0
};

// 能力核用例：批翻链按「宿主有 FP64」翻出的模块带 OpCapability Float64（Maleoon 920 转换器拒、计算管线建不出）。
//   CAP_UNUSED：Shader + Float64 + Int64，模块里没有 64 位类型 → 两条都删、留 Shader；CAP_F64：真有 OpTypeFloat 64 → 拒；
//   CAP_I64A：Int64Atomics → 拒
static const uint32_t CAP_UNUSED_SPV[] = { 0x07230203u, 0x00010000u, 0u, 3u, 0u,
    0x00020011u, 1u, 0x00020011u, 10u, 0x00040015u, 1u, 32u, 0u, 0x00020011u, 11u, 0x00030016u, 2u, 32u };
static const uint32_t CAP_F64_SPV[] = { 0x07230203u, 0x00010000u, 0u, 3u, 0u,
    0x00020011u, 1u, 0x00020011u, 10u, 0x00030016u, 2u, 64u };
// 只有 64 位常量类型、没有运算：OpTypeFloat %2 64 只被 OpConstant %3 = 1.0 引用（双字字面量 0x3ff00000_00000000）。
//   判据以类型声明为准：照样算用到 Float64 → 拒收，不删能力声明（删了模块就不合法）
static const uint32_t CAP_F64_CONST_SPV[] = { 0x07230203u, 0x00010000u, 0u, 4u, 0u,
    0x00020011u, 1u, 0x00020011u, 10u, 0x00030016u, 2u, 64u, 0x0005002bu, 2u, 3u, 0u, 0x3ff00000u };
static const uint32_t CAP_I64A_SPV[] = { 0x07230203u, 0x00010000u, 0u, 3u, 0u, 0x00020011u, 1u, 0x00020011u, 12u };
static const char *CS_F64_JSON =
    "{\"key\":\"f0f1f2f3f4f5f6f7_b\",\"stage\":\"cs\",\"dm_ctl\":\"f0f1f2f3f4f5f6f7\",\"bindings\":[]}";

// 图形 c0（驱动常量段）夹具：glslang 编出的真 SPIR-V（-V --target-env vulkan1.1），变量 c0 = set 0 的 std140 Uniform Block { uvec4 data[160] }（0xA00 字节，
//   同回放给的驱动段大小）。片元读 data[96].x（0x600）、binding 22 = arg_id 3 × 6 + 片元阶段号 4；顶点读 data[96].x、binding 6 = arg_id 1 × 6 + 阶段号 0。
static const uint32_t libpack_c0_frag_spv[] = {
    0x07230203, 0x00010300, 0x0008000b, 0x00000019, 0x00000000, 0x00020011,
    0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
    0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0006000f, 0x00000004,
    0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x00030010, 0x00000004,
    0x00000007, 0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004,
    0x6e69616d, 0x00000000, 0x00030005, 0x00000009, 0x0000006f, 0x00030005,
    0x0000000e, 0x00003043, 0x00050006, 0x0000000e, 0x00000000, 0x61746164,
    0x00000000, 0x00030005, 0x00000010, 0x00003063, 0x00040047, 0x00000009,
    0x0000001e, 0x00000000, 0x00040047, 0x0000000d, 0x00000006, 0x00000010,
    0x00030047, 0x0000000e, 0x00000002, 0x00050048, 0x0000000e, 0x00000000,
    0x00000023, 0x00000000, 0x00040047, 0x00000010, 0x00000021, 0x00000016,
    0x00040047, 0x00000010, 0x00000022, 0x00000000, 0x00020013, 0x00000002,
    0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020,
    0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020, 0x00000008,
    0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009, 0x00000003,
    0x00040015, 0x0000000a, 0x00000020, 0x00000000, 0x00040017, 0x0000000b,
    0x0000000a, 0x00000004, 0x0004002b, 0x0000000a, 0x0000000c, 0x000000a0,
    0x0004001c, 0x0000000d, 0x0000000b, 0x0000000c, 0x0003001e, 0x0000000e,
    0x0000000d, 0x00040020, 0x0000000f, 0x00000002, 0x0000000e, 0x0004003b,
    0x0000000f, 0x00000010, 0x00000002, 0x00040015, 0x00000011, 0x00000020,
    0x00000001, 0x0004002b, 0x00000011, 0x00000012, 0x00000000, 0x0004002b,
    0x00000011, 0x00000013, 0x00000060, 0x0004002b, 0x0000000a, 0x00000014,
    0x00000000, 0x00040020, 0x00000015, 0x00000002, 0x0000000a, 0x00050036,
    0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x00070041, 0x00000015, 0x00000016, 0x00000010, 0x00000012, 0x00000013,
    0x00000014, 0x0004003d, 0x0000000a, 0x00000017, 0x00000016, 0x0006000c,
    0x00000007, 0x00000018, 0x00000001, 0x00000040, 0x00000017, 0x0003003e,
    0x00000009, 0x00000018, 0x000100fd, 0x00010038,
};
static const uint32_t libpack_c0_vert_spv[] = {
    0x07230203, 0x00010300, 0x0008000b, 0x00000022, 0x00000000, 0x00020011,
    0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
    0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0006000f, 0x00000000,
    0x00000004, 0x6e69616d, 0x00000000, 0x0000000d, 0x00030003, 0x00000002,
    0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00060005,
    0x0000000b, 0x505f6c67, 0x65567265, 0x78657472, 0x00000000, 0x00060006,
    0x0000000b, 0x00000000, 0x505f6c67, 0x7469736f, 0x006e6f69, 0x00070006,
    0x0000000b, 0x00000001, 0x505f6c67, 0x746e696f, 0x657a6953, 0x00000000,
    0x00070006, 0x0000000b, 0x00000002, 0x435f6c67, 0x4470696c, 0x61747369,
    0x0065636e, 0x00070006, 0x0000000b, 0x00000003, 0x435f6c67, 0x446c6c75,
    0x61747369, 0x0065636e, 0x00030005, 0x0000000d, 0x00000000, 0x00030005,
    0x00000013, 0x00003043, 0x00050006, 0x00000013, 0x00000000, 0x61746164,
    0x00000000, 0x00030005, 0x00000015, 0x00003063, 0x00030047, 0x0000000b,
    0x00000002, 0x00050048, 0x0000000b, 0x00000000, 0x0000000b, 0x00000000,
    0x00050048, 0x0000000b, 0x00000001, 0x0000000b, 0x00000001, 0x00050048,
    0x0000000b, 0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x0000000b,
    0x00000003, 0x0000000b, 0x00000004, 0x00040047, 0x00000012, 0x00000006,
    0x00000010, 0x00030047, 0x00000013, 0x00000002, 0x00050048, 0x00000013,
    0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000015, 0x00000021,
    0x00000006, 0x00040047, 0x00000015, 0x00000022, 0x00000000, 0x00020013,
    0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006,
    0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040015,
    0x00000008, 0x00000020, 0x00000000, 0x0004002b, 0x00000008, 0x00000009,
    0x00000001, 0x0004001c, 0x0000000a, 0x00000006, 0x00000009, 0x0006001e,
    0x0000000b, 0x00000007, 0x00000006, 0x0000000a, 0x0000000a, 0x00040020,
    0x0000000c, 0x00000003, 0x0000000b, 0x0004003b, 0x0000000c, 0x0000000d,
    0x00000003, 0x00040015, 0x0000000e, 0x00000020, 0x00000001, 0x0004002b,
    0x0000000e, 0x0000000f, 0x00000000, 0x00040017, 0x00000010, 0x00000008,
    0x00000004, 0x0004002b, 0x00000008, 0x00000011, 0x000000a0, 0x0004001c,
    0x00000012, 0x00000010, 0x00000011, 0x0003001e, 0x00000013, 0x00000012,
    0x00040020, 0x00000014, 0x00000002, 0x00000013, 0x0004003b, 0x00000014,
    0x00000015, 0x00000002, 0x0004002b, 0x0000000e, 0x00000016, 0x00000060,
    0x0004002b, 0x00000008, 0x00000017, 0x00000000, 0x00040020, 0x00000018,
    0x00000002, 0x00000008, 0x0004002b, 0x00000006, 0x0000001d, 0x00000000,
    0x0004002b, 0x00000006, 0x0000001e, 0x3f800000, 0x00040020, 0x00000020,
    0x00000003, 0x00000007, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
    0x00000003, 0x000200f8, 0x00000005, 0x00070041, 0x00000018, 0x00000019,
    0x00000015, 0x0000000f, 0x00000016, 0x00000017, 0x0004003d, 0x00000008,
    0x0000001a, 0x00000019, 0x000500c7, 0x00000008, 0x0000001b, 0x0000001a,
    0x00000009, 0x00040070, 0x00000006, 0x0000001c, 0x0000001b, 0x00070050,
    0x00000007, 0x0000001f, 0x0000001c, 0x0000001d, 0x0000001d, 0x0000001e,
    0x00050041, 0x00000020, 0x00000021, 0x0000000d, 0x0000000f, 0x0003003e,
    0x00000021, 0x0000001f, 0x000100fd, 0x00010038,
};
static int has(const uint8_t *j, const char *sub) { return j && strstr((const char *)j, sub) != NULL; }

// 原生几何阶段（DshVk.CompileGeometry 的 _vg<t>.json / _vg<t>.spv，种类 112+t / 120+t）：三角输入（t = 3）。
//   json：gp_c3 → cbuf reg0 arg0、gp_t_tcb_8 → tex reg0 arg1（采样器半边 arg2 不出行）→ 绑定号 = arg×6+3 = 3 / 9。
//   .spv（spirv-as 汇编、spirv-val --target-env vulkan1.1 过）：Geometry 入口、Triangles / OutputTriangleStrip，
//   gp_c3 绑定 3、gp_t_tcb_8 绑定 9（与 json 手算一致）；_viewport 那份多写 BuiltIn ViewportIndex（现编对带几何的程序整支拒）
static const char *GS_JSON =
    "{\"key\":\"6060606060606060_vg3\",\"stage\":\"gs\",\"dm_ctl\":\"6060606060606060\",\"gs_input_topology\":3,\"bindings\":["
    "{\"msl_name\":\"gp_c3\",\"msl_type\":\"constant S2AGsBlock_gp_c3&\",\"arg_id\":0,\"kind\":\"cbuf\",\"reg\":0},"
    "{\"msl_name\":\"gp_t_tcb_8\",\"msl_type\":\"texture2d<float>\",\"arg_id\":1,\"kind\":\"tex\",\"reg\":0},"
    "{\"msl_name\":\"gp_t_tcb_8Smplr\",\"msl_type\":\"sampler\",\"arg_id\":2,\"kind\":\"samp_tex\",\"reg\":0}]}";
// 同一支几何着色器、json 自称点输入（t = 0）却放在三角那一格：记录与自己的图元对不上 → reject
static const char *GS_WRONGTOPO_JSON =
    "{\"key\":\"6060606060606060_vg3\",\"stage\":\"gs\",\"dm_ctl\":\"6060606060606060\",\"gs_input_topology\":0,\"bindings\":["
    "{\"msl_name\":\"gp_c3\",\"kind\":\"cbuf\",\"reg\":0,\"arg_id\":0},"
    "{\"msl_name\":\"gp_t_tcb_8\",\"kind\":\"tex\",\"reg\":0,\"arg_id\":1}]}";
static const uint32_t libpack_geom_spv[] = {
    0x07230203u, 0x00010300u, 0x00070000u, 0x0000001eu, 0x00000000u, 0x00020011u, 0x00000002u, 0x0003000eu,
    0x00000000u, 0x00000001u, 0x0006000fu, 0x00000003u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00000002u,
    0x00030010u, 0x00000001u, 0x00000016u, 0x00040010u, 0x00000001u, 0x00000000u, 0x00000001u, 0x00030010u,
    0x00000001u, 0x0000001du, 0x00040010u, 0x00000001u, 0x0000001au, 0x00000003u, 0x00040005u, 0x00000003u,
    0x635f7067u, 0x00000033u, 0x00050005u, 0x00000004u, 0x745f7067u, 0x6263745fu, 0x0000385fu, 0x00030047u,
    0x00000005u, 0x00000002u, 0x00040047u, 0x00000006u, 0x00000006u, 0x00000010u, 0x00050048u, 0x00000005u,
    0x00000000u, 0x00000023u, 0x00000000u, 0x00040047u, 0x00000003u, 0x00000022u, 0x00000000u, 0x00040047u,
    0x00000003u, 0x00000021u, 0x00000003u, 0x00040047u, 0x00000004u, 0x00000022u, 0x00000000u, 0x00040047u,
    0x00000004u, 0x00000021u, 0x00000009u, 0x00040047u, 0x00000002u, 0x0000000bu, 0x00000000u, 0x00020013u,
    0x00000007u, 0x00030021u, 0x00000008u, 0x00000007u, 0x00030016u, 0x00000009u, 0x00000020u, 0x00040017u,
    0x0000000au, 0x00000009u, 0x00000004u, 0x00040017u, 0x0000000bu, 0x00000009u, 0x00000002u, 0x00040015u,
    0x0000000cu, 0x00000020u, 0x00000000u, 0x0004002bu, 0x0000000cu, 0x0000000du, 0x00000004u, 0x0004001cu,
    0x00000006u, 0x0000000au, 0x0000000du, 0x0003001eu, 0x00000005u, 0x00000006u, 0x00040020u, 0x0000000eu,
    0x00000002u, 0x00000005u, 0x0004003bu, 0x0000000eu, 0x00000003u, 0x00000002u, 0x00090019u, 0x0000000fu,
    0x00000009u, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x0003001bu,
    0x00000010u, 0x0000000fu, 0x00040020u, 0x00000011u, 0x00000000u, 0x00000010u, 0x0004003bu, 0x00000011u,
    0x00000004u, 0x00000000u, 0x00040020u, 0x00000012u, 0x00000003u, 0x0000000au, 0x0004003bu, 0x00000012u,
    0x00000002u, 0x00000003u, 0x00040015u, 0x00000013u, 0x00000020u, 0x00000001u, 0x0004002bu, 0x00000013u,
    0x00000014u, 0x00000000u, 0x00040020u, 0x00000015u, 0x00000002u, 0x0000000au, 0x0004002bu, 0x00000009u,
    0x00000016u, 0x00000000u, 0x0005002cu, 0x0000000bu, 0x00000017u, 0x00000016u, 0x00000016u, 0x00050036u,
    0x00000007u, 0x00000001u, 0x00000000u, 0x00000008u, 0x000200f8u, 0x00000018u, 0x00060041u, 0x00000015u,
    0x00000019u, 0x00000003u, 0x00000014u, 0x00000014u, 0x0004003du, 0x0000000au, 0x0000001au, 0x00000019u,
    0x0004003du, 0x00000010u, 0x0000001bu, 0x00000004u, 0x00070058u, 0x0000000au, 0x0000001cu, 0x0000001bu,
    0x00000017u, 0x00000002u, 0x00000016u, 0x00050081u, 0x0000000au, 0x0000001du, 0x0000001au, 0x0000001cu,
    0x0003003eu, 0x00000002u, 0x0000001du, 0x000100dau, 0x000100dbu, 0x000100fdu, 0x00010038u,
};
static const uint32_t libpack_geom_viewport_spv[] = {
    0x07230203u, 0x00010300u, 0x00070000u, 0x00000020u, 0x00000000u, 0x00020011u, 0x00000002u, 0x00020011u,
    0x00000039u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0007000fu, 0x00000003u, 0x00000001u, 0x6e69616du,
    0x00000000u, 0x00000002u, 0x00000003u, 0x00030010u, 0x00000001u, 0x00000016u, 0x00040010u, 0x00000001u,
    0x00000000u, 0x00000001u, 0x00030010u, 0x00000001u, 0x0000001du, 0x00040010u, 0x00000001u, 0x0000001au,
    0x00000003u, 0x00040005u, 0x00000004u, 0x635f7067u, 0x00000033u, 0x00050005u, 0x00000005u, 0x745f7067u,
    0x6263745fu, 0x0000385fu, 0x00030047u, 0x00000006u, 0x00000002u, 0x00040047u, 0x00000007u, 0x00000006u,
    0x00000010u, 0x00050048u, 0x00000006u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00040047u, 0x00000004u,
    0x00000022u, 0x00000000u, 0x00040047u, 0x00000004u, 0x00000021u, 0x00000003u, 0x00040047u, 0x00000005u,
    0x00000022u, 0x00000000u, 0x00040047u, 0x00000005u, 0x00000021u, 0x00000009u, 0x00040047u, 0x00000002u,
    0x0000000bu, 0x00000000u, 0x00040047u, 0x00000003u, 0x0000000bu, 0x0000000au, 0x00020013u, 0x00000008u,
    0x00030021u, 0x00000009u, 0x00000008u, 0x00030016u, 0x0000000au, 0x00000020u, 0x00040017u, 0x0000000bu,
    0x0000000au, 0x00000004u, 0x00040017u, 0x0000000cu, 0x0000000au, 0x00000002u, 0x00040015u, 0x0000000du,
    0x00000020u, 0x00000000u, 0x0004002bu, 0x0000000du, 0x0000000eu, 0x00000004u, 0x0004001cu, 0x00000007u,
    0x0000000bu, 0x0000000eu, 0x0003001eu, 0x00000006u, 0x00000007u, 0x00040020u, 0x0000000fu, 0x00000002u,
    0x00000006u, 0x0004003bu, 0x0000000fu, 0x00000004u, 0x00000002u, 0x00090019u, 0x00000010u, 0x0000000au,
    0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x0003001bu, 0x00000011u,
    0x00000010u, 0x00040020u, 0x00000012u, 0x00000000u, 0x00000011u, 0x0004003bu, 0x00000012u, 0x00000005u,
    0x00000000u, 0x00040020u, 0x00000013u, 0x00000003u, 0x0000000bu, 0x0004003bu, 0x00000013u, 0x00000002u,
    0x00000003u, 0x00040015u, 0x00000014u, 0x00000020u, 0x00000001u, 0x0004002bu, 0x00000014u, 0x00000015u,
    0x00000000u, 0x00040020u, 0x00000016u, 0x00000003u, 0x00000014u, 0x0004003bu, 0x00000016u, 0x00000003u,
    0x00000003u, 0x00040020u, 0x00000017u, 0x00000002u, 0x0000000bu, 0x0004002bu, 0x0000000au, 0x00000018u,
    0x00000000u, 0x0005002cu, 0x0000000cu, 0x00000019u, 0x00000018u, 0x00000018u, 0x00050036u, 0x00000008u,
    0x00000001u, 0x00000000u, 0x00000009u, 0x000200f8u, 0x0000001au, 0x00060041u, 0x00000017u, 0x0000001bu,
    0x00000004u, 0x00000015u, 0x00000015u, 0x0004003du, 0x0000000bu, 0x0000001cu, 0x0000001bu, 0x0004003du,
    0x00000011u, 0x0000001du, 0x00000005u, 0x00070058u, 0x0000000bu, 0x0000001eu, 0x0000001du, 0x00000019u,
    0x00000002u, 0x00000018u, 0x00050081u, 0x0000000bu, 0x0000001fu, 0x0000001cu, 0x0000001eu, 0x0003003eu,
    0x00000002u, 0x0000001fu, 0x0003003eu, 0x00000003u, 0x00000015u, 0x000100dau, 0x000100dbu, 0x000100fdu,
    0x00010038u,
};

// 本局 effective profile 的 capabilities 片段（现编 DirectProfile 同字段名）：几何开 / 没开
static const char *PROFILE_GS_ON = "{\"schema\":\"x\",\"capabilities\":{\"supportsGeometryShader\":true,\"supportsGeometryShaderPassthrough\":false}}";
static const char *PROFILE_GS_OFF = "{\"schema\":\"x\",\"capabilities\":{\"supportsGeometryShader\":false,\"supportsGeometryShaderPassthrough\":false}}";

// 片元输出映射用例（spirv-as 汇编、spirv-val 过）：FO1 = location 1 vec4 + location 3 vec2 带 Component 1 + FragDepth 内建；
//   FO2 = location 0 的 vec4[2] 数组输出（读不懂）
static const uint32_t FO1_SPV[] = {
    0x07230203u, 0x00010300u, 0x00070000u, 0x0000000eu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu,
    0x00000000u, 0x00000001u, 0x0008000fu, 0x00000004u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00000002u,
    0x00000003u, 0x00000004u, 0x00030010u, 0x00000001u, 0x00000007u, 0x00040047u, 0x00000002u, 0x0000001eu,
    0x00000001u, 0x00040047u, 0x00000003u, 0x0000001eu, 0x00000003u, 0x00040047u, 0x00000003u, 0x0000001fu,
    0x00000001u, 0x00040047u, 0x00000004u, 0x0000000bu, 0x00000016u, 0x00020013u, 0x00000005u, 0x00030021u,
    0x00000006u, 0x00000005u, 0x00030016u, 0x00000007u, 0x00000020u, 0x00040017u, 0x00000008u, 0x00000007u,
    0x00000004u, 0x00040017u, 0x00000009u, 0x00000007u, 0x00000002u, 0x00040020u, 0x0000000au, 0x00000003u,
    0x00000008u, 0x00040020u, 0x0000000bu, 0x00000003u, 0x00000009u, 0x00040020u, 0x0000000cu, 0x00000003u,
    0x00000007u, 0x0004003bu, 0x0000000au, 0x00000002u, 0x00000003u, 0x0004003bu, 0x0000000bu, 0x00000003u,
    0x00000003u, 0x0004003bu, 0x0000000cu, 0x00000004u, 0x00000003u, 0x00050036u, 0x00000005u, 0x00000001u,
    0x00000000u, 0x00000006u, 0x000200f8u, 0x0000000du, 0x000100fdu, 0x00010038u,
};
static const uint32_t FO2_SPV[] = {
    0x07230203u, 0x00010300u, 0x00070000u, 0x00000013u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu,
    0x00000000u, 0x00000001u, 0x0006000fu, 0x00000004u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00000002u,
    0x00030010u, 0x00000001u, 0x00000007u, 0x00040047u, 0x00000002u, 0x0000001eu, 0x00000000u, 0x00040047u,
    0x00000003u, 0x0000001eu, 0x00000001u, 0x00040047u, 0x00000004u, 0x0000001eu, 0x00000003u, 0x00040047u,
    0x00000004u, 0x0000001fu, 0x00000001u, 0x00040047u, 0x00000005u, 0x0000000bu, 0x00000016u, 0x00020013u,
    0x00000006u, 0x00030021u, 0x00000007u, 0x00000006u, 0x00030016u, 0x00000008u, 0x00000020u, 0x00040017u,
    0x00000009u, 0x00000008u, 0x00000004u, 0x00040017u, 0x0000000au, 0x00000008u, 0x00000002u, 0x00040020u,
    0x0000000bu, 0x00000003u, 0x00000009u, 0x00040020u, 0x0000000cu, 0x00000003u, 0x0000000au, 0x00040020u,
    0x0000000du, 0x00000003u, 0x00000008u, 0x0004003bu, 0x0000000bu, 0x00000003u, 0x00000003u, 0x0004003bu,
    0x0000000cu, 0x00000004u, 0x00000003u, 0x0004003bu, 0x0000000du, 0x00000005u, 0x00000003u, 0x00040015u,
    0x0000000eu, 0x00000020u, 0x00000000u, 0x0004002bu, 0x0000000eu, 0x0000000fu, 0x00000002u, 0x0004001cu,
    0x00000010u, 0x00000009u, 0x0000000fu, 0x00040020u, 0x00000011u, 0x00000003u, 0x00000010u, 0x0004003bu,
    0x00000011u, 0x00000002u, 0x00000003u, 0x00050036u, 0x00000006u, 0x00000001u, 0x00000000u, 0x00000007u,
    0x000200f8u, 0x00000012u, 0x000100fdu, 0x00010038u,
};
// 图形 c0 用例：写一份 vs+fs 容器（g_dir）→ 打开 → 合成 vs+fs 程序 → 关。返回 s2a_libpack_program_v1 的 rc。
static int c0_program(const struct s2a_libpack_gfx *gfx, const char *vs_json, const void *vs_spv, size_t vs_n, const char *ps_json, const void *ps_spv, size_t ps_n,
                      uint8_t **j, size_t *jl, char *why, size_t why_size) {
    struct trec r[4] = {
        { .key = 0x0123456789abcdef, .kind = 1,  .len = (uint32_t)strlen(vs_json) },
        { .key = 0x0123456789abcdef, .kind = 52, .len = (uint32_t)vs_n },
        { .key = 0x1032547698badcfe, .kind = 1,  .len = (uint32_t)strlen(ps_json) },
        { .key = 0x1032547698badcfe, .kind = 52, .len = (uint32_t)ps_n },
    };
    const uint8_t *p[4] = { (const uint8_t *)vs_json, vs_spv, (const uint8_t *)ps_json, ps_spv };
    size_t n[4] = { strlen(vs_json), vs_n, strlen(ps_json), ps_n };
    uint8_t keys[6][8] = {{0}};
    const uint8_t kv[8] = { 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef }, kp[8] = { 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe };
    memcpy(keys[0], kv, 8); memcpy(keys[1], kp, 8);
    if (mk_pack(r, 4, p, n, 1)) return -9;
    struct s2a_libpack *lp = NULL;
    if (s2a_libpack_open(&lp, g_dir) != 1 || !lp) return -9;
    *j = NULL; *jl = 0;
    int rc = s2a_libpack_program_v1(lp, keys, 0x3, gfx, 1, "h", "c", j, jl, why, why_size);
    s2a_libpack_close(lp);
    return rc;
}
// 把 c0 片元 SPIR-V 改成「不能证实」的几种：0 = Block 改 BufferBlock（旧式存储缓冲）、1 = Uniform 存储类改 StorageBuffer、2 = 描述符集改 1、
//   3 = 输出变量 o 也带 Binding 22（同一绑定号两个变量，指不出是哪一个）
static void c0_patch_spv(uint32_t *w, size_t nw, int what) {
    for (size_t i = 5; i < nw; ) {
        uint32_t op = w[i] & 0xffff, wc = w[i] >> 16;
        if (what == 0 && op == 71 && wc == 3 && w[i + 2] == 2) w[i + 2] = 3;
        if (what == 1 && op == 32 && w[i + 2] == 2) w[i + 2] = 12;
        if (what == 1 && op == 59 && w[i + 3] == 2) w[i + 3] = 12;
        if (what == 2 && op == 71 && wc == 4 && w[i + 2] == 34) w[i + 3] = 1;
        if (what == 3 && op == 71 && wc == 4 && w[i + 2] == 30) { w[i + 2] = 33; w[i + 3] = 22; }   // OpDecorate %o Location 0 → Binding 22
        i += wc;
    }
}

#include "libpack_fout_cases.h"

// Pin the inode across atomic publication, then shorten that same inode in place.
static void shard_lifetime(void) {
    struct trec rec = {.key = 1, .kind = 1, .len = 3};
    const uint8_t *payload[] = {(const uint8_t *)"old"};
    size_t lengths[] = {3};
    uint8_t key[8] = {0,0,0,0,0,0,0,1};
    char path[400], replacement[400], why[192] = "";
    snprintf(path, sizeof path, "%s/lib.000.pak", g_dir);
    snprintf(replacement, sizeof replacement, "%s/replacement", g_dir);
    struct s2a_libpack *lp = NULL;
    CHECK(mk_pack(&rec, 1, payload, lengths, 1) == 0, "write inode fixture");
    CHECK(s2a_libpack_open(&lp, g_dir) == 1, "open inode fixture");
    int original = open(path, O_RDWR), next = open(replacement, O_CREAT | O_TRUNC | O_WRONLY, 0600);
    CHECK(original >= 0 && next >= 0 && write(next, "new", 3) == 3, "write replacement shard");
    if (next >= 0) close(next);
    CHECK(rename(replacement, path) == 0, "publish replacement");
    uint8_t *bytes = NULL;
    size_t len = 0;
    CHECK(s2a_libpack_get(lp, key, 1, &bytes, &len, why, sizeof why) == S2A_LIBPACK_HIT &&
          len == 3 && !memcmp(bytes, "old", 3), "open pack sees original inode after rename");
    free(bytes);
    CHECK(original >= 0 && ftruncate(original, 1) == 0, "truncate opened shard in place");
    CHECK(s2a_libpack_get(lp, key, 1, &bytes, &len, why, sizeof why) == S2A_LIBPACK_REJECT &&
          bytes == NULL && len == 0 && strstr(why, "shard"), "shortened open shard rejects with empty outputs");
    free(bytes);
    CHECK(original >= 0 && ftruncate(original, 0) == 0, "truncate whole mapped page");
    if (original >= 0) close(original);
    CHECK(s2a_libpack_get(lp, key, 1, &bytes, &len, why, sizeof why) == S2A_LIBPACK_REJECT &&
          !bytes && !len, "empty open shard rejects before touching its mapped page");
    free(bytes);
    s2a_libpack_close(lp);
    lp = NULL;
    CHECK(s2a_libpack_open(&lp, g_dir) == 1, "reopen published replacement");
    CHECK(s2a_libpack_get(lp, key, 1, &bytes, &len, why, sizeof why) == S2A_LIBPACK_HIT &&
          len == 3 && !memcmp(bytes, "new", 3), "reopened library sees new inode");
    free(bytes);
    s2a_libpack_close(lp);
}

// 合成片元程序。两条链分别用 UMin 限制索引，再把独立采样器与深度无关的 2D 图像组合。
// 故意让旧数组长同时做 UMin 左操作数，原地覆盖常量会改掉与数组长度无关的使用点。
static const uint32_t pool_fs[] = {
    0x7230203, 0x10300, 0x70000, 0x26, 0x0,
    0x20011u, 1,
    0x6000bu, 1, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0,
    0x3000eu, 0, 1,
    0x5000fu, 4, 2, 0x6e69616du, 0,
    0x30010u, 2, 7,
    0x70005u, 3, 0x745f7066u, 0x635f6432u, 0x345f3062u, 0x30303030u, 0x303030u,
    0x70005u, 4, 0x735f7066u, 0x3062635fu, 0x3030345fu, 0x30303030u, 48,
    0x40047u, 3, 34, 0,
    0x40047u, 3, 33, 16,
    0x40047u, 4, 34, 0,
    0x40047u, 4, 33, 22,
    0x20013u, 5,
    0x30021u, 6, 5,
    0x40015u, 7, 32, 0,
    0x40015u, 8, 32, 1,
    0x30016u, 9, 32,
    0x40017u, 10, 9, 2,
    0x40017u, 11, 9, 4,
    0x4002bu, 9, 12, 0,
    0x5002cu, 10, 13, 12, 12,
    0x4002bu, 7, 14, 0x100000u,
    0x4002bu, 7, 15, 0xfffffu,
    0x4002bu, 7, 16, 4096,
    0x4002bu, 7, 17, 4095,
    0x90019u, 18, 9, 1, 0, 0, 0, 1, 0,
    0x3001bu, 19, 18,
    0x2001au, 20,
    0x4001cu, 21, 18, 14,
    0x4001cu, 22, 20, 16,
    0x40020u, 23, 0, 18,
    0x40020u, 24, 0, 20,
    0x40020u, 25, 0, 21,
    0x40020u, 26, 0, 22,
    0x4003bu, 25, 3, 0,
    0x4003bu, 26, 4, 0,
    0x50036u, 5, 2, 0, 6,
    0x200f8u, 27,
    0x7000cu, 7, 28, 1, 38, 14, 15,
    0x4007cu, 8, 29, 28,
    0x50041u, 23, 30, 3, 29,
    0x4003du, 18, 31, 30,
    0x7000cu, 7, 32, 1, 38, 16, 17,
    0x4007cu, 8, 33, 32,
    0x50041u, 24, 34, 4, 33,
    0x4003du, 20, 35, 34,
    0x50056u, 19, 36, 31, 35,
    0x50057u, 11, 37, 36, 13,
    0x100fdu,
    0x10038u,
};

// libpack-pool-cube.frag（glslangValidator -V --target-env vulkan1.1）：立方体贴图整池 + 采样器整池，
// 与翻译器的取样链同形（UMin → Bitcast → AccessChain）；FE 真机库件的 fp_tcube_cb0_40000000。
static const uint32_t libpack_pool_cube_frag_spv[] = {
    0x07230203u, 0x00010300u, 0x0008000bu, 0x0000002fu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0007000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x00000011u, 0x00030010u,
    0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du,
    0x00000000u, 0x00030005u, 0x00000009u, 0x0000006fu, 0x00080005u, 0x0000000fu, 0x745f7066u, 0x65627563u,
    0x3062635fu, 0x3030345fu, 0x30303030u, 0x00000030u, 0x00030005u, 0x00000011u, 0x00000068u, 0x00070005u,
    0x0000001fu, 0x735f7066u, 0x3062635fu, 0x3030345fu, 0x30303030u, 0x00000030u, 0x00040047u, 0x00000009u,
    0x0000001eu, 0x00000000u, 0x00040047u, 0x0000000fu, 0x00000021u, 0x00000010u, 0x00040047u, 0x0000000fu,
    0x00000022u, 0x00000000u, 0x00030047u, 0x00000011u, 0x0000000eu, 0x00040047u, 0x00000011u, 0x0000001eu,
    0x00000000u, 0x00040047u, 0x0000001fu, 0x00000021u, 0x00000016u, 0x00040047u, 0x0000001fu, 0x00000022u,
    0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u,
    0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u, 0x00000003u,
    0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u, 0x00090019u, 0x0000000au, 0x00000006u,
    0x00000003u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x00040015u, 0x0000000bu,
    0x00000020u, 0x00000000u, 0x0004002bu, 0x0000000bu, 0x0000000cu, 0x00100000u, 0x0004001cu, 0x0000000du,
    0x0000000au, 0x0000000cu, 0x00040020u, 0x0000000eu, 0x00000000u, 0x0000000du, 0x0004003bu, 0x0000000eu,
    0x0000000fu, 0x00000000u, 0x00040020u, 0x00000010u, 0x00000001u, 0x0000000bu, 0x0004003bu, 0x00000010u,
    0x00000011u, 0x00000001u, 0x0004002bu, 0x0000000bu, 0x00000013u, 0x000fffffu, 0x00040015u, 0x00000016u,
    0x00000020u, 0x00000001u, 0x00040020u, 0x00000018u, 0x00000000u, 0x0000000au, 0x0002001au, 0x0000001bu,
    0x0004002bu, 0x0000000bu, 0x0000001cu, 0x00001000u, 0x0004001cu, 0x0000001du, 0x0000001bu, 0x0000001cu,
    0x00040020u, 0x0000001eu, 0x00000000u, 0x0000001du, 0x0004003bu, 0x0000001eu, 0x0000001fu, 0x00000000u,
    0x0004002bu, 0x00000016u, 0x00000021u, 0x00000014u, 0x0004002bu, 0x0000000bu, 0x00000023u, 0x00000fffu,
    0x00040020u, 0x00000026u, 0x00000000u, 0x0000001bu, 0x0003001bu, 0x00000029u, 0x0000000au, 0x00040017u,
    0x0000002bu, 0x00000006u, 0x00000003u, 0x0004002bu, 0x00000006u, 0x0000002cu, 0x3f000000u, 0x0006002cu,
    0x0000002bu, 0x0000002du, 0x0000002cu, 0x0000002cu, 0x0000002cu, 0x00050036u, 0x00000002u, 0x00000004u,
    0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003du, 0x0000000bu, 0x00000012u, 0x00000011u,
    0x000500c7u, 0x0000000bu, 0x00000014u, 0x00000012u, 0x00000013u, 0x0007000cu, 0x0000000bu, 0x00000015u,
    0x00000001u, 0x00000026u, 0x00000014u, 0x00000013u, 0x0004007cu, 0x00000016u, 0x00000017u, 0x00000015u,
    0x00050041u, 0x00000018u, 0x00000019u, 0x0000000fu, 0x00000017u, 0x0004003du, 0x0000000au, 0x0000001au,
    0x00000019u, 0x0004003du, 0x0000000bu, 0x00000020u, 0x00000011u, 0x000500c2u, 0x0000000bu, 0x00000022u,
    0x00000020u, 0x00000021u, 0x0007000cu, 0x0000000bu, 0x00000024u, 0x00000001u, 0x00000026u, 0x00000022u,
    0x00000023u, 0x0004007cu, 0x00000016u, 0x00000025u, 0x00000024u, 0x00050041u, 0x00000026u, 0x00000027u,
    0x0000001fu, 0x00000025u, 0x0004003du, 0x0000001bu, 0x00000028u, 0x00000027u, 0x00050056u, 0x00000029u,
    0x0000002au, 0x0000001au, 0x00000028u, 0x00050057u, 0x00000007u, 0x0000002eu, 0x0000002au, 0x0000002du,
    0x0003003eu, 0x00000009u, 0x0000002eu, 0x000100fdu, 0x00010038u,
};

// 整池类型泛化：非 2D 整池（立方体 FE 真机库件 fp_tcube_cb0_40000000）也要特化成固定池长；
//   名字与 SPIR-V 的 Dim / 阴影 / 数组 / 多采样 / 数值类互相对不上时具名拒。
static void test_cube_pool_arrays(void) {
    const char *json =
        "{\"key\":\"1032547698badcfe_b\",\"stage\":\"ps\",\"dm_ctl\":\"1032547698badcfe\",\"bindings\":["
        "{\"msl_name\":\"fp_tcube_cb0_40000000\",\"kind\":\"tex\",\"reg\":null,\"arg_id\":2},"
        "{\"msl_name\":\"fp_s_cb0_40000000\",\"kind\":\"?\",\"arg_id\":3}]}";
    const char *profile = "{\"capabilities\":{\"supportsShaderNonUniformIndexing\":true}}";
    struct s2a_libpack_gfx gfx = { .profile_json = profile, .profile_bytes = strlen(profile),
                                   .texture_array_length = 37, .sampler_array_length = 9 };
    {
        uint32_t fs[sizeof libpack_pool_cube_frag_spv / 4];
        memcpy(fs, libpack_pool_cube_frag_spv, sizeof fs);
        uint8_t *j = NULL; size_t n = 0; char why[192] = "";
        int rc = c0_program(&gfx, VS_JSON, libpack_vert_spv, sizeof libpack_vert_spv, json, fs, sizeof fs, &j, &n, why, sizeof why);
        if (rc) printf("cube pool array: %s\n", why);
        CHECK(rc == S2A_LIBPACK_HIT && j && has(j, "\"binding\":16,\"count\":37,\"pool\":\"texture\"") &&
              has(j, "\"binding\":22,\"count\":9,\"pool\":\"sampler\""),
              "立方体贴图整池 + 采样器整池按实际池长出库");
        if (j) {
            struct fd_program out = {0}; memset(&out, 0, sizeof out);
            if (!nvn_vk_program_parse_graphics(j, n, &out, why, sizeof why)) {
                int tex = 0, samp = 0;
                for (int k = 0; k < out.binding_count; k++) {
                    struct fd_binding *b = &out.bindings[k];
                    tex += b->pool == 1 && b->binding == 16 && b->count == 37;
                    samp += b->pool == 2 && b->binding == 22 && b->count == 9;
                }
                CHECK(tex == 1 && samp == 1, "立方体池与采样器池进入共用解析器（池长 37 / 9）");
                const struct fd_image_declaration *d = nvn_vk_image_declaration(&out.stage[1], 0, 16);
                CHECK(d && d->known && d->dim == 3 /* SpvDimCube */ && d->arrayed == 0 && d->ms == 0 && !d->cls,
                      "解析器读出立方体浮点贴图声明（dtt → CUBEMAP）");
            } else CHECK(0, "立方体整池程序解析成功");
            nvn_vk_program_free(&out);
        }
        free(j);
    }
    {   // 常量下标池访问（翻译器常量折叠后的 fp_t2d[0] / fp_tcube[0]）：只特化数组长，不走 UMin 链。
        //   同一份立方体夹具里把两条 OpAccessChain 的下标都改成常量 0（原 UMin 指令留着不用）。
        uint32_t fs[sizeof libpack_pool_cube_frag_spv / 4];
        memcpy(fs, libpack_pool_cube_frag_spv, sizeof fs);
        uint32_t const_id = 0; int chains = 0;
        for (size_t i = 5; i < sizeof fs / 4; i += fs[i] >> 16) {
            uint32_t op = fs[i] & 65535, c = fs[i] >> 16;
            if (op == SpvOpConstant && c == 4 && fs[i + 1] == 22 && fs[i + 3] == 20) {
                fs[i + 3] = 0; const_id = fs[i + 2];
            }
        }
        CHECK(const_id != 0, "fixture carries the int constant used for constant-index rewriting");
        for (size_t i = 5; i < sizeof fs / 4; i += fs[i] >> 16) {
            if ((fs[i] & 65535) == SpvOpAccessChain && (fs[i] >> 16) == 5 &&
                (fs[i + 3] == 15 || fs[i + 3] == 31)) { fs[i + 4] = const_id; chains++; }
        }
        CHECK(chains == 2, "both pool access chains were rewritten to constant 0");
        uint8_t *j = NULL; size_t n = 0; char why[192] = "";
        int rc = c0_program(&gfx, VS_JSON, libpack_vert_spv, sizeof libpack_vert_spv, json, fs, sizeof fs, &j, &n, why, sizeof why);
        if (rc) printf("constant-index pool array: %s\n", why);
        CHECK(rc == S2A_LIBPACK_HIT && j && has(j, "\"binding\":16,\"count\":37,\"pool\":\"texture\"") &&
              has(j, "\"binding\":22,\"count\":9,\"pool\":\"sampler\""),
              "常量下标池访问也按池长特化（立方体整池 + 采样器整池）");
        free(j);
    }
    {   // 负控：常量下标超出本次特化池长（37）→ 拒，不生成越界访问
        uint32_t fs[sizeof libpack_pool_cube_frag_spv / 4];
        memcpy(fs, libpack_pool_cube_frag_spv, sizeof fs);
        uint32_t const_id = 0;
        for (size_t i = 5; i < sizeof fs / 4; i += fs[i] >> 16)
            if ((fs[i] & 65535) == SpvOpConstant && (fs[i] >> 16) == 4 && fs[i + 1] == 22 && fs[i + 3] == 20) {
                fs[i + 3] = 50; const_id = fs[i + 2];
            }
        for (size_t i = 5; const_id && i < sizeof fs / 4; i += fs[i] >> 16)
            if ((fs[i] & 65535) == SpvOpAccessChain && (fs[i] >> 16) == 5 && (fs[i + 3] == 15 || fs[i + 3] == 31))
                fs[i + 4] = const_id;
        uint8_t *j = NULL; size_t n = 0; char why[192] = "";
        int rc = c0_program(&gfx, VS_JSON, libpack_vert_spv, sizeof libpack_vert_spv, json, fs, sizeof fs, &j, &n, why, sizeof why);
        CHECK(rc == S2A_LIBPACK_REJECT && !j, "常量下标超出池长 → 拒");
        free(j);
    }
    {   // 负控：名字说 3D、SPIR-V 是 Cube → 拒（防名字与声明错配后按错目标建池）
        const char *bad =
            "{\"key\":\"1032547698badcfe_b\",\"stage\":\"ps\",\"dm_ctl\":\"1032547698badcfe\",\"bindings\":["
            "{\"msl_name\":\"fp_t3d_cb0_40000000\",\"kind\":\"tex\",\"reg\":null,\"arg_id\":2},"
            "{\"msl_name\":\"fp_s_cb0_40000000\",\"kind\":\"?\",\"arg_id\":3}]}";
        uint32_t fs[sizeof libpack_pool_cube_frag_spv / 4];
        memcpy(fs, libpack_pool_cube_frag_spv, sizeof fs);
        uint8_t *j = NULL; size_t n = 0; char why[192] = "";
        int rc = c0_program(&gfx, VS_JSON, libpack_vert_spv, sizeof libpack_vert_spv, bad, fs, sizeof fs, &j, &n, why, sizeof why);
        CHECK(rc == S2A_LIBPACK_REJECT && !j, "名字与 SPIR-V 的贴图维度不符 → 拒");
        free(j);
    }
}

static void test_pool_arrays(void) {
    const char *json =
        "{\"key\":\"1032547698badcfe_b\",\"stage\":\"ps\",\"dm_ctl\":\"1032547698badcfe\",\"bindings\":["
        "{\"msl_name\":\"fp_t2d_cb0_40000000\",\"kind\":\"tex\",\"reg\":null,\"arg_id\":2},"
        "{\"msl_name\":\"fp_s_cb0_40000000\",\"kind\":\"?\",\"arg_id\":3},"
        "{\"msl_name\":\"fp_s2a_pmark\",\"kind\":\"pmark\",\"arg_id\":5}]}";   // 整池贴图已读标记（Dsh.cs Reflect pmark）
    const char *profile = "{\"capabilities\":{\"supportsShaderNonUniformIndexing\":true}}";
    int pool_used = 0;
    struct s2a_libpack_gfx gfx = { .profile_json = profile, .profile_bytes = strlen(profile), .uses_pool_arrays = &pool_used };
    for (int mode = 0; mode < 8; mode++) {
        uint32_t fs[sizeof pool_fs / 4]; memcpy(fs, pool_fs, sizeof fs);
        gfx.texture_array_length = mode == 1 ? 0 : mode == 2 ? 65535 : 37;
        gfx.sampler_array_length = mode == 6 ? 4097 : 9;
        gfx.profile_bytes = mode == 3 ? 0 : strlen(profile);
        for (size_t i = 5; i < sizeof fs / 4; i += fs[i] >> 16) {
            if (mode == 7 && (fs[i] & 65535) == SpvOpConstant && fs[i+3] == 1048575) fs[i+3]--;
            if (mode == 4 && (fs[i] & 65535) == SpvOpExtInst) fs[i+4] = 41; // UMax 不能当 UMin
            if (mode == 5 && (fs[i] & 65535) == SpvOpDecorate && fs[i+2] == SpvDecorationBinding && fs[i+3] == 22)
                fs[i+3] = 28;
        }
        uint8_t *j = NULL; size_t n = 0; char why[192] = "";
        int rc = c0_program(&gfx, VS_JSON, libpack_vert_spv, sizeof libpack_vert_spv, json, fs, sizeof fs, &j, &n, why, sizeof why);
        if (mode) {
            CHECK(rc == S2A_LIBPACK_REJECT && !j, "池长、能力、上下限或绑定无法证明时拒绝整池版");
        } else {
            if (rc) printf("pool array: %s\n", why);
            CHECK(rc == S2A_LIBPACK_HIT && j && pool_used, "图形库直接采用成对的整池数组");
            struct fd_program out = {0};
            if (j) {
                CHECK(!nvn_vk_program_parse_graphics(j, n, &out, why, sizeof why), "整池数组进入共用解析器");
                int tex = 0, samp = 0;
                for (int k = 0; k < out.binding_count; k++) {
                    struct fd_binding *b = &out.bindings[k];
                    tex += b->pool == 1 && b->binding == 16 && b->count == 37;
                    samp += b->pool == 2 && b->binding == 22 && b->count == 9;
                }
                CHECK(tex == 1 && samp == 1, "整池数组按实际池长建两种描述符");
                int pmark = 0;   // 已读标记：kind 5（nvk_shader.c → NVN_RB_PMARK）、片元、单个描述符、绑定号 = arg_id 5 × 6 + 阶段号 4 = 34
                for (int k = 0; k < out.binding_count; k++)
                    pmark += out.bindings[k].kind == 5 && out.bindings[k].binding == 34 && out.bindings[k].count == 1 && !strcmp(out.bindings[k].stage, "fs");
                CHECK(pmark == 1, "出库片元的 pmark 成员转成一条 poolMark（kind 5、fs、绑定 34、count 1）");
                const uint32_t *p = (const uint32_t *)out.stage[1].spirv;
                uint32_t val[64] = {0}; int arrays = 0, clamps = 0, marks = 0;
                for (size_t i = 5; i < out.stage[1].spirv_bytes/4; i += p[i] >> 16) {
                    unsigned op = p[i] & 65535;
                    if (op == SpvOpConstant && p[i+2] < 64) val[p[i+2]] = p[i+3];
                    if (op == SpvOpTypeArray && p[i+3] < 64) arrays += val[p[i+3]] == (arrays ? 9u : 37u);
                    if (op == SpvOpExtInst && p[i+5] < 64 && p[i+6] < 64)
                        clamps += val[p[i+5]] == (clamps ? 4096u : 1048576u) && val[p[i+6]] == (clamps ? 8u : 36u);
                    if (op == SpvOpDecorate && p[i+2] == SpvDecorationNonUniform) marks++;
                }
                CHECK(arrays == 2 && clamps == 2 && marks == 5, "数组长、UMin 独立特化，指针、加载和组合值都标记 NonUniform");
                nvn_vk_program_free(&out);
            }
        }
        free(j);
    }
}

// 一段里两种贴图整池（2D + 2D 数组）+ 采样器整池：翻译器按贴图类型各出一个整池数组，宿主按声明类型各建池表。
//   mode 0 出库：两条贴图池绑定 + 一条采样器池绑定，三个数组长各自特化，4 次取 + 2 次组合 = 10 个 NonUniform；
//   mode 1 反射里同种贴图池出现两次 → 拒；mode 2 .spv 里 2D 数组那池的图像类型改成非数组（与名字不符）→ 拒
static void test_multi_pool_arrays(void) {
    const char *profile = "{\"capabilities\":{\"supportsShaderNonUniformIndexing\":true}}";
    int pool_used = 0;
    struct s2a_libpack_gfx gfx = { .profile_json = profile, .profile_bytes = strlen(profile), .uses_pool_arrays = &pool_used,
                                   .texture_array_length = 37, .sampler_array_length = 9 };
    for (int mode = 0; mode < 3; mode++) {
        char json[640];
        snprintf(json, sizeof json,
                 "{\"key\":\"1032547698badcfe_b\",\"stage\":\"ps\",\"dm_ctl\":\"1032547698badcfe\",\"bindings\":["
                 "{\"msl_name\":\"fp_t2d_cb0_40000000\",\"kind\":\"tex\",\"reg\":null,\"arg_id\":2},"
                 "{\"msl_name\":\"fp_s_cb0_40000000\",\"kind\":\"?\",\"arg_id\":3},"
                 "{\"msl_name\":\"%s\",\"kind\":\"tex\",\"reg\":null,\"arg_id\":4}]}",
                 mode == 1 ? "fp_t2d_cb0_40000000" : "fp_t2da_cb0_40000000");
        uint32_t fs[sizeof libpack_pool2_frag_spv / 4]; memcpy(fs, libpack_pool2_frag_spv, sizeof fs);
        for (size_t i = 5; mode == 2 && i < sizeof fs / 4; i += fs[i] >> 16)
            if ((fs[i] & 65535) == SpvOpTypeImage && fs[i+5]) fs[i+5] = 0;
        uint8_t *j = NULL; size_t n = 0; char why[192] = "";
        pool_used = 0;
        int rc = c0_program(&gfx, VS_JSON, libpack_vert_spv, sizeof libpack_vert_spv, json, fs, sizeof fs, &j, &n, why, sizeof why);
        if (mode) {
            CHECK(rc == S2A_LIBPACK_REJECT && !j, mode == 1 ? "同种贴图整池在反射里出现两次 → 拒" : "贴图整池的图像类型与名字不符 → 拒");
        } else {
            if (rc) printf("multi pool array: %s\n", why);
            CHECK(rc == S2A_LIBPACK_HIT && j && pool_used, "2D + 2D 数组两种贴图整池与采样器整池同段出库");
            struct fd_program out = {0};
            if (j && !nvn_vk_program_parse_graphics(j, n, &out, why, sizeof why)) {
                int t16 = 0, t28 = 0, samp = 0;
                for (int k = 0; k < out.binding_count; k++) {
                    struct fd_binding *b = &out.bindings[k];
                    t16 += b->pool == 1 && b->binding == 16 && b->count == 37;
                    t28 += b->pool == 1 && b->binding == 28 && b->count == 37;
                    samp += b->pool == 2 && b->binding == 22 && b->count == 9;
                }
                CHECK(t16 == 1 && t28 == 1 && samp == 1, "两条贴图池绑定（16 / 28，池长 37）+ 一条采样器池绑定（22，池长 9）");
                const uint32_t *p = (const uint32_t *)out.stage[1].spirv;
                size_t pn = out.stage[1].spirv_bytes / 4;
                int arrays37 = 0, arrays9 = 0, marks = 0, big = 0;
                for (size_t i = 5; i < pn; i += p[i] >> 16) {
                    unsigned op = p[i] & 65535;
                    if (op == SpvOpTypeArray)
                        for (size_t q = 5; q < pn; q += p[q] >> 16)
                            if ((p[q] & 65535) == SpvOpConstant && p[q+2] == p[i+3]) {
                                arrays37 += p[q+3] == 37; arrays9 += p[q+3] == 9; big += p[q+3] >= 4096;
                            }
                    if (op == SpvOpDecorate && p[i+2] == SpvDecorationNonUniform) marks++;
                }
                CHECK(arrays37 == 2 && arrays9 == 1 && !big && marks == 10, "三个整池数组长各自特化（37 / 37 / 9），4 次取 + 2 次组合标 NonUniform");
                nvn_vk_program_free(&out);
            } else {
                CHECK(0, "多整池程序进入共用解析器");
            }
        }
        free(j);
    }
}


#include "libpack_pool_comp_spv.h"

// 计算阶段整池数组：lp_pool_half 原先只认图形阶段，计算取库也把池长传 0，预编计算程序凡带整池数组整份拒收起。
static void test_compute_pool_arrays(const char *tmpl) {
    char saved_dir[sizeof g_dir]; memcpy(saved_dir, g_dir, sizeof g_dir);
    const char *json =
        "{\"key\":\"a1a2a3a4a5a6a7a8_b\",\"stage\":\"cs\",\"dm_ctl\":\"a1a2a3a4a5a6a7a8\",\"bindings\":["
        "{\"msl_name\":\"cp_s0\",\"kind\":\"sbuf\",\"index\":0,\"reg\":0,\"rw\":true,\"arg_id\":0},"
        "{\"msl_name\":\"cp_t2d_cb0_40000000\",\"kind\":\"tex\",\"arg_id\":1},"
        "{\"msl_name\":\"cp_s_cb0_40000000\",\"kind\":\"?\",\"arg_id\":2}]}";
    const uint8_t key[8] = { 0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8 };
    snprintf(g_dir, sizeof g_dir, "%s/cpool", tmpl);
    CHECK(mkdir(g_dir, 0700) == 0, "create compute pool pack directory");
    size_t sizes[2] = { strlen(json), sizeof libpack_pool_comp_spv };
    const uint8_t *payloads[2] = { (const uint8_t *)json, (const uint8_t *)libpack_pool_comp_spv };
    struct trec records[2] = {
        { .key = 0xa1a2a3a4a5a6a7a8, .kind = 1, .len = (uint32_t)sizes[0] },
        { .key = 0xa1a2a3a4a5a6a7a8, .kind = 52, .len = (uint32_t)sizes[1] },
    };
    CHECK(mk_pack(records, 2, payloads, sizes, 1) == 0, "compute pool pack written");
    struct s2a_libpack *pl = NULL;
    CHECK(s2a_libpack_open(&pl, g_dir) == 1 && pl, "open compute pool pack");
    const char *profile = "{\"capabilities\":{\"supportsShaderNonUniformIndexing\":true}}";
    struct s2a_libpack_gfx gfx = { .profile_json = profile, .profile_bytes = strlen(profile),
                                   .texture_array_length = 37, .sampler_array_length = 9 };
    uint8_t *j = NULL; size_t jl = 0; char why[192] = ""; int reason = -1;
    int rc = pl ? s2a_libpack_compute_v1(pl, key, 1, "h", "c", 32768, &gfx, &j, &jl, why, sizeof why, &reason) : -1;
    if (rc) printf("compute pool array: rc=%d %s\n", rc, why);
    CHECK(rc == 0 && j && has(j, "\"binding\":11,\"count\":37,\"pool\":\"texture\"")
          && has(j, "\"binding\":17,\"count\":9,\"pool\":\"sampler\"") && reason == S2A_LIBPACK_WHY_NONE,
          "计算整池数组按实际池长合成 v2 程序");
    if (j && rc == 0) {
        static struct nvn_vk_compute_program cp; char pw[192] = "";
        int prc = nvn_vk_program_parse_compute(j, jl, &cp, pw, sizeof pw);
        if (prc) printf("compute pool parse: %s\n", pw);
        CHECK(prc == 0, "计算整池数组过 nvn_vk_program_parse_compute");
        if (!prc) {
            int spawned = 0, tplay = 0, samp = 0;
            for (int i = 0; i < cp.binding_count; i++) {
                const struct fd_binding *b = &cp.bindings[i];
                spawned += b->binding == 5 && b->kind == 1;
                tplay += b->binding == 11 && b->kind == 2 && b->pool == 1 && b->count == 37 && b->stage_idx == 5;
                samp += b->binding == 17 && b->kind == 2 && b->pool == 2 && b->count == 9 && b->stage_idx == 5;
            }
            CHECK(spawned == 1 && tplay == 1 && samp == 1, "存储缓冲 + 贴图池 37 + 采样器池 9（阶段 cs）");
        }
        nvn_vk_program_free_compute(&cp);
    }
    free(j); j = NULL;
    // 负控：计算池长为 0（取库调用方没接到池容量）→ 拒，不按空池假装命中
    struct s2a_libpack_gfx nopool = gfx;
    nopool.texture_array_length = 0;
    rc = pl ? s2a_libpack_compute_v1(pl, key, 1, "h", "c", 32768, &nopool, &j, &jl, why, sizeof why, &reason) : -1;
    CHECK(rc == S2A_LIBPACK_REJECT && !j && strstr(why, "invalid pool length"),
          "计算池长未知（0）→ REJECT");
    free(j); s2a_libpack_close(pl);
    char path[400]; snprintf(path, sizeof path, "%s/lib.idx", g_dir); unlink(path);
    snprintf(path, sizeof path, "%s/lib.000.pak", g_dir); unlink(path); rmdir(g_dir);
    memcpy(g_dir, saved_dir, sizeof g_dir);
}

#include "libpack_mesh_fixture.h"
#include "nvn/nvn_vk_cs_exit_barrier.h"

static void mesh_modules(const struct s2a_libpack_mesh *mesh) {
    char why[192] = "";
    CHECK(mesh->ms.nv == 4 && mesh->ms.vertex[3].component == 3 && mesh->ms.slice_words == 140 &&
          mesh->ts.slice_words == 16, "mesh metadata and padded slices");
    for (int task = 0; task <= 1; task++) {
        const struct s2a_mesh_module *m = task ? &mesh->task : &mesh->mesh;
        enum nvk_storage_table table = task ? NVK_TABLE_TS : NVK_TABLE_MS;
        static struct nvn_vk_compute_program cp;
        int rc = nvn_vk_program_parse_compute_table(m->json, m->len, table, &cp, why, sizeof why);
        CHECK(!rc, why);
        if (!rc) {
            CHECK(cp.binding_count == 1 && cp.storage[0].cb_offset == (task ? 0x690 : 0x790),
                  "guest SSBO slot 2 uses TS/MS table, excludes dm_xo");
            const uint32_t *w = (const uint32_t *)cp.stage.spirv;
            int returns = 0, barriers = 0;
            for (size_t i = 5; i < cp.stage.spirv_bytes / 4; i += w[i] >> 16) {
                returns += (w[i] & 65535) == SpvOpReturn;
                barriers += (w[i] & 65535) == SpvOpControlBarrier;
            }
            CHECK(returns == 2 && barriers >= 2, "repair raw return before adding the uniform group exit");
            nvn_vk_program_free_compute(&cp);
        }
        CHECK(nvn_vk_program_parse_compute(m->json, m->len, &cp, why, sizeof why) != 0,
              "ordinary CS still rejects mesh table offsets");
        nvn_vk_program_free_compute(&cp);
    }
    static struct fd_program g;
    int rc = nvn_vk_program_parse_graphics(mesh->graphics.json, mesh->graphics.len, &g, why, sizeof why);
    CHECK(!rc, why);
    if (!rc) {
        uint64_t missing = 0;
        CHECK(g.stage[0].present && g.stage[1].spirv_bytes == sizeof mesh_raw_frag &&
              !memcmp(g.stage[1].spirv, mesh_raw_frag, sizeof mesh_raw_frag) &&
              nvn_vk_spirv_link_ok(g.stage[0].spirv, g.stage[0].spirv_bytes,
                                   g.stage[1].spirv, g.stage[1].spirv_bytes, &missing) == 1 && !missing,
              "pull VS links with unmodified FS");
        nvn_vk_program_free(&g);
    }
}

static void mesh_libpack(void) {
    uint32_t task[sizeof mesh_raw_comp / 4], nw, nret;
    const char *reason;
    mesh_fixture_compute(task, 12);
    uint32_t *fixed = nvn_vk_cs_exit_barrier(task, sizeof task / 4, &nw, &nret, &reason);
    CHECK(nvn_vk_cs_exit_barrier_audit(task, sizeof task / 4) == 1 && fixed && nret == 1 &&
          !nvn_vk_cs_exit_barrier_audit(fixed, nw), "fixture needs and admits raw exit repair");
    free(fixed);
    uint8_t tk[8] = {1}, mk[8] = {2}, fk[8] = {3}, tc[0x69] = {0}, mc[0x69] = {0};
    mesh_fixture_control(tc, 1, 0); mesh_fixture_control(mc, 0, 1);
    struct s2a_mesh_source ts = {tk, tc, sizeof tc, NULL, 0}, ms = {mk, mc, sizeof mc, NULL, 0};
    const struct { const char *from, *to, *reason; } cases[] = {
        {NULL, NULL, NULL}, {"\"stage\":\"ms\"", "\"stage\":\"ts\"", "stage is"},
        {"\"mesh\"", "\"gone\"", "mesh_missing"}, {"\"kind\":\"ms\"", "\"kind\":\"ts\"", "mesh_fields"},
        {"\"own_shared\":false", "\"own_shared\":true ", "mesh_own_shared"},
        {"\"max_v\":3", "\"max_v\":0", "mesh_layout"}, {"\"max_p\":1", "\"max_p\":0", "mesh_layout"},
        {"[null,3]", "[   0,3]", "mesh_position"}, {"[0,16,32,544]", "[0,16,36,544]", "mesh_layout"},
        {"[0,16,32,544]", "[0,16,32,416]", "mesh_layout"}, {"[null,3]", "[null,2]", "mesh_layout"},
        {"\"threads\":32", "\"threads\":-1", "mesh_integer"},
    };
    const size_t cross_barrier = sizeof cases / sizeof *cases, payload = cross_barrier + 1, v2 = payload + 1;
    for (size_t i = 0; i <= v2; i++) {
        char tj[512], mj[512], fj[512], why[192] = "";
        mesh_fixture_json(tj, 1ull << 56, 3, 1);
        mesh_fixture_json(mj, 2ull << 56, 4, 1);
        mesh_fixture_json(fj, 3ull << 56, 1, 1);
        mesh_fixture_compute(task, 12);
        tc[0x5a] = 16;
        if (i == cross_barrier) {
            // 使 barrier 后的写依赖提前返回后的 SSA 值。修补器不能跨段移动该值，审计必须拒收。
            uint32_t value = 0;
            int after = 0;
            for (size_t pos = 5; pos < sizeof task / 4; pos += task[pos] >> 16) {
                unsigned op = task[pos] & 65535;
                if (!after && op == SpvOpLoad) value = task[pos + 2];
                if (op == SpvOpControlBarrier) after = 1;
                if (after && op == SpvOpStore) task[pos + 2] = value;
            }
            fixed = nvn_vk_cs_exit_barrier(task, sizeof task / 4, &nw, &nret, &reason);
            CHECK(!fixed && nvn_vk_cs_exit_barrier_audit(task, sizeof task / 4) == 1, "unrepairable raw return");
            free(fixed);
        } else if (i == payload) {
            // 两份控制各自相符、对齐后数组长度不变，但两段之间的载荷不一致。
            tc[0x5a] = 15;
            memcpy(strstr(tj, "\"payload\":16") + 10, "15", 2);
            memcpy(strstr(tj, "32,48]") + 3, "47", 2);
        } else if (i && i != v2) {
            char *at = strstr(mj, cases[i].from);
            CHECK(at && strlen(cases[i].from) == strlen(cases[i].to), "mesh mutation anchor");
            if (at) memcpy(at, cases[i].to, strlen(cases[i].to));
        }
        const uint8_t *data[] = {(uint8_t *)tj, (uint8_t *)task, (uint8_t *)mj, (const uint8_t *)mesh_raw_comp,
                                 (uint8_t *)fj, (const uint8_t *)mesh_raw_frag};
        size_t sizes[] = {strlen(tj), sizeof task, strlen(mj), sizeof mesh_raw_comp, strlen(fj), sizeof mesh_raw_frag};
        if (i == v2) {
            data[4] = (const uint8_t *)PS_SEPSAMP_C2_JSON; sizes[4] = strlen(PS_SEPSAMP_C2_JSON);
            data[5] = (const uint8_t *)libpack_support_v2_frag_spv; sizes[5] = sizeof libpack_support_v2_frag_spv;
            memcpy(fk, (uint8_t[]){0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe}, 8);
        }
        struct trec recs[6];
        for (int j = 0; j < 6; j++)
            recs[j] = (struct trec){.key = (uint64_t)(1 + j / 2) << 56, .kind = j % 2 ? 52 : 1, .len = (uint32_t)sizes[j]};
        if (i == v2) recs[4].key = recs[5].key = 0x1032547698badcfe;
        struct s2a_libpack *lp = NULL;
        CHECK(!mk_pack(recs, 6, data, sizes, 1) && s2a_libpack_open(&lp, g_dir) == 1, "mesh pack");
        struct s2a_libpack_mesh m;
        struct s2a_libpack_gfx gfx = {0};
#define LOAD_MESH() s2a_libpack_mesh_v1(lp, &ts, &ms, fk, &gfx, 1, "h", "c", 32768, &m, why, sizeof why)
        if (i == v2) {
            gfx.zremap = 1;
            gfx.profile_json = "{\"capabilities\":{\"reduceShaderPrecision\":false}}";
            gfx.profile_bytes = strlen(gfx.profile_json);
        }
        int rc = LOAD_MESH();
        if (i == v2) {
            CHECK(!rc, why);
            static struct fd_program g;
            if (!rc && !nvn_vk_program_parse_graphics(m.graphics.json, m.graphics.len, &g, why, sizeof why)) {
                int support = 0;
                for (int j = 0; j < g.binding_count; j++) support += !!g.bindings[j].is_support;
                CHECK(support == 1 && has(m.graphics.json, "s2a-direct-program-v2"), "pull VS with v2 FS and support");
                nvn_vk_program_free(&g);
            } else CHECK(0, "v2 mesh program with depth remap");
            s2a_libpack_mesh_free(&m);
        } else if (!i) {
            CHECK(rc == 0, why);
            if (!rc) mesh_modules(&m);
            s2a_libpack_mesh_free(&m);
            CHECK(s2a_libpack_mesh_v1(lp, NULL, &ms, fk, &gfx, 1, "h", "c", 32768, &m, why, sizeof why) != 0 &&
                  strstr(why, "mesh_task_missing") && !m.mesh.json, "MS requiring a task refuses a missing TS");
            s2a_libpack_mesh_free(&m);
            const unsigned offsets[] = {0x56, 0x58, 0x59, 0x5a, 0x5b, 0x5e, 0x60, 0x61, 0x62, 0x63};
            for (int st = 0; st < 2; st++) for (unsigned j = 0; j < sizeof offsets / sizeof *offsets; j++) {
                uint8_t *byte = (st ? mc : tc) + offsets[j];
                *byte ^= 1;
                if (!st && offsets[j] >= 0x5e) {
                    CHECK(!LOAD_MESH() && m.task.json && m.mesh.json && m.graphics.json, "TS ignores MS-only control");
                } else {
                    CHECK(LOAD_MESH() != 0 && strstr(why, "mesh_control_mismatch") && !m.mesh.json && !m.task.json &&
                          !m.graphics.json, "TS/MS control facts mismatch refuses the whole program");
                }
                s2a_libpack_mesh_free(&m);
                *byte ^= 1;
            }
            for (int st = 0; st < 2; st++) {
                struct s2a_mesh_source *src = st ? &ms : &ts;
                size_t need = st ? 0x69 : 0x5c;
                const uint8_t *saved = src->control;
                src->control_bytes = need;
                CHECK(!LOAD_MESH(), "exact minimum control length");
                s2a_libpack_mesh_free(&m);
                const size_t truncated[] = {0, need - 2, need - 1};
                for (unsigned k = 0; k < sizeof truncated / sizeof *truncated; ++k) {
                    src->control_bytes = truncated[k];
                    CHECK(LOAD_MESH() && !m.mesh.json && !m.task.json && !m.graphics.json,
                          st ? "short MS must fail" : "short TS must fail");
                    s2a_libpack_mesh_free(&m);
                }
                src->control = NULL;
                src->control_bytes = need;
                CHECK(LOAD_MESH() && !m.mesh.json && !m.task.json && !m.graphics.json, "null control must fail");
                s2a_libpack_mesh_free(&m);
                src->control = saved;
                src->control_bytes = sizeof tc;
            }
            mc[0x64] = 0x80;
            mc[0x68] = 0x7f;
            CHECK(!LOAD_MESH(), "low seven bits do not enable a primitive SPH");
            s2a_libpack_mesh_free(&m);
            mc[0x68] |= 0x80;
            CHECK(LOAD_MESH() && !m.mesh.json && !m.task.json && !m.graphics.json, "active primitive SPH needs source bytes");
            s2a_libpack_mesh_free(&m);
            mc[0x64] = mc[0x68] = 0;
        } else {
            const char *expected = i == cross_barrier ? "mesh_exit_barrier" :
                                   i == payload ? "mesh_payload_mismatch" : cases[i].reason;
            CHECK(rc && strstr(why, expected) && !m.mesh.json && !m.task.json && !m.graphics.json, expected);
            s2a_libpack_mesh_free(&m);
        }
#undef LOAD_MESH
        s2a_libpack_close(lp);
    }
}

int main(void) {
    const char *tmp = getenv("TMPDIR"); if (!tmp || !*tmp) tmp = "/tmp";
    char tmpl[TMPL_CAP];
    if (snprintf(tmpl, sizeof tmpl, "%s/libpack_vk_test.XXXXXX", tmp) >= (int)sizeof tmpl || !mkdtemp(tmpl)) return 1;
    snprintf(g_dir, sizeof g_dir, "%s", tmpl);

    shard_lifetime();
    mesh_libpack();

    // ---- 缺席目录 / 坏 lib.idx ----
    {
        struct s2a_libpack *lp = (void *)1;
        char absent[400]; snprintf(absent, sizeof absent, "%s/absent", tmpl);
        CHECK(s2a_libpack_open(&lp, absent) == 0, "absent dir → open 0 (none)");
        snprintf(g_dir, sizeof g_dir, "%s/bad", tmpl);
        mkdir(g_dir, 0700);
        char p[400]; snprintf(p, sizeof p, "%s/lib.idx", g_dir);
        FILE *f = fopen(p, "wb"); fwrite("NOTALIB!", 1, 8, f); fclose(f);
        CHECK(s2a_libpack_open(&lp, g_dir) == -1, "8-byte bad lib.idx → open -1 (broken)");
        snprintf(g_dir, sizeof g_dir, "%s", tmpl);
    }

    // ---- 正常容器：两键 × (json+spv)，外加「只有 json 无 spv」的第三键 ----
    const char *ORPHAN_JSON =
        "{\"key\":\"aabbccddeeff0011_b\",\"stage\":\"vs\",\"dm_ctl\":\"aabbccddeeff0011\",\"bindings\":[]}";
    struct trec recs[5] = {
        { .key = 0x0123456789abcdef, .kind = 1,  .len = (uint32_t)strlen(VS_JSON) },
        { .key = 0x0123456789abcdef, .kind = 52, .len = sizeof libpack_vert_spv },
        { .key = 0x1032547698badcfe, .kind = 1,  .len = (uint32_t)strlen(PS_JSON) },
        { .key = 0x1032547698badcfe, .kind = 52, .len = sizeof libpack_frag_spv },
        { .key = 0xaabbccddeeff0011, .kind = 1,  .len = (uint32_t)strlen(ORPHAN_JSON) },
    };
    const uint8_t *pl[5] = { (const uint8_t *)VS_JSON, libpack_vert_spv, (const uint8_t *)PS_JSON, libpack_frag_spv, (const uint8_t *)ORPHAN_JSON };
    size_t pln[5] = { strlen(VS_JSON), sizeof libpack_vert_spv, strlen(PS_JSON), sizeof libpack_frag_spv, strlen(ORPHAN_JSON) };
    CHECK(mk_pack(recs, 5, pl, pln, 1) == 0, "fixture pack written");

    struct s2a_libpack *lp = NULL;
    CHECK(s2a_libpack_open(&lp, g_dir) == 1 && lp, "open fixture pack → 1");
    {   // 夹具手数：5 条记录、1 个分片、其中 2 条是 SPIR-V（第三键只有反射，不算一支）
        uint32_t nr = 0, ns = 0, np = 0; s2a_libpack_counts(lp, &nr, &ns, &np);
        CHECK(nr == 5 && ns == 1 && np == 2, "counts: 5 records, 1 shard, 2 shaders");
    }

    // ---- s2a_libpack_open_root：引擎开库与 App 扫库共用的判据（资源根 → 本版 / 旧版 / 没有 / 坏）----
    {
        char root[600], d[700], src[700], dst[760], dir[800], stale[256];
        struct s2a_libpack *rl = (void *)1;
        snprintf(root, sizeof root, "%s/root", tmpl); mkdir(root, 0700);
        CHECK(s2a_libpack_open_root(&rl, root, dir, sizeof dir, stale, sizeof stale) == S2A_LIBPACK_ROOT_NONE && !rl && !stale[0],
              "root without shaders/direct → NONE");
        snprintf(d, sizeof d, "%s/shaders", root); mkdir(d, 0700);
        snprintf(d, sizeof d, "%s/shaders/direct", root); mkdir(d, 0700);
        snprintf(d, sizeof d, "%s/shaders/direct/b-%s-x", root, CHAIN); mkdir(d, 0700);   // 不是 -vk 结尾：不算库
        snprintf(d, sizeof d, "%s/shaders/direct/b-000000000000-vk", root); mkdir(d, 0700);
        CHECK(s2a_libpack_open_root(NULL, root, dir, sizeof dir, stale, sizeof stale) == S2A_LIBPACK_ROOT_NONE,
              "old-chain dir without lib.idx → NONE (an empty directory is not a library)");
        for (int i = 0; i < 2; i++) {   // 旧链号目录里放进真容器
            snprintf(src, sizeof src, "%s/%s", tmpl, i ? "lib.000.pak" : "lib.idx");
            snprintf(dst, sizeof dst, "%s/%s", d, i ? "lib.000.pak" : "lib.idx");
            CHECK(link(src, dst) == 0, "link fixture into old-chain dir");
        }
        rl = (void *)1;
        CHECK(s2a_libpack_open_root(&rl, root, dir, sizeof dir, stale, sizeof stale) == S2A_LIBPACK_ROOT_STALE && !rl &&
              !strcmp(stale, "b-000000000000-vk") && strstr(dir, "/shaders/direct/b-" CHAIN "-vk"),
              "only an old-chain library → STALE naming it, dir is this build's");
        snprintf(d, sizeof d, "%s/shaders/direct/b-%s-vk", root, CHAIN); mkdir(d, 0700);
        for (int i = 0; i < 2; i++) {
            snprintf(src, sizeof src, "%s/%s", tmpl, i ? "lib.000.pak" : "lib.idx");
            snprintf(dst, sizeof dst, "%s/%s", d, i ? "lib.000.pak" : "lib.idx");
            CHECK(link(src, dst) == 0, "link fixture into this build's dir");
        }
        CHECK(s2a_libpack_open_root(&rl, root, dir, sizeof dir, stale, sizeof stale) == S2A_LIBPACK_ROOT_OPEN && rl && !stale[0],
              "this build's library present (old one too) → OPEN with a handle");
        s2a_libpack_close(rl);
        CHECK(s2a_libpack_open_root(NULL, root, dir, sizeof dir, NULL, 0) == S2A_LIBPACK_ROOT_OPEN, "probe without a handle → OPEN");
        snprintf(dst, sizeof dst, "%s/lib.idx", d); unlink(dst);
        { FILE *f = fopen(dst, "wb"); fwrite("NOTALIB!", 1, 8, f); fclose(f); }
        CHECK(s2a_libpack_open_root(NULL, root, dir, sizeof dir, stale, sizeof stale) == S2A_LIBPACK_ROOT_BAD,
              "this build's container broken → BAD (not hidden behind the old one)");
        CHECK(s2a_libpack_open_root(NULL, "", dir, sizeof dir, stale, sizeof stale) == S2A_LIBPACK_ROOT_BAD, "empty root → BAD");
        char tiny[8];
        CHECK(s2a_libpack_open_root(NULL, root, tiny, sizeof tiny, stale, sizeof stale) == S2A_LIBPACK_ROOT_BAD, "dir buffer too small → BAD");
        const char *rm[] = { "b-" CHAIN "-vk/lib.idx", "b-" CHAIN "-vk/lib.000.pak", "b-000000000000-vk/lib.idx", "b-000000000000-vk/lib.000.pak" };
        for (int i = 0; i < 4; i++) { snprintf(dst, sizeof dst, "%s/shaders/direct/%s", root, rm[i]); unlink(dst); }
        const char *rd[] = { "shaders/direct/b-" CHAIN "-vk", "shaders/direct/b-000000000000-vk", "shaders/direct/b-" CHAIN "-x", "shaders/direct", "shaders", "" };
        for (int i = 0; i < 6; i++) { snprintf(dst, sizeof dst, "%s/%s", root, rd[i]); rmdir(dst); }
    }

    // ---- s2a_libpack_ubo_texture_coords：库件 _b.json 里句柄在用户常量缓冲的贴图坐标（宿主现编前照它补事实）----
    {
        const char *CJ =
            "{\"key\":\"5555555555555555_b\",\"stage\":\"ps\",\"dm_ctl\":\"5555555555555555\",\"bindings\":["
            "{\"msl_name\":\"fp_t2d_cb8_146\",\"msl_type\":\"texture2d<float>\",\"kind\":\"tex_ubo\",\"reg\":5,\"off\":1304,\"arg_id\":0},"
            "{\"msl_name\":\"fp_t2d_cb8_146Smplr\",\"msl_type\":\"sampler\",\"kind\":\"samp_ubo\",\"reg\":5,\"off\":1304,\"arg_id\":1},"
            "{\"msl_name\":\"fp_tb_cb9_70\",\"msl_type\":\"texture_buffer<float>\",\"kind\":\"tbuf_ubo\",\"reg\":6,\"off\":448,\"arg_id\":2},"
            "{\"msl_name\":\"fp_t2d_cb8_146b\",\"msl_type\":\"texture2d<float>\",\"kind\":\"tex_ubo\",\"reg\":5,\"off\":1304,\"arg_id\":3},"
            "{\"msl_name\":\"fp_ta_cb9_10\",\"msl_type\":\"array<texture2d<float>, 4>\",\"kind\":\"tex_ubo\",\"reg\":6,\"off\":64,\"arg_id\":4},"
            "{\"msl_name\":\"fp_t2d_0\",\"msl_type\":\"texture2d<float>\",\"kind\":\"tex\",\"reg\":8,\"arg_id\":5},"
            "{\"msl_name\":\"fp_c3\",\"msl_type\":\"constant void*\",\"kind\":\"cbuf\",\"reg\":0,\"arg_id\":6}]}";
        struct trec cr[1] = {{ .key = 0x5555555555555555, .kind = 1, .len = (uint32_t)strlen(CJ) }};
        const uint8_t *cp[1] = { (const uint8_t *)CJ }; size_t cn[1] = { strlen(CJ) };
        snprintf(g_dir, sizeof g_dir, "%s/coords", tmpl); mkdir(g_dir, 0700);
        CHECK(mk_pack(cr, 1, cp, cn, 1) == 0, "coords fixture pack written");
        struct s2a_libpack *cl = NULL;
        CHECK(s2a_libpack_open(&cl, g_dir) == 1 && cl, "open coords fixture");
        static const uint8_t ck[8] = {0x55,0x55,0x55,0x55,0x55,0x55,0x55,0x55}, absent_key[8] = {1,2,3,4,5,6,7,8};
        uint8_t cb[8]; uint16_t wd[8];
        int n = s2a_libpack_ubo_texture_coords(cl, ck, cb, wd, 8);
        CHECK(n == 2 && cb[0] == 8 && wd[0] == 326 && cb[1] == 9 && wd[1] == 112,
              "tex_ubo c8 word 326 + tbuf_ubo c9 word 112; duplicate, array, samp_ubo, slot tex and cbuf not seeded");
        CHECK(s2a_libpack_ubo_texture_coords(cl, ck, cb, wd, 1) == 1 && cb[0] == 8 && wd[0] == 326, "cap bounds the coordinates written");
        CHECK(s2a_libpack_ubo_texture_coords(cl, absent_key, cb, wd, 8) == -1, "key not in the library → -1");
        CHECK(s2a_libpack_ubo_texture_coords(NULL, ck, cb, wd, 8) == -1, "no library → -1");
        s2a_libpack_close(cl);
        char pth[400];
        snprintf(pth, sizeof pth, "%s/lib.idx", g_dir); unlink(pth); snprintf(pth, sizeof pth, "%s/lib.000.pak", g_dir); unlink(pth); rmdir(g_dir);
        snprintf(g_dir, sizeof g_dir, "%s", tmpl);
    }

    // ---- s2a_libpack_get：命中 / 缺席 ----
    {
        uint8_t *b = NULL; size_t n = 0; char w[192] = "";
        uint8_t k[8] = { 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef };
        CHECK(s2a_libpack_get(lp, k, 1, &b, &n, w, sizeof w) == 0 && n == strlen(VS_JSON) && !memcmp(b, VS_JSON, n),
              "get kind1 → bytes identical");
        free(b); b = NULL;
        CHECK(s2a_libpack_get(lp, k, 52, &b, &n, w, sizeof w) == 0 && n == sizeof libpack_vert_spv && !memcmp(b, libpack_vert_spv, n),
              "get kind52 → spv bytes identical");
        free(b); b = NULL;
        CHECK(s2a_libpack_get(lp, k, 0, &b, &n, w, sizeof w) == 1 && !b, "absent kind → MISS");
        uint8_t ka[8] = { 0xde, 0xad, 0xbe, 0xef, 0x00, 0x11, 0x22, 0x33 };
        CHECK(s2a_libpack_get(lp, ka, 1, &b, &n, w, sizeof w) == 1, "absent key → MISS");
    }

    // ---- program_v1：vs+fs 命中（v1 接受口径只有这一形），逐字段核对合成字节 ----
    {
        uint8_t keys[6][8] = {{0}};
        uint8_t kv[8] = { 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef };
        uint8_t kp[8] = { 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe };
        memcpy(keys[0], kv, 8);
        memcpy(keys[1], kp, 8);
        uint8_t *j = NULL; size_t jl = 0; char w[192] = "";
        uint64_t h0 = s2a_libpack_hits();
        int rc = s2a_libpack_program_v1(lp, keys, 0x3 /* vs|fs */, NULL, 1, "sha256-aaa", "closure-x", &j, &jl, w, sizeof w);
        CHECK(rc == 0 && j && jl == strlen((const char *)j), "vs+fs program → HIT, NUL-terminated v1 bytes");
        CHECK(s2a_libpack_hits() == h0 + 1, "hit counter +1");
        {   // 顶点段写存储（这份 _b.spv 带可写 sbuf reg7）× 本机档案 supportsVertexStoreAndAtomics：
            //   假 → 拒收、来由 vertex_stores_unsupported、计数 +1（12-08 MateBook 库件交给驱动必建不成、绘制被跳过）；真 → 照常命中
            static const char P_OFF[] = "{\"schema\":\"x\",\"capabilities\":{\"supportsVertexStoreAndAtomics\":false}}";
            static const char P_ON[] = "{\"schema\":\"x\",\"capabilities\":{\"supportsVertexStoreAndAtomics\":true}}";
            const struct s2a_libpack_gfx g_off = { .topology = "Triangles", .profile_json = P_OFF, .profile_bytes = sizeof P_OFF - 1 }, g_on = { .topology = "Triangles", .profile_json = P_ON, .profile_bytes = sizeof P_ON - 1 };
            uint8_t *vj = NULL; size_t vjl = 0; char vw[192] = ""; const uint64_t r0 = s2a_libpack_vertex_stores_refused();
            CHECK(s2a_libpack_program_v1(lp, keys, 0x3, &g_off, 1, "sha256-aaa", "closure-x", &vj, &vjl, vw, sizeof vw) == -1 && !vj
                  && strstr(vw, "vertex_stores_unsupported") && s2a_libpack_vertex_stores_refused() == r0 + 1,
                  "顶点写存储、设备不支持 → REJECT（来由 vertex_stores_unsupported、计数 +1）");
            if (!strstr(vw, "vertex_stores_unsupported")) printf("  来由：%s\n", vw);
            CHECK(s2a_libpack_program_v1(lp, keys, 0x3, &g_on, 1, "sha256-aaa", "closure-x", &vj, &vjl, vw, sizeof vw) == 0 && vj,
                  "顶点写存储、设备支持 → HIT");
            free(vj);
            CHECK(s2a_libpack_profile_vertex_stores(P_OFF, sizeof P_OFF - 1) == 0 && s2a_libpack_profile_vertex_stores(P_ON, sizeof P_ON - 1) == 1
                  && s2a_libpack_profile_vertex_stores("{\"supportsVertexStoreAndAtomics\":false}", 37) == 1 && s2a_libpack_profile_vertex_stores(NULL, 0) == 1,
                  "档案判据只认 capabilities.supportsVertexStoreAndAtomics；没有 = 不按它拒");
        }
        CHECK(has(j, "\"schema\":\"s2a-direct-program-v1\""), "v1 schema tag");
        CHECK(has(j, "\"contract\":\"s2a-direct-program-content-v1\""), "content contract tag");
        CHECK(has(j, "\"kind\":\"graphics\""), "graphics kind");
        CHECK(has(j, "\"stage\":\"vs\""), "vs stage entry");
        CHECK(has(j, "\"attributeReadMask\":10"), "attributeReadMask = bit1|bit3 = 10");
        CHECK(has(j, "\"spirv\":\""), "base64 spirv present");
        CHECK(has(j, "\"kind\":\"uniform\",\"stage\":\"vs\",\"set\":0,\"binding\":0,\"slot\":3"),
              "cbuf reg0 → uniform binding=0 slot=3");
        CHECK(has(j, "\"kind\":\"storage\",\"stage\":\"vs\",\"set\":0,\"binding\":6,\"nvnSlot\":7,\"rw\":true"),
              "sbuf reg7 → storage binding=6 nvnSlot=7 rw=true");
        CHECK(has(j, "\"kind\":\"texture\",\"stage\":\"vs\",\"set\":0,\"binding\":12,\"slot\":18"),
              "tex reg5 → texture binding=12 slot=8+5*2=18");
        CHECK(!has(j, "\"slot\":10") && !has(j, "\"slot\":5,") && !has(j, "\"slot\":5}"),
              "负控：不是 reg*2(=10) 也不是 reg 原值(=5)");
        CHECK(!has(j, "\"binding\":30"),
              "ubolen（Metal 专用越界长度表，Vulkan 版 .spv 不声明）不出行");
        CHECK(has(j, "\"kind\":\"uniform\",\"stage\":\"vs\",\"set\":0,\"binding\":24,\"slot\":4"),
              ".spv 声明的绑定 24 → _b.json arg 4 的 cbuf reg1 → uniform slot 4");
        CHECK(!has(j, "Smplr") && !has(j, "samp_tex"), "Smplr 采样器半边不出行");
        // ps→fs 改名、阶段号 4、sep-tex/img 槽（同一程序里的 fs 键）
        CHECK(has(j, "\"stage\":\"fs\""), "ps → v1 fs 改名");
        CHECK(has(j, "\"kind\":\"uniform\",\"stage\":\"fs\",\"set\":0,\"binding\":4,\"slot\":3"),
              "fs cbuf → binding=0*6+4=4");
        CHECK(has(j, "\"kind\":\"texture\",\"stage\":\"fs\",\"set\":0,\"binding\":10,\"slot\":90"),
              "sep-tex reg128 → binding=6+4=10 slot=0x5A=90");
        CHECK(has(j, "\"kind\":\"image\",\"stage\":\"fs\",\"set\":0,\"binding\":16,\"slot\":76"),
              "img reg2 → binding=12+4=16 slot=0x48+2*2=76");
        // 采纳门：合成字节必须过与现编结果同一套 s2a-direct-program-v1 解析
        {
            struct fd_program p; char pw[192] = "";
            memset(&p, 0, sizeof p);
            CHECK(nvn_vk_program_parse_graphics(j, jl, &p, pw, sizeof pw) == 0,
                  "合成 v1 过 nvn_vk_program_parse_graphics");
            CHECK(p.stage[0].present && p.stage[1].present &&
                  p.stage[0].spirv_bytes == sizeof libpack_vert_spv && p.stage[0].attr_mask == 10,
                  "fd vs+fs present + spirv + attr_mask=10");
            CHECK(p.stage[1].fragment_output_map == 0xFu, "合成 v1 的片元阶段带 info.fragmentOutputMap（location 0 vec4 → 0xF，不是缺省全 1）");
            CHECK(p.binding_count == 7, "6+3 条反射 -1 采样器半边 -1 ubolen = 7 条 v1 绑定");
            struct fd_binding *b0 = NULL, *b6 = NULL, *b12 = NULL, *b24 = NULL, *b10 = NULL, *b16 = NULL;
            for (int i = 0; i < p.binding_count; i++) {
                if (p.bindings[i].binding == 0) b0 = &p.bindings[i];
                if (p.bindings[i].binding == 6) b6 = &p.bindings[i];
                if (p.bindings[i].binding == 12) b12 = &p.bindings[i];
                if (p.bindings[i].binding == 24) b24 = &p.bindings[i];
                if (p.bindings[i].binding == 10) b10 = &p.bindings[i];
                if (p.bindings[i].binding == 16) b16 = &p.bindings[i];
            }
            CHECK(b0 && b0->kind == 0 && b0->slot == 3 && b0->ubo_slot == 0 && b0->stage_idx == 0,
                  "fd cbuf → uniform slot3 ubo0 vs");
            CHECK(b6 && b6->kind == 1 && b6->storage_kind == 1 && b6->storage_slot == 7 && b6->storage_writable == 1,
                  "fd sbuf → storage_kind1 slot7 writable");
            CHECK(b12 && b12->kind == 2 && b12->tex_slot == 5 && !b12->texel_buffer,
                  "fd tex → texture tex_slot=5（slot18→byte0x48→(0x48-0x20)/8 回环）");
            CHECK(b24 && b24->kind == 0 && b24->slot == 4, "fd 绑定 24 = cbuf slot 4");
            // sep-tex：slot 90 = c2 分离贴图表第 0 项 → 分离贴图槽 128（nvn_vk_program_result.c 立即句柄读分离表的那条），
            //   没有采样器半边：采样器取同字高位（samp_slot = -1，同组合槽；Dsh.cs 句柄类型 0 的语义）
            CHECK(b10 && b10->kind == 2 && b10->tex_slot == 128 && b10->samp_slot == -1 && b10->stage_idx == 1,
                  "fd sep-tex → 分离贴图槽 128、samp_slot=-1、stage_idx=fs");
            CHECK(b16 && b16->kind == 3 && b16->slot == 76 && b16->stage_idx == 1,
                  "fd img → kind3 slot76 原样、stage_idx=fs");
            nvn_vk_program_free(&p);
        }
        free(j);
    }

    // The offline adapter emits kind=texture for both tex and tbuf, with no
    // source field. A real Buffer SPIR-V descriptor must still classify as TBUF.
    {
        snprintf(g_dir, sizeof g_dir, "%s/buffer", tmpl);
        CHECK(mkdir(g_dir, 0700) == 0, "create separate buffer pack directory");
        struct trec rb[4] = {
            { .key = 0x0123456789abcdef, .kind = 1, .len = (uint32_t)strlen(VS_BUFFER_JSON) },
            { .key = 0x0123456789abcdef, .kind = 52, .len = sizeof libpack_buffer_vert_spv },
            { .key = 0x1032547698badcfe, .kind = 1, .len = (uint32_t)strlen(PS_JSON) },
            { .key = 0x1032547698badcfe, .kind = 52, .len = sizeof libpack_frag_spv },
        };
        const uint8_t *pb[4] = { (const uint8_t *)VS_BUFFER_JSON, libpack_buffer_vert_spv,
                                 (const uint8_t *)PS_JSON, libpack_frag_spv };
        size_t nb[4] = { strlen(VS_BUFFER_JSON), sizeof libpack_buffer_vert_spv,
                         strlen(PS_JSON), sizeof libpack_frag_spv };
        CHECK(mk_pack(rb, 4, pb, nb, 1) == 0, "buffer pack written");
        struct s2a_libpack *buflp = NULL; uint8_t *j = NULL; size_t jl = 0; char w[192] = "";
        uint8_t keys[6][8] = {{0}};
        const uint8_t kv[8] = { 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef };
        const uint8_t kp[8] = { 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe };
        memcpy(keys[0], kv, 8); memcpy(keys[1], kp, 8);
        CHECK(s2a_libpack_open(&buflp, g_dir) == 1 && buflp, "open buffer pack");
        int rc = buflp ? s2a_libpack_program_v1(buflp, keys, 3, NULL, 1, "h", "c", &j, &jl, w, sizeof w) : -1;
        CHECK(rc == 0 && j && !has(j, "\"source\":"), "buffer reflection becomes source-free v1 program");
        struct fd_program parsed = {0}; char why[192] = "";
        int parsed_rc = j ? nvn_vk_program_parse_graphics(j, jl, &parsed, why, sizeof why) : -1;
        CHECK(parsed_rc == 0, "real source-free libpack buffer parses");
        const struct fd_binding *buffer = NULL;
        for (int i = 0; i < parsed.binding_count; i++)
            if (!strcmp(parsed.bindings[i].stage, "vs") && parsed.bindings[i].set == 0 && parsed.bindings[i].binding == 12)
                buffer = &parsed.bindings[i];
        CHECK(buffer && buffer->kind == 2 && buffer->texel_buffer && buffer->tex_slot == 5 && buffer->count == 1,
              "real offline TBUF preserved at VS combined texture slot 5");
        nvn_vk_program_free(&parsed); free(j); s2a_libpack_close(buflp);
        char path[400]; snprintf(path, sizeof path, "%s/lib.idx", g_dir); unlink(path);
        snprintf(path, sizeof path, "%s/lib.000.pak", g_dir); unlink(path); rmdir(g_dir);
        snprintf(g_dir, sizeof g_dir, "%s", tmpl);
    }

    // 同字采样器仍是 v1；有真类型/来源/声明证明的独立采样器才是 v2。
    enum { SAME_WORD, UNKNOWN_HANDLE, SEPARATE_C2, TYPE_2, MISSING_HALF, DUP_HALF, WRONG_HALF_SLOT,
           WRONG_SET, WRONG_BINDING, DESCRIPTOR_ARRAY, EXTRA_SAMPLER, SKIPPED_KIND,
           SUPPORT_FROM_SPV, SUPPORT_LISTED, SUPPORT_WRONG_OWNER, MIXED_V2, MIXED_V2_WRONG_SET, MIXED_V1, SUPPORT_ON_IMAGE, UNNAMED_SUPPORT_UBO, NAMED_SUPPORT_IMAGE, SEP_CASES };
    for (int variant = SAME_WORD; variant < SEP_CASES; variant++) {
        char reflection[1024];
        snprintf(reflection, sizeof reflection, "%s", (variant == SAME_WORD || variant == MIXED_V1) ? PS_SAMPTEX_JSON :
                 variant == UNKNOWN_HANDLE ? PS_SEPSAMP_JSON : PS_SEPSAMP_C2_JSON);
        uint32_t mutated[sizeof libpack_frag_spv / sizeof(uint32_t)];
        const uint8_t *fragment = libpack_frag_spv;
        size_t fragment_bytes = sizeof libpack_frag_spv;
        if (variant == TYPE_2) {
            char *handle = strstr(reflection, "1056805A");
            *handle = '2'; *strstr(handle + 1, "1056805A") = '2';
        } else if (variant == MISSING_HALF || variant == DUP_HALF || variant == WRONG_HALF_SLOT) {
            char *half = strstr(reflection, "{\"msl_name\":\"fp_t_cb196610_1056805ASmplr\"");
            size_t half_bytes = (size_t)(strchr(half, '}') + 2 - half);
            if (variant == MISSING_HALF) memmove(half, half + half_bytes, strlen(half + half_bytes) + 1);
            else if (variant == DUP_HALF) memmove(half + half_bytes, half, strlen(half) + 1);
            else strstr(half, "\"reg\":0")[6] = '1';
        } else if (variant == WRONG_SET || variant == WRONG_BINDING) {
            memcpy(mutated, libpack_frag_spv, fragment_bytes);
            uint32_t target = 0;
            size_t n = fragment_bytes / sizeof(uint32_t);
            for (size_t i = 5; i < n; i += mutated[i] >> 16) {
                if (mutated[i] != 0x00040047 || mutated[i + 2] != 33 || mutated[i + 3] != 10) continue;
                target = mutated[i + 1];
                if (variant == WRONG_BINDING) mutated[i + 3] = 12;
            }
            CHECK(target != 0, "fixture has descriptor binding 10");
            if (variant == WRONG_SET) for (size_t i = 5; i < n; i += mutated[i] >> 16)
                if (mutated[i] == 0x00040047 && mutated[i + 1] == target && mutated[i + 2] == 34) mutated[i + 3] = 1;
            fragment = (const uint8_t *)mutated;
        } else if (variant == DESCRIPTOR_ARRAY) {
            fragment = (const uint8_t *)libpack_array_spv; fragment_bytes = sizeof libpack_array_spv;
        } else if (variant == EXTRA_SAMPLER || variant == SKIPPED_KIND) {
            fragment = (const uint8_t *)libpack_half_spv; fragment_bytes = sizeof libpack_half_spv;
            if (variant == SKIPPED_KIND) {
                char *half = strstr(reflection, "1056805ASmplr\"");
                strstr(half, "\"arg_id\":3")[9] = '5';
                snprintf(reflection + strlen(reflection) - 2, sizeof reflection - strlen(reflection) + 2,
                         ",{\"msl_name\":\"fp_sampler_only\",\"kind\":\"samp\",\"reg\":0,\"arg_id\":3}]}");
            }
        }
        if (variant >= SUPPORT_FROM_SPV && variant <= SUPPORT_WRONG_OWNER) {
            fragment = (const uint8_t *)libpack_support_v2_frag_spv;
            fragment_bytes = sizeof libpack_support_v2_frag_spv;
            if (variant != SUPPORT_FROM_SPV) {
                const char *member = variant == SUPPORT_LISTED ?
                    ",{\"msl_name\":\"support_buffer\",\"kind\":\"support\",\"arg_id\":4}]}" :
                    ",{\"msl_name\":\"fp_c3_wrong_owner\",\"kind\":\"cbuf\",\"reg\":0,\"arg_id\":4}]}";
                size_t end = strlen(reflection) - 2;
                snprintf(reflection + end, sizeof reflection - end, "%s", member);
            }
        }
        uint32_t unnamed_support[sizeof libpack_support_v2_frag_spv / sizeof(uint32_t)];
        if (variant == SUPPORT_ON_IMAGE || variant == NAMED_SUPPORT_IMAGE) {
            // 只改反射的同号资源；原 SPIR-V 仍实际用 imageLoad 读取 b16。
            size_t end = (size_t)(strstr(reflection, "{\"msl_name\":\"fp_i0\"") - reflection);
            snprintf(reflection + end, sizeof reflection - end,
                     "{\"msl_name\":\"support_buffer\",\"kind\":\"support\",\"arg_id\":2}]}");
            if (variant == NAMED_SUPPORT_IMAGE) {
                fragment = (const uint8_t *)libpack_named_image_spv;
                fragment_bytes = sizeof libpack_named_image_spv;
            }
        } else if (variant == UNNAMED_SUPPORT_UBO) {
            size_t end = strlen(reflection) - 2;
            snprintf(reflection + end, sizeof reflection - end,
                     ",{\"msl_name\":\"support_buffer\",\"kind\":\"support\",\"arg_id\":4}]}");
            memcpy(unnamed_support, libpack_support_v2_frag_spv, sizeof unnamed_support);
            for (size_t i = 5; i < sizeof unnamed_support / sizeof *unnamed_support; i += unnamed_support[i] >> 16) {
                if (unnamed_support[i] != 0x00060005u ||
                    strcmp((const char *)&unnamed_support[i + 2], "support_buffer")) continue;
                unnamed_support[i + 2] ^= 0x20u;   // OpName 首字母换大写，描述符布局及用法不变。
            }
            fragment = (const uint8_t *)unnamed_support;
            fragment_bytes = sizeof unnamed_support;
        }
        const uint8_t *vertex = libpack_vert_spv;
        uint32_t vertex_set[sizeof libpack_vert_spv / sizeof(uint32_t)];
        if (variant == MIXED_V2_WRONG_SET) {
            memcpy(vertex_set, libpack_vert_spv, sizeof vertex_set);
            for (size_t i = 5; i < sizeof vertex_set / sizeof *vertex_set; i += vertex_set[i] >> 16)
                if (vertex_set[i] == 0x00040047 && vertex_set[i + 2] == 34) vertex_set[i + 3] = 1;
            vertex = (const uint8_t *)vertex_set;
        }
        char vs_reflection[1024];
        snprintf(vs_reflection, sizeof vs_reflection, "%s", VS_JSON);
        if (variant == MIXED_V2 || variant == MIXED_V1) {
            // 同号采样器行会被跳过，VS SPIR-V 仍读取 b12 的组合纹理。
            char *kind = strstr(vs_reflection, "\"kind\":\"tex\"") + strlen("\"kind\":\"");
            memmove(kind + 4, kind + 3, strlen(kind + 3) + 1);
            memcpy(kind, "samp", 4);
            uint64_t missing = 0;
            CHECK(nvn_vk_spirv_link_ok(libpack_vert_spv, sizeof libpack_vert_spv, fragment, fragment_bytes, &missing),
                  "mixed VS/FS modules link independently of descriptor reflection");
        }
        const char *ps = reflection;
        snprintf(g_dir, sizeof g_dir, "%s/sepsamp%d", tmpl, variant);
        CHECK(mkdir(g_dir, 0700) == 0, "create separate-sampler pack directory");
        struct trec rs[4] = {
            { .key = 0x0123456789abcdef, .kind = 1, .len = (uint32_t)strlen(vs_reflection) },
            { .key = 0x0123456789abcdef, .kind = 52, .len = sizeof libpack_vert_spv },
            { .key = 0x1032547698badcfe, .kind = 1, .len = (uint32_t)strlen(ps) },
            { .key = 0x1032547698badcfe, .kind = 52, .len = (uint32_t)fragment_bytes },
        };
        const uint8_t *pr[4] = { (const uint8_t *)vs_reflection, vertex, (const uint8_t *)ps, fragment };
        size_t nr[4] = { strlen(vs_reflection), sizeof libpack_vert_spv, strlen(ps), fragment_bytes };
        CHECK(mk_pack(rs, 4, pr, nr, 1) == 0, "separate-sampler pack written");
        struct s2a_libpack *slp = NULL; uint8_t *j = NULL; size_t jl = 0; char w[192] = "";
        uint8_t keys[6][8] = {{0}};
        const uint8_t kv[8] = { 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef };
        const uint8_t kp[8] = { 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe };
        memcpy(keys[0], kv, 8); memcpy(keys[1], kp, 8);
        CHECK(s2a_libpack_open(&slp, g_dir) == 1 && slp, "open separate-sampler pack");
        int rc = slp ? s2a_libpack_program_v1(slp, keys, 3, NULL, 1, "h", "c", &j, &jl, w, sizeof w) : -1;
        if (variant == SEPARATE_C2 || variant == SUPPORT_FROM_SPV || variant == SUPPORT_LISTED) {
            struct fd_program parsed = {0}; char why[192] = "";
            CHECK(rc == 0 && j && has(j, "\"schema\":\"s2a-direct-program-v2\""),
                  "type-1 c2 separate sampler produces a v2 program");
            int parsed_rc = j ? nvn_vk_program_parse_graphics(j, jl, &parsed, why, sizeof why) : -1;
            const struct fd_binding *binding = NULL;
            int sampler_half = 0, support = 0;
            for (int i = 0; i < parsed.binding_count; i++) {
                const struct fd_binding *b = &parsed.bindings[i];
                if (b->binding == 10) binding = b;
                if (b->binding == 22) sampler_half++;
                if (b->binding == 28 && b->is_support && b->set == 0) support++;
            }
            if (variant == SEPARATE_C2) {
                CHECK(parsed_rc == 0 && binding && binding->set == 0 && binding->count == 1 &&
                      binding->tex_slot == 128 && binding->samp_slot == 0 && !sampler_half,
                      "v2 preserves the single combined descriptor with independent sampler slot 0");
            } else {
                if (parsed_rc) fprintf(stderr, "graphics v2 support parse: %s\n", why);
                CHECK(parsed_rc == 0 && binding && binding->tex_slot == 128 && binding->samp_slot == 0 && support == 1,
                      variant == SUPPORT_LISTED ? "graphics v2 explicit support is emitted once" :
                                                  "graphics v2 unlisted support is recovered from SPIR-V");
            }
            nvn_vk_program_free(&parsed);
        } else if (variant == SUPPORT_WRONG_OWNER || variant == MIXED_V2) {
            const char *reason = variant == SUPPORT_WRONG_OWNER ? "binding 28 is owned by support_buffer" :
                                                               "binding 12 has no mappable";
            CHECK(rc == S2A_LIBPACK_REJECT && !j && strstr(w, reason),
                  variant == SUPPORT_WRONG_OWNER ? "graphics v2 rejects guest uniform ownership of support binding" :
                                                   "graphics v2 validates emitted descriptors across both stages");
        } else if (variant == MIXED_V2_WRONG_SET) {
            CHECK(rc == S2A_LIBPACK_REJECT && !j && strstr(w, "descriptor outside set 0"),
                  "graphics v2 rejects a known binding in the wrong set of another stage");
        } else if (variant >= SUPPORT_ON_IMAGE) {
            const char *reason = variant == NAMED_SUPPORT_IMAGE ? "support_buffer is not a set 0 uniform block" :
                                 variant == UNNAMED_SUPPORT_UBO ? "binding 28 is not declared as support_buffer" :
                                                                  "binding 16 is not declared as support_buffer";
            CHECK(rc == S2A_LIBPACK_REJECT && !j && strstr(w, reason),
                  variant == SUPPORT_ON_IMAGE ? "support reflection cannot own unnamed storage image" :
                  variant == UNNAMED_SUPPORT_UBO ? "uniform block without the support name does not establish ownership" :
                                                    "support name cannot turn a storage image into a uniform block");
        } else if (variant != SAME_WORD && variant != MIXED_V1) {
            const char *reason = variant == DUP_HALF ? "duplicate sampler half" :
                    variant >= EXTRA_SAMPLER ? "binding 22 has no" :
                    variant >= WRONG_SET ? "single combined image sampler at set 0 binding 10" : "no consumable guest source";
            if (rc != S2A_LIBPACK_REJECT || j || !strstr(w, reason))
                fprintf(stderr, "separate sampler variant %d returned %d: %s\n", variant, rc, w);
            CHECK(rc == S2A_LIBPACK_REJECT && !j && strstr(w, reason), "invalid separate sampler shape is rejected before assembly");
        } else {
            CHECK(rc == 0 && j, "separate-sampler pack yields a v1 program");
            CHECK(has(j, "\"kind\":\"texture\",\"stage\":\"fs\",\"set\":0,\"binding\":10,\"slot\":90"),
                  "sep-tex + samp_tex（同字采样器）→ 槽 90");
            struct fd_program parsed = {0}; char why[192] = "";
            int parsed_rc = j ? nvn_vk_program_parse_graphics(j, jl, &parsed, why, sizeof why) : -1;
            const struct fd_binding *t10 = NULL;
            for (int i = 0; i < parsed.binding_count; i++) if (parsed.bindings[i].binding == 10) t10 = &parsed.bindings[i];
            CHECK(parsed_rc == 0 && t10 && t10->kind == 2 && t10->tex_slot == 128 && t10->samp_slot == -1,
                  "sep-tex + samp_tex：分离贴图槽 128、采样器取同字");
            if (variant == MIXED_V1) {
                int vs12 = 0;
                for (int i = 0; i < parsed.binding_count; i++) vs12 += parsed.bindings[i].binding == 12;
                CHECK(parsed_rc == 0 && has(j, "\"schema\":\"s2a-direct-program-v1\"") && !vs12,
                      "legacy v1 mixed fixture retains its reflection-based behavior");
            }
            nvn_vk_program_free(&parsed);
        }
        free(j); s2a_libpack_close(slp);
        char path[400]; snprintf(path, sizeof path, "%s/lib.idx", g_dir); unlink(path);
        snprintf(path, sizeof path, "%s/lib.000.pak", g_dir); unlink(path); rmdir(g_dir);
        snprintf(g_dir, sizeof g_dir, "%s", tmpl);
    }

    // 计算着色器实际读取组合纹理与支撑缓冲，分别核对反射列出和缺席两种输入。
    for (int variant = SUPPORT_FROM_SPV; variant <= SUPPORT_WRONG_OWNER; variant++) {
        const uint8_t key[8] = { 0xc0, 0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7 };
        char reflection[512];
        snprintf(reflection, sizeof reflection,
                 "{\"key\":\"c0c1c2c3c4c5c6c7_b\",\"stage\":\"cs\",\"dm_ctl\":\"c0c1c2c3c4c5c6c7\",\"bindings\":["
                 "{\"msl_name\":\"cp_t_cb196610_1056805A\",\"kind\":\"tex\",\"reg\":128,\"arg_id\":1},"
                 "{\"msl_name\":\"cp_t_cb196610_1056805ASmplr\",\"kind\":\"samp\",\"reg\":0,\"arg_id\":2},"
                 "{\"msl_name\":\"cp_i0\",\"kind\":\"img\",\"reg\":0,\"arg_id\":4}%s]}",
                 variant == SUPPORT_FROM_SPV ? "" : variant == SUPPORT_LISTED ?
                 ",{\"msl_name\":\"support_buffer\",\"kind\":\"support\",\"arg_id\":3}" :
                 ",{\"msl_name\":\"cp_c3_wrong_owner\",\"kind\":\"cbuf\",\"reg\":0,\"arg_id\":3}");
        snprintf(g_dir, sizeof g_dir, "%s/v2cs%d", tmpl, variant);
        CHECK(mkdir(g_dir, 0700) == 0, "create compute v2 pack directory");
        size_t sizes[2] = { strlen(reflection), sizeof libpack_support_v2_comp_spv };
        const uint8_t *payloads[2] = { (const uint8_t *)reflection, (const uint8_t *)libpack_support_v2_comp_spv };
        struct trec records[2] = {
            { .key = 0xc0c1c2c3c4c5c6c7, .kind = 1, .len = (uint32_t)sizes[0] },
            { .key = 0xc0c1c2c3c4c5c6c7, .kind = 52, .len = (uint32_t)sizes[1] },
        };
        CHECK(mk_pack(records, 2, payloads, sizes, 1) == 0, "compute v2 pack written");
        struct s2a_libpack *cl = NULL;
        CHECK(s2a_libpack_open(&cl, g_dir) == 1 && cl, "open compute v2 pack");
        uint8_t *j = NULL; size_t jl = 0; char why[192] = "";
        int v2_why = -1;
        int rc = cl ? s2a_libpack_compute_v1(cl, key, 1, "h", "c", 32768, NULL, &j, &jl, why, sizeof why, &v2_why) : -1;
        if (variant == SUPPORT_WRONG_OWNER) {
            CHECK(rc == S2A_LIBPACK_REJECT && !j && strstr(why, "binding 23 is owned by support_buffer"),
                  "compute v2 rejects guest uniform ownership of support binding");
            CHECK(v2_why == S2A_LIBPACK_WHY_REFLECT, "descriptor-contract refusal (support binding ownership) → reason REFLECT");
        } else {
            CHECK(rc == 0 && has(j, "\"schema\":\"s2a-direct-program-v2\""), "compute separate sampler produces a v2 program");
            static struct nvn_vk_compute_program parsed;
            int parsed_rc = j ? nvn_vk_program_parse_compute(j, jl, &parsed, why, sizeof why) : -1;
            int support = 0, texture = 0;
            for (int i = 0; !parsed_rc && i < parsed.binding_count; i++) {
                const struct fd_binding *b = &parsed.bindings[i];
                support += b->binding == 23 && b->is_support && b->set == 0 && b->count == 1;
                texture += b->binding == 11 && b->tex_slot == 128 && b->samp_slot == 0;
            }
            if (parsed_rc) fprintf(stderr, "compute v2 support parse: %s\n", why);
            CHECK(parsed_rc == 0 && texture == 1 && support == 1,
                  variant == SUPPORT_LISTED ? "compute v2 explicit support is emitted once" :
                           "compute v2 unlisted support is recovered from SPIR-V");
            if (!parsed_rc) nvn_vk_program_free_compute(&parsed);
        }
        free(j); s2a_libpack_close(cl);
        char path[400]; snprintf(path, sizeof path, "%s/lib.idx", g_dir); unlink(path);
        snprintf(path, sizeof path, "%s/lib.000.pak", g_dir); unlink(path); rmdir(g_dir);
        snprintf(g_dir, sizeof g_dir, "%s", tmpl);
    }

    // 计算段声明了 cp_c0（绑定 35）、_b.json 没列：入口静态不用 → 不进布局、照常出库；入口用到 → 仍拒。
    //   v1（反射只列图像）、v2（反射列分离采样器）两条路各核一遍
    for (int c = 0; c < 4; c++) {
        const int used = c & 1, v2 = c >> 1;
        const uint8_t key[8] = { 0xc0, 0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7 };
        char reflection[512];
        snprintf(reflection, sizeof reflection,
                 "{\"key\":\"c0c1c2c3c4c5c6c7_b\",\"stage\":\"cs\",\"dm_ctl\":\"c0c1c2c3c4c5c6c7\",\"bindings\":["
                 "%s{\"msl_name\":\"cp_i0\",\"kind\":\"img\",\"reg\":0,\"arg_id\":4}]}",
                 v2 ? "{\"msl_name\":\"cp_t_cb196610_1056805A\",\"kind\":\"tex\",\"reg\":128,\"arg_id\":1},"
                      "{\"msl_name\":\"cp_t_cb196610_1056805ASmplr\",\"kind\":\"samp\",\"reg\":0,\"arg_id\":2}," : "");
        // v1 用只写图像的着色器；v2 用带分离采样器的着色器（反射列分离采样器才走 v2）
        const uint32_t *spv = v2 ? (used ? libpack_c0_used_comp_spv : libpack_c0_idle_comp_spv)
                                 : (used ? libpack_c0img_used_comp_spv : libpack_c0img_idle_comp_spv);
        size_t spv_size = v2 ? (used ? sizeof libpack_c0_used_comp_spv : sizeof libpack_c0_idle_comp_spv)
                             : (used ? sizeof libpack_c0img_used_comp_spv : sizeof libpack_c0img_idle_comp_spv);
        snprintf(g_dir, sizeof g_dir, "%s/c0cs%d", tmpl, c);
        CHECK(mkdir(g_dir, 0700) == 0, "create compute c0 pack directory");
        size_t sizes[2] = { strlen(reflection), spv_size };
        const uint8_t *payloads[2] = { (const uint8_t *)reflection, (const uint8_t *)spv };
        struct trec records[2] = {
            { .key = 0xc0c1c2c3c4c5c6c7, .kind = 1, .len = (uint32_t)sizes[0] },
            { .key = 0xc0c1c2c3c4c5c6c7, .kind = 52, .len = (uint32_t)sizes[1] },
        };
        CHECK(mk_pack(records, 2, payloads, sizes, 1) == 0, "compute c0 pack written");
        struct s2a_libpack *cl = NULL;
        CHECK(s2a_libpack_open(&cl, g_dir) == 1 && cl, "open compute c0 pack");
        uint8_t *j = NULL; size_t jl = 0; char why[192] = "";
        int c0_why = -1;
        int rc = cl ? s2a_libpack_compute_v1(cl, key, 1, "h", "c", 32768, NULL, &j, &jl, why, sizeof why, &c0_why) : -1;
        if (used) {
            if (rc != S2A_LIBPACK_REJECT) fprintf(stderr, "c0 used case %d returned %d: %s\n", c, rc, why);
            CHECK(rc == S2A_LIBPACK_REJECT && !j && strstr(why, "binding 35 has no"),
                  v2 ? "compute v2: cp_c0 the entry reads but reflection omits is still rejected" :
                       "compute v1: cp_c0 the entry reads but reflection omits is still rejected");
        } else {
            static struct nvn_vk_compute_program parsed;
            int parsed_rc = rc == 0 && j ? nvn_vk_program_parse_compute(j, jl, &parsed, why, sizeof why) : -1;
            int b35 = 0, b29 = 0;
            for (int i = 0; !parsed_rc && i < parsed.binding_count; i++) {
                b35 += parsed.bindings[i].binding == 35;
                b29 += parsed.bindings[i].binding == 29;
            }
            if (rc || parsed_rc) fprintf(stderr, "c0 idle case %d returned %d / parse %d: %s\n", c, rc, parsed_rc, why);
            CHECK(rc == 0 && parsed_rc == 0 && b29 == 1 && !b35 &&
                  has(j, v2 ? "\"schema\":\"s2a-direct-program-v2\"" : "\"schema\":\"s2a-direct-program-v1\""),
                  v2 ? "compute v2: unused cp_c0 absent from reflection is left out of the layout" :
                       "compute v1: unused cp_c0 absent from reflection is left out of the layout");
            if (!parsed_rc) nvn_vk_program_free_compute(&parsed);
        }
        free(j); s2a_libpack_close(cl);
        char path[400]; snprintf(path, sizeof path, "%s/lib.idx", g_dir); unlink(path);
        snprintf(path, sizeof path, "%s/lib.000.pak", g_dir); unlink(path); rmdir(g_dir);
        snprintf(g_dir, sizeof g_dir, "%s", tmpl);
    }

    // ---- miss：缺席键 / 非 vs、vs+fs、vs+gs+fs 形状 / 缺 spv 的键 ----
    {
        uint8_t keys[6][8] = {{0}};
        uint8_t kv[8] = { 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef };
        uint8_t *j = NULL; size_t jl = 0; char w[192] = "";
        uint64_t m0 = s2a_libpack_misses();
        memcpy(keys[0], kv, 8); keys[1][0] = 0xde; keys[1][1] = 0xad;
        CHECK(s2a_libpack_program_v1(lp, keys, 0x3, NULL, 1, "h", "c", &j, &jl, w, sizeof w) == 1 && !j,
              "fs 键缺席 → MISS（半程序不命中）");
        keys[1][0] = 0xaa; keys[1][1] = 0xbb; keys[1][2] = 0xcc; keys[1][3] = 0xdd;
        keys[1][4] = 0xee; keys[1][5] = 0xff; keys[1][6] = 0x00; keys[1][7] = 0x11;
        CHECK(s2a_libpack_program_v1(lp, keys, 0x3, NULL, 1, "h", "c", &j, &jl, w, sizeof w) == 1,
              "fs 键只有 _b.json 缺 _b.spv → MISS（半程序不命中）");
        CHECK(s2a_libpack_program_v1(lp, keys, 0x2 /* 只有 fs */, NULL, 1, "h", "c", &j, &jl, w, sizeof w) == 1 && !j && strstr(w, "is not a vs"),
              "fs-only 形状（没有 vs）→ MISS 不产半成品");
        memcpy(keys[1], kv, 8);
        CHECK(s2a_libpack_program_v1(lp, keys, 0x5 /* vs|gs */, NULL, 1, "h", "c", &j, &jl, w, sizeof w) == 1,
              "vs|gs 没有 fs（现编也不接这一形）→ MISS 不冒充命中");
        CHECK(s2a_libpack_misses() == m0 + 4, "miss counter +4");
    }

    // The existing VS and FS keys are present. A tessellation stage must make the whole program miss.
    {
        const uint8_t keys[6][8] = {
            {0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef},
            {0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe},
            {0x11}, {0x22},
        };
        const uint32_t vf = NVN_SHADER_STAGE_VERTEX_BIT | NVN_SHADER_STAGE_FRAGMENT_BIT;
        const uint32_t tcs = NVN_SHADER_STAGE_TESS_CONTROL_BIT, tes = NVN_SHADER_STAGE_TESS_EVALUATION_BIT;
        const uint32_t masks[] = {vf | tcs, vf | tes, vf | tcs | tes};
        const uint64_t m0 = s2a_libpack_misses();
        for (size_t i = 0; i < sizeof masks / sizeof masks[0]; i++) {
            uint8_t *j = NULL; size_t jl = 1; char w[192] = "";
            int rc = s2a_libpack_program_v1(lp, keys, masks[i], NULL, 1, "h", "c", &j, &jl, w, sizeof w);
            CHECK(rc == S2A_LIBPACK_MISS && !j && !jl, "tessellation stage → MISS, no partial program");
            free(j);
        }
        CHECK(s2a_libpack_misses() == m0 + 3, "tessellation masks count as three misses");
    }

    // ---- 只有 vs 的程序（0x1，只写深度的绘制）：只取真 vs 一段 + 它的真绑定，不造 fs ----
    // 期望（手算）：vs 键 0123456789abcdef 在夹具库里有 _b.json + _b.spv → HIT；结果的 stages 只有一项 "vs"、没有任何 fs 项
    //   （JSON 里 "fs" 字样一处都没有）；解析口径：allow_vs_only=1 接受（stage[1] 不在），allow_vs_only=0（原 vs+fs 接口）仍拒；
    //   负控：vs 键缺席 → MISS；拿 fs 的键当 vs → REJECT（库里那条 stage 是 ps）；只有 fs（0x2）/ vs|gs（0x5）→ MISS。
    {
        uint8_t keys[6][8] = {{0}};
        const uint8_t kv[8] = { 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef }, kp[8] = { 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe };
        uint8_t *j = NULL; size_t jl = 0; char w[192] = "";
        memcpy(keys[0], kv, 8);
        const uint64_t h0 = s2a_libpack_hits(), m0 = s2a_libpack_misses(), r0 = s2a_libpack_rejects();
        int rc = s2a_libpack_program_v1(lp, keys, 0x1, NULL, 1, "h", "c", &j, &jl, w, sizeof w);
        if (rc != 0) printf("  vs-only: rc=%d why=%s\n", rc, w);
        CHECK(rc == 0 && j, "vs-only：真 vs 键 → HIT");
        CHECK(has(j, "\"kind\":\"graphics\",\"stages\":[{\"stage\":\"vs\",\"spirv\":\"") && !has(j, "\"stage\":\"fs\"") && !has(j, "\"fs\""),
              "vs-only 结果只有 vs 一段，没有造 fs");
        CHECK(has(j, "\"kind\":\"uniform\",\"stage\":\"vs\",\"set\":0,\"binding\":0,\"slot\":3}"), "vs-only 带 vs 的真绑定（cbuf reg 0 → binding 0 slot 3）");
        if (j) {
            struct fd_program p1; char pw[192] = ""; memset(&p1, 0, sizeof p1);
            CHECK(nvn_vk_program_parse_graphics_stages(j, jl, &p1, 1, pw, sizeof pw) == 0 && p1.stage[0].present && !p1.stage[1].present && !p1.stage[2].present,
                  "allow_vs_only=1 解析：只有 vs 一段");
            nvn_vk_program_free(&p1);
            struct fd_program p2; memset(&p2, 0, sizeof p2); pw[0] = 0;
            CHECK(nvn_vk_program_parse_graphics(j, jl, &p2, pw, sizeof pw) != 0, "原 vs+fs 接口（allow_vs_only=0）仍拒只有 vs 的程序");
            nvn_vk_program_free(&p2);
        }
        free(j); j = NULL;
        // 负控：vs 键缺席
        { uint8_t k2[6][8] = {{0}}; k2[0][0] = 0xde; k2[0][1] = 0xad;
          rc = s2a_libpack_program_v1(lp, k2, 0x1, NULL, 1, "h", "c", &j, &jl, w, sizeof w);
          CHECK(rc == 1 && !j && !jl, "vs-only：vs 键缺席 → MISS"); }
        // 负控：错阶段（fs 的键当 vs 取：库里那条 _b.json 的 stage 是 ps）
        { uint8_t k3[6][8] = {{0}}; memcpy(k3[0], kp, 8); w[0] = 0;
          rc = s2a_libpack_program_v1(lp, k3, 0x1, NULL, 1, "h", "c", &j, &jl, w, sizeof w);
          CHECK(rc == -1 && !j && strstr(w, "stage is 'ps' not 'vs'"), "vs-only：拿 fs 键当 vs → REJECT（阶段不符）"); }
        // 负控：别的形状照旧 MISS，不冒充
        w[0] = 0;
        CHECK(s2a_libpack_program_v1(lp, keys, 0x2, NULL, 1, "h", "c", &j, &jl, w, sizeof w) == 1 && !j, "fs-only（0x2）→ MISS");
        CHECK(s2a_libpack_program_v1(lp, keys, 0x5, NULL, 1, "h", "c", &j, &jl, w, sizeof w) == 1 && !j, "vs|gs（0x5）→ MISS");
        CHECK(s2a_libpack_hits() == h0 + 1 && s2a_libpack_rejects() == r0 + 1 && s2a_libpack_misses() == m0 + 3, "vs-only 计数：命中 +1、拒 +1、miss +3");
    }

    // ---- reject：dm_ctl 不符 / spv 头坏 / 记录越界（vs 键是好的，坏在 fs 键——一段坏整个程序 reject）----
    {
        char w[192] = "";
        uint8_t keys[6][8] = {{0}};
        uint8_t kv[8] = { 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef };
        uint8_t kp[8] = { 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe };
        memcpy(keys[0], kv, 8);
        memcpy(keys[1], kp, 8);
        uint8_t *j = NULL; size_t jl = 0;
        // fs 键的 dm_ctl 不符
        const char *bad = "{\"key\":\"1032547698badcfe_b\",\"stage\":\"ps\",\"dm_ctl\":\"ffffffffffffffff\",\"bindings\":[]}";
        struct trec r2[4] = {
            { .key = 0x0123456789abcdef, .kind = 1,  .len = (uint32_t)strlen(VS_JSON) },
            { .key = 0x0123456789abcdef, .kind = 52, .len = sizeof libpack_vert_spv },
            { .key = 0x1032547698badcfe, .kind = 1,  .len = (uint32_t)strlen(bad) },
            { .key = 0x1032547698badcfe, .kind = 52, .len = sizeof libpack_frag_spv },
        };
        const uint8_t *p2[4] = { (const uint8_t *)VS_JSON, libpack_vert_spv, (const uint8_t *)bad, libpack_frag_spv };
        size_t n2[4] = { strlen(VS_JSON), sizeof libpack_vert_spv, strlen(bad), sizeof libpack_frag_spv };
        CHECK(mk_pack(r2, 4, p2, n2, 1) == 0, "dm_ctl-mismatch pack written");
        struct s2a_libpack *l2 = NULL;
        CHECK(s2a_libpack_open(&l2, g_dir) == 1, "open mismatch pack");
        CHECK(s2a_libpack_program_v1(l2, keys, 0x3, NULL, 1, "h", "c", &j, &jl, w, sizeof w) == -1 && !j,
              "fs 段 dm_ctl 不符 → 程序 REJECT 不采纳");
        s2a_libpack_close(l2);

        // fs 键的 spv 头坏（magic 不对）
        uint8_t badspv[20]; memcpy(badspv, libpack_frag_spv, sizeof badspv); badspv[0] = 0xAA;
        struct trec r3[4] = {
            { .key = 0x0123456789abcdef, .kind = 1,  .len = (uint32_t)strlen(VS_JSON) },
            { .key = 0x0123456789abcdef, .kind = 52, .len = sizeof libpack_vert_spv },
            { .key = 0x1032547698badcfe, .kind = 1,  .len = (uint32_t)strlen(PS_JSON) },
            { .key = 0x1032547698badcfe, .kind = 52, .len = sizeof badspv },
        };
        const uint8_t *p3[4] = { (const uint8_t *)VS_JSON, libpack_vert_spv, (const uint8_t *)PS_JSON, badspv };
        size_t n3[4] = { strlen(VS_JSON), sizeof libpack_vert_spv, strlen(PS_JSON), sizeof badspv };
        CHECK(mk_pack(r3, 4, p3, n3, 1) == 0, "bad-spv pack written");
        l2 = NULL;
        CHECK(s2a_libpack_open(&l2, g_dir) == 1, "open bad-spv pack");
        CHECK(s2a_libpack_program_v1(l2, keys, 0x3, NULL, 1, "h", "c", &j, &jl, w, sizeof w) == -1,
              "fs 段 SPIR-V 头坏 → 程序 REJECT");
        s2a_libpack_close(l2);

        // 记录 off+len 越出分片（ssize 只写了真实长度，记录声称更长）
        {
            struct trec r4[1] = { { .key = 0x0123456789abcdef, .kind = 1, .len = 0x7fffffff } };
            const uint8_t *p4[1] = { (const uint8_t *)VS_JSON };
            size_t n4[1] = { strlen(VS_JSON) };
            CHECK(mk_pack(r4, 1, p4, n4, 1) == 0, "overrun pack written");
            l2 = NULL;
            CHECK(s2a_libpack_open(&l2, g_dir) == 1, "open overrun pack");
            uint8_t *b = NULL; size_t n = 0;
            CHECK(s2a_libpack_get(l2, kv, 1, &b, &n, w, sizeof w) == -1 && !b,
                  "记录越出分片 → REJECT（不是按长度盲读）");
            s2a_libpack_close(l2);
        }

        // 尺寸表 ABI 2（离线翻译器认为宿主有贴图尺寸表）：支撑缓冲要 3776 字节，安卓不填表、整块清零 → 着色器走倍率 1 的旧路径。
        // 期望（手算，见 graphics/nvn/gfx/nvn/nvn_size_abi.inc）：2608 + 73 × 16 = 3776；没有这一项的程序仍是缺省 2608；不认识的 ABI 拒收。
        {
            static const char *PS_ABI2 =   // 标准片元夹具 + 缩放访问的贴图与尺寸表 ABI 2（绑定与 .spv 对得上）
                "{\"key\":\"1032547698badcfe_b\",\"stage\":\"ps\",\"dm_ctl\":\"1032547698badcfe\",\"bindings\":["
                "{\"msl_name\":\"fp_c3\",\"kind\":\"cbuf\",\"reg\":0,\"arg_id\":0},"
                "{\"msl_name\":\"fp_t_sep\",\"kind\":\"tex\",\"reg\":128,\"arg_id\":1},"
                "{\"msl_name\":\"fp_i0\",\"kind\":\"img\",\"reg\":2,\"arg_id\":2}],"
                "\"tex_scales\":[[2,\"tex\",1]],\"resolution_scale_abi\":2}";
            static const char *PS_ABI9 =
                "{\"key\":\"1032547698badcfe_b\",\"stage\":\"ps\",\"dm_ctl\":\"1032547698badcfe\",\"bindings\":[],\"resolution_scale_abi\":9}";
            const char *ps[3] = { PS_JSON, PS_ABI2, PS_ABI9 };
            const uint32_t want[3] = { 2608, 3776, 0 };
            for (int t = 0; t < 3; t++) {
                struct trec r5[4] = {
                    { .key = 0x0123456789abcdef, .kind = 1,  .len = (uint32_t)strlen(VS_JSON) },
                    { .key = 0x0123456789abcdef, .kind = 52, .len = sizeof libpack_vert_spv },
                    { .key = 0x1032547698badcfe, .kind = 1,  .len = (uint32_t)strlen(ps[t]) },
                    { .key = 0x1032547698badcfe, .kind = 52, .len = sizeof libpack_frag_spv },
                };
                const uint8_t *p5[4] = { (const uint8_t *)VS_JSON, libpack_vert_spv, (const uint8_t *)ps[t], libpack_frag_spv };
                size_t n5[4] = { strlen(VS_JSON), sizeof libpack_vert_spv, strlen(ps[t]), sizeof libpack_frag_spv };
                CHECK(mk_pack(r5, 4, p5, n5, 1) == 0, "size-abi pack written");
                l2 = NULL;
                CHECK(s2a_libpack_open(&l2, g_dir) == 1, "open size-abi pack");
                j = NULL; jl = 0;
                int rc5 = s2a_libpack_program_v1(l2, keys, 0x3, NULL, 1, "h", "c", &j, &jl, w, sizeof w);
                if (!want[t]) {
                    CHECK(rc5 == -1 && !j, "resolution_scale_abi 9（不认识）→ REJECT");
                } else {
                    CHECK(rc5 == 0 && j, t ? "ABI 2 + tex_scales 程序 → HIT（不再拒收）" : "无尺寸表 ABI 的程序 → HIT");
                    CHECK(t ? has(j, "\"supportLayout\":{\"requiredSize\":3776}") : !has(j, "supportLayout"),
                          t ? "ABI 2 → v1 带 supportLayout.requiredSize 3776" : "无 ABI → v1 不带 supportLayout");
                    struct fd_program p5p; char pw5[192] = ""; memset(&p5p, 0, sizeof p5p);
                    CHECK(nvn_vk_program_parse_graphics(j, jl, &p5p, pw5, sizeof pw5) == 0 && p5p.support_bytes == want[t],
                          t ? "解析后支撑缓冲 3776 字节（2608 + 73×16）" : "解析后支撑缓冲缺省 2608 字节");
                    nvn_vk_program_free(&p5p);
                }
                free(j); j = NULL;
                s2a_libpack_close(l2);
            }
        }
    }

    // ---- .spv 声明的绑定为准（11-14 真机：图形预编全部漏绑 support_buffer，整屏画黑） ----
    // 期望（手算）：片元 .spv 在绑定 52 = 8×6+4 声明 support_buffer、_b.json 不列它 → v1 补一行 program 级 support（解析成 is_support）；
    //   _b.json 自己列了 support（arg 8）→ 不重复补；.spv 的绑定 24 在 _b.json 只有 ubolen 对应 / 完全没有对应 → 整个程序 REJECT。
    {
        static const char *PS_SUP_JSON =
            "{\"key\":\"1032547698badcfe_b\",\"stage\":\"ps\",\"dm_ctl\":\"1032547698badcfe\",\"bindings\":["
            "{\"msl_name\":\"fp_c3\",\"kind\":\"cbuf\",\"reg\":0,\"arg_id\":0}]}";
        static const char *PS_SUP_LISTED_JSON =
            "{\"key\":\"1032547698badcfe_b\",\"stage\":\"ps\",\"dm_ctl\":\"1032547698badcfe\",\"bindings\":["
            "{\"msl_name\":\"fp_c3\",\"kind\":\"cbuf\",\"reg\":0,\"arg_id\":0},"
            "{\"msl_name\":\"support_buffer\",\"kind\":\"support\",\"arg_id\":8}]}";
        static const char *VS_UBOLEN_DECLARED =   // 绑定 24 在 .spv 里有，_b.json 只说它是 ubolen（v1 不出行的宿主表）
            "{\"key\":\"0123456789abcdef_b\",\"stage\":\"vs\",\"dm_ctl\":\"0123456789abcdef\",\"bindings\":["
            "{\"msl_name\":\"vp_c3\",\"kind\":\"cbuf\",\"reg\":0,\"arg_id\":0},"
            "{\"msl_name\":\"vp_s0\",\"kind\":\"sbuf\",\"index\":0,\"reg\":7,\"rw\":true,\"arg_id\":1},"
            "{\"msl_name\":\"vp_t_tcb_8\",\"kind\":\"tex\",\"reg\":5,\"arg_id\":2},"
            "{\"msl_name\":\"gal_ubo_len\",\"kind\":\"ubolen\",\"arg_id\":4}]}";
        static const char *VS_MISSING =           // 绑定 24 在 _b.json 里完全没有
            "{\"key\":\"0123456789abcdef_b\",\"stage\":\"vs\",\"dm_ctl\":\"0123456789abcdef\",\"bindings\":["
            "{\"msl_name\":\"vp_c3\",\"kind\":\"cbuf\",\"reg\":0,\"arg_id\":0},"
            "{\"msl_name\":\"vp_s0\",\"kind\":\"sbuf\",\"index\":0,\"reg\":7,\"rw\":true,\"arg_id\":1},"
            "{\"msl_name\":\"vp_t_tcb_8\",\"kind\":\"tex\",\"reg\":5,\"arg_id\":2}]}";
        static const char *VS_TBLEAD_EXTRA =      // 标准顶点夹具 + 纹素缓冲前导 gal_tbl_*（Metal 加固 spv_tbias 才有，Vulkan 版 .spv 不声明：arg 7 → 绑定 42 不在 .spv 里）
            "{\"key\":\"0123456789abcdef_b\",\"stage\":\"vs\",\"dm_ctl\":\"0123456789abcdef\",\"bindings\":["
            "{\"msl_name\":\"vp_c3\",\"kind\":\"cbuf\",\"reg\":0,\"arg_id\":0},"
            "{\"msl_name\":\"vp_s0\",\"kind\":\"sbuf\",\"index\":0,\"reg\":7,\"rw\":true,\"arg_id\":1},"
            "{\"msl_name\":\"vp_t_tcb_8\",\"kind\":\"tex\",\"reg\":5,\"arg_id\":2},"
            "{\"msl_name\":\"vp_c4\",\"kind\":\"cbuf\",\"reg\":1,\"arg_id\":4},"
            "{\"msl_name\":\"gal_tbl_vp_t_tcb_8\",\"kind\":\"tblead\",\"for\":\"vp_t_tcb_8\",\"arg_id\":7}]}";
        static const char *VS_TBLEAD_DECLARED =   // 绑定 24 在 .spv 里有，_b.json 只说它是 tblead（v1 不出行）：不能当没看见
            "{\"key\":\"0123456789abcdef_b\",\"stage\":\"vs\",\"dm_ctl\":\"0123456789abcdef\",\"bindings\":["
            "{\"msl_name\":\"vp_c3\",\"kind\":\"cbuf\",\"reg\":0,\"arg_id\":0},"
            "{\"msl_name\":\"vp_s0\",\"kind\":\"sbuf\",\"index\":0,\"reg\":7,\"rw\":true,\"arg_id\":1},"
            "{\"msl_name\":\"vp_t_tcb_8\",\"kind\":\"tex\",\"reg\":5,\"arg_id\":2},"
            "{\"msl_name\":\"gal_tbl_vp_t_tcb_8\",\"kind\":\"tblead\",\"for\":\"vp_t_tcb_8\",\"arg_id\":4}]}";
        struct { const char *vs, *ps; const uint8_t *fspv; size_t fn; int want; const char *what; } cs[6] = {
            { VS_JSON, PS_SUP_JSON, libpack_support_frag_spv, sizeof libpack_support_frag_spv, 0, "_b.json 不列 support" },
            { VS_JSON, PS_SUP_LISTED_JSON, libpack_support_frag_spv, sizeof libpack_support_frag_spv, 0, "_b.json 自己列了 support" },
            { VS_UBOLEN_DECLARED, PS_SUP_JSON, libpack_support_frag_spv, sizeof libpack_support_frag_spv, -1, "绑定 24 只有 ubolen 对应" },
            { VS_MISSING, PS_SUP_JSON, libpack_support_frag_spv, sizeof libpack_support_frag_spv, -1, "绑定 24 在 _b.json 里没有" },
            { VS_TBLEAD_EXTRA, PS_SUP_JSON, libpack_support_frag_spv, sizeof libpack_support_frag_spv, 0, "_b.json 多一条 .spv 不声明的 tblead → 不出行、整份 HIT" },
            { VS_TBLEAD_DECLARED, PS_SUP_JSON, libpack_support_frag_spv, sizeof libpack_support_frag_spv, -1, "绑定 24 只有 tblead 对应 → REJECT" },
        };
        uint8_t keys[6][8] = {{0}};
        const uint8_t kv[8] = { 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef }, kp[8] = { 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe };
        memcpy(keys[0], kv, 8); memcpy(keys[1], kp, 8);
        for (int t = 0; t < 6; t++) {
            snprintf(g_dir, sizeof g_dir, "%s/sup%d", tmpl, t);
            CHECK(mkdir(g_dir, 0700) == 0, "create support pack directory");
            struct trec r[4] = {
                { .key = 0x0123456789abcdef, .kind = 1,  .len = (uint32_t)strlen(cs[t].vs) },
                { .key = 0x0123456789abcdef, .kind = 52, .len = sizeof libpack_vert_spv },
                { .key = 0x1032547698badcfe, .kind = 1,  .len = (uint32_t)strlen(cs[t].ps) },
                { .key = 0x1032547698badcfe, .kind = 52, .len = (uint32_t)cs[t].fn },
            };
            const uint8_t *pl2[4] = { (const uint8_t *)cs[t].vs, libpack_vert_spv, (const uint8_t *)cs[t].ps, cs[t].fspv };
            size_t n2[4] = { strlen(cs[t].vs), sizeof libpack_vert_spv, strlen(cs[t].ps), cs[t].fn };
            CHECK(mk_pack(r, 4, pl2, n2, 1) == 0, "support pack written");
            struct s2a_libpack *sl = NULL;
            CHECK(s2a_libpack_open(&sl, g_dir) == 1, "open support pack");
            uint8_t *j = NULL; size_t jl = 0; char w[192] = "";
            int rc = s2a_libpack_program_v1(sl, keys, 0x3, NULL, 1, "h", "c", &j, &jl, w, sizeof w);
            if (cs[t].want) {
                CHECK(rc == -1 && !j, cs[t].what);
            } else {
                const char *sup = "\"kind\":\"support\",\"stage\":\"program\",\"set\":0,\"binding\":52}";
                const char *a = j ? strstr((const char *)j, sup) : NULL;
                CHECK(rc == 0 && a && !strstr(a + 1, sup), cs[t].what);   // 恰好一行
                struct fd_program p; char pw[192] = ""; memset(&p, 0, sizeof p);
                int found = 0;
                if (j && nvn_vk_program_parse_graphics(j, jl, &p, pw, sizeof pw) == 0)
                    for (int i = 0; i < p.binding_count; i++) if (p.bindings[i].binding == 52 && p.bindings[i].is_support) found++;
                CHECK(found == 1, "解析后绑定 52 是 program 级支撑缓冲（恰好一个）");
                nvn_vk_program_free(&p);
            }
            free(j); s2a_libpack_close(sl);
        }
        snprintf(g_dir, sizeof g_dir, "%s", tmpl);
    }

    // ---- 计算键：合成 kind "compute" 的 v1，过 nvn_vk_program_parse_compute，绑定号与槽按手算 ----
    {
        snprintf(g_dir, sizeof g_dir, "%s/cs", tmpl);
        CHECK(mkdir(g_dir, 0700) == 0, "create compute pack directory");
        struct trec rc4[6] = {
            { .key = 0xc0c1c2c3c4c5c6c7, .kind = 1,  .len = (uint32_t)strlen(CS_JSON) },
            { .key = 0xc0c1c2c3c4c5c6c7, .kind = 52, .len = sizeof CS_SPV },
            { .key = 0xd0d1d2d3d4d5d6d7, .kind = 1,  .len = (uint32_t)strlen(CS_GMEM_JSON) },
            { .key = 0xd0d1d2d3d4d5d6d7, .kind = 52, .len = sizeof CS_SPV },
            { .key = 0xe0e1e2e3e4e5e6e7, .kind = 1,  .len = (uint32_t)strlen(CS_PUSH_JSON) },
            { .key = 0xe0e1e2e3e4e5e6e7, .kind = 52, .len = sizeof CS_SPV },
        };
        const uint8_t *pc[6] = { (const uint8_t *)CS_JSON, (const uint8_t *)CS_SPV, (const uint8_t *)CS_GMEM_JSON, (const uint8_t *)CS_SPV,
                                 (const uint8_t *)CS_PUSH_JSON, (const uint8_t *)CS_SPV };
        size_t nc[6] = { strlen(CS_JSON), sizeof CS_SPV, strlen(CS_GMEM_JSON), sizeof CS_SPV, strlen(CS_PUSH_JSON), sizeof CS_SPV };
        CHECK(mk_pack(rc4, 6, pc, nc, 1) == 0, "compute pack written");
        struct s2a_libpack *cl = NULL;
        CHECK(s2a_libpack_open(&cl, g_dir) == 1 && cl, "open compute pack");
        const uint8_t kc[8] = { 0xc0, 0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7 };
        uint8_t *j = NULL; size_t jl = 0; char w[192] = "";
        uint64_t h0 = s2a_libpack_hits();
        int hit_why = -1;
        int rc = cl ? s2a_libpack_compute_v1(cl, kc, 1, "h", "c", 32768, NULL, &j, &jl, w, sizeof w, &hit_why) : -9;
        CHECK(rc == 0 && j && jl == strlen((const char *)j), "cs key → HIT");
        CHECK(hit_why == S2A_LIBPACK_WHY_NONE, "hit carries reason NONE");
        CHECK(s2a_libpack_hits() == h0 + 1, "compute hit counter +1");
        CHECK(has(j, "\"kind\":\"compute\"") && has(j, "\"hasUnalignedStorageBuffer\":false")
              && has(j, "\"c0Reads\":null") && has(j, "\"supportReads\":null")
              && has(j, "\"supportLayout\":{\"requiredSize\":2608}"), "compute 顶层四事实：false / null / null / 2608");
        // 手算：binding = arg×6+5 → 5,11,17,23,29,35,(41 半边不出),47,(53 ubolen 不出)
        CHECK(has(j, "\"kind\":\"uniform\",\"stage\":\"cs\",\"set\":0,\"binding\":5,\"count\":1,\"slot\":0}"), "drvcb bank0 → uniform b5 slot0");
        CHECK(has(j, "\"kind\":\"uniform\",\"stage\":\"cs\",\"set\":0,\"binding\":11,\"count\":1,\"slot\":4}"), "cbuf reg1 → uniform b11 slot4");
        CHECK(has(j, "\"binding\":17,\"count\":1,\"cbSlot\":0,\"cbOffset\":816,\"nvnSlot\":2,\"rw\":true"), "sbuf reg2 → b17 c0+0x330(816) nvnSlot2 rw");
        CHECK(has(j, "\"binding\":23,\"count\":1,\"cbSlot\":4,\"cbOffset\":32,\"uboSlot\":1,\"uboOffset\":32,\"rw\":false"), "sbuf_ubo reg1 off32 → b23 c4+32");
        CHECK(has(j, "\"binding\":29,\"count\":1,\"cbSlot\":0,\"cbOffset\":576,\"uboPtr\":3,\"rw\":true"), "ubo_ptr reg3 → b29 c0+0x240(576)");
        CHECK(has(j, "\"kind\":\"texture\",\"stage\":\"cs\",\"set\":0,\"binding\":35,\"count\":1,\"slot\":16}"), "tex reg4 → b35 slot 8+4×2=16");
        CHECK(has(j, "\"kind\":\"support\",\"stage\":\"program\",\"set\":0,\"binding\":47,\"count\":1}"), "support → b47 program");
        CHECK(!has(j, "\"binding\":41") && !has(j, "\"binding\":53"), "采样器半边 / ubolen 不出行");
        {
            static struct nvn_vk_compute_program cp; char pw[192] = "";
            int prc = j ? nvn_vk_program_parse_compute(j, jl, &cp, pw, sizeof pw) : -9;
            if (prc) printf("  parse_compute: %s\n", pw);
            CHECK(prc == 0, "合成计算 v1 过 nvn_vk_program_parse_compute");
            CHECK(cp.binding_count == 7, "9 条反射 -1 半边 -1 ubolen = 7 条");
            CHECK(cp.c0_reads_unknown == 1 && cp.support_reads_unknown == 1 && !cp.has_unaligned_storage_buffer
                  && cp.support_bytes == 2608 && cp.stage.present && cp.stage.spirv_bytes == sizeof CS_SPV,
                  "解析：c0/support 读集未知、对齐 false、support 2608、cs 段在");
            int seen = 0;
            for (int i = 0; i < cp.binding_count; i++) {
                const struct fd_binding *b = &cp.bindings[i]; const struct nvn_vk_compute_storage *sg = &cp.storage[i];
                if (b->binding == 5 && b->kind == 0 && b->slot == 0 && !b->is_support) seen |= 1;
                if (b->binding == 11 && b->kind == 0 && b->slot == 4 && b->ubo_slot == 1) seen |= 2;
                if (b->binding == 17 && b->kind == 1 && sg->mapping == NVK_STORAGE_NVN && sg->index == 2 && sg->writable) seen |= 4;
                if (b->binding == 23 && b->kind == 1 && sg->mapping == NVK_STORAGE_UBO_ADDRESS && sg->index == 1 && sg->offset == 32 && !sg->writable) seen |= 8;
                if (b->binding == 29 && b->kind == 1 && sg->mapping == NVK_STORAGE_UBO_PTR && sg->index == 3 && sg->writable) seen |= 16;
                if (b->binding == 35 && b->kind == 2 && b->tex_slot == 4 && !b->texel_buffer) seen |= 32;
                if (b->binding == 47 && b->is_support && b->stage_idx == -1) seen |= 64;
            }
            CHECK(seen == 127, "解析后七条逐条：c0 槽0 / ubo1 / NVN 存储槽2 / UBO 内指针 c4+32 / UBO 本体 3 / 纹理槽4 / support");
            nvn_vk_program_free_compute(&cp);
        }
        free(j); j = NULL;
        // 拿不到 guest 映射的存储（gmem_map）出库即拒：不产 slot -1 死绑定让解析器再拒（#1774）
        const uint8_t kg[8] = { 0xd0, 0xd1, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7 };
        const uint64_t rg0 = s2a_libpack_rejects();
        int gm_why = -1;
        rc = cl ? s2a_libpack_compute_v1(cl, kg, 1, "h", "c", 32768, NULL, &j, &jl, w, sizeof w, &gm_why) : -9;
        CHECK(rc == -1 && !j && strstr(w, "no consumable guest source") && strstr(w, "gmem_map"),
              "gmem_map 存储无 guest 映射 → REJECT（不产 slot -1 死绑定）");
        CHECK(gm_why == S2A_LIBPACK_WHY_OTHER, "unmappable binding kind → reason OTHER, not reflection and not shared memory");
        CHECK(s2a_libpack_rejects() == rg0 + 1, "dead binding reject counted +1");
        {   // 只要绑定表（reflect_only，张量核网络顶替）：模块不执行，无来源的存储绑定不出行、不整份拒（12-07 真机网络 8 键全卡在这）
            const struct s2a_libpack_gfx refl = { .reflect_only = 1 };
            uint8_t *rj = NULL; size_t rjl = 0; char rw2[256] = ""; int rwhy = -1;
            rc = cl ? s2a_libpack_compute_v1(cl, kg, 1, "h", "c", 32768, &refl, &rj, &rjl, rw2, sizeof rw2, &rwhy) : -9;
            if (rc) printf("  reflect_only gmem_map: rc=%d why=%s\n", rc, rw2);
            CHECK(rc == 0 && rj && has(rj, "\"kind\":\"compute\"") && !has(rj, "\"kind\":\"storage\""),
                  "reflect_only: gmem_map 无来源存储 → HIT，绑定表里不出这一行");
            static struct nvn_vk_compute_program cp2; char pw2[192] = "";
            const int prc2 = rj ? nvn_vk_program_parse_compute(rj, rjl, &cp2, pw2, sizeof pw2) : -9;
            if (prc2) printf("  reflect_only parse_compute: %s\n", pw2);
            CHECK(prc2 == 0,
                  "reflect_only 结果能被计算合同解析（设备端 build_compute 同一解析器）");
            if (!prc2) nvn_vk_program_free_compute(&cp2);
            free(rj);
        }
        {   // 推常量槽：drvcb bank 24 → uniform slot 24（手算：arg 0 → binding 0×6+5 = 5），过计算合同、槽号原样
            const uint8_t kp[8] = { 0xe0, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7 };
            uint8_t *pj = NULL; size_t pjl = 0; char pw3[256] = ""; int pwhy = -1;
            rc = cl ? s2a_libpack_compute_v1(cl, kp, 1, "h", "c", 32768, NULL, &pj, &pjl, pw3, sizeof pw3, &pwhy) : -9;
            if (rc) printf("  push drvcb 24: rc=%d why=%s\n", rc, pw3);
            CHECK(rc == 0 && has(pj, "\"kind\":\"uniform\",\"stage\":\"cs\",\"set\":0,\"binding\":5,\"count\":1,\"slot\":24"),
                  "drvcb bank 24（NVN2 推常量槽 0）→ uniform b5 slot 24");
            static struct nvn_vk_compute_program cp3; char pe[192] = "";
            const int prc3 = pj ? nvn_vk_program_parse_compute(pj, pjl, &cp3, pe, sizeof pe) : -9;
            if (prc3) printf("  push parse_compute: %s\n", pe);
            CHECK(prc3 == 0 && cp3.binding_count == 1 && cp3.bindings[0].slot == 24 && cp3.bindings[0].kind == 0,
                  "推常量槽结果过计算合同：uniform 槽 24（layout_ent 映 NVN_RB_PUSH 槽 0）");
            if (!prc3) nvn_vk_program_free_compute(&cp3);
            free(pj);
        }
        s2a_libpack_close(cl); cl = NULL;
        // .spv 声明 support_buffer、_b.json 不列 → 照图形口径按 .spv 补出 program 级 support 行（计算带 count 1），解析成 is_support；
        //   修前计算程序不补，后端描述符布局缺这个绑定（.spv 用到的绑定不在布局里）
        {
            struct trec rs[2] = {
                { .key = 0xe0e1e2e3e4e5e6e7, .kind = 1,  .len = (uint32_t)strlen(CS_NOSUP_JSON) },
                { .key = 0xe0e1e2e3e4e5e6e7, .kind = 52, .len = sizeof CS_SUP_SPV },
            };
            const uint8_t *ps[2] = { (const uint8_t *)CS_NOSUP_JSON, (const uint8_t *)CS_SUP_SPV };
            size_t ns[2] = { strlen(CS_NOSUP_JSON), sizeof CS_SUP_SPV };
            CHECK(mk_pack(rs, 2, ps, ns, 1) == 0, "compute support-from-spv pack written");
            CHECK(s2a_libpack_open(&cl, g_dir) == 1 && cl, "open compute support-from-spv pack");
            const uint8_t ke[8] = { 0xe0, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7 };
            rc = cl ? s2a_libpack_compute_v1(cl, ke, 1, "h", "c", 32768, NULL, &j, &jl, w, sizeof w, NULL) : -9;
            if (rc) printf("  compute_v1: %s\n", w);
            CHECK(rc == 0 && has(j, "\"kind\":\"support\",\"stage\":\"program\",\"set\":0,\"binding\":47,\"count\":1}"),
                  ".spv 声明 support_buffer b47、_b.json 不列 → 补出 support b47 count 1");
            static struct nvn_vk_compute_program cp; char pw[192] = "";
            int prc = j ? nvn_vk_program_parse_compute(j, jl, &cp, pw, sizeof pw) : -9;
            if (prc) printf("  parse_compute: %s\n", pw);
            int sup = 0;
            for (int i = 0; !prc && i < cp.binding_count; i++) sup += cp.bindings[i].binding == 47 && cp.bindings[i].is_support;
            CHECK(prc == 0 && sup == 1 && cp.support_reads_unknown == 1, "解析：b47 is_support 恰一条、读集未知（运行时整块填恒等值）");
            if (!prc) nvn_vk_program_free_compute(&cp);
            free(j); j = NULL;
            s2a_libpack_close(cl); cl = NULL;
            CHECK(mk_pack(rc4, 4, pc, nc, 1) == 0, "compute pack rewritten");
            CHECK(s2a_libpack_open(&cl, g_dir) == 1 && cl, "reopen compute pack");
        }
        // 能力核接进取库：模块真用 64 位浮点 → 整个计算程序 REJECT（调用方退回现编），原因带 Float64
        {
            struct trec rf[2] = {
                { .key = 0xf0f1f2f3f4f5f6f7, .kind = 1,  .len = (uint32_t)strlen(CS_F64_JSON) },
                { .key = 0xf0f1f2f3f4f5f6f7, .kind = 52, .len = sizeof CAP_F64_SPV },
            };
            const uint8_t *pf[2] = { (const uint8_t *)CS_F64_JSON, (const uint8_t *)CAP_F64_SPV };
            size_t nf[2] = { strlen(CS_F64_JSON), sizeof CAP_F64_SPV };
            s2a_libpack_close(cl); cl = NULL;
            CHECK(mk_pack(rf, 2, pf, nf, 1) == 0, "compute float64 pack written");
            CHECK(s2a_libpack_open(&cl, g_dir) == 1 && cl, "open compute float64 pack");
            const uint8_t kf[8] = { 0xf0, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7 };
            w[0] = 0;
            const uint64_t rj0 = s2a_libpack_rejects();
            int f64_why = -1;
            rc = cl ? s2a_libpack_compute_v1(cl, kf, 1, "h", "c", 32768, NULL, &j, &jl, w, sizeof w, &f64_why) : -9;
            CHECK(rc == -1 && !j && strstr(w, "fp64_type_used") && strstr(w, "Float64"), "模块用 OpTypeFloat 64 → 计算程序 REJECT（退回现编），原因 fp64_type_used");
            CHECK(f64_why == S2A_LIBPACK_WHY_REFLECT, "SPIR-V capability refusal → reason REFLECT");
            CHECK(s2a_libpack_rejects() == rj0 + 1, "能力核拒收走库拒收计数 +1");
            // 只要绑定表（reflect_only）：模块不执行，能力核不核 → 同一份记录 HIT
            const struct s2a_libpack_gfx refl = { .reflect_only = 1 };
            rc = cl ? s2a_libpack_compute_v1(cl, kf, 1, "h", "c", 32768, &refl, &j, &jl, w, sizeof w, NULL) : -9;
            if (rc) printf("  reflect_only caps: rc=%d why=%s\n", rc, w);
            CHECK(rc == 0 && j && has(j, "\"kind\":\"compute\""), "reflect_only: Float64 module still HIT (capability check skipped)");
            free(j); j = NULL;
            s2a_libpack_close(cl); cl = NULL;
            CHECK(mk_pack(rc4, 4, pc, nc, 1) == 0, "compute pack rewritten after float64 case");
            CHECK(s2a_libpack_open(&cl, g_dir) == 1 && cl, "reopen compute pack after float64 case");
        }
        // 负控：拿图形键（stage vs）当计算键 → REJECT；缺席键 → MISS
        uint64_t r0 = s2a_libpack_rejects(), m0 = s2a_libpack_misses();
        const uint8_t ka[8] = { 0xde, 0xad, 0xbe, 0xef, 0x00, 0x11, 0x22, 0x33 };
        int miss_why = -1;
        CHECK(cl && s2a_libpack_compute_v1(cl, ka, 1, "h", "c", 32768, NULL, &j, &jl, w, sizeof w, &miss_why) == 1 && !j, "缺席 cs 键 → MISS");
        CHECK(miss_why == S2A_LIBPACK_WHY_NONE, "a miss carries reason NONE");
        CHECK(s2a_libpack_misses() == m0 + 1, "compute miss counter +1");
        s2a_libpack_close(cl);
        const uint8_t kv[8] = { 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef };
        // 用自带一份 vs json+spv 的新容器（前面 reject 段已把顶层目录的 lib.idx 改写过）
        snprintf(g_dir, sizeof g_dir, "%s/cs", tmpl);
        struct trec rv[2] = {
            { .key = 0x0123456789abcdef, .kind = 1,  .len = (uint32_t)strlen(VS_JSON) },
            { .key = 0x0123456789abcdef, .kind = 52, .len = sizeof libpack_vert_spv },
        };
        const uint8_t *pv[2] = { (const uint8_t *)VS_JSON, libpack_vert_spv };
        size_t nv[2] = { strlen(VS_JSON), sizeof libpack_vert_spv };
        CHECK(mk_pack(rv, 2, pv, nv, 1) == 0, "vs-only pack written");
        cl = NULL; w[0] = 0;
        CHECK(s2a_libpack_open(&cl, g_dir) == 1 && s2a_libpack_compute_v1(cl, kv, 1, "h", "c", 32768, NULL, &j, &jl, w, sizeof w, NULL) == -1 && !j
              && strstr(w, "stage is 'vs' not 'cs'"), "vs 键当 cs 取 → stage 不符 REJECT");
        s2a_libpack_close(cl);
        CHECK(s2a_libpack_rejects() == r0 + 1, "compute reject counter +1");
        char path[400]; snprintf(path, sizeof path, "%s/cs/lib.idx", tmpl); unlink(path);
        snprintf(path, sizeof path, "%s/cs/lib.000.pak", tmpl); unlink(path);
        snprintf(path, sizeof path, "%s/cs", tmpl); rmdir(path);
        snprintf(g_dir, sizeof g_dir, "%s", tmpl);
    }

    // ---- 死绑定出库即拒（#1774：不再产 slot -1 绑定让消费端再拒一遍）----
    {
        snprintf(g_dir, sizeof g_dir, "%s/dead", tmpl);
        CHECK(mkdir(g_dir, 0700) == 0, "create dead-binding pack directory");
        static const char *CS_TEX36 =   // tex reg36：图像表同址区 32..39 → c2 字 72+2×(36−32)=80，出库给槽（正样）
            "{\"key\":\"0808080808080808_b\",\"stage\":\"cs\",\"dm_ctl\":\"0808080808080808\",\"bindings\":["
            "{\"msl_name\":\"cp_t36\",\"kind\":\"tex\",\"reg\":36,\"arg_id\":0}]}";
        static const char *CS_TEX40 =   // tex reg40：贴图槽域出界——32..39 已接入，40..127 仍无映射拒收
            "{\"key\":\"0101010101010101_b\",\"stage\":\"cs\",\"dm_ctl\":\"0101010101010101\",\"bindings\":["
            "{\"msl_name\":\"cp_t40\",\"kind\":\"tex\",\"reg\":40,\"arg_id\":0}]}";
        static const char *CS_TEX64 =   // tex reg64：c2 无对应字——修前出 wrap 垃圾槽（compute guest slot invalid）
            "{\"key\":\"0202020202020202_b\",\"stage\":\"cs\",\"dm_ctl\":\"0202020202020202\",\"bindings\":["
            "{\"msl_name\":\"cp_t64\",\"kind\":\"tex\",\"reg\":64,\"arg_id\":0}]}";
        static const char *CS_TEX256 =  // tex reg256：出分离贴图表域
            "{\"key\":\"0303030303030303_b\",\"stage\":\"cs\",\"dm_ctl\":\"0303030303030303\",\"bindings\":["
            "{\"msl_name\":\"cp_t256\",\"kind\":\"tex\",\"reg\":256,\"arg_id\":0}]}";
        static const char *CS_TEXPOOL = // tex_pool：v1 不产池绑定字段
            "{\"key\":\"0404040404040404_b\",\"stage\":\"cs\",\"dm_ctl\":\"0404040404040404\",\"bindings\":["
            "{\"msl_name\":\"cp_pool\",\"kind\":\"tex_pool\",\"reg\":4,\"arg_id\":0}]}";
        static const char *CS_IMG9 =    // img reg9：NVN 图像槽只 0..7
            "{\"key\":\"0505050505050505_b\",\"stage\":\"cs\",\"dm_ctl\":\"0505050505050505\",\"bindings\":["
            "{\"msl_name\":\"cp_i9\",\"kind\":\"img\",\"reg\":9,\"arg_id\":0}]}";
        static const char *CS_SBUF16 =  // sbuf reg16：存储槽只 0..15
            "{\"key\":\"0606060606060606_b\",\"stage\":\"cs\",\"dm_ctl\":\"0606060606060606\",\"bindings\":["
            "{\"msl_name\":\"cp_s16\",\"kind\":\"sbuf\",\"reg\":16,\"rw\":true,\"arg_id\":0}]}";
        static const char *CS_DRVCB3 =  // drvcb bank3：非 c0/c2 的驱动常量段无 guest 槽
            "{\"key\":\"0707070707070707_b\",\"stage\":\"cs\",\"dm_ctl\":\"0707070707070707\",\"bindings\":["
            "{\"msl_name\":\"cp_cb3\",\"kind\":\"drvcb\",\"bank\":3,\"arg_id\":0}]}";
        const char *CS_JSONS[8] = { CS_TEX40, CS_TEX64, CS_TEX256, CS_TEXPOOL, CS_IMG9, CS_SBUF16, CS_DRVCB3, CS_TEX36 };
        struct trec rd[16];
        const uint8_t *pd[16]; size_t nd[16];
        for (int i = 0; i < 8; i++) {
            uint64_t k = (uint64_t)(i + 1) * 0x0101010101010101ULL;
            rd[i * 2]     = (struct trec){ .key = k, .kind = 1,  .len = (uint32_t)strlen(CS_JSONS[i]) };
            rd[i * 2 + 1] = (struct trec){ .key = k, .kind = 52, .len = sizeof CS_SPV };
            pd[i * 2] = (const uint8_t *)CS_JSONS[i]; nd[i * 2] = strlen(CS_JSONS[i]);
            pd[i * 2 + 1] = (const uint8_t *)CS_SPV;  nd[i * 2 + 1] = sizeof CS_SPV;
        }
        CHECK(mk_pack(rd, 16, pd, nd, 1) == 0, "dead-binding pack written");
        struct s2a_libpack *dl = NULL;
        CHECK(s2a_libpack_open(&dl, g_dir) == 1 && dl, "open dead-binding pack");
        for (int i = 0; i < 7; i++) {
            uint64_t k64 = (uint64_t)(i + 1) * 0x0101010101010101ULL;
            uint8_t k[8]; memcpy(k, &k64, 8);
            uint8_t *j = NULL; size_t jl = 0; char w[192] = "";
            int rc = dl ? s2a_libpack_compute_v1(dl, k, 1, "h", "c", 32768, NULL, &j, &jl, w, sizeof w, NULL) : -9;
            if (!(rc == -1 && !j && strstr(w, "no consumable guest source"))) printf("  dead binding %d: rc=%d why=%s\n", i, rc, w);
            CHECK(rc == -1 && !j && strstr(w, "no consumable guest source"), "dead binding → REJECT with named reason");
            free(j);
        }
        {   // 正样：第 8 键 CS_TEX36——tex reg36 落图像表同址区 32..39 → c2 字 72+2×(36−32)=80，出库给槽不拒
            uint64_t k64 = 8 * 0x0101010101010101ULL;
            uint8_t k[8]; memcpy(k, &k64, 8);
            uint8_t *j = NULL; size_t jl = 0; char w[192] = "";
            int rc = dl ? s2a_libpack_compute_v1(dl, k, 1, "h", "c", 32768, NULL, &j, &jl, w, sizeof w, NULL) : -9;
            if (rc != 0) printf("  tex36: rc=%d why=%s\n", rc, w);
            CHECK(rc == 0 && j && has(j, "\"kind\":\"texture\",\"stage\":\"cs\",\"set\":0,\"binding\":5,\"count\":1,\"slot\":80}"),
                  "tex reg36 → b5 slot 72+2×4=80");
            free(j);
        }
        s2a_libpack_close(dl);
        // 图形侧：drvcb bank 3（图形只映射 bank 0 / 2）与 img reg≥8 同样出库即拒——用 vs 塞死绑定 + 正常 fs 的程序对验证整程序 REJECT
        static const char *VS_DRVCB_JSON =
            "{\"key\":\"0123456789abcdef_b\",\"stage\":\"vs\",\"dm_ctl\":\"0123456789abcdef\",\"bindings\":["
            "{\"msl_name\":\"vp_c3\",\"kind\":\"cbuf\",\"reg\":0,\"arg_id\":0},"
            "{\"msl_name\":\"vp_cb\",\"kind\":\"drvcb\",\"bank\":3,\"arg_id\":1},"
            "{\"msl_name\":\"vp_t0\",\"kind\":\"tex\",\"reg\":0,\"arg_id\":2},"
            "{\"msl_name\":\"vp_c4\",\"kind\":\"cbuf\",\"reg\":1,\"arg_id\":4}]}";   // 绑定 12/24 各有覆盖——死点只剩 drvcb bank 3
        static const char *VS_IMG9_JSON =
            "{\"key\":\"0123456789abcdef_b\",\"stage\":\"vs\",\"dm_ctl\":\"0123456789abcdef\",\"bindings\":["
            "{\"msl_name\":\"vp_c3\",\"kind\":\"cbuf\",\"reg\":0,\"arg_id\":0},"
            "{\"msl_name\":\"vp_i9\",\"kind\":\"img\",\"reg\":9,\"arg_id\":1},"
            "{\"msl_name\":\"vp_t0\",\"kind\":\"tex\",\"reg\":0,\"arg_id\":2},"
            "{\"msl_name\":\"vp_c4\",\"kind\":\"cbuf\",\"reg\":1,\"arg_id\":4}]}";
        const char *gvs[2] = { VS_DRVCB_JSON, VS_IMG9_JSON };
        uint8_t gkeys[6][8] = {{0}};
        const uint8_t gkv[8] = { 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef }, gkp[8] = { 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe };
        memcpy(gkeys[0], gkv, 8); memcpy(gkeys[1], gkp, 8);
        for (int t = 0; t < 2; t++) {
            struct trec rg[4] = {
                { .key = 0x0123456789abcdef, .kind = 1,  .len = (uint32_t)strlen(gvs[t]) },
                { .key = 0x0123456789abcdef, .kind = 52, .len = sizeof libpack_vert_spv },
                { .key = 0x1032547698badcfe, .kind = 1,  .len = (uint32_t)strlen(PS_JSON) },
                { .key = 0x1032547698badcfe, .kind = 52, .len = sizeof libpack_frag_spv },
            };
            const uint8_t *pg[4] = { (const uint8_t *)gvs[t], libpack_vert_spv, (const uint8_t *)PS_JSON, libpack_frag_spv };
            size_t ng[4] = { strlen(gvs[t]), sizeof libpack_vert_spv, strlen(PS_JSON), sizeof libpack_frag_spv };
            CHECK(mk_pack(rg, 4, pg, ng, 1) == 0, "graphics dead-binding pack written");
            dl = NULL; char w[192] = ""; uint8_t *j = NULL; size_t jl = 0;
            CHECK(s2a_libpack_open(&dl, g_dir) == 1, "open graphics dead pack");
            int rc = dl ? s2a_libpack_program_v1(dl, gkeys, 0x3, NULL, 1, "h", "c", &j, &jl, w, sizeof w) : -9;
            if (!(rc == -1 && !j && strstr(w, "no consumable guest source"))) printf("  graphics dead binding %d: rc=%d why=%s\n", t, rc, w);
            CHECK(rc == -1 && !j && strstr(w, "no consumable guest source"), "graphics dead binding → REJECT");
            free(j); s2a_libpack_close(dl);
        }
        char path[400]; snprintf(path, sizeof path, "%s/lib.idx", g_dir); unlink(path);
        snprintf(path, sizeof path, "%s/lib.000.pak", g_dir); unlink(path); rmdir(g_dir);
        snprintf(g_dir, sizeof g_dir, "%s", tmpl);
    }

    // ---- 图形 c0 驱动常量段（drvcb bank 0）：_b.json 出处（bank 0）+ .spv 证实（同一绑定号是 set 0 的 Uniform Block）才映射成 slot 0（消费端 NVN_RB_DRV0）----
    // 期望（手算）：fp_c0 arg_id 3 → 绑定 3×6+4 = 22；vp_c0 arg_id 1 → 绑定 1×6+0 = 6。
    //   正例：出 {kind uniform, stage fs, binding 22, slot 0}，解析后 slot 0、非 support。
    //   bank 2（驱动句柄表 c2 当常量缓冲读）同口径：出 slot 2（消费端 NVN_RB_DRV2）。
    //   负控：bank 3（图形只映射 bank 0 / 2）→ REJECT「no consumable guest source」；arg_id 4（绑定 28，.spv 没有）、
    //   StorageBuffer 存储类、BufferBlock（非 Block）、描述符集 1、同一绑定号两个变量 → REJECT「not a set 0 Uniform Block」；都不出半个程序。
    {
        snprintf(g_dir, sizeof g_dir, "%s/c0", tmpl);
        CHECK(mkdir(g_dir, 0700) == 0, "create graphics c0 pack directory");
        test_pool_arrays();
    test_cube_pool_arrays();
    test_multi_pool_arrays();
    test_compute_pool_arrays(tmpl);
        static const char *PS_C0_FMT =
            "{\"key\":\"1032547698badcfe_b\",\"stage\":\"ps\",\"dm_ctl\":\"1032547698badcfe\",\"bindings\":["
            "{\"msl_name\":\"fp_c%u\",\"kind\":\"drvcb\",\"bank\":%u,\"arg_id\":%u}]}";
        static const char *VS_C0_JSON =
            "{\"key\":\"0123456789abcdef_b\",\"stage\":\"vs\",\"dm_ctl\":\"0123456789abcdef\",\"bindings\":["
            "{\"msl_name\":\"vp_c0\",\"kind\":\"drvcb\",\"bank\":0,\"arg_id\":1}]}";
        char ps[512];
        uint8_t *j = NULL; size_t jl = 0; char w[192] = "";
        snprintf(ps, sizeof ps, PS_C0_FMT, 0u, 0u, 3u);
        int rc = c0_program(NULL, VS_JSON, libpack_vert_spv, sizeof libpack_vert_spv, ps, libpack_c0_frag_spv, sizeof libpack_c0_frag_spv, &j, &jl, w, sizeof w);
        if (rc != 0) printf("  fs c0 bank 0: rc=%d why=%s\n", rc, w);
        CHECK(rc == 0 && j, "graphics fs c0 bank 0 + Uniform Block at binding 22 → HIT");
        CHECK(has(j, "\"kind\":\"uniform\",\"stage\":\"fs\",\"set\":0,\"binding\":22,\"slot\":0}"), "fs c0 → uniform binding 22 slot 0");
        if (j) {
            struct fd_program prog; char pw[192] = ""; memset(&prog, 0, sizeof prog);
            int found = 0;
            CHECK(nvn_vk_program_parse_graphics(j, jl, &prog, pw, sizeof pw) == 0, "fs c0 program parses");
            for (int i = 0; i < prog.binding_count; i++)
                if (prog.bindings[i].binding == 22) {
                    found = 1;
                    CHECK(prog.bindings[i].kind == 0 && prog.bindings[i].slot == 0 && !prog.bindings[i].is_support &&
                          !strcmp(prog.bindings[i].stage, "fs"), "parsed c0 binding: uniform, slot 0 (→ NVN_RB_DRV0), fs, not support");
                }
            CHECK(found, "parsed program has the c0 binding 22");
            nvn_vk_program_free(&prog);
        }
        free(j); j = NULL;
        // 真实 LibPack → 图形程序解析 → 间接绘制使用的免拷判据。单独改变读的字或开关。
        enum { OFF, STATIC, BASE_INSTANCE, DYNAMIC, POINTER_COPY, UNHANDLED };
        for (int mode = OFF; mode <= UNHANDLED; mode++) {
            struct s2a_libpack_gfx gfx = { .static_c0_reads = mode != OFF };
            uint32_t fs[sizeof libpack_c0_frag_spv / sizeof(uint32_t) + 12];
            size_t words = 5;
            memcpy(fs, libpack_c0_frag_spv, words * sizeof *fs);
            for (size_t i = 5; i < sizeof libpack_c0_frag_spv / sizeof *fs; ) {
                const uint32_t *inst = libpack_c0_frag_spv + i;
                unsigned wc = inst[0] >> 16, op = inst[0] & 65535;
                uint32_t *p = fs + words;
                memcpy(p, inst, wc * sizeof *p);
                words += wc;
                i += wc;
                // data[96].x → data[100].y, the four bytes at 0x644.
                if (mode == BASE_INSTANCE && op == SpvOpConstant && p[2] == 19) p[3] = 100;
                if (mode == BASE_INSTANCE && op == SpvOpConstant && p[2] == 20) p[3] = 1;
                if (mode == POINTER_COPY && op == SpvOpAccessChain) {
                    uint32_t copy[] = {4u << 16 | SpvOpCopyObject, 21, fs[3]++, 22};
                    memcpy(fs + words, copy, sizeof copy); words += 4;
                }
                if (mode == POINTER_COPY && op == SpvOpLoad) p[3] = 25;
                if (mode == DYNAMIC && op == SpvOpLoad) {
                    // Index comes from a real load, with a second chain/load in this function.
                    uint32_t extra[] = {7u << 16 | SpvOpAccessChain, 21, 25, 16, 18, 23, 20,
                                        4u << 16 | SpvOpLoad, 10, 26, 25};
                    memcpy(fs + words, extra, sizeof extra); words += 11; fs[3] = 27;
                }
                if (mode == UNHANDLED && op == SpvOpLoad) {
                    // 语法表不认的操作码（保留号 0xffff）：证明整份放弃、照常拷贝。原先用 OpNot 当例子，
                    //   12-15 纯取值运算整类进了语法表（libpack_fout.h），OpNot 取值不影响读集，不再算不认得。
                    uint32_t other[] = {4u << 16 | 0xffffu, 10, fs[3]++, 23};
                    memcpy(fs + words, other, sizeof other); words += 4;
                }
            }
            struct fd_program program = {0};
            rc = c0_program(&gfx, VS_C0_JSON, libpack_c0_vert_spv, sizeof libpack_c0_vert_spv,
                            ps, fs, words * sizeof *fs, &j, &jl, w, sizeof w);
            int parsed = j && !nvn_vk_program_parse_graphics(j, jl, &program, w, sizeof w);
            CHECK(!rc && parsed, "graphical LibPack c0 proof fixture loads and parses");
            if (parsed) {
                if (mode == STATIC) {
                    CHECK(has(j, "\"c0Reads\":[[1536,4]]") && has(j, "\"c0ReadsStatic\":[[1536,4]]"),
                          "both static read sets carry the real byte offset and size");
                }
                for (int bounded = 0; bounded <= 1; bounded++) {
                    CHECK(nvn_vk_binst_unread(&program.stage[0], bounded) == (mode != 0),
                          "real LibPack VS reading only 0x600 skips firstInstance copy only when enabled");
                    CHECK(nvn_vk_binst_unread(&program.stage[1], bounded) == (mode == 1),
                          "real LibPack FS skips copy for 0x600, preserves copy for 0x644 and switch off");
                }
                nvn_vk_program_free(&program);
            }
            free(j); j = NULL;
        }
        // 顶点阶段同口径
        rc = c0_program(NULL, VS_C0_JSON, libpack_c0_vert_spv, sizeof libpack_c0_vert_spv, PS_JSON, libpack_frag_spv, sizeof libpack_frag_spv, &j, &jl, w, sizeof w);
        if (rc != 0) printf("  vs c0 bank 0: rc=%d why=%s\n", rc, w);
        CHECK(rc == 0 && has(j, "\"kind\":\"uniform\",\"stage\":\"vs\",\"set\":0,\"binding\":6,\"slot\":0}"), "graphics vs c0 bank 0 → uniform binding 6 slot 0");
        free(j); j = NULL;
        // 绑定号 = arg_id × 6 + 阶段号 要装进 16 位（布局项 / S2SB 行 / 结果解析）：超界具名拒，不回绕、不截断。顶点段阶段号 0：arg_id 10923 → 65538 越界；
        //   arg_id 0xFFFFFFFF 在 32 位乘法里会回绕成 0xFFFFFFFA（不查的话变成 4294967290 再被后面当别的错拒）；片元段阶段号 4：arg_id 10922 → 65536 越界
        {
            const struct { int ps; uint32_t arg; } cases[] = { {0, 10923u}, {0, 0xFFFFFFFFu}, {1, 10922u}, {1, 0x2AABu} };
            for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
                char vsj[1700], psj[1200];
                snprintf(vsj, sizeof vsj, "%s", VS_JSON); snprintf(psj, sizeof psj, "%s", PS_JSON);
                char *bad = cases[c].ps ? psj : vsj;
                char *at = strstr(bad, "\"bindings\":[");
                char extra[160];
                snprintf(extra, sizeof extra, "{\"msl_name\":\"fp_c9\",\"kind\":\"cbuf\",\"reg\":6,\"arg_id\":%u},", cases[c].arg);
                if (at) { at += strlen("\"bindings\":["); memmove(at + strlen(extra), at, strlen(at) + 1); memcpy(at, extra, strlen(extra)); }
                w[0] = 0;
                rc = c0_program(NULL, vsj, libpack_vert_spv, sizeof libpack_vert_spv, psj, libpack_frag_spv, sizeof libpack_frag_spv, &j, &jl, w, sizeof w);
                if (!(rc == -1 && !j && strstr(w, "exceeds 16 bits"))) printf("  arg_id %u (%s): rc=%d why=%s\n", cases[c].arg, cases[c].ps ? "ps" : "vs", rc, w);
                CHECK(rc == -1 && !j && strstr(w, "exceeds 16 bits"), "binding number beyond 16 bits is refused by name (no wrap, no truncation)");
                free(j); j = NULL;
            }
        }
        // 驱动句柄表 c2（fp_c2，bank 2）：同一 .spv 绑定 22 → slot 2，解析后 slot 2（layout_ent → NVN_RB_DRV2）
        snprintf(ps, sizeof ps, PS_C0_FMT, 2u, 2u, 3u);
        w[0] = 0;
        rc = c0_program(NULL, VS_JSON, libpack_vert_spv, sizeof libpack_vert_spv, ps, libpack_c0_frag_spv, sizeof libpack_c0_frag_spv, &j, &jl, w, sizeof w);
        if (rc != 0) printf("  fs drvcb bank 2: rc=%d why=%s\n", rc, w);
        CHECK(rc == 0 && has(j, "\"kind\":\"uniform\",\"stage\":\"fs\",\"set\":0,\"binding\":22,\"slot\":2}"), "graphics fs c2 bank 2 → uniform binding 22 slot 2");
        if (j) {
            struct fd_program prog; char pw[192] = ""; memset(&prog, 0, sizeof prog);
            int ok2 = 0;
            if (nvn_vk_program_parse_graphics(j, jl, &prog, pw, sizeof pw) == 0)
                for (int i = 0; i < prog.binding_count; i++)
                    if (prog.bindings[i].binding == 22 && prog.bindings[i].kind == 0 && prog.bindings[i].slot == 2 && !prog.bindings[i].is_support) ok2 = 1;
            CHECK(ok2, "parsed c2 binding: uniform, slot 2 (→ NVN_RB_DRV2), not support");
            nvn_vk_program_free(&prog);
        }
        free(j); j = NULL;
        // c2 也要 .spv 证实：_b.json 说 arg_id 4（绑定 28），.spv 在 28 没有声明 → 具名拒
        snprintf(ps, sizeof ps, PS_C0_FMT, 2u, 2u, 4u);
        w[0] = 0;
        rc = c0_program(NULL, VS_JSON, libpack_vert_spv, sizeof libpack_vert_spv, ps, libpack_c0_frag_spv, sizeof libpack_c0_frag_spv, &j, &jl, w, sizeof w);
        if (!(rc == -1 && !j && strstr(w, "not a set 0 Uniform Block"))) printf("  fs drvcb bank 2 wrong binding: rc=%d why=%s\n", rc, w);
        CHECK(rc == -1 && !j && strstr(w, "not a set 0 Uniform Block"), "graphics c2 at a binding the .spv does not declare → REJECT");
        free(j); j = NULL;
        // 图形推常量槽（fp_c24，bank 24）：同一 .spv 绑定 22 → slot 24；解析后 slot 24（layout_ent → NVN_RB_PUSH reg 0）
        snprintf(ps, sizeof ps, PS_C0_FMT, 24u, 24u, 3u);
        w[0] = 0;
        rc = c0_program(NULL, VS_JSON, libpack_vert_spv, sizeof libpack_vert_spv, ps, libpack_c0_frag_spv, sizeof libpack_c0_frag_spv, &j, &jl, w, sizeof w);
        if (rc != 0) printf("  fs push bank 24: rc=%d why=%s\n", rc, w);
        CHECK(rc == 0 && has(j, "\"kind\":\"uniform\",\"stage\":\"fs\",\"set\":0,\"binding\":22,\"slot\":24}"), "graphics fs drvcb bank 24 → uniform binding 22 slot 24");
        if (j) {
            struct fd_program prog; char pw[192] = ""; memset(&prog, 0, sizeof prog);
            int okp = 0;
            if (nvn_vk_program_parse_graphics(j, jl, &prog, pw, sizeof pw) == 0)
                for (int i = 0; i < prog.binding_count; i++)
                    if (prog.bindings[i].binding == 22 && prog.bindings[i].kind == 0 && prog.bindings[i].slot == 24 && !prog.bindings[i].is_support) okp = 1;
            CHECK(okp, "parsed push binding: uniform, slot 24 (→ NVN_RB_PUSH), not support");
            nvn_vk_program_free(&prog);
        }
        free(j); j = NULL;
        // 负控：异 bank（3 与 32 都不在图形常量槽范围）
        {
            unsigned bank = 3;
            snprintf(ps, sizeof ps, PS_C0_FMT, bank, bank, 3u);
            w[0] = 0;
            rc = c0_program(NULL, VS_JSON, libpack_vert_spv, sizeof libpack_vert_spv, ps, libpack_c0_frag_spv, sizeof libpack_c0_frag_spv, &j, &jl, w, sizeof w);
            if (!(rc == -1 && !j && strstr(w, "no consumable guest source"))) printf("  fs drvcb bank %u: rc=%d why=%s\n", bank, rc, w);
            CHECK(rc == -1 && !j && strstr(w, "no consumable guest source"), "graphics drvcb bank 3 → REJECT (no consumable guest source)");
            free(j); j = NULL;
        }
        // 负控：错绑定号（_b.json 说 arg_id 4 = 绑定 28，.spv 在 28 没有声明）
        snprintf(ps, sizeof ps, PS_C0_FMT, 0u, 0u, 4u);
        w[0] = 0;
        rc = c0_program(NULL, VS_JSON, libpack_vert_spv, sizeof libpack_vert_spv, ps, libpack_c0_frag_spv, sizeof libpack_c0_frag_spv, &j, &jl, w, sizeof w);
        if (!(rc == -1 && !j && strstr(w, "not a set 0 Uniform Block"))) printf("  wrong binding: rc=%d why=%s\n", rc, w);
        CHECK(rc == -1 && !j && strstr(w, "not a set 0 Uniform Block"), "c0 at a binding the SPIR-V does not declare → REJECT");
        free(j); j = NULL;
        // 负控：绑定号对、类型不对
        snprintf(ps, sizeof ps, PS_C0_FMT, 0u, 0u, 3u);
        const char *what[4] = { "BufferBlock (not a Block)", "StorageBuffer storage class", "descriptor set 1", "two variables on binding 22" };
        for (int t = 0; t < 4; t++) {
            uint32_t bad[sizeof libpack_c0_frag_spv / sizeof(uint32_t)];
            memcpy(bad, libpack_c0_frag_spv, sizeof bad);
            c0_patch_spv(bad, sizeof bad / sizeof bad[0], t);
            w[0] = 0;
            rc = c0_program(NULL, VS_JSON, libpack_vert_spv, sizeof libpack_vert_spv, ps, bad, sizeof bad, &j, &jl, w, sizeof w);
            if (!(rc == -1 && !j && strstr(w, "not a set 0 Uniform Block"))) printf("  wrong type %s: rc=%d why=%s\n", what[t], rc, w);
            CHECK(rc == -1 && !j && strstr(w, "not a set 0 Uniform Block"), "c0 binding the SPIR-V cannot prove (type / set / ambiguous) → REJECT");
            free(j); j = NULL;
        }
        char path[400]; snprintf(path, sizeof path, "%s/lib.idx", g_dir); unlink(path);
        snprintf(path, sizeof path, "%s/lib.000.pak", g_dir); unlink(path); rmdir(g_dir);
        snprintf(g_dir, sizeof g_dir, "%s", tmpl);
    }

    // ---- 计算共享内存闸：每个计算着色器都核 .spv 的 Workgroup 字节 vs 设备 maxComputeSharedMemorySize（安卓原生绑定约定 12-02：_b.json 不再带 Metal 侧的 spill 标记；
    //      旧读法只在带 spill 时才核——本夹具不带它，旧读法会放行，判据不会绿着失效） ----
    {
        snprintf(g_dir, sizeof g_dir, "%s/wg", tmpl);
        CHECK(mkdir(g_dir, 0700) == 0, "create spill pack directory");
        static const char *CS_SPILL_JSON =
            "{\"key\":\"a0a1a2a3a4a5a6a7_b\",\"stage\":\"cs\",\"dm_ctl\":\"a0a1a2a3a4a5a6a7\","
            "\"bindings\":["
            "{\"msl_name\":\"cp_c0\",\"kind\":\"drvcb\",\"bank\":0,\"arg_id\":0},"
            "{\"msl_name\":\"support_buffer\",\"kind\":\"support\",\"arg_id\":1}]}";
        // 最小 SPV + 一个 Workgroup 数组（u32[11264] = 45056B）
        static const uint32_t CS_WG_SPV[] = {
            0x07230203u, 0x00010000u, 0u, 7u, 0u,
            0x00020011u, 1u,                     // OpCapability Shader
            0x00040015u, 1u, 32u, 1u,            // OpTypeInt %1 32 signed
            0x0004002bu, 1u, 2u, 11264u,         // OpConstant %1 %2 11264
            0x0004001cu, 3u, 1u, 2u,             // OpTypeArray %3 %1 %2
            0x00040020u, 4u, 4u, 3u,             // OpTypePointer %4 Workgroup %3
            0x0004003bu, 4u, 5u, 4u,             // OpVariable %4 %5 Workgroup
        };
        struct trec rw_[2] = {
            { .key = 0xa0a1a2a3a4a5a6a7, .kind = 1,  .len = (uint32_t)strlen(CS_SPILL_JSON) },
            { .key = 0xa0a1a2a3a4a5a6a7, .kind = 52, .len = sizeof CS_WG_SPV },
        };
        const uint8_t *pw_[2] = { (const uint8_t *)CS_SPILL_JSON, (const uint8_t *)CS_WG_SPV };
        size_t nw_[2] = { strlen(CS_SPILL_JSON), sizeof CS_WG_SPV };
        CHECK(mk_pack(rw_, 2, pw_, nw_, 1) == 0, "spill pack written");
        struct s2a_libpack *sl_ = NULL;
        CHECK(s2a_libpack_open(&sl_, g_dir) == 1 && sl_, "open spill pack");
        const uint8_t ks[8] = { 0xa0, 0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7 };
        uint8_t *j = NULL; size_t jl = 0; char w[192] = "";
        // 上限 32768 < Workgroup 45056：出库即拒、原因带两边数值（退回现编由调用方做）
        int why_code = -1;
        int rc = sl_ ? s2a_libpack_compute_v1(sl_, ks, 1, "h", "c", 32768, NULL, &j, &jl, w, sizeof w, &why_code) : -9;
        if (!(rc == -1 && !j && strstr(w, "compute shared memory 45056 exceeds device limit 32768"))) printf("  spill gate: rc=%d why=%s\n", rc, w);
        CHECK(rc == -1 && !j && strstr(w, "compute shared memory 45056 exceeds device limit 32768"), "spill WG>limit → REJECT 具名");
        // 原因码：共享内存超限由码标出，不靠 why 文本——不给文本缓冲（NULL / 0）码照样是 SHARED_LIMIT；诊断（nvk_shader.c）只读这个码
        CHECK(why_code == S2A_LIBPACK_WHY_SHARED_LIMIT, "spill WG>limit → reason code SHARED_LIMIT");
        why_code = -1;
        rc = sl_ ? s2a_libpack_compute_v1(sl_, ks, 1, "h", "c", 32768, NULL, &j, &jl, NULL, 0, &why_code) : -9;
        CHECK(rc == -1 && !j && why_code == S2A_LIBPACK_WHY_SHARED_LIMIT, "spill WG>limit with no text buffer at all → still SHARED_LIMIT");
        // 上限 65536 ≥ 45056：同一份记录照常出库
        rc = sl_ ? s2a_libpack_compute_v1(sl_, ks, 1, "h", "c", 65536, NULL, &j, &jl, w, sizeof w, &why_code) : -9;
        CHECK(rc == 0 && j && has(j, "\"kind\":\"compute\""), "WG≤limit → HIT");
        CHECK(why_code == S2A_LIBPACK_WHY_NONE, "a hit right after a refusal on the same thread carries reason NONE, no stale code");
        free(j); j = NULL;
        // 只要绑定表（reflect_only，张量核网络顶替）：模块不执行，共享内存闸与存储窗口变体都不核；绑定表照常合成。
        //   手算：drvcb bank0 arg 0 → uniform 绑定 0×6+5 = 5 槽 0；support arg 1 → 1×6+5 = 11（program 级）
        const struct s2a_libpack_gfx refl = { .reflect_only = 1 }, want_win = { .require_ssbo_window = 1 }, refl_win = { .require_ssbo_window = 1, .reflect_only = 1 };
        rc = sl_ ? s2a_libpack_compute_v1(sl_, ks, 1, "h", "c", 32768, &refl, &j, &jl, w, sizeof w, &why_code) : -9;
        if (rc) printf("  reflect_only shared: rc=%d why=%s\n", rc, w);
        CHECK(rc == 0 && j && has(j, "\"kind\":\"uniform\",\"stage\":\"cs\",\"set\":0,\"binding\":5,\"count\":1,\"slot\":0}")
              && has(j, "\"kind\":\"support\",\"stage\":\"program\",\"set\":0,\"binding\":11,\"count\":1}"),
              "reflect_only: WG 45056 > limit 32768 still HIT, bindings b5 uniform slot0 + b11 support");
        free(j); j = NULL;
        // 存储窗口：这份 _b.json 没有 ssbo_window_abi。执行要求窗口变体 → MISS（真机 12-07 那 9 支网络的原因）；只要绑定表 → HIT
        w[0] = 0;
        rc = sl_ ? s2a_libpack_compute_v1(sl_, ks, 1, "h", "c", 65536, &want_win, &j, &jl, w, sizeof w, &why_code) : -9;
        CHECK(rc == 1 && !j && strstr(w, "has no SSBO window variant"), "require_ssbo_window on a record without window ABI → MISS (no SSBO window variant)");
        rc = sl_ ? s2a_libpack_compute_v1(sl_, ks, 1, "h", "c", 32768, &refl_win, &j, &jl, w, sizeof w, &why_code) : -9;
        if (rc) printf("  reflect_only window: rc=%d why=%s\n", rc, w);
        CHECK(rc == 0 && j && has(j, "\"binding\":5,\"count\":1,\"slot\":0}") && has(j, "\"hasUnalignedStorageBuffer\":false"),
              "reflect_only + require_ssbo_window on the same record → HIT (window variant not required for a binding table)");
        free(j); j = NULL;
        s2a_libpack_close(sl_);
        char path[400]; snprintf(path, sizeof path, "%s/lib.idx", g_dir); unlink(path);
        snprintf(path, sizeof path, "%s/lib.000.pak", g_dir); unlink(path); rmdir(g_dir);
        snprintf(g_dir, sizeof g_dir, "%s", tmpl);
    }

    // ---- 几何程序（vs+fs+gs，stages 0x7）：原生几何阶段命中 / 没开 geometryShader 照旧 miss / 图元挑份 / 视口号拒 ----
    {
        snprintf(g_dir, sizeof g_dir, "%s/gs", tmpl);
        CHECK(mkdir(g_dir, 0700) == 0, "create geometry pack directory");
        // 键 6060…：三角那一格（112+3 / 120+3）是好的；键 7070…：同一格的 .spv 写视口号；键 8080…：json 自称点输入
        struct trec rg[10] = {
            { .key = 0x0123456789abcdef, .kind = 1,   .len = (uint32_t)strlen(VS_JSON) },
            { .key = 0x0123456789abcdef, .kind = 52,  .len = sizeof libpack_vert_spv },
            { .key = 0x1032547698badcfe, .kind = 1,   .len = (uint32_t)strlen(PS_JSON) },
            { .key = 0x1032547698badcfe, .kind = 52,  .len = sizeof libpack_frag_spv },
            { .key = 0x6060606060606060, .kind = 115, .len = (uint32_t)strlen(GS_JSON) },
            { .key = 0x6060606060606060, .kind = 123, .len = sizeof libpack_geom_spv },
            { .key = 0x7070707070707070, .kind = 115, .len = (uint32_t)strlen(GS_JSON) },
            { .key = 0x7070707070707070, .kind = 123, .len = sizeof libpack_geom_viewport_spv },
            { .key = 0x8080808080808080, .kind = 115, .len = (uint32_t)strlen(GS_WRONGTOPO_JSON) },
            { .key = 0x8080808080808080, .kind = 123, .len = sizeof libpack_geom_spv },
        };
        // 7070… / 8080… 的 json 里 dm_ctl 要是自己的键：按键改写 GS_JSON 的那 16 位
        char gs7[1024], gs8[1024];
        snprintf(gs7, sizeof gs7, "%s", GS_JSON); snprintf(gs8, sizeof gs8, "%s", GS_WRONGTOPO_JSON);
        for (char *q = gs7; (q = strstr(q, "6060606060606060")); q += 16) memcpy(q, "7070707070707070", 16);
        for (char *q = gs8; (q = strstr(q, "6060606060606060")); q += 16) memcpy(q, "8080808080808080", 16);
        const uint8_t *pg[10] = { (const uint8_t *)VS_JSON, libpack_vert_spv, (const uint8_t *)PS_JSON, libpack_frag_spv,
                                  (const uint8_t *)GS_JSON, (const uint8_t *)libpack_geom_spv,
                                  (const uint8_t *)gs7, (const uint8_t *)libpack_geom_viewport_spv,
                                  (const uint8_t *)gs8, (const uint8_t *)libpack_geom_spv };
        size_t ng[10] = { strlen(VS_JSON), sizeof libpack_vert_spv, strlen(PS_JSON), sizeof libpack_frag_spv,
                          strlen(GS_JSON), sizeof libpack_geom_spv, strlen(gs7), sizeof libpack_geom_viewport_spv,
                          strlen(gs8), sizeof libpack_geom_spv };
        CHECK(mk_pack(rg, 10, pg, ng, 1) == 0, "geometry pack written");
        struct s2a_libpack *glp = NULL;
        CHECK(s2a_libpack_open(&glp, g_dir) == 1 && glp, "open geometry pack");
        uint8_t keys[6][8] = {{0}};
        const uint8_t kv[8] = { 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef };
        const uint8_t kp[8] = { 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe };
        memcpy(keys[0], kv, 8); memcpy(keys[1], kp, 8); memset(keys[2], 0x60, 8);   // 紧排：vs / fs / gs（NVN 位序 0 / 1 / 2）
        const struct s2a_libpack_gfx tri_on = { .topology = "Triangles", .profile_json = PROFILE_GS_ON, .profile_bytes = strlen(PROFILE_GS_ON) };
        uint8_t *j = NULL; size_t jl = 0; char w[192] = "";

        // 命中：三段齐、gs 绑定号 = arg×6+3、宿主解析出第 2 段（gs）
        uint64_t h0 = s2a_libpack_hits();
        int rc = glp ? s2a_libpack_program_v1(glp, keys, 0x7, &tri_on, 1, "h", "c", &j, &jl, w, sizeof w) : -9;
        CHECK(rc == 0 && j, "vs+fs+gs、三角、geometryShader 开 → HIT");
        CHECK(s2a_libpack_hits() == h0 + 1, "geometry hit counter +1");
        CHECK(has(j, "\"stage\":\"vs\"") && has(j, "\"stage\":\"fs\"") && has(j, "\"stage\":\"gs\",\"spirv\":\""), "三段 stage 项齐（vs / fs / gs）");
        CHECK(has(j, "\"kind\":\"uniform\",\"stage\":\"gs\",\"set\":0,\"binding\":3,\"slot\":3"), "gs cbuf reg0 → uniform binding=0×6+3=3 slot=3");
        CHECK(has(j, "\"kind\":\"texture\",\"stage\":\"gs\",\"set\":0,\"binding\":9,\"slot\":8"), "gs tex reg0 → texture binding=1×6+3=9 slot=8");
        CHECK(!has(j, "\"stage\":\"gs\",\"set\":0,\"binding\":4,") && !has(j, "\"stage\":\"gs\",\"set\":0,\"binding\":15,"),
              "负控：gs 绑定号不是按 ps 的阶段号 4 换算（0×6+4 / 1×6+4 / 采样器半边 2×6+3=15 都不出）");
        {
            struct fd_program p; char pw[192] = "";
            memset(&p, 0, sizeof p);
            CHECK(j && nvn_vk_program_parse_graphics(j, jl, &p, pw, sizeof pw) == 0, "合成的 vs+fs+gs v1 过 nvn_vk_program_parse_graphics");
            CHECK(p.stage[0].present && p.stage[1].present && p.stage[2].present && p.stage[2].spirv_bytes == sizeof libpack_geom_spv,
                  "fd 三段 present，gs 段 = _vg3.spv 原字节长");
            int g3 = 0, g9 = 0;
            for (int i = 0; i < p.binding_count; i++) {
                if (p.bindings[i].binding == 3 && p.bindings[i].stage_idx == 2 && p.bindings[i].kind == 0 && p.bindings[i].slot == 3) g3 = 1;
                if (p.bindings[i].binding == 9 && p.bindings[i].stage_idx == 2 && p.bindings[i].kind == 2 && p.bindings[i].tex_slot == 0) g9 = 1;
            }
            CHECK(g3 && g9, "fd gs 绑定：3 = uniform slot3、9 = texture tex_slot 0，stage_idx = gs");
            CHECK(p.binding_count == 7 + 2, "vs+fs 的 7 条 + gs 2 条（采样器半边不出行）= 9 条");
            nvn_vk_program_free(&p);
        }
        free(j); j = NULL;

        // 设备没开 geometryShader（profile 同字段 false）：照旧 miss，不合成
        uint64_t m0 = s2a_libpack_misses();
        const struct s2a_libpack_gfx tri_off = { .topology = "Triangles", .profile_json = PROFILE_GS_OFF, .profile_bytes = strlen(PROFILE_GS_OFF) };
        w[0] = 0;
        CHECK(glp && s2a_libpack_program_v1(glp, keys, 0x7, &tri_off, 1, "h", "c", &j, &jl, w, sizeof w) == 1 && !j
              && strstr(w, "geometryShader"), "geometryShader 没开 → MISS（原因写明）");
        CHECK(glp && s2a_libpack_program_v1(glp, keys, 0x7, NULL, 1, "h", "c", &j, &jl, w, sizeof w) == 1 && !j,
              "没给绘制事实（gfx = NULL）→ 几何程序 MISS");
        const struct s2a_libpack_gfx noprof = { .topology = "Triangles", .profile_json = NULL, .profile_bytes = 0 };
        CHECK(glp && s2a_libpack_program_v1(glp, keys, 0x7, &noprof, 1, "h", "c", &j, &jl, w, sizeof w) == 1 && !j,
              "profile 读不出 → 按没开 MISS");
        // 图元：线输入没有 _vg1 → miss；邻接离线不出 → miss
        const struct s2a_libpack_gfx lines = { .topology = "Lines", .profile_json = PROFILE_GS_ON, .profile_bytes = strlen(PROFILE_GS_ON) };
        const struct s2a_libpack_gfx adj = { .topology = "TrianglesAdjacency", .profile_json = PROFILE_GS_ON, .profile_bytes = strlen(PROFILE_GS_ON) };
        CHECK(glp && s2a_libpack_program_v1(glp, keys, 0x7, &lines, 1, "h", "c", &j, &jl, w, sizeof w) == 1 && !j,
              "线输入、库里只有三角那份 → MISS");
        CHECK(glp && s2a_libpack_program_v1(glp, keys, 0x7, &adj, 1, "h", "c", &j, &jl, w, sizeof w) == 1 && !j,
              "邻接输入 → MISS（离线不出邻接）");
        CHECK(s2a_libpack_misses() == m0 + 5, "geometry miss counter +5");
        CHECK(s2a_libpack_profile_geometry_shader(PROFILE_GS_ON, strlen(PROFILE_GS_ON)) == 1
              && s2a_libpack_profile_geometry_shader(PROFILE_GS_OFF, strlen(PROFILE_GS_OFF)) == 0
              && s2a_libpack_profile_geometry_shader("{\"supportsGeometryShader\":true}", strlen("{\"supportsGeometryShader\":true}")) == 0,
              "profile 判据只认 capabilities.supportsGeometryShader（顶层同名字段不算）");

        // reject：几何段写视口号；json 的输入图元与格子不符
        uint64_t r0 = s2a_libpack_rejects();
        memset(keys[2], 0x70, 8); w[0] = 0;
        CHECK(glp && s2a_libpack_program_v1(glp, keys, 0x7, &tri_on, 1, "h", "c", &j, &jl, w, sizeof w) == -1 && !j
              && strstr(w, "viewport"), "几何段写 ViewportIndex → REJECT（现编同口径具名拒）");
        memset(keys[2], 0x80, 8); w[0] = 0;
        CHECK(glp && s2a_libpack_program_v1(glp, keys, 0x7, &tri_on, 1, "h", "c", &j, &jl, w, sizeof w) == -1 && !j
              && strstr(w, "gs_input_topology"), "_vg3 里的 json 自称点输入 → REJECT");
        CHECK(s2a_libpack_rejects() == r0 + 2, "geometry reject counter +2");
        // vs+fs 程序在同一容器照常命中，不受几何事实影响（gfx 给了也不读）
        CHECK(glp && s2a_libpack_program_v1(glp, keys, 0x3, &tri_off, 1, "h", "c", &j, &jl, w, sizeof w) == 0 && j && !has(j, "\"stage\":\"gs\""),
              "同容器 vs+fs 程序照常 HIT、不带 gs 段");
        free(j);
        s2a_libpack_close(glp);
        char path[400]; snprintf(path, sizeof path, "%s/lib.idx", g_dir); unlink(path);
        snprintf(path, sizeof path, "%s/lib.000.pak", g_dir); unlink(path); rmdir(g_dir);
        snprintf(g_dir, sizeof g_dir, "%s", tmpl);
    }

    // ---- s2a_libpack_stage_sbuf_slots：图形阶段键用到哪几个存储缓冲槽（引擎据此判断「非对齐的绑定」会不会影响这个程序） ----
    // 判据：一律与 program_v1 的合成同口径——整份 json 语法完整、dm_ctl == 键、stage == 本阶段；sbuf 的 reg（NVN 槽，0..15）进集合；
    //   已知的非存储种类跳过；其余（别的存储种类 / 不认得的种类 / 缺字段 / 槽号越界 / 库里没有这一份）一律「说不准」，不许当成「没用存储」。
    //   说不准时 *slots 清零、返回 1；只读，不动 hits / misses / rejects 计数。
    {
        const uint64_t base = 0x5100000000000000ull;
        const char *const NONSTORAGE_KINDS[] = { "tex", "tbuf", "tex_pool", "tex_ubo", "tbuf_ubo", "tex_c2a", "samp", "samp_id", "samp_ubo",
            "samp_c2a", "samp_pool", "samp_tex", "img", "img_ubo", "cbuf", "c1", "ubolen", "uvx", "lb", "sbsize", "drvcb", "support" };
        char nonstorage_body[2048]; size_t nb_ = 0;   // 22 项 × 至多约 60 字节 + 逗号，远小于 2048
        nonstorage_body[0] = 0;
        for (size_t i = 0; i < sizeof NONSTORAGE_KINDS / sizeof NONSTORAGE_KINDS[0] && nb_ < sizeof nonstorage_body; i++)
            nb_ += (size_t)snprintf(nonstorage_body + nb_, sizeof nonstorage_body - nb_, "%s{\"msl_name\":\"n%zu\",\"kind\":\"%s\",\"reg\":%zu,\"arg_id\":%zu}", i ? "," : "", i, NONSTORAGE_KINDS[i], i % 8, i);
        CHECK(nb_ < sizeof nonstorage_body, "非存储种类夹具没有被截断");
        #define SB(kind_, reg_, idx_) "{\"msl_name\":\"s\",\"kind\":\"" kind_ "\",\"index\":" #idx_ ",\"reg\":" #reg_ ",\"rw\":true,\"arg_id\":1}"
        // SPIR-V 夹具：只为能力扫描——头 + 几条指令，不要求设备上建得出来。能力编号：1 Shader、11 Int64、5347 PhysicalStorageBufferAddresses
        //   （5348 是 addressing model PhysicalStorageBuffer64，5346 不是任何一条这里关心的能力）
        static const uint32_t SPV_CLEAN[]     = { 0x07230203u, 0x00010000u, 0u, 3u, 0u, 0x00020011u, 1u, 0x00020011u, 11u };
        static const uint32_t SPV_PSB_FIRST[] = { 0x07230203u, 0x00010500u, 0u, 3u, 0u, 0x00020011u, 5347u, 0x00020011u, 1u };
        static const uint32_t SPV_PSB_LATE[]  = { 0x07230203u, 0x00010500u, 0u, 3u, 0u, 0x00020011u, 1u, 0x00020011u, 11u, 0x00020011u, 5347u, 0x0003000eu, 5348u, 0u };
        static const uint32_t SPV_NEAR_MISS[] = { 0x07230203u, 0x00010500u, 0u, 3u, 0u, 0x00020011u, 5346u, 0x00020011u, 5348u,
                                                  0x00030005u, 5347u, 0x00000078u,   // OpName %5347 "x"：第一个操作数恰好是 5347（大着色器里 id 很容易编到这个号），但它不是能力声明
                                                  0x00040015u, 1u, 32u, 0u, 0x0004002bu, 1u, 2u, 5347u };   // OpTypeInt 32 0；OpConstant（值 5347，也不是能力声明）
        static const uint32_t SPV_BAD_LEN[]   = { 0x07230203u, 0x00010000u, 0u, 3u, 0u, 0x00050011u, 1u };   // 指令字数 5，模块里只剩 2 个字
        static const uint32_t SPV_ZERO_LEN[]  = { 0x07230203u, 0x00010000u, 0u, 3u, 0u, 0x00000011u, 5347u };   // 指令字数 0
        static const uint32_t SPV_BAD_MAGIC[] = { 0x07230204u, 0x00010000u, 0u, 3u, 0u, 0x00020011u, 1u };
        static const uint32_t SPV_SHORT[]     = { 0x07230203u, 0x00010000u, 0u, 3u };   // 16 字节，不足一个模块头
        enum { SV_CLEAN, SV_PSB_FIRST, SV_PSB_LATE, SV_NEAR_MISS, SV_BAD_LEN, SV_ZERO_LEN, SV_BAD_MAGIC, SV_SHORT, SV_NONE, SV_N };
        static const struct { const uint32_t *w; size_t n; } SV[SV_N] = {
            { SPV_CLEAN, sizeof SPV_CLEAN }, { SPV_PSB_FIRST, sizeof SPV_PSB_FIRST }, { SPV_PSB_LATE, sizeof SPV_PSB_LATE },
            { SPV_NEAR_MISS, sizeof SPV_NEAR_MISS }, { SPV_BAD_LEN, sizeof SPV_BAD_LEN }, { SPV_ZERO_LEN, sizeof SPV_ZERO_LEN },
            { SPV_BAD_MAGIC, sizeof SPV_BAD_MAGIC }, { SPV_SHORT, sizeof SPV_SHORT }, { NULL, 0 } };
        enum { EX_NONE, EX_PSB_B, EX_PSB_VG3 };   // 同键再放一份「带该能力」的别种 spv：_b.spv（种类 52）/ _vg3.spv（种类 123），用来锁「按阶段挑对那一份读」
        struct sbcase { const char *stage; uint32_t gs_topo; int kind; const char *dm_override; const char *body; const char *raw; int spv, extra; };
        // kind：1 = _b.json（LP_K_BJSON）；112 + t = _vg<t>.json（几何输入图元 t）。raw 非空：整份 json 用它（语法错 / 顶层不是对象等）
        // spv：SV_*，随 json 写一份对应的 spv 记录（_b.json 配 _b.spv 种类 52；_vg<t>.json 配 _vg<t>.spv 种类 120 + t）；缺省 SV_CLEAN = 不带该能力的模块
        const struct sbcase C[] = {
            /* 0  */ { "vs", 0, 1, NULL, "{\"msl_name\":\"c\",\"kind\":\"cbuf\",\"reg\":0,\"arg_id\":0}," SB("sbuf", 0, 0) ",{\"msl_name\":\"t\",\"kind\":\"tex\",\"reg\":5,\"arg_id\":2}," SB("sbuf", 3, 1) "," SB("sbuf", 15, 2), NULL, SV_CLEAN, EX_NONE },
            /* 1  */ { "vs", 0, 1, NULL, "", NULL, SV_CLEAN, EX_NONE },
            /* 2  */ { "vs", 0, 1, NULL, nonstorage_body, NULL, SV_CLEAN, EX_NONE },
            /* 3  */ { "vs", 0, 1, NULL, SB("sbuf", 16, 0), NULL, SV_CLEAN, EX_NONE },
            /* 4  */ { "vs", 0, 1, NULL, SB("sbuf_ubo", 1, 0), NULL, SV_CLEAN, EX_NONE },
            /* 5  */ { "vs", 0, 1, NULL, SB("ubo_ptr", 1, 0), NULL, SV_CLEAN, EX_NONE },
            /* 6  */ { "vs", 0, 1, NULL, SB("gmem_map", 1, 0), NULL, SV_CLEAN, EX_NONE },
            /* 7  */ { "vs", 0, 1, NULL, SB("sbuf_push", 1, 0), NULL, SV_CLEAN, EX_NONE },
            /* 8  */ { "vs", 0, 1, NULL, SB("geometry", 1, 0), NULL, SV_CLEAN, EX_NONE },
            /* 9  */ { "vs", 0, 1, NULL, SB("future_storage", 1, 0), NULL, SV_CLEAN, EX_NONE },
            /* 10 */ { "vs", 0, 1, NULL, "{\"msl_name\":\"s\",\"kind\":\"sbuf\",\"index\":0,\"rw\":true,\"arg_id\":1}", NULL, SV_CLEAN, EX_NONE },
            /* 11 */ { "vs", 0, 1, NULL, "{\"msl_name\":\"x\",\"reg\":1,\"arg_id\":1}", NULL, SV_CLEAN, EX_NONE },
            /* 12 */ { "vs", 0, 1, NULL, "{\"msl_name\":\"x\",\"kind\":\"sbuf_with_a_very_long_name_that_cannot_be_a_kind\",\"reg\":1,\"arg_id\":1}", NULL, SV_CLEAN, EX_NONE },
            /* 13 */ { "vs", 0, 1, NULL, SB("sbuf", 15, 0), NULL, SV_CLEAN, EX_NONE },
            /* 14 */ { "vs", 0, 1, NULL, SB("sbuf", 0, 0) "," SB("sbuf", 0, 1), NULL, SV_CLEAN, EX_NONE },
            /* 15 */ { "ps", 0, 1, NULL, SB("sbuf", 2, 0), NULL, SV_CLEAN, EX_NONE },
            /* 16 */ { "vs", 0, 1, "ffffffffffffffff", SB("sbuf", 1, 0), NULL, SV_CLEAN, EX_NONE },
            /* 17 */ { "vs", 0, 1, NULL, "", "{\"key\":\"x_b\",\"stage\":\"vs\",\"dm_ctl\":\"%KEY%\",\"bindings\":[{\"kind\":\"sbuf\",\"reg\":1", SV_CLEAN, EX_NONE },
            /* 18 */ { "vs", 0, 1, NULL, "", "{\"key\":\"x_b\",\"stage\":\"vs\",\"dm_ctl\":\"%KEY%\",\"bindings\":[{\"kind\":\"sbuf\",\"reg\":1}]}xyz", SV_CLEAN, EX_NONE },
            /* 19 */ { "vs", 0, 1, NULL, "", "[1,2,3]", SV_CLEAN, EX_NONE },
            /* 20 */ { "fs", 0, 1, NULL, SB("sbuf", 1, 0), NULL, SV_CLEAN, EX_NONE },
            /* 21 */ { "gs", 3, 115, NULL, SB("sbuf", 1, 0), NULL, SV_CLEAN, EX_NONE },
            /* 22 */ { "gs", 0, 115, NULL, SB("sbuf", 1, 0), NULL, SV_CLEAN, EX_NONE },
            /* 23 */ { "gs", 1, 113, NULL, SB("sbuf", 4, 0), NULL, SV_CLEAN, EX_NONE },
            /* 24 */ { "gs", 3, 1, NULL, SB("sbuf", 1, 0), NULL, SV_CLEAN, EX_NONE },
            /* 25 */ { "vs", 3, 115, NULL, SB("sbuf", 1, 0), NULL, SV_CLEAN, EX_NONE },
            /* 26 */ { "vs", 0, 1, NULL, "", "{\"key\":\"x_b\",\"stage\":\"vs\",\"dm_ctl\":\"%KEY%\",\"bindings\":[{\"kind\":\"sbuf\",\"reg\":1}],\"tail\":\"abc}", SV_CLEAN, EX_NONE },
            // 不经描述符的访问：SPIR-V 声明 PhysicalStorageBufferAddresses（着色器按 64 位地址直接读写内存，不走存储缓冲槽）→ 绑定表不是它碰得到的全部存储
            /* 27 */ { "vs", 0, 1, NULL, SB("sbuf", 2, 0), NULL, SV_PSB_FIRST, EX_NONE },
            /* 28 */ { "ps", 0, 1, NULL, SB("sbuf", 1, 0), NULL, SV_PSB_LATE, EX_NONE },
            /* 29 */ { "vs", 0, 1, NULL, "", NULL, SV_PSB_FIRST, EX_NONE },
            /* 30 */ { "vs", 0, 1, NULL, SB("sbuf", 2, 0), NULL, SV_NEAR_MISS, EX_NONE },
            /* 31 */ { "vs", 0, 1, NULL, SB("sbuf", 2, 0), NULL, SV_BAD_LEN, EX_NONE },
            /* 32 */ { "vs", 0, 1, NULL, SB("sbuf", 2, 0), NULL, SV_ZERO_LEN, EX_NONE },
            /* 33 */ { "vs", 0, 1, NULL, SB("sbuf", 2, 0), NULL, SV_BAD_MAGIC, EX_NONE },
            /* 34 */ { "vs", 0, 1, NULL, SB("sbuf", 2, 0), NULL, SV_SHORT, EX_NONE },
            /* 35 */ { "vs", 0, 1, NULL, SB("sbuf", 2, 0), NULL, SV_NONE, EX_NONE },
            /* 36 */ { "gs", 3, 115, NULL, SB("sbuf", 1, 0), NULL, SV_PSB_FIRST, EX_NONE },
            /* 37 */ { "gs", 3, 115, NULL, SB("sbuf", 1, 0), NULL, SV_CLEAN, EX_PSB_B },
            /* 38 */ { "vs", 0, 1, NULL, SB("sbuf", 2, 0), NULL, SV_CLEAN, EX_PSB_VG3 },
        };
        enum { NC = (int)(sizeof C / sizeof C[0]) };
        enum { NREC = 3 * NC + 4 };   // 每个用例至多 json + spv + 一份别种 spv；末尾 4 条是标准夹具
        struct trec rs[NREC]; const uint8_t *ps_[NREC]; size_t ns_[NREC]; static char js[NC][4096];
        int nrec = 0;
        for (int i = 0; i < NC; i++) {
            const uint64_t key = base + (uint64_t)i;
            char kh[17], dm[17];
            snprintf(kh, sizeof kh, "%016llx", (unsigned long long)key);
            snprintf(dm, sizeof dm, "%s", C[i].dm_override ? C[i].dm_override : kh);
            if (C[i].raw) {
                const char *raw = C[i].raw, *at = strstr(raw, "%KEY%");
                if (at) snprintf(js[i], sizeof js[i], "%.*s%s%s", (int)(at - raw), raw, dm, at + 5);
                else snprintf(js[i], sizeof js[i], "%s", raw);
            } else if (C[i].kind == 1) {
                snprintf(js[i], sizeof js[i], "{\"key\":\"%s_b\",\"stage\":\"%s\",\"dm_ctl\":\"%s\",\"bindings\":[%s]}", kh, C[i].stage, dm, C[i].body);
            } else {
                snprintf(js[i], sizeof js[i], "{\"key\":\"%s_vg%u\",\"stage\":\"%s\",\"dm_ctl\":\"%s\",\"gs_input_topology\":%u,\"bindings\":[%s]}", kh, C[i].gs_topo, C[i].stage, dm, C[i].gs_topo, C[i].body);
            }
            rs[nrec] = (struct trec){ .key = key, .kind = (uint8_t)C[i].kind, .len = (uint32_t)strlen(js[i]) };
            ps_[nrec] = (const uint8_t *)js[i]; ns_[nrec] = strlen(js[i]); nrec++;
            // 配套的 spv：_b.json（种类 1）配 _b.spv（种类 52）；_vg<t>.json（种类 112 + t）配 _vg<t>.spv（种类 120 + t）。SV_NONE 不写
            const uint8_t spv_kind = C[i].kind == 1 ? 52 : (uint8_t)(C[i].kind + 8);
            if (C[i].spv != SV_NONE) {
                rs[nrec] = (struct trec){ .key = key, .kind = spv_kind, .len = (uint32_t)SV[C[i].spv].n };
                ps_[nrec] = (const uint8_t *)SV[C[i].spv].w; ns_[nrec] = SV[C[i].spv].n; nrec++;
            }
            if (C[i].extra != EX_NONE) {   // 别种 spv 带该能力：_b.spv（52）/ _vg3.spv（123）；读对的那一份不受它影响
                rs[nrec] = (struct trec){ .key = key, .kind = C[i].extra == EX_PSB_B ? 52 : 123, .len = (uint32_t)SV[SV_PSB_FIRST].n };
                ps_[nrec] = (const uint8_t *)SV[SV_PSB_FIRST].w; ns_[nrec] = SV[SV_PSB_FIRST].n; nrec++;
            }
        }
        #undef SB
        // 标准 vs+fs 夹具（与最上面那个容器同一份记录）：末尾四条，给「与合成对账」用
        rs[nrec]     = (struct trec){ .key = 0x0123456789abcdef, .kind = 1,  .len = (uint32_t)strlen(VS_JSON) };       ps_[nrec]     = (const uint8_t *)VS_JSON; ns_[nrec]     = strlen(VS_JSON);
        rs[nrec + 1] = (struct trec){ .key = 0x0123456789abcdef, .kind = 52, .len = sizeof libpack_vert_spv };        ps_[nrec + 1] = libpack_vert_spv;         ns_[nrec + 1] = sizeof libpack_vert_spv;
        rs[nrec + 2] = (struct trec){ .key = 0x1032547698badcfe, .kind = 1,  .len = (uint32_t)strlen(PS_JSON) };       ps_[nrec + 2] = (const uint8_t *)PS_JSON; ns_[nrec + 2] = strlen(PS_JSON);
        rs[nrec + 3] = (struct trec){ .key = 0x1032547698badcfe, .kind = 52, .len = sizeof libpack_frag_spv };        ps_[nrec + 3] = libpack_frag_spv;         ns_[nrec + 3] = sizeof libpack_frag_spv;
        nrec += 4;
        CHECK(nrec <= 120, "sbuf-slots pack fits the index buffer (<= 120 records)");
        snprintf(g_dir, sizeof g_dir, "%s/sbslots", tmpl);
        CHECK(mkdir(g_dir, 0700) == 0, "create sbuf-slots pack directory");
        CHECK(mk_pack(rs, (uint32_t)nrec, ps_, ns_, 1) == 0, "sbuf-slots pack written");
        struct s2a_libpack *slp = NULL;
        CHECK(s2a_libpack_open(&slp, g_dir) == 1 && slp, "open sbuf-slots pack");
        const uint64_t sh0 = s2a_libpack_hits(), sm0 = s2a_libpack_misses(), sr0 = s2a_libpack_rejects();
        uint8_t kb[NC][8];
        for (int i = 0; i < NC; i++) for (int b = 0; b < 8; b++) kb[i][b] = (uint8_t)((base + (uint64_t)i) >> (56 - 8 * b));
        // want：期望集合；rc：0 = 读到、1 = 说不准（此时集合必须清零）。每项是 (用例号, 阶段号, 图元名, 期望集合, 期望返回)
        const struct { int c; unsigned nvn; const char *topo; uint32_t want; int rc; const char *what; } Q[] = {
            { 0,  0, NULL,  0x8009u, 0, "sbuf reg 0 / 3 / 15（夹着 cbuf / tex）→ 集合 0x8009" },
            { 1,  0, NULL,  0u,      0, "bindings 为空 → 读到、一个槽也没用" },
            { 2,  0, NULL,  0u,      0, "22 种已知非存储种类 → 读到、集合为空（逐个种类都认得）" },
            { 3,  0, NULL,  0u,      1, "sbuf 槽号 16（越界）→ 说不准" },
            { 4,  0, NULL,  0u,      1, "sbuf_ubo → 说不准（别的存储种类）" },
            { 5,  0, NULL,  0u,      1, "ubo_ptr → 说不准" },
            { 6,  0, NULL,  0u,      1, "gmem_map → 说不准" },
            { 7,  0, NULL,  0u,      1, "sbuf_push → 说不准" },
            { 8,  0, NULL,  0u,      1, "geometry → 说不准" },
            { 9,  0, NULL,  0u,      1, "不认得的种类 → 说不准（不当成没用存储）" },
            { 10, 0, NULL,  0u,      1, "sbuf 没有 reg → 说不准" },
            { 11, 0, NULL,  0u,      1, "绑定没有 kind → 说不准" },
            { 12, 0, NULL,  0u,      1, "种类名放不进 24 字节 → 说不准" },
            { 13, 0, NULL,  0x8000u, 0, "边界：槽 15 → 0x8000" },
            { 14, 0, NULL,  0x1u,    0, "边界：槽 0，同一槽两个绑定 → 0x1（并集）" },
            { 15, 1, NULL,  0x4u,    0, "片元段（NVN 阶段 1，json stage=ps）sbuf reg 2 → 0x4" },
            { 15, 0, NULL,  0u,      1, "同一份 json 当顶点段读 → stage 不符，说不准" },
            { 16, 0, NULL,  0u,      1, "dm_ctl 与键不符 → 说不准" },
            { 17, 0, NULL,  0u,      1, "json 被截断 → 说不准" },
            { 18, 0, NULL,  0u,      1, "对象后面还有多余字节 → 说不准" },
            { 19, 0, NULL,  0u,      1, "顶层不是对象 → 说不准" },
            { 20, 0, NULL,  0u,      1, "stage 写成 fs（库里片元段叫 ps）→ 顶点段读说不准" },
            { 20, 1, NULL,  0u,      1, "stage 写成 fs → 片元段读也说不准" },
            { 21, 2, "Triangles", 0x2u, 0, "几何段、三角输入、_vg3：sbuf reg 1 → 0x2" },
            { 21, 2, "Lines",     0u, 1, "几何段、线输入：库里没有 _vg1 → 说不准" },
            { 21, 2, "Points",    0u, 1, "几何段、点输入：库里没有 _vg0 → 说不准" },
            { 21, 2, "TrianglesAdjacency", 0u, 1, "几何段、邻接输入（离线不出）→ 说不准" },
            { 21, 2, NULL,        0u, 1, "几何段、没有图元名 → 说不准" },
            { 22, 2, "Triangles", 0u, 1, "_vg3 里 json 自称点输入 → 说不准" },
            { 23, 2, "Lines",     0x10u, 0, "几何段、线输入：_vg1 的 sbuf reg 4 → 0x10（图元挑对格子）" },
            { 23, 2, "Triangles", 0u, 1, "同一键、三角输入：没有 _vg3 → 说不准" },
            { 24, 2, "Triangles", 0u, 1, "几何段只有 _b.json、没有 _vg3 → 说不准（不退到 _b.json 去读）" },
            { 25, 0, NULL,        0u, 1, "顶点段只有 _vg3、没有 _b.json → 说不准" },
            { 26, 0, NULL,        0u, 1, "bindings 之后还有语法错误的成员 → 说不准（整份核一遍，不只读用到的字段）" },
            // 返回 2：库里读得到、但 SPIR-V 声明了按地址访问内存的能力（PhysicalStorageBufferAddresses）——绑定表不是它碰得到的全部存储，
            //   调用方按「说不准」处理（与返回 1 同样退回旧口径），只是原因单列计数；集合同样清零
            { 27, 0, NULL,        0u, 2, "SPIR-V 第一条能力就是 PhysicalStorageBufferAddresses → 返回 2、集合清零（绑定表里的 sbuf reg 2 不算数）" },
            { 28, 1, NULL,        0u, 2, "片元段：该能力排在几条别的能力之后、后面还有 OpMemoryModel → 同样返回 2" },
            { 29, 0, NULL,        0u, 2, "绑定表里一个存储槽也没有、但带该能力 → 返回 2（不当成「没用存储」）" },
            { 30, 0, NULL,      0x4u, 0, "能力编号差一位（5346 / 5348）、第一个操作数恰为 5347 的 OpName、值为 5347 的常量都不是该能力声明 → 照常读到 0x4（只认 OpCapability 的操作数）" },
            { 31, 0, NULL,        0u, 1, "SPIR-V 指令字数写到模块外面 → 读不懂，返回 1" },
            { 32, 0, NULL,        0u, 1, "SPIR-V 指令字数为 0 → 读不懂，返回 1（不死循环）" },
            { 33, 0, NULL,        0u, 1, "SPIR-V 魔数不对 → 读不懂，返回 1" },
            { 34, 0, NULL,        0u, 1, "SPIR-V 不足一个模块头（16 字节）→ 读不懂，返回 1" },
            { 35, 0, NULL,        0u, 1, "有 _b.json、没有 _b.spv → 读不到能力声明，返回 1（不当成没带该能力）" },
            { 36, 2, "Triangles", 0u, 2, "几何段、三角输入：_vg3.spv 带该能力 → 返回 2" },
            { 37, 2, "Triangles", 0x2u, 0, "几何段只看 _vg3.spv：同键的 _b.spv 带该能力也不影响 → 读到 0x2" },
            { 38, 0, NULL,      0x4u, 0, "顶点段只看 _b.spv：同键的 _vg3.spv 带该能力也不影响 → 读到 0x4" },
            { 0,  3, NULL,  0u, 1, "细分控制段 → 说不准" },
            { 0,  4, NULL,  0u, 1, "细分求值段 → 说不准" },
            { 0,  5, NULL,  0u, 1, "计算段不走这里 → 说不准" },
            { 0, 99, NULL,  0u, 1, "阶段号越界 → 说不准" },
        };
        for (size_t q = 0; q < sizeof Q / sizeof Q[0]; q++) {
            uint32_t got = 0xDEADBEEFu;
            const int rc = s2a_libpack_stage_sbuf_slots(slp, kb[Q[q].c], Q[q].nvn, Q[q].topo, &got);
            char what[512]; snprintf(what, sizeof what, "存储槽集合：%s", Q[q].what);   // 够放最长的说明：截在汉字中间会让输出不是合法 UTF-8，负控的断言匹配也对不上
            CHECK(rc == Q[q].rc && got == Q[q].want, what);
        }
        {   // 库里没有的键、空参数：说不准，集合清零，不崩
            const uint8_t absent[8] = { 0xde, 0xad, 0xbe, 0xef, 0x00, 0x11, 0x22, 0x33 };
            uint32_t got = 0xDEADBEEFu;
            CHECK(s2a_libpack_stage_sbuf_slots(slp, absent, 0, NULL, &got) == 1 && got == 0, "存储槽集合：库里没有这个键 → 说不准、集合清零");
            got = 0xDEADBEEFu; CHECK(s2a_libpack_stage_sbuf_slots(NULL, kb[0], 0, NULL, &got) == 1 && got == 0, "存储槽集合：库句柄为空 → 说不准");
            got = 0xDEADBEEFu; CHECK(s2a_libpack_stage_sbuf_slots(slp, NULL, 0, NULL, &got) == 1 && got == 0, "存储槽集合：键为空 → 说不准");
            CHECK(s2a_libpack_stage_sbuf_slots(slp, kb[0], 0, NULL, NULL) == 1, "存储槽集合：没给结果指针 → 说不准、不崩");
        }
        CHECK(s2a_libpack_hits() == sh0 && s2a_libpack_misses() == sm0 && s2a_libpack_rejects() == sr0, "存储槽集合：只读，不动命中 / 没有 / 拒收计数");

        // 与 program_v1 的合成对账：同一个键，合成出的 storage 绑定的 nvnSlot 集合必须落在这里报的集合里（这里的集合只许比合成的多，不许少）；
        //   标准夹具（顶点段 sbuf reg 7，片元段没有存储）两边恰好相等
        uint8_t keys[6][8] = {{0}};
        const uint8_t kv[8] = { 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef };
        const uint8_t kp[8] = { 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe };
        memcpy(keys[0], kv, 8); memcpy(keys[1], kp, 8);
        uint8_t *j = NULL; size_t jl = 0; char w[192] = "";
        const int crc = slp ? s2a_libpack_program_v1(slp, keys, 0x3, NULL, 1, "sha256-aaa", "closure-x", &j, &jl, w, sizeof w) : -9;
        CHECK(crc == 0 && j, "对账：标准 vs+fs 夹具合成命中");
        if (crc) printf("  合成没有命中（rc=%d）：%s\n", crc, w);
        for (unsigned st = 0; st < 2 && j; st++) {
            uint32_t composed = 0, reported = 0;
            const char *want_stage = st ? "\"kind\":\"storage\",\"stage\":\"fs\"" : "\"kind\":\"storage\",\"stage\":\"vs\"";
            for (const char *p = (const char *)j; p && (p = strstr(p, want_stage)); p++) {
                const char *end = strchr(p, '}'), *nv = strstr(p, "\"nvnSlot\":");
                if (nv && end && nv < end) composed |= 1u << strtoul(nv + 10, NULL, 10);
            }
            CHECK(s2a_libpack_stage_sbuf_slots(slp, keys[st], st, NULL, &reported) == 0, "对账：标准夹具读得到");
            CHECK((composed & ~reported) == 0, "对账：合成出的存储槽都在报告的集合里（不许少报）");
            CHECK(composed == reported && reported == (st ? 0u : 0x80u), st ? "对账：片元段没有存储槽，两边都空" : "对账：顶点段两边都是槽 7（0x80）");
        }
        free(j);
        s2a_libpack_close(slp);
        { char path[400]; snprintf(path, sizeof path, "%s/lib.idx", g_dir); unlink(path); snprintf(path, sizeof path, "%s/lib.000.pak", g_dir); unlink(path); rmdir(g_dir); }
        snprintf(g_dir, sizeof g_dir, "%s", tmpl);
    }

    {   // 顶点输入类型闸：SPIR-V 输入类型与本笔顶点格式数值类不一致 → 拒收退回现编（Vulkan 未定义行为）
        snprintf(g_dir, sizeof g_dir, "%s/vstypes", tmpl);
        CHECK(mkdir(g_dir, 0700) == 0, "create vs input type pack directory");
        uint8_t *j = NULL; size_t jl = 0; char w[192] = "";
        struct s2a_libpack_gfx gfx = { .attr_types_valid = 1 };
        // 夹具 VS 的 location 1 / 3 是 vec4 float：全 Float 放行
        CHECK(c0_program(&gfx, VS_JSON, libpack_vert_spv, sizeof libpack_vert_spv, PS_JSON, libpack_frag_spv, sizeof libpack_frag_spv, &j, &jl, w, sizeof w) == S2A_LIBPACK_HIT && j,
              "vs input types: all Float formats accept float SPIR-V inputs");
        free(j); j = NULL; w[0] = 0;
        gfx.attr_types = 1ull << (2 * 1);   // location 1 = Uint
        int rc = c0_program(&gfx, VS_JSON, libpack_vert_spv, sizeof libpack_vert_spv, PS_JSON, libpack_frag_spv, sizeof libpack_frag_spv, &j, &jl, w, sizeof w);
        CHECK(rc == S2A_LIBPACK_REJECT && !j && strstr(w, "vertex_input_type") && strstr(w, "location 1") && strstr(w, "float") && strstr(w, "uint"),
              "vs input types: Uint format vs float input → reject naming location and both classes");
        j = NULL; w[0] = 0;
        gfx.attr_types = 2ull << (2 * 3);   // location 3 = Sint
        rc = c0_program(&gfx, VS_JSON, libpack_vert_spv, sizeof libpack_vert_spv, PS_JSON, libpack_frag_spv, sizeof libpack_frag_spv, &j, &jl, w, sizeof w);
        CHECK(rc == S2A_LIBPACK_REJECT && !j && strstr(w, "location 3") && strstr(w, "sint"),
              "vs input types: Sint format vs float input → reject naming location 3 and sint");
        j = NULL; w[0] = 0;
        gfx.attr_types = (1ull << (2 * 1)) | (2ull << (2 * 3)); gfx.attr_types_valid = 0;
        rc = c0_program(&gfx, VS_JSON, libpack_vert_spv, sizeof libpack_vert_spv, PS_JSON, libpack_frag_spv, sizeof libpack_frag_spv, &j, &jl, w, sizeof w);
        CHECK(rc == S2A_LIBPACK_HIT && j, "vs input types: no attr_types_valid → check skipped");
        free(j);
        char p[400];
        snprintf(p, sizeof p, "%s/lib.idx", g_dir); unlink(p);
        snprintf(p, sizeof p, "%s/lib.000.pak", g_dir); unlink(p);
        rmdir(g_dir);
        snprintf(g_dir, sizeof g_dir, "%s", tmpl);
    }
    {   // 顶点输入类型闸的正例：SPIR-V 声明 uvec4 location 0，绑定格式也是 Uint 时放行；同一模块按 Float 绑定则拒收
        snprintf(g_dir, sizeof g_dir, "%s/vsuint", tmpl);
        CHECK(mkdir(g_dir, 0700) == 0, "create vs uint input pack directory");
        static const uint32_t vs_uint_input[] = {
            0x07230203u, 0x00010300u, 0, 9, 0,
            0x00020011u, 1u,                                   // OpCapability Shader
            0x0003000eu, 0u, 1u,                               // OpMemoryModel Logical GLSL450
            0x0006000fu, 1u, 7u, 0x6e69616du, 0u, 6u,          // OpEntryPoint Vertex %7 "main" %6
            0x00040005u, 7u, 0x6e69616du, 0u,                  // OpName %7 "main"
            0x00040047u, 6u, 30u, 0u,                          // OpDecorate %6 Location 0
            0x00020013u, 1u,                                   // OpTypeVoid %1
            0x00030021u, 2u, 1u,                               // OpTypeFunction %2 %1
            0x00040015u, 3u, 32u, 0u,                          // OpTypeInt %3 32 0
            0x00040017u, 4u, 3u, 4u,                           // OpTypeVector %4 %3 4
            0x00040020u, 5u, 1u, 4u,                           // OpTypePointer %5 Input %4
            0x0004003bu, 5u, 6u, 1u,                           // OpVariable %5 %6 Input
            0x00050036u, 1u, 7u, 0u, 2u,                       // OpFunction %1 %7 None %2
            0x000200f8u, 8u,                                   // OpLabel %8
            0x000100fdu,                                       // OpReturn
            0x00010038u,                                       // OpFunctionEnd
        };
        const char *vs_uint_json =
            "{\"key\":\"0123456789abcdef_b\",\"stage\":\"vs\",\"dm_ctl\":\"0123456789abcdef\",\"bindings\":[],"
            "\"vertex_inputs\":[{\"location\":0}]}";
        uint8_t *j = NULL; size_t jl = 0; char w[192] = "";
        struct s2a_libpack_gfx gfx = { .attr_types_valid = 1, .attr_types = 1ull };
        CHECK(c0_program(&gfx, vs_uint_json, vs_uint_input, sizeof vs_uint_input, PS_JSON, libpack_frag_spv, sizeof libpack_frag_spv, &j, &jl, w, sizeof w) == S2A_LIBPACK_HIT && j,
              "vs input types: Uint format accepts uvec4 input");
        free(j); j = NULL; w[0] = 0;
        gfx.attr_types = 0;
        CHECK(c0_program(&gfx, vs_uint_json, vs_uint_input, sizeof vs_uint_input, PS_JSON, libpack_frag_spv, sizeof libpack_frag_spv, &j, &jl, w, sizeof w) == S2A_LIBPACK_REJECT && !j &&
              strstr(w, "vertex_input_type") && strstr(w, "location 0") && strstr(w, "uint") && strstr(w, "float"),
              "vs input types: Float format rejects uvec4 input naming both classes");
        char p[400];
        snprintf(p, sizeof p, "%s/lib.idx", g_dir); unlink(p);
        snprintf(p, sizeof p, "%s/lib.000.pak", g_dir); unlink(p);
        rmdir(g_dir);
        snprintf(g_dir, sizeof g_dir, "%s", tmpl);
    }

    s2a_libpack_close(lp);
    char cleanup[400];
    snprintf(cleanup, sizeof cleanup, "%s/lib.idx", tmpl); unlink(cleanup);
    snprintf(cleanup, sizeof cleanup, "%s/lib.000.pak", tmpl); unlink(cleanup);
    snprintf(cleanup, sizeof cleanup, "%s/bad/lib.idx", tmpl); unlink(cleanup);
    snprintf(cleanup, sizeof cleanup, "%s/bad", tmpl); rmdir(cleanup);
    fragment_adapt_test(tmpl);
    rmdir(tmpl);
    {   // 片元输出映射：期望值按汇编源手算（location 1 vec4 = 0xF0；location 3 分量 1..2 = 0x6000；FragDepth 不占颜色目标）
        uint32_t m = 0;
        CHECK(s2a_libpack_spv_frag_outputs((const uint8_t *)FO1_SPV, sizeof FO1_SPV, &m) == 0 && m == 0x60F0u, "片元输出映射：loc1 vec4 + loc3.yz → 0x60F0，内建深度不占");
        m = 0;
        CHECK(s2a_libpack_spv_frag_outputs(libpack_frag_spv, sizeof libpack_frag_spv, &m) == 0 && m == 0xFu, "片元输出映射：样本片元 location 0 vec4 → 0xF");
        CHECK(s2a_libpack_spv_frag_outputs((const uint8_t *)FO2_SPV, sizeof FO2_SPV, &m) != 0, "片元输出映射：数组输出读不懂 → 不出");
        CHECK(s2a_libpack_spv_frag_outputs(libpack_frag_spv, 12, &m) != 0, "片元输出映射：截断模块拒");
    }
    {   // 能力核：用不上的 Float64 / Int64 声明删掉（其余字不动），真用到的 / Int64Atomics 拒
        uint32_t m[sizeof CAP_UNUSED_SPV / 4]; memcpy(m, CAP_UNUSED_SPV, sizeof m);
        size_t n = sizeof m; char cw[128] = "";
        const uint64_t c0 = s2a_libpack_caps_stripped();
        const uint32_t want[] = { 0x07230203u, 0x00010000u, 0u, 3u, 0u, 0x00020011u, 1u, 0x00040015u, 1u, 32u, 0u, 0x00030016u, 2u, 32u };
        CHECK(s2a_libpack_spv_admit_caps((uint8_t *)m, &n, cw, sizeof cw) == 0 && n == sizeof want && !memcmp(m, want, sizeof want),
              "能力核：无 64 位类型 → 删 Float64 + Int64 两条，留 Shader 与类型");
        CHECK(s2a_libpack_caps_stripped() == c0 + 1, "能力核：删过能力声明的模块计 1 条（libpack_caps_stripped）");
        size_t n2 = n;
        CHECK(s2a_libpack_spv_admit_caps((uint8_t *)m, &n2, cw, sizeof cw) == 0 && n2 == n, "能力核：再核一遍不变（幂等）");
        CHECK(s2a_libpack_caps_stripped() == c0 + 1, "能力核：再核一遍没删东西，不再计");
        uint32_t f[sizeof CAP_F64_SPV / 4]; memcpy(f, CAP_F64_SPV, sizeof f); n = sizeof f; cw[0] = 0;
        CHECK(s2a_libpack_spv_admit_caps((uint8_t *)f, &n, cw, sizeof cw) == -1 && strstr(cw, "fp64_type_used") && strstr(cw, "Float64") && n == sizeof f,
              "能力核：OpTypeFloat 64 → 拒，原因 fp64_type_used");
        uint32_t fc[sizeof CAP_F64_CONST_SPV / 4]; memcpy(fc, CAP_F64_CONST_SPV, sizeof fc); n = sizeof fc; cw[0] = 0;
        CHECK(s2a_libpack_spv_admit_caps((uint8_t *)fc, &n, cw, sizeof cw) == -1 && strstr(cw, "fp64_type_used") && n == sizeof fc
              && !memcmp(fc, CAP_F64_CONST_SPV, sizeof fc), "能力核：只有 64 位常量类型、没有运算 → 拒收（不是删能力），模块原样");
        uint32_t a[sizeof CAP_I64A_SPV / 4]; memcpy(a, CAP_I64A_SPV, sizeof a); n = sizeof a; cw[0] = 0;
        CHECK(s2a_libpack_spv_admit_caps((uint8_t *)a, &n, cw, sizeof cw) == -1 && strstr(cw, "int64_atomics_used") && strstr(cw, "Int64Atomics"), "能力核：Int64Atomics → 拒，原因 int64_atomics_used");
        CHECK(s2a_libpack_caps_stripped() == c0 + 1, "能力核：拒收的模块不计入删能力计数");
        uint32_t ok[sizeof CS_SPV / 4]; memcpy(ok, CS_SPV, sizeof ok); n = sizeof ok;
        CHECK(s2a_libpack_spv_admit_caps((uint8_t *)ok, &n, cw, sizeof cw) == 0 && n == sizeof CS_SPV, "能力核：无能力声明的模块原样过");
    }
    {   // 片元像素锁：声明（能力 / 扩展 / 执行模式）一律删；真有临界区的两条指令也删、按模块计 libpack_interlock_dropped。期望值按 SPIR-V 编码手写
        enum { MAXW = 64 };
        uint32_t m[MAXW]; size_t k = 0;
        #define W(x) (m[k++] = (x))
        #define EXT(str) do { const char s_[] = str; const uint32_t nw_ = (uint32_t)((sizeof s_ + 3) / 4); W((nw_ + 1) << 16 | 10u); \
                              memset(&m[k], 0, nw_ * 4); memcpy(&m[k], s_, sizeof s_); k += nw_; } while (0)
        W(0x07230203u); W(0x00010000u); W(0u); W(3u); W(0u);
        W(0x00020011u); W(1u);                       // OpCapability Shader
        W(0x00020011u); W(5378u);                    // OpCapability FragmentShaderPixelInterlockEXT
        EXT("SPV_EXT_fragment_shader_interlock");    // 34 字节 → 9 字 + 头 = 10 字
        EXT("SPV_X");                                // 别的扩展：保留
        W(0x00030010u); W(1u); W(5366u);             // OpExecutionMode %1 PixelInterlockOrderedEXT
        W(0x00040015u); W(1u); W(32u); W(0u);        // OpTypeInt 32 0
        const size_t decl_end = k;
        W(0x000114F4u); W(0x000114F5u);              // OpBeginInvocationInterlockEXT / OpEndInvocationInterlockEXT
        const size_t full = k;
        uint32_t want[MAXW]; size_t wk = 0;
        want[wk++] = 0x07230203u; want[wk++] = 0x00010000u; want[wk++] = 0u; want[wk++] = 3u; want[wk++] = 0u;
        want[wk++] = 0x00020011u; want[wk++] = 1u;
        want[wk++] = 3u << 16 | 10u; { const char x[] = "SPV_X"; memset(&want[wk], 0, 8); memcpy(&want[wk], x, sizeof x); wk += 2; }
        want[wk++] = 0x00040015u; want[wk++] = 1u; want[wk++] = 32u; want[wk++] = 0u;
        #undef W
        #undef EXT
        uint32_t d[MAXW]; memcpy(d, m, decl_end * 4); size_t n = decl_end * 4; char cw[128] = "";
        const uint64_t c0 = s2a_libpack_caps_stripped(), i0 = s2a_libpack_interlock_dropped();
        CHECK(s2a_libpack_spv_admit_caps((uint8_t *)d, &n, cw, sizeof cw) == 0 && n == wk * 4 && !memcmp(d, want, wk * 4),
              "像素锁：只有声明 → 删能力 / 扩展名 / 执行模式三样，别的扩展与类型原样");
        CHECK(s2a_libpack_caps_stripped() == c0 + 1 && s2a_libpack_interlock_dropped() == i0, "像素锁：只有声明 → 记删能力 1 条，不记丢互锁");
        size_t n2 = n;
        CHECK(s2a_libpack_spv_admit_caps((uint8_t *)d, &n2, cw, sizeof cw) == 0 && n2 == n && s2a_libpack_caps_stripped() == c0 + 1, "像素锁：再核一遍不变、不再计");
        uint32_t f[MAXW]; memcpy(f, m, full * 4); n = full * 4;
        CHECK(s2a_libpack_spv_admit_caps((uint8_t *)f, &n, cw, sizeof cw) == 0 && n == wk * 4 && !memcmp(f, want, wk * 4),
              "像素锁：有临界区 → 不拒收，两条互锁指令也删，结果同上");
        CHECK(s2a_libpack_interlock_dropped() == i0 + 1 && s2a_libpack_caps_stripped() == c0 + 2, "像素锁：有临界区 → 丢互锁计 1 条（libpack_interlock_dropped）");
    }
    if (fails) { printf("libpack_vk_test: %d FAIL\n", fails); return 1; }
    printf("libpack_vk_test: all checks passed\n");
    return 0;
}
