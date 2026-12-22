// #1403：图形 storage buffer 描述符的编译结果 provenance 宿主回归。
//
// 这里原样链接生产 parser（nvn_vk_program_result.c），只验证：
//   * 编译结果的 nvnSlot / uboSlot+uboOffset / uboPtr / rw 被读成明确的运行时来源；
//   * 越界 nvnSlot、非布尔 rw 准确拒绝；
//   * 没有映射的 storage binding 保持 kind=0，运行时必须报红而不是猜槽位。
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>
#include "direct/jv.h"
#include "direct/spirv_gmem.h"

#include "nvn/nvn_vk_program_result.h"
// warp_lanes 按复杂度判、不计时（墙钟上限负载一高就误红）：它是头内 static inline，这里把它调的 jv 入口换成计数壳。
//   入参覆盖大半个文档的调用（整份 / 整个依赖数组）每次都从头扫一遍：线性实现是常数次，按下标逐项取（12-11 塌陷的平方写法）是 N 次
static size_t g_jv_big;      // 入参长度 ≥ 它才算一次「整份扫」；0 = 不计
static int g_jv_big_calls;
static void jv_count(struct s2a_jv v) { if (g_jv_big && v.n >= g_jv_big) g_jv_big_calls++; }
static int counted_obj_find(struct s2a_jv o, const char *k, struct s2a_jv *out) { jv_count(o); return s2a_jv_obj_find(o, k, out); }
static int counted_is_array(struct s2a_jv v) { jv_count(v); return s2a_jv_is_array(v); }
static int counted_arr_count(struct s2a_jv v) { jv_count(v); return s2a_jv_arr_count(v); }
__attribute__((unused)) static int counted_arr_item(struct s2a_jv v, int i, struct s2a_jv *out) { jv_count(v); return s2a_jv_arr_item(v, i, out); }
static int counted_arr_begin(struct s2a_jv v, struct s2a_jv_it *it) { jv_count(v); return s2a_jv_arr_begin(v, it); }
#define s2a_jv_obj_find counted_obj_find
#define s2a_jv_is_array counted_is_array
#define s2a_jv_arr_count counted_arr_count
#define s2a_jv_arr_item counted_arr_item
#define s2a_jv_arr_begin counted_arr_begin
#include "nvn/nvn_vk_warp_lanes.h"
#undef s2a_jv_obj_find
#undef s2a_jv_is_array
#undef s2a_jv_arr_count
#undef s2a_jv_arr_item
#undef s2a_jv_arr_begin
#include "tbuf_spirv_fixtures.h"


// 编译器给「地址追不到存储缓冲」的全局访存出的物理指针模块：池表绑定 set0/binding0，表后数据区由
// OpCompositeConstruct + OpBitcast + OpConvertUToPtr 访问；另外两条固定的访问位图记位（AtomicOr）形状。
static uint32_t gmem_w[512];
static size_t gmem_nw;
static void gm_op(uint32_t opc, const uint32_t *a, uint32_t n) {
    gmem_w[gmem_nw++] = ((n + 1) << 16) | opc;
    for (uint32_t i = 0; i < n; i++) gmem_w[gmem_nw++] = a[i];
}
static size_t gmem_write_module(int notes_n) {
    const uint32_t hdr[5] = {0x07230203u, 0x00010500u, 0, 256, 0};
    memcpy(gmem_w, hdr, sizeof hdr); gmem_nw = 5;
    uint32_t a[8];
    a[0] = SpvCapabilityInt64; gm_op(SpvOpCapability, a, 1);
    a[0] = SpvCapabilityPhysicalStorageBufferAddresses; gm_op(SpvOpCapability, a, 1);
    a[0] = SpvAddressingModelPhysicalStorageBuffer64; a[1] = SpvMemoryModelGLSL450; gm_op(SpvOpMemoryModel, a, 2);
    a[0] = 10; a[1] = 32; a[2] = 0; gm_op(SpvOpTypeInt, a, 3);                          // u32
    a[0] = 14; a[1] = 64; a[2] = 0; gm_op(SpvOpTypeInt, a, 3);                          // u64（id 避开能力枚举值 11）
    a[0] = 12; a[1] = 10; a[2] = 2; gm_op(SpvOpTypeVector, a, 3);                       // v2u32
    a[0] = 15; a[1] = SpvStorageClassPhysicalStorageBuffer; a[2] = 10; gm_op(SpvOpTypePointer, a, 3);
    a[0] = 30; a[1] = 10; gm_op(SpvOpTypeRuntimeArray, a, 2);
    a[0] = 31; a[1] = 30; gm_op(SpvOpTypeStruct, a, 2);
    a[0] = 32; a[1] = SpvStorageClassStorageBuffer; a[2] = 31; gm_op(SpvOpTypePointer, a, 3);
    a[0] = 33; a[1] = SpvStorageClassStorageBuffer; a[2] = 10; gm_op(SpvOpTypePointer, a, 3);
    a[0] = 20; a[1] = SpvDecorationDescriptorSet; a[2] = 0; gm_op(SpvOpDecorate, a, 3);
    a[0] = 20; a[1] = SpvDecorationBinding; a[2] = 0; gm_op(SpvOpDecorate, a, 3);
    a[0] = 20; a[1] = SpvDecorationNonWritable; gm_op(SpvOpDecorate, a, 2);
    a[0] = 31; a[1] = SpvDecorationBlock; gm_op(SpvOpDecorate, a, 2);
    a[0] = 31; a[1] = 0; a[2] = SpvDecorationOffset; a[3] = 0; gm_op(SpvOpMemberDecorate, a, 4);
    a[0] = 30; a[1] = SpvDecorationArrayStride; a[2] = 4; gm_op(SpvOpDecorate, a, 3);
    a[0] = 32; a[1] = 20; a[2] = SpvStorageClassStorageBuffer; gm_op(SpvOpVariable, a, 3);
    a[0] = 10; a[1] = 40; a[2] = 0; gm_op(SpvOpConstant, a, 3);                         // 常量 0
    a[0] = 33; a[1] = 50; a[2] = 20; a[3] = 40; a[4] = 40; gm_op(SpvOpAccessChain, a, 5);
    uint32_t nxt = 100;
    uint32_t cc[4] = {12, 0, 40, 40}, bc[3] = {14, 0, 0}, cv[3] = {15, 0, 0};
    // 一组物理指针访问：读、写、原子各一。
    cc[1] = nxt; gm_op(SpvOpCompositeConstruct, cc, 4); uint32_t comp = nxt++;
    bc[1] = nxt; bc[2] = comp; gm_op(SpvOpBitcast, bc, 3); uint32_t b64 = nxt++;
    cv[1] = nxt; cv[2] = b64; gm_op(SpvOpConvertUToPtr, cv, 3); uint32_t ptr = nxt++;
    a[0] = 10; a[1] = nxt++; a[2] = ptr; a[3] = SpvMemoryAccessAlignedMask; a[4] = 4; gm_op(SpvOpLoad, a, 5);
    cc[1] = nxt; gm_op(SpvOpCompositeConstruct, cc, 4); comp = nxt++;
    bc[1] = nxt; bc[2] = comp; gm_op(SpvOpBitcast, bc, 3); b64 = nxt++;
    cv[1] = nxt; cv[2] = b64; gm_op(SpvOpConvertUToPtr, cv, 3); ptr = nxt++;
    // 真实翻译器先算地址再算值：Store / 原子前可以夹值表达式指令（局部读、位运算），指针结果不紧跟 Convert。
    a[0] = 10; a[1] = nxt++; a[2] = 40; a[3] = 40; gm_op(SpvOpIAdd, a, 4);
    a[0] = ptr; a[1] = 40; a[2] = SpvMemoryAccessAlignedMask; a[3] = 4; gm_op(SpvOpStore, a, 4);
    cc[1] = nxt; gm_op(SpvOpCompositeConstruct, cc, 4); comp = nxt++;
    bc[1] = nxt; bc[2] = comp; gm_op(SpvOpBitcast, bc, 3); b64 = nxt++;
    cv[1] = nxt; cv[2] = b64; gm_op(SpvOpConvertUToPtr, cv, 3); ptr = nxt++;
    a[0] = 10; a[1] = nxt++; a[2] = 40; a[3] = 40; gm_op(SpvOpIAdd, a, 4);
    a[0] = 10; a[1] = nxt++; a[2] = ptr; a[3] = 40; a[4] = 40; a[5] = 40; gm_op(SpvOpAtomicIAdd, a, 6);
    for (int k = 0; k < notes_n; k++) {   // 访问位图记位的固定形状（Load + Bitcast + AtomicOr）
        cc[1] = nxt; gm_op(SpvOpCompositeConstruct, cc, 4); comp = nxt++;
        bc[1] = nxt; bc[2] = comp; gm_op(SpvOpBitcast, bc, 3); b64 = nxt++;
        cv[1] = nxt; cv[2] = b64; gm_op(SpvOpConvertUToPtr, cv, 3); ptr = nxt++;
        uint32_t lid = nxt++;
        a[0] = 10; a[1] = lid; a[2] = ptr; gm_op(SpvOpLoad, a, 3);
        uint32_t bid = nxt++;
        a[0] = 10; a[1] = bid; a[2] = lid; gm_op(SpvOpBitcast, a, 3);
        a[0] = 10; a[1] = nxt++; a[2] = ptr; a[3] = 40; a[4] = 40; a[5] = bid; gm_op(SpvOpAtomicOr, a, 6);
    }
    return gmem_nw;
}

static int fails;
#define CHECK(cond, what) do { if (!(cond)) { printf("FAIL: %s\n", what); fails++; } } while (0)

static const char *k_spirv = "AwIjBwABAwAAAAAAAQAAAAAAAAA=";

static int parse_json(const char *bindings, struct fd_program *p, char *why, size_t cap) {
    char json[4096];
    int texture = strstr(bindings, "\"kind\":\"texture\"") != NULL;
    const char *vs = texture ? (strstr(bindings, "\"count\":64") ? S2A_TEST_VERT_64 : S2A_TEST_VERT_1) : k_spirv;
    const char *fs = texture ? S2A_TEST_FRAG_1 : k_spirv;
    int n = snprintf(json, sizeof json,
        "{\"schema\":\"s2a-direct-program-v1\",\"content\":{"
        "\"stages\":[{\"stage\":\"vs\",\"spirv\":\"%s\"},{\"stage\":\"fs\",\"spirv\":\"%s\"}],"
        "\"bindings\":[%s]}}", vs, fs, bindings);
    if (n <= 0 || (size_t)n >= sizeof json) return -2;
    memset(p, 0, sizeof *p);
    return nvn_vk_program_parse_graphics((const uint8_t *)json, (size_t)n, p, why, cap);
}

static int parse_v2(const char *bindings, struct fd_program *p, char *why, size_t cap) {
    char json[4096];
    int texture = strstr(bindings, "\"kind\":\"texture\"") != NULL;
    int n = snprintf(json, sizeof json,
        "{\"schema\":\"s2a-direct-program-v2\",\"content\":{\"contract\":\"s2a-direct-program-content-v2\","
        "\"stages\":[{\"stage\":\"vs\",\"spirv\":\"%s\"},{\"stage\":\"fs\",\"spirv\":\"%s\"}],"
        "\"bindings\":[%s]}}", texture ? S2A_TEST_VERT_1 : k_spirv, texture ? S2A_TEST_FRAG_1 : k_spirv, bindings);
    if (n <= 0 || (size_t)n >= sizeof json) return -2;
    memset(p, 0, sizeof *p);
    return nvn_vk_program_parse_graphics((const uint8_t *)json, (size_t)n, p, why, cap);
}

static int parse_mesh_json(const char *stages, const char *bindings, struct fd_program *p, char *why, size_t cap) {
    char json[4096];
    int n = snprintf(json, sizeof json,
        "{\"schema\":\"s2a-direct-program-v2\",\"content\":{\"contract\":\"s2a-direct-program-content-v2\","
        "\"stages\":[%s],\"bindings\":[%s]}}", stages, bindings);
    if (n <= 0 || (size_t)n >= sizeof json) return -2;
    memset(p, 0, sizeof *p); why[0] = 0;
    return nvn_vk_program_parse_graphics((const uint8_t *)json, (size_t)n, p, why, cap);
}
static void t_mesh_result(void) {
    struct fd_program p; char why[256]; int rc;
    static const char mesh_bindings[] =
        "{\"stage\":\"program\",\"kind\":\"support\",\"set\":0,\"binding\":0,\"count\":1},"
        "{\"stage\":\"ts\",\"kind\":\"mesh\",\"set\":1,\"binding\":3,\"count\":1},"
        "{\"stage\":\"ms\",\"kind\":\"mesh\",\"set\":1,\"binding\":4,\"count\":1}";
    char stages[1024];
    snprintf(stages, sizeof stages,
        "{\"stage\":\"fs\",\"spirv\":\"%s\"},{\"stage\":\"ts\",\"spirv\":\"%s\"},{\"stage\":\"ms\",\"spirv\":\"%s\"}", k_spirv, k_spirv, k_spirv);
    rc = parse_mesh_json(stages, mesh_bindings, &p, why, sizeof why);
    CHECK(rc == 0 && p.stage[1].present && p.stage[3].present && p.stage[4].present, "mesh result ts+ms+fs parses");
    CHECK(p.stage[3].stage_kind == FD_STAGE_KIND_TASK && p.stage[4].stage_kind == FD_STAGE_KIND_MESH,
          "mesh result carries stage_kind task/mesh (0/1 slots untouched)");
    CHECK(p.stage[0].stage_kind == 0 && p.stage[1].stage_kind == 0, "normal stages keep stage_kind 0");
    CHECK(p.binding_count == 3 && p.bindings[1].kind == 6 && p.bindings[2].kind == 6 &&
          p.bindings[1].stage_idx == 3 && p.bindings[2].stage_idx == 4 && !strcmp(p.bindings[1].stage, "ts") &&
          !strcmp(p.bindings[2].stage, "ms") && p.bindings[1].set == 1 && p.bindings[1].binding == 3 &&
          p.bindings[2].set == 1 && p.bindings[2].binding == 4 && p.bindings[1].count == 1 && p.bindings[2].count == 1,
          "mesh bindings parse as kind 6 on ts/ms slots");
    if (!rc) nvn_vk_program_free(&p);

    snprintf(stages, sizeof stages, "{\"stage\":\"ms\",\"spirv\":\"%s\"}", k_spirv);
    rc = parse_mesh_json(stages,
        "{\"stage\":\"program\",\"kind\":\"support\",\"set\":0,\"binding\":0,\"count\":1},"
        "{\"stage\":\"ms\",\"kind\":\"mesh\",\"set\":1,\"binding\":3,\"count\":1}", &p, why, sizeof why);
    CHECK(rc == 0 && p.stage[4].present && p.stage[4].stage_kind == FD_STAGE_KIND_MESH && !p.stage[1].present &&
          p.binding_count == 2 && p.bindings[1].kind == 6, "mesh-only program (no task, no fragment) parses");
    if (!rc) nvn_vk_program_free(&p);

    snprintf(stages, sizeof stages, "{\"stage\":\"fs\",\"spirv\":\"%s\"},{\"stage\":\"ts\",\"spirv\":\"%s\"}", k_spirv, k_spirv);
    rc = parse_mesh_json(stages, mesh_bindings, &p, why, sizeof why);
    CHECK(rc != 0 && strstr(why, "task stage requires a mesh stage") != NULL, "negative: task without mesh stage is rejected");
    if (!rc) nvn_vk_program_free(&p);

    snprintf(stages, sizeof stages, "{\"stage\":\"vs\",\"spirv\":\"%s\"},{\"stage\":\"ms\",\"spirv\":\"%s\"}", k_spirv, k_spirv);
    rc = parse_mesh_json(stages, mesh_bindings, &p, why, sizeof why);
    CHECK(rc != 0 && strstr(why, "mesh program has a vertex or geometry stage") != NULL, "negative: mesh with vertex stage is rejected");
    if (!rc) nvn_vk_program_free(&p);

    snprintf(stages, sizeof stages, "{\"stage\":\"tcs\",\"spirv\":\"%s\"},{\"stage\":\"ms\",\"spirv\":\"%s\"}", k_spirv, k_spirv);
    rc = parse_mesh_json(stages, mesh_bindings, &p, why, sizeof why);
    CHECK(rc != 0 && strstr(why, "mesh program has a non-task stage in slot 3") != NULL, "negative: mesh with hull stage is rejected");
    if (!rc) nvn_vk_program_free(&p);

    snprintf(stages, sizeof stages, "{\"stage\":\"fs\",\"spirv\":\"%s\"},{\"stage\":\"ts\",\"spirv\":\"%s\"},{\"stage\":\"ms\",\"spirv\":\"%s\"}", k_spirv, k_spirv, k_spirv);
    rc = parse_mesh_json(stages,
        "{\"stage\":\"fs\",\"kind\":\"mesh\",\"set\":1,\"binding\":3,\"count\":1}", &p, why, sizeof why);
    CHECK(rc != 0 && strstr(why, "invalid mesh binding") != NULL, "negative: mesh binding on fragment stage is rejected");
    if (!rc) nvn_vk_program_free(&p);
    rc = parse_mesh_json(stages,
        "{\"stage\":\"ts\",\"kind\":\"mesh\",\"set\":1,\"binding\":3,\"count\":1,\"slot\":0}", &p, why, sizeof why);
    CHECK(rc != 0 && strstr(why, "invalid mesh binding") != NULL, "negative: mesh binding with guest slot is rejected");
    if (!rc) nvn_vk_program_free(&p);
    rc = parse_mesh_json(stages,
        "{\"stage\":\"ts\",\"kind\":\"mesh\",\"set\":1,\"binding\":3,\"count\":2}", &p, why, sizeof why);
    CHECK(rc != 0 && strstr(why, "invalid mesh binding") != NULL, "negative: mesh binding array count != 1 is rejected");
    if (!rc) nvn_vk_program_free(&p);
    {
        char json[1024];
        int n = snprintf(json, sizeof json, "{\"schema\":\"s2a-direct-program-v1\",\"content\":{\"stages\":[{\"stage\":\"fs\",\"spirv\":\"%s\"},{\"stage\":\"ms\",\"spirv\":\"%s\"}],\"bindings\":[{\"stage\":\"ms\",\"kind\":\"mesh\",\"set\":1,\"binding\":3,\"count\":1}]}}", k_spirv, k_spirv);
        memset(&p, 0, sizeof p); why[0] = 0;
        rc = nvn_vk_program_parse_graphics((const uint8_t *)json, (size_t)n, &p, why, sizeof why);
        CHECK(rc != 0 && strstr(why, "invalid mesh binding") != NULL, "negative: mesh binding requires v2 result");
        if (!rc) nvn_vk_program_free(&p);
    }
}

// ---- 两段接口核对（nvn_vk_spirv_link_ok）用的最小 SPIR-V：只含核对要读的指令，不是可装载的模块 ----
struct spv { uint32_t w[256]; size_t n; };
static void spv_begin(struct spv *m) { m->n = 0; uint32_t h[5] = {0x07230203u, 0x00010300u, 0, 64, 0}; for (int i = 0; i < 5; i++) m->w[m->n++] = h[i]; }
static void spv_op(struct spv *m, uint32_t op, int nargs, const uint32_t *a) { m->w[m->n++] = ((uint32_t)(nargs + 1) << 16) | op; for (int i = 0; i < nargs; i++) m->w[m->n++] = a[i]; }
// 一个用户接口变量：Location loc、存储类 storage（1 Input / 3 Output）。id 由调用方给，类型指针 %2（指向标量 / 向量 %1）
static void spv_var(struct spv *m, uint32_t id, uint32_t storage, int loc) {
    if (loc >= 0) { uint32_t d[3] = {id, 30, (uint32_t)loc}; spv_op(m, 71, 3, d); }
    uint32_t v[3] = {storage == 3 ? 2u : 3u, id, storage}; spv_op(m, 59, 3, v);
}
static void spv_types(struct spv *m) {   // %2 = 指向 %1 的 Output 指针，%3 = 指向 %1 的 Input 指针
    uint32_t p2[3] = {2, 3, 1}, p3[3] = {3, 1, 1}; spv_op(m, 32, 3, p2); spv_op(m, 32, 3, p3);
}
static void spv_perv(struct spv *m, uint32_t storage) {   // gl_PerVertex：结构体 %20 成员 0 带 BuiltIn Position，变量 %22 不带 Location
    uint32_t md[4] = {20, 0, 11, 0}; spv_op(m, 72, 4, md);
    uint32_t st[2] = {20, 1}; spv_op(m, 30, 2, st);
    uint32_t pt[3] = {21, storage, 20}; spv_op(m, 32, 3, pt);
    uint32_t v[3] = {21, 22, storage}; spv_op(m, 59, 3, v);
}
static int link(const struct spv *pre, const struct spv *fs, uint64_t *miss) {
    return nvn_vk_spirv_link_ok((const uint8_t *)pre->w, pre->n * 4, (const uint8_t *)fs->w, fs->n * 4, miss);
}
static void t_link(void) {
    struct spv vs, fs; uint64_t miss;
    // 对得上：顶点写 0、3（另有 gl_PerVertex 与 BuiltIn 变量），片元读 0、3
    spv_begin(&vs); { uint32_t b[3] = {12, 11, 0}; spv_op(&vs, 71, 3, b); } spv_types(&vs); spv_perv(&vs, 3); spv_var(&vs, 10, 3, 0); spv_var(&vs, 11, 3, 3);
    { uint32_t v[3] = {2, 12, 3}; spv_op(&vs, 59, 3, v); }   // %12 BuiltIn 输出，不带 Location
    spv_begin(&fs); spv_types(&fs); spv_var(&fs, 10, 1, 0); spv_var(&fs, 11, 1, 3);
    CHECK(link(&vs, &fs, &miss) == 1 && miss == 0, "两段对得上（内建块 / 内建变量不算用户接口）");
    // 片元多读一个 5：缺 5
    spv_var(&fs, 13, 1, 5);
    CHECK(link(&vs, &fs, &miss) == 0 && miss == (1ull << 5), "片元读了顶点没写的位置 5");
    // #2008 那种：顶点没有任何用户输出（只有 gl_PerVertex），片元读 0..6
    struct spv v0, f7; spv_begin(&v0); spv_types(&v0); spv_perv(&v0, 3);
    spv_begin(&f7); spv_types(&f7); for (int l = 0; l < 7; l++) spv_var(&f7, 30 + (uint32_t)l, 1, l);
    CHECK(link(&v0, &f7, &miss) == 0 && miss == 0x7f, "顶点没写用户输出、片元读 0..6");
    // 片元不读任何用户输入：对得上
    struct spv fe; spv_begin(&fe); spv_types(&fe); spv_perv(&fe, 1);
    CHECK(link(&v0, &fe, &miss) == 1 && miss == 0, "片元不读用户输入");
    // 认不全不下结论：片元有不带 Location 的用户输入 / 顶点读不了
    struct spv fu; spv_begin(&fu); spv_types(&fu); spv_var(&fu, 40, 1, -1); spv_var(&fu, 41, 1, 4);
    CHECK(link(&v0, &fu, &miss) == 1 && miss == 0, "片元有不带 Location 的用户输入：不下结论");
    CHECK(link(&v0, &f7, NULL) == 0, "missing 可为空");
    uint32_t junk[4] = {1, 2, 3, 4};
    CHECK(nvn_vk_spirv_link_ok((const uint8_t *)junk, sizeof junk, (const uint8_t *)f7.w, f7.n * 4, &miss) == 1, "上一段读不了：不下结论");
}

// ---- 顶点存储拆分（content.vertexCompute）：按 Ryujinx 顶点转计算的布局手搭一个最小计算版模块 ----
//   入口 GLCompute + LocalSize(lx, ly, lz)；描述符：vb_info（set 0 / 1，Uniform）、vertex_output（set 1 / 0，StorageBuffer）、
//   ib_data（set 2 / 0，UniformConstant），客体存储缓冲（set 1 / 3）、客体贴图（set 2 / 34）；extra = 再加一个 vb_data（set 2 / 2，顶点属性缓冲，回放没接）
static void b64(const uint8_t *in, size_t n, char *out) {
    static const char t[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t o = 0;
    for (size_t i = 0; i < n; i += 3) {
        uint32_t v = (uint32_t)in[i] << 16 | (i + 1 < n ? (uint32_t)in[i + 1] << 8 : 0) | (i + 2 < n ? in[i + 2] : 0);
        out[o++] = t[v >> 18 & 63]; out[o++] = t[v >> 12 & 63];
        out[o++] = i + 1 < n ? t[v >> 6 & 63] : '='; out[o++] = i + 2 < n ? t[v & 63] : '=';
    }
    out[o] = 0;
}
static void vc_module(char *out, uint32_t model, uint32_t lx, uint32_t ly, uint32_t lz, int extra) {   // extra 的第 1 位：加 vb_data；第 2 位：加一条 OpAtomicIAdd
    struct spv m; spv_begin(&m);
    { uint32_t a[4] = {model, 1, 0x6e69616d, 0}; spv_op(&m, 15, 4, a); }   // OpEntryPoint model %1 "main"
    { uint32_t a[5] = {1, 17, lx, ly, lz}; spv_op(&m, 16, 5, a); }       // OpExecutionMode %1 LocalSize
    static const uint32_t vars[6][4] = { {10, 0, 1, 2}, {11, 1, 0, 12}, {12, 2, 0, 0}, {13, 1, 3, 12}, {14, 2, 34, 0}, {15, 2, 2, 0} };   // id, set, binding, 存储类
    for (int i = 0; i < (extra & 1 ? 6 : 5); i++) {
        uint32_t ds[3] = {vars[i][0], 34, vars[i][1]}, bd[3] = {vars[i][0], 33, vars[i][2]}, v[3] = {2, vars[i][0], vars[i][3]};
        spv_op(&m, 71, 3, ds); spv_op(&m, 71, 3, bd); spv_op(&m, 59, 3, v);
    }
    if (extra & 2) { uint32_t a[6] = {1, 40, 13, 1, 1, 1}; spv_op(&m, 234, 6, a); }   // OpAtomicIAdd
    b64((const uint8_t *)m.w, m.n * 4, out);
}
// 结果文档：vc = vertexCompute 节的正文（NULL = 不带）
static int vc_parse(const char *vc, struct fd_program *p, char *why, size_t cap) {
    static char json[8192];
    int n = snprintf(json, sizeof json, "{\"schema\":\"s2a-direct-program-v1\",\"content\":{"
        "\"stages\":[{\"stage\":\"vs\",\"spirv\":\"%s\"},{\"stage\":\"fs\",\"spirv\":\"%s\"}],"
        "\"bindings\":[{\"stage\":\"program\",\"kind\":\"support\",\"set\":0,\"binding\":0,\"count\":1},"
        "{\"stage\":\"vs\",\"kind\":\"storage\",\"set\":1,\"binding\":0,\"count\":1,\"rw\":false,\"cbSlot\":0,\"cbOffset\":144,\"nvnSlot\":2}]%s%s}}",
        k_spirv, k_spirv, vc ? ",\"vertexCompute\":" : "", vc ? vc : "");
    if (n <= 0 || (size_t)n >= sizeof json) return -9;
    memset(p, 0, sizeof *p); why[0] = 0;
    return nvn_vk_program_parse_graphics((const uint8_t *)json, (size_t)n, p, why, cap);
}
#define VC_BINDINGS "[{\"stage\":\"program\",\"kind\":\"support\",\"set\":0,\"binding\":0,\"count\":1}," \
    "{\"stage\":\"vs\",\"kind\":\"storage\",\"set\":1,\"binding\":3,\"count\":1,\"rw\":true,\"cbSlot\":0,\"cbOffset\":144,\"nvnSlot\":2}," \
    "{\"stage\":\"vs\",\"kind\":\"texture\",\"source\":\"texture\",\"set\":2,\"binding\":34,\"count\":1,\"slot\":10}]"
static void vc_doc(char *out, size_t cap, const char *spirv, const char *info, const char *outb, const char *ib, const char *bytes, const char *bindings, const char *extra) {
    int n = snprintf(out, cap, "{\"spirv\":\"%s\"", spirv);
    if (info) n += snprintf(out + n, cap - (size_t)n, ",\"vertexInfoBinding\":%s", info);
    if (outb) n += snprintf(out + n, cap - (size_t)n, ",\"vertexOutputBinding\":%s", outb);
    if (ib) n += snprintf(out + n, cap - (size_t)n, ",\"indexBufferTextureBinding\":%s", ib);
    if (bytes) n += snprintf(out + n, cap - (size_t)n, ",\"outputBytesPerVertex\":%s", bytes);
    if (bindings) n += snprintf(out + n, cap - (size_t)n, ",\"bindings\":%s", bindings);
    snprintf(out + n, cap - (size_t)n, "%s}", extra ? extra : "");
}
static void t_vertex_compute(void) {
    static char ok_spv[2048], vtx_spv[2048], z2_spv[2048], attr_spv[2048], doc[6144]; char why[256];
    static struct fd_program p, q;
    vc_module(ok_spv, 5, 32, 1, 1, 0); vc_module(vtx_spv, 0, 32, 1, 1, 0); vc_module(z2_spv, 5, 32, 1, 2, 0); vc_module(attr_spv, 5, 32, 1, 1, 1);
    // 合法的一节：字段逐个读对（期望值就是上面文档里写的数）
    vc_doc(doc, sizeof doc, ok_spv, "1", "0", "0", "16", VC_BINDINGS, NULL);
    int rc = vc_parse(doc, &p, why, sizeof why);
    CHECK(rc == 0, "vertexCompute: well-formed section parses");
    if (rc) printf("  why: %s\n", why);
    CHECK(p.vc.present && p.vc.stage.present && p.vc.stage.spirv && p.vc.local_size[0] == 32 && p.vc.local_size[1] == 1 && p.vc.local_size[2] == 1,
          "vertexCompute: compute SPIR-V kept and LocalSize read as 32x1x1");
    CHECK(p.vc.info_binding == 1 && p.vc.output_binding == 0 && p.vc.index_binding == 0 && p.vc.output_bytes == 16, "vertexCompute: reserved slots and bytes per vertex");
    CHECK(p.vc.binding_count == 3 && p.vc.bindings[0].is_support && p.vc.bindings[1].kind == 1 && p.vc.bindings[1].set == 1 && p.vc.bindings[1].binding == 3 &&
          p.vc.bindings[1].storage_kind == 1 && p.vc.bindings[1].storage_slot == 2 && p.vc.bindings[1].storage_writable == 1 && p.vc.bindings[1].stage_idx == 0,
          "vertexCompute: guest storage binding parsed with the graphics grammar (NVN slot 2, writable, stage vs)");
    CHECK(p.vc.bindings[2].kind == 2 && p.vc.bindings[2].tex_slot == 1 && p.vc.bindings[2].binding == 34, "vertexCompute: guest texture slot 10 -> combined slot 1");
    CHECK(p.binding_count == 2 && p.bindings[1].storage_writable == 0, "vertexCompute: top-level bindings unaffected (draw-side vs is read-only)");
    // 不带 vertexCompute 的同一份结果：顶层字段逐字节相同、vc 全零（现有行为不变）
    rc = vc_parse(NULL, &q, why, sizeof why);
    { static const struct fd_vertex_compute zero;
      CHECK(rc == 0 && !memcmp(&q.vc, &zero, sizeof zero) && q.binding_count == p.binding_count && q.support_bytes == p.support_bytes &&
            !memcmp(q.bindings, p.bindings, sizeof q.bindings), "no vertexCompute: same top-level parse, vc stays zero"); }
    CHECK(!p.vc.has_atomic, "vertexCompute: no atomic instruction -> has_atomic 0");
    { static char at_spv[2048]; static struct fd_program r; vc_module(at_spv, 5, 32, 1, 1, 2); vc_doc(doc, sizeof doc, at_spv, "1", "0", "0", "16", VC_BINDINGS, NULL);
      rc = vc_parse(doc, &r, why, sizeof why); CHECK(rc == 0 && r.vc.has_atomic == 1, "vertexCompute: OpAtomicIAdd in the module -> has_atomic 1"); nvn_vk_program_free(&r); }
    // 顶点属性缓冲纹理：编译器给了起始号（vertexBufferTextureBinding）时，SPIR-V 在 set 2 声明的起始号 + i 认作属性位置 i、记进 vb_mask。
    //   期望手算：属性模块声明 set 2 binding 2，起始号 1 → 位置 1 → vb_mask = 0x2；起始号与索引缓冲纹理同号（0）拒收
    { static struct fd_program r; vc_doc(doc, sizeof doc, attr_spv, "1", "0", "0", "16", VC_BINDINGS, ",\"vertexBufferTextureBinding\":1");
      rc = vc_parse(doc, &r, why, sizeof why);
      CHECK(rc == 0 && r.vc.has_vb == 1 && r.vc.vb_binding == 1 && r.vc.vb_mask == 0x2u, "vertexCompute: attribute buffer texture set 2 binding 2 with base 1 -> location 1");
      if (rc) printf("  why: %s\n", why);
      nvn_vk_program_free(&r);
      vc_doc(doc, sizeof doc, attr_spv, "1", "0", "0", "16", VC_BINDINGS, ",\"vertexBufferTextureBinding\":0");
      rc = vc_parse(doc, &r, why, sizeof why);
      CHECK(rc != 0 && strstr(why, "overlaps the index buffer texture"), "vertexCompute: attribute buffer base on the index buffer texture slot is refused");
      nvn_vk_program_free(&r);
      vc_doc(doc, sizeof doc, ok_spv, "1", "0", "0", "16", VC_BINDINGS, ",\"vertexBufferTextureBinding\":1");
      rc = vc_parse(doc, &r, why, sizeof why);
      CHECK(rc == 0 && r.vc.has_vb == 1 && r.vc.vb_mask == 0, "vertexCompute: a module without attribute reads keeps vb_mask 0");
      nvn_vk_program_free(&r); }
    nvn_vk_program_free(&p); nvn_vk_program_free(&q);
    CHECK(p.vc.stage.spirv == NULL, "vertexCompute: free releases the compute SPIR-V");
    // 拒收：每条都具名（原因里带上出错的那一项）
    static const struct { const char *spirv_kind, *info, *outb, *ib, *bytes, *bindings, *extra, *want, *what; } bad[] = {
        {"ok", "1", "0", "0", NULL, VC_BINDINGS, NULL, "outputBytesPerVertex", "missing outputBytesPerVertex"},
        {"ok", NULL, "0", "0", "16", VC_BINDINGS, NULL, "vertexInfoBinding", "missing vertexInfoBinding"},
        {"ok", "1", "0", "0", "16", NULL, NULL, "bindings are missing", "missing bindings"},
        {"ok", "0", "0", "0", "16", VC_BINDINGS, NULL, "vertexInfoBinding outside", "vb_info on the support binding 0"},
        {"ok", "19", "0", "0", "16", VC_BINDINGS, NULL, "vertexInfoBinding outside", "vb_info binding past 18"},
        {"ok", "1", "32", "0", "16", VC_BINDINGS, NULL, "vertexOutputBinding outside", "vertex_output binding 32"},
        {"ok", "1", "0", "64", "16", VC_BINDINGS, NULL, "indexBufferTextureBinding outside", "index buffer texture binding 64"},
        {"ok", "1", "0", "0", "18", VC_BINDINGS, NULL, "outputBytesPerVertex is zero", "bytes per vertex not word aligned"},
        {"ok", "1", "0", "0", "0", VC_BINDINGS, NULL, "outputBytesPerVertex is zero", "bytes per vertex zero"},
        {"ok", "1", "0", "0", "1028", VC_BINDINGS, NULL, "outputBytesPerVertex is zero", "bytes per vertex over 1024"},
        {"ok", "1", "0", "0", "-1", VC_BINDINGS, NULL, "outputBytesPerVertex is missing", "negative bytes per vertex"},
        {"ok", "1", "0", "0", "16", VC_BINDINGS, ",\"geometryOutputBinding\":1", "unknown", "unknown field"},
        {"ok", "1", "3", "0", "16", VC_BINDINGS, NULL, "collides", "guest storage set 1 binding 3 on the vertex_output slot"},
        {"ok", "1", "0", "34", "16", VC_BINDINGS, NULL, "collides", "guest texture set 2 binding 34 on the index buffer slot"},
        {"ok", "1", "0", "0", "16", "[{\"stage\":\"fs\",\"kind\":\"storage\",\"set\":1,\"binding\":3,\"count\":1,\"rw\":true,\"cbSlot\":0,\"cbOffset\":144,\"nvnSlot\":2}]", NULL, "stage is not vs", "binding of another stage"},
        {"ok", "1", "0", "0", "16", "[{\"stage\":\"vs\",\"kind\":\"bogus\",\"set\":1,\"binding\":3}]", NULL, "unknown binding kind", "binding kind checked like the top level"},
        {"ok", "1", "0", "0", "16", "[{\"stage\":\"vs\",\"kind\":\"storage\",\"set\":1,\"binding\":3,\"count\":1,\"cbSlot\":0,\"cbOffset\":144,\"nvnSlot\":2}]", NULL, "rw fact is missing", "storage rw fact required like the top level"},
        {"attr", "1", "0", "0", "16", VC_BINDINGS, NULL, "neither bound nor reserved", "SPIR-V declares a vertex attribute buffer but no vertexBufferTextureBinding is given"},
        {"vtx", "1", "0", "0", "16", VC_BINDINGS, NULL, "not GLCompute", "entry point is not GLCompute"},
        {"z2", "1", "0", "0", "16", VC_BINDINGS, NULL, "LocalSize", "LocalSize z = 2"},
        {"junk", "1", "0", "0", "16", VC_BINDINGS, NULL, "spirv is missing or invalid", "spirv not base64 of a module"},
    };
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        const char *spv = !strcmp(bad[i].spirv_kind, "ok") ? ok_spv : !strcmp(bad[i].spirv_kind, "attr") ? attr_spv : !strcmp(bad[i].spirv_kind, "vtx") ? vtx_spv :
                          !strcmp(bad[i].spirv_kind, "z2") ? z2_spv : "!!!!";
        vc_doc(doc, sizeof doc, spv, bad[i].info, bad[i].outb, bad[i].ib, bad[i].bytes, bad[i].bindings, bad[i].extra);
        rc = vc_parse(doc, &p, why, sizeof why);
        char msg[384]; snprintf(msg, sizeof msg, "vertexCompute refused: %s (rc=%d why=%s)", bad[i].what, rc, why);
        CHECK(rc != 0 && strstr(why, bad[i].want), msg);
        nvn_vk_program_free(&p);
    }
}

int main(void) {
    t_vertex_compute();
    char why[192] = "";
    struct fd_program p;
    // c2 image-table words 72..86 are also sampled through combined slots 32..39.
    for (int v = 1; v <= 2; v++) for (int word = 72; word <= 88; word++) {
        char binding[192], what[100];
        snprintf(binding, sizeof binding, "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":%d,\"count\":1}", word);
        int rc = (v == 1 ? parse_json : parse_v2)(binding, &p, why, sizeof why);
        snprintf(what, sizeof what, "high-slot v%d c2 word %d maps only even image-table words", v, word);
        int valid = word < 88 && !(word & 1);
        CHECK(valid ? (!rc && p.binding_count == 1 && p.bindings[0].tex_slot == 32 + (word - 72) / 2) :
              (v == 2 ? rc != 0 : (!rc && p.bindings[0].tex_slot == -1)), what);
        nvn_vk_program_free(&p);
    }
    {   // 高级混合的目标快照（编译结果 kind = framebuffer）：片元单张收下、标 fb_color、没有客体槽；带槽位 / 不在片元阶段整份拒
        int rc = parse_v2("{\"stage\":\"fs\",\"kind\":\"framebuffer\",\"source\":\"framebuffer\",\"set\":2,\"binding\":0,\"count\":1}", &p, why, sizeof why);
        CHECK(!rc && p.binding_count == 1 && p.bindings[0].kind == 2 && p.bindings[0].fb_color && p.bindings[0].tex_slot == -1 && p.bindings[0].stage_idx == 1,
              "framebuffer binding parses as a fragment snapshot texture");
        nvn_vk_program_free(&p);
        rc = parse_v2("{\"stage\":\"fs\",\"kind\":\"framebuffer\",\"source\":\"framebuffer\",\"set\":2,\"binding\":0,\"count\":1,\"slot\":8}", &p, why, sizeof why);
        CHECK(rc != 0, "framebuffer binding with a guest slot is rejected");
        nvn_vk_program_free(&p);
        rc = parse_v2("{\"stage\":\"vs\",\"kind\":\"framebuffer\",\"source\":\"framebuffer\",\"set\":2,\"binding\":0,\"count\":1}", &p, why, sizeof why);
        CHECK(rc != 0, "framebuffer binding outside the fragment stage is rejected");
        nvn_vk_program_free(&p);
    }
    const char *bindings =
        "{\"stage\":\"vs\",\"kind\":\"storage\",\"set\":1,\"binding\":0,\"count\":1,"
        "\"rw\":false,\"cbSlot\":0,\"cbOffset\":272,\"nvnSlot\":0},"
        "{\"stage\":\"vs\",\"kind\":\"storage\",\"set\":1,\"binding\":1,\"count\":1,"
        "\"rw\":true,\"cbSlot\":3,\"cbOffset\":56,\"uboSlot\":0,\"uboOffset\":56},"
        "{\"stage\":\"vs\",\"kind\":\"storage\",\"set\":1,\"binding\":2,\"count\":1,"
        "\"rw\":false,\"cbSlot\":0,\"cbOffset\":544,\"uboPtr\":1}";
    int rc = parse_json(bindings, &p, why, sizeof why);
    if (rc) printf("parse why: %s\n", why);
    CHECK(rc == 0, "valid graphics storage provenance parses");
    if (p.binding_count == 3) {
        CHECK(p.bindings[0].kind == 1 && p.bindings[0].storage_kind == 1 &&
              p.bindings[0].storage_slot == 0 && !p.bindings[0].storage_writable &&
              p.bindings[0].storage_cb_slot == 0 && p.bindings[0].storage_cb_offset == 272,
              "nvnSlot provenance is explicit");
        CHECK(p.bindings[1].kind == 1 && p.bindings[1].storage_kind == 2 &&
              p.bindings[1].storage_slot == 0 && p.bindings[1].storage_writable &&
              p.bindings[1].storage_cb_slot == 3 && p.bindings[1].storage_cb_offset == 56,
              "uboSlot/uboOffset provenance is explicit and rw is carried");
        CHECK(p.bindings[2].kind == 1 && p.bindings[2].storage_kind == 3 &&
              p.bindings[2].storage_slot == 1,
              "indirect UBO pointer remains an explicit unsupported source");
    } else {
        CHECK(0, "three storage bindings parsed");
    }
    nvn_vk_program_free(&p);

    why[0] = 0;
    CHECK(parse_json("{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":0,\"count\":524288}",
                     &p, why, sizeof why) != 0, "large texture array is rejected before narrowing");
    CHECK(strstr(why, "524288") && strstr(why, "fs"), "large texture array reports exact count and stage");
    nvn_vk_program_free(&p);
    {
        const unsigned lengths[] = {1, 256, 257, 65535, 65536, 1048576};
        for (unsigned i = 0; i < sizeof lengths / sizeof lengths[0]; ++i) {
            char binding[192], number[24];
            snprintf(binding, sizeof binding, "{\"stage\":\"vs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":0,\"count\":%u}", lengths[i]);
            snprintf(number, sizeof number, "%u", lengths[i]); why[0] = 0;
            int parsed = parse_json(binding, &p, why, sizeof why);
            if (lengths[i] <= 256) CHECK(parsed == 0 && p.bindings[0].count == lengths[i], "array at or below limit retains count");
            else CHECK(parsed != 0 && strstr(why, number) && strstr(why, "vs"), "oversized array retains count and stage in rejection");
            nvn_vk_program_free(&p);
        }
        why[0] = 0;
        CHECK(parse_json("{\"stage\":\"vs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":0}", &p, why, sizeof why) != 0,
              "zero count is not silently treated as one");
        nvn_vk_program_free(&p);
    }

    // 分离贴图槽 128 与采样器槽 3：生产 parser 必须接受 v2 且保持宽槽位。
    why[0] = 0;
    int separate_rc = parse_v2("{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":90,\"samp_slot\":3,\"count\":1}", &p, why, sizeof why);
    CHECK(separate_rc == 0, "v2 separate texture and sampler parse");
    if (!separate_rc) CHECK(p.binding_count == 1 && p.bindings[0].tex_slot == 128 && p.bindings[0].samp_slot == 3, "separate sources preserved");
    nvn_vk_program_free(&p);
    why[0] = 0;
    CHECK(parse_v2("{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":90,\"samp_slot\":128,\"count\":1}", &p, why, sizeof why) != 0, "out of range sampler slot is rejected");
    nvn_vk_program_free(&p);
    why[0] = 0;
    CHECK(parse_v2("{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":90,\"samp_slot\":3,\"count\":2}", &p, why, sizeof why) != 0, "separate source array is rejected");
    nvn_vk_program_free(&p);

    why[0] = 0;
    CHECK(parse_v2("{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":90,\"samp_slot\":3,\"samp_slot\":4,\"count\":1}", &p, why, sizeof why) != 0, "duplicate sampler field rejected");
    nvn_vk_program_free(&p);
    why[0] = 0;
    CHECK(parse_json("{\"stage\":\"fs\",\"kind\":\"bogus\",\"set\":2,\"binding\":0}", &p, why, sizeof why) != 0, "unknown binding kind rejected");
    nvn_vk_program_free(&p);
    why[0] = 0;
    CHECK(parse_json("{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":8},{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":10}", &p, why, sizeof why) != 0, "duplicate descriptor rejected");
    nvn_vk_program_free(&p);
    why[0] = 0;
    CHECK(parse_json("{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":8}", &p, why, sizeof why) == 0 && p.bindings[0].samp_slot == -1, "v1 keeps combined sampler sentinel");
    nvn_vk_program_free(&p);

    // 立即句柄直接读 c2 分离贴图表的字（空轨 2nd 9000：fs handle 90 / 92 / 124，取尺寸 / texelFetch，无分离采样器）：
    //   slot 90..344 偶、count 1、无 samp_slot → 分离贴图槽 128 + k、采样器取同字（samp_slot −1）；v1 / v2 同。奇字、表外、数组照旧不接。
    for (int v = 1; v <= 2; ++v) {
        int (*parse)(const char *, struct fd_program *, char *, size_t) = v == 1 ? parse_json : parse_v2;
        static const struct { int slot, count, want; } sep[] = {{90, 1, 128}, {92, 1, 129}, {124, 1, 145}, {344, 1, 255}, {91, 1, -1}, {346, 1, -1}, {90, 2, -1}};
        for (unsigned k = 0; k < sizeof sep / sizeof sep[0]; k++) {
            char b[200]; why[0] = 0;
            snprintf(b, sizeof b, "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":%d,\"count\":%d}", sep[k].slot, sep[k].count);
            int rc = parse(b, &p, why, sizeof why);
            char what[160]; snprintf(what, sizeof what, "v%d direct separate texture slot %d count %d -> tex_slot %d", v, sep[k].slot, sep[k].count, sep[k].want);
            if (sep[k].want >= 0) CHECK(rc == 0 && p.binding_count == 1 && p.bindings[0].tex_slot == sep[k].want && p.bindings[0].samp_slot == -1, what);
            else CHECK(v == 2 ? rc != 0 : (rc == 0 && p.binding_count == 1 && p.bindings[0].tex_slot == -1), what);   // v2 拒；v1 保持无槽（layout 如实报红）
            nvn_vk_program_free(&p);
        }
    }

    // #1594：类型 3 句柄（贴图字在 c2 分离贴图表、采样器池下标是着色器里的立即数）。v2 结果的 constSampler = 池下标 0..4095，
    //   slot = 贴图字（90..344 偶）→ 分离贴图槽 128 + k；采样器来源 = 常量池下标（FD_SAMP_ID），不是 samp_slot，也不是「取同字高位」。
    //   下标 0 是真下标（不能当「没有」）；没有这个字段的条目一律保持「没有常量采样器」。
    {
        static const struct { int slot, sampler, want; } cs_ok[] = {{90, 257, 128}, {92, 0, 129}, {124, 1, 145}, {344, 4095, 255}};
        for (unsigned k = 0; k < sizeof cs_ok / sizeof cs_ok[0]; k++) {
            char b[240]; why[0] = 0;
            snprintf(b, sizeof b, "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":%d,\"constSampler\":%d,\"count\":1}", cs_ok[k].slot, cs_ok[k].sampler);
            int rc = parse_v2(b, &p, why, sizeof why);
            char what[160]; snprintf(what, sizeof what, "v2 constant sampler slot %d sampler %d parses", cs_ok[k].slot, cs_ok[k].sampler);
            CHECK(rc == 0 && p.binding_count == 1, what);
            if (rc == 0 && p.binding_count == 1) {
                const struct fd_binding *cb = &p.bindings[0];
                snprintf(what, sizeof what, "constant sampler slot %d sampler %d -> tex_slot %d + sampler id, no samp_slot / ubo", cs_ok[k].slot, cs_ok[k].sampler, cs_ok[k].want);
                CHECK(cb->kind == 2 && cb->count == 1 && cb->tex_slot == cs_ok[k].want && cb->samp_slot == -1 && !cb->tex_ubo &&
                      cb->samp_src == FD_SAMP_ID && cb->samp_val == cs_ok[k].sampler && cb->samp_pool == 1, what);
            }
            nvn_vk_program_free(&p);
        }
        // 没有 constSampler 的分离贴图 / 分离采样器条目：不带常量采样器（采样器来源保持 NONE）
        why[0] = 0;
        CHECK(parse_v2("{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":90,\"samp_slot\":3,\"count\":1}", &p, why, sizeof why) == 0 &&
              p.binding_count == 1 && p.bindings[0].samp_slot == 3 && p.bindings[0].samp_src == FD_SAMP_NONE, "samp_slot form carries no constant sampler");
        nvn_vk_program_free(&p);
        // 两条常量采样器绑定：各取各的池下标
        why[0] = 0;
        CHECK(parse_v2("{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":90,\"constSampler\":257,\"count\":1},"
                       "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":1,\"slot\":100,\"constSampler\":259,\"count\":1}", &p, why, sizeof why) == 0 &&
              p.binding_count == 2 && p.bindings[0].tex_slot == 128 && p.bindings[0].samp_val == 257 && p.bindings[1].tex_slot == 133 && p.bindings[1].samp_val == 259 &&
              p.bindings[0].samp_src == FD_SAMP_ID && p.bindings[1].samp_src == FD_SAMP_ID, "two constant samplers keep their own sampler ids");
        nvn_vk_program_free(&p);
        // 拒绝：任何一条都不能退化成「只填贴图槽、采样器取同字高位」
        static const char *const cs_bad[] = {
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":90,\"constSampler\":4096,\"count\":1}",                         // 池下标超 12 位
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":90,\"constSampler\":-1,\"count\":1}",                           // 负数
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":90,\"constSampler\":1.5,\"count\":1}",                          // 非整数
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":90,\"constSampler\":\"7\",\"count\":1}",                        // 不是数字
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":91,\"constSampler\":7,\"count\":1}",                            // 奇字
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":88,\"constSampler\":7,\"count\":1}",                            // 分离贴图表之前
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":346,\"constSampler\":7,\"count\":1}",                           // 分离贴图表之后
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"constSampler\":7,\"count\":1}",                                        // 没有 slot
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":90,\"constSampler\":7,\"count\":2}",                            // 数组
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":90,\"samp_slot\":3,\"constSampler\":7,\"count\":1}",             // 同时给 samp_slot
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":90,\"constSampler\":7,\"count\":1,\"uboSlot\":1,\"uboOffset\":1024}", // c2 的槽和 UBO 来源同时给（贴图字来源不唯一）
            "{\"stage\":\"fs\",\"kind\":\"uniform\",\"set\":2,\"binding\":0,\"slot\":90,\"constSampler\":7,\"count\":1}",                            // 不是贴图
            "{\"stage\":\"fs\",\"kind\":\"storage\",\"set\":2,\"binding\":0,\"slot\":90,\"constSampler\":7,\"count\":1,\"rw\":false,\"nvnSlot\":0}",  // 不是贴图
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":90,\"constSampler\":7,\"constSampler\":8,\"count\":1}",         // 字段重复
        };
        for (unsigned i = 0; i < sizeof cs_bad / sizeof cs_bad[0]; ++i) {
            why[0] = 0;
            char what[96]; snprintf(what, sizeof what, "constant sampler negative %u rejected by v2", i);
            CHECK(parse_v2(cs_bad[i], &p, why, sizeof why) != 0, what);
            nvn_vk_program_free(&p);
        }
        // v1 结果没有这个字段的合同：带了就拒（不能被当成「多余字段」忽略掉后绑成错的采样器）
        why[0] = 0;
        CHECK(parse_json("{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":90,\"constSampler\":7,\"count\":1}", &p, why, sizeof why) != 0, "constant sampler in a v1 result is rejected");
        nvn_vk_program_free(&p);
    }

    // #1594 片 3：类型 3 句柄的贴图字在游戏 UBO（平铺的 uboSlot = cbuf − 3 + uboOffset = 字节偏移，没有 slot）+ constSampler = 立即数采样器池下标。
    //   贴图字来源 = 常量缓冲 tex_u 处的字；采样器来源 = FD_SAMP_ID / samp_val，samp_pool = 1（池下标，回放要加池起点），不是「取同字高位」（FD_SAMP_UBO）。
    {
        static const struct { int ubo, off, sampler; } ub_ok[] = {{2, 160, 260}, {0, 0, 0}, {15, 65532, 4095}, {1, 1024, 1}};
        for (unsigned k = 0; k < sizeof ub_ok / sizeof ub_ok[0]; k++) {
            char b[240]; why[0] = 0;
            snprintf(b, sizeof b, "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"uboSlot\":%d,\"uboOffset\":%d,\"constSampler\":%d}", ub_ok[k].ubo, ub_ok[k].off, ub_ok[k].sampler);
            int rc = parse_v2(b, &p, why, sizeof why);
            char what[320]; snprintf(what, sizeof what, "v2 UBO %d +%d with constant sampler %d parses (why=%s)", ub_ok[k].ubo, ub_ok[k].off, ub_ok[k].sampler, why);
            CHECK(rc == 0 && p.binding_count == 1, what);
            if (rc == 0 && p.binding_count == 1) {
                const struct fd_binding *ub = &p.bindings[0];
                snprintf(what, sizeof what, "UBO %d +%d / constant sampler %d -> texture word at the UBO, sampler id (pool index), no slot / samp_slot", ub_ok[k].ubo, ub_ok[k].off, ub_ok[k].sampler);
                CHECK(ub->kind == 2 && ub->count == 1 && ub->slot < 0 && ub->tex_slot == -1 && ub->samp_slot == -1 && ub->tex_ubo == 1 &&
                      ub->tex_u.slot == ub_ok[k].ubo && ub->tex_u.offset == ub_ok[k].off && !ub->tex_u.sid && !ub->tex_u.pair &&
                      ub->samp_src == FD_SAMP_ID && ub->samp_val == ub_ok[k].sampler && ub->samp_pool == 1, what);
            }
            nvn_vk_program_free(&p);
        }
        // 两个口径分开：离线库写法（uboHandle + sampler 对象 {"source":"id"}）的 FD_SAMP_ID 是宿主登记号原值，samp_pool = 0；
        //   没有 constSampler 的平铺 UBO 贴图仍是「采样器取同字」（FD_SAMP_UBO），不带池下标标记
        why[0] = 0;
        CHECK(parse_v2("{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"uboHandle\":{\"slot\":1,\"offset\":1024},\"sampler\":{\"source\":\"id\",\"id\":257}}", &p, why, sizeof why) == 0 &&
              p.binding_count == 1 && p.bindings[0].tex_ubo == 1 && p.bindings[0].samp_src == FD_SAMP_ID && p.bindings[0].samp_val == 257 && p.bindings[0].samp_pool == 0,
              "a library-style sampler id keeps the raw registered id (samp_pool 0)");
        nvn_vk_program_free(&p);
        why[0] = 0;
        CHECK(parse_v2("{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"uboSlot\":1,\"uboOffset\":1024}", &p, why, sizeof why) == 0 &&
              p.binding_count == 1 && p.bindings[0].samp_src == FD_SAMP_UBO && p.bindings[0].samp_pool == 0, "a flat UBO texture without constSampler keeps 'sampler from the same word'");
        nvn_vk_program_free(&p);
        // 同一个结果里 c2 形态与 UBO 形态各带各的常量采样器
        why[0] = 0;
        CHECK(parse_v2("{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":90,\"constSampler\":257,\"count\":1},"
                       "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":1,\"count\":1,\"uboSlot\":2,\"uboOffset\":160,\"constSampler\":260}", &p, why, sizeof why) == 0 &&
              p.binding_count == 2 && !p.bindings[0].tex_ubo && p.bindings[0].tex_slot == 128 && p.bindings[0].samp_val == 257 &&
              p.bindings[1].tex_ubo == 1 && p.bindings[1].tex_slot == -1 && p.bindings[1].tex_u.slot == 2 && p.bindings[1].samp_val == 260 &&
              p.bindings[0].samp_pool == 1 && p.bindings[1].samp_pool == 1, "a c2 constant sampler and a UBO constant sampler in one result keep their own sources");
        nvn_vk_program_free(&p);
        // 拒绝：任何一条都不能退化成「只填贴图来源、采样器取同字高位」
        static const char *const ub_bad[] = {
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"uboSlot\":2,\"uboOffset\":160,\"constSampler\":4096}",                                    // 池下标超 12 位
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"uboSlot\":2,\"uboOffset\":160,\"constSampler\":-1}",                                      // 负数
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"uboSlot\":2,\"uboOffset\":160,\"constSampler\":\"7\"}",                                   // 不是数字
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"uboSlot\":2,\"uboOffset\":160,\"constSampler\":1.5}",                                     // 非整数
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":2,\"uboSlot\":2,\"uboOffset\":160,\"constSampler\":7}",                                       // 数组
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"uboSlot\":2,\"uboOffset\":160,\"samp_slot\":3,\"constSampler\":7}",                     // 同时给 samp_slot
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"uboSlot\":2,\"uboOffset\":160,\"sampler\":{\"source\":\"id\",\"id\":3},\"constSampler\":7}", // 同时给 sampler 对象
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"uboHandle\":{\"slot\":2,\"offset\":160},\"constSampler\":7}",                          // uboHandle 写法不接
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"uboHandle\":{\"slot\":2,\"offset\":160},\"sampler\":{\"source\":\"id\",\"id\":3},\"constSampler\":7}", // uboHandle + sampler 对象
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"slot\":8,\"uboSlot\":2,\"uboOffset\":160,\"constSampler\":7}",                         // 同时给组合槽
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"uboSlot\":16,\"uboOffset\":160,\"constSampler\":7}",                                     // UBO 号越界
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"uboSlot\":2,\"constSampler\":7}",                                                         // 缺偏移
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"uboSlot\":2,\"uboOffset\":6,\"constSampler\":7}",                                        // 不是字偏移
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"uboSlot\":2,\"uboOffset\":160,\"constSampler\":7,\"constSampler\":8}",                  // 字段重复
            "{\"stage\":\"fs\",\"kind\":\"storage\",\"set\":2,\"binding\":0,\"count\":1,\"rw\":false,\"uboSlot\":2,\"uboOffset\":160,\"constSampler\":7}",                         // 不是贴图（存储绑定也带 uboSlot）
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"constSampler\":7}",                                                                       // 没有任何贴图字来源
        };
        for (unsigned i = 0; i < sizeof ub_bad / sizeof ub_bad[0]; ++i) {
            why[0] = 0;
            char what[96]; snprintf(what, sizeof what, "UBO constant sampler negative %u rejected by v2", i);
            CHECK(parse_v2(ub_bad[i], &p, why, sizeof why) != 0, what);
            nvn_vk_program_free(&p);
        }
        // v1 结果没有这个字段的合同：带了就拒
        why[0] = 0;
        CHECK(parse_json("{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"uboSlot\":2,\"uboOffset\":160,\"constSampler\":7}", &p, why, sizeof why) != 0,
              "UBO constant sampler in a v1 result is rejected");
        nvn_vk_program_free(&p);
    }

    // 整池数组（安卓整池 N=0）：v2 结果的 pool = "texture" / "sampler"，count = 池长，没有任何槽位来源。
    //   期望（手算）：贴图池 count 64 → pool 1、count 64、tex_slot −1；采样器池 count 8 → pool 2、count 8；池长可以超 FD_MAX_ARRAY_ELEMENTS（4096）
    {
        CHECK(parse_v2("{\"stage\":\"fs\",\"kind\":\"texture\",\"source\":\"texture\",\"set\":2,\"binding\":0,\"count\":64,\"pool\":\"texture\"},"
                       "{\"stage\":\"fs\",\"kind\":\"texture\",\"source\":\"texture\",\"set\":2,\"binding\":64,\"count\":8,\"pool\":\"sampler\"},"
                       "{\"stage\":\"vs\",\"kind\":\"texture\",\"source\":\"texture\",\"set\":2,\"binding\":72,\"count\":4096,\"pool\":\"texture\"}", &p, why, sizeof why) == 0 &&
              p.binding_count == 3 && p.bindings[0].pool == 1 && p.bindings[0].count == 64 && p.bindings[0].tex_slot == -1 && p.bindings[0].stage_idx == 1 &&
              p.bindings[1].pool == 2 && p.bindings[1].count == 8 && p.bindings[1].samp_slot == -1 &&
              p.bindings[2].pool == 1 && p.bindings[2].count == 4096 && p.bindings[2].stage_idx == 0, "v2 pool arrays parse: texture 64 / sampler 8 / texture 4096");
        nvn_vk_program_free(&p);
        static const char *const pool_bad[] = {
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":64,\"pool\":\"image\"}",                      // 不认识的池
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":64,\"pool\":1}",                                // 不是字符串
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"slot\":0,\"count\":64,\"pool\":\"texture\"}",          // 同时带 slot
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"samp_slot\":3,\"count\":64,\"pool\":\"texture\"}",     // 同时带 samp_slot
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"constSampler\":3,\"count\":64,\"pool\":\"sampler\"}",  // 同时带 constSampler
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":64,\"pool\":\"texture\",\"uboSlot\":1,\"uboOffset\":0}", // 同时带 UBO 句柄
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"pool\":\"texture\"}",                       // 池长 < 2
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":65535,\"pool\":\"texture\"}",                   // 池长 ≥ 0xffff
            "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"pool\":\"texture\"}",                                    // 没有 count
            "{\"stage\":\"fs\",\"kind\":\"image\",\"set\":3,\"binding\":0,\"count\":64,\"pool\":\"texture\"}",                        // 不是贴图
            "{\"stage\":\"cs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":64,\"pool\":\"texture\"}",                      // 不是图形阶段
        };
        for (unsigned i = 0; i < sizeof pool_bad / sizeof pool_bad[0]; ++i) {
            why[0] = 0;
            char what[80]; snprintf(what, sizeof what, "pool array negative %u rejected by v2", i);
            CHECK(parse_v2(pool_bad[i], &p, why, sizeof why) != 0, what);
            nvn_vk_program_free(&p);
        }
        why[0] = 0;
        CHECK(parse_json("{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":64,\"pool\":\"texture\"}", &p, why, sizeof why) != 0,
              "pool array in a v1 result is rejected");
        nvn_vk_program_free(&p);
    }

    // #999 / #1189：现编结果的平铺写法 uboSlot（cbuf − 3）+ uboOffset（句柄字字节偏移），没有 slot。
    //   组合句柄一个字：贴图号低 20 位、采样器号高 12 位 → 贴图与采样器都取同一个字（FD_SAMP_UBO，采样器字 sid=0）。
    for (int v = 1; v <= 2; ++v) {
        int (*parse)(const char *, struct fd_program *, char *, size_t) = v == 1 ? parse_json : parse_v2;
        why[0] = 0;
        int flat_rc = parse("{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"uboSlot\":1,\"uboOffset\":1024}", &p, why, sizeof why);
        if (flat_rc) printf("flat v%d why: %s\n", v, why);
        CHECK(flat_rc == 0, "flat uboSlot/uboOffset texture parses");
        if (!flat_rc && p.binding_count == 1) {
            const struct fd_binding *b = &p.bindings[0];
            CHECK(b->tex_ubo == 1 && b->slot < 0 && b->tex_u.slot == 1 && b->tex_u.offset == 1024 && !b->tex_u.sid && !b->tex_u.pair,
                  "flat form: texture word = UBO 1 byte 1024, no sid / pair");
            CHECK(b->samp_src == FD_SAMP_UBO && b->samp_u.slot == 1 && b->samp_u.offset == 1024 && !b->samp_u.sid && !b->samp_u.pair,
                  "flat form: sampler read from the same combined word");
        }
        nvn_vk_program_free(&p);
    }
    static const char *const flat_bad[] = {
        "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"uboSlot\":16,\"uboOffset\":0}",              // 槽越界
        "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"uboSlot\":0}",                                // 缺偏移
        "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"uboSlot\":0,\"uboOffset\":65536}",           // 偏移出 64 KiB
        "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"uboSlot\":0,\"uboOffset\":6}",               // 不是字偏移
        "{\"stage\":\"fs\",\"kind\":\"texture\",\"set\":2,\"binding\":0,\"count\":1,\"slot\":8,\"uboSlot\":0,\"uboOffset\":0}",  // 同时给组合槽
    };
    for (unsigned i = 0; i < sizeof flat_bad / sizeof flat_bad[0]; ++i) {
        why[0] = 0;
        char what[64]; snprintf(what, sizeof what, "flat form negative %u rejected", i);
        CHECK(parse_json(flat_bad[i], &p, why, sizeof why) != 0, what);
        nvn_vk_program_free(&p);
    }

    // 负控 1：NVN 槽位越界必须拒绝，不能截断成 0 绑到别的缓冲。
    why[0] = 0;
    CHECK(parse_json("{\"stage\":\"vs\",\"kind\":\"storage\",\"set\":1,\"binding\":0,"
                     "\"nvnSlot\":16}", &p, why, sizeof why) != 0,
          "nvnSlot outside 0..15 is rejected");
    CHECK(strstr(why, "nvnSlot") != NULL, "rejection names nvnSlot");
    nvn_vk_program_free(&p);

    // 负控 1b：rw 缺失不能静默当只读（旧结果/不完整结果必须拒绝）。
    why[0] = 0;
    CHECK(parse_json("{\"stage\":\"vs\",\"kind\":\"storage\",\"set\":1,\"binding\":0,"
                     "\"cbSlot\":0,\"cbOffset\":272,\"nvnSlot\":0}", &p, why, sizeof why) != 0,
          "storage without rw is rejected");
    CHECK(strstr(why, "rw") != NULL, "rejection names missing rw");
    nvn_vk_program_free(&p);

    // 负控 2：rw 必须是布尔；字符串不能静默当 false。
    why[0] = 0;
    CHECK(parse_json("{\"stage\":\"vs\",\"kind\":\"storage\",\"set\":1,\"binding\":0,"
                     "\"rw\":\"false\"}", &p, why, sizeof why) != 0,
          "non-boolean rw is rejected");
    CHECK(strstr(why, "rw") != NULL, "rejection names rw");
    nvn_vk_program_free(&p);

    // 负控 3：没有映射的 storage 保留 kind=0；运行时据此报红，不猜 NVN 槽。
    why[0] = 0;
    CHECK(parse_json("{\"stage\":\"vs\",\"kind\":\"storage\",\"set\":1,\"binding\":0,"
                     "\"rw\":false,\"cbSlot\":0,\"cbOffset\":0xFFFF}", &p, why, sizeof why) != 0,
          "non-decimal cbOffset is rejected");
    nvn_vk_program_free(&p);

    why[0] = 0;
    CHECK(parse_json("{\"stage\":\"vs\",\"kind\":\"storage\",\"set\":1,\"binding\":0,"
                     "\"rw\":false,\"cbSlot\":0,\"cbOffset\":1040}", &p, why, sizeof why) == 0,
          "storage without mapping still parses");
    if (p.binding_count == 1) {
        CHECK(p.bindings[0].storage_kind == 0 && p.bindings[0].storage_slot == 0,
              "missing mapping stays explicit (runtime red), no guessed slot");
    } else {
        CHECK(0, "one unmapped storage binding parsed");
    }
    nvn_vk_program_free(&p);

    // 图形阶段 c0Reads → binst_unread（回放据此决定间接绘制要不要拷 c0 + 0x644）。
    //   缺字段 / null = 未知 = 0；数组且无一段碰 [0x644, 0x648) = 1；碰到 = 0；形状不对 = 拒。
    {
        static const struct { const char *vs_extra, *fs_extra; int rc, vs, fs; const char *what; } cases[] = {
            { "", "", 0, 0, 0, "c0Reads missing: unknown, both stages keep the copy" },
            { ",\"c0Reads\":null", ",\"c0Reads\":null", 0, 0, 0, "c0Reads null: unknown" },
            { ",\"c0Reads\":[]", ",\"c0Reads\":[[0,4],[1552,4]]", 0, 1, 1, "empty and non-overlapping read sets prove no base-instance read" },
            { ",\"c0Reads\":[[1604,4]]", ",\"c0Reads\":[]", 0, 0, 1, "exact 0x644 read keeps the vs copy, fs proven" },
            { ",\"c0Reads\":[[1600,16]]", ",\"c0Reads\":[[1606,1]]", 0, 0, 0, "vec4 at 0x640 and a byte inside 0x644 both overlap" },
            { ",\"c0Reads\":[[1602,4]]", ",\"c0Reads\":[[1596,8],[1608,4]]", 0, 0, 1, "range ending inside 0x644 overlaps; ending at 0x644 or starting at 0x648 does not" },
            { ",\"c0Reads\":[[1601,4]]", ",\"c0Reads\":[[1600,4]]", 0, 0, 1, "4 bytes from 0x641 cover the first byte of 0x644; 0x640..0x643 does not" },
            { ",\"c0Reads\":[[1600,4]]", ",\"c0Reads\":[[1604,0]]", -1, 0, 0, "zero-size range is rejected" },
            { ",\"c0Reads\":7", "", -1, 0, 0, "non-array c0Reads is rejected" },
            { ",\"c0Reads\":[[1604]]", "", -1, 0, 0, "single-element range is rejected" },
            { ",\"c0Reads\":[],\"c0ReadsStatic\":7", "", -1, 0, 0, "invalid static c0 read metadata must be rejected" },
        };
        for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
            char json[1024]; char msg[512];   // 断言说明要装下 why（最多 191 字节）
            int n = snprintf(json, sizeof json,
                "{\"schema\":\"s2a-direct-program-v1\",\"content\":{"
                "\"stages\":[{\"stage\":\"vs\",\"spirv\":\"%s\"%s},{\"stage\":\"fs\",\"spirv\":\"%s\"%s}],"
                "\"bindings\":[]}}", k_spirv, cases[i].vs_extra, k_spirv, cases[i].fs_extra);
            memset(&p, 0, sizeof p); why[0] = 0;
            int rc = nvn_vk_program_parse_graphics((const uint8_t *)json, (size_t)n, &p, why, sizeof why);
            snprintf(msg, sizeof msg, "%s (rc=%d vs=%d fs=%d why=%s)", cases[i].what, rc, p.stage[0].binst_unread, p.stage[1].binst_unread, why);
            if (cases[i].rc) CHECK(rc != 0 && strstr(why, "c0 read") != NULL, msg);
            else CHECK(rc == 0 && p.stage[0].binst_unread == cases[i].vs && p.stage[1].binst_unread == cases[i].fs, msg);
            nvn_vk_program_free(&p);
        }
    }

    // 同一个结果对象按开关选读集：动态可证仅开档省拷；静态可证两档都省；旧结果关档保守。
    {
        static const struct { const char *fields; int on, off; const char *why; } cases[] = {
            { ",\"c0Reads\":[[0,1024]],\"c0ReadsStatic\":null", 1, 0, "bounded dynamic only proves on" },
            { ",\"c0Reads\":[[0,4]],\"c0ReadsStatic\":[[0,4]]", 1, 1, "static proof works in both modes" },
            { ",\"c0Reads\":[[1604,4]],\"c0ReadsStatic\":[[1604,4]]", 0, 0, "real base-instance read copied in both modes" },
            { ",\"c0Reads\":null,\"c0ReadsStatic\":null", 0, 0, "unknown dynamic copied in both modes" },
            { ",\"c0Reads\":[]", 1, 0, "legacy result without static proof is conservative when off" },
        };
        for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
            char json[1024], msg[512];
            int n = snprintf(json, sizeof json, "{\"schema\":\"s2a-direct-program-v1\",\"content\":{\"stages\":[{\"stage\":\"vs\",\"spirv\":\"%s\"%s},{\"stage\":\"fs\",\"spirv\":\"%s\"}],\"bindings\":[]}}", k_spirv, cases[i].fields, k_spirv);
            memset(&p, 0, sizeof p); why[0] = 0;
            int rc = nvn_vk_program_parse_graphics((const uint8_t *)json, (size_t)n, &p, why, sizeof why);
            snprintf(msg, sizeof msg, "%s (rc=%d why=%s)", cases[i].why, rc, why);
            CHECK(rc == 0 && nvn_vk_binst_unread(&p.stage[0], 1) == cases[i].on && nvn_vk_binst_unread(&p.stage[0], 0) == cases[i].off, msg);
            nvn_vk_program_free(&p);
        }
    }

    {   // #2918：warp 指令记下的宿主子组宽度（Mali 16 要被认出来；没用 warp 指令是 0；坏结果是 -1，不当 0）
        static const struct { const char *deps; int want; const char *why; } wc[] = {
            {"[{\"method\":\"GetCode\",\"arguments\":\"\",\"value\":\"1\",\"source\":\"x\"},"
             "{\"method\":\"QueryHostSubgroupSize\",\"arguments\":\"\",\"value\":\"16\",\"source\":\"profile:x\"}]", 16, "Mali 16 道"},
            {"[{\"method\":\"QueryHostSubgroupSize\",\"arguments\":\"\",\"value\":\"64\",\"source\":\"profile:x\"}]", 64, "Adreno 64 道"},
            {"[{\"method\":\"GetCode\",\"arguments\":\"\",\"value\":\"1\",\"source\":\"x\"}]", 0, "没用 warp 指令"},
            {"[]", 0, "空依赖"},
            {"[{\"method\":\"QueryHostSubgroupSize\",\"arguments\":\"\",\"value\":\"sixteen\",\"source\":\"x\"}]", -1, "值不是数"},
            {"[{\"arguments\":\"\"}]", -1, "缺 method"},
        };
        for (size_t i = 0; i < sizeof wc / sizeof wc[0]; i++) {
            char json[1024], msg[256];
            int n = snprintf(json, sizeof json, "{\"schema\":\"s2a-direct-program-v1\",\"content\":{\"bindings\":[],\"dependencies\":%s}}", wc[i].deps);
            int got = nvn_vk_program_warp_lanes((const uint8_t *)json, (size_t)n);
            snprintf(msg, sizeof msg, "warp_lanes %s：期望 %d 得 %d", wc[i].why, wc[i].want, got);
            CHECK(got == wc[i].want, msg);
        }
        const char *nodeps = "{\"schema\":\"s2a-direct-program-v1\",\"content\":{\"bindings\":[]}}";
        CHECK(nvn_vk_program_warp_lanes((const uint8_t *)nodeps, strlen(nodeps)) == -1, "warp_lanes 缺 dependencies 要报坏（-1）");
    }

    {   // 跨车道原生子组运算的认法（字码按 SPIR-V 规范手写）：声明能力 OpCapability 61–66 不算，只认真用到的 OpGroupNonUniform*
        #define W(n, op) ((uint32_t)(n) << 16 | (op))
        static const uint32_t none[] = {0x07230203, 0x10300, 0, 9, 0, W(2, 17), 1, W(2, 17), 64, W(2, 17), 65};
        static const uint32_t ballot[] = {0x07230203, 0x10300, 0, 9, 0, W(2, 17), 64, W(5, 339), 1, 2, 3, 4};
        static const uint32_t shuffle[] = {0x07230203, 0x10300, 0, 9, 0, W(6, 345), 1, 2, 3, 4, 5};
        static const uint32_t lane[] = {0x07230203, 0x10300, 0, 9, 0, W(4, 71), 3, 11, 41};
        static const uint32_t mask[] = {0x07230203, 0x10300, 0, 9, 0, W(4, 71), 3, 11, 4416};
        static const uint32_t gid[] = {0x07230203, 0x10300, 0, 9, 0, W(4, 71), 3, 11, 28};
        static const uint32_t cut[] = {0x07230203, 0x10300, 0, 9, 0, W(6, 1), 1};
        #undef W
        CHECK(!nvn_vk_spirv_native_lanes((const uint8_t *)none, sizeof none), "只声明能力 → 没有跨车道运算");
        CHECK(nvn_vk_spirv_native_lanes((const uint8_t *)ballot, sizeof ballot), "ballot → 有");
        CHECK(nvn_vk_spirv_native_lanes((const uint8_t *)shuffle, sizeof shuffle), "shuffle → 有");
        CHECK(nvn_vk_spirv_native_lanes((const uint8_t *)lane, sizeof lane) && nvn_vk_spirv_native_lanes((const uint8_t *)mask, sizeof mask), "车道号 / 车道掩码输入 → 有");
        CHECK(!nvn_vk_spirv_native_lanes((const uint8_t *)gid, sizeof gid), "线程号输入 → 没有");
        CHECK(nvn_vk_spirv_native_lanes((const uint8_t *)cut, sizeof cut) && nvn_vk_spirv_native_lanes(NULL, 0), "残缺 / 空模块 → 当作有");
    }

    {   // jv 顺序遍历（s2a_jv_arr_begin / next）：逐个取出的元素与按下标取的完全一致；空数组、带空白与嵌套、语法错、出错后再调
        static const char *arrs[] = {"[]", "[ 1 ]", "[1,\"a,b\",{\"k\":[2,3]}, [ ] ,null]", "[1,,2]", "[1 2]"};
        for (size_t a = 0; a < sizeof arrs / sizeof arrs[0]; a++) {
            struct s2a_jv arr = {arrs[a], strlen(arrs[a])}, x, y; struct s2a_jv_it it; char msg[160];
            CHECK(s2a_jv_arr_begin(arr, &it) == 0, "jv 顺序遍历：数组能开始");
            int n = s2a_jv_arr_count(arr), i = 0, r;
            while ((r = s2a_jv_arr_next(&it, &x)) == 1) {
                snprintf(msg, sizeof msg, "jv 顺序遍历 %s 第 %d 项与按下标取相同", arrs[a], i);
                CHECK(!s2a_jv_arr_item(arr, i, &y) && x.p == y.p && x.n == y.n, msg); i++;
            }
            snprintf(msg, sizeof msg, "jv 顺序遍历 %s：语法错同报 -1、否则取满 %d 项（得 %d 项、结束码 %d）", arrs[a], n, i, r);
            CHECK(n < 0 ? r == -1 : r == 0 && i == n, msg);
            if (r == -1) CHECK(s2a_jv_arr_next(&it, &x) == -1, "jv 顺序遍历：出错后再调仍 -1");
        }
        struct s2a_jv obj = {"{}", 2}; struct s2a_jv_it it;
        CHECK(s2a_jv_arr_begin(obj, &it) == -1, "jv 顺序遍历：不是数组 -1");
    }
    {   // warp_lanes 依赖表很长（12-11 塌陷：建一个程序要扫几秒，按下标取是平方）：3 万项、子组宽度那项在最后，取对且整份扫常数次
        const int n = 30000; const char *item = "{\"method\":\"GetCode\",\"arguments\":\"\",\"value\":\"1\",\"source\":\"x\"},";
        size_t cap = (size_t)n * strlen(item) + 512, o = 0; char *json = malloc(cap);
        o += (size_t)snprintf(json + o, cap - o, "{\"schema\":\"s2a-direct-program-v1\",\"content\":{\"bindings\":[],\"dependencies\":[");
        for (int i = 0; i < n; i++) { memcpy(json + o, item, strlen(item)); o += strlen(item); }
        o += (size_t)snprintf(json + o, cap - o, "{\"method\":\"QueryHostSubgroupSize\",\"arguments\":\"\",\"value\":\"16\",\"source\":\"x\"}]}}");
        g_jv_big = o / 2; g_jv_big_calls = 0;   // 依赖数组占文档 > 99%：整份 / 整个数组都算
        struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
        int got = nvn_vk_program_warp_lanes((const uint8_t *)json, o);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        const int big = g_jv_big_calls; g_jv_big = 0;
        double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6; char msg[200];
        // 期望手算：找 content、找 dependencies、判数组、数项数、开始遍历 = 5 次整份扫（用时 ms 只打印不判）
        snprintf(msg, sizeof msg, "warp_lanes 3 万项依赖：期望 16、整份扫 ≤ 5 次，得 %d、%d 次（%.1f ms）", got, big, ms);
        printf("%s\n", msg); CHECK(got == 16 && big <= 5, msg); free(json);
    }


    {   // 物理指针的读 / 写 / 原子都能降到池表 SSBO 的逻辑访问；缺访问位图记位仍拒收；解析器收池表 + 写日志绑定
        uint32_t *mod = malloc(sizeof gmem_w); char msg[384];
        size_t words = gmem_write_module(2); memcpy(mod, gmem_w, words * 4); size_t bytes = words * 4;
        int rc = s2a_spv_gmem((uint8_t *)mod, &bytes, 0, 0, 0);
        CHECK(rc == 0 && bytes < words * 4, "gmem 写模块降级成功（读 / 写 / 原子）");
        size_t lb = bytes;
        CHECK(s2a_spv_gmem((uint8_t *)mod, &lb, 0, 0, 1) == 0 && lb == bytes, "降级后的逻辑模块再核通过");
        // 负对照：少一个访问位图记位 → 拒收
        words = gmem_write_module(1); bytes = words * 4;
        CHECK(s2a_spv_gmem((uint8_t *)gmem_w, &bytes, 0, 0, 0) != 0, "负对照：少一条位图记位 → 拒");
        bytes = lb;
        // 用降级后的逻辑模块做 parser JSON（vs / fs 共用；map 在 set0/binding0，写日志在 binding1、cbOffset=4）
        static const char b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        char *text = malloc(bytes / 3 * 4 + 8); size_t o = 0;
        const uint8_t *mb = (const uint8_t *)mod;
        for (size_t i = 0; i < bytes; i += 3) {
            uint32_t v = (uint32_t)mb[i] << 16 | (i + 1 < bytes ? (uint32_t)mb[i + 1] << 8 : 0) | (i + 2 < bytes ? mb[i + 2] : 0);
            text[o++] = b64[(v >> 18) & 63]; text[o++] = b64[(v >> 12) & 63];
            text[o++] = i + 1 < bytes ? b64[(v >> 6) & 63] : '='; text[o++] = i + 2 < bytes ? b64[v & 63] : '=';
        }
        text[o] = 0;
        char *json = malloc(o * 2 + 1200);
        int jn = snprintf(json, o * 2 + 1200,
            "{\"schema\":\"s2a-direct-program-v1\",\"content\":{\"stages\":["
            "{\"stage\":\"vs\",\"spirv\":\"%s\"},{\"stage\":\"fs\",\"spirv\":\"%s\"}],\"bindings\":["
            "{\"stage\":\"vs\",\"kind\":\"storage\",\"set\":0,\"binding\":0,\"count\":1,\"rw\":false,\"cbSlot\":255,\"cbOffset\":0},"
            "{\"stage\":\"vs\",\"kind\":\"storage\",\"set\":0,\"binding\":1,\"count\":1,\"rw\":true,\"cbSlot\":255,\"cbOffset\":4}]}}", text, text);
        struct fd_program pg; memset(&pg, 0, sizeof pg); char why[256] = "";
        rc = nvn_vk_program_parse_graphics((const uint8_t *)json, (size_t)jn, &pg, why, sizeof why);
        snprintf(msg, sizeof msg, "parser 收池表 + 写日志（rc=%d why=%s）", rc, why);
        CHECK(rc == 0 && pg.binding_count == 2 && pg.bindings[0].storage_kind == NVK_STORAGE_GMEM &&
              pg.bindings[1].storage_kind == NVK_STORAGE_GMEM_LOG && pg.bindings[1].storage_writable,
              msg);
        if (!rc) nvn_vk_program_free(&pg);
        free(json); free(text); free(mod);
    }

    t_mesh_result();
    t_link();
    if (fails) { printf("direct nvn program result test: %d FAILED\n", fails); return 1; }
    printf("direct nvn program result test: ok\n");
    return 0;
}
