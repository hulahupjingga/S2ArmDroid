// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// 整池数组改号（android/native/nvn/nvn_vk_pool_set.h）纯宿主用例：手写 SPIR-V 装饰，期望值按公式手算
//   贴图池 binding = (阶段 × 144 + slot) × 2，slot = (((维度 × 2 + 数组) × 2 + 多采样) × 3 + 深度) × 3 + 取值类（浮点 0 / 有符号 1 / 无符号 2）；
//   采样器池 binding = (阶段 × 144 + 序号) × 2 + 1；组号 = 4。
//   片元(1) 2D 浮点：slot 逐层 (1×2+0)=2 → ×2+0=4 → ×3+0=12 → ×3+0=36，binding = (144+36)×2 = 360；
//   片元采样器池 k=0：(144+0)×2+1 = 289。计算(5) 2D 浮点 slot 36 → (720+36)×2 = 1512；3D 浮点 (2×2)=4→8→24→72 → (720+72)×2 = 1584；
//   2D 有符号 slot 37 → 1514；计算采样器池 k=0 → 1441。
#include "nvn_vk_pool_set.h"
#include <stdio.h>

static int g_fail;
#define CHECK(c, ...) do { if (!(c)) { g_fail++; fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } } while (0)

enum { DSET = 34, DBIND = 33 };
static uint32_t code[256]; static size_t nw;
static void begin(void) { nw = 0; code[nw++] = 0x07230203u; code[nw++] = 0x00010000u; code[nw++] = 0; code[nw++] = 100; code[nw++] = 0;
                          code[nw++] = (2u << 16) | 17u; code[nw++] = 1; }   // OpCapability Shader
static void deco(uint32_t id, uint32_t what, uint32_t v) { code[nw++] = (4u << 16) | 71u; code[nw++] = id; code[nw++] = what; code[nw++] = v; }
static void var(uint32_t id, uint32_t set, uint32_t binding) { deco(id, DSET, set); deco(id, DBIND, binding); }
// 类型：f32 = 90、i32 = 91、数组长 = 92（不解引用）；图像数组变量 id 的类型链：图像 id+100 → 数组 id+200 → 指针 id+300
static void types(void) { code[nw++] = (3u << 16) | 22u; code[nw++] = 90; code[nw++] = 32;
                          code[nw++] = (4u << 16) | 21u; code[nw++] = 91; code[nw++] = 32; code[nw++] = 1; }
static void image_var(uint32_t id, uint32_t sampled_type, uint32_t dim, uint32_t depth, uint32_t arrayed, uint32_t ms) {
    code[nw++] = (9u << 16) | 25u; code[nw++] = id + 100; code[nw++] = sampled_type; code[nw++] = dim; code[nw++] = depth;
    code[nw++] = arrayed; code[nw++] = ms; code[nw++] = 1; code[nw++] = 0;
    code[nw++] = (4u << 16) | 28u; code[nw++] = id + 200; code[nw++] = id + 100; code[nw++] = 92;
    code[nw++] = (4u << 16) | 32u; code[nw++] = id + 300; code[nw++] = 0; code[nw++] = id + 200;
    code[nw++] = (4u << 16) | 59u; code[nw++] = id + 300; code[nw++] = id; code[nw++] = 0;
}
static uint32_t word_of(const uint32_t *w, size_t n, uint32_t id, uint32_t what) {   // 找 id 的某条装饰值；没有回 UINT32_MAX
    for (size_t at = 5; at < n; at += w[at] >> 16)
        if ((w[at] & 0xffffu) == 71u && w[at + 1] == id && w[at + 2] == what) return w[at + 3];
    return UINT32_MAX;
}
static nvn_gpu_layout_ent ent(uint8_t set, uint16_t binding, uint8_t cls, uint8_t src) {
    nvn_gpu_layout_ent e = {0}; e.set = set; e.binding = binding; e.cls = cls; e.src_kind = src; e.count = src == NVN_RB_TEXP || src == NVN_RB_SAMPP ? 8449 : 1;
    return e;
}

// 片元：一张贴图池 + 一张采样器池 + 普通贴图 + UBO
static void fs_case(nvn_gpu_layout_ent e[4]) {
    begin(); var(13, 0, 1); var(12, 2, 0); var(10, 2, 5); var(11, 2, 6); types(); image_var(10, 90, 1, 0, 0, 0);
    e[0] = ent(0, 1, NVN_GPU_RES_UBO, NVN_RB_CBUF); e[1] = ent(2, 0, NVN_GPU_RES_TEX, NVN_RB_TEX);
    e[2] = ent(2, 5, NVN_GPU_RES_TEX, NVN_RB_TEXP); e[3] = ent(2, 6, NVN_GPU_RES_SAMP, NVN_RB_SAMPP);
}
static int same_ents(const nvn_gpu_layout_ent *a, const nvn_gpu_layout_ent *b, uint32_t n) { return !memcmp(a, b, n * sizeof *a); }

int main(void) {
    nvn_gpu_layout_ent e[8], keep[8]; uint32_t *out = NULL;
    // 1) 正常：两条整池挪到组 4，片元 2D 浮点贴图池 → 360、采样器池 → 289；普通项与原代码不动
    fs_case(e); memcpy(keep, e, sizeof keep); uint32_t orig[256]; memcpy(orig, code, sizeof orig);
    int rc = nvn_vk_pool_set_remap(NVN_GPU_SH_FS, code, nw, e, 4, 4, &out);
    CHECK(rc == NVK_POOL_SET_OK && out, "片元两条整池：期望改号 → rc=%d", rc);
    if (out) {
        CHECK(word_of(out, nw, 10, DSET) == 4 && word_of(out, nw, 10, DBIND) == 360, "贴图池 期望 (4, 360) → (%u, %u)", word_of(out, nw, 10, DSET), word_of(out, nw, 10, DBIND));
        CHECK(word_of(out, nw, 11, DSET) == 4 && word_of(out, nw, 11, DBIND) == 289, "采样器池 期望 (4, 289) → (%u, %u)", word_of(out, nw, 11, DSET), word_of(out, nw, 11, DBIND));
        CHECK(word_of(out, nw, 12, DSET) == 2 && word_of(out, nw, 12, DBIND) == 0 && word_of(out, nw, 13, DSET) == 0 && word_of(out, nw, 13, DBIND) == 1,
              "普通贴图 / UBO 期望不动");
        CHECK(e[2].set == 4 && e[2].binding == 360 && e[3].set == 4 && e[3].binding == 289, "布局项 期望 (4,360)(4,289) → (%u,%u)(%u,%u)", e[2].set, e[2].binding, e[3].set, e[3].binding);
        CHECK(same_ents(e, keep, 2) && e[2].count == 8449 && e[2].src_kind == NVN_RB_TEXP, "别的字段与普通项期望不动");
        CHECK(!memcmp(orig, code, nw * sizeof *code), "原代码期望不动（改的是拷贝）");
        free(out); out = NULL;
    }
    // 2) 计算阶段（5）两张贴图池（3D 浮点、2D 有符号）+ 一张采样器池：1584 / 1514 / 1441
    begin(); var(20, 2, 3); var(21, 2, 4); var(22, 2, 7); types(); image_var(20, 90, 2, 0, 0, 0); image_var(21, 91, 1, 0, 0, 0);
    e[0] = ent(2, 3, NVN_GPU_RES_TEX, NVN_RB_TEXP); e[1] = ent(2, 4, NVN_GPU_RES_TEX, NVN_RB_TEXP); e[2] = ent(2, 7, NVN_GPU_RES_SAMP, NVN_RB_SAMPP);
    rc = nvn_vk_pool_set_remap(NVN_GPU_SH_CS, code, nw, e, 3, 4, &out);
    CHECK(rc == NVK_POOL_SET_OK && out && word_of(out, nw, 20, DBIND) == 1584 && word_of(out, nw, 21, DBIND) == 1514 && word_of(out, nw, 22, DBIND) == 1441 &&
          e[0].binding == 1584 && e[1].binding == 1514 && e[2].binding == 1441 && e[0].set == 4 && e[2].set == 4,
          "计算两张贴图池：期望 1584 / 1514 / 1441 → rc=%d %u %u %u", rc, e[0].binding, e[1].binding, e[2].binding);
    free(out); out = NULL;
    // 3) 目标组里已有变量 → 不认，什么都不改
    fs_case(e); var(14, 4, 0); memcpy(keep, e, sizeof keep);
    rc = nvn_vk_pool_set_remap(NVN_GPU_SH_FS, code, nw, e, 4, 4, &out);
    CHECK(rc == NVK_POOL_SET_SKIP && !out && same_ents(e, keep, 4), "目标组已占：期望不认、不改 → rc=%d", rc);
    // 4) 装饰组（OpDecorationGroup）→ 不认
    fs_case(e); code[nw++] = (2u << 16) | 73u; code[nw++] = 50; memcpy(keep, e, sizeof keep);
    rc = nvn_vk_pool_set_remap(NVN_GPU_SH_FS, code, nw, e, 4, 4, &out);
    CHECK(rc == NVK_POOL_SET_SKIP && !out && same_ents(e, keep, 4), "装饰组：期望不认 → rc=%d", rc);
    // 5) 两个变量同在 (2, 5) → 认不出唯一的那个，不认
    fs_case(e); var(15, 2, 5); memcpy(keep, e, sizeof keep);
    rc = nvn_vk_pool_set_remap(NVN_GPU_SH_FS, code, nw, e, 4, 4, &out);
    CHECK(rc == NVK_POOL_SET_SKIP && !out && same_ents(e, keep, 4), "同号两个变量：期望不认 → rc=%d", rc);
    // 6) 整池项对不上任何变量 → 不认
    fs_case(e); e[3].binding = 9; memcpy(keep, e, sizeof keep);
    rc = nvn_vk_pool_set_remap(NVN_GPU_SH_FS, code, nw, e, 4, 4, &out);
    CHECK(rc == NVK_POOL_SET_SKIP && !out && same_ents(e, keep, 4), "对不上变量：期望不认 → rc=%d", rc);
    // 7) 没有整池数组 → 不认（零分配）
    begin(); var(13, 0, 1); e[0] = ent(0, 1, NVN_GPU_RES_UBO, NVN_RB_CBUF);
    rc = nvn_vk_pool_set_remap(NVN_GPU_SH_VS, code, nw, e, 1, 4, &out);
    CHECK(rc == NVK_POOL_SET_SKIP && !out && e[0].set == 0, "没有整池：期望不认 → rc=%d", rc);
    // 8) 同一变量带两条组号装饰 → 不认
    fs_case(e); deco(10, DSET, 2); memcpy(keep, e, sizeof keep);
    rc = nvn_vk_pool_set_remap(NVN_GPU_SH_FS, code, nw, e, 4, 4, &out);
    CHECK(rc == NVK_POOL_SET_SKIP && !out && same_ents(e, keep, 4), "重复组号装饰：期望不认 → rc=%d", rc);
    // 9) 同一着色器两张同类型（2D 浮点）贴图池 → 一类一号对不上，不认
    begin(); var(30, 2, 0); var(31, 2, 1); types(); image_var(30, 90, 1, 0, 0, 0); image_var(31, 90, 1, 0, 0, 0);
    e[0] = ent(2, 0, NVN_GPU_RES_TEX, NVN_RB_TEXP); e[1] = ent(2, 1, NVN_GPU_RES_TEX, NVN_RB_TEXP); memcpy(keep, e, sizeof keep);
    rc = nvn_vk_pool_set_remap(NVN_GPU_SH_FS, code, nw, e, 2, 4, &out);
    CHECK(rc == NVK_POOL_SET_SKIP && !out && same_ents(e, keep, 2), "两张同类型贴图池：期望不认 → rc=%d", rc);
    // 10) 贴图池变量查不到图像类型 → 不认
    begin(); var(40, 2, 0); e[0] = ent(2, 0, NVN_GPU_RES_TEX, NVN_RB_TEXP); memcpy(keep, e, sizeof keep);
    rc = nvn_vk_pool_set_remap(NVN_GPU_SH_FS, code, nw, e, 1, 4, &out);
    CHECK(rc == NVK_POOL_SET_SKIP && !out && same_ents(e, keep, 1), "没有图像类型：期望不认 → rc=%d", rc);
    // 11) 不同程序同类型落同一个号：甲只有 2D 浮点，乙先 3D 再 2D 浮点 → 两边 2D 都是 360
    begin(); var(50, 2, 0); types(); image_var(50, 90, 1, 0, 0, 0); e[0] = ent(2, 0, NVN_GPU_RES_TEX, NVN_RB_TEXP);
    rc = nvn_vk_pool_set_remap(NVN_GPU_SH_FS, code, nw, e, 1, 4, &out); free(out); out = NULL;
    const uint32_t a2d = e[0].binding;
    begin(); var(60, 2, 3); var(61, 2, 4); types(); image_var(60, 90, 2, 0, 0, 0); image_var(61, 90, 1, 0, 0, 0);
    e[0] = ent(2, 3, NVN_GPU_RES_TEX, NVN_RB_TEXP); e[1] = ent(2, 4, NVN_GPU_RES_TEX, NVN_RB_TEXP);
    int rc2 = nvn_vk_pool_set_remap(NVN_GPU_SH_FS, code, nw, e, 2, 4, &out); free(out); out = NULL;
    CHECK(rc == NVK_POOL_SET_OK && rc2 == NVK_POOL_SET_OK && a2d == 360 && e[1].binding == 360 && e[0].binding == (144 + 72) * 2,
          "跨程序同类型同号：期望甲 2D 360、乙 3D 432 / 2D 360 → %u / %u / %u", a2d, e[0].binding, e[1].binding);
    // 12) 开关按最高组号算（整池组 4、脏页补丁组 5）：max 7 开；max 6 开（最高 5 + 1 = 6，零余量）；max 5 关；
    //     max 5 但脏页变体关（最高 4）开；GPL 分阶段独立 set 一律关
    CHECK(nvk_pool_set_fits(7, 4, 0, 1) == 1, "max 7 + 脏页：期望开");
    CHECK(nvk_pool_set_fits(6, 4, 0, 1) == 1, "max 6 + 脏页：期望开（最高 5 不越界）");
    CHECK(nvk_pool_set_fits(5, 4, 0, 1) == 0, "max 5 + 脏页：期望关（最高 5 越界）");
    CHECK(nvk_pool_set_fits(5, 4, 0, 0) == 1, "max 5 无脏页：期望开（最高 4）");
    CHECK(nvk_pool_set_fits(4, 4, 0, 0) == 0, "max 4：期望关");
    CHECK(nvk_pool_set_fits(8, 4, 1, 1) == 0, "GPL 分阶段：期望关");
    // 13) 直连混合池 CS 的 OpEntryPoint 执行模型 GLCompute = 5，恰好与 float 类型 ID 5 同值。
    //     只挪采样两表，存储图像的布局和装饰都留在 (3,0)。
    begin();
    code[nw++] = (5u << 16) | 15u; code[nw++] = 5; code[nw++] = 47; code[nw++] = 0x6e69616du; code[nw++] = 0;
    var(28, 2, 0); var(34, 2, 1); var(40, 3, 0);
    code[nw++] = (3u << 16) | 22u; code[nw++] = 5; code[nw++] = 32;
    image_var(28, 5, 1, 0, 0, 0);
    e[0] = ent(2, 0, NVN_GPU_RES_TEX, NVN_RB_TEXP); e[1] = ent(2, 1, NVN_GPU_RES_SAMP, NVN_RB_SAMPP);
    e[2] = ent(3, 0, NVN_GPU_RES_IMAGE, NVN_RB_IMGP); e[2].count = 65; e[2].access = NVN_GPU_ACC_RW; keep[2] = e[2];
    rc = nvn_vk_pool_set_remap(NVN_GPU_SH_CS, code, nw, e, 3, 4, &out);
    CHECK(rc == NVK_POOL_SET_OK && out && e[0].set == 4 && e[0].binding == 1512 && e[1].set == 4 && e[1].binding == 1441 &&
          same_ents(&e[2], &keep[2], 1) && word_of(out, nw, 40, DSET) == 3 && word_of(out, nw, 40, DBIND) == 0,
          "计算混合池：期望只搬采样两表 → rc=%d", rc);
    free(out);
    printf("整池改号用例：13 组，红 %d\n", g_fail);
    return g_fail ? 1 : 0;
}
