// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
#pragma once
// #2918：程序用了 warp（32 道）指令时，翻译器按宿主子组宽度出码，并在结果依赖里记一条 QueryHostSubgroupSize（只有
//   vote / ballot / shuffle / 道号 / 道掩码这几类指令会问）。返回记下的宿主子组宽度；没用 warp 指令返回 0，结果不合法返回 -1。
//   宽度 < 32（Mali 为 16）时翻译器按「≤ 32」直接用原生子组运算，程序假设的 32 道只剩一半：#2918 的诊断读数。
// 做成头内 static inline、只依赖 jv：唯一运行期调用方 nvk_shader.c 本来就链 jv.c；若放进 nvn_vk_program_result.c，
//   链接会为这一个符号整份拉进 program_result.o，和十来个自带 nvn_vk_program_* 桩的单测撞名。
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "../direct/jv.h"

static inline int nvn_vk_program_warp_lanes(const uint8_t *bytes, size_t length) {
    struct s2a_jv doc = {(const char *)bytes, length}, body, deps, item, v;
    char text[64];
    if (!bytes || !length) return -1;
    if (s2a_jv_obj_find(doc, "content", &body)) body = doc;
    if (s2a_jv_obj_find(body, "dependencies", &deps) || !s2a_jv_is_array(deps)) return -1;
    int n = s2a_jv_arr_count(deps);
    if (n < 0) return -1;
    struct s2a_jv_it deps_it; s2a_jv_arr_begin(deps, &deps_it);   // 顺序取（见 jv.h s2a_jv_arr_next）
    for (int i = 0; i < n; i++) {
        if (s2a_jv_arr_next(&deps_it, &item) != 1 || s2a_jv_obj_find(item, "method", &v) || s2a_jv_str(v, text, sizeof text)) return -1;
        if (strcmp(text, "QueryHostSubgroupSize")) continue;
        if (s2a_jv_obj_find(item, "value", &v) || s2a_jv_str(v, text, sizeof text)) return -1;
        char *e; unsigned long lanes = strtoul(text, &e, 10);
        if (e == text || *e || lanes < 1 || lanes > 128) return -1;
        return (int)lanes;
    }
    return 0;
}

// SPIR-V 里有没有原生子组的东西：跨车道运算（OpGroupNonUniform* 333–366），或车道号 / 车道掩码输入（BuiltIn 41、4416–4420）。
//   窄子组上计算着色器按 32 道模拟过的两样都没有；有 = 没模拟（交换落在发散控制流里，或是按 32 道编的便携库件）。
//   按字序逐条走，残缺模块当作有
static inline int nvn_vk_spirv_native_lanes(const uint8_t *spirv, size_t length) {
    if (!spirv || length < 20 || length % 4) return 1;
    for (size_t i = 20; i < length;) {
        uint32_t w; memcpy(&w, spirv + i, 4);
        const uint32_t op = w & 0xffffu; const size_t step = (size_t)(w >> 16) * 4;
        if (!step || step > length - i) return 1;
        if (op >= 333 && op <= 366) return 1;
        if (op == 71 && step >= 16) {   // OpDecorate 目标 BuiltIn 值
            uint32_t deco[2]; memcpy(deco, spirv + i + 8, 8);
            if (deco[0] == 11 && (deco[1] == 41 || (deco[1] >= 4416 && deco[1] <= 4420))) return 1;
        }
        i += step;
    }
    return 0;
}
// A 32-lane portable CS can expand a warp reduction into a ballot followed by indexed reads
// of all 32 lanes. Re-basing those indices for a wider host leaves the full shuffle sequence
// in divergent control flow. Ask the native compiler to lower these modules for the actual
// subgroup width instead. The warm path only has the SPIR-V, not the original instructions.
static inline int nvn_vk_cs_lib_warp_scan(const uint8_t *spirv, size_t length, uint32_t width) {
    if (width <= 32) return 0;
    if (!spirv || length < 20 || length % 4) return 1;
    uint32_t bound;
    memcpy(&bound, spirv + 12, 4);
    if (!bound || bound > (1u << 22)) return 1;
    uint8_t *lane = calloc(bound, 1);   // id -> constant lane + 1, zero for other ids
    if (!lane) return 1;
    int vote = 0, retry = 0;
    uint32_t seen = 0;
    for (size_t p = 20; p < length;) {
        uint32_t head;
        memcpy(&head, spirv + p, 4);
        const size_t step = (head >> 16) * 4;
        const uint32_t op = head & 0xffff;
        if (!step || step > length - p) { retry = 1; break; }
        if (op == 43 && step == 16) {  // OpConstant
            uint32_t id, value;
            memcpy(&id, spirv + p + 8, 4);
            memcpy(&value, spirv + p + 12, 4);
            if (id < bound && value < 32) lane[id] = (uint8_t)(value + 1);
        } else if (op == 248) {        // OpLabel
            vote = 0;
            seen = 0;
        } else if (op == 339 && step == 20) { // OpGroupNonUniformBallot
            vote = 1;
        } else if (vote && op == 345 && step == 24) { // OpGroupNonUniformShuffle
            uint32_t index;
            memcpy(&index, spirv + p + 20, 4);
            if (index < bound && lane[index]) seen |= 1u << (lane[index] - 1);
            if (seen == UINT32_MAX) { retry = 1; break; }
        }
        p += step;
    }
    free(lane);
    return retry;
}
