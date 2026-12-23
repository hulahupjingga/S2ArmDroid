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

// 跨车道运算（OpGroupNonUniform* 333–366）或车道号 / 掩码输入（BuiltIn 41、4416–4420）。
//   TS/MS 还要识别只读 SubgroupSize（36）的核：64 道改写要把该读数变成 32。仅声明能力不算。
//   按字序逐条走，残缺模块当作有
static inline int nvn_vk_spirv_native_lanes_ex(const uint8_t *spirv, size_t length, int include_size) {
    if (!spirv || length < 20 || length % 4) return 1;
    for (size_t i = 20; i < length;) {
        uint32_t w; memcpy(&w, spirv + i, 4);
        const uint32_t op = w & 0xffffu; const size_t step = (size_t)(w >> 16) * 4;
        if (!step || step > length - i) return 1;
        if (op >= 333 && op <= 366) return 1;
        if (op == 71 && step >= 16) {   // OpDecorate 目标 BuiltIn 值
            uint32_t deco[2]; memcpy(deco, spirv + i + 8, 8);
            if (deco[0] == 11 && ((include_size && deco[1] == 36) || deco[1] == 41 ||
                                  (deco[1] >= 4416 && deco[1] <= 4420))) return 1;
        }
        i += step;
    }
    return 0;
}

static inline int nvn_vk_spirv_native_lanes(const uint8_t *spirv, size_t length) {
    return nvn_vk_spirv_native_lanes_ex(spirv, length, 0);
}
