// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
#pragma once

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "nvn_backend.h"

/* 整池数组挪进独立的整池组（后端内部改号，翻译器输出与离线库指纹都不变）。
 *
 * 翻译器把整池数组（布局来源 NVN_RB_TEXP 贴图池 / NVN_RB_SAMPP 采样器池）和本程序的普通贴图一起放在贴图组（set 2），
 * 整池组的布局于是每个程序一份，整池组（几 MiB 一份）没法跨程序共用。这里在着色器装载时把这两类数组的
 * DescriptorSet 装饰改成 pset、Binding 改成只由「阶段 + 图像类型」决定的固定号，并同步改 ents[] 的 set / binding：
 *   贴图池：binding = (stage * NVK_POOL_SET_NSLOT + slot) * 2，slot 由数组元素的 OpTypeImage 定（维度 1D/2D/3D/Cube × 数组 × 多采样
 *           × 深度 0/1/2 × 取值类 浮点/有符号/无符号，共 144 种）。翻译器每种贴图类型 / 标志各建一条贴图池数组（回放层按类型
 *           各取一张池快照，rp_res.c rp_pool_table 的 dtt / dcls），同类型的数组内容相同，所以按类型定号，所有程序里同类型落同一个号；
 *   采样器池：binding = (stage * NVK_POOL_SET_NSLOT + k) * 2 + 1，k = 本着色器里采样器池数组的序号（采样器池只有一种内容）。
 * 不同阶段各占各的号（各阶段拿到的池快照可以不同，回放层按阶段解析，见 rp_draw.c 的 g_ptd），不合并。
 * 核心按 ents 下标绑定（nvn_gpu_pool_bind 的 ent），不按 set / binding，后端内部改号对核心不可见。
 *
 * 两遍：第一遍只读、全部核过（每个整池项恰好对上一个变量、装饰不经 OpDecorationGroup、目标组里原本没有任何变量），
 * 第二遍才拷贝改写，ents 与 SPIR-V 一起改，不会半改。
 * 返回 NVK_POOL_SET_OK = 改了（*out 是新代码，调用方 free）；NVK_POOL_SET_SKIP = 没有整池数组或形状不认，什么都没改；
 * NVK_POOL_SET_OOM = 内存不够，什么都没改。 */
enum { NVK_POOL_SET_OOM = -2, NVK_POOL_SET_SKIP = 0, NVK_POOL_SET_OK = 1 };
enum { NVK_POOL_SET_NSLOT = 4 * 2 * 2 * 3 * 3 };

// 开不开：按实际用到的最高组号算，最高组号 + 1 ≤ maxBoundDescriptorSets。
//   整池组占 pset；脏页变体（land bitmap）在着色器最高组号之后再加一组补丁组（backend_vulkan_dirty_dispatch.inc 取「最大组号 + 1」），开着就是 pset + 1。
//   GPL 分阶段独立 set（Turnip）的四组是按阶段固定排的独立布局，整池组没接进那套，那条路不开（返回 0）。
//   例：Adreno 830 max 7 → 最高 5，开；Maleoon 916 max 6 → 最高 5，开、零余量；max 5 → 关，着色器不改号，整池数组照旧在贴图组。
static inline int nvk_pool_set_fits(uint32_t max_sets, uint32_t pset, int gpl_stage_sets, int dirty_on) {
    if (gpl_stage_sets) return 0;
    const uint32_t highest = pset + (dirty_on ? 1u : 0u);
    return highest + 1u <= max_sets;
}
static inline uint32_t nvk_pool_set_binding(uint32_t stage, uint32_t slot, int sampler) {
    return (stage * NVK_POOL_SET_NSLOT + slot) * 2u + (sampler ? 1u : 0u);
}
// 变量 id → 数组元素的图像类型 → slot；认不出（不是图像数组、维度不在四种里、取值类型不是 32 位浮点 / 整数）回 -1。
static inline int nvk_pool_set_image_slot(const uint32_t *code, size_t words, uint32_t var) {
    uint32_t ptr = 0, pointee = 0, elem = 0, image = 0, sampled = 0; int64_t slot = -1;
    for (size_t at = 5; at < words; at += code[at] >> 16)
        if ((code[at] & 0xffffu) == 59u && (code[at] >> 16) >= 4 && code[at + 2] == var) { ptr = code[at + 1]; break; }   // OpVariable
    for (size_t at = 5; ptr && at < words; at += code[at] >> 16)
        if ((code[at] & 0xffffu) == 32u && (code[at] >> 16) == 4 && code[at + 1] == ptr) { pointee = code[at + 3]; break; }   // OpTypePointer
    for (size_t at = 5; pointee && at < words; at += code[at] >> 16) {
        const uint32_t op = code[at] & 0xffffu;
        if ((op == 28u /* OpTypeArray */ || op == 29u /* OpTypeRuntimeArray */) && (code[at] >> 16) >= 3 && code[at + 1] == pointee) { elem = code[at + 2]; break; }
    }
    for (size_t at = 5; elem && at < words; at += code[at] >> 16)
        if ((code[at] & 0xffffu) == 27u /* OpTypeSampledImage */ && (code[at] >> 16) == 3 && code[at + 1] == elem) { elem = code[at + 2]; break; }
    for (size_t at = 5; elem && at < words; at += code[at] >> 16) {
        if ((code[at] & 0xffffu) != 25u /* OpTypeImage */ || (code[at] >> 16) < 9 || code[at + 1] != elem) continue;
        image = (uint32_t)at; sampled = code[at + 2]; break;
    }
    if (!image) return -1;
    const uint32_t dim = code[image + 3], depth = code[image + 4], arrayed = code[image + 5], ms = code[image + 6];
    if (dim > 3u || depth > 2u || arrayed > 1u || ms > 1u) return -1;   // 1D / 2D / 3D / Cube 之外（Rect / Buffer / SubpassData）不在池里
    for (size_t at = 5; at < words; at += code[at] >> 16) {
        // 只在标量类型声明里找结果 ID。OpEntryPoint 的第一个操作数是执行模型，GLCompute = 5 也可能是 float 的 ID。
        const uint32_t op = code[at] & 0xffffu;
        if ((op != 21u && op != 22u) || (code[at] >> 16) < 3 || code[at + 1] != sampled) continue;
        if (op == 22u /* OpTypeFloat */ && (code[at] >> 16) >= 3 && code[at + 2] == 32u) slot = 0;
        else if (op == 21u /* OpTypeInt */ && (code[at] >> 16) == 4 && code[at + 2] == 32u) slot = code[at + 3] ? 1 : 2;
        break;
    }
    if (slot < 0) return -1;
    return (int)((((dim * 2u + arrayed) * 2u + ms) * 3u + depth) * 3u + (uint32_t)slot);
}

static inline int nvn_vk_pool_set_remap(uint32_t stage, const uint32_t *code, size_t words, nvn_gpu_layout_ent *ents, uint32_t nent,
                                        uint32_t pset, uint32_t **out) {
    *out = NULL;
    if (!code || words < 5 || code[0] != 0x07230203u || !ents || !nent || stage > 5u) return NVK_POOL_SET_SKIP;
    // 只搬采样池。计算存储图像池留在原图像组，混用时也不参与采样池的槽号分配。
    uint32_t npool = 0;
    for (uint32_t i = 0; i < nent; i++) {
        if (ents[i].src_kind == NVN_RB_TEXP || ents[i].src_kind == NVN_RB_SAMPP) npool++;
        else if (ents[i].set == pset) return NVK_POOL_SET_SKIP;   // 目标组里已经有别的项
    }
    if (!npool) return NVK_POOL_SET_SKIP;
    // 每个整池项：对上的变量、它的 DescriptorSet / Binding 字下标、新绑定号
    struct ps_hit { uint32_t id, set_at, bind_at, nbind; } *hit = calloc(nent, sizeof *hit);
    if (!hit) return NVK_POOL_SET_OOM;
    int rc = NVK_POOL_SET_SKIP;
    uint32_t ks = 0;
    for (uint32_t i = 0; i < nent; i++) {
        if (ents[i].src_kind != NVN_RB_SAMPP) continue;
        if (ks >= NVK_POOL_SET_NSLOT) goto done;
        hit[i].nbind = nvk_pool_set_binding(stage, ks++, 1);
    }
    // 第一遍：按装饰找变量。一个变量的组号 / 绑定号各只认一条装饰。
    for (size_t at = 5; at < words;) {
        const uint32_t op = code[at] & 0xffffu, len = code[at] >> 16;
        if (!len || at + len > words) goto done;
        if (op == 73u /* OpDecorationGroup */ || op == 74u /* OpGroupDecorate */) goto done;
        if (op == 71u /* OpDecorate */ && len == 4 && code[at + 2] == 34u /* DescriptorSet */ && code[at + 3] == pset) goto done;   // 目标组里原本就有变量
        at += len;
    }
    for (uint32_t i = 0; i < nent; i++) {
        if (ents[i].src_kind != NVN_RB_TEXP && ents[i].src_kind != NVN_RB_SAMPP) continue;
        uint32_t found = 0, id = 0, set_at = 0, bind_at = 0;
        // 先按（组, 绑定）认出变量：同时带这两条装饰、值对得上的 id 恰好一个
        for (size_t at = 5; at < words; at += code[at] >> 16) {
            if ((code[at] & 0xffffu) != 71u || (code[at] >> 16) != 4 || code[at + 2] != 34u || code[at + 3] != ents[i].set) continue;
            const uint32_t cand = code[at + 1];
            for (size_t b = 5; b < words; b += code[b] >> 16)
                if ((code[b] & 0xffffu) == 71u && (code[b] >> 16) == 4 && code[b + 1] == cand && code[b + 2] == 33u /* Binding */ &&
                    code[b + 3] == ents[i].binding) {
                    if (found++) goto done;
                    id = cand; set_at = (uint32_t)at + 3; bind_at = (uint32_t)b + 3;
                }
        }
        if (found != 1) goto done;
        // 同一个变量不许有第二条组号 / 绑定号装饰
        uint32_t nset = 0, nbind = 0;
        for (size_t at = 5; at < words; at += code[at] >> 16)
            if ((code[at] & 0xffffu) == 71u && (code[at] >> 16) >= 3 && code[at + 1] == id) {
                if (code[at + 2] == 34u) nset++;
                if (code[at + 2] == 33u) nbind++;
            }
        if (nset != 1 || nbind != 1) goto done;
        for (uint32_t j = 0; j < i; j++) if (hit[j].id == id) goto done;   // 两个布局项对上同一个变量
        if (ents[i].src_kind == NVN_RB_TEXP) {   // 贴图池按图像类型定号；同一着色器里两条同类型的贴图池对不上「一类一号」，不认
            const int slot = nvk_pool_set_image_slot(code, words, id);
            if (slot < 0) goto done;
            hit[i].nbind = nvk_pool_set_binding(stage, (uint32_t)slot, 0);
            for (uint32_t j = 0; j < i; j++) if (hit[j].id && hit[j].nbind == hit[i].nbind) goto done;
        }
        hit[i].id = id; hit[i].set_at = set_at; hit[i].bind_at = bind_at;
    }
    // 第二遍：拷贝改写，ents 同步改
    uint32_t *copy = malloc(words * sizeof *copy);
    if (!copy) { rc = NVK_POOL_SET_OOM; goto done; }
    memcpy(copy, code, words * sizeof *copy);
    for (uint32_t i = 0; i < nent; i++) {
        if (!hit[i].id) continue;
        copy[hit[i].set_at] = pset; copy[hit[i].bind_at] = hit[i].nbind;
        ents[i].set = (uint8_t)pset; ents[i].binding = (uint16_t)hit[i].nbind;
    }
    *out = copy; rc = NVK_POOL_SET_OK;
done:
    free(hit);
    return rc;
}
