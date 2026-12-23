// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
#pragma once

#include "nvn_backend.h"

struct nvk_gfx_warm_plan;
// 开局收集，确认无消费者或任务做完后封口。停局须先收齐所有建管线线程再释放读数表。
void nvk_gfx_hints_open(void);
void nvk_gfx_hints_close(void);
void nvk_gfx_hints_release(void);
int nvk_gfx_warm_begin(struct nvk_gfx_warm_plan **out, int (*stopping)(void *), void *user);
void nvk_gfx_warm_build(struct nvk_gfx_warm_plan *plan, size_t index);
void nvk_gfx_warm_finished(struct nvk_gfx_warm_plan *plan);
void nvk_gfx_warm_persist(struct nvk_gfx_warm_plan *plan);
void nvk_gfx_warm_end(struct nvk_gfx_warm_plan *plan);

// Caller pins both shader handles. The backend never installs or returns a pipeline.
// Both calls honor pipe-call admission during device teardown.
int nvn_gpu_vk_gfx_warm_supported(void);
nvn_gpu_rc nvn_gpu_vk_gfx_warm_pipeline(const nvn_gpu_pipe_desc *desc, int require_nan_guard, nvn_gpu_err *err);
// GPL warm: 并行成对数据源（programs-v6 + TSV 对）GPL PRE + FS 预热（仅 use_gpl && stage_sets && dynrender && gpl_eds && nvk_gpl_warm!=0）
enum {
    NVN_GPU_GPL_WARM_PRE = 1u << 1, // 与 GPL_PRE 一致
    NVN_GPU_GPL_WARM_FS  = 1u << 2, // 与 GPL_FS 一致
};
void nvn_gpu_vk_shader_retain(nvn_gpu_shader sh);
int nvn_gpu_vk_shader_gpl_sets_ok(nvn_gpu_shader sh);
int nvn_gpu_vk_shader_content(nvn_gpu_shader sh, uint8_t out[32]);
int nvn_gpu_vk_gpl_warm_supported(void);
int nvn_gpu_vk_gpl_pre_seen(int *out_clip_neg1);
nvn_gpu_rc nvn_gpu_vk_gpl_warm_parts(const nvn_gpu_pipe_desc *desc, unsigned part_mask,
                                     uint8_t out_hit[2], nvn_gpu_err *err);
void nvn_gpu_vk_gpl_warm_stats(uint64_t out_insert[2], uint64_t out_hit[2]);
uint64_t nvn_gpu_vk_gpl_warm_self_evict(void);

// 独立后台池生命周期（不阻塞 nvn_warm 清单/配方预热，Stop 有界 join + 释放全部 retained shader）
int nvk_gpl_warm_start(int have_programs, int (*stopping)(void *), void *user);
void nvk_gpl_warm_seal(void);
void nvk_gpl_warm_persist(void);
void nvk_gpl_warm_stop(void);
// 包内规范配方交同一个池建（不支持 GPL 的设备上起一个只建配方的池）：返回 1 = 已交；0 = 没交（本局不预建配方）。
//   计划在 nvk_gpl_warm_stop 返回之后才能 nvk_gfx_warm_end。
int nvk_gpl_warm_canon(struct nvk_gfx_warm_plan *plan, size_t count, int (*stopping)(void *), void *user);
// *done = 已建完的配方份数；返回 1 = 池里各路都已退出（建完或停局），0 = 还在建，-1 = 没有池
int nvk_gpl_warm_canon_poll(size_t *done);
int nvk_gpl_warm_cap_from_freqs(const unsigned long *freqs, int ncpu);

// 纯频点聚类算法（供 nvk_gpl_warm.inc 与宿主单测共享零重复实现）：
// 全核同频或全大核架构（min_f >= 70% * max_f，如 8E 2x4.32+6x3.53=81.7%）按全核计，
// 异构 big.LITTLE（min_f < 70% * max_f）统计 freq > min_f 的中大核数，cap = clamp(big-1, 1, 4)。
static inline int nvk_gpl_warm_cap_from_freqs_impl(const unsigned long *freqs, int ncpu) {
    if (!freqs || ncpu <= 0) return 1;
    unsigned long min_f = freqs[0], max_f = freqs[0];
    for (int i = 1; i < ncpu; ++i) {
        if (freqs[i] < min_f) min_f = freqs[i];
        if (freqs[i] > max_f) max_f = freqs[i];
    }
    if (max_f == 0) return 1;
    int big = 0;
    if (min_f * 100ul >= max_f * 70ul) {
        big = ncpu;
    } else {
        for (int i = 0; i < ncpu; ++i)
            if (freqs[i] > min_f) big++;
    }
    int cap = big > 1 ? big - 1 : 1;
    if (cap < 1) cap = 1;
    if (cap > 4) cap = 4;
    return cap;
}
