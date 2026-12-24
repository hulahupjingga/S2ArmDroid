// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// 池表 bind 的竞态用例：不建 VkDevice，只跑后端里的宿主自检入口
// （backend_vulkan_pool.inc 的 nvn_gpu_vk_test_pool_race）。
// 受控交错在 bind 取到快照引用之后执行 release；判据是「取到的是不是已释放/已销毁的表」。
#include <inttypes.h>
#include <stddef.h>
#include <stdio.h>

#include "nvn_plat.h"

extern int nvn_gpu_vk_test_storage_pool(void);
extern int nvn_gpu_vk_test_pool_race(void);
extern int nvn_gpu_vk_test_pool_view_lookup(uint32_t count, uint64_t *probes);
extern int nvn_gpu_vk_test_pool_view_equiv(uint32_t count, uint32_t ops, uint32_t seed, uint32_t *mismatch);

// 平台替身：这条用例只走句柄/锁路径，不读系统属性、不写日志、不落盘。
// 签名照 graphics/nvn/replay/nvn_plat.h，和 t_backend_vk.c 里的宿主实现同口径。
int nvn_plat_flag(const char *name, int dflt) { (void)name; return dflt; }
void nvn_plat_log(int level, const char *cls, const char *text) { (void)level; (void)cls; (void)text; }
const char *nvn_plat_dir(int which) { (void)which; return NULL; }
void nvn_plat_safepoint(void) {}

int main(void) {
    // 先跑索引等价性对拍：随机的登记 / 摘除 / released / 查找序列里，桶索引必须与旧的全链表遍历逐次同结果。
    enum { EQUIV_VIEWS = 512, EQUIV_OPS = 4096 };
    uint32_t mismatch = 0;
    int bad = nvn_gpu_vk_test_pool_view_equiv(EQUIV_VIEWS, EQUIV_OPS, 0x2826u, &mismatch);
    if (bad || mismatch) {
        printf("FAIL pool view equivalence: %u views, %u ops, %u mismatches (entry rc %d)\n",
               EQUIV_VIEWS, EQUIV_OPS, mismatch, bad);
        return 1;
    }
    printf("pool view equivalence: %u views, %u ops, zero mismatches\n", EQUIV_VIEWS, EQUIV_OPS);
    bad = nvn_gpu_vk_test_pool_race();
    if (bad) {
        printf("pool bind race: %d failure(s)\n", bad);
        return 1;
    }
    printf("pool bind race: PASS\n");
    bad = nvn_gpu_vk_test_storage_pool();
    if (bad) { printf("FAIL storage image pool: %d failures\n", bad); return 1; }
    printf("storage image pool: PASS\n");
    enum { VIEW_COUNT = 4096, PROBE_BUDGET = VIEW_COUNT * 16 };
    uint64_t probes = 0;
    bad = nvn_gpu_vk_test_pool_view_lookup(VIEW_COUNT, &probes);
    if (bad || probes > PROBE_BUDGET) {
        printf("FAIL pool view lookup: %d views, %" PRIu64 " probes (budget %d), %d lifetime failures\n",
               VIEW_COUNT, probes, PROBE_BUDGET, bad);
        return 1;
    }
    printf("pool view lookup: %d views, %" PRIu64 " probes, zero lifetime failures\n", VIEW_COUNT, probes);
    return 0;
}
