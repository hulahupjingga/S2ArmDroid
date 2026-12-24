// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// 首遇推演不读写回放的摘要备忘（rp_shader.h rp_shader_peek 的合同；实现 android/native/gfx_plat/nvk_shader.c）宿主单测：链生产 nvk_shader.c。
// 回放取程序的快路摘要里，分离贴图槽那份按「槽的代号」（rp_tex_sep_gen，跟着回放状态 rp_S 走）对，组合槽 / 高槽按句柄内容对。
//   推演用的是自己那份状态：代号对不上它，用回放那份备忘会把回放状态的摘要配给推演（推出错的程序 → 白建），
//   推演写进去也会换掉回放的热项（回放下一笔重算）。合同：推演另用按内容对的备忘，回放那几份一格都不碰。
// 期望值手算：贴图事实摘要的替身是本文件的 fact_sig（句柄逐个混进 FNV），期望 = 替身对那组句柄的值；「没重算」按替身被调次数判。
// 负对照（android/tools/nvk_shader_peek_test.sh 每次都跑）：推演走回放的分离槽 / 组合槽备忘，本文件必须红。
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "nvn_backend.h"
#include "rp_state.h"
#include "rp_res.h"
#include "rp_shader.h"
#include "nvn_plat.h"

static int g_checks, g_fail;
#define CHECK(cond) do { g_checks++; if (!(cond)) { g_fail++; fprintf(stderr, "【红】 %s:%d  %s\n", __FILE__, __LINE__, #cond); } } while (0)

// ---- 回放核心与平台的替身（本测试不链回放核心）----
struct rp_state rp_S; struct rp_target rp_R; uint64_t rp_tex_sep_gen[6]; uint8_t rp_ubo_facts_live;
static uint64_t g_rg = 1; static int g_fact_calls;
uint64_t rp_tex_reg_gen(void) { return g_rg; }
int rp_pool_max_id(int samp, int base, int n, enum rp_pool_query query) {
    (void)samp; (void)base; (void)n; (void)query;
    return -1;
}
static uint64_t fact_sig(const uint64_t *h, int n, int base, int pn) {
    uint64_t x = 1469598103934665603ull ^ (uint64_t)(uint32_t)base ^ ((uint64_t)(uint32_t)pn << 32);
    for (int i = 0; i < n; i++) { x ^= h[i]; x *= 1099511628211ull; }
    return x;
}
uint64_t rp_tex_fact_sig(const uint64_t *handles, int n, int tex_base, int tex_pool_n) { g_fact_calls++; return fact_sig(handles, n, tex_base, tex_pool_n); }
void nvn_plat_log(int level, const char *cls, const char *text) { (void)level; (void)cls; (void)text; }
int nvn_plat_flag(const char *name, int dflt) { (void)name; return dflt; }
const char *nvn_plat_dir(int which) { (void)which; return NULL; }
void nvn_plat_safepoint(void) {}
uint64_t nvn_unimpl(const char *cls, const char *name, const void *site) { (void)cls; (void)name; (void)site; return 0; }

uint64_t nvk_shader_fact_sig_test(const struct rp_state *S, int kind, int st);   // nvk_shader.c 单测出口

// kind 1 分离槽（rp_S.tex[0][128..]）/ 0 组合槽（rp_S.tex[0][0..31]）：回放算一次（备忘填上）→ 推演用另一组句柄算 → 回放再算一次
static void case_memo(int kind, const char *name) {
    const int f0 = g_fail;
    memset(&rp_S, 0, sizeof rp_S); rp_S.tex_base = 3; rp_S.tex_pool_n = 64; rp_tex_sep_gen[0] = 5; g_rg++;
    uint64_t *live = kind ? &rp_S.tex[0][128] : rp_S.tex[0]; const int n = kind ? 128 : 32;
    live[0] = 11;
    const uint64_t want_live = fact_sig(live, n, 3, 64);
    const uint64_t l1 = nvk_shader_fact_sig_test(&rp_S, kind, 0);
    static struct rp_state peek; peek = rp_S;
    uint64_t *ph = kind ? &peek.tex[0][128] : peek.tex[0];
    ph[0] = 12;   // 推演那份：同一阶段、同一槽代号，句柄不同
    const uint64_t want_peek = fact_sig(ph, n, 3, 64);
    const uint64_t p = nvk_shader_fact_sig_test(&peek, kind, 0);
    const int calls = g_fact_calls;
    const uint64_t l2 = nvk_shader_fact_sig_test(&rp_S, kind, 0);
    CHECK(want_live != want_peek);
    CHECK(l1 == want_live);
    CHECK(p == want_peek);            // 推演拿到的是它自己那组句柄的摘要，不是回放备忘里的
    CHECK(l2 == want_live);
    CHECK(g_fact_calls == calls);     // 回放第二次直接用备忘：推演没换掉回放的热项
    printf("%s %s\n", g_fail == f0 ? "通" : "【红】", name);
}

int main(void) {
    case_memo(1, "推演的分离槽摘要不读写回放备忘（回放备忘只比槽代号）");
    case_memo(0, "推演的组合槽摘要不换掉回放备忘的热项");
    printf("nvk_shader_peek：%d 项检查，%d 项红\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
