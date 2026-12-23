// SPDX-License-Identifier: Apache-2.0
// 只链 rp_draw.c（不链 rp_buf.c / rp_res.c / rp_exec.c / nvn_dirty.c）的夹具：「沿用上一笔」（rp_draw_same.inc）比对用的其余输入。
//   解析环境的代号恒定、写跟踪报不可靠、缓冲不许沿用：每一笔都判「环境变了」照走完整路径；本线程没有同步过的段、没有读到日志事件。
#pragma once
#include "rp_exec.h"
#include "replay_view_track_fixture.h"

uint64_t rp_sub_serial(void) { return 1; }
int rp_sub_defer(void (*fn)(void *arg, int ok), void *arg) { (void)fn; (void)arg; return 0; }   // rp_exec.c 的替身：本夹具不录提交，同真实现「没有当前提交返回 0」（池表写回登记具名跳过）
uint64_t nvn_dirty_now(void) { return 1; }
uint64_t nvn_dirty_mapping_generation(void) { return 1; }
int nvn_dirty_tracking_unreliable(void) { return 1; }
size_t nvn_dirty_page_size(void) { return 4096; }   // 池表同步按页判（rp_gmem.h gm_sync）引用；写跟踪报不可靠，实际不走按页
uint64_t rp_buf_epoch(void) { return 1; }
int rp_buf_reuse_ok(void) { return 0; }
void rp_buf_cert_open(int diag) { (void)diag; }
int rp_buf_cert_close(void) { return 0; }
int rp_buf_cert_rejects(struct rp_buf_cert_rej *out, int n) { (void)out; (void)n; return 0; }
uint64_t rp_buf_thread_syncs(uint64_t *last_addr) { if (last_addr) *last_addr = 0; return 0; }
int rp_buf_thread_sync_how(void) { return 0; }
void rp_buf_thread_log(uint64_t *ev, uint64_t *rebuild) { *ev = 0; *rebuild = 0; }
void rp_buf_thread_log2(uint64_t *evin, uint64_t *a, uint64_t *b, uint64_t *cur0, uint64_t *cur1) { *evin = *a = *b = *cur0 = *cur1 = 0; }
void rp_buf_thread_log3(uint64_t *prev_ser, uint64_t *gap) { *prev_ser = 0; *gap = 0; }
void rp_buf_thread_log_mark(void) {}
uint64_t rp_buf_thread_ev_ser(void) { return 0; }
// 虚拟池连续物理别名（rp_buf.c）：本夹具不链 rp_buf.c，没有别名
int rp_buf_has_aliases(void) { return 0; }
uint64_t rp_buf_alias_seq(void) { return 0; }   // 别名发布序号（rp_draw_same.inc 核它）：没有别名发布，恒为偶数
