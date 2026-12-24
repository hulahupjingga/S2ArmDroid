// 回放状态：命令流里的状态类命令只改这里，绘制时才生效（对齐 nvn_mtl.m 的 S / R 与 state_op）。
// 跨命令缓冲、跨提交都保留；只在首次回放和会话收尾时重置（nvn_mtl.m:14492、nvn_session.inc:141）。
#pragma once
#include "nvn_obj.h"
#include "nvn2_cmd.h"

#define RP_NTEX 256

struct rp_state {
    uint64_t bser[5];          // 各图形阶段绑定时的程序序号，0 表示未绑定
    uint64_t cser;             // 计算阶段单独绑定
    uint8_t skey[6][8]; uint8_t skey_ok;   // 各 NVN 阶段（0 顶点 … 5 计算）绑定当时的着色器键；位 st = 该阶段的键有效
    // 记录整池数组不能覆盖的高号。使用 restart 前的对齐空位，不挪动帧录里的字段。
    uint8_t tex_pool_overflow, samp_pool_overflow;
    p_prim_restart restart;
    blend_st blend[8]; color_st color; chmask_st chmask; ms_st ms; poly_st poly; ds_st ds;
    va_st attr[NVN_VATTR_MAX]; int nattr; vs_st stream[16]; int nstream;
    NVNbufferRange vbuf[16];
    p_bind_buf ubo[6][16], ssbo[6][16];
    uint64_t tex[6][RP_NTEX], samp[6][128], img[6][32];
    uint8_t samp_bound[6][128]; // 显式绑定过，句柄 0 本身也是合法池项
    uint32_t st_vmask[2], st_wmask[2], st_ref[2];
    p_poly_offset po; float vp[16][4]; float dr[2]; int has_vp; int depth_clamp; uint8_t vp_sw[16][4];
    float blend_color[4];
    p_tf_bind tf[4]; uint64_t tf_off[4]; int tf_on, rast_discard; uint64_t tf_ctl;
    uint64_t tf_gen; uint32_t tf_reset;   // 变换反馈：绑定 / 开停每变一次 +1（后端的捕获不跨状态变化，见 rp_draw.c xfb_draw_begin）；从绑定起点重新写的槽（Begin 全部、重绑的那个）
    int tex_base, samp_base;   // 当前绑定的贴图池 / 采样器池在宿主表里的起点
    int tex_pool_n, samp_pool_n;   // 当前绑定的两个描述符池的容量（0 = 没绑过）
    float alpha_ref;
    int patch_size;
    uint8_t push[2][NVN2_PUSH_SLOTS][NVN2_PUSH_BYTES];
    // 占 push_ver 前原有的 4 字节对齐空位，帧录中其余字段的偏移不变。只在大池用。
    uint16_t tex_effective, samp_effective;
    uint64_t push_ver[2][NVN2_PUSH_SLOTS];
};
// 整池数组另留一格空槽给越界下标，布局还要再加一个表尾 dummy（count 是 uint16_t）。
// max_id 是相对当前池起点的最高登记号，无登记为 -1。小池直接沿用声明容量，连编译键也不变。
enum { RP_TEX_POOL_MAX = 65534, RP_SAMP_POOL_MAX = 4096 };
static inline int rp_pool_overflow(int samp, int max_id) {
    return max_id > (samp ? RP_SAMP_POOL_MAX : RP_TEX_POOL_MAX) - 2;
}
static inline uint16_t rp_pool_bucket(int samp, int max_id) {
    if (samp) return RP_SAMP_POOL_MAX;
    if (max_id <= 8190) return 8192;
    if (max_id <= 16382) return 16384;
    if (max_id <= 32766) return 32768;
    return RP_TEX_POOL_MAX;
}
static inline int rp_tex_pool_len(const struct rp_state *s) {
    return s->tex_pool_n < 0xffff ? s->tex_pool_n : s->tex_effective;
}
static inline int rp_samp_pool_len(const struct rp_state *s) {
    return s->samp_pool_n < 0xffff ? s->samp_pool_n : s->samp_effective;
}
// 取程序前定下本笔绘制 / 派发的长度。返回是否改变，推演只改传入的副本。
int rp_pool_lengths_refresh(struct rp_state *S);

struct rp_target { p_scissor sc; int has_sc; };

extern struct rp_state rp_S;
extern struct rp_target rp_R;
// 脏位：只决定绘制时要不要重新取管线 / 深度模板状态 / 重发某阶段的绑定。值没变不标脏。
extern uint8_t rp_pso_dirty, rp_dss_dirty, rp_args_dirty[6], rp_args_ubo[6];
int rp_ubo_dirty_split_on(void);
// 只影响绑定、不影响选程序的变化（常量缓冲换地址、推送常量）：这一阶段的绑定要重发，但不用重取程序。
//   选程序（nvk_shader.c input_sig）只看常量缓冲槽有没有绑（size 是否为 0），不看地址和推送常量；
//   例外：有程序要从常量缓冲内容里取句柄（rp_ubo_facts_live，nvk_shader.c 学到坐标时置 1）时，换地址照旧立 rp_args_dirty。
extern uint8_t rp_bind_dirty[6], rp_ubo_facts_live;
extern uint64_t rp_tex_sep_gen[6];   // 各阶段分离贴图槽（rp_S.tex[阶段][128..]）的代号：有一格变了就加一；整份状态复位时也加

// 各类状态的版本号（nvk_draw_same）：命令真改了这一类，就给它一个新的全局号；值没变不换号。all：已发给后端的状态要全部重发（rp_dirty_all）。
struct rp_ver { uint64_t tex[6], samp[6], ubo[6], ssbo[6], img[6], vbuf, dyn, all; };
extern struct rp_ver rp_V;

void rp_state_reset(void);                                    // NVN 默认值
int rp_state_op(uint32_t op, const void *a, uint32_t size);   // 状态类命令：1 = 已处理；0 = 不是状态类命令
// 推演（rp_draw.c 首遇管线预读）：同一套状态类命令语义，只落进调用方自己那份 S / R——不立脏位、不换版本号、不记未接、不写录制
//   （延后句柄读进本地，见 rp_state.c bh_fresh）。*chg（可空）按位并上 RP_CHG_*（见 rp_state.c state_apply 头注释）。返回值同 rp_state_op
enum { RP_CHG_PIPE = 1, RP_CHG_DSS = 2 };
int rp_state_apply(struct rp_state *S, struct rp_target *R, uint32_t op, const void *a, uint32_t size, uint8_t *chg);
void rp_dirty_all(void);                                      // 新的后端命令段开头：已发给后端的状态全部重发（逻辑状态不动）
