// C2/C3：共享 NVN 控制段（控制内存）的 compute 元数据解析。
// 与 graphics/tools/direct/merge_extract.py:cs_facts（以及上游 shader_split.py）同口径：
//   +0x748 三个 uint32 = local size XYZ；+0x754 uint32 = shared 字节数；shared 按 16 向上取整。
//   Switch 2 的 NVN2 控制段（0xd8 / 0xe0 字节）在 +0x58 / +0x64（graphics/nvn/gfx/nvn/nvn_ctl.h nvn_ctl_cs）；S2A_CONTROL_CS_MIN_BYTES 只是 NVN1 的下限。
// 读不到 / 越界返回明确错误；绝不回填 1x1x1 或猜测共享内存。
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define S2A_CONTROL_CS_MIN_BYTES 0x758u
#define S2A_CONTROL_CS_MAX_INVOCATIONS 1024u
#define S2A_CONTROL_CS_MAX_SHARED 0x10000u

struct s2a_cs_facts {
    uint32_t local[3];
    uint32_t shared_bytes;       // 16 字节对齐后的值
};

enum s2a_control_error {
    S2A_CONTROL_OK = 0,
    S2A_CONTROL_ARGUMENT = -1,
    S2A_CONTROL_SHORT = -2,
    S2A_CONTROL_LOCAL_ZERO = -3,
    S2A_CONTROL_LOCAL_LIMIT = -4,
    S2A_CONTROL_SHARED_LIMIT = -5,
};

int s2a_control_parse_cs(const uint8_t *control, size_t bytes, struct s2a_cs_facts *out);

// MeshStage.Info：短键没覆盖的控制事实。源冲突、程序身份和库件校验共用同一份读法。
// 全部字段用 uint32_t，便于逐字节比较和取摘要。TS 不读 MS 的任何字段。
struct s2a_mesh_control {
    uint32_t stage, threads, payload, has_task, max_v, max_p, primitive_offset, primitive_enabled;
};

static inline int s2a_control_parse_mesh(const uint8_t *c, size_t bytes, struct s2a_mesh_control *out) {
    if (!c || !out) return S2A_CONTROL_ARGUMENT;
    if (bytes < 0x5c) return S2A_CONTROL_SHORT;
    if (c[0x56] != 6 && c[0x56] != 7) return S2A_CONTROL_ARGUMENT;
    struct s2a_mesh_control f = {c[0x56], c[0x58] | (uint32_t)c[0x59] << 8,
                                 c[0x5a] | (uint32_t)c[0x5b] << 8, 0, 0, 0, 0, 0};
    if (f.stage == 7) {
        if (bytes < 0x69) return S2A_CONTROL_SHORT;
        f.has_task = !!c[0x5e];
        f.max_v = c[0x60] | (uint32_t)c[0x61] << 8;
        f.max_p = c[0x62] | (uint32_t)c[0x63] << 8;
        f.primitive_offset = c[0x64] | (uint32_t)c[0x65] << 8 | (uint32_t)c[0x66] << 16 | (uint32_t)c[0x67] << 24;
        f.primitive_enabled = c[0x68] >> 7;
    }
    *out = f;
    return S2A_CONTROL_OK;
}

#ifdef __cplusplus
}
#endif
