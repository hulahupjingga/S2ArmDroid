#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 S2Arm contributors
# 门禁间接：android/tests/vk/run.sh 默认档按 standalone/*.sh 通配逐个跑，单跑用 --gpl-stage-sets。
# CANON_UBO8 E2E Lavapipe + Khronos VVL + SyncVal 验证：
#   1) --gpl-sets-on（nvk_gpl_stage_sets=1，Turnip 缺省）：PRE {0,1} / FS {2,3} + 稠密 UBO binding (0..n-1) + CANON_PRE_DYN/CANON_FS_DYN (N=8) +
#      FS 库前置 CANON_PRE_DYN 句柄+ 256B 哑 UBO 补写 + 3D 形状夹具（VS 2 稀疏 UBO + FS 3 异号异大小 UBO 读 binding 2 哨兵）+
#      PRE > N、FS > N 与每阶段 UBO 上限超限静态回退；同一命令缓冲交替画分组、仅 FS 整池、VS+FS 整池、分组，核像素与 VVL/SyncVal；
#   2) --gpl-sets-off（显式设 0 负对照）：同 FS 搭 VS_A/VS_B 的 gpl_key(GPL_FS) 不等、miss=2；
#   3) --no-gpl（显式 1 但 !use_gpl 零回归）：保持原 set 0 布局与原 push range、0 VVL/SyncVal、像素精准。
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../../.." && pwd)
out="$repo/build/vk-gpl-stage-sets"
rm -rf "$out"
mkdir -p "$out/shaders"
: "${S2A_LAVAPIPE_ICD:?lavapipe required}" "${S2A_VK_LAYER_DIR:?validation required}"

glslc_bin=${GLSLC:-glslc}
cat > "$out/shaders/vs_a.vert" <<'GLSL'
#version 450
layout(set = 0, binding = 0) uniform UShared { vec4 tint; } u_shared;
layout(set = 0, binding = 1) readonly buffer SShared { vec4 bias; } s_shared;
layout(push_constant) uniform PC { vec4 vs_mul; } pc;
layout(location = 0) out vec4 v_col;
void main() {
    vec2 p = vec2((gl_VertexIndex == 1) ? 3.0 : -1.0, (gl_VertexIndex == 2) ? 3.0 : -1.0);
    gl_Position = vec4(p, 0.0, 1.0);
    v_col = u_shared.tint * pc.vs_mul + s_shared.bias;
}
GLSL

cat > "$out/shaders/vs_b.vert" <<'GLSL'
#version 450
layout(set = 0, binding = 0) uniform UShared { vec4 tint; } u_shared;
layout(set = 0, binding = 2) uniform UExtra { vec4 add; } u_extra;
layout(location = 0) out vec4 v_col;
void main() {
    vec2 p = vec2((gl_VertexIndex == 1) ? 3.0 : -1.0, (gl_VertexIndex == 2) ? 3.0 : -1.0);
    gl_Position = vec4(p, 0.0, 1.0);
    v_col = u_shared.tint + u_extra.add;
}
GLSL

cat > "$out/shaders/vs_many_ubo.vert" <<'GLSL'
#version 450
layout(set = 0, binding = 0) uniform U0 { vec4 v; } u0;
layout(set = 0, binding = 1) uniform U1 { vec4 v; } u1;
layout(set = 0, binding = 2) uniform U2 { vec4 v; } u2;
layout(set = 0, binding = 3) uniform U3 { vec4 v; } u3;
layout(set = 0, binding = 4) uniform U4 { vec4 v; } u4;
layout(set = 0, binding = 5) uniform U5 { vec4 v; } u5;
layout(set = 0, binding = 6) uniform U6 { vec4 v; } u6;
layout(set = 0, binding = 7) uniform U7 { vec4 v; } u7;
layout(set = 0, binding = 8) uniform U8 { vec4 v; } u8;
layout(location = 0) out vec4 v_col;
void main() {
    vec2 p = vec2((gl_VertexIndex == 1) ? 3.0 : -1.0, (gl_VertexIndex == 2) ? 3.0 : -1.0);
    gl_Position = vec4(p, 0.0, 1.0);
    v_col = u0.v + u1.v + u2.v + u3.v + u4.v + u5.v + u6.v + u7.v + u8.v;
}
GLSL

cat > "$out/shaders/fs_shared.frag" <<'GLSL'
#version 450
layout(location = 0) in vec4 v_col;
layout(set = 0, binding = 0) uniform UShared { vec4 tint; } u_shared;
layout(set = 0, binding = 1) readonly buffer SShared { vec4 bias; } s_shared;
layout(set = 0, binding = 3) uniform sampler2D tex_s;
layout(push_constant) uniform PC { layout(offset = 16) vec4 fs_add; } pc;
layout(location = 0) out vec4 o;
void main() {
    vec4 t = texture(tex_s, vec2(0.5, 0.5));
    o = vec4(v_col.rgb * 0.25 + u_shared.tint.rgb * 0.25 + s_shared.bias.rgb * 0.25 + t.rgb * 0.25 + pc.fs_add.rgb, 1.0);
}
GLSL

cat > "$out/shaders/vs_3d.vert" <<'GLSL'
#version 450
layout(set = 0, binding = 0) uniform U3dA { vec4 a; } u_a;
layout(set = 0, binding = 4) uniform U3dB { vec4 pad; vec4 b; } u_b;
layout(location = 0) out vec4 v_col;
void main() {
    vec2 p = vec2((gl_VertexIndex == 1) ? 3.0 : -1.0, (gl_VertexIndex == 2) ? 3.0 : -1.0);
    gl_Position = vec4(p, 0.0, 1.0);
    v_col = u_a.a + u_b.b;
}
GLSL

cat > "$out/shaders/fs_3d.frag" <<'GLSL'
#version 450
layout(location = 0) in vec4 v_col;
layout(set = 0, binding = 1) uniform F3d0 { vec4 pad0; vec4 c0; } f0;
layout(set = 0, binding = 5) uniform F3d1 { vec4 p1; vec4 p2; vec4 c1; } f1;
layout(set = 0, binding = 9) uniform F3d2 { vec4 p1; vec4 p2; vec4 p3; vec4 sentinel; } f2;
layout(location = 0) out vec4 o;
void main() {
    o = vec4(v_col.rgb * 0.25 + f0.c0.rgb * 0.25 + f1.c1.rgb * 0.25 + f2.sentinel.rgb * 0.25, 1.0);
}
GLSL

cat > "$out/shaders/fs_many_ubo.frag" <<'GLSL'
#version 450
layout(location = 0) in vec4 v_col;
layout(set = 0, binding = 0) uniform F0 { vec4 v; } f0;
layout(set = 0, binding = 1) uniform F1 { vec4 v; } f1;
layout(set = 0, binding = 2) uniform F2 { vec4 v; } f2;
layout(set = 0, binding = 3) uniform F3 { vec4 v; } f3;
layout(set = 0, binding = 4) uniform F4 { vec4 v; } f4;
layout(set = 0, binding = 5) uniform F5 { vec4 v; } f5;
layout(set = 0, binding = 6) uniform F6 { vec4 v; } f6;
layout(set = 0, binding = 7) uniform F7 { vec4 v; } f7;
layout(set = 0, binding = 8) uniform F8 { vec4 v; } f8;
layout(location = 0) out vec4 o;
void main() {
    vec4 s = f0.v + f1.v + f2.v + f3.v + f4.v + f5.v + f6.v + f7.v + f8.v;
    o = vec4(v_col.rgb * 0.25 + s.rgb * 0.5, 1.0);
}
GLSL

cat > "$out/shaders/vs_pool.vert" <<'GLSL'
#version 450
layout(set = 0, binding = 0) uniform texture2D images[2];
layout(set = 0, binding = 1) uniform sampler samplers[2];
layout(location = 0) out vec4 v_col;
void main() {
    vec2 p = vec2(gl_VertexIndex == 1 ? 3.0 : -1.0, gl_VertexIndex == 2 ? 3.0 : -1.0);
    gl_Position = vec4(p, 0.0, 1.0);
    v_col = textureLod(sampler2D(images[0], samplers[0]), vec2(0.5), 0.0);
}
GLSL

cat > "$out/shaders/fs_pool.frag" <<'GLSL'
#version 450
layout(set = 0, binding = 0) uniform texture2D images[2];
layout(set = 0, binding = 1) uniform sampler samplers[2];
layout(location = 0) in vec4 v_col;
layout(location = 0) out vec4 o;
void main() {
    vec4 t = texture(sampler2D(images[0], samplers[0]), vec2(0.5));
    o = vec4(0.25 * v_col.rgb + 0.75 * t.rgb, 1.0);
}
GLSL

for s in vs_a.vert vs_b.vert vs_many_ubo.vert fs_shared.frag vs_3d.vert fs_3d.frag fs_many_ubo.frag vs_pool.vert fs_pool.frag; do
    "$glslc_bin" --target-env=vulkan1.1 "$out/shaders/$s" -o "$out/shaders/$s.spv"
done

inc=()
if [ -f "$repo/build/c883-ndk/vulkan/vulkan_core.h" ]; then
    inc+=(-I "$repo/build/c883-ndk")
fi
for d in android/tests/vkhost graphics/nvn/third_party/vulkan-headers/include graphics/nvn graphics/nvn/replay \
         graphics/nvn/gfx/nvn graphics/nvn/gfx/nvn/include android/native android/native/nvn android/native/direct runtime/include; do
    inc+=(-I "$repo/$d")
done
src=("$repo/android/tests/vk/t_gpl_stage_sets.c")
for f in android/native/nvn/nvn_pipe_flight.c android/native/nvn/nvn_vk_pipe_once.c \
         android/native/direct/vk_device.c android/native/direct/gs_path.c android/native/capprobe/capprobe_host.c \
         android/native/nvn/nvn_vk_format.c graphics/nvn/gfx/nvn/nvn_fmt_expand.c android/native/nvn/nvn_vk_bcdec.c \
         android/native/nvn/nvn_vk_driver_cache.c runtime/src/s2a_sha256.c graphics/nvn/replay/nvn_unimpl.c \
         graphics/nvn/gfx/nvn/nvn_tex.c graphics/nvn/gfx/tex/nvn_deswizzle.c; do
    src+=("$repo/$f")
done

printf '#include "%s"\n' "$repo/android/native/nvn/backend_vulkan.c" > "$out/backend_wrap.c"
cat >> "$out/backend_wrap.c" <<'C'
uint32_t fixture_pipe_nset(nvn_gpu_pipe p) { return p ? p->nset : 0; }
int fixture_pipe_gpl_stage_sets(nvn_gpu_pipe p) { return p ? (int)p->gpl_stage_sets : 0; }
int fixture_pipe_gpl_canon_push(nvn_gpu_pipe p) { return p ? (int)p->gpl_canon_push : 0; }
uint8_t fixture_pipe_ndyn(nvn_gpu_pipe p, uint32_t set) { return (p && set < 4) ? p->ndyn[set] : 0; }
int fixture_pipe_pool(nvn_gpu_pipe p, unsigned st) {
    const nvn_gpu_layout_ent *e = p->stage_ents[st];
    return p->stage_nent[st] == 2 && e[0].set == 4 && e[1].set == 4 &&
           e[0].binding == (st == NVN_GPU_SH_VS ? 72 : 360) && e[1].binding == (st == NVN_GPU_SH_VS ? 1 : 289);
}
C

cc -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L -std=c11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
    -ffunction-sections -fdata-sections -DS2A_ANDROID_VK_BACKEND_NVN_VK=1 -DS2A_NVK_BACKEND_HOST_TEST=1 \
    "${inc[@]}" "$out/backend_wrap.c" "${src[@]}" -Wl,--gc-sections -lvulkan -lpthread -lm -o "$out/test"

export VK_ICD_FILENAMES="$S2A_LAVAPIPE_ICD" VK_DRIVER_FILES="$S2A_LAVAPIPE_ICD"
export VK_LAYER_PATH="$S2A_VK_LAYER_DIR" VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
. "$repo/android/tests/vk/profile_env.sh"
cat > "$out/vk_layer_settings.txt" <<'SETTINGS'
khronos_validation.validate_sync = true
khronos_validation.syncval_shader_accesses_heuristic = true
SETTINGS
export VK_LAYER_SETTINGS_PATH="$out/vk_layer_settings.txt"

diagnostic='Validation (Error|Warning)|VUID-|SYNC-HAZARD-'
for mode in --gpl-sets-on --gpl-sets-off --no-gpl; do
    log="$out/run${mode}.log"
    extra_env=()
    if [ "$mode" = "--no-gpl" ]; then extra_env=('debug.s2a.nvk_pipe_gpl=0'); fi
    if [ "$mode" = "--gpl-sets-off" ]; then echo '【负对照开始】gpl-stage-sets --gpl-sets-off'; fi
    timeout 120 env "${extra_env[@]}" "$out/test" "$out/shaders" "$mode" > "$log" 2>&1 || { [ "$mode" = "--gpl-sets-off" ] && echo '【负对照结束】'; cat "$log"; exit 1; }
    if grep -qE "$diagnostic" "$log"; then
        [ "$mode" = "--gpl-sets-off" ] && echo '【负对照结束】'
        echo "【红】gpl-stage-sets $mode VVL/SyncVal error:" >&2
        cat "$log" >&2
        exit 1
    fi
    grep -E '^GPL_SETS_|^gpl-stage-sets |nvk gpl stats' "$log" || true
    grep -q "gpl-stage-sets ${mode}: failures=0" "$log"
    if [ "$mode" = "--gpl-sets-on" ]; then grep -q '^GPL_SETS_POOL split -> FS -> VS+FS -> split' "$log"; fi
    if [ "$mode" = "--gpl-sets-off" ]; then echo '【负对照结束】'; fi
    echo "【绿】gpl-stage-sets ${mode}：0 failures，VVL + SyncVal 0 错 0 告警"
done
