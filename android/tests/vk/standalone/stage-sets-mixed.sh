#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 S2Arm contributors
# 门禁间接：android/tests/vk/run.sh 默认档按 standalone/*.sh 通配逐个跑。也可在宿主直接运行，驱动由桩替代。
set -euo pipefail
cd "$(dirname "$0")/../../../.."
out=$(mktemp -d "${TMPDIR:-/tmp}/nvk-gpl-mixed.XXXXXXXX")
trap 'rm -rf "$out"' EXIT
cat >"$out/v.vert" <<'GLSL'
#version 450
layout(set=0,binding=5) uniform V { vec4 v; } u;
void main() { gl_Position = u.v; }
GLSL
cat >"$out/f.frag" <<'GLSL'
#version 450
layout(set=0,binding=2) uniform F { vec4 v; } f;
layout(location=0) out vec4 c;
void main() { c = f.v; }
GLSL
cat >"$out/storage.frag" <<'GLSL'
#version 450
layout(set=1,binding=0) readonly buffer B { vec4 v; } b;
layout(location=0) out vec4 c;
void main() { c = b.v; }
GLSL
cat >"$out/multi.frag" <<'GLSL'
#version 450
layout(set=0,binding=0) uniform U { vec4 v; } u;
layout(set=1,binding=0) readonly buffer B { vec4 v; } b;
layout(location=0) out vec4 c;
void main() { c = u.v + b.v; }
GLSL
cat >"$out/pool.frag" <<'GLSL'
#version 450
layout(set=1,binding=0) uniform texture2D t[4];
layout(location=0) out vec4 c;
void main() { c = vec4(1); }
GLSL
cat >"$out/pool.vert" <<'GLSL'
#version 450
#extension GL_EXT_samplerless_texture_functions : require
layout(set=0,binding=0) uniform texture2D t[4];
void main() { gl_Position = texelFetch(t[0], ivec2(0), 0); }
GLSL
cat >"$out/pool.comp" <<'GLSL'
#version 450
#extension GL_EXT_samplerless_texture_functions : require
layout(local_size_x=1) in;
layout(set=2,binding=0) uniform texture2D t[4];
layout(set=0,binding=1) buffer Out { uint words[]; } dst;
void main() { dst.words[gl_GlobalInvocationID.x] = floatBitsToUint(texelFetch(t[0], ivec2(0), 0).x); }
GLSL
cat >"$out/g.geom" <<'GLSL'
#version 450
layout(points) in;
layout(points,max_vertices=1) out;
layout(set=1,binding=0) readonly buffer B { vec4 v; } b;
void main() { gl_Position = b.v; EmitVertex(); EndPrimitive(); }
GLSL
cat >"$out/t.tesc" <<'GLSL'
#version 450
layout(vertices=1) out;
layout(set=1,binding=0) readonly buffer B { vec4 v; } b;
void main() { gl_out[gl_InvocationID].gl_Position = b.v; }
GLSL
cat >"$out/t.tese" <<'GLSL'
#version 450
layout(triangles) in;
layout(set=1,binding=1) readonly buffer B { vec4 v; } b;
void main() { gl_Position = b.v; }
GLSL
sed 's/set=1/set=2/' "$out/pool.frag" >"$out/tex.frag"
sed 's/set=1/set=0/' "$out/pool.frag" >"$out/zero.frag"
sed 's/texture2D/sampler/' "$out/pool.frag" >"$out/samp.frag"
sed 's/set=1/set=0/' "$out/samp.frag" >"$out/zero-samp.frag"
sed 's/set=0,binding=2/set=1,binding=0/' "$out/f.frag" >"$out/alias.frag"
sed 's/set=1,binding=0/set=0,binding=5/' "$out/pool.frag" >"$out/bad.frag"
if ! command -v "${GLSLC:-glslc}" >/dev/null && [[ -z ${GLSLC:-} ]]; then
    . android/tools/ndk_toolchain.sh
    GLSLC=$(s2a_ndk_glslc "$(s2a_ndk_resolve)")
fi
for f in "$out"/*.{vert,frag,geom,tesc,tese,comp}; do
    "${GLSLC:-glslc}" --target-env=vulkan1.1 "$f" -o "$f.spv"
done
# 全在 set 0，唯一跳过原因是组装饰。用真正的组装饰声明 UBO 的 set。
for stage in vert frag; do
    input=v.vert
    if [[ $stage == frag ]]; then input=alias.frag; fi
    spirv-dis "$out/$input.spv" | awk '
    $1 == "OpDecorate" && $3 == "DescriptorSet" {
        print "%dg = OpDecorationGroup"
        print "OpDecorate %dg DescriptorSet 0"
        print "OpGroupDecorate %dg", $2
        next
    }
    { print }
' | spirv-as --target-env vulkan1.1 -o "$out/group.$stage.spv"
done

# 直接编译生产装载路径，记录每次请求的阶段与编号选择（包括命中着色器缓存的重装）。
cat >"$out/loader.c" <<'C'
#include "nvn_backend.h"
extern unsigned calls[5][2];
extern int fail_reload;
static nvn_gpu_rc trace_load(const nvn_gpu_shader_src *src, nvn_gpu_shader *out, nvn_gpu_err *err) {
    calls[src->stage][!!src->no_gpl_stage_sets]++;
    if (fail_reload && src->no_gpl_stage_sets) {
        fail_reload = 0;
        return (nvn_gpu_rc){NVN_GPU_E_OOM};
    }
    return nvn_gpu_shader_load(src, out, err);
}
#define nvn_gpu_shader_load trace_load
#include "nvk_shader.c"
int program_load(nvn_gpu_shader_src src[5], uint32_t stages, nvn_gpu_shader sh[5]) {
    return load_graphics_stages(src, stages, sh, LP_BUILD_LOCAL);
}
C

# 装载和建管线调用也在 assert 里，必须显式 -UNDEBUG 防止外部传入 NDEBUG。
flags=(-std=gnu11 -O1 -UNDEBUG -g -Wall -Wextra -Werror -Wno-unused-parameter -pthread
       -ffunction-sections -fdata-sections -DS2A_ANDROID_VK_BACKEND_NVN_VK=1)
if [[ $(uname) == Darwin ]]; then
    flags+=(-Wl,-dead_strip)
    if pkg-config --exists vulkan; then flags+=("-L$(pkg-config --variable=libdir vulkan)"); fi
else
    flags+=(-Wl,--gc-sections)
fi
if [[ -n ${SAN:-} ]]; then flags+=("-fsanitize=$SAN" -fno-sanitize-recover=all -fno-omit-frame-pointer); fi
for d in android/tests/vkhost graphics/nvn/third_party/vulkan-headers/include graphics/nvn/replay \
         graphics/nvn/gfx/nvn graphics/nvn/gfx/nvn/include graphics/nvn/gfx/tex \
         android/native android/native/nvn android/native/direct android/native/gfx_plat runtime/include; do
    flags+=(-I"$d")
done
for mode in android no_ps; do
    echo "GPL mixed sets $mode"
    if [[ $mode == no_ps ]]; then flags+=(-DTEST_NO_PS); fi
    "${CC:-cc}" "${flags[@]}" android/tests/vk/t_gpl_mixed_sets.c "$out/loader.c" runtime/src/s2a_sha256.c \
        android/native/direct/program_cache.c \
        android/native/nvn/{nvn_vk_format,nvn_vk_driver_cache,nvn_pipe_flight,nvn_vk_pipe_once}.c -lvulkan -lm -o "$out/test"
    (
        cd "$out"
        ./test
        files=(*.spv)
        for f in "${files[@]}"; do spirv-val --target-env vulkan1.1 "$f"; done
        echo "GPL mixed sets: spirv-val Vulkan 1.1 passed for ${#files[@]} inputs and modules"
    )
done
