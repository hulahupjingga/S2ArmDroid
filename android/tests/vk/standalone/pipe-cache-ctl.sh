#!/usr/bin/env bash
# 门禁间接：android/tests/vk/run.sh 默认档按 standalone/*.sh 通配逐个跑，可单跑 --pipe-cache-ctl。
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 S2Arm contributors
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../../.." && pwd)
out="${S2A_PIPE_CACHE_CTL_OUT:-$repo/build/vk-pipe-cache-ctl}"
mkdir -p "$out/shaders"
: "${S2A_LAVAPIPE_ICD:?lavapipe required}"
: "${S2A_VK_LAYER_DIR:?validation required}"
[ -f "$repo/build/c883-ndk/vulkan/vulkan_core.h" ] || { echo 'NDK 29 headers missing' >&2; exit 2; }
glslc=${GLSLC:-glslc}
"$glslc" --target-env=vulkan1.1 "$repo/android/native/nvn/blit_shaders/fullscreen.vert" -o "$out/shaders/tri3.vert.spv"
"$glslc" --target-env=vulkan1.1 "$repo/android/tests/vk/shaders/solid_green.frag" -o "$out/shaders/solid_green.frag.spv"

inc=()
for d in android/tests/vkhost build/c883-ndk graphics/nvn graphics/nvn/replay graphics/nvn/gfx/nvn graphics/nvn/gfx/nvn/include android/native android/native/nvn android/native/direct runtime/include; do
    inc+=(-I "$repo/$d")
done
src=(
    "$repo/android/tests/vk/t_pipe_cache_ctl.c"
    "$repo/graphics/nvn/replay/nvn_unimpl.c"
    "$repo/android/native/nvn/nvn_vk_pipe_demand.c"
    "$repo/android/native/nvn/nvn_pipe_pend.c"
    "$repo/android/native/nvn/backend_vulkan.c"
    "$repo/android/native/nvn/nvn_pipe_flight.c"
    "$repo/android/native/nvn/nvn_vk_pipe_once.c"
    "$repo/android/native/direct/vk_device.c"
    "$repo/android/native/direct/gs_path.c"
    "$repo/android/native/capprobe/capprobe_host.c"
    "$repo/android/native/nvn/nvn_vk_format.c"
    "$repo/graphics/nvn/gfx/nvn/nvn_fmt_expand.c"
    "$repo/android/native/nvn/nvn_vk_bcdec.c"
    "$repo/android/native/nvn/nvn_vk_driver_cache.c"
    "$repo/runtime/src/s2a_sha256.c"
)
cc -D_GNU_SOURCE -D_POSIX_C_SOURCE=200809L -std=c11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
    -ffunction-sections -fdata-sections -DS2A_ANDROID_VK_BACKEND_NVN_VK=1 -DS2A_PIPE_GATE_TEST=1 \
    "${inc[@]}" "${src[@]}" \
    -Wl,--wrap=vkEnumerateDeviceExtensionProperties \
    -Wl,--wrap=vkGetPhysicalDeviceFeatures2 -Wl,--wrap=vkGetPhysicalDeviceProperties \
    -Wl,--wrap=vkCreatePipelineLayout -Wl,--wrap=vkCreateDevice \
    -Wl,--wrap=vkCreateGraphicsPipelines \
    -Wl,--gc-sections -lvulkan -lpthread -lm -o "$out/test"

export VK_ICD_FILENAMES="$S2A_LAVAPIPE_ICD" VK_LAYER_PATH="$S2A_VK_LAYER_DIR" VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
. "$repo/android/tests/vk/profile_env.sh"
export VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
cat > "$out/vk_layer_settings.txt" <<'SETTINGS'
khronos_validation.validate_sync = true
khronos_validation.syncval_shader_accesses_heuristic = true
SETTINGS
export VK_LAYER_SETTINGS_PATH="$out/vk_layer_settings.txt"

for mode in gate-probe gate-close gpl-default gpl-off gpl-ext gpl-dependency gpl-feature gpl-on gpl-layout gpl-device gpl-parallel gpl-library-reject gpl-link-reject gpl-link-device-lost gpl-both-reject gpl-vendor-arm-default gpl-vendor-arm-on gpl-vendor-qualcomm-default on off hqr-off hide-ext hide-feat no-plc serial-busy; do
    cdir="$out/cache-$mode"
    rm -rf "$cdir" && mkdir -p "$cdir"
    log="$out/$mode.log"
    timeout 60 "$out/test" "$out/shaders" "$cdir" "$mode" > "$log" 2>&1 || { cat "$log"; exit 1; }
    if grep -qE 'Validation Error|VUID-|SYNC-HAZARD-' "$log"; then
        cat "$log"
        exit 1
    fi
    grep -E '^pipe-(cache-ctl|gpl) ' "$log"
    # 生效行：每次建设备恰好一行，厂商号 / 驱动版本 / 取值来源如实（期望手写）
    case "$mode" in
        gpl-vendor-arm-default) want='vendor=0x13b5 driver=0x0d801000 source=default want=0 probe=0 enabled=0' ;;
        gpl-vendor-arm-on) want='vendor=0x13b5 driver=0x0d801000 source=property want=1 probe=1 enabled=1' ;;
        gpl-vendor-qualcomm-default) want='vendor=0x5143 driver=0x80336000 source=default want=1 probe=1 enabled=1' ;;
        *) continue ;;
    esac
    if [ "$(grep -c 'vk graphics pipeline library: vendor=' "$log")" != 1 ] ||
       ! grep -qxF "[s2a] vk graphics pipeline library: $want" "$log"; then
        cat "$log"
        echo "【红】${mode} 生效行不符，期望恰好一行：${want}" >&2
        exit 1
    fi
done

# 负对照（撤退验证）：开关关闭却按启用期望验收，必须报红退出非零
cdir="$out/cache-withdraw"
rm -rf "$cdir" && mkdir -p "$cdir"
log="$out/withdraw.log"
echo "【负对照开始】"
set +e
timeout 60 "$out/test" "$out/shaders" "$cdir" withdraw > "$log" 2>&1
rc=$?
set -e
grep '^pipe-cache-ctl \|【红】' "$log" || true
echo "【负对照结束】"
if [ "$rc" -eq 0 ] || grep -qE 'Validation Error|VUID-|SYNC-HAZARD-' "$log"; then
    cat "$log"
    echo "【红】withdraw negative control unexpectedly succeeded or triggered VVL (rc=$rc)" >&2
    exit 1
fi
echo "PASS: pipe-cache-ctl negative withdraw rejected as expected (rc=$rc)"
