#!/usr/bin/env bash
# 组装设备端出包环境包（build/android-builder/payload.pkg + payload-stamp + manifest.json），随每一版作为发版附件发；
# 安卓 App 首次出包时下载、按 payload-stamp 的 sha256 校验后解包。原作者 zFitness（S2Arm-Builder）。
#
#   bash android/builder/build_payload.sh
#
# Inputs (env overrides):
#   S2A_BUILDER_CACHE  输入缓存（nixport 的 rootfs 压缩包 + .NET SDK 压缩包）
#   S2ARM_REF          载荷里的 S2Arm 源码取哪个提交（缺省 HEAD = 本仓当前提交）
#   S2A_ENGINE   通用 App 的直连编译器身份目录（engine_template.py 产出的 identity.json；只取它）
#   S2A_FONTS    the shared fonts dir (*.bfttf)
#   PAYLOAD_BIN  prebuilt guest binaries: s2a-rewrite, nx_unpack/ (publish dir), zstd, xxd
#   S2A_PREBUILT_PREPARE  Tzdata/ + romfs/（android/builder/prebuilt_tools.sh 的产物，缺省 /tmp/s2a-prebuilt）
#
# The payload layout (unpacked into the app's files dir by Env.rebuild):
#   rootfs/                 the nixport payload (patched glibc, Python 3.13, coreutils; 桌面/GPU/编解码/FEX 已裁)
#   rootfs/usr/lib/s2a/     libs2a_execld.so（execve 垫片，prebuilt_vklib.sh ⑤b；sha256 记进 manifest.json）
#   tool/toolchain/dotnet/  the .NET runtime (nx_unpack runs on it; SDK 只留版本闸占位 sdk/<version>/dotnet.dll)
#   tool/pylibs/            the pinned Python packages (capstone, lz4, numpy, Pillow, zstandard)
#   tool/s2a/               the S2Arm source tree (pack/, runtime/, android/tools, ...; no compat/tree)
#   tool/s2a/Binaries/Android/engine/    identity.json（通用 App 的直连编译器身份）+ engine.json
#   tool/s2a/Binaries/Prepare/rewriter/  the C rewriter (linux-arm64, prebuilt) + the .source sidecar
#   tool/s2a/Binaries/Prepare/dsh_vklib/ the Vulkan lib tool (framework-dependent AppHost + dll) +
#                                        libdsx.so (glibc) + .src_digest/.vkfpv (on-device-offline-shaders P1)
#   tool/s2a/Binaries/Prepare/host/      the extraction tool host (glibc linux-arm64, prebuilt;
#                                        android/builder/prebuilt_host.sh) + .src_digest
#   tool/nx_unpack/         nx_unpack publish dir (linux-arm64, framework-dependent)
#   tool/bin/               zstd, xxd (the rootfs has neither; both run on the rootfs's libraries)
#   tool/tools/             patch_interp.py, fix_globalization.py, guest_fix.py, two_piece.py, fd_exec.py（手机出包从 App 收原件描述符）
#   s2a-fonts/              the shared fonts (*.bfttf)
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
ROOT=$PWD

# 出包环境的输入缓存：nixport 的 rootfs（payload-arm64.tar.gz）+ .NET SDK 压缩包
BUILDER_CACHE=${S2A_BUILDER_CACHE:-${HOME}/.s2arm/android/builder-cache}
# rootfs（NixPort/nixport-rootfs 的 payload-arm64，Debian 13 trixie + 安卓用 glibc 补丁）与 .NET SDK 压缩包：
#   出处 / 哈希 / 许可都在 android/builder/inputs.lock，fetch_inputs.sh 按它下载并核对，不用缓存里别的版本。
bash "$ROOT/android/builder/fetch_inputs.sh" nixport-payload-arm64 dotnet-sdk-10.0.403-linux-arm64
S2ARM_REPO=$ROOT
# 载荷里的 S2Arm 源码 = 本仓当前提交（S2ARM_REF 缺省 HEAD）：环境包跟每一版一起出，出包脚本与 App 同一版本，
#   不再另钉版本、不再给副本打补丁。工作区有未提交改动不影响（只读提交里的东西）。
S2ARM_REF=${S2ARM_REF:-HEAD}
# 可复现：同一提交、同一组输入出的 payload.pkg 逐字节相同（末尾打包见「payload.pkg」一节）。
#   不在工作树里留 .pyc（宿主 Python 版本与设备的 3.13 不一定相同，留了也用不上，还让产物随宿主变）。
export PYTHONDONTWRITEBYTECODE=1
S2A_ENGINE=${S2A_ENGINE:-/tmp/s2a-engine}
S2A_FONTS=${S2A_FONTS:-/tmp/s2a-fonts}
PAYLOAD_BIN=${PAYLOAD_BIN:-/tmp/s2a-payload-bin}
# on-device-offline-shaders P1 的预编内置件目录（android/builder/prebuilt_vklib.sh 的产物）
PREBUILT_VKLIB=${S2A_PREBUILT_VKLIB:-/tmp/s2a-vklib-prebuilt/dsh_vklib}
# /dev/shm 重定向 shim（同脚本第 ⑤ 节）：安卓 /dev/shm root:root 0000，glibc POSIX 具名信号量与
# Python multiprocessing 共享内存堆都要它——抽取阶段 shader_split / nxsh_extract 开工即死，
# 直连库永远「离线 0 支」。只罩抽取段 Python 进程树（stage_extract.sh 补丁是唯一挂载点；
# NativeAOT/dotnet 进程预载会段错误，不要扩到其它阶段）。LD_PRELOAD 载入后按 S2A_SHM_DIR
# 改写 /dev/shm 路径；未设时全部转发真 glibc 函数，零干预。
PREBUILT_SHM=${S2A_PREBUILT_SHM:-/tmp/s2a-vklib-prebuilt/shmredirect}
# execve 垫片（prebuilt_vklib.sh ⑤b）：安卓不许 execve 数据目录里的文件，guest 起子进程全靠它改写成「跳板 + ld.so + 目标」。
#   放 rootfs/usr/lib/s2a/libs2a_execld.so（App 的 PackEnv 按这个路径找），sha256 记进 manifest.json。
PREBUILT_EXECLD=${S2A_PREBUILT_EXECLD:-/tmp/s2a-vklib-prebuilt/execld}
# 出包抽取段的工具宿主预编件（android/builder/prebuilt_host.sh 的产物）：Oodle 款的抽取要宿主
# 工具模式（DM_OODLE_SERVE，runtime/src/oodle_tool.c），而 guest rootfs 没有编译器，
# `make host` 在手机上必炸（make: command not found）。预编件就位后 host_build.sh（载荷副本
# 补丁）跳过 make；LZ5 / GLSLC 款（S2A_CS=1）载荷编不出也起不了，由补丁退 3、抽取段按
# 直连缺口打黄（运行时现编兜底）。
PREBUILT_HOST=${S2A_PREBUILT_HOST:-/tmp/s2a-vklib-prebuilt/host}
# 时区数据与 romfs 索引器的预编件（android/builder/prebuilt_tools.sh 的产物：Tzdata/、romfs/）
PREBUILT_PREPARE=${S2A_PREBUILT_PREPARE:-/tmp/s2a-prebuilt}
# 产物：环境包 payload.pkg + payload-stamp（sha256）+ manifest.json，作为发版附件；不进 APK
ASSETS=${S2A_BUILDER_OUT:-$ROOT/build/android-builder}

# 出包硬门只要 capstone/lz4/numpy/PIL（oneclick.sh:128）+ zstandard（.nup 源）；
# fonttools/skia-pathops 只是 host 侧生成开源字体的依赖（pack/fonts/make_open_fonts.py），
# 载荷已带预编 s2a-fonts/*.bfttf（--fonts 显式给出时 sysdata.sh 完全跳过现做），不进载荷。
PY_DEPS="capstone==5.0.7 lz4==4.4.5 numpy==2.4.2 Pillow==12.3.0 zstandard==0.25.0"

for f in "$BUILDER_CACHE/payload-arm64.tar.gz" "$BUILDER_CACHE/dotnet-sdk-10.0.403-linux-arm64.tar.gz" \
         "$S2A_ENGINE/identity.json" \
         "$PAYLOAD_BIN/s2a-rewrite" "$PAYLOAD_BIN/nx_unpack/nx_unpack" "$PAYLOAD_BIN/zstd" "$PAYLOAD_BIN/xxd" "$PAYLOAD_BIN/xz" \
         "$PREBUILT_VKLIB/dsh_vklib" "$PREBUILT_VKLIB/dsh_vklib.dll" \
         "$PREBUILT_VKLIB/dsh_vklib.runtimeconfig.json" "$PREBUILT_VKLIB/dsh_vklib.deps.json" \
         "$PREBUILT_VKLIB/.src_digest" "$PREBUILT_VKLIB/.vkfpv" "$PREBUILT_VKLIB/libdsx.so" \
         "$PREBUILT_SHM/libshmredirect.so" "$PREBUILT_SHM/.src_digest" \
         "$PREBUILT_EXECLD/libs2a_execld.so" "$PREBUILT_EXECLD/.src_digest" \
         "$PREBUILT_HOST/s2arm-host" "$PREBUILT_HOST/.src_digest" \
         "$PREBUILT_PREPARE/Tzdata/output/binaryList.txt" "$PREBUILT_PREPARE/romfs/romfs_index"; do
    [[ -e $f ]] || { echo "missing input: $f" >&2; exit 1; }
done

work=$(mktemp -d "${TMPDIR:-/tmp}/s2a-payload-build.XXXXXX") && [[ -d $work ]] || { echo "建不了临时目录（TMPDIR=${TMPDIR:-/tmp}）" >&2; exit 1; }
work=$(cd "$work" && pwd -P)   # 走真名：/tmp、/var/folders 都是符号链接，dotnet 指纹任务按 StartsWith(root) 收文件
SIM=
trap 'rm -rf "$work" ${SIM:+"$SIM"}' EXIT
mkdir -p "$work/rootfs" "$work/tool/toolchain/dotnet" "$work/tool/pylibs" "$work/tool/s2a" \
         "$work/tool/bin" "$work/tool/tools" "$work/s2a-fonts"

# 指定 ref 的只读工作副本：shared clone 不复制对象、checkout 只写 clone 自己（S2Arm 仓零写操作）。
# 所有 git 读（archive / show / ls-tree / rev-parse）都走它，吃工作区 checkout 状态的口子一起堵上。
REFREPO=$work/s2a-ref
git clone --shared -q "$S2ARM_REPO" "$REFREPO"
git -C "$REFREPO" checkout -q --detach "$S2ARM_REF" \
    || { echo "S2ARM_REF 取不到: ${S2ARM_REF}（$S2ARM_REPO 里没有这个 ref）" >&2; exit 1; }
echo ">> S2Arm 源 ref: ${S2ARM_REF}（钉版，见 S2ARM_REF 注释）"

echo ">> rootfs"
tar xzf "$BUILDER_CACHE/payload-arm64.tar.gz" -C "$work" rootfs-arm64.tar
tar xf "$work/rootfs-arm64.tar" -C "$work/rootfs"
rm "$work/rootfs-arm64.tar"

# rootfs 裁剪（体积 quick win A3）：guest 只是出包管线（bash/python/perl/coreutils/dotnet 宿主），
# 桌面 GPU、多媒体编解码、GUI/X11、FEX 仿真全套与静态开发件用不到，一律不进载荷。
# 清单全部精确路径/文件名，rm -rf 幂等可重复执行；名单以 nixport rootfs 实点为准，
# 保留面在块尾 assert（glibc/python/perl 主体、gconv、核心 so）。
R=$work/rootfs
du -sm "$R" | awk '{print "   裁前 rootfs: "$1" MB"}'
# 桌面 GPU 栈：mesa 驱动（gallium/freedreno/lvp/dri/gbm）、LLVM、z3、vulkan loader 与 ICD、
# glvnd（EGL/GLX/GL/GLES dispatch）、drm、va/vdpau、wayland——游戏画面的 Vulkan 在宿主安卓侧，guest 不画图
rm -rf "$R/usr/lib/aarch64-linux-gnu/libLLVM.so.19.1" \
       "$R/usr/lib/aarch64-linux-gnu/libLLVM-19.so" \
       "$R/usr/lib/aarch64-linux-gnu/libgallium-25.0.7-2+deb13u1.so" \
       "$R/usr/lib/aarch64-linux-gnu/libz3.so.4" \
       "$R/usr/lib/aarch64-linux-gnu/libvulkan_freedreno.so" \
       "$R/usr/lib/aarch64-linux-gnu/libvulkan_lvp.so" \
       "$R/usr/lib/aarch64-linux-gnu/libvulkan.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libvulkan.so.1.4.309" \
       "$R/usr/lib/aarch64-linux-gnu/libEGL.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libEGL.so.1.1.0" \
       "$R/usr/lib/aarch64-linux-gnu/libEGL_mesa.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libEGL_mesa.so.0.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libGL.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libGL.so.1.7.0" \
       "$R/usr/lib/aarch64-linux-gnu/libGLdispatch.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libGLdispatch.so.0.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libGLX.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libGLX.so.0.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libGLX_indirect.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libGLX_mesa.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libGLX_mesa.so.0.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libgbm.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libgbm.so.1.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/gbm" \
       "$R/usr/lib/aarch64-linux-gnu/dri" \
       "$R/usr/lib/aarch64-linux-gnu/libdrm.so.2" \
       "$R/usr/lib/aarch64-linux-gnu/libdrm.so.2.124.0" \
       "$R/usr/lib/aarch64-linux-gnu/libdrm_amdgpu.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libdrm_amdgpu.so.1.124.0" \
       "$R/usr/lib/aarch64-linux-gnu/libva.so.2" \
       "$R/usr/lib/aarch64-linux-gnu/libva.so.2.2200.0" \
       "$R/usr/lib/aarch64-linux-gnu/libva-drm.so.2" \
       "$R/usr/lib/aarch64-linux-gnu/libva-drm.so.2.2200.0" \
       "$R/usr/lib/aarch64-linux-gnu/libva-x11.so.2" \
       "$R/usr/lib/aarch64-linux-gnu/libva-x11.so.2.2200.0" \
       "$R/usr/lib/aarch64-linux-gnu/libvdpau.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libvdpau.so.1.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/vdpau" \
       "$R/usr/lib/aarch64-linux-gnu/libwayland-client.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libwayland-client.so.0.23.1" \
       "$R/usr/lib/aarch64-linux-gnu/libwayland-cursor.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libwayland-cursor.so.0.23.1" \
       "$R/usr/lib/aarch64-linux-gnu/libwayland-egl.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libwayland-egl.so.1.23.1" \
       "$R/usr/lib/aarch64-linux-gnu/libwayland-server.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libwayland-server.so.0.23.1" \
       "$R/usr/share/vulkan" \
       "$R/usr/share/glvnd" \
       "$R/usr/share/libdrm" \
       "$R/usr/share/drirc.d" \
       "$R/usr/share/bug/libegl-mesa0" \
       "$R/usr/share/bug/libegl1" \
       "$R/usr/share/bug/libgbm1" \
       "$R/usr/share/bug/libgl1" \
       "$R/usr/share/bug/libgl1-mesa-dri" \
       "$R/usr/share/bug/libglvnd0" \
       "$R/usr/share/bug/libglx-mesa0" \
       "$R/usr/share/bug/libglx0" \
       "$R/usr/share/bug/libvdpau1" \
       "$R/usr/share/bug/mesa-libgallium" \
       "$R/usr/share/bug/mesa-vulkan-drivers" \
       "$R/usr/share/bug/pulseaudio" \
       "$R/usr/bin/vulkaninfo"
# 多媒体编解码与音频栈：av 编解码、x264/x265、aom/SvtAv1/dav1d/rav1e、opus、jxl、vpx、codec2、
# rsvg、gstreamer、SDL/openal/asound、FLAC/ogg/vorbis/theora/mp3lame/twolame/sndfile/samplerate、
# pulseaudio/spa（出包管线不碰音视频）
rm -rf "$R/usr/lib/aarch64-linux-gnu/libavcodec.so.61" \
       "$R/usr/lib/aarch64-linux-gnu/libavcodec.so.61.19.101" \
       "$R/usr/lib/aarch64-linux-gnu/libavutil.so.59" \
       "$R/usr/lib/aarch64-linux-gnu/libavutil.so.59.39.100" \
       "$R/usr/lib/aarch64-linux-gnu/libx264.so.164" \
       "$R/usr/lib/aarch64-linux-gnu/libx265.so.215" \
       "$R/usr/lib/aarch64-linux-gnu/libaom.so.3" \
       "$R/usr/lib/aarch64-linux-gnu/libaom.so.3.12.1" \
       "$R/usr/lib/aarch64-linux-gnu/libSvtAv1Enc.so.2" \
       "$R/usr/lib/aarch64-linux-gnu/libSvtAv1Enc.so.2.3.0" \
       "$R/usr/lib/aarch64-linux-gnu/libdav1d.so.7" \
       "$R/usr/lib/aarch64-linux-gnu/libdav1d.so.7.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/librav1e.so.0.7" \
       "$R/usr/lib/aarch64-linux-gnu/librav1e.so.0.7.2" \
       "$R/usr/lib/aarch64-linux-gnu/libopus.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libopus.so.0.10.1" \
       "$R/usr/lib/aarch64-linux-gnu/libjxl.so.0.11" \
       "$R/usr/lib/aarch64-linux-gnu/libjxl.so.0.11.2" \
       "$R/usr/lib/aarch64-linux-gnu/libjxl_cms.so.0.11" \
       "$R/usr/lib/aarch64-linux-gnu/libjxl_cms.so.0.11.2" \
       "$R/usr/lib/aarch64-linux-gnu/libjxl_threads.so.0.11" \
       "$R/usr/lib/aarch64-linux-gnu/libjxl_threads.so.0.11.2" \
       "$R/usr/lib/aarch64-linux-gnu/libhwy.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libhwy.so.1.2.0" \
       "$R/usr/lib/aarch64-linux-gnu/libhwy_contrib.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libhwy_contrib.so.1.2.0" \
       "$R/usr/lib/aarch64-linux-gnu/libhwy_test.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libhwy_test.so.1.2.0" \
       "$R/usr/lib/aarch64-linux-gnu/libvpx.so.9" \
       "$R/usr/lib/aarch64-linux-gnu/libvpx.so.9.1" \
       "$R/usr/lib/aarch64-linux-gnu/libvpx.so.9.1.0" \
       "$R/usr/lib/aarch64-linux-gnu/libcodec2.so.1.2" \
       "$R/usr/lib/aarch64-linux-gnu/librsvg-2.so.2" \
       "$R/usr/lib/aarch64-linux-gnu/librsvg-2.so.2.60.0" \
       "$R/usr/lib/aarch64-linux-gnu/libFLAC.so.14" \
       "$R/usr/lib/aarch64-linux-gnu/libFLAC.so.14.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libogg.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libogg.so.0.8.5" \
       "$R/usr/lib/aarch64-linux-gnu/libvorbis.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libvorbis.so.0.4.9" \
       "$R/usr/lib/aarch64-linux-gnu/libvorbisenc.so.2" \
       "$R/usr/lib/aarch64-linux-gnu/libvorbisenc.so.2.0.12" \
       "$R/usr/lib/aarch64-linux-gnu/libtheoradec.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libtheoradec.so.1.1.5" \
       "$R/usr/lib/aarch64-linux-gnu/libtheoraenc.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libtheoraenc.so.1.2.0" \
       "$R/usr/lib/aarch64-linux-gnu/libmp3lame.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libmp3lame.so.0.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libtwolame.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libtwolame.so.0.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libsndfile.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libsndfile.so.1.0.37" \
       "$R/usr/lib/aarch64-linux-gnu/libsamplerate.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libsamplerate.so.0.2.2" \
       "$R/usr/lib/aarch64-linux-gnu/libwebrtc-audio-processing-1.so.3" \
       "$R/usr/lib/aarch64-linux-gnu/libabsl_raw_logging_internal.so.20240722" \
       "$R/usr/lib/aarch64-linux-gnu/libabsl_raw_logging_internal.so.20240722.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libgstreamer-1.0.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libgstreamer-1.0.so.0.2602.0" \
       "$R/usr/lib/aarch64-linux-gnu/gstreamer-1.0" \
       "$R/usr/lib/aarch64-linux-gnu/gstreamer1.0" \
       "$R/usr/lib/aarch64-linux-gnu/libSDL2-2.0.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libSDL2-2.0.so.0.3200.4" \
       "$R/usr/lib/aarch64-linux-gnu/libopenal.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libopenal.so.1.24.2" \
       "$R/usr/lib/aarch64-linux-gnu/libasound.so.2" \
       "$R/usr/lib/aarch64-linux-gnu/libasound.so.2.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libpulse.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libpulse.so.0.24.3" \
       "$R/usr/lib/aarch64-linux-gnu/libpulse-simple.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libpulse-simple.so.0.1.1" \
       "$R/usr/lib/aarch64-linux-gnu/pulseaudio" \
       "$R/usr/lib/aarch64-linux-gnu/spa-0.2" \
       "$R/usr/lib/pulse-17.0+dfsg1" \
       "$R/usr/share/pulseaudio" \
       "$R/usr/share/alsa" \
       "$R/usr/share/openal" \
       "$R/usr/share/gst-plugins-base" \
       "$R/usr/share/libmysofa" \
       "$R/usr/bin/pulseaudio" \
       "$R/usr/bin/pacat" \
       "$R/usr/bin/pacmd" \
       "$R/usr/bin/pactl" \
       "$R/usr/bin/pasuspender" \
       "$R/usr/bin/pax11publish" \
       "$R/usr/bin/start-pulseaudio-x11"
# GUI/桌面：gtk2 全家（glib/gio/gobject/cairo/pango/harfbuzz/atk/pixbuf）、Adwaita 图标、
# X11/薄 X（libX*/libxcb/X 工具/Xvfb/xkb）、tcltk（含 BLT）、mime/shared-mime-info
rm -rf "$R/usr/lib/aarch64-linux-gnu/libgtk-x11-2.0.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libgtk-x11-2.0.so.0.2400.33" \
       "$R/usr/lib/aarch64-linux-gnu/libgdk-x11-2.0.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libgdk-x11-2.0.so.0.2400.33" \
       "$R/usr/lib/aarch64-linux-gnu/libgtk2.0-0" \
       "$R/usr/lib/aarch64-linux-gnu/libgtk2.0-0t64" \
       "$R/usr/lib/aarch64-linux-gnu/gtk-2.0" \
       "$R/usr/lib/aarch64-linux-gnu/libgdk_pixbuf-2.0.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libgdk_pixbuf-2.0.so.0.4200.12" \
       "$R/usr/lib/aarch64-linux-gnu/gdk-pixbuf-2.0" \
       "$R/usr/lib/aarch64-linux-gnu/libatk-1.0.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libatk-1.0.so.0.25611.1" \
       "$R/usr/lib/aarch64-linux-gnu/libatk-bridge-2.0.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libatk-bridge-2.0.so.0.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libcairo.so.2" \
       "$R/usr/lib/aarch64-linux-gnu/libcairo.so.2.11804.4" \
       "$R/usr/lib/aarch64-linux-gnu/libcairo-gobject.so.2" \
       "$R/usr/lib/aarch64-linux-gnu/libcairo-gobject.so.2.11804.4" \
       "$R/usr/lib/aarch64-linux-gnu/libpango-1.0.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libpango-1.0.so.0.5600.3" \
       "$R/usr/lib/aarch64-linux-gnu/libpangocairo-1.0.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libpangocairo-1.0.so.0.5600.3" \
       "$R/usr/lib/aarch64-linux-gnu/libpangoft2-1.0.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libpangoft2-1.0.so.0.5600.3" \
       "$R/usr/lib/aarch64-linux-gnu/libharfbuzz.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libharfbuzz.so.0.61020.0" \
       "$R/usr/lib/aarch64-linux-gnu/libgio-2.0.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libgio-2.0.so.0.8400.4" \
       "$R/usr/lib/aarch64-linux-gnu/libglib-2.0.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libglib-2.0.so.0.8400.4" \
       "$R/usr/lib/aarch64-linux-gnu/libgobject-2.0.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libgobject-2.0.so.0.8400.4" \
       "$R/usr/lib/aarch64-linux-gnu/gio" \
       "$R/usr/lib/aarch64-linux-gnu/glib-2.0" \
       "$R/usr/lib/aarch64-linux-gnu/libdatrie.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libdatrie.so.1.4.0" \
       "$R/usr/lib/aarch64-linux-gnu/libthai.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libthai.so.0.3.1" \
       "$R/usr/lib/aarch64-linux-gnu/libfribidi.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libfribidi.so.0.4.0" \
       "$R/usr/share/icons/Adwaita" \
       "$R/usr/share/glib-2.0" \
       "$R/usr/share/libthai" \
       "$R/usr/share/applications" \
       "$R/usr/bin/gtk-update-icon-cache" \
       "$R/usr/bin/gtk4-update-icon-cache"
rm -rf "$R/usr/lib/aarch64-linux-gnu/libX11.so.6" \
       "$R/usr/lib/aarch64-linux-gnu/libX11.so.6.4.0" \
       "$R/usr/lib/aarch64-linux-gnu/libX11-xcb.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libX11-xcb.so.1.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libXau.so.6" \
       "$R/usr/lib/aarch64-linux-gnu/libXau.so.6.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libXaw.so.7" \
       "$R/usr/lib/aarch64-linux-gnu/libXaw7.so.7" \
       "$R/usr/lib/aarch64-linux-gnu/libXaw7.so.7.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libxcb.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libxcb.so.1.1.0" \
       "$R/usr/lib/aarch64-linux-gnu/libxcb-dri3.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libxcb-dri3.so.0.1.0" \
       "$R/usr/lib/aarch64-linux-gnu/libxcb-glx.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libxcb-glx.so.0.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libxcb-present.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libxcb-present.so.0.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libxcb-randr.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libxcb-randr.so.0.1.0" \
       "$R/usr/lib/aarch64-linux-gnu/libxcb-render.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libxcb-render.so.0.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libxcb-shape.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libxcb-shape.so.0.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libxcb-shm.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libxcb-shm.so.0.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libxcb-sync.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libxcb-sync.so.1.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libxcb-xfixes.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libxcb-xfixes.so.0.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libxcb-xkb.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libxcb-xkb.so.1.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libXcomposite.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libXcomposite.so.1.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libXcursor.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libXcursor.so.1.0.2" \
       "$R/usr/lib/aarch64-linux-gnu/libXdamage.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libXdamage.so.1.1.0" \
       "$R/usr/lib/aarch64-linux-gnu/libXdmcp.so.6" \
       "$R/usr/lib/aarch64-linux-gnu/libXdmcp.so.6.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libXext.so.6" \
       "$R/usr/lib/aarch64-linux-gnu/libXext.so.6.4.0" \
       "$R/usr/lib/aarch64-linux-gnu/libXfixes.so.3" \
       "$R/usr/lib/aarch64-linux-gnu/libXfixes.so.3.1.0" \
       "$R/usr/lib/aarch64-linux-gnu/libXfont2.so.2" \
       "$R/usr/lib/aarch64-linux-gnu/libXfont2.so.2.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libXft.so.2" \
       "$R/usr/lib/aarch64-linux-gnu/libXft.so.2.3.6" \
       "$R/usr/lib/aarch64-linux-gnu/libXi.so.6" \
       "$R/usr/lib/aarch64-linux-gnu/libXi.so.6.1.0" \
       "$R/usr/lib/aarch64-linux-gnu/libXinerama.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libXinerama.so.1.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libXmu.so.6" \
       "$R/usr/lib/aarch64-linux-gnu/libXmu.so.6.2.0" \
       "$R/usr/lib/aarch64-linux-gnu/libXmuu.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libXmuu.so.1.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libXpm.so.4" \
       "$R/usr/lib/aarch64-linux-gnu/libXpm.so.4.11.0" \
       "$R/usr/lib/aarch64-linux-gnu/libXrandr.so.2" \
       "$R/usr/lib/aarch64-linux-gnu/libXrandr.so.2.2.0" \
       "$R/usr/lib/aarch64-linux-gnu/libXrender.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libXrender.so.1.3.0" \
       "$R/usr/lib/aarch64-linux-gnu/libXss.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libXss.so.1.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libXt.so.6" \
       "$R/usr/lib/aarch64-linux-gnu/libXt.so.6.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libXtst.so.6" \
       "$R/usr/lib/aarch64-linux-gnu/libXtst.so.6.1.0" \
       "$R/usr/lib/aarch64-linux-gnu/libXv.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libXv.so.1.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libXxf86dga.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libXxf86dga.so.1.0.0" \
       "$R/usr/lib/aarch64-linux-gnu/libXxf86vm.so.1" \
       "$R/usr/lib/aarch64-linux-gnu/libXxf86vm.so.1.0.0" \
       "$R/usr/share/X11" \
       "$R/usr/lib/X11" \
       "$R/usr/lib/xorg" \
       "$R/usr/bin/Xvfb" \
       "$R/usr/bin/xvfb-run" \
       "$R/usr/bin/setxkbmap" \
       "$R/usr/bin/xdpyinfo" \
       "$R/usr/bin/xdriinfo" \
       "$R/usr/bin/xev" \
       "$R/usr/bin/xfd" \
       "$R/usr/bin/xfontsel" \
       "$R/usr/bin/xkbbell" \
       "$R/usr/bin/xkbcomp" \
       "$R/usr/bin/xkbevd" \
       "$R/usr/bin/xkbprint" \
       "$R/usr/bin/xkbvleds" \
       "$R/usr/bin/xkbwatch" \
       "$R/usr/bin/xkill" \
       "$R/usr/bin/xlsatoms" \
       "$R/usr/bin/xlsclients" \
       "$R/usr/bin/xlsfonts" \
       "$R/usr/bin/xmessage" \
       "$R/usr/bin/xprop" \
       "$R/usr/bin/xtrace" \
       "$R/usr/bin/xvinfo" \
       "$R/usr/bin/xwininfo" \
       "$R/usr/bin/appres" \
       "$R/usr/bin/editres" \
       "$R/usr/bin/listres" \
       "$R/usr/bin/viewres"
rm -rf "$R/usr/lib/aarch64-linux-gnu/libtcl8.6.so" \
       "$R/usr/lib/aarch64-linux-gnu/libtcl8.6.so.0" \
       "$R/usr/lib/aarch64-linux-gnu/libtk8.6.so" \
       "$R/usr/lib/aarch64-linux-gnu/libtk8.6.so.0" \
       "$R/usr/lib/tcltk" \
       "$R/usr/share/tcltk" \
       "$R/usr/lib/libBLT.2.5.so.8.6" \
       "$R/usr/lib/libBLTlite.2.5.so.8.6" \
       "$R/usr/lib/blt2.5" \
       "$R/usr/bin/tclsh8.6" \
       "$R/usr/bin/wish8.6" \
       "$R/usr/lib/python3.13/lib-dynload/_tkinter.cpython-313-aarch64-linux-gnu.so" \
       "$R/usr/share/mime" \
       "$R/usr/lib/mime" \
       "$R/usr/bin/update-mime-database"
# FEX 仿真全套（rootfs 自带的 x86 模拟器；本 app 的 guest 是原生 arm64，用不到）
rm -rf "$R/usr/bin/FEX" \
       "$R/usr/bin/FEXBash" \
       "$R/usr/bin/FEXGetConfig" \
       "$R/usr/bin/FEXOfflineCompiler" \
       "$R/usr/bin/FEXpidof" \
       "$R/usr/bin/FEXRootFSFetcher" \
       "$R/usr/bin/FEXServer" \
       "$R/usr/bin/fxwmfit" \
       "$R/usr/lib/libFEXCore.so" \
       "$R/usr/lib/fex-emu" \
       "$R/usr/lib/fexdroid" \
       "$R/usr/share/fex-emu" \
       "$R/usr/lib/binfmt.d/FEX-x86_64.conf" \
       "$R/usr/lib/binfmt.d/FEX-x86.conf" \
       "$R/usr/share/man/man1/FEX.1.gz"
# 静态库与头文件（guest 不做开发/链接）；dpkg 安装档案；python 冗余（__pycache__/test/pydoc_data）；
# locale/i18n 大目录（glibc 运行时 locale 在 usr/lib/locale，保留）
rm -rf "$R/usr/lib/aarch64-linux-gnu/libanl.a" \
       "$R/usr/lib/aarch64-linux-gnu/libBrokenLocale.a" \
       "$R/usr/lib/aarch64-linux-gnu/libc_nonshared.a" \
       "$R/usr/lib/aarch64-linux-gnu/libc.a" \
       "$R/usr/lib/aarch64-linux-gnu/libdl.a" \
       "$R/usr/lib/aarch64-linux-gnu/libg.a" \
       "$R/usr/lib/aarch64-linux-gnu/libm-2.41.a" \
       "$R/usr/lib/aarch64-linux-gnu/libm.a" \
       "$R/usr/lib/aarch64-linux-gnu/libmcheck.a" \
       "$R/usr/lib/aarch64-linux-gnu/libmvec.a" \
       "$R/usr/lib/aarch64-linux-gnu/libpthread.a" \
       "$R/usr/lib/aarch64-linux-gnu/libresolv.a" \
       "$R/usr/lib/aarch64-linux-gnu/librt.a" \
       "$R/usr/lib/aarch64-linux-gnu/libutil.a" \
       "$R/usr/include" \
       "$R/var/lib/dpkg/info" \
       "$R/usr/lib/python3.13/test" \
       "$R/usr/lib/python3.13/pydoc_data" \
       "$R/usr/share/i18n" \
       "$R/usr/share/locale"
find "$R/usr/lib/python3.13" -type d -name __pycache__ -prune -exec rm -rf {} +
# 保留面 assert：管线主体（glibc/python3.13/perl/bash/coreutils）、gconv（iconv 运行时按需 dlopen）、
# 核心 so 一个都不能少；裁破立刻红，不出静默坏载荷
for f in "$R/usr/bin/python3.13" "$R/usr/bin/bash" "$R/usr/bin/perl" \
         "$R/usr/bin/ls" "$R/usr/bin/cp" "$R/usr/bin/tar" "$R/usr/bin/find" "$R/usr/bin/mawk" \
         "$R/usr/lib/aarch64-linux-gnu/gconv" \
         "$R/usr/lib/aarch64-linux-gnu/ld-linux-aarch64.so.1" \
         "$R/usr/lib/aarch64-linux-gnu/libc.so.6" "$R/usr/lib/aarch64-linux-gnu/libm.so.6" \
         "$R/usr/lib/aarch64-linux-gnu/libstdc++.so.6" "$R/usr/lib/aarch64-linux-gnu/libgcc_s.so.1" \
         "$R/usr/lib/aarch64-linux-gnu/libz.so.1" "$R/usr/lib/aarch64-linux-gnu/liblzma.so.5" \
         "$R/usr/lib/aarch64-linux-gnu/liblz4.so.1" "$R/usr/lib/aarch64-linux-gnu/libtinfo.so.6" \
         "$R/usr/lib/aarch64-linux-gnu/libcrypt.so.1" "$R/usr/lib/aarch64-linux-gnu/libexpat.so.1" \
         "$R/usr/lib/aarch64-linux-gnu/libdl.so.2" "$R/usr/lib/aarch64-linux-gnu/libpthread.so.0" \
         "$R/usr/lib/python3.13" "$R/usr/lib/aarch64-linux-gnu/perl-base" \
         "$R/usr/share/zoneinfo"; do
    [[ -e $f ]] || { echo "rootfs 裁剪误删保留面: $f" >&2; exit 1; }
done
du -sm "$R" | awk '{print "   裁后 rootfs: "$1" MB"}'

echo ">> dotnet SDK (the packaging checks dotnet_sdk(): a runtime alone is not enough)"
tar xzf "$BUILDER_CACHE/dotnet-sdk-10.0.403-linux-arm64.tar.gz" -C "$work/tool/toolchain/dotnet"

# dotnet runtime 化（A2）：载荷只跑 framework-dependent 的 nx_unpack（Microsoft.NETCore.App），
# 不编 C#——sdk 内容 / packs / templates / sdk-manifests / AspNetCore 共享框架全删。
# 版本闸（oneclick.sh → pack/jobs/ipa.py dotnet_sdk()）只认「dotnet --list-sdks 有 10.x 行
# + <dotnet>/sdk/<version> 是目录」；载荷不含 compat/tree 所以 global.json 不存在、req=None 只判 10.x。
# 实测（设备，.NET 10 muxer）：空 sdk/<version> 目录不上 --list-sdks——muxer 要求目录里有 dotnet.dll；
# 故留 0 字节占位 sdk/10.0.403/dotnet.dll 过闸（guest 不编 C#，没有任何东西真加载它；
# nx_unpack 走 fxr + shared/Microsoft.NETCore.App，与 sdk 无关）。
DOTNET_DIR=$work/tool/toolchain/dotnet
du -sm "$DOTNET_DIR" | awk '{print "   裁前 dotnet: "$1" MB"}'
rm -rf "$DOTNET_DIR/packs" \
       "$DOTNET_DIR/templates" \
       "$DOTNET_DIR/sdk-manifests" \
       "$DOTNET_DIR/shared/Microsoft.AspNetCore.App" \
       "$DOTNET_DIR/sdk/10.0.403"
mkdir -p "$DOTNET_DIR/sdk/10.0.403"
: > "$DOTNET_DIR/sdk/10.0.403/dotnet.dll"
for f in "$DOTNET_DIR/dotnet" "$DOTNET_DIR/host/fxr" "$DOTNET_DIR/shared/Microsoft.NETCore.App" \
         "$DOTNET_DIR/sdk/10.0.403/dotnet.dll"; do
    [[ -e $f ]] || { echo "dotnet 裁剪误删保留面: $f" >&2; exit 1; }
done
[[ ! -e $DOTNET_DIR/packs && ! -e $DOTNET_DIR/templates && ! -e $DOTNET_DIR/shared/Microsoft.AspNetCore.App ]] \
    || { echo "dotnet 裁剪未净: packs/templates/AspNetCore 仍在" >&2; exit 1; }
# 版本闸对齐断言：占位 sdk 的版本必须等于上游 global.json 要的版本。compat 不在 archive 清单里，
# git show 是唯一正源（不读工作区文件，不吃 checkout 状态）。上游 bump global.json 而载荷没跟上时
# 在这里 fail 出包——不然占位闸静默漂移，到设备上出包才红。
REQ_SDK=$(git -C "$REFREPO" show HEAD:compat/tree/global.json | python3 -c 'import json,sys; print(json.load(sys.stdin)["sdk"]["version"])')
[[ ${REQ_SDK} =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "global.json 的 sdk.version 取不到或不像版本号: '${REQ_SDK}'" >&2; exit 1; }
[[ -d $DOTNET_DIR/sdk/${REQ_SDK} && -e $DOTNET_DIR/sdk/${REQ_SDK}/dotnet.dll ]] \
    || { echo "dotnet 占位闸与 global.json 漂移: 要 sdk/${REQ_SDK}，暂存树里是 [$(ls "$DOTNET_DIR/sdk" 2>/dev/null | tr '\n' ' ')]" >&2; exit 1; }
echo "   dotnet 版本闸: global.json 要 ${REQ_SDK}，占位 sdk/${REQ_SDK} ✓"
du -sm "$DOTNET_DIR" | awk '{print "   裁后 dotnet: "$1" MB"}'

echo ">> python libs (aarch64 / cp313 wheels)"
# shellcheck disable=SC2086
# CI may supply a dedicated host venv's pip to avoid PEP 668 on
# externally-managed Ubuntu system Python. The wheels are still selected
# for the guest's aarch64 / CPython 3.13 target and installed only under
# the staging payload directory.
if [[ -n ${S2A_PIP:-} ]]; then
    "$S2A_PIP" install -q --no-compile --target "$work/tool/pylibs" \
        --platform manylinux_2_28_aarch64 --platform manylinux_2_27_aarch64 \
        --platform manylinux_2_17_aarch64 --platform manylinux2014_aarch64 \
        --python-version 3.13 --implementation cp --abi cp313 --only-binary=:all: \
        $PY_DEPS
else
    python3 -m pip install -q --no-compile --target "$work/tool/pylibs" \
        --platform manylinux_2_28_aarch64 --platform manylinux_2_27_aarch64 \
        --platform manylinux_2_17_aarch64 --platform manylinux2014_aarch64 \
        --python-version 3.13 --implementation cp --abi cp313 --only-binary=:all: \
        $PY_DEPS
fi
# guest 的 python 自己找到 tool/pylibs：Debian site.py 把 <prefix>/lib/python3/dist-packages 当站点目录，.pth 里的相对行
#   按站点目录拼（rootfs/usr/lib/python3/dist-packages 上五层 = 环境包根）。不靠 PYTHONPATH：出包的构建环境白名单
#   （pack/targets/android/package.py）不放行它，宿主带进来的 PYTHONPATH 不许流进 make_pack
mkdir -p "$work/rootfs/usr/lib/python3/dist-packages"
printf '%s\n' ../../../../../tool/pylibs > "$work/rootfs/usr/lib/python3/dist-packages/s2a-pylibs.pth"
[[ -d $work/rootfs/usr/lib/python3/dist-packages/../../../../../tool/pylibs/capstone ]] \
    || { echo "s2a-pylibs.pth 指不到 tool/pylibs/capstone" >&2; exit 1; }

echo ">> S2Arm source (no compat/tree, no build)"
git -C "$REFREPO" archive HEAD pack runtime android tools launchers graphics translator services \
    | tar -x -C "$work/tool/s2a"

# s2a 源码副本裁剪（A6）：guest 只跑 pack/oneclick → pack/targets/android + android/tools + 各 stage，
# 他平台启动器与测试不进载荷（shell 阶段不跑，阶段键走 engine.json 快照，安卓路径无引用）。
# graphics/metal 不删（12-05 重验，推翻旧结论）：pack/stage_inputs/direct.tsv 把 gal_abi.h / gal_be.h /
# gal_internal.h / gal_vpull.m / gal_formats.h 列为 direct 链「入」，graphics/dsx 源码 include 它们，
# 安卓 direct 链的 stage_direct.sh 要跑 dsh_vklib.py fp + direct_lib.py；shell.tsv 也大量引用；
# 全量仅 4 MB，不值得为一个目录冒键断的红。
S2A_SRC=$work/tool/s2a
du -sm "$S2A_SRC" | awk '{print "   裁前 s2a 源: "$1" MB"}'
rm -rf "$S2A_SRC/android/tests" \
       "$S2A_SRC/launchers/macos" \
       "$S2A_SRC/launchers/windows" \
       "$S2A_SRC/graphics/nvn/tests" \
       "$S2A_SRC/graphics/tools/direct/tests"
for f in "$S2A_SRC/pack/oneclick/oneclick.sh" "$S2A_SRC/pack/targets/android/package.py" \
         "$S2A_SRC/android/tools/make_pack.py" "$S2A_SRC/android/tools/direct_library.py" \
         "$S2A_SRC/launchers/shared" "$S2A_SRC/graphics/widen/scan/wide_scan.py"; do
    [[ -e $f ]] || { echo "s2a 源裁剪误删保留面: $f" >&2; exit 1; }
done
du -sm "$S2A_SRC" | awk '{print "   裁后 s2a 源: "$1" MB"}'

# 设备端要的上游改动（BUILD_ENV_ALLOWED、精简根管理 S2A_ROOTS_LEAN、预编宿主就位、抽取段 /dev/shm 预载、
#   缺口退 3）都已在上游代码里，载荷照原样打包本仓源码，不再改副本。

echo ">> guest binaries + engine + fonts"
# the rewriter lives in the prebuilt-tools tree (upstream rewriter.py prebuilt_path():
# S2A_PREBUILT_TOOLS/rewriter/s2a-rewrite + a .source sidecar with the source digest)
mkdir -p "$work/tool/s2a/Binaries/Prepare/rewriter"
cp "$PAYLOAD_BIN/s2a-rewrite" "$work/tool/s2a/Binaries/Prepare/rewriter/s2a-rewrite"
cp -r "$PAYLOAD_BIN/nx_unpack" "$work/tool/nx_unpack"
cp "$PAYLOAD_BIN/zstd" "$PAYLOAD_BIN/xxd" "$PAYLOAD_BIN/xz" "$PAYLOAD_BIN/shasum" "$work/tool/bin/"
chmod 755 "$work/tool/bin/"* "$work/tool/s2a/Binaries/Prepare/rewriter/s2a-rewrite" "$work/tool/nx_unpack/nx_unpack"
# Digest::SHA for the rootfs perl (the nixport rootfs has no Digest::SHA; shasum needs it)
mkdir -p "$work/tool/perl5/Digest" "$work/tool/perl5/auto/Digest/SHA"
cp "$PAYLOAD_BIN/perl5/Digest/SHA.pm" "$work/tool/perl5/Digest/"
cp "$PAYLOAD_BIN/perl5/auto/Digest/SHA/SHA.so" "$work/tool/perl5/auto/Digest/SHA/"
cp android/builder/payload-tools/patch_interp.py android/builder/payload-tools/fix_globalization.py \
   android/builder/payload-tools/guest_fix.py android/builder/payload-tools/two_piece.py android/builder/payload-tools/fd_exec.py "$work/tool/tools/"
# the launcher's prebuilt tools + engine snapshot (no git / dotnet build / make in the guest):
#   Binaries/Prepare/Tzdata  make_tzdata.sh's BUNDLED path (no zic compile)
#   Binaries/Prepare/romfs   romfs_index.sh's S2A_PREBUILT_TOOLS path (NativeAOT, no dotnet build)
#   engine.json              engine_snap() reads the git-object keys from it (no .git in the payload)
mkdir -p "$work/tool/s2a/Binaries/Prepare"
rm -rf "$work/tool/s2a/Binaries/Prepare/Tzdata" "$work/tool/s2a/Binaries/Prepare/romfs"
cp -R "$PREBUILT_PREPARE/Tzdata" "$PREBUILT_PREPARE/romfs" "$work/tool/s2a/Binaries/Prepare/"
# the rewriter's .source sidecar must equal source_digest() over the STAGED runtime/rewriter sources
# (rewriter.py bundled() refuses a stale binary). The digest is computed by the staged rewriter.py
# itself — the single source of truth for the algorithm — then proven by bundled() actually hitting;
# any drift fails the build here, not on the device.
RW_DIR=$work/tool/s2a/Binaries/Prepare/rewriter
python3 "$work/tool/s2a/pack/rewriter.py" source > "$RW_DIR/s2a-rewrite.source" \
    || { echo "取不到 rewriter 源指纹（staged rewriter.py source 失败）" >&2; exit 1; }
S2A_PREBUILT_TOOLS=$work/tool/s2a/Binaries/Prepare python3 - "$work/tool/s2a" <<'PY'
import importlib.util, sys
from pathlib import Path
root = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("s2a_pack_rewriter", root / "pack/rewriter.py")
rw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rw)
got = rw.bundled()
want = (root / "Binaries/Prepare/rewriter/s2a-rewrite").resolve()
assert got is not None, "rewriter bundled() 未命中（.source 指纹或位置不对）"
assert got == want, f"rewriter bundled() 指错: {got} != {want}"
print("   rewriter bundled() 自验通过:", got)
PY
# on-device-offline-shaders P1（Binaries/Prepare/dsh_vklib）：直连库工具内置件，android/builder/prebuilt_vklib.sh
# 按 S2ARM_REF 同一份源码预编：framework-dependent AppHost + dsh_vklib.dll（含依赖 dll）+ libdsx.so
# （glibc，载荷 runtime dlopen 它）+ .src_digest + .vkfpv。v0.7.0 的 dsh_vklib.py 查找口径原样生效
# （prebuilt() 认目录下名为 dsh_vklib 的文件 + .src_digest 相同；fp() 读 .vkfpv），AppHost 走 nx_unpack
# 同一条 patch_interp + DOTNET_ROOT 机制，guest 不需要任何补丁。组装期自验照 rewriter 口径：
# 摘要由暂存树自己的 dsh_vklib.py 现算对拍；prebuilt()/fp() 真命中（guest 同路径，不碰 dotnet）；
# dll 再由宿主 dotnet 真跑 --fp 出 16 hex——摘要钉的是源码不是 dll 本体，二进制级自检只在这里有。
VK_DIR=$work/tool/s2a/Binaries/Prepare/dsh_vklib
cp -R "$PREBUILT_VKLIB" "$VK_DIR"
chmod 755 "$VK_DIR/dsh_vklib" "$VK_DIR/libdsx.so"
VK_DIGEST=$(python3 -I -B "$work/tool/s2a/graphics/tools/direct/vklib/dsh_vklib.py" --src-digest) \
    || { echo "暂存树算不出 dsh_vklib 源摘要" >&2; exit 1; }
[[ $VK_DIGEST == $(cat "$VK_DIR/.src_digest") ]] \
    || { echo "dsh_vklib 内置件与载荷源树不符（树 $VK_DIGEST vs 预编 $(cat "$VK_DIR/.src_digest")）：重跑 android/builder/prebuilt_vklib.sh" >&2; exit 1; }
VKFPV=$(cat "$VK_DIR/.vkfpv")
[[ $VKFPV =~ ^[0-9a-f]{16}$ ]] || { echo "dsh_vklib .vkfpv 不是 16 hex: '$VKFPV'" >&2; exit 1; }
S2A_PREBUILT_TOOLS=$work/tool/s2a/Binaries/Prepare python3 -I -B - "$work/tool/s2a" "$VKFPV" <<'PY'
import importlib.util, sys
root, want = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("s2a_dsh_vklib", root + "/graphics/tools/direct/vklib/dsh_vklib.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
pb = m.prebuilt()
assert pb is not None, "dsh_vklib prebuilt() 未命中（digest / AppHost 文件不对）"
assert pb[1] == root + "/Binaries/Prepare/dsh_vklib", f"dsh_vklib prebuilt() 指错: {pb[1]}"
assert m.fp() == want, f"dsh_vklib fp() != .vkfpv"
print("   dsh_vklib prebuilt()/fp() 自验通过:", pb[0])
PY
HOST_DOTNET=$(bash "$REFREPO/android/cs/build.sh" --print-dotnet | tail -1)
# 十一轮 CI 实测：RID publish 的入口 dll 带目标架构标（prebuilt_vklib.sh 同一发现，本地复现实证
# -p:PublishReadyToRun=false 压不掉），异架构宿主（CI x64）加载即 FileLoadException——行为探针改跑
# 同一份源码（同一 REFREPO）的免 RID IL publish（throwaway 目录，不进载荷）；指纹身份锚在上面的
# .vkfpv 对拍（源码口径），不靠这一步。Mac 本机产物口径不变。
HK=$(mktemp -d "${TMPDIR:-/tmp}/s2a-vklib-hostcheck.XXXXXX") && [[ -d $HK ]] || { echo "建不了临时目录（TMPDIR=${TMPDIR:-/tmp}）" >&2; exit 1; }
HK=$(cd "$HK" && pwd -P)   # 走真名：/tmp、/var/folders 都是符号链接，dotnet 指纹任务按 StartsWith(root) 收文件
env DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=1 "$HOST_DOTNET" publish \
    "$REFREPO/graphics/tools/direct/vklib/S2A.DshVkLib.csproj" \
    -c Release --no-self-contained -m:1 -o "$HK" -nologo -v q \
    || { echo "dsh_vklib hostcheck publish 失败" >&2; exit 1; }
VK_FP=$(cd "$HK" && env DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=1 "$HOST_DOTNET" dsh_vklib.dll --fp)
rm -rf "$HK"
[[ $VK_FP =~ ^[0-9a-f]{16}$ ]] || { echo "宿主 dotnet 跑不动内置 dsh_vklib.dll --fp: '$VK_FP'" >&2; exit 1; }

# /dev/shm 重定向 shim（LD_PRELOAD，只由 stage_extract.sh 的补丁在抽取链进程树里挂载；见
# android/builder/shmredirect/libshmredirect.c 头注）：拷进 tool/lib，组装期核 ELF 类别 + 仅依赖 libc +
# 关键导出在（导出与依赖的完整核在 prebuilt_vklib.sh 第 ⑤/⑥ 节）。
mkdir -p "$work/tool/lib"
cp "$PREBUILT_SHM/libshmredirect.so" "$work/tool/lib/libshmredirect.so"
chmod 755 "$work/tool/lib/libshmredirect.so"
[[ -s "$work/tool/lib/libshmredirect.so" ]] || { echo "libshmredirect.so 没拷到位（重跑 android/builder/prebuilt_vklib.sh）" >&2; exit 1; }
file "$work/tool/lib/libshmredirect.so" | grep -q "ELF 64-bit LSB shared object, ARM aarch64" \
    || { echo "libshmredirect.so 不是 aarch64 ELF shared object: $(file "$work/tool/lib/libshmredirect.so")" >&2; exit 1; }
python3 - "$work/tool/lib/libshmredirect.so" <<'PY'
import struct, sys
b = open(sys.argv[1], 'rb').read(64)
assert b[:4] == b'\x7fELF' and b[4] == 2 and b[5] == 1, 'ELF 头不对（要 64 位小端）'
assert struct.unpack_from('<H', b, 18)[0] == 183, 'EM_AARCH64 才对'
print('   libshmredirect.so 就位（aarch64 ELF shared object）')
PY
# 源码↔二进制一致性闸（对拍 vklib .src_digest 模式）：.src_digest = 预编时的 shim 源 sha256
# （prebuilt_vklib.sh ⑤ 产出），与仓库现值不一致 = 源码改了没重编 → 红在组装，不上手机。
SHM_SRC_DIGEST=$(shasum -a 256 "$ROOT/android/builder/shmredirect/libshmredirect.c" | awk '{print $1}')
[[ $SHM_SRC_DIGEST == "$(cat "$PREBUILT_SHM/.src_digest")" ]] \
    || { echo "libshmredirect.so 预编件与源码不符（预编 $(cat "$PREBUILT_SHM/.src_digest") vs 现算 ${SHM_SRC_DIGEST}）：重跑 android/builder/prebuilt_vklib.sh" >&2; exit 1; }
echo "   libshmredirect .src_digest 对拍一致: ${SHM_SRC_DIGEST:0:16}…"
# execve 垫片进 rootfs/usr/lib/s2a/：同样核 aarch64 ELF shared object + .src_digest 对拍仓库源码（源码改了没重编 → 红在组装）
EXECLD=$work/rootfs/usr/lib/s2a/libs2a_execld.so
mkdir -p "$(dirname "$EXECLD")"
cp "$PREBUILT_EXECLD/libs2a_execld.so" "$EXECLD"
chmod 755 "$EXECLD"
file "$EXECLD" | grep -q "ELF 64-bit LSB shared object, ARM aarch64" \
    || { echo "libs2a_execld.so 不是 aarch64 ELF shared object: $(file "$EXECLD")" >&2; exit 1; }
EXECLD_SRC_DIGEST=$(shasum -a 256 "$ROOT/android/builder/execld/libs2a_execld.c" | awk '{print $1}')
[[ $EXECLD_SRC_DIGEST == "$(cat "$PREBUILT_EXECLD/.src_digest")" ]] \
    || { echo "libs2a_execld.so 预编件与源码不符（预编 $(cat "$PREBUILT_EXECLD/.src_digest") vs 现算 ${EXECLD_SRC_DIGEST}）：重跑 android/builder/prebuilt_vklib.sh" >&2; exit 1; }
EXECLD_SHA256=$(shasum -a 256 "$EXECLD" | awk '{print $1}')
echo "   libs2a_execld.so 就位 rootfs/usr/lib/s2a/（源 ${EXECLD_SRC_DIGEST:0:16}…，二进制 ${EXECLD_SHA256:0:16}…）"
echo "   内置 dsh_vklib.dll 宿主 dotnet --fp -> $VK_FP"

# 出包抽取段的工具宿主预编件（Binaries/Prepare/host，prebuilt_host.sh 按同一 REF 交叉编译）：
#   组装期核 ELF 类别 / EM_AARCH64 / PT_INTERP（设备端 patch_interp 认它）+ .src_digest 对拍
#   （digest = android/builder/hostguest 的 guest 侧 C 源；源改了没重编，红在组装不上手机）。动态
#   依赖全量核在 prebuilt_host.sh（llvm-readelf NEEDED ⊆ libc+libm，都在载荷保留面 assert 里）；
#   二进制真跑在 guest（真机读数见 on-device-offline-shaders change）。
HOST_DIR=$work/tool/s2a/Binaries/Prepare/host
mkdir -p "$HOST_DIR"
cp "$PREBUILT_HOST/s2arm-host" "$PREBUILT_HOST/.src_digest" "$HOST_DIR/"
chmod 755 "$HOST_DIR/s2arm-host"
file "$HOST_DIR/s2arm-host" | grep -q "ELF 64-bit LSB.*ARM aarch64" \
    || { echo "s2arm-host 不是 aarch64 ELF: $(file "$HOST_DIR/s2arm-host")" >&2; exit 1; }
python3 - "$HOST_DIR/s2arm-host" <<'PY'
import struct, sys
b = open(sys.argv[1], 'rb').read(64)
assert b[:4] == b'\x7fELF' and b[4] == 2 and b[5] == 1, 'ELF 头不对（要 64 位小端）'
assert struct.unpack_from('<H', b, 18)[0] == 183, 'EM_AARCH64 才对'
print('   s2arm-host 就位（aarch64 ELF executable，PT_INTERP 待设备端 patch_interp 改写）')
PY
HG_DIGEST=$(cat "$ROOT/android/builder/hostguest/plat_linux.c" "$ROOT/android/builder/hostguest/tool_main.c" "$ROOT/android/builder/hostguest/stubs_linux.c" | shasum -a 256 | awk '{print $1}')
[[ $HG_DIGEST == "$(cat "$HOST_DIR/.src_digest")" ]] \
    || { echo "s2arm-host 预编件与 hostguest 源码不符（预编 $(cat "$HOST_DIR/.src_digest") vs 现算 ${HG_DIGEST}）：重跑 android/builder/prebuilt_host.sh" >&2; exit 1; }
echo "   s2arm-host .src_digest 对拍一致: ${HG_DIGEST:0:16}…"
# ...and it must STILL hit after the device's guest_fix pass: guest_fix rewrites shebangs in the tool
# tree (skipping runtime/rewriter by contract) — simulate that pass on a copy of the staged tree and
# re-prove bundled(). A regression here strands the rewriter on the device, not in this build.
SIM=$(mktemp -d "${TMPDIR:-/tmp}/s2a-guestfix-sim.XXXXXX") && [[ -d $SIM ]] || { echo "建不了临时目录（TMPDIR=${TMPDIR:-/tmp}）" >&2; exit 1; }
SIM=$(cd "$SIM" && pwd -P)   # 走真名：/tmp、/var/folders 都是符号链接，dotnet 指纹任务按 StartsWith(root) 收文件
cp -a "$work/tool" "$SIM/tool"
PYTHONDONTWRITEBYTECODE=1 python3 - "$work/rootfs" "$SIM/tool" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "android/builder/payload-tools")
import guest_fix
root, tool = Path(sys.argv[1]), Path(sys.argv[2])
n = guest_fix.fix_shebangs(root, [tool / "s2a"], skip=(tool / "s2a" / "runtime" / "rewriter",
                                                       tool / "s2a" / "graphics" / "tools" / "direct" / "vklib"))
print(f"   guest_fix 模拟（tool/s2a）: {n} shebangs rewritten")
PY
S2A_PREBUILT_TOOLS=$SIM/tool/s2a/Binaries/Prepare python3 - "$SIM/tool/s2a" <<'PY'
import importlib.util, sys
from pathlib import Path
root = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("s2a_pack_rewriter", root / "pack/rewriter.py")
rw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rw)
got = rw.bundled()
want = (root / "Binaries/Prepare/rewriter/s2a-rewrite").resolve()
assert got is not None and got == want, f"guest_fix 后 rewriter bundled() 失配: {got}"
print("   guest_fix 后 rewriter bundled() 仍命中 ✓")
PY
S2A_PREBUILT_TOOLS=$SIM/tool/s2a/Binaries/Prepare python3 -I - "$SIM/tool/s2a" "$VKFPV" <<'PY'
import importlib.util, sys
root, want = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("s2a_dsh_vklib", root + "/graphics/tools/direct/vklib/dsh_vklib.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
pb = m.prebuilt()
assert pb is not None and pb[1] == root + "/Binaries/Prepare/dsh_vklib", f"guest_fix 后 dsh_vklib prebuilt() 失配: {pb}"
assert m.fp() == want, "guest_fix 后 dsh_vklib fp() != .vkfpv"
print("   guest_fix 后 dsh_vklib prebuilt()/fp() 仍命中 ✓")
PY
# 工具宿主预编件过 guest_fix 不动（ELF 无 shebang，fix_shebangs 不碰）：二进制与执行位必须原样
[[ -x $SIM/tool/s2a/Binaries/Prepare/host/s2arm-host ]] \
    && cmp -s "$SIM/tool/s2a/Binaries/Prepare/host/s2arm-host" "$HOST_DIR/s2arm-host" \
    || { echo "guest_fix 后 s2arm-host 被改动（不该发生：ELF 无 shebang）" >&2; exit 1; }
echo "   guest_fix 后 s2arm-host 原样 ✓"
rm -rf "$SIM"
# engine.json for engine_snap(): the git-object keys, computed here with the Mac's git (the payload has no .git)
STAGE_KEYS=$(
    cd "$REFREPO"
    for t in pack/stage_inputs/*.tsv; do
        st=$(basename "$t" .tsv)
        [ "$st" = equiv ] && continue
        k=$(bash -c "source pack/stage_keyfiles.sh; stage_files_key $st" 2>/dev/null) && printf '%s %s\n' "$st" "$k"
    done
)
python3 - "$REFREPO" "$STAGE_KEYS" > "$work/tool/s2a/engine.json" <<'PY'
import json, subprocess, sys
repo, stage_keys = sys.argv[1], sys.argv[2]
def rev(*args):
    return subprocess.run(["git", "-C", repo, "rev-parse", *args],
                          check=True, capture_output=True, text=True).stdout.split()
sfk = {}
for line in stage_keys.strip().splitlines():
    st, k = line.split()
    sfk[st] = k
print(json.dumps({
    "commit": rev("HEAD")[0],
    "scanTree": rev("HEAD:graphics/widen/scan")[0],
    "romfsIndexOids": rev("HEAD:services/S2A.Services/RomFsIndex.cs", "HEAD:services/romfs_index",
                          "HEAD:services/romfs_index.sh", "HEAD:compat/tree/Directory.Packages.props"),
    "stageFilesKeys": sfk,
}, indent=2))
PY
mkdir -p "$work/tool/s2a/Binaries/Android/engine"
# 出包只取通用 App 的直连编译器身份（package.py --engine 读 identity.json）；通用 App 本体由正式发版签名出，
#   载荷不带、不改、不重签（两个签名的 org.s2arm.android 会打架，卸载丢存档）。
cp "$S2A_ENGINE/identity.json" "$work/tool/s2a/Binaries/Android/engine/"
# 引擎目录的 engine.json：adapter.deliver 的出包版本（packed_by）读它（core.engine_commit）。
# 只写 commit——本仓库没有发版 tag（release_version 空串，displayVersion 写了也是空，launcher 同此）。
printf '{\n  "commit": "%s"\n}\n' "$(git -C "$REFREPO" rev-parse HEAD)" \
    > "$work/tool/s2a/Binaries/Android/engine/engine.json"
cp "$S2A_FONTS"/*.bfttf "$work/s2a-fonts/"

echo ">> payload.pkg"
mkdir -p "$ASSETS"
rm -f "$ASSETS/payload.pkg"
# 可复现打包：条目按路径排序、mtime 统一成 S2ARM_REF 的提交时间、属主归 0、权限只留「可执行与否」（0755 / 0644，
#   目录 0755、链接 0777，不随构建机 umask 变）、gzip 头不写文件名和时间。payload_bytes = 普通文件字节合计
#   （App 解包进度按同一口径数；原先 du -sk 按文件系统块数，换机器就变）。
SOURCE_DATE_EPOCH=$(git -C "$REFREPO" log -1 --format=%ct HEAD)
bytes=$(python3 -I - "$work" "$ASSETS/payload.pkg" "$SOURCE_DATE_EPOCH" <<'PY'
import gzip, os, sys, tarfile
work, out, epoch = sys.argv[1], sys.argv[2], int(sys.argv[3])
total = 0
with open(out, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6) as gz, \
        tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
    def add(rel):
        global total
        p = os.path.join(work, rel)
        ti = tar.gettarinfo(p, rel)
        if ti is None:   # 套接字之类，tar 放不了
            return
        ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = epoch, 0, 0, "", ""
        ti.mode = 0o755 if ti.isdir() else 0o777 if ti.issym() else (0o755 if ti.mode & 0o111 else 0o644)
        if ti.isreg():
            with open(p, "rb") as f:
                tar.addfile(ti, f)
            total += ti.size
        else:
            tar.addfile(ti)
        if ti.isdir():
            for n in sorted(os.listdir(p)):
                add(rel + "/" + n)
    for top in ("rootfs", "tool", "s2a-fonts"):
        add(top)
print(total)
PY
)
shasum -a 256 "$ASSETS/payload.pkg" | awk '{print $1}' > "$ASSETS/payload-stamp"
# sha256：载荷里 App 直接依赖路径的文件（execve 垫片），解包后可逐个核
printf '{"payload_bytes": %s, "sha256": {"rootfs/usr/lib/s2a/libs2a_execld.so": "%s"}}\n' "$bytes" "$EXECLD_SHA256" > "$ASSETS/manifest.json"
echo "payload: $(du -m "$ASSETS/payload.pkg" | cut -f1) MB, unpacked $((bytes / 1048576)) MB, stamp $(cat "$ASSETS/payload-stamp")"
