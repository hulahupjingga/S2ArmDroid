// C3：native Vulkan 设备 owner（Android 直连首版）。
// 只按设备实际 advertise/feature 准入；所需能力缺失时明确失败，不猜别家驱动或静默降级。
#pragma once
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

// 直连实例申请的 Vulkan 版本（VkApplicationInfo.apiVersion）。用更高核心版本才有的物理设备功能，要应用申请的版本和设备版本都够：
//   有效版本 = 两者较低者；不够就只认对应扩展（Khronos：VkApplicationInfo 描述、初始化一章的 physical-device 扩展段）。
#define S2A_VK_APP_API_VERSION VK_API_VERSION_1_1
static inline uint32_t s2a_vk_effective_api(uint32_t device_api) { return device_api < S2A_VK_APP_API_VERSION ? device_api : S2A_VK_APP_API_VERSION; }

// 与阶段独立描述符集一样只在 Turnip 上默认开。较新的高通原生驱动（SM8850，
// 0x8034a01b / 0x8034a035）也启用了 GPL，但没有验证过动态渲染和 EDS。
// 显式 0/1 覆盖默认值，扩展、特性位和入口仍由建设备路径核验。
static inline int s2a_vk_gpl_dynamic_wanted(int driver_id, int fast_link, int prop) {
    return prop == INT_MIN ? driver_id == VK_DRIVER_ID_MESA_TURNIP && fast_link : prop == 1;
}

// 设备 / 实例函数按「申请的版本」取名（#2952，ahearnlam 的 core / KHR / EXT 分档）：
//   有效版本已含这条命令并入核心的版本（core_since）→ 取 core 名；否则只取已启用扩展的名字；扩展没启用 → NULL（没这个能力）。
//   不按「驱动给不给地址」试：超出申请版本的核心名、没启用的扩展名，驱动照样可能给地址（vivo Adreno 830 0x80320049 对 1.1 实例
//   给出 vkCmdDrawIndirectCount 的 core 地址，与 KHR 不同地址），按规范不能用。core_since = 0 表示从没进核心（如 calibrated timestamps）。
static inline const char *s2a_vk_pick_entry(uint32_t effective_api, uint32_t core_since, const char *core_name,
                                            int ext_enabled, const char *ext_name) {
    if (core_since && core_name && effective_api >= core_since) return core_name;
    return ext_enabled ? ext_name : NULL;
}
static inline PFN_vkVoidFunction s2a_vk_dev_entry(VkDevice dev, uint32_t effective_api, uint32_t core_since,
                                                  const char *core_name, int ext_enabled, const char *ext_name) {
    const char *name = s2a_vk_pick_entry(effective_api, core_since, core_name, ext_enabled, ext_name);
    return name ? vkGetDeviceProcAddr(dev, name) : NULL;
}

// 等栅栏，按墙钟算时限。有的驱动在等待被信号打断时不接着等，直接返回 VK_TIMEOUT（#697：天玑 9000+ / Mali-G710 r32p1 上，
// 一次计算解码的提交之后 vkWaitForFences(5 秒) 不到 1 毫秒就返回超时、栅栏其实稍后才触发；等待期间屏蔽本线程的异步信号后正常）。
// 我们的进程里信号很多（写跟踪的缺页、游戏线程的挂起），所以超时返回不能当真：没到墙钟时限就接着等。
// 返回值同 vkWaitForFences：VK_SUCCESS / 真到时限的 VK_TIMEOUT / 设备错误原样。
VkResult s2a_vk_wait_fences(VkDevice device, uint32_t n, const VkFence *fences, uint64_t timeout_ns);

#ifdef __cplusplus
extern "C" {
#endif

struct s2a_vk_device {
    VkInstance instance;
    VkPhysicalDevice physical;
    VkPhysicalDeviceProperties properties;
    VkPhysicalDeviceMemoryProperties memory;
    VkDevice device;
    VkQueue queue;
    uint32_t queue_family;
    VkCommandPool command_pool;
    char driver_name[128];
    char driver_info[128];
    int driver_id;   // VkDriverId（VkPhysicalDeviceDriverProperties.driverID）：区分厂商驱动与 Mesa 实现
    int has_android_surface;
    int has_swapchain;
    // VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT（Vulkan 1.1 / VK_KHR_maintenance1）：
    // 3D 纹理的 depth slice 只能通过该标志建 2D/2D_ARRAY 视图（附件/采样）。
    int has_2d_array_compatible;
    int has_swapchain_maintenance1;
    int swapchain_maintenance1_enabled;
    int timeline_semaphore_enabled;
    int index_type_uint8_enabled;
    int draw_indirect_count_enabled; // KHR extension actually enabled, both entry points present
    // #977：KHR/EXT vertex_attribute_divisor 的 vertexAttributeInstanceRateDivisor 已启用（实例除数大于 1 要它）；
    // max_vertex_attrib_divisor 是设备上限（未启用时为 0）。
    int vertex_divisor_enabled;
    uint32_t max_vertex_attrib_divisor;
    int vertex_divisor_requires_zero_first_instance; // KHR 的 supportsNonZeroFirstInstance 为 false
    PFN_vkCmdDrawIndirectCountKHR draw_indirect_count;
    PFN_vkCmdDrawIndexedIndirectCountKHR draw_indexed_indirect_count;
    int shader_draw_parameters_enabled;
    // VK_KHR_sampler_mirror_clamp_to_edge 已启用：采样器可用 MIRROR_CLAMP_TO_EDGE（实例按 1.1 建，用不到 1.2 核心里的同名特性）。
    int sampler_mirror_clamp_enabled;
    // Vulkan 1.1 下显式启用 EXT；只读附件用 STORE_OP_NONE 避免隐式写。
    int load_store_op_none_enabled;
    // VK_EXT_host_query_reset：主机侧重置查询池，省去命令缓冲内 vkCmdResetQueryPool 与 report_ts 的 init_cb 全管线屏障。
    // 入口仅由 vkGetDeviceProcAddr("vkResetQueryPoolEXT") 取，不引入静态 Vulkan 1.2 符号。
    int host_query_reset_enabled;
    // 图像越界访问：0 未开，1 robustImageAccess（越界写丢弃），2 robustImageAccess2（另有越界读回 0，与 Switch GPU 一致）。
    int robust_image_access;
    PFN_vkResetQueryPoolEXT reset_query_pool;
    int pipeline_creation_feedback_enabled; // 逻辑设备已启用 EXT，或有效 Vulkan 版本已达 1.3
    int graphics_pipeline_library_enabled;
    // VK_KHR_dynamic_rendering：仅 Turnip 且 GPL 快速链接可用时默认开启（debug.s2a.nvk_gpl_dynrender=0 可关）；
    // 未满足探针或 Mali/!use_gpl 零扩展变更。
    int dynamic_rendering_enabled;
    PFN_vkCmdBeginRenderingKHR cmd_begin_rendering;
    PFN_vkCmdEndRenderingKHR cmd_end_rendering;
    // GPL EDS (EDS1/2/3 + rasterizationSamples + DS 6 态)：仅 Turnip 且 GPL 快速链接可用时默认开启（debug.s2a.nvk_gpl_eds=0 可关）。
    int gpl_eds_enabled;
    int depth_clamp_enabled;   // 核心特性 depthClamp 已启用（不是必需项：没有时要夹深度的绘制按不夹照画，后端 rs.depthClampEnable 只在这里为真时开）
    int gpl_eds_clip_neg1; // 1 = 同时启用了 extendedDynamicState3DepthClipNegativeOneToOne（需 depth_clip_control_enabled）
    PFN_vkCmdSetCullModeEXT cmd_set_cull_mode;
    PFN_vkCmdSetFrontFaceEXT cmd_set_front_face;
    PFN_vkCmdSetDepthBiasEnableEXT cmd_set_depth_bias_enable;
    PFN_vkCmdSetPrimitiveRestartEnableEXT cmd_set_primitive_restart_enable;
    PFN_vkCmdSetPatchControlPointsEXT cmd_set_patch_control_points;
    PFN_vkCmdSetPolygonModeEXT cmd_set_polygon_mode;
    PFN_vkCmdSetRasterizationSamplesEXT cmd_set_rasterization_samples;
    PFN_vkCmdSetDepthClampEnableEXT cmd_set_depth_clamp_enable;
    PFN_vkCmdSetDepthClipNegativeOneToOneEXT cmd_set_depth_clip_neg1;
    // GPL EDS (EDS1 深度/模板 6 条动态态)：与上面 EDS1 共用同一 extendedDynamicState 特性，彻底将 DS 剥离出 GPL_FS 键
    PFN_vkCmdSetDepthTestEnableEXT cmd_set_depth_test_enable;
    PFN_vkCmdSetDepthWriteEnableEXT cmd_set_depth_write_enable;
    PFN_vkCmdSetDepthCompareOpEXT cmd_set_depth_compare_op;
    PFN_vkCmdSetDepthBoundsTestEnableEXT cmd_set_depth_bounds_test_enable;
    PFN_vkCmdSetStencilTestEnableEXT cmd_set_stencil_test_enable;
    PFN_vkCmdSetStencilOpEXT cmd_set_stencil_op;
    int pipeline_creation_cache_control_enabled; // VK_EXT_pipeline_creation_cache_control + pipelineCreationCacheControl 已启用（非阻塞缓存命中探测）
    int imageless_framebuffer_enabled;   // 逻辑设备实际开启 KHR 扩展及 imagelessFramebuffer 特性。
    int image_format_list_enabled;   // 启用了 VK_KHR_image_format_list（应用 apiVersion 1.1，1.2 核心的格式列表结构要靠这条扩展；保 Adreno UBWC 用）
    // VK_EXT_custom_border_color 已启用且 customBorderColors 特性开着：CLAMP_TO_BORDER 的采样器可用任意边框色（#976）。
    // custom_border_without_format：customBorderColorWithoutFormat 也开着，建采样器时可以不给视图格式。
    // custom_border_max：maxCustomBorderColorSamplers，同时存活的自定义边框色 VkSampler 个数上限。
    int custom_border_enabled;
    int custom_border_without_format;
    uint32_t custom_border_max;
    // #976：VK_EXT_sampler_filter_minmax 已启用（采样器 min / max 归约）；minmax_image_mapping = filterMinmaxImageComponentMapping
    // （0 时仅 R 分量有定义，未证明分量使用前拒绝归约）。
    int sampler_minmax_enabled;
    int minmax_image_mapping;
    // 0 = 没有校准扩展；1 = VK_KHR_calibrated_timestamps；2 = VK_EXT_calibrated_timestamps。
    // GPU 时间戳换算到游戏时钟需要用它求 GPU 域与 CLOCK_MONOTONIC 的偏移。
    int calibrated_timestamps;
    VkPhysicalDeviceFeatures core_features;
    // #3033：几何着色器只看设备支持不支持；「几何 + 遮挡查询」组合安不安全另记（capprobe 判 supported 才算安全）。
    //   不安全时后端在带几何阶段的绘制前结束遮挡查询、该查询按可见处理（backend_vulkan.c OCC_FORCED_VISIBLE），不再整个关掉几何着色器
    VkBool32 gs_occlusion_ok;
    uint32_t device_extension_count;
    int pipe_exec_props_enabled;   // VK_KHR_pipeline_executable_properties 已启用（pipelineExecutableInfo）：建管线可带 CAPTURE_STATISTICS 读驱动自报的寄存器 / 私有内存（诊断）
    int memory_budget_enabled;   // VK_EXT_memory_budget 已启用（只读 heap usage/budget 监控；不参与淘汰）
    // descriptor indexing 仅建可选设备能力；编译器的 non-uniform profile 仍独立关闭。
    // ext_state: -1 枚举失败（未知），0 未列出，1 列出。后续位为物理设备支持，不等于启用。
    int descriptor_indexing_ext_state, descriptor_indexing_enabled;
    PFN_vkGetDeviceFaultInfoEXT get_device_fault_info;
    int device_fault_ext_state;  // 仅诊断：1 已列出，0 未列出，-1 枚举失败
    int descriptor_indexing_runtime, descriptor_indexing_partial, descriptor_indexing_sampled_nonuniform;
    int descriptor_indexing_storage_nonuniform, descriptor_indexing_variable_count, descriptor_indexing_sampled_update_after_bind;
    // 纹素缓冲数组按变量 / 非一致索引（整池纹素缓冲 NVN_GPU_POOL_IMAGE_TBUF 要）：tbuf_nonuniform = 设备两位都支持；
    //   tbuf_array_indexing_enabled = 描述符索引整组启用且这两位一起开了（池表与 SPIR-V 合规核对只认它）
    int descriptor_indexing_tbuf_nonuniform, tbuf_array_indexing_enabled;
    // #1199：逐格式 BC 能力位（bit i 对应 NVN 格式 0x41+i）。
    // native=optimal-tiling 有 SAMPLED_IMAGE；decode=要走 compute 解码（native 补集，force 时全 1）。
    uint32_t bc_native_mask;
    uint32_t bc_decode_mask;
    // #398：深度格式替换位（NVN_VK_DEPTH_SUBST_*，nvn_vk_format.h）。0 = D24 原样可用。
    uint32_t depth_subst_mask;
    // #975：VK_EXT_4444_formats 已启用（formatA4B4G4R4）；16 位打包格式走退回格式的位（nvn_vk_format.h k_p16 序）。
    int formats_4444_enabled;
    // VK_EXT_depth_clip_control 已启用（depthClipControl）：管线可把裁剪深度设成 [-1, 1]（nvn_backend.h NVN_GPU_CAP_DEPTH_CLIP_CTL）
    int depth_clip_control_enabled;   // 缺省开；debug.s2a.nvk_dcc=0 关（有 DCC 的设备照无 DCC 设备走：现编改写深度、出包预编走 VS 深度重映射）
    int transform_feedback_enabled;   // VK_EXT_transform_feedback + transformFeedback 特性真启用了（缺省开；debug.s2a.nvk_xfb=0 关）
    int transform_feedback_draw;      // 上面开着且设备有 transformFeedbackDraw（vkCmdDrawIndirectByteCountEXT）
    uint32_t transform_feedback_max_stride;   // maxTransformFeedbackBufferDataStride（按捕获量画的顶点步长上限）
    // #1070 第 2 步探针：VK_EXT_map_memory_placed（把设备内存映射到指定 CPU 地址，池镜像零拷贝要它）。只查不启用：
    //   placed_ext = 设备列出了扩展；placed_map / range / unmap_reserve = 三项特性；placed_align = minPlacedMemoryMapAlignment；
    //   map_memory2_ext = 列出 VK_KHR_map_memory2（placed 依赖它）；max_alloc = maxMemoryAllocationSize（大池要按它拆段）
    int placed_ext, placed_map, placed_range, placed_unmap_reserve, map_memory2_ext;
    uint64_t placed_align, max_alloc;
    uint32_t p16_fallback_mask;
    int bc_decode_forced;   // S2A_VK_BC_DECODE=force（仅 debug 构建生效）
    // VK_EXT_external_memory_host：把 host 指针（guest 内存池直映射地址）导入成 VkBuffer 内存的零拷贝路径。
    // 只有驱动 advertise 且 debug.s2a.host_import=1 时才启用；未启用时行为与之前完全一致。
    int has_external_memory_host;
    int external_memory_host_enabled;
    VkDeviceSize host_pointer_alignment;
    // 同一块的 Android 共享路径：AHB 导入（guest 与 Vulkan 共用后备页）。同样只在显式要求时启用。
    int has_ahb_import;
    int has_queue_family_foreign;   // 导入外部内存时当前队列族要能用，按规范与 AHB 成对启用
    int ahb_import_enabled;
    // B′ GL 直通（GL 款把每帧画到平台原生缓冲，上屏器导入成贴图合成上屏）：安卓 = AHB 导入（同上 ahb_import_enabled），
    //   鸿蒙 = VK_OHOS_external_memory 导入 OH_NativeBuffer；两边都要 VK_EXT_queue_family_foreign。native_image_import_enabled = 本平台那条齐了。
    int has_ohos_native_import;
    int native_image_import_enabled;
    // VK_KHR_external_semaphore_fd：GL 侧交来的同步 fd（EGL_ANDROID_native_fence_sync）导入成上屏合成要等的信号量，
    //   合成完再导出一个给 GL 侧等（不交同步不许交图：没有这条扩展时 GL 侧交图前 glFinish 兜底）。
    int external_semaphore_fd_enabled;
    // VK_EXT_mesh_shader（taskShader + meshShader）与 VK_KHR_spirv_1_4 已启用：NVN2 任务 / 网格阶段。
    // 设备不支持时保持 0（回放能力位 NVN_GPU_CAP_MESH_TASKS 不置位，网格绘制具名跳过）。
    int mesh_shader_enabled;
    int spirv_1_4_enabled;
    VkPhysicalDeviceMeshShaderPropertiesEXT mesh_props;
    PFN_vkCmdDrawMeshTasksEXT cmd_draw_mesh_tasks;
    PFN_vkCmdDrawMeshTasksIndirectEXT cmd_draw_mesh_tasks_indirect;
    // B2：VK_GOOGLE_display_timing——present 带 presentID、回读每帧实际上屏时刻。
    int has_display_timing;
};

// #975：查格式特性（代替 vkGetPhysicalDeviceFormatProperties）。A4B4G4R4_EXT 不发查询，按 VK_EXT_4444_formats
// formatA4B4G4R4 特性保证的特性取值（格式表只在启用该特性时映射到它）：设备按 Vulkan 1.1 建，验证层把设备扩展加的
// 格式当非法枚举（VUID-vkGetPhysicalDeviceFormatProperties-format-parameter）。其余格式照常查询。
void s2a_vk_format_properties(VkPhysicalDevice physical, VkFormat format, VkFormatProperties *out);
// 创建 instance/physical/device/queue/command pool。why 写 ASCII 原因。
int s2a_vk_device_create(struct s2a_vk_device *out, char *why, size_t why_size);
// 返回实际 VkResult；失败（包括 DEVICE_LOST）不证明退休。
int s2a_vk_device_wait_idle(struct s2a_vk_device *device);
// idle_proven=1 仅用于同一次销毁中已取得 VK_SUCCESS、且未再提交工作的调用者。
// 0 则自己等待一次；失败返回 -1，保留 device/command pool/instance。
int s2a_vk_device_destroy(struct s2a_vk_device *device, int idle_proven);
uint32_t s2a_vk_memory_type(const struct s2a_vk_device *device, uint32_t type_bits,
                            VkMemoryPropertyFlags required, VkMemoryPropertyFlags *actual);

// 诊断：把一段 host 指针（guest 内存池的直映射地址）导入成 VkBuffer 内存，验证零拷贝是否可行。
// 自建并自毁临时 buffer/内存，不改动任何运行状态；host_import 未启用时返回 -1 并写 why。
// 成功写 0，why 里给出对齐/内存类型等实测值，供上层判断能否真的用它替换每笔 memcpy。
int s2a_vk_probe_host_import(struct s2a_vk_device *device, const void *host, size_t len,
                             char *why, size_t why_size);

#ifdef __cplusplus
}
#endif
