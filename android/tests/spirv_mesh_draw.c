// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
// python3 android/tests/spirv_mesh_stage_test.py --gpu
// 合成阶段，生产包装器、调度器、索引展开与拉取 VS。一个命令缓冲，中间不读回。
#include "spirv_mesh_helpers.h"
#include "spirv_mesh_pull.h"
#include "spirv_mesh_stage.h"
#include <assert.h>
#include <stdio.h>
#include <vulkan/vulkan.h>
#define VK(call)                                                                                                           \
    do {                                                                                                                   \
        VkResult r = (call);                                                                                               \
        if (r != VK_SUCCESS) {                                                                                             \
            fprintf(stderr, "error %d: %s\n", r, #call);                                                                   \
            exit(1);                                                                                                       \
        }                                                                                                                  \
    } while (0)
static VkDevice d;
static VkQueue q;
static VkPipelineLayout pl;
static VkDescriptorSet ds;
static VkCommandBuffer c;
static VkPipeline pipeline(const uint32_t *w, size_t bytes) {
    VkShaderModule mod;
    VK(vkCreateShaderModule(d,
        &(VkShaderModuleCreateInfo){VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .pCode = w, .codeSize = bytes}, 0, &mod));
    VkPipeline p;
    VK(vkCreateComputePipelines(d, 0, 1,
        &(VkComputePipelineCreateInfo){VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .pName = "main", .module = mod},
            .layout = pl},
        0, &p));
    vkDestroyShaderModule(d, mod, 0);
    return p;
}
static VkPipeline wrap(const char *path, struct nvk_mesh_meta *m) {
    uint32_t w[5000], *out;
    size_t n;
    FILE *f = fopen(path, "rb");
    assert(f);
    size_t nw = fread(w, 4, 5000, f);
    fclose(f);
    const char *e = s2a_spirv_mesh_stage(w, nw, m, 0, 0, &out, &n);
    if (e) {
        puts(e);
        exit(1);
    }
    VkPipeline p = pipeline(out, n * 4);
    free(out);
    return p;
}

enum { SIDE = 32, PIXELS = SIDE * SIDE, READBACK = 4096 };
static void publish(void) {
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT |
                         VK_ACCESS_INDEX_READ_BIT};
    vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT |
            VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
        0, 1, &mb, 0, 0, 0, 0);
}
static void schedule(VkPipeline p, uint32_t mode) {
    struct nvk_mesh_schedule_push push = {mode, 1000};
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    vkCmdPushConstants(c, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
    vkCmdDispatch(c, 1, 1, 1);
    publish();
}
static void dispatch(VkPipeline p, VkBuffer indirect, uint32_t off) {
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    if (indirect)
        vkCmdDispatchIndirect(c, indirect, off);
    else
        vkCmdDispatch(c, 1, 1, 1);
    publish();
}
static VkPipeline graphics(VkRenderPass pass, const struct nvk_mesh_meta *ms) {
    uint32_t *vs, fs[2048];
    size_t n;
    assert(!s2a_spirv_mesh_pull(ms, 0, 0, &vs, &n));
    FILE *f = fopen("draw-fs.spv", "rb");
    assert(f);
    size_t nf = fread(fs, 4, 2048, f);
    fclose(f);
    VkPipelineShaderStageCreateInfo st[2];
    for (unsigned i = 0; i < 2; i++) {
        VkShaderModule mod;
        VK(vkCreateShaderModule(d,
            &(VkShaderModuleCreateInfo){
                VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .pCode = i ? fs : vs, .codeSize = 4 * (i ? nf : n)},
            0, &mod));
        st[i] = (VkPipelineShaderStageCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = i ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_VERTEX_BIT, .module = mod, .pName = "main"};
    }
    free(vs);
    VkPipeline p;
    VkGraphicsPipelineCreateInfo info = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .stageCount = 2, .pStages = st,
        .layout = pl, .renderPass = pass,
        .pVertexInputState =
            &(VkPipelineVertexInputStateCreateInfo){.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO},
        .pInputAssemblyState =
            &(VkPipelineInputAssemblyStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST},
        .pViewportState = &(VkPipelineViewportStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .viewportCount = 1, .pViewports = &(VkViewport){0, 0, SIDE, SIDE, 0, 1}, .scissorCount = 1,
            .pScissors = &(VkRect2D){.extent = {SIDE, SIDE}}},
        .pRasterizationState =
            &(VkPipelineRasterizationStateCreateInfo){
                VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .lineWidth = 1},
        .pMultisampleState =
            &(VkPipelineMultisampleStateCreateInfo){
                VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT},
        .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .attachmentCount = 1, .pAttachments = &(VkPipelineColorBlendAttachmentState){.colorWriteMask = 15}}};
    VK(vkCreateGraphicsPipelines(d, 0, 1, &info, 0, &p));
    for (unsigned i = 0; i < 2; i++)
        vkDestroyShaderModule(d, st[i].module, 0);
    return p;
}
int main(void) {
    const char *layers[] = {"VK_LAYER_KHRONOS_validation"}, *ext[] = {"VK_KHR_portability_enumeration"},
               *devext[] = {"VK_KHR_portability_subset"};
    VkInstance instance;
    VK(vkCreateInstance(
        &(VkInstanceCreateInfo){VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            .pApplicationInfo = &(VkApplicationInfo){VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_1},
            .flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR, .enabledLayerCount = 1,
            .ppEnabledLayerNames = layers, .enabledExtensionCount = 1, .ppEnabledExtensionNames = ext},
        0, &instance));
    uint32_t count = 1;
    VkPhysicalDevice pd;
    VK(vkEnumeratePhysicalDevices(instance, &count, &pd));
    assert(count);
    VkPhysicalDeviceProperties prop;
    vkGetPhysicalDeviceProperties(pd, &prop);
    printf("VVL %s\n", prop.deviceName);
    float priority = 1;
    VK(vkCreateDevice(pd,
        &(VkDeviceCreateInfo){VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1,
            .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                .queueFamilyIndex = 0, .queueCount = 1, .pQueuePriorities = &priority},
            .enabledExtensionCount = 1, .ppEnabledExtensionNames = devext},
        0, &d));
    vkGetDeviceQueue(d, 0, 0, &q);
    VkCommandPool pool;
    VK(vkCreateCommandPool(d,
        &(VkCommandPoolCreateInfo){
            VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT},
        0, &pool));
    VK(vkAllocateCommandBuffers(d,
        &(VkCommandBufferAllocateInfo){
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .commandBufferCount = 1},
        &c));
    VkDescriptorSetLayout l;
    VkDescriptorSetLayoutBinding b[2] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VK(vkCreateDescriptorSetLayout(d,
        &(VkDescriptorSetLayoutCreateInfo){
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = b},
        0, &l));
    VkPushConstantRange pc = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
    VK(vkCreatePipelineLayout(d,
        &(VkPipelineLayoutCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &l,
            .pushConstantRangeCount = 1, .pPushConstantRanges = &pc},
        0, &pl));
    VkDescriptorPool dp;
    VK(vkCreateDescriptorPool(d,
        &(VkDescriptorPoolCreateInfo){VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1,
            .pPoolSizes = &(VkDescriptorPoolSize){VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}},
        0, &dp));
    VK(vkAllocateDescriptorSets(d,
        &(VkDescriptorSetAllocateInfo){VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp,
            .descriptorSetCount = 1, .pSetLayouts = &l},
        &ds));
    VkBuffer buf;
    VkDeviceMemory mem;
    uint32_t *a;
    VK(vkCreateBuffer(d,
        &(VkBufferCreateInfo){VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = READBACK + 4 * PIXELS,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                     VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT},
        0, &buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(d, buf, &req);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    uint32_t i;
    for (i = 0; i < mp.memoryTypeCount; i++)
        if ((req.memoryTypeBits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & 6) == 6))
            break;
    assert(i < mp.memoryTypeCount);
    VK(vkAllocateMemory(d,
        &(VkMemoryAllocateInfo){VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = i},
        0, &mem));
    VK(vkBindBufferMemory(d, buf, mem, 0));
    VK(vkMapMemory(d, mem, 0, VK_WHOLE_SIZE, 0, (void **)&a));
    for (i = 0; i < 2; i++)
        vkUpdateDescriptorSets(d, 1,
            &(VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = i,
                .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .pBufferInfo = &(VkDescriptorBufferInfo){buf, 0, READBACK}},
            0, 0);
    struct nvk_mesh_xo_hdr *h = (void *)a;

    struct nvk_mesh_component pos[] = {{-1, 0}, {-1, 1}, {-1, 2}, {-1, 3}};
    struct nvk_mesh_meta ts = {
        .kind = NVK_MESH_TS, .threads = 32, .payload_bytes = 16, .stage_memory = {0, 16, 32, 48}, .stage_memory_size = 48};
    struct nvk_mesh_meta ms = {NVK_MESH_MS, 32, 16, 1, 3, 1, {0, 16, 32, 544}, 552, .vertex = pos, .nv = 4};
    VkImage img;
    VkImageView view;
    VkDeviceMemory imem;
    VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VK(vkCreateImage(d,
        &(VkImageCreateInfo){VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = fmt,
            .extent = {SIDE, SIDE, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT},
        0, &img));
    vkGetImageMemoryRequirements(d, img, &req);
    VK(vkAllocateMemory(d,
        &(VkMemoryAllocateInfo){VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size,
            .memoryTypeIndex = __builtin_ctz(req.memoryTypeBits)},
        0, &imem));
    VK(vkBindImageMemory(d, img, imem, 0));
    VK(vkCreateImageView(d,
        &(VkImageViewCreateInfo){VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = img, .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = fmt, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        0, &view));
    VkRenderPass pass;
    VkFramebuffer fb;
    VK(vkCreateRenderPass(d,
        &(VkRenderPassCreateInfo){VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, .attachmentCount = 1,
            .pAttachments = &(VkAttachmentDescription){.format = fmt,
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
            .subpassCount = 1,
            .pSubpasses = &(VkSubpassDescription){.colorAttachmentCount = 1,
                .pColorAttachments = &(VkAttachmentReference){0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}},
            .dependencyCount = 1,
            .pDependencies = &(VkSubpassDependency){.dstSubpass = VK_SUBPASS_EXTERNAL,
                .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT,
                .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT}},
        0, &pass));
    VK(vkCreateFramebuffer(d,
        &(VkFramebufferCreateInfo){VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = pass, .attachmentCount = 1,
            .pAttachments = &view, .width = SIDE, .height = SIDE, .layers = 1},
        0, &fb));
    VkPipeline sched = pipeline(nvk_mesh_schedule_spv, sizeof nvk_mesh_schedule_spv);
    struct nvk_mesh_meta direct = ms;
    direct.has_task = 0;
    VkPipeline task = wrap("draw-ts.spv", &ts), mesh = wrap("draw-ms.spv", &ms), solo = wrap("draw-ms.spv", &direct);
    VkPipeline expand = pipeline(nvk_mesh_expand_spv, sizeof nvk_mesh_expand_spv);
    VkPipeline gp = graphics(pass, &ms);
    for (unsigned scenario = 0; scenario < 6; ++scenario) {
        const int has_task = scenario & 1, indirect = scenario >= 2;
        const unsigned count = scenario < 4;
        memset(a, 0xcd, READBACK + 4 * PIXELS);
        uint32_t end = nvk_mesh_xo_init(
            h, has_task ? &ts : NULL, has_task ? &ms : &direct, has_task, 1, indirect ? 0 : 7, indirect ? 0 : count);
        assert(end && end < 1000);
        a[1000] = count;
        a[1001] = 7;
        if (!has_task && !indirect) {
            h->actual_mesh_groups = h->mesh_dispatch[0] = count;
            h->mesh_dispatch[1] = h->mesh_dispatch[2] = h->draw[1] = 1;
        }
        VK(vkResetCommandBuffer(c, 0));
        VK(vkBeginCommandBuffer(c, &(VkCommandBufferBeginInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, 0);
        if (indirect)
            schedule(sched, has_task ? NVK_MESH_CLAMP_TASKS : NVK_MESH_ONLY_INDIRECT);
        if (has_task) {
            dispatch(task, indirect ? buf : NULL, 80);
            schedule(sched, NVK_MESH_SCAN);
        }
        dispatch(has_task ? mesh : solo, (has_task || indirect) ? buf : NULL, 32);
        dispatch(expand, buf, 32);
        vkCmdBeginRenderPass(c,
            &(VkRenderPassBeginInfo){VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = pass, .framebuffer = fb,
                .renderArea.extent = {SIDE, SIDE}, .clearValueCount = 1,
                .pClearValues = &(VkClearValue){.color.float32 = {0, 0, 0, 1}}},
            VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, gp);
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, 0);
        vkCmdBindIndexBuffer(c, buf, 4 * h->index_base, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexedIndirect(c, buf, 52, 1, 20);
        vkCmdEndRenderPass(c);
        vkCmdCopyImageToBuffer(c, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1,
            &(VkBufferImageCopy){.bufferOffset = READBACK,
                .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .imageExtent = {SIDE, SIDE, 1}});
        VK(vkEndCommandBuffer(c));
        VK(vkQueueSubmit(
            q, 1, &(VkSubmitInfo){VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c}, 0));
        VK(vkQueueWaitIdle(q));
        assert(h->first == 7 && h->task_count == has_task * count && h->mesh_dispatch[0] == count && !h->guard_tripped);
        assert(!memcmp(h->draw, (uint32_t[]){3 * count, 1, 0, 0, 0}, 20));
        assert(a[end] == 0xcdcdcdcd);
        if (count)
            assert(!memcmp(a + h->index_base, (uint32_t[]){0, 1, 2}, 12));
        else
            assert(a[h->index_base] == 0xcdcdcdcd);
        // 顶点 (4,4)、(28.25,4)、(4,28.25)。斜边不经过像素中心，整帧逐像素比对。
        unsigned colored = 0;
        for (i = 0; i < PIXELS; i++) {
            unsigned x = i % SIDE, y = i / SIDE;
            int on = count && x >= 4 && y >= 4 && x + y <= 31;
            if (a[READBACK / 4 + i] != (on ? 0xffff00ffu : 0xff000000u)) {
                fprintf(stderr, "pixel %u,%u got %08x, expected %s\n", x, y, a[READBACK / 4 + i], on ? "magenta" : "black");
                return 1;
            }
            colored += on;
        }
        printf("%s %s count=%u passed: %u magenta, %u black\n", has_task ? "TS+MS" : "MS", indirect ? "indirect" : "direct",
            count, colored, PIXELS - colored);
    }
    vkDestroyPipeline(d, gp, 0);
    vkDestroyPipeline(d, sched, 0);
    vkDestroyPipeline(d, task, 0);
    vkDestroyPipeline(d, mesh, 0);
    vkDestroyPipeline(d, solo, 0);
    vkDestroyPipeline(d, expand, 0);
    vkDestroyFramebuffer(d, fb, 0);
    vkDestroyRenderPass(d, pass, 0);
    vkDestroyImageView(d, view, 0);
    vkDestroyImage(d, img, 0);
    vkFreeMemory(d, imem, 0);
    vkUnmapMemory(d, mem);
    vkDestroyBuffer(d, buf, 0);
    vkFreeMemory(d, mem, 0);
    vkDestroyDescriptorPool(d, dp, 0);
    vkDestroyPipelineLayout(d, pl, 0);
    vkDestroyDescriptorSetLayout(d, l, 0);
    vkDestroyCommandPool(d, pool, 0);
    vkDestroyDevice(d, 0);
    vkDestroyInstance(instance, 0);
}
