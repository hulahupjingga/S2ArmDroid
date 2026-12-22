// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
#include "nvn_vk_program_result.h"
#include "../direct/jv.h"   // #1434 共用跨度 JSON（原内嵌实现）
#include "../direct/spirv_storage.h"
#include "../direct/spirv_gmem.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// 预编库已经在设备能力检查前降成逻辑寻址；现编在这里执行同一个严格转换。
// 只认没有任何游戏槽来源的只读哨兵，不能把写日志或其它未实现槽位当成池表。
static int pool_stage(struct fd_stage *st, const struct fd_binding *b) {
    if (!st || !st->spirv || b->slot >= 0 || b->count != 1) return -1;
    int raw = s2a_spirv_declares_cap(st->spirv, st->spirv_bytes, SpvCapabilityPhysicalStorageBufferAddresses);
    if (raw < 0) return -1;
    return s2a_spv_gmem(st->spirv, &st->spirv_bytes, (uint32_t)b->set, (uint32_t)b->binding, !raw);
}

static int fail(char *why, size_t n, const char *text) {
    if (why && n) snprintf(why, n, "%s", text);
    return -1;
}
static void nvn_vk_program_free_mesh_emu(struct fd_mesh_emu *m) {
    if (!m) return;
    free(m->vs.spirv); m->vs.spirv = NULL;
    free(m->task.spirv); m->task.spirv = NULL;
    free(m->mesh.spirv); m->mesh.spirv = NULL;
    free(m->vs.images); m->vs.images = NULL;
    free(m->task.images); m->task.images = NULL;
    free(m->mesh.images); m->mesh.images = NULL;
    memset(m, 0, sizeof *m);
}
static int b64_value(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

static int b64_decode(const char *text, size_t length, uint8_t **out, size_t *out_bytes) {
    while (length && text[length - 1] == '=') length--;
    if (!length || length % 4 == 1) return -1;
    uint8_t *bytes = malloc(length / 4 * 3 + 3);
    if (!bytes) return -1;
    size_t n = 0;
    uint32_t acc = 0, bits = 0;
    for (size_t i = 0; i < length; i++) {
        int v = b64_value(text[i]);
        if (v < 0) { free(bytes); return -1; }
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) { bits -= 8; bytes[n++] = (uint8_t)(acc >> bits); }
    }
    *out = bytes;
    *out_bytes = n;
    return 0;
}

// ---- 结果 JSON 的跨度扫描器 ----
// 结果里的 SPIR-V base64 单条就有 7–15 KB；通用 s2a_json 解析器把每个字符串解码进 256 B，
// 会拒绝这种合法结果。这里只做跨度扫描（字符串不复制），长字符串按原样交给 base64 解码。
int nvn_vk_program_graphics_stage_index(const char *name) {
    if (!name) return -1;
    if (!strcmp(name, "vs")) return 0;
    if (!strcmp(name, "fs")) return 1;
    if (!strcmp(name, "gs")) return 2;
    if (!strcmp(name, "tcs") || !strcmp(name, "ts")) return 3;   // NVN2 任务阶段复用 3 槽（stage_kind 区分）
    if (!strcmp(name, "tes") || !strcmp(name, "ms")) return 4;   // NVN2 网格阶段复用 4 槽
    if (!strcmp(name, "cs")) return 5;
    return -1;
}

static int compute_unique_fields(struct s2a_jv object);
static int compute_u32(struct s2a_jv v, uint32_t *out);

#include "nvn_vk_image_index.inc"

const struct fd_image_declaration *nvn_vk_image_declaration(struct fd_stage *stage, uint32_t set, uint32_t binding) {
    const struct image_slot *s = stage_image_slot(stage, set, binding);
    return s && s->decl.known ? &s->decl : NULL;
}

static int texture_classify(struct s2a_jv binding, struct fd_stage *stage,
                            struct fd_binding *out, char *why, size_t why_size) {
    struct s2a_jv source;
    char kind[32] = "";
    int has_source = !s2a_jv_obj_find(binding, "source", &source);
    if (has_source && s2a_jv_str(source, kind, sizeof kind)) return fail(why, why_size, "texture source invalid");
    if (has_source && strcmp(kind, "texture") && strcmp(kind, "buffer-texture"))
        return fail(why, why_size, "unknown texture source");
    const struct image_slot *slot = stage_image_slot(stage, (uint32_t)out->set, (uint32_t)out->binding);
    int actual = slot ? slot->sampled_buffer : -1;
    // 不堵门：SPIR-V 能证就以它为准（它就是要绑的描述符）；证不出（结果列了着色器没声明的描述符、同号多变量等）
    // 不拒整段程序，按 source 走，没有 source 就照合入前当普通纹理。
    if (actual < 0) actual = has_source && !strcmp(kind, "buffer-texture");
    out->texel_buffer = actual == 1;
    if (out->texel_buffer && out->count != 1) return fail(why, why_size, "buffer texture arrays are unsupported");
    return 0;
}

// 存储图像是不是缓冲贴图（imageBuffer，编译器 source = "buffer-image"，DirectGpuAccessor 按 SamplerType.TextureBuffer 出）。
//   同 texture_classify：SPIR-V 证得出就以它为准（它就是要绑的描述符：Dim=Buffer 要 STORAGE_TEXEL_BUFFER，否则 STORAGE_IMAGE），
//   证不出按 source；没有 source 的老结果照旧当普通存储图像。
static int image_classify(struct s2a_jv binding, struct fd_stage *stage,
                          struct fd_binding *out, char *why, size_t why_size) {
    struct s2a_jv source;
    char kind[32] = "";
    int has_source = !s2a_jv_obj_find(binding, "source", &source);
    if (has_source && s2a_jv_str(source, kind, sizeof kind)) return fail(why, why_size, "image source invalid");
    if (has_source && strcmp(kind, "image") && strcmp(kind, "buffer-image"))
        return fail(why, why_size, "unknown image source");
    const struct image_slot *slot = stage_image_slot(stage, (uint32_t)out->set, (uint32_t)out->binding);
    int actual = slot ? slot->storage_buffer : -1;
    if (actual < 0) actual = has_source && !strcmp(kind, "buffer-image");
    out->texel_buffer = actual > 0;   // 写法与 texture_classify 那行不同：libpack_tbuf_withdraw_test.py 按那一行做负控，锚点要唯一
    if (out->texel_buffer && out->count != 1) return fail(why, why_size, "buffer image arrays are unsupported");
    return 0;
}

// v1 句柄字来源 {"slot":0..15,"offset":0..65535[,"sid":bool][,"pair":{"slot","offset","sid"}]}（libpack_vk.c lp_uword_emit；iOS nvn_refl.h TEXU / SAMPU）
static int ubo_word_parse(struct s2a_jv o, struct fd_ubo_word *w) {
    struct s2a_jv f = { NULL, 0 }, pr = { NULL, 0 }; uint32_t v = 0; int b = 0;
    memset(w, 0, sizeof *w);
    if (compute_unique_fields(o)) return -1;
    if (s2a_jv_obj_find(o, "slot", &f) || s2a_jv_u32(f, &v) || v >= 16) return -1;
    w->slot = (uint8_t)v;
    if (s2a_jv_obj_find(o, "offset", &f) || s2a_jv_u32(f, &v) || v > 0xffff) return -1;
    w->offset = (uint16_t)v;
    if (!s2a_jv_obj_find(o, "sid", &f)) { if (s2a_jv_bool(f, &b)) return -1; w->sid = (uint8_t)(b != 0); }
    if (!s2a_jv_obj_find(o, "pair", &pr)) {
        if (compute_unique_fields(pr)) return -1;
        if (s2a_jv_obj_find(pr, "slot", &f) || s2a_jv_u32(f, &v) || v >= 16) return -1;
        w->pair_slot = (uint8_t)v;
        if (s2a_jv_obj_find(pr, "offset", &f) || s2a_jv_u32(f, &v) || v > 0xffff) return -1;
        w->pair_offset = (uint16_t)v;
        if (s2a_jv_obj_find(pr, "sid", &f) || s2a_jv_bool(f, &b)) return -1;
        w->pair_sid = (uint8_t)(b != 0); w->pair = 1;
    }
    return 0;
}
// texture 的 uboHandle / sampler（句柄在用户常量缓冲里，见 fd_binding.tex_ubo）。没有 uboHandle 返回 0、什么都不填
static int ubo_texture_parse(struct s2a_jv b, struct fd_binding *dst, char *why, size_t why_size) {
    struct s2a_jv u = { NULL, 0 }, sm = { NULL, 0 }, f = { NULL, 0 };
    int has_u = !s2a_jv_obj_find(b, "uboHandle", &u), has_s = !s2a_jv_obj_find(b, "sampler", &sm);
    // 现编结果（直连编译器 #1189）的平铺写法：uboSlot（NVN UBO 号 = cbuf − 3）+ uboOffset（组合句柄字的字节偏移），没有 slot。
    //   组合句柄一个字里低 20 位是贴图号、高 12 位是采样器号，所以采样器取同一个字（FD_SAMP_UBO，samp_u = tex_u；回放按 >> 20 取）
    struct s2a_jv us = { NULL, 0 }, uo = { NULL, 0 };
    if (!has_u && dst->kind == 2 && !s2a_jv_obj_find(b, "uboSlot", &us)) {   // 存储绑定也带 uboSlot（地址来源），只认贴图
        uint32_t sl = 0, off = 0;
        if (has_s) return fail(why, why_size, "texture uboSlot form takes no separate sampler object");
        if (dst->slot >= 0 || dst->count < 1) return fail(why, why_size, "texture uboSlot form needs no slot and a positive count");
        if (s2a_jv_u32(us, &sl) || sl >= 16) return fail(why, why_size, "texture uboSlot outside 0..15");
        if (s2a_jv_obj_find(b, "uboOffset", &uo) || s2a_jv_u32(uo, &off) || off > 0xffff || (off & 3)) return fail(why, why_size, "texture uboOffset missing / not a word offset");
        if ((uint64_t)off + (dst->count == 1 ? 4ull : 8ull * dst->count) > 0x10000ull) return fail(why, why_size, "texture uboOffset array exceeds 64 KiB");
        memset(&dst->tex_u, 0, sizeof dst->tex_u); dst->tex_u.slot = (uint8_t)sl; dst->tex_u.offset = (uint16_t)off;
        dst->tex_ubo = 1; dst->samp_src = FD_SAMP_UBO; dst->samp_u = dst->tex_u;
        return 0;
    }
    if (!has_u) return has_s ? fail(why, why_size, "texture sampler source without uboHandle") : 0;
    if (dst->kind != 2 || dst->slot >= 0 || dst->count != 1) return fail(why, why_size, "uboHandle only on a single texture without slot");
    if (ubo_word_parse(u, &dst->tex_u) || dst->tex_u.sid) return fail(why, why_size, "texture uboHandle invalid");
    dst->tex_ubo = 1; dst->samp_src = FD_SAMP_NONE;
    if (!has_s) return 0;
    char src[8] = ""; uint32_t v = 0;
    if (compute_unique_fields(sm) || s2a_jv_obj_find(sm, "source", &f) || s2a_jv_str(f, src, sizeof src)) return fail(why, why_size, "texture sampler source invalid");
    if (!strcmp(src, "ubo")) {
        if (s2a_jv_obj_find(sm, "handle", &f) || ubo_word_parse(f, &dst->samp_u)) return fail(why, why_size, "texture sampler handle invalid");
        dst->samp_src = FD_SAMP_UBO;
    } else if (!strcmp(src, "id")) {
        if (s2a_jv_obj_find(sm, "id", &f) || s2a_jv_u32(f, &v) || v > 0xffff) return fail(why, why_size, "texture sampler id invalid");
        dst->samp_src = FD_SAMP_ID; dst->samp_val = (uint16_t)v;
    } else if (!strcmp(src, "slot")) {
        if (s2a_jv_obj_find(sm, "slot", &f) || s2a_jv_u32(f, &v) || v >= 128) return fail(why, why_size, "texture sampler slot outside 0..127");
        dst->samp_src = FD_SAMP_SLOT; dst->samp_val = (uint16_t)v;
    } else return fail(why, why_size, "unknown texture sampler source");
    return 0;
}

static int parse_graphics(const uint8_t *bytes, size_t length, struct fd_program *out, int allow_vs_only, char *why, size_t why_size);
static int parse_binding_list(struct s2a_jv bindings, int v2, struct fd_stage *stages, struct fd_binding *list, int *count, int cap,
                              const char *what, const char *cap_note, char *why, size_t why_size);
static int parse_vertex_compute(struct s2a_jv vcs, int v2, struct fd_program *out, char *why, size_t why_size);
static int parse_mesh_emu(struct s2a_jv me, int v2, struct fd_program *out, char *why, size_t why_size);
static int compute_spirv(struct s2a_jv v, struct fd_stage *stage);
int nvn_vk_program_parse_graphics(const uint8_t *bytes, size_t length, struct fd_program *out, char *why, size_t why_size) {
    return parse_graphics(bytes, length, out, 0, why, why_size);
}
int nvn_vk_program_parse_graphics_stages(const uint8_t *bytes, size_t length, struct fd_program *out, int allow_vs_only, char *why, size_t why_size) {
    return parse_graphics(bytes, length, out, allow_vs_only, why, why_size);
}
static int parse_graphics(const uint8_t *bytes, size_t length, struct fd_program *out, int allow_vs_only, char *why, size_t why_size) {
    struct s2a_jv top = { (const char *)bytes, length };
    if (!s2a_jv_is_object(top)) return fail(why, why_size, "program result is not a JSON object");
    struct s2a_jv schema;
    if (s2a_jv_obj_find(top, "schema", &schema)) return fail(why, why_size, "result has no schema");
    char schema_text[32];
    if (compute_unique_fields(top) || s2a_jv_str(schema, schema_text, sizeof schema_text))
        return fail(why, why_size, "invalid result schema");
    int v2 = !strcmp(schema_text, "s2a-direct-program-v2");
    if (!v2 && strcmp(schema_text, "s2a-direct-program-v1"))
        return fail(why, why_size, "unknown result schema");
    struct s2a_jv content;
    if (s2a_jv_obj_find(top, "content", &content) || compute_unique_fields(content))
        return fail(why, why_size, "result content invalid or duplicate");
    if (v2) {
        struct s2a_jv contract; char text[40];
        if (s2a_jv_obj_find(content, "contract", &contract) || s2a_jv_str(contract, text, sizeof text) ||
            strcmp(text, "s2a-direct-program-content-v2")) return fail(why, why_size, "v2 content contract mismatch");
    }

    struct s2a_jv stages;
    if (s2a_jv_obj_find(content, "stages", &stages) || !s2a_jv_is_array(stages))
        return fail(why, why_size, "result has no stages array");
    int count = s2a_jv_arr_count(stages);
    if (count <= 0 || count > FD_MAX_STAGES) return fail(why, why_size, "result stage count outside 1..2");
    struct s2a_jv_it stages_it; s2a_jv_arr_begin(stages, &stages_it);   // 顺序取（见 jv.h s2a_jv_arr_next）
    for (int i = 0; i < count; i++) {
        struct s2a_jv st;
        if (s2a_jv_arr_next(&stages_it, &st) != 1 || compute_unique_fields(st)) return fail(why, why_size, "stage fields invalid or duplicate");
        struct s2a_jv name, spirv;
        char name_text[8];
        if (s2a_jv_obj_find(st, "stage", &name) || s2a_jv_str(name, name_text, sizeof name_text))
            return fail(why, why_size, "stage has no name");
        int idx = nvn_vk_program_graphics_stage_index(name_text);
        if (idx < 0) return fail(why, why_size, "stage name is not a supported NVN stage");
        if (out->stage[idx].present) return fail(why, why_size, "duplicate result stage");
        if (s2a_jv_obj_find(st, "spirv", &spirv) || !s2a_jv_is_string(spirv))
            return fail(why, why_size, "stage has no spirv");
        uint8_t *words = NULL; size_t word_bytes = 0;
        if (b64_decode(spirv.p + 1, spirv.n - 2, &words, &word_bytes))
            return fail(why, why_size, "spirv base64 is invalid");
        if (word_bytes < 20 || (word_bytes & 3u) || *(const uint32_t *)words != 0x07230203u) {
            free(words);
            return fail(why, why_size, "spirv module is invalid");
        }
        out->stage[idx].present = 1;
        out->stage[idx].stage_kind = !strcmp(name_text, "ts") ? FD_STAGE_KIND_TASK :
                                      !strcmp(name_text, "ms") ? FD_STAGE_KIND_MESH : FD_STAGE_KIND_NONE;
        out->stage[idx].spirv = words;
        out->stage[idx].spirv_bytes = word_bytes;
        struct s2a_jv mask;
        uint32_t mask_value = 0;
        if (!s2a_jv_obj_find(st, "attributeReadMask", &mask) && !s2a_jv_u32(mask, &mask_value))
            out->stage[idx].attr_mask = mask_value;
        // 两份读集均逐范围校验；缺字段 / null 是未知，不能当成不读。
        for (int variant = 0; variant < 2; variant++) {
            struct s2a_jv reads;
            const char *field = variant ? "c0ReadsStatic" : "c0Reads";
            if (s2a_jv_obj_find(st, field, &reads)) continue;
            if (variant) out->stage[idx].binst_static_present = 1;
            if (s2a_jv_is_null(reads)) continue;
            int rn = s2a_jv_arr_count(reads), hit = 0;
            if (rn < 0) return fail(why, why_size, "stage c0 reads must be an array or null");
            struct s2a_jv_it reads_it; s2a_jv_arr_begin(reads, &reads_it);   // 顺序取（见 jv.h s2a_jv_arr_next）
            for (int r = 0; r < rn; r++) {
                struct s2a_jv pair, off, size; uint32_t o = 0, z = 0;
                if (s2a_jv_arr_next(&reads_it, &pair) != 1 || s2a_jv_arr_count(pair) != 2 || s2a_jv_arr_item(pair, 0, &off) ||
                    s2a_jv_arr_item(pair, 1, &size) || compute_u32(off, &o) || compute_u32(size, &z) || !z)
                    return fail(why, why_size, "stage c0 read range is invalid");
                if ((uint64_t)o < FD_C0_BASE_INSTANCE + 4 && (uint64_t)o + z > FD_C0_BASE_INSTANCE) hit = 1;
            }
            if (variant) out->stage[idx].binst_unread_static = !hit;
            else out->stage[idx].binst_unread = !hit;
        }
        // 片元着色器的输出映射（每个颜色目标 4 位、RGBA 各 1 位）：在阶段的 info 里；读不到 = 全 1（不屏蔽）
        out->stage[idx].fragment_output_map = 0xffffffffu;
        { struct s2a_jv info = { NULL, 0 }, om = { NULL, 0 }; uint32_t om_v = 0;
          if (!s2a_jv_obj_find(st, "info", &info) && s2a_jv_is_object(info) && !s2a_jv_obj_find(info, "fragmentOutputMap", &om) && !s2a_jv_u32(om, &om_v))
              out->stage[idx].fragment_output_map = om_v; }
    }

    struct s2a_jv bindings;
    if (!s2a_jv_obj_find(content, "bindings", &bindings) && s2a_jv_is_array(bindings)) {
        int rc = parse_binding_list(bindings, v2, out->stage, out->bindings, &out->binding_count, FD_MAX_BINDINGS,
                                    "program", "support 1 + 3x(18+32+64+16)", why, why_size);
        if (rc) return rc;
    }

    out->support_bytes = SUPPORT_DEFAULT_BYTES;
    struct s2a_jv support;
    if (!s2a_jv_obj_find(content, "supportLayout", &support) && s2a_jv_is_object(support)) {
        struct s2a_jv required;
        uint32_t required_v = 0;
        if (!s2a_jv_obj_find(support, "requiredSize", &required) && !s2a_jv_u32(required, &required_v) && required_v)
            out->support_bytes = required_v;
    }
    if (out->support_bytes < SUPPORT_DEFAULT_BYTES) return fail(why, why_size, "support layout is smaller than the compiler layout");
    // 程序形状：普通图形程序必须从顶点开始（可只有顶点）；NVN2 任务 / 网格程序以网格阶段（4 槽，stage_kind = mesh）为必需，
    //   任务阶段（3 槽）可选，片元阶段可选；不可与顶点 / 几何 / 细分混在同一程序。
    const int is_mesh = out->stage[4].present && out->stage[4].stage_kind == FD_STAGE_KIND_MESH;
    if (out->stage[3].present && out->stage[3].stage_kind == FD_STAGE_KIND_TASK && !is_mesh)
        return fail(why, why_size, "task stage requires a mesh stage");
    if (is_mesh) {
        if (out->stage[0].present || out->stage[2].present)
            return fail(why, why_size, "mesh program has a vertex or geometry stage");
        if (out->stage[3].present && out->stage[3].stage_kind != FD_STAGE_KIND_TASK)
            return fail(why, why_size, "mesh program has a non-task stage in slot 3");
    } else {
        if ((out->stage[3].present && out->stage[3].stage_kind == FD_STAGE_KIND_TASK) ||
            (out->stage[4].present && out->stage[4].stage_kind == FD_STAGE_KIND_MESH))
            return fail(why, why_size, "mesh stage without mesh program");
        if (!out->stage[0].present) return fail(why, why_size, "program has no vertex stage");
        if (!out->stage[1].present && !allow_vs_only) return fail(why, why_size, "program is not a vs+fs program");
    }
    // 任务 / 网格计算仿真（设备没有 VK_EXT_mesh_shader 时用）：可选节；有就严格校验，不用到坏模块。
    { struct s2a_jv memu;
      if (!s2a_jv_obj_find(content, "meshEmu", &memu)) {
          if (!is_mesh) return fail(why, why_size, "meshEmu on a non-mesh program");
          int rc = parse_mesh_emu(memu, v2, out, why, why_size);
          if (rc) return rc;
          if (out->mesh_emu.has_task != (out->stage[3].present && out->stage[3].stage_kind == FD_STAGE_KIND_TASK))
              return fail(why, why_size, "meshEmu.hasTask does not match the task stage");
      } }
    // 顶点存储拆分（直连编译器在宿主没有 vertexPipelineStoresAndAtomics 时出）：stages 里的 vs 是去写版，写存储的那部分在 vertexCompute 里，
    //   回放在这笔绘制之前派发。这一节缺字段 / 号越界 / 绑定撞保留位整份拒收（具名）：不能只拿去写版照画——存储缓冲没人写，是静默画错
    { struct s2a_jv vcs;
      if (!s2a_jv_obj_find(content, "vertexCompute", &vcs)) return parse_vertex_compute(vcs, v2, out, why, why_size); }
    return 0;
}


// 一张绑定表（顶层 bindings 与 vertexCompute.bindings 共用同一份写法、同一套种类与字段校验）。list / *count：写到哪里；cap：容量，
//   越过准确失败（what / cap_note 进原因）；stages：texture_classify / image_classify 按绑定的阶段下标取 SPIR-V 做证明
//   （vertexCompute 传的是它自己的计算版，放在顶点下标 0）
static int parse_binding_list(struct s2a_jv bindings, int v2, struct fd_stage *stages, struct fd_binding *list, int *count, int cap,
                              const char *what, const char *cap_note, char *why, size_t why_size) {
    int n = s2a_jv_arr_count(bindings);
    struct s2a_jv_it bindings_it; s2a_jv_arr_begin(bindings, &bindings_it);   // 顺序取（见 jv.h s2a_jv_arr_next）
    for (int i = 0; i < n; i++) {
        struct s2a_jv b;
        if (s2a_jv_arr_next(&bindings_it, &b) != 1 || compute_unique_fields(b)) return fail(why, why_size, "binding fields invalid or duplicate");
        // 所有跨度先初始化：查找失败时绝不读未初始化的 p/n（旧代码对 "slot" 忽略了 s2a_jv_obj_find
        // 的结果，没 slot 的 support binding 会拿栈垃圾当跨度，是可疑的 SIGSEGV 来源）。
        struct s2a_jv kind = { NULL, 0 }, stage = { NULL, 0 }, set = { NULL, 0 }, binding = { NULL, 0 },
                  slot = { NULL, 0 };
        char kind_text[16], stage_text[8];
        if (s2a_jv_obj_find(b, "kind", &kind) || s2a_jv_str(kind, kind_text, sizeof kind_text)) return fail(why, why_size, "binding kind missing");
        uint32_t set_v = 0, binding_v = 0, slot_v = 0;
        if (s2a_jv_obj_find(b, "set", &set) || s2a_jv_u32(set, &set_v) || set_v > 3) return fail(why, why_size, "binding set outside 0..3");
        if (s2a_jv_obj_find(b, "binding", &binding) || s2a_jv_u32(binding, &binding_v) || binding_v > 0x7fffffffu)
            return fail(why, why_size, "binding without binding");
        // slot 可以合法省略（support/storage 等没有 guest 槽位）；省略是“没有”，不是槽 0。
        // 写了但不是无符号整数则明确拒绝，不静默当省略。
        int has_slot = 0;
        if (!s2a_jv_obj_find(b, "slot", &slot)) {
            if (s2a_jv_u32(slot, &slot_v) || slot_v > INT32_MAX) return fail(why, why_size, "binding slot is not an unsigned integer");
            has_slot = 1;
        }
        if (*count >= cap) {
            // F1：超出容量**准确失败**，绝不静默截断。旧写法把循环条件写成
            // `i < n && binding_count < FD_MAX_BINDINGS`：第 17 条起不解析、不报错，画面上只表现为
            // 少绑一个资源（错阴影 / 缺贴图），没有红行，是这类问题里最难查的一种。
            // 守卫必须放在取 dst 之前——`dst = &list[count]` 在 count==cap 时已经越界，
            // 紧随其后的 memset 会改写结构体里 binding_count 本身（复现过：17 条 → count 变 1）。
            // FD_MAX_BINDINGS 现在是 producer 合同上限（support 1 + vs/fs/gs 各 18+32+64+16 = 391）：
            // 越过它就是结果损坏/合同被违反，不是“再把数组调大”能掩盖的事。
            char msg[224];
            snprintf(msg, sizeof msg,
                     "%s declares %d bindings, cap is %d: refusing to drop bindings "
                     "(cap is the contract maximum: %s; more means a corrupt result)",
                     what, n, cap, cap_note);
            return fail(why, why_size, msg);
        }

        struct fd_binding *dst = &list[*count];
        memset(dst, 0, sizeof *dst);
        dst->set = (int)set_v; dst->binding = (int)binding_v;
        dst->slot = has_slot ? (int)slot_v : -1;   // -1：反射没有 guest 槽位
        if (!strcmp(kind_text, "support") || !strcmp(kind_text, "uniform")) dst->kind = 0;
        else if (!strcmp(kind_text, "storage")) dst->kind = 1;
        else if (!strcmp(kind_text, "texture")) dst->kind = 2;
        else if (!strcmp(kind_text, "framebuffer")) { dst->kind = 2; dst->fb_color = 1; }   // 高级混合的目标快照（见 fb_color）
        else if (!strcmp(kind_text, "image")) dst->kind = 3;
        else if (!strcmp(kind_text, "poolMark")) dst->kind = 5;   // 整池贴图已读标记（编译器 S2APoolReadMark）：没有客体来源，回放绑自持的那块
        else if (!strcmp(kind_text, "mesh")) dst->kind = 6;     // 任务 / 网格绘制参数缓冲（DirectMeshStage）：回放逐笔绑 NVN_RB_MESH
        else if (!strcmp(kind_text, "meshExchange")) dst->kind = 7;   // 任务 / 网格计算仿真交换缓冲：回放绑 NVN_RB_MESH_XO
        else return fail(why, why_size, "unknown binding kind");
        for (int j = 0; j < *count; ++j)
            if (list[j].set == dst->set && list[j].binding == dst->binding)
                return fail(why, why_size, "duplicate descriptor binding");
        if (!s2a_jv_obj_find(b, "stage", &stage) && !s2a_jv_str(stage, stage_text, sizeof stage_text))
            snprintf(dst->stage, sizeof dst->stage, "%s", stage_text);
        { struct s2a_jv pool = { NULL, 0 }; char pool_text[16];
          if (!s2a_jv_obj_find(b, "pool", &pool)) {
              // 整池数组（编译器 ResolvePoolSlots）：按池编号读整个 NVN 贴图池 / 采样器池。只认 v2 的贴图绑定，不能同时带任何槽位来源；
              //   count 是池长，上限 65534（布局项 count 16 位，还要一项表尾 dummy）。形状不对整份拒，不退化成「从槽 0 起的数组」
              struct s2a_jv cnt = { NULL, 0 }, tmp; uint32_t cnt_v = 0;
              const int stage_idx = nvn_vk_program_graphics_stage_index(dst->stage);
              const int is_buf = !s2a_jv_str(pool, pool_text, sizeof pool_text) && !strcmp(pool_text, "buffer-texture");
              if (s2a_jv_str(pool, pool_text, sizeof pool_text) || (!is_buf && strcmp(pool_text, "texture") && strcmp(pool_text, "sampler")) ||
                  !v2 || dst->kind != 2 || has_slot || !s2a_jv_obj_find(b, "samp_slot", &tmp) || !s2a_jv_obj_find(b, "constSampler", &tmp) ||
                  !s2a_jv_obj_find(b, "uboSlot", &tmp) || s2a_jv_obj_find(b, "count", &cnt) || s2a_jv_u32(cnt, &cnt_v) || cnt_v < 2 || cnt_v > 0xfffe ||
                  stage_idx < 0 || stage_idx > 4)   // 只认图形阶段（计算分发不建池快照）
                  return fail(why, why_size, "invalid pool array binding");
              if (is_buf) {
                  // 整池纹素缓冲（NVN_RB_TEXP，描述符 UNIFORM_TEXEL_BUFFER）：SPIR-V 必须确实声明 Dim=Buffer 采样图；
                  //   浮点类由编译器浮点声明固定，回放池快照只把浮点类缓冲贴图项绑成真实缓冲视图，其余项用零缓冲。
                  const struct image_slot *slot = stage_image_slot(&stages[stage_idx], set_v, binding_v);
                  if (!slot || slot->sampled_buffer != 1)
                      return fail(why, why_size, "buffer pool array requires a Buffer-dim image declaration");
                  dst->texel_buffer = 1;
              }
              dst->pool = (uint8_t)(!strcmp(pool_text, "sampler") ? 2 : 1);
              dst->count = (uint16_t)cnt_v;
              dst->stage_idx = (int8_t)stage_idx;
              dst->tex_slot = -1; dst->samp_slot = -1;
              (*count)++;
              continue;
          } }
        if (dst->fb_color) {   // 目标快照：只认片元阶段的单张、没有任何客体来源字段；形状不对整份拒
            struct s2a_jv cnt = { NULL, 0 }, tmp; uint32_t cnt_v = 1;
            if (has_slot || strcmp(dst->stage, "fs") || (!s2a_jv_obj_find(b, "count", &cnt) && (s2a_jv_u32(cnt, &cnt_v) || cnt_v != 1)) ||
                !s2a_jv_obj_find(b, "samp_slot", &tmp) || !s2a_jv_obj_find(b, "constSampler", &tmp) || !s2a_jv_obj_find(b, "uboSlot", &tmp) ||
                !s2a_jv_obj_find(b, "uboHandle", &tmp))
                return fail(why, why_size, "invalid framebuffer binding");
            dst->count = 1; dst->stage_idx = (int8_t)nvn_vk_program_graphics_stage_index(dst->stage);
            dst->tex_slot = -1; dst->samp_slot = -1; dst->texel_buffer = 0;   // 普通 2D 采样贴图（翻译器 s2a_fb_color）
            (*count)++;
            continue;
        }
        dst->count = 1;
        { struct s2a_jv cnt = { NULL, 0 }; uint32_t cnt_v = 0;
          if (!s2a_jv_obj_find(b, "count", &cnt)) {
              if (s2a_jv_u32(cnt, &cnt_v) || !cnt_v) return fail(why, why_size, "binding count is not a positive unsigned integer");
              if (cnt_v > FD_MAX_ARRAY_ELEMENTS) {
                  if (why && why_size) snprintf(why, why_size, "stage %s descriptor array length=%u exceeds %u", dst->stage[0] ? dst->stage : "unknown", cnt_v, FD_MAX_ARRAY_ELEMENTS);
                  return NVK_PROGRAM_ARRAY_UNSUPPORTED;
              }
              dst->count = (uint16_t)cnt_v;
          } }
        // 一次算好逐笔要用的派生值（原来每笔都要重做 strcmp 和槽位换算）。
        dst->stage_idx = (int8_t)nvn_vk_program_graphics_stage_index(dst->stage);
        dst->is_support = (uint8_t)(dst->kind == 0 && !strcmp(dst->stage, "program"));
        dst->ubo_slot = (int16_t)(dst->slot >= 3 ? dst->slot - 3 : 0);
        dst->tex_slot = -1; dst->samp_slot = -1;
        if (dst->kind == 6) {   // 任务 / 网格参数缓冲：v2、单描述符、没有客体槽位，stage 必须是 ts / ms
            if (!v2 || dst->count != 1 || has_slot || dst->slot >= 0 ||
                (strcmp(dst->stage, "ts") && strcmp(dst->stage, "ms")) ||
                (dst->stage_idx != 3 && dst->stage_idx != 4) ||
                (dst->stage_idx == 3 && strcmp(dst->stage, "ts")) ||
                (dst->stage_idx == 4 && strcmp(dst->stage, "ms")))
                return fail(why, why_size, "invalid mesh binding");
            (*count)++;
            continue;
        }
        if (dst->kind == 7) {   // 任务 / 网格计算仿真交换缓冲：v2、单描述符、没有客体槽位，stage 必须是 vs / ts / ms
            if (!v2 || dst->count != 1 || has_slot || dst->slot >= 0 ||
                (strcmp(dst->stage, "vs") && strcmp(dst->stage, "ts") && strcmp(dst->stage, "ms")) ||
                (dst->stage_idx != 0 && dst->stage_idx != 3 && dst->stage_idx != 4) ||
                (dst->stage_idx == 0 && strcmp(dst->stage, "vs")) ||
                (dst->stage_idx == 3 && strcmp(dst->stage, "ts")) ||
                (dst->stage_idx == 4 && strcmp(dst->stage, "ms")))
                return fail(why, why_size, "invalid meshExchange binding");
            (*count)++;
            continue;
        }
        if (ubo_texture_parse(b, dst, why, why_size)) return -1;
        struct s2a_jv samp = { NULL, 0 }, csamp = { NULL, 0 }; uint32_t samp_v = 0, csamp_v = 0;
        int has_samp = !s2a_jv_obj_find(b, "samp_slot", &samp);
        int has_csamp = !s2a_jv_obj_find(b, "constSampler", &csamp);
        if (has_csamp) {
            // #1594：类型 3 句柄，采样器是着色器里的立即数采样器池下标 constSampler（0..4095，句柄高 12 位的范围；下标 0 是真下标）。
            //   采样器来源记成 FD_SAMP_ID / samp_val，samp_pool = 1（池下标，回放要加采样器池起点），
            //   不进 samp_slot（那是 c2 采样器表的槽）、也不是「取同字高位」。贴图字有两种来源，都只认 v2 的单个贴图：
            //     * c2 分离贴图表（片 2）：slot 90..344 偶 → 分离贴图槽 128 + k，没有 UBO 来源；
            //     * 游戏 UBO（片 3）：平铺的 uboSlot / uboOffset（ubo_texture_parse 已保证没有 slot、没有 sampler 对象），贴图字在 tex_u 处；
            //       uboHandle 对象写法（离线库那一套，采样器另有 sampler 对象）不接。
            //   缺来源 / 奇字 / 表外 / 数组 / 同时给 samp_slot 或 uboHandle / 不是贴图：一律拒，
            //   不退化成只填贴图来源（平铺 UBO 的默认是「采样器取同一个字的高 12 位」，那里不是采样器号，会静默绑错）。
            struct s2a_jv uh = { NULL, 0 };
            int ubo_flat = dst->tex_ubo && s2a_jv_obj_find(b, "uboHandle", &uh);   // 找不到 uboHandle = 平铺写法
            int c2_form = !dst->tex_ubo && dst->slot >= 90 && dst->slot < 346 && !(dst->slot & 1);
            if (!v2 || dst->kind != 2 || has_samp || s2a_jv_u32(csamp, &csamp_v) || csamp_v > 4095 ||
                dst->count != 1 || !(c2_form || ubo_flat))
                return fail(why, why_size, "invalid constant sampler source");
            if (c2_form) dst->tex_slot = (int16_t)(128 + (dst->slot - 90) / 2);
            else memset(&dst->samp_u, 0, sizeof dst->samp_u);   // 平铺写法把采样器字默认成贴图字本身；常量采样器不读任何字
            dst->samp_src = FD_SAMP_ID; dst->samp_val = (uint16_t)csamp_v; dst->samp_pool = 1;
        } else if (has_samp) {
            if (!v2 || dst->kind != 2 || s2a_jv_u32(samp, &samp_v) || samp_v >= 128 ||
                dst->count != 1 || dst->slot < 90 || dst->slot >= 346 || (dst->slot & 1))
                return fail(why, why_size, "invalid separate sampler source");
            dst->tex_slot = (int16_t)(128 + (dst->slot - 90) / 2);
            dst->samp_slot = (int16_t)samp_v;
        } else if (dst->kind == 2 && dst->slot >= 8 && dst->slot < 72 && !(dst->slot & 1)) {
            dst->tex_slot = (int16_t)((dst->slot - 8) / 2);
        } else if (dst->kind == 2 && dst->count == 1 && dst->slot >= 72 && dst->slot < 88 && !(dst->slot & 1)) {
            // c2 图像表字 72..86 同组合槽 32..39，回放按 iOS tex_slot_h 取有效句柄。
            dst->tex_slot = (int16_t)(32 + (dst->slot - 72) / 2);
        } else if (dst->kind == 2 && dst->count == 1 && dst->slot >= 90 && dst->slot < 346 && !(dst->slot & 1)) {
            // 立即句柄直接读 c2 分离贴图表的字（无分离采样器：取尺寸 / texelFetch，采样器取同字高位，同组合槽）：分离贴图槽 128 + k
            dst->tex_slot = (int16_t)(128 + (dst->slot - 90) / 2);
        } else if (v2 && dst->kind == 2 && !dst->tex_ubo && !(dst->count > 1 && dst->slot == 0)) {
            return fail(why, why_size, "invalid texture source");
        }
        // 存储图像（#999）：句柄字在 c2 图像句柄表 72..86（偶），NVN 图像槽 = (字 − 72) / 2，放进 tex_slot（同计算阶段，见 parse_compute）；
        //   回放按这一阶段 BindImage 的槽取（rp_draw NVN_RB_IMG）。表外 / 奇字 / 数组 / 没有字不填，保持 -1：layout_ent 具名拒（binding_kind_3_slot_N），不猜槽位。
        if (dst->kind == 3 && dst->count == 1 && dst->slot >= 72 && dst->slot < 88 && !(dst->slot & 1))
            dst->tex_slot = (int16_t)((dst->slot - 72) / 2);
        if (dst->kind == 2 && texture_classify(b,
                dst->stage_idx >= 0 && dst->stage_idx < FD_MAX_STAGES ? &stages[dst->stage_idx] : NULL,
                dst, why, why_size)) return -1;
        if (dst->kind == 3 && image_classify(b,
                dst->stage_idx >= 0 && dst->stage_idx < FD_MAX_STAGES ? &stages[dst->stage_idx] : NULL,
                dst, why, why_size)) return -1;
        if (dst->kind == 1) {
            // Storage buffer address provenance. These fields are optional for
            // older results; a missing mapping stays explicit and the runtime
            // reports the unsupported combination instead of guessing a slot.
            struct s2a_jv f = { NULL, 0 };
            uint32_t cb_slot = 0, cb_off = 0, nvn = 0, ubo_ptr = 0, ubo_slot = 0, ubo_off = 0;
            int has_cb_slot = 0, has_cb_off = 0, has_nvn = 0, has_ubo_ptr = 0;
            int has_ubo_slot = 0, has_ubo_off = 0, rw = 0, has_rw = 0;
            uint32_t push_slot = 0, push_off = 0; int has_push_slot = 0, has_push_off = 0;
            if (!s2a_jv_obj_find(b, "cbSlot", &f)) {
                if (s2a_jv_u32(f, &cb_slot)) return fail(why, why_size, "storage cbSlot is not an unsigned integer");
                has_cb_slot = 1;
            }
            if (!s2a_jv_obj_find(b, "cbOffset", &f)) {
                if (s2a_jv_u32(f, &cb_off)) return fail(why, why_size, "storage cbOffset is not an unsigned integer");
                has_cb_off = 1;
            }
            if (!s2a_jv_obj_find(b, "nvnSlot", &f)) {
                if (s2a_jv_u32(f, &nvn) || nvn >= 16) return fail(why, why_size, "storage nvnSlot is outside 0..15");
                has_nvn = 1;
            }
            if (!s2a_jv_obj_find(b, "uboPtr", &f)) {
                if (s2a_jv_u32(f, &ubo_ptr)) return fail(why, why_size, "storage uboPtr is not an unsigned integer");
                has_ubo_ptr = 1;
            }
            if (!s2a_jv_obj_find(b, "uboSlot", &f)) {
                if (s2a_jv_u32(f, &ubo_slot)) return fail(why, why_size, "storage uboSlot is not an unsigned integer");
                has_ubo_slot = 1;
            }
            if (!s2a_jv_obj_find(b, "uboOffset", &f)) {
                if (s2a_jv_u32(f, &ubo_off)) return fail(why, why_size, "storage uboOffset is not an unsigned integer");
                has_ubo_off = 1;
            }
            if (!s2a_jv_obj_find(b, "pushSlot", &f)) {
                if (s2a_jv_u32(f, &push_slot)) return fail(why, why_size, "storage pushSlot is not an unsigned integer");
                has_push_slot = 1;
            }
            if (!s2a_jv_obj_find(b, "pushOffset", &f)) {
                if (s2a_jv_u32(f, &push_off)) return fail(why, why_size, "storage pushOffset is not an unsigned integer");
                has_push_off = 1;
            }
            if (!s2a_jv_obj_find(b, "rw", &f)) {
                if (s2a_jv_bool(f, &rw)) return fail(why, why_size, "storage rw is not a boolean");
                has_rw = 1;
            }
            if (!has_rw) return fail(why, why_size, "storage rw fact is missing");
            dst->storage_cb_slot = has_cb_slot ? (int32_t)cb_slot : -1;
            dst->storage_cb_offset = has_cb_off ? (int32_t)cb_off : -1;
            dst->storage_writable = (uint8_t)rw;
            if (has_cb_slot && cb_slot == 255) {   // 内存池哨兵（编译器 SbCbSlot 0xff）：偏移 0 = 池表 + 数据（物理指针在这里降成表内偏移），偏移 4 = 写日志位图（可写）
                if (!has_cb_off || has_nvn || has_ubo_ptr || has_ubo_slot || has_ubo_off || has_push_slot || has_push_off ||
                    dst->stage_idx < 0 || dst->stage_idx >= FD_MAX_STAGES)
                    return fail(why, why_size, "unsupported graphics pool operation");
                if (cb_off == 0) {
                    if (pool_stage(&stages[dst->stage_idx], dst))
                        return fail(why, why_size, "unsupported graphics pool operation");
                    dst->storage_kind = NVK_STORAGE_GMEM;
                } else if (cb_off == 4 && rw) {
                    dst->storage_kind = NVK_STORAGE_GMEM_LOG;
                } else {
                    return fail(why, why_size, "unsupported graphics pool operation");
                }
            } else if (has_nvn) {
                dst->storage_kind = 1;
                dst->storage_slot = (int8_t)nvn;
            } else if (has_ubo_slot) {
                if (ubo_slot >= 16 || !has_ubo_off)
                    return fail(why, why_size, "storage UBO slot/offset mapping is incomplete");
                dst->storage_kind = 2;
                dst->storage_slot = (int8_t)ubo_slot;
                dst->storage_cb_offset = (int32_t)ubo_off;
            } else if (has_ubo_ptr) {
                dst->storage_kind = 3;
                dst->storage_slot = ubo_ptr < 16 ? (int8_t)ubo_ptr : -1;
            } else if (has_push_slot || has_push_off) {
                // NVN2 推常量槽 k（c[24 + k]）里的 {地址, 大小}：槽 0..7、偏移 4 字节对齐且地址 8 字节落在 256 字节槽内，cbSlot / cbOffset 必须与之一致
                if (!has_push_slot || !has_push_off || push_slot >= 8 || (push_off & 3) || push_off + 8 > 256 ||
                    (has_cb_slot && cb_slot != 24 + push_slot) || (has_cb_off && cb_off != push_off))
                    return fail(why, why_size, "storage push slot/offset mapping is invalid");
                dst->storage_kind = 4;
                dst->storage_slot = (int8_t)push_slot;
                dst->storage_cb_offset = (int32_t)push_off;
            }
        }
        (*count)++;
    }
    return 0;
}

// 计算版 SPIR-V 的两条事实：唯一入口是 GLCompute，它的 LocalSize（x, y, z，字面量；LocalSizeId 不认）；全部描述符变量
//   （存储类 UniformConstant 0 / Uniform 2 / StorageBuffer 12）的 (set, binding)，变量缺任一修饰就认不全。返回 NULL = 读全，否则是拒收原因。
//   另给 *atomic：有没有原子指令（OpAtomicLoad 227 … OpAtomicXor 242、OpAtomicFAddEXT 6035；非存储缓冲的原子也算，从严）。
//   操作码 / 枚举值：OpEntryPoint 15、OpExecutionMode 16、OpDecorate 71、OpVariable 59；ExecutionModel GLCompute 5；ExecutionMode LocalSize 17 / LocalSizeId 38；
//   Decoration Binding 33 / DescriptorSet 34（spirv_cross/spirv.h）
static const char *vc_spirv_facts(const uint8_t *p, size_t size, uint32_t local[3], uint32_t (*desc)[2], int *ndesc, int cap, int *atomic) {
    *ndesc = 0; *atomic = 0; local[0] = local[1] = local[2] = 0;
    if (!p || size < 20 || (size & 3u) || s2a_spv_word(p) != 0x07230203u) return "vertexCompute SPIR-V header is invalid";
    const uint32_t bound = s2a_spv_word(p + 12);
    if (!bound || bound > (1u << 20)) return "vertexCompute SPIR-V id bound is invalid";
    struct vid { uint32_t set, binding; uint8_t has_set, has_binding, var; };
    struct vid *ids = calloc(bound, sizeof *ids);
    if (!ids) return "vertexCompute SPIR-V scan allocation failed";
    const char *bad = NULL;
    uint32_t entry = 0; int entries = 0, has_local = 0;
    const size_t words = size / 4;
    for (size_t pos = 5; pos < words && !bad;) {
        const uint32_t opword = s2a_spv_word(p + 4 * pos), count = opword >> 16, op = opword & 65535u;
        if (!count || count > words - pos) { bad = "vertexCompute SPIR-V instruction stream is truncated"; break; }
        const uint8_t *q = p + 4 * pos;
        if (op == 15 && count >= 3) {
            entries++; entry = s2a_spv_word(q + 8);
            if (s2a_spv_word(q + 4) != 5) bad = "vertexCompute SPIR-V entry point is not GLCompute";
        } else if (op == 16 && count >= 3) {
            const uint32_t mode = s2a_spv_word(q + 8);
            if (mode == 38) bad = "vertexCompute SPIR-V uses LocalSizeId";
            else if (mode == 17) {
                if (count < 6 || has_local) bad = "vertexCompute SPIR-V LocalSize is malformed or repeated";
                else { local[0] = s2a_spv_word(q + 12); local[1] = s2a_spv_word(q + 16); local[2] = s2a_spv_word(q + 20); has_local = 1;
                       if (s2a_spv_word(q + 4) != entry && entry) bad = "vertexCompute SPIR-V LocalSize is not on the entry point"; }
            }
        } else if (op == 71 && count >= 4) {
            const uint32_t id = s2a_spv_word(q + 4), dec = s2a_spv_word(q + 8), value = s2a_spv_word(q + 12);
            if (id && id < bound) {
                if (dec == 34) { ids[id].has_set = 1; ids[id].set = value; }
                if (dec == 33) { ids[id].has_binding = 1; ids[id].binding = value; }
            }
        } else if (op == 59 && count >= 4) {
            const uint32_t id = s2a_spv_word(q + 8), storage = s2a_spv_word(q + 12);
            if (id && id < bound && (storage == 0 || storage == 2 || storage == 12)) ids[id].var = 1;
        }
        if ((op >= 227 && op <= 242) || op == 6035) *atomic = 1;
        pos += count;
    }
    if (!bad && entries != 1) bad = "vertexCompute SPIR-V must have exactly one entry point";
    if (!bad && !has_local) bad = "vertexCompute SPIR-V has no LocalSize";
    if (!bad && (!local[0] || !local[1] || local[2] != 1)) bad = "vertexCompute SPIR-V LocalSize must be x>0, y>0, z=1";
    for (uint32_t id = 1; id < bound && !bad; id++) {
        if (!ids[id].var) continue;
        if (!ids[id].has_set || !ids[id].has_binding) { bad = "vertexCompute SPIR-V descriptor variable lacks set/binding"; break; }
        if (*ndesc == cap) { bad = "vertexCompute SPIR-V declares too many descriptors"; break; }
        desc[*ndesc][0] = ids[id].set; desc[*ndesc][1] = ids[id].binding; (*ndesc)++;
    }
    free(ids);
    return bad;
}

// 字段名全在 known 里（vertexCompute 是新合同：不认识的字段可能带着回放不懂的语义，整份拒，不忽略）。1 = 都认识
static int vc_fields_known(struct s2a_jv object, const char *const *known, int nknown) {
    const char *q = object.p + 1, *end = object.p + object.n - 1;
    while ((q = s2a_jv_ws(q, end)) < end) {
        const char *key_end, *value_end; char key[64];
        if (s2a_jv_scan(q, end, &key_end)) return 0;
        struct s2a_jv k = {q, (size_t)(key_end - q)};
        if (s2a_jv_str(k, key, sizeof key)) return 0;
        int hit = 0;
        for (int i = 0; i < nknown; i++) if (!strcmp(key, known[i])) hit = 1;
        if (!hit) return 0;
        q = s2a_jv_ws(key_end, end);
        if (q >= end || *q != ':' || s2a_jv_scan(q + 1, end, &value_end)) return 0;
        q = s2a_jv_ws(value_end, end);
        if (q < end && *q == ',') q++;
    }
    return 1;
}

// content.meshEmu（直连编译器 DirectShaderCompiler.WriteContent）：任务 / 网格计算仿真产物。SPIR-V 1.3 GLCompute / Vertex；
//   hasTask 与阶段 3 的 task 一致；绑定表只认 kind 7（meshExchange），且不能与顶层绑定撞 set / binding。
static int parse_mesh_emu(struct s2a_jv me, int v2, struct fd_program *out, char *why, size_t why_size) {
    static const char *const known[] = { "vs", "task", "mesh", "payloadWords", "maxVertices", "maxPrimitives", "recordWords",
                                         "sharedBytes", "hasTask", "primitiveAttributes", "bindings" };
    struct fd_mesh_emu tmp; memset(&tmp, 0, sizeof tmp);
    struct s2a_jv v = { NULL, 0 }, bindings = { NULL, 0 };
    int b = 0;
#define ME_FAIL(msg) do { nvn_vk_program_free_mesh_emu(&tmp); return fail(why, why_size, msg); } while (0)
    if (!v2 || compute_unique_fields(me) || !vc_fields_known(me, known, (int)(sizeof known / sizeof known[0])))
        ME_FAIL("meshEmu fields invalid, duplicate or unknown");
    if (s2a_jv_obj_find(me, "vs", &v) || compute_spirv(v, &tmp.vs) || tmp.vs.spirv_bytes < 20) ME_FAIL("meshEmu vs spirv is missing or invalid");
    if (s2a_jv_obj_find(me, "mesh", &v) || compute_spirv(v, &tmp.mesh) || tmp.mesh.spirv_bytes < 20) ME_FAIL("meshEmu mesh spirv is missing or invalid");
    if (s2a_jv_obj_find(me, "hasTask", &v) || s2a_jv_bool(v, &b)) ME_FAIL("meshEmu hasTask is missing or not a boolean");
    tmp.has_task = b != 0;
    int has_task_field = !s2a_jv_obj_find(me, "task", &v);
    if (has_task_field != tmp.has_task) ME_FAIL("meshEmu task field does not match hasTask");
    if (has_task_field) {
        if (compute_spirv(v, &tmp.task) || tmp.task.spirv_bytes < 20) ME_FAIL("meshEmu task spirv is invalid");
    }
    if (s2a_jv_obj_find(me, "primitiveAttributes", &v) || s2a_jv_bool(v, &b)) ME_FAIL("meshEmu primitiveAttributes is not a boolean");
    tmp.has_primitive_attrs = b != 0;
    if (s2a_jv_obj_find(me, "payloadWords", &v) || compute_u32(v, &tmp.payload_words) || tmp.payload_words > 16384u) ME_FAIL("meshEmu payloadWords invalid");
    if (s2a_jv_obj_find(me, "maxVertices", &v) || compute_u32(v, &tmp.max_vertices) || tmp.max_vertices < 1u || tmp.max_vertices > 1024u) ME_FAIL("meshEmu maxVertices outside 1..1024");
    if (s2a_jv_obj_find(me, "maxPrimitives", &v) || compute_u32(v, &tmp.max_primitives) || tmp.max_primitives < 1u || tmp.max_primitives > 1024u) ME_FAIL("meshEmu maxPrimitives outside 1..1024");
    if (s2a_jv_obj_find(me, "recordWords", &v) || compute_u32(v, &tmp.record_words) || tmp.record_words < 4u || tmp.record_words > 1024u) ME_FAIL("meshEmu recordWords outside 4..1024");
    if (s2a_jv_obj_find(me, "sharedBytes", &v) || compute_u32(v, &tmp.shared_bytes) || tmp.shared_bytes > (1u << 20)) ME_FAIL("meshEmu sharedBytes invalid");
    uint32_t w1; memcpy(&w1, tmp.vs.spirv + 4, 4); if (w1 != 0x00010300u) ME_FAIL("meshEmu vs is not SPIR-V 1.3");
    memcpy(&w1, tmp.mesh.spirv + 4, 4); if (w1 != 0x00010300u) ME_FAIL("meshEmu mesh is not SPIR-V 1.3");
    if (tmp.task.present) { memcpy(&w1, tmp.task.spirv + 4, 4); if (w1 != 0x00010300u) ME_FAIL("meshEmu task is not SPIR-V 1.3"); }
    if (s2a_jv_obj_find(me, "bindings", &bindings) || !s2a_jv_is_array(bindings)) ME_FAIL("meshEmu bindings are missing");
    int rc = parse_binding_list(bindings, v2, NULL, tmp.bindings, &tmp.binding_count, FD_MESH_EMU_MAX_BINDINGS,
                                "meshEmu", "reserved exchange buffer count", why, why_size);
    if (rc) { nvn_vk_program_free_mesh_emu(&tmp); return rc; }
    for (int i = 0; i < tmp.binding_count; i++) {
        if (tmp.bindings[i].kind != 7) ME_FAIL("meshEmu binding kind is not meshExchange");
        for (int j = 0; j < out->binding_count; j++)
            if (out->bindings[j].set == tmp.bindings[i].set && out->bindings[j].binding == tmp.bindings[i].binding)
                ME_FAIL("meshEmu binding collides with a top-level binding");
    }
    // 内存池哨兵（gmem_map）的物理指针模块在顶层阶段解析时已降成池表 SSBO；仿真计算 SPIR-V 是独立解码的另一份，
    //   要按同一组 set / binding 各降一次，否则会把 PhysicalStorageBufferAddresses 交给没有它的设备。
    for (int j = 0; j < out->binding_count; j++) {
        const struct fd_binding *b = &out->bindings[j];
        if (b->kind != 1 || b->storage_kind != NVK_STORAGE_GMEM) continue;
        struct fd_stage *st = b->stage_idx == 3 ? &tmp.task : b->stage_idx == 4 ? &tmp.mesh : NULL;
        if (!st || !st->present) continue;
        if (pool_stage(st, b)) ME_FAIL("meshEmu unsupported physical memory operation or pool binding");
    }
    tmp.present = 1;
    out->mesh_emu = tmp;
#undef ME_FAIL
    return 0;
}

// content.vertexCompute（直连编译器 DirectShaderCompiler.WriteContent）：计算版 SPIR-V、保留位号、每顶点输出字节数、绑定表（与顶层 bindings 同一种写法，阶段 "vs"）。
//   缺字段、号越界、绑定撞保留位、SPIR-V 里有既不在绑定表也不是保留位的描述符：一律具名拒收。顶点属性的 vb_data 缓冲贴图（set 2，
//   vertexBufferTextureBinding + 位置）在编译器给了起始号时认作保留位、记进 vb_mask（回放 vac_dispatch 按位置绑）；没给起始号照旧拒收
static int parse_vertex_compute(struct s2a_jv vcs, int v2, struct fd_program *out, char *why, size_t why_size) {
    static const char *const known[] = { "spirv", "vertexInfoBinding", "vertexOutputBinding", "indexBufferTextureBinding", "outputBytesPerVertex", "bindings",
                                         "vertexBufferTextureBinding" };
    struct fd_vertex_compute *vc = &out->vc;
    struct s2a_jv v = { NULL, 0 }, bindings = { NULL, 0 };
    if (compute_unique_fields(vcs) || !vc_fields_known(vcs, known, (int)(sizeof known / sizeof known[0])))
        return fail(why, why_size, "vertexCompute fields invalid, duplicate or unknown");
    if (out->stage[2].present) return fail(why, why_size, "vertexCompute with a geometry stage is not part of the contract");
    if (s2a_jv_obj_find(vcs, "spirv", &v) || compute_spirv(v, &vc->stage)) return fail(why, why_size, "vertexCompute spirv is missing or invalid");
    if (s2a_jv_obj_find(vcs, "vertexInfoBinding", &v) || compute_u32(v, &vc->info_binding))
        return fail(why, why_size, "vertexCompute vertexInfoBinding is missing or not an unsigned integer");
    if (s2a_jv_obj_find(vcs, "vertexOutputBinding", &v) || compute_u32(v, &vc->output_binding))
        return fail(why, why_size, "vertexCompute vertexOutputBinding is missing or not an unsigned integer");
    if (s2a_jv_obj_find(vcs, "indexBufferTextureBinding", &v) || compute_u32(v, &vc->index_binding))
        return fail(why, why_size, "vertexCompute indexBufferTextureBinding is missing or not an unsigned integer");
    if (s2a_jv_obj_find(vcs, "outputBytesPerVertex", &v) || compute_u32(v, &vc->output_bytes))
        return fail(why, why_size, "vertexCompute outputBytesPerVertex is missing or not an unsigned integer");
    vc->has_vb = !s2a_jv_obj_find(vcs, "vertexBufferTextureBinding", &v);   // 属性缓冲纹理起始号（Ryujinx ResourceReservations.GetVertexBufferTextureBinding(0)）；可缺
    if (vc->has_vb && (compute_u32(v, &vc->vb_binding) || vc->vb_binding + 32u > FD_STAGE_MAX_TEXTURES || vc->vb_binding == vc->index_binding))
        return fail(why, why_size, "vertexCompute vertexBufferTextureBinding is not an unsigned integer, overlaps the index buffer texture or runs past 0..63");
    // 号的范围：vb_info 不能占 support 的 0 号，三个都在单阶段描述符上限内（FD_STAGE_MAX_*）；每顶点输出按 32 位字、不超过合同上限
    if (!vc->info_binding || vc->info_binding > FD_STAGE_MAX_UNIFORMS) return fail(why, why_size, "vertexCompute vertexInfoBinding outside 1..18");
    if (vc->output_binding >= FD_STAGE_MAX_STORAGE) return fail(why, why_size, "vertexCompute vertexOutputBinding outside 0..31");
    if (vc->index_binding >= FD_STAGE_MAX_TEXTURES) return fail(why, why_size, "vertexCompute indexBufferTextureBinding outside 0..63");
    if (!vc->output_bytes || (vc->output_bytes & 3u) || vc->output_bytes > FD_VC_MAX_OUTPUT_BYTES)
        return fail(why, why_size, "vertexCompute outputBytesPerVertex is zero, not word aligned or over 1024");
    if (s2a_jv_obj_find(vcs, "bindings", &bindings) || !s2a_jv_is_array(bindings)) return fail(why, why_size, "vertexCompute bindings are missing");
    struct fd_stage stages[FD_MAX_STAGES]; memset(stages, 0, sizeof stages); stages[0] = vc->stage;   // 贴图 / 图像按计算版 SPIR-V 证明（借用，不另占）
    int rc = parse_binding_list(bindings, v2, stages, vc->bindings, &vc->binding_count, FD_VC_MAX_BINDINGS,
                                "vertexCompute", "support 1 + 18+32+64+16", why, why_size);
    if (rc) return rc;
    vc->stage.spirv_bytes = stages[0].spirv_bytes;   // 池表哨兵在借用的副本上就地降成逻辑寻址（同一块缓冲），长度会变：写回
    const uint32_t reserved[3][2] = { {0, vc->info_binding}, {1, vc->output_binding}, {2, vc->index_binding} };
    for (int i = 0; i < vc->binding_count; i++) {
        const struct fd_binding *b = &vc->bindings[i];
        if (!b->is_support && b->stage_idx != 0) return fail(why, why_size, "vertexCompute binding stage is not vs");
        const int in_vb = vc->has_vb && b->set == 2 && (uint32_t)b->binding >= vc->vb_binding && (uint32_t)b->binding < vc->vb_binding + 32u;
        for (int r = 0; r < 3 || (r == 3 && in_vb); r++)
            if (r == 3 || ((uint32_t)b->set == reserved[r][0] && (uint32_t)b->binding == reserved[r][1])) {
                char m[160]; snprintf(m, sizeof m, "vertexCompute binding set=%d binding=%d collides with a vertex-as-compute reserved slot", b->set, b->binding);
                return fail(why, why_size, m);
            }
    }
    uint32_t desc[FD_VC_MAX_BINDINGS + 3][2]; int ndesc = 0;
    const char *bad = vc_spirv_facts(vc->stage.spirv, vc->stage.spirv_bytes, vc->local_size, desc, &ndesc, FD_VC_MAX_BINDINGS + 3, &vc->has_atomic);
    if (bad) return fail(why, why_size, bad);
    for (int d = 0; d < ndesc; d++) {
        int ok = 0;
        for (int r = 0; r < 3; r++) if (desc[d][0] == reserved[r][0] && desc[d][1] == reserved[r][1]) ok = 1;
        if (!ok && vc->has_vb && desc[d][0] == 2 && desc[d][1] >= vc->vb_binding && desc[d][1] < vc->vb_binding + 32u) {   // 属性位置 binding - vb_binding 的缓冲纹理
            vc->vb_mask |= 1u << (desc[d][1] - vc->vb_binding); ok = 1;
        }
        for (int i = 0; i < vc->binding_count && !ok; i++) if ((uint32_t)vc->bindings[i].set == desc[d][0] && (uint32_t)vc->bindings[i].binding == desc[d][1]) ok = 1;
        if (!ok) {
            char m[192]; snprintf(m, sizeof m, "vertexCompute SPIR-V declares descriptor set=%u binding=%u that is neither bound nor reserved (vertex attribute buffers are not replayed)", desc[d][0], desc[d][1]);
            return fail(why, why_size, m);
        }
    }
    vc->present = 1;
    return 0;
}

// SPIR-V 里某种存储类（1 Input / 3 Output）的用户接口变量占的 Location 位（位 i = Location i）。0 = 认得全；-1 = 认不全；NVK_LINK_NOMEM = 内存不足。
//   内建（变量自己带 BuiltIn，或指向的结构体成员带 BuiltIn，如 gl_PerVertex）不算用户接口。
static int spv_io_locations(const uint8_t *spv, size_t bytes, uint32_t storage, uint64_t *mask) {
    enum { OP_TYPE_MATRIX = 24, OP_TYPE_ARRAY = 28, OP_TYPE_RTARRAY = 29, OP_TYPE_STRUCT = 30, OP_TYPE_POINTER = 32,
           OP_VARIABLE = 59, OP_DECORATE = 71, OP_MEMBER_DECORATE = 72, DEC_BUILTIN = 11, DEC_LOCATION = 30 };
    *mask = 0;
    if (!spv || bytes < 20 || bytes % 4) return -1;
    const size_t n = bytes / 4;
    uint32_t w0; memcpy(&w0, spv, 4);
    if (w0 != 0x07230203u) return -1;
    uint32_t bound; memcpy(&bound, spv + 12, 4);
    if (!bound || bound > (1u << 22)) return -1;
    // 每个 id 一个字节的性质：位 0 BuiltIn，位 1 带内建成员的结构体，位 2 数组 / 矩阵 / 结构体（复合接口），位 3 有 Location；loc 存位置号
    uint8_t *f = calloc(bound, 1); uint32_t *loc = calloc(bound, sizeof *loc); uint32_t *pointee = calloc(bound, sizeof *pointee);
    if (!f || !loc || !pointee) { free(f); free(loc); free(pointee); return NVK_LINK_NOMEM; }
    int rc = 0;
    for (size_t i = 5; i < n;) {
        uint32_t ins; memcpy(&ins, spv + 4 * i, 4);
        uint32_t wc = ins >> 16, op = ins & 0xffffu;
        if (!wc || i + wc > n) { rc = -1; break; }
        uint32_t a[4] = {0, 0, 0, 0};
        for (uint32_t k = 1; k < wc && k <= 4; k++) memcpy(&a[k - 1], spv + 4 * (i + k), 4);
        if (op == OP_DECORATE && wc >= 3 && a[0] < bound) {
            if (a[1] == DEC_BUILTIN) f[a[0]] |= 1;
            else if (a[1] == DEC_LOCATION && wc >= 4) { f[a[0]] |= 8; loc[a[0]] = a[2]; }
        } else if (op == OP_MEMBER_DECORATE && wc >= 4 && a[0] < bound && a[2] == DEC_BUILTIN) f[a[0]] |= 2;
        else if ((op == OP_TYPE_ARRAY || op == OP_TYPE_RTARRAY) && wc >= 3 && a[0] < bound && a[1] < bound) {
            f[a[0]] |= 4 | (f[a[1]] & 2); pointee[a[0]] = a[1];
        } else if ((op == OP_TYPE_STRUCT || op == OP_TYPE_MATRIX) && wc >= 2 && a[0] < bound) f[a[0]] |= 4;
        else if (op == OP_TYPE_POINTER && wc >= 4 && a[0] < bound && a[2] < bound) pointee[a[0]] = a[2];
        else if (op == OP_VARIABLE && wc >= 4 && a[0] < bound && a[1] < bound && a[2] == storage) {
            const uint32_t var = a[1], ty = pointee[a[0]];
            if (f[var] & 1) { i += wc; continue; }                          // 内建变量
            if (ty && ty < bound && (f[ty] & 2)) { i += wc; continue; }    // 内建块（gl_PerVertex，含其数组）
            if (!(f[var] & 8) || loc[var] >= 64 || (ty && ty < bound && (f[ty] & 4))) { rc = -1; break; }   // 没位置号 / 超范围 / 复合接口：认不全
            *mask |= 1ull << loc[var];
        }
        i += wc;
    }
    free(f); free(loc); free(pointee);
    return rc;
}

int nvn_vk_spirv_link_ok(const uint8_t *producer, size_t producer_bytes, const uint8_t *fragment, size_t fragment_bytes, uint64_t *missing) {
    uint64_t out = 0, in = 0;
    if (missing) *missing = 0;
    int rc = spv_io_locations(producer, producer_bytes, 3, &out);
    if (!rc) rc = spv_io_locations(fragment, fragment_bytes, 1, &in);
    if (rc) return rc == NVK_LINK_NOMEM ? NVK_LINK_NOMEM : 1;
    if (!(in & ~out)) return 1;
    if (missing) *missing = in & ~out;
    return 0;
}

void nvn_vk_program_free(struct fd_program *p) {
    for (int i = 0; i < FD_MAX_STAGES; i++) {
        free(p->stage[i].images); p->stage[i].images = NULL;
        p->stage[i].images_scanned = 0;
        free(p->stage[i].spirv); p->stage[i].spirv = NULL;
    }
    free(p->vc.stage.images); p->vc.stage.images = NULL; p->vc.stage.images_scanned = 0;
    free(p->vc.stage.spirv); p->vc.stage.spirv = NULL;
    nvn_vk_program_free_mesh_emu(&p->mesh_emu);
}

/* The graphics reader above is deliberately unchanged. Compute validates the
 * complete JSON grammar with the shared reader first; only long SPIR-V values
 * are then consumed as spans, avoiding the short-string field limit. */
#include "direct/json.h"
#include <limits.h>

static int compute_unique_fields(struct s2a_jv object) {
    if (!s2a_jv_is_object(object)) return -1;
    char keys[S2A_JSON_MAX_FIELDS][64];
    int count = 0;
    const char *p = object.p + 1, *end = object.p + object.n - 1;
    while ((p = s2a_jv_ws(p, end)) < end) {
        const char *key_end, *value_end;
        if (count == S2A_JSON_MAX_FIELDS || s2a_jv_scan(p, end, &key_end)) return -1;
        struct s2a_jv key = {p, (size_t)(key_end - p)};
        if (s2a_jv_str(key, keys[count], sizeof keys[count])) return -1;
        /* Escaped field names are not emitted by the compiler. Reject rather
         * than compare a partially decoded Unicode spelling as another key. */
        if (memchr(key.p, '\\', key.n)) return -1;
        for (int i = 0; i < count; ++i) if (!strcmp(keys[i], keys[count])) return -1;
        count++;
        p = s2a_jv_ws(key_end, end);
        if (p >= end || *p != ':' || s2a_jv_scan(p + 1, end, &value_end)) return -1;
        p = s2a_jv_ws(value_end, end);
        if (p < end && *p == ',') p++;
    }
    return 0;
}
static int compute_u32(struct s2a_jv v, uint32_t *out) {
    if (!v.n || (v.n > 1 && v.p[0] == '0')) return -1;
    uint64_t value = 0;
    for (size_t i = 0; i < v.n; ++i) {
        if (v.p[i] < '0' || v.p[i] > '9') return -1;
        value = value * 10u + (unsigned)(v.p[i] - '0');
        if (value > UINT32_MAX) return -1;
    }
    *out = (uint32_t)value;
    return 0;
}
static int compute_string_is(struct s2a_jv object, const char *key, const char *expected) {
    struct s2a_jv v;
    char text[64];
    return !s2a_jv_obj_find(object, key, &v) && !s2a_jv_str(v, text, sizeof text) && !strcmp(text, expected);
}
static int compute_spirv(struct s2a_jv v, struct fd_stage *stage) {
    if (!s2a_jv_is_string(v) || v.n < 6) return -1;
    const char *p = v.p + 1;
    size_t n = v.n - 2, pad = 0;
    if (n % 4) return -1;
    while (pad < n && p[n - pad - 1] == '=') ++pad;
    if (pad > 2 || n == pad) return -1;
    for (size_t i = 0; i < n - pad; ++i) if (b64_value(p[i]) < 0) return -1;
    int last = b64_value(p[n - pad - 1]);
    if ((pad == 1 && (last & 3)) || (pad == 2 && (last & 15))) return -1;
    if (b64_decode(p, n, &stage->spirv, &stage->spirv_bytes)) return -1;
    if (stage->spirv_bytes < 20 || (stage->spirv_bytes & 3u)) return -1;
    uint32_t magic;
    memcpy(&magic, stage->spirv, sizeof magic);
    if (magic != 0x07230203u) return -1;
    stage->present = 1;
    return 0;
}
void nvn_vk_program_free_compute(struct nvn_vk_compute_program *p) {
    if (!p) return;
    free(p->stage.images);
    free(p->stage.spirv);
    memset(p, 0, sizeof *p);
}
/* Compute-only source mapping. Do not interpret translator allocation order as an NVN slot. */
static int compute_storage(struct s2a_jv b, struct nvn_vk_compute_storage *s) {
    struct s2a_jv v;
    uint32_t nvn = 0, ptr = 0, ubo = 0, off = 0;
    if (s2a_jv_obj_find(b, "rw", &v)) return -1;
    if (v.n == 4 && !memcmp(v.p, "true", 4)) s->writable = 1;
    else if (v.n != 5 || memcmp(v.p, "false", 5)) return -1;
    if (s2a_jv_obj_find(b, "cbSlot", &v) || compute_u32(v, &s->cb_slot) || s->cb_slot > 255 ||
        s2a_jv_obj_find(b, "cbOffset", &v) || compute_u32(v, &s->cb_offset) || s->cb_offset > 65535u * 4u)
        return -1;
    int hn = !s2a_jv_obj_find(b, "nvnSlot", &v); if (hn && compute_u32(v, &nvn)) return -1;
    int hp = !s2a_jv_obj_find(b, "uboPtr", &v); if (hp && compute_u32(v, &ptr)) return -1;
    int hu = !s2a_jv_obj_find(b, "uboSlot", &v); if (hu && compute_u32(v, &ubo)) return -1;
    int ho = !s2a_jv_obj_find(b, "uboOffset", &v); if (ho && compute_u32(v, &off)) return -1;
    uint32_t q = 0, qo = 0;
    int hq = !s2a_jv_obj_find(b, "pushSlot", &v); if (hq && compute_u32(v, &q)) return -1;
    int hqo = !s2a_jv_obj_find(b, "pushOffset", &v); if (hqo && compute_u32(v, &qo)) return -1;
    if (s->cb_slot == 255) {
        if (hn || hp || hu || ho || hq || hqo) return -1;
        if (s->cb_offset == 0) { s->mapping = NVK_STORAGE_GMEM; return 0; }
        if (s->cb_offset == 4 && s->writable) { s->mapping = NVK_STORAGE_GMEM_LOG; return 0; }
        return -1;
    }
    if (hn + hp + hu + hq != 1 || hu != ho || hq != hqo || (s->cb_offset & 3u)) return -1;
    if (hq && q < 8 && s->cb_slot == 24 + q && qo == s->cb_offset && qo + 8 <= 256) {   // NVN2 推常量槽 q 内 {地址, 大小}（c[24 + q]）
        s->mapping = NVK_STORAGE_PUSH; s->index = q; s->offset = qo; return 0;
    }
    if (hn && s->cb_slot == 0 && s->cb_offset >= 0x310 && s->cb_offset < 0x410 &&
        !(s->cb_offset & 15u) && nvn == (s->cb_offset - 0x310) / 16u) {
        s->mapping = NVK_STORAGE_NVN; s->index = nvn; return 0;
    }
    if (hp && s->cb_slot == 0 && s->cb_offset >= 0x210 && s->cb_offset < 0x310 &&
        !(s->cb_offset & 15u) && ptr == (s->cb_offset - 0x210) / 16u) {
        s->mapping = NVK_STORAGE_UBO_PTR; s->index = ptr; return 0;
    }
    if (hu && s->cb_slot >= 3 && ubo == s->cb_slot - 3 && off == s->cb_offset && ubo < 16) {
        s->mapping = NVK_STORAGE_UBO_ADDRESS; s->index = ubo; s->offset = off; return 0;
    }
    return -1;
}
/* #1594 片 7 / 片 10：计算阶段的类型 3 句柄（采样器池下标是着色器里的立即数 constSampler）。贴图字两种来源，合同与图形片 2 / 片 3 同一份：
 *   * c2 分离贴图表（片 7）：slot = 偶数字 90..344，不带 uboSlot / uboOffset；
 *   * 游戏 UBO（片 10）：平铺的 uboSlot 0..15 + uboOffset（4 字节对齐、不超过 0xFFFF），不带 slot；
 * 两种都要：v2、单个贴图、constSampler 0..4095（csamp 是它的值），且不带 samp_slot / uboHandle / sampler（贴图字来源要唯一、采样器来源要唯一）。
 * 返回 0 = c2 来源成立；1 = 游戏 UBO 来源成立（*ubo_slot / *ubo_off 填好）；-1 = 形态不接，调用方具名拒——
 * 缺来源 / 两种来源并存 / 奇字 / 越界 / 不是贴图。只给 uboSlot / uboOffset 不带 constSampler（组合句柄的 UBO 来源）不进这里，计算侧仍拒（见调用处的存储来源字段检查）。 */
static int compute_const_sampler(struct s2a_jv b, struct s2a_jv csamp, int v2, int kind, uint32_t *imm, uint32_t *ubo_slot, uint32_t *ubo_off) {
    struct s2a_jv v, sv, us, uo;
    uint32_t slot;
    *ubo_slot = *ubo_off = 0;
    if (!v2 || kind != 2 || compute_u32(csamp, imm) || *imm > 4095u) return -1;
    if (!s2a_jv_obj_find(b, "samp_slot", &v) || !s2a_jv_obj_find(b, "uboHandle", &v) || !s2a_jv_obj_find(b, "sampler", &v)) return -1;
    const int has_slot = !s2a_jv_obj_find(b, "slot", &sv);
    const int has_ubo = !s2a_jv_obj_find(b, "uboSlot", &us);
    const int has_off = !s2a_jv_obj_find(b, "uboOffset", &uo);
    if (has_slot == has_ubo || has_ubo != has_off) return -1;   // 恰好一种来源；uboSlot 与 uboOffset 成对
    if (has_slot) return compute_u32(sv, &slot) || slot < 90 || slot >= 346 || (slot & 1u) ? -1 : 0;
    if (compute_u32(us, ubo_slot) || *ubo_slot >= 16u || compute_u32(uo, ubo_off) || *ubo_off > 0xffffu || (*ubo_off & 3u)) return -1;
    return 1;
}
/* 整池数组绑定（pool = "texture" / "sampler"）：整个 NVN 贴图池 / 采样器池当一个描述符数组（编译器 ResolvePoolSlots，
 * 着色器按运行时下标取句柄、追不到槽时的回退）。合同与图形阶段同一份（nvn_vk_program_parse 的 pool 分支）：只认 v2 的贴图绑定、
 * 不带任何槽位来源，count 是池长 2..0xfffe（布局项 count 是 16 位，还要一项表尾 dummy）；计算侧另要求 stage 是 cs，
 * 且不带存储来源字段 / 每组字节数。形状不对整份拒，不退化成「从槽 0 起的数组」。返回 NULL = 已填好 dst，否则是拒绝原因。 */
static const char *compute_pool_binding(struct s2a_jv b, struct s2a_jv pool, int v2, uint32_t count, struct fd_binding *dst) {
    static const char *const forbidden[] = {
        "slot", "samp_slot", "constSampler", "uboSlot", "uboOffset", "uboHandle",   /* 槽位 / 句柄来源 */
        "rw", "cbSlot", "cbOffset", "nvnSlot", "uboPtr", "pushSlot", "pushOffset",    /* 存储来源 */
        "bytesPerGroup" };                                                            /* spill */
    char text[16];
    struct s2a_jv extra;
    if (s2a_jv_str(pool, text, sizeof text) || (strcmp(text, "texture") && strcmp(text, "sampler")))
        return "compute pool array: pool is neither texture nor sampler";
    if (!v2) return "compute pool array needs a v2 result";
    if (dst->kind != 2 || dst->is_support) return "compute pool array on a non-texture binding";
    if (!compute_string_is(b, "stage", "cs")) return "compute pool array binding stage is not cs";
    if (count < 2 || count > 0xfffe) return "compute pool array length is outside 2..65534";
    for (unsigned k = 0; k < sizeof forbidden / sizeof forbidden[0]; ++k)
        if (!s2a_jv_obj_find(b, forbidden[k], &extra)) return "compute pool array binding carries a slot or storage source field";
    dst->pool = (uint8_t)(strcmp(text, "texture") ? 2 : 1);
    dst->count = (uint16_t)count;
    snprintf(dst->stage, sizeof dst->stage, "cs");
    dst->stage_idx = 5;   /* NVN CS index, same as the other compute bindings. */
    dst->slot = -1; dst->ubo_slot = -1; dst->tex_slot = -1; dst->samp_slot = -1;
    return NULL;
}
int nvn_vk_program_parse_compute(const uint8_t *bytes, size_t length,
    struct nvn_vk_compute_program *out, char *why, size_t why_size) {
    if (!bytes || !out) return fail(why, why_size, "compute result arguments are missing");
    memset(out, 0, sizeof *out);
    s2a_json_object *syntax = malloc(sizeof *syntax);
    if (!syntax) return fail(why, why_size, "compute JSON allocation failed");
    // 计算结果是「程序」级文档：大核（空轨 2nd 运行时那支约 9800 条指令的计算核）的 SPIR-V base64 加依赖列表超过 1 MiB 是正常体量。
    //   上限取跨局程序缓存单条上限（program_cache.c PCACHE_MAX_PAYLOAD 64 MiB）：缓存装得下的结果就要解析得了。图形结果解析本来就不走这道校验。
    int rc = s2a_json_parse_object_max(bytes, length, NVK_PROGRAM_RESULT_MAX_BYTES, syntax, why, why_size);
    free(syntax);
    if (rc) return -1;
    struct s2a_jv top = {(const char *)bytes, length}, content, stages, st, spirv, bindings, support;
#define CS_FAIL(text) do { nvn_vk_program_free_compute(out); return fail(why, why_size, text); } while (0)
    int v2 = compute_string_is(top, "schema", "s2a-direct-program-v2");
    if (!v2 && !compute_string_is(top, "schema", "s2a-direct-program-v1")) CS_FAIL("compute result schema mismatch");
    if (s2a_jv_obj_find(top, "content", &content) || compute_unique_fields(content)) CS_FAIL("compute content fields invalid");
    if (!compute_string_is(content, "contract", v2 ? "s2a-direct-program-content-v2" : "s2a-direct-program-content-v1") ||
        !compute_string_is(content, "kind", "compute")) CS_FAIL("result is not compute content");
    struct s2a_jv alignment;
    if (s2a_jv_obj_find(content, "hasUnalignedStorageBuffer", &alignment)) CS_FAIL("compute storage alignment fact missing");
    if (alignment.n == 4 && !memcmp(alignment.p, "true", 4)) out->has_unaligned_storage_buffer = 1;
    else if (alignment.n != 5 || memcmp(alignment.p, "false", 5)) CS_FAIL("compute storage alignment fact must be boolean");
    struct s2a_jv reads;
    if (s2a_jv_obj_find(content, "c0Reads", &reads)) CS_FAIL("compute c0 reads are missing");
    int read_count;
    if (s2a_jv_is_null(reads)) {
        // 分析器给不出读集：运行时按完整驱动 c0 布局填（dispatch 尺寸 + UBO 表 + storage 表），
        // 这些表的值全都来自本次 dispatch 的真实状态，不需要“猜”。
        out->c0_reads_unknown = 1;
        read_count = 0;
    } else {
        read_count = s2a_jv_arr_count(reads);
        if (read_count < 0 || read_count > NVK_COMPUTE_C0_MAX_READS)
            CS_FAIL("compute c0 reads are unknown or excessive");
    }
    struct s2a_jv_it reads_it2; s2a_jv_arr_begin(reads, &reads_it2);   // 顺序取（见 jv.h s2a_jv_arr_next）
    for (int i = 0; i < read_count; ++i) {
        struct s2a_jv pair, off, size;
        struct nvn_vk_c0_read *r = &out->c0_reads[i];
        if (s2a_jv_arr_next(&reads_it2, &pair) != 1 || s2a_jv_arr_count(pair) != 2 ||
            s2a_jv_arr_item(pair, 0, &off) || s2a_jv_arr_item(pair, 1, &size) ||
            compute_u32(off, &r->offset) || compute_u32(size, &r->size) || !r->size)
            CS_FAIL("compute c0 read range is invalid");
        uint32_t begin = 0;
        if (r->offset >= 0x200 && r->offset < 0x20c) begin = 0x200;
        else if (r->offset >= 0x210 && r->offset < 0x410) begin = r->offset & ~15u;
        if (!begin || r->offset - begin >= 12 || r->size > 12 - (r->offset - begin)) {
            char message[128];
            snprintf(message, sizeof message, "compute c0 read unsupported: offset=0x%x size=%u", r->offset, r->size);
            CS_FAIL(message);
        }
    }
    out->c0_read_count = (uint32_t)read_count;
    if (s2a_jv_obj_find(content, "stages", &stages) || s2a_jv_arr_count(stages) != 1 ||
        s2a_jv_arr_item(stages, 0, &st) || compute_unique_fields(st) ||
        !compute_string_is(st, "stage", "cs")) CS_FAIL("compute requires exactly one CS stage");
    if (s2a_jv_obj_find(st, "spirv", &spirv) || compute_spirv(spirv, &out->stage)) CS_FAIL("compute SPIR-V is invalid");
    struct s2a_jv mask;
    if (!s2a_jv_obj_find(st, "attributeReadMask", &mask) &&
        (compute_u32(mask, &out->stage.attr_mask) || out->stage.attr_mask)) CS_FAIL("compute vertex attribute mask is invalid");
    if (s2a_jv_obj_find(content, "bindings", &bindings)) CS_FAIL("compute bindings are missing");
    int count = s2a_jv_arr_count(bindings);
    if (count < 0 || count > FD_MAX_BINDINGS) CS_FAIL("compute binding count exceeds limit");
    struct s2a_jv_it bindings_it2; s2a_jv_arr_begin(bindings, &bindings_it2);   // 顺序取（见 jv.h s2a_jv_arr_next）
    for (int i = 0; i < count; ++i) {
        struct s2a_jv b, value;
        if (s2a_jv_arr_next(&bindings_it2, &b) != 1 || compute_unique_fields(b)) CS_FAIL("compute binding fields invalid");
        struct fd_binding *dst = &out->bindings[i];
        uint32_t u;
        if (s2a_jv_obj_find(b, "set", &value) || compute_u32(value, &u) || u > 3) CS_FAIL("compute descriptor set invalid");
        dst->set = (int)u;
        if (s2a_jv_obj_find(b, "binding", &value) || compute_u32(value, &u) || u > INT_MAX) CS_FAIL("compute binding number invalid");
        dst->binding = (int)u;
        if (s2a_jv_obj_find(b, "count", &value) || compute_u32(value, &u) || !u) CS_FAIL("compute binding count is invalid");
        const uint32_t count_v = u;
        // 整池数组（带 pool 字段）的 count 是池长，不走下面「普通数组」的上限；它的形状在后面 compute_pool_binding 里整体核
        struct s2a_jv pool_v = { NULL, 0 };
        const int has_pool = !s2a_jv_obj_find(b, "pool", &pool_v);
        if (!has_pool && u > FD_MAX_ARRAY_ELEMENTS) {
            char message[128]; snprintf(message, sizeof message, "stage cs descriptor array length=%u exceeds %u", u, FD_MAX_ARRAY_ELEMENTS);
            nvn_vk_program_free_compute(out);
            fail(why, why_size, message);
            return NVK_PROGRAM_ARRAY_UNSUPPORTED;
        }
        dst->count = 1;
        for (int j = 0; j < i; ++j)
            if (out->bindings[j].set == dst->set && out->bindings[j].binding == dst->binding) CS_FAIL("duplicate compute binding");
        dst->is_support = (uint8_t)compute_string_is(b, "kind", "support");
        if (dst->is_support || compute_string_is(b, "kind", "uniform")) dst->kind = 0;
        else if (compute_string_is(b, "kind", "storage")) dst->kind = 1;
        else if (compute_string_is(b, "kind", "texture")) dst->kind = 2;
        else if (compute_string_is(b, "kind", "image")) dst->kind = 3;
        else if (compute_string_is(b, "kind", "spill")) dst->kind = 4;
        else if (compute_string_is(b, "kind", "poolMark")) dst->kind = 5;   // 整池贴图已读标记（同图形）
        else CS_FAIL("unknown compute binding kind");
        if (has_pool) {   // 整池数组（计算分发按池建快照绑整表，回放 rp_dispatch）：形状整体核、自己收口，不进下面的槽位 / 来源检查，也不当成普通贴图数组
            const char *bad = compute_pool_binding(b, pool_v, v2, u, dst);
            if (bad) CS_FAIL(bad);
            out->binding_count++;
            continue;
        }
        // #1594 片 7 / 片 10：类型 3 句柄（采样器池下标是着色器里的立即数）。计算侧接两种贴图字来源——c2 分离贴图表（片 7）与游戏 UBO（片 10），
        //   合同同图形片 2 / 片 3（compute_const_sampler）；别的形态——两种来源并存、缺来源、越界、奇字、与 samp_slot 并存、不是贴图——一律拒，
        //   带 constSampler 的计算绑定不能被当成「没有 samp_slot = 采样器取同字高位」绑成错的采样器。
        //   放在 slot 等检查之前，原因才不会被别的拒绝盖住。
        uint32_t csamp_v = 0, csamp_ubo_slot = 0, csamp_ubo_off = 0; int has_csamp = 0, csamp_ubo = 0;
        { struct s2a_jv csamp;
          if (!s2a_jv_obj_find(b, "constSampler", &csamp)) {
              const int form = compute_const_sampler(b, csamp, v2, dst->kind, &csamp_v, &csamp_ubo_slot, &csamp_ubo_off);
              if (form < 0) CS_FAIL("compute constant sampler source is invalid");
              has_csamp = 1; csamp_ubo = form == 1;
          } }
        {   // 每线程组字节数只属于 spill；spill 必须带、且 4 字节对齐、不超过客体上限 48 KiB；整个程序最多一个
            struct s2a_jv per; int has_per = !s2a_jv_obj_find(b, "bytesPerGroup", &per);
            if (dst->kind == 4) {
                if (!has_per || compute_u32(per, &u) || !u || (u & 3) || u > 48u * 1024u) CS_FAIL("compute spill bytesPerGroup is missing or invalid");
                if (out->spill_bytes) CS_FAIL("compute program has more than one spill binding");
                out->spill_bytes = u;
            } else if (has_per) CS_FAIL("compute non-spill binding carries bytesPerGroup");
        }
        // texture (kind 2) 是 compute 的一等资源：slot 就是 NVN c2 组合纹理表里的 handleIndex，
        // 下面按 8+2*slot 校验并换算出 NVN 纹理槽。存储图像（kind 3）还没接：显式拒绝并把
        // set/binding/handleIndex 写进原因（不绑定占位图像、不静默丢一条描述符）。
        // 只有 storage 描述符带 guest 地址来源字段；别的种类夹带这些字段就是拼错的绑定，
        // 不能“忽略多余字段”放行（否则编译期的地址映射和运行期绑定的对象会不是同一个）。
        if (dst->kind != 1) {
            static const char *const storage_only[] = {
                "rw", "cbSlot", "cbOffset", "nvnSlot", "uboPtr", "uboSlot", "uboOffset", "pushSlot", "pushOffset" };
            for (unsigned k = 0; k < sizeof storage_only / sizeof storage_only[0]; ++k) {
                struct s2a_jv extra;
                // 片 10：游戏 UBO 来源的类型 3 句柄带平铺的 uboSlot / uboOffset，已在 compute_const_sampler 里成对核过；没带 constSampler 的仍按拼错的绑定拒
                if (dst->kind == 2 && (!strcmp(storage_only[k], "uboSlot") || !strcmp(storage_only[k], "uboOffset"))) continue;   // 组合 / 类型 3 的游戏 UBO 来源由下面 ubo_texture_parse / compute_const_sampler 整体核
                if (!s2a_jv_obj_find(b, storage_only[k], &extra)) {
                    char message[200];
                    snprintf(message, sizeof message,
                        "compute non-storage binding carries a storage mapping field: field=%s kind=%d count=%u slot=%d tex_ubo=%d csamp_ubo=%d",
                        storage_only[k], dst->kind, (unsigned)dst->count, dst->slot, (int)dst->tex_ubo, csamp_ubo);
                    CS_FAIL(message);
                }
            }
        }
        const char *stage = dst->is_support ? "program" : "cs";
        if (!compute_string_is(b, "stage", stage)) CS_FAIL("compute binding stage mismatch");
        snprintf(dst->stage, sizeof dst->stage, "%s", stage);
        dst->stage_idx = dst->is_support ? -1 : 5; /* NVN CS index, not identity texture enum. */
        dst->slot = -1;
        if (!s2a_jv_obj_find(b, "slot", &value)) {
            if (compute_u32(value, &u) || u > INT_MAX) CS_FAIL("compute guest slot invalid");
            dst->slot = (int)u;
        }
        if (dst->kind == 4 && dst->slot >= 0) CS_FAIL("compute spill binding carries a guest slot");
        {
            struct s2a_jv tmp;
            const int has_samp_key = !s2a_jv_obj_find(b, "samp_slot", &tmp);
            const int has_ubo_flat = !s2a_jv_obj_find(b, "uboSlot", &tmp) || !s2a_jv_obj_find(b, "uboOffset", &tmp);
            // 游戏 UBO 里的贴图句柄：平铺写法（uboSlot/uboOffset，可带 constSampler 由 compute_const_sampler 核）或
            //   uboHandle 对象写法（D-H78E 分离句柄，另带 sampler 对象；同图形阶段 ubo_texture_parse）。实际 Switch 2 计算着色器
            //   给的是后者，之前没调 ubo_texture_parse，整份被「no reflected guest slot」拒、每帧计算派发全跳过。
            const int has_ubo_handle = !s2a_jv_obj_find(b, "uboHandle", &tmp);
            const int has_sampler = !s2a_jv_obj_find(b, "sampler", &tmp);
            //   对象写法只接带 sampler 的采样贴图（编译器对 buffer-texture 不写 sampler，那种组合仍按未接拒）。
            if (dst->kind == 2 && !has_csamp && !has_samp_key && (has_ubo_flat || (has_ubo_handle && has_sampler))) {
                if (ubo_texture_parse(b, dst, why, why_size)) CS_FAIL("compute texture ubo source is invalid");
            }
            const int c2_array = dst->kind == 2 && !dst->tex_ubo && !has_csamp && !has_samp_key && dst->slot == 0 && count_v > 1;
            if (count_v != 1 && !(has_pool || c2_array || (dst->kind == 2 && dst->tex_ubo && !has_csamp)))
                CS_FAIL("compute descriptor arrays are unsupported");
            if (!has_pool && dst->kind == 2 && !has_csamp && (dst->tex_ubo || c2_array)) dst->count = (uint16_t)count_v;
        }
        // poolMark（kind 5）是编译器 S2APoolReadMark 插的整池已读标记缓冲：没有客体来源（回放绑自持的那块），同 spill。
        if (!dst->is_support && dst->kind != 1 && dst->kind != 4 && dst->kind != 5 && dst->slot < 0 && !csamp_ubo && !dst->tex_ubo) {
            struct s2a_jv tmp;
            char message[240];
            snprintf(message, sizeof message,
                "compute binding has no reflected guest slot: kind=%d count=%u slot=%d tex_ubo=%d csamp_ubo=%d keys[slot=%d uboSlot=%d uboOffset=%d uboHandle=%d sampler=%d samp_slot=%d constSampler=%d] set=%d binding=%d",
                dst->kind, (unsigned)dst->count, dst->slot, (int)dst->tex_ubo, csamp_ubo,
                !s2a_jv_obj_find(b, "slot", &tmp), !s2a_jv_obj_find(b, "uboSlot", &tmp), !s2a_jv_obj_find(b, "uboOffset", &tmp),
                !s2a_jv_obj_find(b, "uboHandle", &tmp), !s2a_jv_obj_find(b, "sampler", &tmp), !s2a_jv_obj_find(b, "samp_slot", &tmp),
                !s2a_jv_obj_find(b, "constSampler", &tmp), dst->set, dst->binding);
            CS_FAIL(message);
        }
        // 图像（kind 3）：handleIndex 指驱动 c2 图像句柄表（字节 0x120 起 8 槽 × 8 字节 = 4 字节字下标 72..86 偶数，
        //   同 iOS nvn_mtl.m C2_IMG / tex_slot_h），NVN 图像槽 = (handleIndex − 72) / 2；回放按 BindImage 的槽取（rp_draw NVN_RB_IMG）
        if (dst->kind == 3 && (dst->slot < 72 || dst->slot >= 88 || (dst->slot & 1))) {
            char message[160];
            snprintf(message, sizeof message,
                "compute image handleIndex outside the c2 image slots: set=%d binding=%d handleIndex=%d",
                dst->set, dst->binding, dst->slot);
            CS_FAIL(message);
        }
        dst->ubo_slot = -1;
        dst->tex_slot = -1; dst->samp_slot = -1;
        struct s2a_jv samp;
        int has_samp = !s2a_jv_obj_find(b, "samp_slot", &samp);
        if (has_samp) {
            uint32_t sv;
            if (!v2 || dst->kind != 2 || compute_u32(samp, &sv) || sv >= 128 ||
                dst->slot < 90 || dst->slot >= 346 || (dst->slot & 1)) CS_FAIL("compute separate sampler source invalid");
            dst->samp_slot = (int16_t)sv;
        }
        if (has_csamp) {   // 采样器 = 着色器里的立即数池下标；samp_slot 仍为 -1，不进 c2 采样器表（回放：采样器号 = 贴图字高 12 位 | 池下标，再加池起点）
            dst->samp_src = FD_SAMP_ID; dst->samp_val = (uint16_t)csamp_v; dst->samp_pool = 1;
        }
        if (csamp_ubo) {   // 片 10：贴图字在游戏 UBO（NVN UBO 号 = uboSlot、字节偏移 = uboOffset，同图形片 3 的 tex_u）；没有槽，采样器字不读（samp_u 清零）
            memset(&dst->tex_u, 0, sizeof dst->tex_u); memset(&dst->samp_u, 0, sizeof dst->samp_u);
            dst->tex_u.slot = (uint8_t)csamp_ubo_slot; dst->tex_u.offset = (uint16_t)csamp_ubo_off;
            dst->tex_ubo = 1;
        }
        if (dst->kind == 0 && !dst->is_support) {
            // NVN cbuf 语义（与图形侧 nvn_vk_first_draw.c 同一套）：0 = c0/support、1 = c1 常量段、
            // 2 = 驱动句柄表、3..18 = 用户 uniform（NVN 槽 = cbuf−3）、24..31 = NVN2 推常量槽 cbuf−24（nvn2_cmd.h NVN2_PUSH_BANK；计算推常量区由 Ampere 前端映到 c[24]，layout_ent 映 NVN_RB_PUSH）。
            // slot 2 = 驱动句柄表 c2 被当常量缓冲读（同图形：layout_ent 映射成 NVN_RB_DRV2，回放按完整驱动表 0xA00 填）。
            if (dst->slot != 0 && dst->slot != 1 && dst->slot != 2 && (dst->slot < 3 || dst->slot > 18) && (dst->slot < 24 || dst->slot > 31)) {
                // 越界必须能定位：槽号 + set/binding。
                char message[160];
                snprintf(message, sizeof message,
                    "compute uniform slot %d outside NVN cbuf range (set=%d binding=%d)",
                    dst->slot, dst->set, dst->binding);
                CS_FAIL(message);
            }
            dst->ubo_slot = (int16_t)(dst->slot - 3);
        }
        if (dst->kind == 1 && (dst->slot != -1 || compute_storage(b, &out->storage[i])))
            CS_FAIL("compute storage source mapping is unknown or inconsistent");
        if (dst->kind == 1 && out->storage[i].mapping == NVK_STORAGE_GMEM && pool_stage(&out->stage, dst))
            CS_FAIL("unsupported compute pool operation");
        if (dst->kind == 3) {
            dst->tex_slot = (int16_t)((dst->slot - 72) / 2);   // 图像槽（复用 tex_slot 字段，见上）
            if (image_classify(b, &out->stage, dst, why, why_size)) {
                nvn_vk_program_free_compute(out);
                return -1;
            }
        }
        if (dst->kind == 2) {
            if (csamp_ubo || dst->tex_ubo || dst->count > 1) dst->tex_slot = -1;   // 句柄在游戏 UBO / c2 句柄表数组：没有 NVN 单贴图槽（回放按句柄表项逐项取）
            else if (has_samp) dst->tex_slot = (int16_t)(128 + (dst->slot - 90) / 2);
            else if (dst->slot >= 72 && dst->slot < 88 && !(dst->slot & 1)) {
                // 按贴图采样 c2 图像句柄表的字（字节 0x120 + 8k）：贴图槽 32 + k，回放取图像槽 k 绑着的句柄
                //   （同 iOS nvn_mtl.m tex_slot_h：C2_TEX_SLOTS = 41，寄存器 32..39 落在图像表）
                dst->tex_slot = (int16_t)(32 + (dst->slot - 72) / 2);
            } else {
                if (dst->slot >= 90 && dst->slot < 346 && !(dst->slot & 1))
                    dst->tex_slot = (int16_t)(128 + (dst->slot - 90) / 2);   // 直接读 c2 分离贴图表的字（同图形）
                else if (dst->slot < 8 || dst->slot >= 72 || (dst->slot & 1)) CS_FAIL("compute texture slot outside recorded range");
                else dst->tex_slot = (int16_t)((dst->slot - 8) / 2);
            }
            if (texture_classify(b, &out->stage, dst, why, why_size)) {
                nvn_vk_program_free_compute(out);
                return -1;
            }
        }
        out->binding_count++;
    }
    if (s2a_jv_obj_find(content, "supportLayout", &support) || compute_unique_fields(support)) CS_FAIL("compute support layout is missing");
    struct s2a_jv required;
    if (s2a_jv_obj_find(support, "requiredSize", &required) || compute_u32(required, &out->support_bytes) ||
        !out->support_bytes) CS_FAIL("compute support layout is empty");
    if (s2a_jv_obj_find(content, "supportReads", &reads)) CS_FAIL("compute support reads missing");
    // null = 编译器静态分析给不出读集（SPIR-V 模式超出分析器能力）。这不是“没有读”，
    // 运行时按恒等值填满整个 SupportBuffer（所有 render scale = 1.0，flags 位为 0），
    // 并把这个事实记进程序对象；不是数组也不是 null 仍然拒绝。
    if (s2a_jv_is_null(reads)) {
        out->support_reads_unknown = 1;
        read_count = 0;
    } else {
        read_count = s2a_jv_arr_count(reads);
        if (read_count < 0 || read_count > NVK_COMPUTE_C0_MAX_READS)
            CS_FAIL("compute support reads unknown or excessive");
    }
    if (!read_count) return 0; /* proven no actual load: no layout fact is needed */
    struct s2a_jv scales;
    if (s2a_jv_obj_find(content, "supportScaleRanges", &scales) || s2a_jv_arr_count(scales) != 2)
        CS_FAIL("compute support scale ranges are missing or invalid");
    unsigned scale_seen = 0;
    for (int i = 0; i < 2; ++i) {
        struct s2a_jv item, v;
        if (s2a_jv_arr_item(scales, i, &item) || compute_unique_fields(item)) CS_FAIL("compute support scale fields invalid");
        int index = compute_string_is(item, "name", "render_scale") ? 0 :
                    compute_string_is(item, "name", "render_scale_y") ? 1 : -1;
        if (index < 0 || (scale_seen & (1u << index))) CS_FAIL("compute support scale name unknown or duplicate");
        scale_seen |= 1u << index;
        struct nvn_vk_support_scale *r = &out->support_scales[index];
        if (s2a_jv_obj_find(item, "offset", &v) || compute_u32(v, &r->offset) ||
            s2a_jv_obj_find(item, "stride", &v) || compute_u32(v, &r->stride) || r->stride < 4 ||
            s2a_jv_obj_find(item, "count", &v) || compute_u32(v, &r->count) || !r->count ||
            s2a_jv_obj_find(item, "elementBytes", &v) || compute_u32(v, &r->element_bytes) || r->element_bytes != 4 ||
            (r->offset & 3u) || (r->stride & 3u) ||
            (uint64_t)r->offset + (uint64_t)(r->count - 1) * r->stride + r->element_bytes > out->support_bytes)
            CS_FAIL("compute support scale extent invalid");
    }
    const struct nvn_vk_support_scale *a = &out->support_scales[0], *b = &out->support_scales[1];
    uint64_t a_end = (uint64_t)a->offset + (uint64_t)(a->count - 1) * a->stride + a->element_bytes;
    uint64_t b_end = (uint64_t)b->offset + (uint64_t)(b->count - 1) * b->stride + b->element_bytes;
    if (a->offset < b_end && b->offset < a_end) CS_FAIL("compute support scale ranges overlap");
    struct s2a_jv_it reads_it3; s2a_jv_arr_begin(reads, &reads_it3);   // 顺序取（见 jv.h s2a_jv_arr_next）
    for (int i = 0; i < read_count; ++i) {
        struct s2a_jv pair, off, size;
        struct nvn_vk_c0_read *r = &out->support_reads[i];
        if (s2a_jv_arr_next(&reads_it3, &pair) != 1 || s2a_jv_arr_count(pair) != 2 || s2a_jv_arr_item(pair, 0, &off) || s2a_jv_arr_item(pair, 1, &size) ||
            compute_u32(off, &r->offset) || compute_u32(size, &r->size) || !r->size)
            CS_FAIL("compute support read range invalid");
        int known = 0;
        for (unsigned j = 0; j < 2; ++j) {
            const struct nvn_vk_support_scale *scale = &out->support_scales[j];
            if (r->offset < scale->offset) continue;
            uint32_t delta = r->offset - scale->offset;
            if (delta / scale->stride < scale->count && delta % scale->stride < scale->element_bytes &&
                r->size <= scale->element_bytes - delta % scale->stride) known = 1;
        }
        if (!known) {
            char message[128];
            snprintf(message, sizeof message, "compute support read unsupported: offset=0x%x size=%u", r->offset, r->size);
            CS_FAIL(message);
        }
    }
    out->support_read_count = (uint32_t)read_count;
    int support_bindings = 0;
    for (int i = 0; i < out->binding_count; ++i) support_bindings += out->bindings[i].is_support != 0;
    if (support_bindings > 1 || (read_count && support_bindings != 1)) CS_FAIL("compute support read binding missing or duplicate");
#undef CS_FAIL
    return 0;
}

