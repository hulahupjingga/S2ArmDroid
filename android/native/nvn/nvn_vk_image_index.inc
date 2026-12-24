// Stage-local image reflection, shared by result parsing and layout construction.
// The parser owns aligned, decoded SPIR-V words. Only the compact (set,binding)
// answers survive the first lookup; ID tables and type-chain scratch are temporary.
#include "../../../graphics/third_party/spirv_cross/spirv.h"

struct image_id {
    size_t pos[2];               // declaration reader / strict buffer-kind reader
    uint32_t terminal[2];        // memoized OpTypeImage ID or UINT32_MAX for unknown
    uint32_t set, binding;
    uint8_t decorated;
};
struct image_slot {
    uint32_t set, binding;
    struct fd_image_declaration decl;
    uint32_t storage_count;   // 一层定长存储图像数组，0 表示不能证明
    int8_t sampled_buffer, storage_buffer;
    uint8_t occupied;
};
struct fd_image_index {
    size_t mask;
    struct image_slot slots[];
};

static struct image_slot *image_slot_at(struct fd_image_index *index, uint32_t set, uint32_t binding) {
    uint32_t hash = (set * 0x9e3779b9u) ^ binding;
    hash = (hash ^ (hash >> 16)) * 0x85ebca6bu;
    size_t i = (hash ^ (hash >> 13)) & index->mask;
    while (index->slots[i].occupied && (index->slots[i].set != set || index->slots[i].binding != binding))
        i = (i + 1) & index->mask;
    return &index->slots[i];
}

static size_t image_pos(const struct image_id *ids, uint32_t bound, uint32_t id, unsigned strict) {
    return id < bound ? ids[id].pos[strict] : 0;
}

// Collapse array/sampled-image chains with path compression. A cycle becomes unknown.
static uint32_t terminal_image(const uint32_t *words, struct image_id *ids, uint32_t bound,
                               uint32_t id, unsigned strict) {
    uint32_t start = id, answer = UINT32_MAX;
    while (id < bound && ids[id].pos[strict]) {
        if (ids[id].terminal[strict]) { answer = ids[id].terminal[strict]; break; }
        const uint32_t *q = words + ids[id].pos[strict];
        unsigned op = q[0] & 0xffff;
        if (op == SpvOpTypeImage) { answer = id; break; }
        if (op != SpvOpTypeArray && op != SpvOpTypeRuntimeArray && op != SpvOpTypeSampledImage) break;
        if (!strict && op == SpvOpTypeSampledImage) {
            size_t pos = image_pos(ids, bound, q[2], strict);
            if (pos && (words[pos] & 0xffff) == SpvOpTypeImage) answer = q[2];
            break;
        }
        ids[id].terminal[strict] = UINT32_MAX;  // visiting; bounds cycles
        id = q[2];
    }
    if (id < bound) ids[id].terminal[strict] = answer;
    // If answer is unknown every visited node is already marked unknown.
    for (id = start; answer != UINT32_MAX && ids[id].terminal[strict] != answer;) {
        ids[id].terminal[strict] = answer;
        id = words[ids[id].pos[strict] + 2];
    }
    return answer;
}

static const uint32_t *variable_image(const uint32_t *w, struct image_id *ids, uint32_t bound,
                                      uint32_t var, unsigned strict) {
    size_t pos = ids[var].pos[strict];
    if (!pos || (w[pos] & 0xffff) != SpvOpVariable || w[pos + 3] != SpvStorageClassUniformConstant) return NULL;
    pos = image_pos(ids, bound, w[pos + 1], strict);
    if (!pos || (w[pos] & 0xffff) != SpvOpTypePointer || (strict && w[pos + 2] != SpvStorageClassUniformConstant)) return NULL;
    uint32_t id = terminal_image(w, ids, bound, w[pos + 3], strict);
    return id == UINT32_MAX ? NULL : w + ids[id].pos[strict];
}

// variable_image 已核过变量和指针。整池只接直接指向 OpTypeArray 的变量，长度须为 32 位整型常量。
static uint32_t storage_array_length(const uint32_t *w, const struct image_id *ids, uint32_t bound,
                                     uint32_t var, const uint32_t *image) {
    const uint32_t *v = w + ids[var].pos[1];
    const uint32_t *ptr = w + ids[v[1]].pos[1];
    const uint32_t *a = w + image_pos(ids, bound, ptr[3], 1);
    if (a[0] != ((4u << 16) | SpvOpTypeArray) || a[2] != image[1]) return 0;
    const uint32_t *len = w + image_pos(ids, bound, a[3], 0);
    if (len[0] != ((4u << 16) | SpvOpConstant)) return 0;
    const uint32_t *type = w + image_pos(ids, bound, len[1], 0);
    return type[0] == ((4u << 16) | SpvOpTypeInt) && type[2] == 32 ? len[3] : 0;
}

static void record_image_declaration(struct fd_image_declaration *d, const uint32_t *q,
                                     const uint32_t *w, const struct image_id *ids, uint32_t bound) {
    if (!q || q[4] > 2 || q[5] > 1 || q[6] > 1) return;
    switch (q[3]) {
    case SpvDim1D: case SpvDimCube: if (q[6]) return; break;
    case SpvDim2D: break;
    case SpvDim3D: case SpvDimBuffer: if (q[5] || q[6]) return; break;
    default: return;
    }
    size_t pos = image_pos(ids, bound, q[2], 0);
    if (!pos) return;
    unsigned op = w[pos] & 0xffff;
    if (op != SpvOpTypeFloat && (op != SpvOpTypeInt || w[pos + 3] > 1)) return;
    d->known = 1;
    d->dim = (uint8_t)q[3]; d->arrayed = (uint8_t)q[5]; d->ms = (uint8_t)q[6];
    d->cls = q[4] == 1 ? 3 : op == SpvOpTypeInt ? (w[pos + 3] ? 2 : 1) : 0;
    d->format = q[8];
}

static struct fd_image_index *build_image_index(const struct fd_stage *stage) {
    const uint32_t *w = (const uint32_t *)stage->spirv;
    size_t words = stage->spirv_bytes / 4;
    if (!w || words < 5 || stage->spirv_bytes % 4 || w[0] != SpvMagicNumber || !w[3] || w[3] > (1u << 20)) return NULL;
    uint32_t bound = w[3];
    struct image_id *ids = calloc(bound, sizeof *ids);
    if (!ids) return NULL;
    struct fd_image_index *index = NULL;
    size_t keys = 0;
    int strict_ok = 1;
    for (size_t pos = 5; pos < words;) {
        const uint32_t *q = w + pos;
        unsigned count = q[0] >> 16, op = q[0] & 0xffff;
        if (!count || count > words - pos) goto done;
        uint32_t id = 0;
        int strict = 1, loose = 1;
        switch (op) {
        case SpvOpConstant: if (count == 4) id = q[2]; strict = 0; break;
        case SpvOpTypeInt: if (count >= 4) id = q[1]; strict = 0; break;
        case SpvOpTypeFloat: if (count >= 3) id = q[1]; strict = 0; break;
        case SpvOpTypeImage: if (count >= 9) id = q[1]; break;
        case SpvOpTypeSampledImage: case SpvOpTypeRuntimeArray: if (count >= 3) id = q[1]; break;
        case SpvOpTypeArray: if (count >= 3) id = q[1]; loose = count >= 4; break;
        case SpvOpTypePointer: if (count >= 4) id = q[1]; break;
        case SpvOpVariable: if (count >= 4) id = q[2]; break;
        case SpvOpDecorate:
            if (count >= 4) {
                if (!q[1] || q[1] >= bound) { strict_ok = 0; break; }
                struct image_id *v = &ids[q[1]];
                unsigned bit = q[2] == SpvDecorationDescriptorSet ? 1 : q[2] == SpvDecorationBinding ? 2 : 0;
                if (v->decorated & bit) strict_ok = 0;
                if (bit == 1) v->set = q[3];
                if (bit == 2) v->binding = q[3];
                if (v->decorated != 3 && (v->decorated | bit) == 3) ++keys;
                v->decorated |= bit;
            }
            break;
        }
        if (id && strict) {
            if (id >= bound || ids[id].pos[1]) strict_ok = 0;
            else ids[id].pos[1] = pos;
        }
        if (id && id < bound && loose) ids[id].pos[0] = pos;
        pos += count;
    }
    if (!keys) goto done;
    size_t cap = 2;
    while (cap < 2 * keys) cap *= 2;
    index = calloc(1, sizeof *index + cap * sizeof *index->slots);
    if (!index) goto done;
    index->mask = cap - 1;
    for (uint32_t id = 1; id < bound; ++id) {
        if (ids[id].decorated != 3) continue;
        struct image_slot *slot = image_slot_at(index, ids[id].set, ids[id].binding);
        // Two variables at the same coordinates cannot prove buffer kind. The
        // declaration reader historically takes the first provable image by ID.
        const uint32_t *q = strict_ok && !slot->occupied ? variable_image(w, ids, bound, id, 1) : NULL;
        slot->sampled_buffer = slot->storage_buffer = -1;
        if (q && q[3] <= SpvDimSubpassData && q[5] <= 1 && q[6] <= 1 && q[7] <= 2 &&
            !(q[3] == SpvDimBuffer && (q[5] || q[6]))) {
            if (q[7] != 2) slot->sampled_buffer = q[3] == SpvDimBuffer;
            if (q[7] != 1) slot->storage_buffer = q[3] == SpvDimBuffer;
            if (q[7] == 2) slot->storage_count = storage_array_length(w, ids, bound, id, q);
        }
        slot->occupied = 1; slot->set = ids[id].set; slot->binding = ids[id].binding;
        if (!slot->decl.known)
            record_image_declaration(&slot->decl, variable_image(w, ids, bound, id, 0), w, ids, bound);
    }
done:
    free(ids);
    return index;
}

static const struct image_slot *stage_image_slot(struct fd_stage *stage, uint32_t set, uint32_t binding) {
    if (!stage || !stage->present) return NULL;
    if (!stage->images_scanned) {
        stage->images = build_image_index(stage);
        stage->images_scanned = 1;
    }
    if (!stage->images) return NULL;
    const struct image_slot *slot = image_slot_at(stage->images, set, binding);
    return slot->occupied ? slot : NULL;
}
