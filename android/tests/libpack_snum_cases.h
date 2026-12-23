// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
#pragma once
#include "../../graphics/third_party/spirv_cross/spirv.h"

// Two descriptors share all original types. Keep the second Float even when the first changes.
// Some negative fixtures deliberately break the instruction grammar to test conservative refusal.
enum snum_case {
    SN_2D, SN_3D, SN_ARRAY, SN_BUFFER, SN_DIRECT, SN_MS, SN_BOTH, SN_MIXED, SN_UBO, SN_SEPARATE, SN_TYPED, SN_MULTI, SN_QUERY,
    SN_WARM, SN_STAGE, SN_BANK, SN_WORD, SN_IMPLICIT, SN_EXPLICIT, SN_CALL, SN_ACCESS, SN_COPY,
    SN_PHI, SN_SELECT, SN_STORE, SN_DEPTH, SN_HALF, SN_STORAGE, SN_VEC3, SN_GATHER, SN_UNKNOWN,
    SN_IMAGE_CALL, SN_LOADED_CALL, SN_LATE_USE, SN_DECORATION, SN_DESC_ARRAY, SN_CONFLICT, SN_BAD_MASK, SN_COUNT
};

static size_t snum_fragment(uint32_t *spv, enum snum_case mode) {
    size_t at;
    const uint32_t header[] = {SpvMagicNumber, 0x00010300, 0, 80, 0};
    memcpy(spv, header, sizeof header);
    at = sizeof header / 4;
#define SN(op, ...) do { const uint32_t args[] = {__VA_ARGS__}; \
    spv[at++] = ((1u + sizeof args / sizeof *args) << 16) | SpvOp##op; \
    memcpy(spv + at, args, sizeof args); at += sizeof args / 4; } while (0)
    int buffer = mode == SN_BUFFER || mode == SN_DIRECT;
    int direct = mode == SN_DIRECT;
    int coord = buffer ? 5 : mode == SN_3D || mode == SN_ARRAY ? 7 : 6;
    SN(Capability, SpvCapabilityShader);
    SN(Capability, SpvCapabilityImageQuery);
    if (buffer) SN(Capability, SpvCapabilitySampledBuffer);
    SN(MemoryModel, SpvAddressingModelLogical, SpvMemoryModelGLSL450);
    SN(EntryPoint, SpvExecutionModelFragment, 20, 0x6e69616d, 0);
    SN(ExecutionMode, 20, SpvExecutionModeOriginUpperLeft);
    SN(Name, 40, 0x78);
    SN(Decorate, 40, SpvDecorationDescriptorSet, 0);
    SN(Decorate, 40, SpvDecorationBinding, 4);
    SN(Decorate, 41, SpvDecorationDescriptorSet, 0);
    SN(Decorate, 41, SpvDecorationBinding, 10);
    if (mode == SN_DECORATION) SN(Decorate, 40, SpvDecorationRelaxedPrecision);
    SN(TypeVoid, 1);
    SN(TypeFunction, 2, 1);
    SN(TypeFloat, 3, mode == SN_HALF ? 16 : 32);
    SN(TypeVector, 4, 3, mode == SN_VEC3 ? 3 : 4);
    SN(TypeInt, 5, 32, 1);
    SN(TypeVector, 6, 5, 2);
    SN(TypeVector, 7, 5, 3);
    SN(Constant, 5, 8, 0);
    SN(ConstantNull, coord, 9);
    if (mode == SN_IMPLICIT || mode == SN_EXPLICIT || mode == SN_GATHER) {
        SN(TypeVector, 26, 3, 2);
        SN(ConstantNull, 26, 27);
        SN(ConstantNull, 3, 28);
    }
    SN(TypeImage, 10, 3, buffer ? SpvDimBuffer : mode == SN_3D ? SpvDim3D : SpvDim2D,
       mode == SN_DEPTH, mode == SN_ARRAY, mode == SN_MS, mode == SN_STORAGE ? 2 : 1, 0);
    if (!direct) SN(TypeSampledImage, 11, 10);
    SN(TypePointer, 12, SpvStorageClassUniformConstant, direct ? 10 : 11);
    if (mode == SN_TYPED) {
        SN(TypeImage, 13, 5, SpvDim2D, 0, 0, 0, 1, 0);
        SN(TypeSampledImage, 14, 13);
        SN(TypePointer, 15, SpvStorageClassUniformConstant, 14);
        SN(TypeVector, 16, 5, 4);
    }
    if (mode == SN_DESC_ARRAY) {
        SN(Constant, 5, 17, 2);
        SN(TypeArray, 18, 11, 17);
        SN(TypePointer, 19, SpvStorageClassUniformConstant, 18);
    }
    SN(Variable, mode == SN_DESC_ARRAY ? 19 : 12, 40, SpvStorageClassUniformConstant);
    SN(Variable, mode == SN_TYPED ? 15 : 12, 41, SpvStorageClassUniformConstant);
    SN(Function, 1, 20, 0, 2);
    SN(Label, 21);
    for (unsigned i = 0; i < 2; i++) {
        if (mode == SN_TYPED && i) {
            SN(Load, 14, 43, 41);
            SN(Image, 13, 45, 43);
            SN(ImageFetch, 16, 51, 45, 9, SpvImageOperandsLodMask, 8);
            continue;
        }
        if (mode == SN_DESC_ARRAY && !i) SN(AccessChain, 12, 62, 40, 8);
        SN(Load, direct ? 10 : 11, 42+i, mode == SN_DESC_ARRAY && !i ? 62 : 40+i);
        if (!direct) SN(Image, 10, 44+i, 42+i);
        unsigned image = (direct ? 42 : 44) + i;
        if (buffer || mode == SN_MS) {
            SN(ImageQuerySize, coord, 46+i, image);
            if (mode == SN_MS) {
                SN(ImageQuerySamples, 5, 48+i, image);
                SN(ImageFetch, 4, 50+i, image, 9, SpvImageOperandsSampleMask, 8);
            } else SN(ImageFetch, 4, 50+i, image, 9);
        } else {
            SN(ImageQuerySizeLod, coord, 46+i, image, 8);
            SN(ImageQueryLevels, 5, 48+i, image);
            if (mode == SN_QUERY && !i) continue;
            SN(ImageFetch, 4, 50+i, image, 9, SpvImageOperandsLodMask, 8);
        }
        SN(CompositeExtract, 3, 52+i, 50+i, 0);
        SN(Bitcast, 5, 54+i, 52+i);
    }
    switch (mode) {
    case SN_MULTI:
        SN(Load, 11, 60, 40);
        SN(Image, 10, 61, 60);
        SN(ImageFetch, 4, 62, 61, 9, SpvImageOperandsLodMask, 8);
        break;
    case SN_BAD_MASK: SN(ImageFetch, 4, 62, 44, 9, SpvImageOperandsLodMask); break;
    case SN_IMPLICIT: SN(ImageSampleImplicitLod, 4, 60, 42, 27); break;
    case SN_EXPLICIT: SN(ImageSampleExplicitLod, 4, 60, 42, 27, SpvImageOperandsLodMask, 28); break;
    case SN_CALL: SN(FunctionCall, 1, 60, 20, 40); break;
    case SN_ACCESS: SN(AccessChain, 12, 60, 40, 8); break;
    case SN_COPY: SN(CopyObject, 12, 60, 40); break;
    case SN_PHI: SN(Phi, 12, 60, 40, 21); break;
    case SN_SELECT: SN(Select, 12, 60, 8, 41, 40); break;
    case SN_STORE: SN(Store, 41, 40); break;
    case SN_GATHER: SN(ImageGather, 4, 60, 42, 27, 8); break;
    case SN_UNKNOWN: SN(ImageRead, 4, 60, 44, 9); break;
    case SN_IMAGE_CALL: SN(FunctionCall, 1, 60, 20, 44); break;
    case SN_LOADED_CALL: SN(FunctionCall, 1, 60, 20, 42); break;
    case SN_LATE_USE: SN(Load, 11, 60, 40); SN(CopyObject, 11, 61, 60); break;
    default: break;
    }
    spv[at++] = (1u << 16) | SpvOpReturn;
    spv[at++] = (1u << 16) | SpvOpFunctionEnd;
#undef SN
    return at * 4;
}
