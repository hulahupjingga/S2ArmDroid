// 直连静态 IGpuAccessor：每一个方法都有显式实现与唯一事实来源；没有事实就 MissingFact，
// 不回退到接口的“返回 0 / Texture2D / true”默认答案。
// 绑定分配器：VS/TCS/TES/GS/FS 顺序、CS 独立；set0/binding0 固定 SupportBuffer，其余按翻译调用顺序
// 在四类 reserved 之后连续分配。
using Ryujinx.Graphics.GAL;
using Ryujinx.Graphics.Gpu.Shader;
using Ryujinx.Graphics.Shader;
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Runtime.InteropServices;

namespace S2A.DirectCompiler
{
    public sealed class DirectQuery
    {
        public readonly string Method, Arguments, Value, Source;
        public DirectQuery(string method, string arguments, string value, string source)
        { Method = method; Arguments = arguments; Value = value; Source = source; }
    }

    public sealed class DirectBinding
    {
        public readonly string Stage, Kind, Source;
        public readonly int Set, Binding, Count;
        // 池槽位/句柄索引：翻译期拿不到（CreateTextureBinding 早于 RegisterTexture），
        // 编译结束后按反射到的 TextureDescriptor.HandleIndex 回填；-1 表示还没定。
        public int Slot;
        public int SamplerSlot = -1;
        // #1594：类型 3 句柄（贴图字在 c2 分离贴图表，采样器号是着色器里的立即数）的采样器池下标 0..4095，-1 = 没有。
        // 下标 0 是真下标，所以「有没有」只看 >= 0；与 SamplerSlot（采样器也在 c2 表里）互斥。
        public int ConstSampler = -1;
        // 整池数组（追不到槽的句柄，翻译器 BindlessElimination 回退：贴图按整个贴图池、采样器按整个采样器池建数组，下标是句柄的 20 / 12 位编号）：
        //   "texture" / "sampler" / "image"，null = 不是。宿主按 NVN 池建快照、布局来源 NVN_RB_TEXP / NVN_RB_SAMPP / NVN_RB_IMGP 绑整表（nvn_backend.h nvn_gpu_pool_*），此时 Slot = -1
        public string Pool;
        public int SpillBytesPerGroup;   // kind == "spill"：每个线程组的字节数
        // Storage address provenance, resolved from ShaderProgram.Info.SBuffers.
        // Translator guestIndex is deliberately NOT a runtime NVN slot.
        // 贴图也用 UboSlot / UboOffset：句柄在游戏 UBO 里时的来源（NVN UBO 号、句柄字的字节偏移），此时 Slot = -1。
        public int CbSlot = -1, CbOffset = -1;
        public int NvnSlot = -1, UboPtr = -1, UboSlot = -1, UboOffset = -1;
        // 类型 1/2 句柄两半都在游戏 UBO（D-H78E）：采样器那一半的 NVN UBO 号 / 字节偏移；有它时贴图按 uboHandle + pair 写，非纹素缓冲时采样器取同一对字的高 12 位。
        public int UboSamplerSlot = -1, UboSamplerOffset = -1;
        public bool UboSamplerSid;
        public bool Writable;
        public DirectBinding(string stage, string kind, string source, int set, int binding, int count, int slot = -1)
        { Stage = stage; Kind = kind; Source = source; Set = set; Binding = binding; Count = count; Slot = slot; }
    }

    public sealed class DirectAllocator
    {
        private readonly DirectProfile _profile;
        private readonly Dictionary<string, int> _perStage = new(StringComparer.Ordinal);
        private int _uniforms, _storage, _textures, _images;
        public readonly int ReservedConstantBuffers;
        public readonly List<DirectBinding> Bindings = new();
        // 请求里的 requestId 原样（宿主：各阶段 8 字节程序键的十六进制连写）。只在被拒的错误消息里标出是哪个程序，不参与任何判断；缺省 null（离线 / 用例）。
        public string RequestKey;

        public DirectAllocator(DirectProfile profile) : this(profile, false)
        {
        }

        // vertexAsCompute：顶点转计算（顶点存储拆分的计算版）。翻译器在常量缓冲 / 存储缓冲 / 贴图的低号上为 vb_info、vertex_output、索引与顶点缓冲纹理留了位
        //   （Ryujinx ResourceReservations(vertexAsCompute: true)），客体绑定要从留位之后分，否则与保留绑定撞号。留位数取同一份 ResourceReservationCounts，不手写
        public DirectAllocator(DirectProfile profile, bool vertexAsCompute)
        {
            _profile = profile;
            // 锁版本 translator 自己的保留槽；不能复制手写数字。
            var counts = new ResourceReservationCounts(false, vertexAsCompute);
            ReservedConstantBuffers = counts.ReservedConstantBuffers;
            if (new ResourceReservationCounts(false, false).ReservedConstantBuffers != 1)
                throw new DirectCompileException("IDENTITY", "translator reserved support-buffer count changed");
            _storage = counts.ReservedStorageBuffers; _textures = counts.ReservedTextures; _images = counts.ReservedImages;
            Bindings.Add(new DirectBinding("program", "support", "SupportBuffer.Binding", 0, SupportBuffer.Binding, 1));
        }

        private void Count(string stage, string kind, uint limit)
        {
            string key = stage + "/" + kind;
            _perStage.TryGetValue(key, out int count);
            if (count + 1 > limit)
                throw new DirectCompileException("RESOURCE_LIMIT", stage + " exceeds " + kind + " descriptor limit " + limit);
            _perStage[key] = count + 1;
        }

        public SetBindingPair Uniform(string stage, int guestIndex)
        {
            Count(stage, "uniform", _profile.Caps.MaximumUniformBuffersPerStage);
            int binding = ReservedConstantBuffers + _uniforms++;
            // slot 记录 guest 常量缓冲号：运行时按它把 guest cbuf 绑到对应描述符。
            Bindings.Add(new DirectBinding(stage, "uniform", "guestUBO[" + guestIndex + "]", 0, binding, 1, guestIndex));
            return new SetBindingPair(0, binding);
        }

        public SetBindingPair Storage(string stage, int guestIndex)
        {
            Count(stage, "storage", _profile.Caps.MaximumStorageBuffersPerStage);
            int binding = _storage++;
            Bindings.Add(new DirectBinding(stage, "storage", "guestSSBO[" + guestIndex + "]", 1, binding, 1));
            return new SetBindingPair(1, binding);
        }

        // 共享内存溢出缓冲（DirectSharedSpill）：与存储缓冲同一组、同一计数，种类单列 spill，没有客体来源。
        public SetBindingPair Spill(string stage, int bytesPerGroup)
        {
            Count(stage, "storage", _profile.Caps.MaximumStorageBuffersPerStage);
            int binding = _storage++;
            Bindings.Add(new DirectBinding(stage, "spill", "sharedMemorySpill", 1, binding, 1) { SpillBytesPerGroup = bytesPerGroup });
            return new SetBindingPair(1, binding);
        }

        // 整池贴图已读标记缓冲（S2APoolReadMark）：与存储缓冲同一组、同一计数，种类 poolMark，没有客体来源；宿主绑回放层自持的那一块（NVN_RB_PMARK）
        public SetBindingPair PoolMark(string stage)
        {
            Count(stage, "storage", _profile.Caps.MaximumStorageBuffersPerStage);
            int binding = _storage++;
            Bindings.Add(new DirectBinding(stage, "poolMark", "poolReadMark", 1, binding, 1) { Writable = true });
            return new SetBindingPair(1, binding);
        }

        public SetBindingPair Texture(string stage, int count, bool isBuffer, int slot = -1)
        {
            Count(stage, "texture", _profile.Caps.MaximumTexturesPerStage);
            int binding = _textures++;
            Bindings.Add(new DirectBinding(stage, "texture", isBuffer ? "buffer-texture" : "texture", 2, binding, count, slot));
            return new SetBindingPair(2, binding);
        }

        // S2A：高级混合的「目标快照」（片元阶段，宿主绑本笔之前的颜色目标 0）：占一个贴图绑定号，种类 framebuffer，没有客体槽
        public SetBindingPair Framebuffer(string stage)
        {
            Count(stage, "texture", _profile.Caps.MaximumTexturesPerStage);
            int binding = _textures++;
            Bindings.Add(new DirectBinding(stage, "framebuffer", "framebuffer", 2, binding, 1));
            return new SetBindingPair(2, binding);
        }

        public SetBindingPair Image(string stage, int count, bool isBuffer)
        {
            Count(stage, "image", _profile.Caps.MaximumImagesPerStage);
            int binding = _images++;
            Bindings.Add(new DirectBinding(stage, "image", isBuffer ? "buffer-image" : "image", 3, binding, count));
            return new SetBindingPair(3, binding);
        }
    }

    public sealed class DirectGpuAccessor : IGpuAccessor
    {
        private readonly DirectProfile _profile;
        private readonly DirectProgram _program;
        private readonly DirectStage _stage;
        private readonly int _stageIndex;
        private readonly bool _requiresLinkedVaryingInterface;
        private readonly DirectAllocator _allocator;
        private int _textureHandle = -1;
        public readonly List<DirectQuery> Queries;
        public readonly List<string> Diagnostics = new();
        public uint StateReadFlags, AttributeReadMask;

        public DirectGpuAccessor(DirectProfile profile, DirectProgram program, DirectStage stage,
            int stageIndex, DirectAllocator allocator, List<DirectQuery> queries, bool requiresLinkedVaryingInterface = false)
        {
            _profile = profile; _program = program; _stage = stage; _stageIndex = stageIndex;
            _allocator = allocator; Queries = queries;
            TextureDescriptorCount = program.TextureArrayLength;
            _requiresLinkedVaryingInterface = requiresLinkedVaryingInterface;
        }

        private T Record<T>(string method, string arguments, T value, string source)
        {
            Queries.Add(new DirectQuery(method, arguments, Format(value), source));
            return value;
        }

        private static string Format(object value) => value switch
        {
            null => "null",
            bool b => b ? "true" : "false",
            float f => f.ToString("R", CultureInfo.InvariantCulture),
            double d => d.ToString("R", CultureInfo.InvariantCulture),
            IFormattable formattable => formattable.ToString(null, CultureInfo.InvariantCulture),
            _ => value.ToString(),
        };

        private static DirectCompileException Missing(string method, string args) =>
            new("MISSING_FACT", method + " has no source (" + args + ")");

        private string ProfileSource => "profile:" + _profile.ProfileHash;

        // ---------- code / literal ----------
        public ReadOnlySpan<ulong> GetCode(ulong address, int minimumSize)
        {
            if (address >= (ulong)_stage.Code.Length)
                throw Missing("GetCode", $"address={address} size={minimumSize} codeBytes={_stage.Code.Length}");
            int remaining = _stage.Code.Length - (int)address;
            Record("GetCode", $"address={address},minimumSize={minimumSize}", remaining, _stage.CodeSource);
            return MemoryMarshal.Cast<byte, ulong>(_stage.Code.AsSpan((int)address));
        }

        public uint ConstantBuffer1Read(int offset)
        {
            if (offset < 0 || offset + 4 > _stage.C1.Length)
                throw Missing("ConstantBuffer1Read", $"offset={offset} c1Bytes={_stage.C1.Length}");
            uint value = MemoryMarshal.Read<uint>(_stage.C1.AsSpan(offset));
            return Record("ConstantBuffer1Read", "offset=" + offset, value, _stage.C1Source);
        }

        // ---------- binding allocator ----------
        public SetBindingPair CreateConstantBufferBinding(int index) =>
            Record("CreateConstantBufferBinding", "index=" + index, _allocator.Uniform(_stage.Stage, index), "binding-allocator");
        public SetBindingPair CreateStorageBufferBinding(int index) =>
            Record("CreateStorageBufferBinding", "index=" + index, _allocator.Storage(_stage.Stage, index), "binding-allocator");
        // 翻译器先建 binding、后 RegisterTexture，所以这里不能按“当前句柄”猜槽位：
        // 猜出来的值在多纹理时会全落到第一张上。槽位由 DirectShaderCompiler 按反射
        // 结果（TextureDescriptor.HandleIndex）回填，拿不到就报错，不写占位 0。
        public SetBindingPair CreateTextureBinding(int count, bool isBuffer) =>
            Record("CreateTextureBinding", $"count={count},isBuffer={(isBuffer ? 1 : 0)}",
                _allocator.Texture(_stage.Stage, count, isBuffer, -1), "binding-allocator");
        public SetBindingPair CreateImageBinding(int count, bool isBuffer) =>
            Record("CreateImageBinding", $"count={count},isBuffer={(isBuffer ? 1 : 0)}", _allocator.Image(_stage.Stage, count, isBuffer), "binding-allocator");
        public int CreateExtraSet() => Record("CreateExtraSet", "", -1, "first-version-four-sets");

        // ---------- compute ----------
        public int QueryComputeLocalSizeX() => Record("QueryComputeLocalSizeX", "", NeedCompute("QueryComputeLocalSizeX").LocalSizeX, "computeState");
        public int QueryComputeLocalSizeY() => Record("QueryComputeLocalSizeY", "", NeedCompute("QueryComputeLocalSizeY").LocalSizeY, "computeState");
        public int QueryComputeLocalSizeZ() => Record("QueryComputeLocalSizeZ", "", NeedCompute("QueryComputeLocalSizeZ").LocalSizeZ, "computeState");
        public int QueryComputeLocalMemorySize() => Record("QueryComputeLocalMemorySize", "", NeedCompute("QueryComputeLocalMemorySize").LocalMemoryBytes, "computeState");
        public int QueryComputeSharedMemorySize() => Record("QueryComputeSharedMemorySize", "", NeedCompute("QueryComputeSharedMemorySize").SharedMemoryBytes, "computeState");
        private DirectComputeFacts NeedCompute(string method) =>
            _program.Compute ?? throw Missing(method, "program kind=" + _program.Kind);

        // ---------- state ----------
        public uint QueryConstantBufferUse() =>
            Record("QueryConstantBufferUse", "stage=" + _stage.Stage, _stage.ConstantBufferUse, _stage.CodeSource + "#cbUse");

        public GpuGraphicsState QueryGraphicsState()
        {
            DirectGraphicsFacts facts = _program.Graphics ?? throw Missing("QueryGraphicsState", "program kind=" + _program.Kind);
            Record("QueryGraphicsState", "stage=" + _stage.Stage, "graphics-state", "graphicsState");
            return facts.State;
        }

        public bool QueryHasConstantBufferDrawParameters() =>
            Record("QueryHasConstantBufferDrawParameters", "stage=" + _stage.Stage,
                NeedGraphics("QueryHasConstantBufferDrawParameters").State.HasConstantBufferDrawParameters, "graphicsState");

        public bool QueryHasUnalignedStorageBuffer() =>
            Record("QueryHasUnalignedStorageBuffer", "stage=" + _stage.Stage,
                _program.Kind == "compute" ? NeedCompute("QueryHasUnalignedStorageBuffer").HasUnalignedStorageBuffer :
                NeedGraphics("QueryHasUnalignedStorageBuffer").HasUnalignedStorageBuffer,
                _program.Kind == "compute" ? "computeState" : "graphicsState");

        private DirectGraphicsFacts NeedGraphics(string method) =>
            _program.Graphics ?? throw Missing(method, "program kind=" + _program.Kind);

        // ---------- host / effective profile ----------
        // direct-v1 尚未声明 SSBO 窗口插桩/诊断协议，显式保持原有离线翻译策略。
        // 这是编译策略，不代表设备开启了 robustBufferAccess；不借用通用渲染器的环境开关。
        // S2A 直连（Metal 宿主）专属的四项翻译开关（compat/tree IGpuAccessor，10-30 两份 Ryujinx 收成一份 b69a78a71 起才进本接口）：
        //   安卓 Vulkan 直连宿主没有这些宿主合同，显式答假 = 合并前本编译器得到的上游行为，SPIR-V 输出不变。要开哪一项是单独的决定（先有安卓宿主合同）。
        //   S2ARuntimeState 不能走缺省：缺省跟进程开关 TranslatorContext.S2ARuntimeState，同一请求在不同进程会编出不同代码；安卓直连宿主不填 s2a_flags / s2a_point
        public bool QueryGeometryInputFixed() => Record("QueryGeometryInputFixed", "", false, "direct-v1:vs-fs-only (no fixed geometry capture contract)");
        public bool QueryTexelFetch1DWrap() => Record("QueryTexelFetch1DWrap", "", false, "direct-v1:no-tbuf-as-2d host contract");
        // 句柄经多层 phi 汇合（循环 / 分支里每条路各算一次同一个 c2 字 OR）时按值逐层比叶子，认出唯一句柄。
        //   同 iOS 翻译器 translator/dmsh_xlate/Program.cs（QueryBindlessPhiSeeThrough => true），两端不再分叉。
        public bool QueryBindlessPhiSeeThrough() => Record("QueryBindlessPhiSeeThrough", "", true, "translator:phi-see-through (same as dmsh_xlate)");
        // 游戏 UBO 里按运行时下标取的句柄（#2234 加的开关；上游 BindlessToArray 对 c3 起的常量缓冲把它改成「从某字起 N 个句柄」的贴图数组）：
        //   安卓直连宿主答真——句柄留在着色器里，经 BindlessElimination 的整池回退按池编号查（低 20 位贴图、高 12 位采样器，同硬件），
        //   编出两条整池绑定，宿主按 NVN_RB_TEXP / SAMPP 绑贴图池 / 采样器池快照（rp_draw.c pool_table_resolve，增量更新）。
        //   答假时这类数组要游戏 UBO 长度事实，展开后每项一个绑定：#3109 一款 Switch 2 游戏片头的片元读几百项的句柄表，
        //   一个阶段一百多个绑定，撞后端每阶段 64 项的上限，时间线进失败终态、整局黑屏。
        //   只影响「游戏 UBO + 运行时下标」这一种形状（BindlessToArray 第 178 行的分支）：c2 句柄表与常量偏移的句柄照旧。
        //   出包 Vulkan 库（dsh DshVk.cs）仍传假：那里编不出的程序运行时走现编，结果一致；改出包那边会换掉全部离线库指纹，单独定。
        public bool QueryHostSupportsBindlessUniformHandles() => Record("QueryHostSupportsBindlessUniformHandles", "", true, "direct-v1:uniform handles index the descriptor pools (NVN_RB_TEXP / SAMPP)");
        // 追不到槽的贴图缓冲句柄回退为整池数组：池快照按浮点类绑浮点缓冲项；宿主侧 NVN_GPU_RES_TBUF 池表写 UNIFORM_TEXEL_BUFFER。
        public bool QueryS2APoolTextureBufferFallback() => Record("QueryS2APoolTextureBufferFallback", "stage=" + _stage.Stage, !_stage.IsCompute, "direct-v1:graphics buffer texture pool array declares float class");
        // 0 = 回退数组一律按池长（上游原样）：安卓宿主 textureArrayLength / samplerArrayLength 就是真实描述符池容量（vk_record.c OP_SET_TEX_POOL），
        //   贴图缓冲 / 图像也按池编号取；没有 nvn_mtl.m TEXD 那种按槽绑的约定，答 32 会把编号 ≥ 32 的贴图缓冲 / 图像夹到第 31 项读错图
        public bool QueryS2ARuntimeState() => Record("QueryS2ARuntimeState", "", false, "direct-v1:host does not fill s2a_flags / s2a_point");
        public void RecordTexelFetch1D(int handle) => Record("RecordTexelFetch1D", "handle=" + handle, "recorded", "direct-v1:no-tbuf-as-2d host contract");
        // 现编按本机设备对齐写死窗口掩码；「装载时固化」的模块级掩码只给出包 Vulkan 库（DshVk 重译）用，直连现编显式答假（= 接口缺省，SPIR-V 不变）
        public bool QueryS2ALateStorageBufferAlignment() => Record("QueryS2ALateStorageBufferAlignment", "", false, "direct-v1:live compile bakes the host alignment");
        public bool QueryHostStorageWindowClamp() => Record("QueryHostStorageWindowClamp", "", false, "direct-v1:no-storage-window-instrumentation");
        public bool QueryHostStorageOobRecord() => Record("QueryHostStorageOobRecord", "", false, "direct-v1:no-storage-oob-recorder");
        // 11-01 #967 补丁（a703ee14a）新加：Mac 直连 ABI 2 由宿主给贴图尺寸表；安卓 Vulkan 直连宿主没有这张表，同上显式答假（= 接口缺省，SPIR-V 不变）
        public bool QueryHostSupportsTextureSizeTable() => Record("QueryHostSupportsTextureSizeTable", "", false, "direct-v1:no-texture-size-table host contract");
        // 整池贴图已读标记（S2APoolReadMark，回放 rp_res.c 按它判贴图副本闲置 / 缺页）：本阶段能写存储缓冲才要（片元 fragmentStoresAndAtomics、
        //   顶点 / 细分 / 几何 vertexPipelineStoresAndAtomics、计算总能）；不能写的阶段答 (-1, -1)，整池读照旧、只是不记（宿主把这类贴图当一直在读，不放）。
        //   片元：fragmentStoresAndAtomics 是安卓建设备的必需特性（android/native/direct/vk_device.c required），没有就不出设备，所以总能
        public SetBindingPair CreateS2APoolMarkBinding(ShaderStage stage)
        {
            bool can = stage switch
            {
                ShaderStage.Compute or ShaderStage.Fragment => true,
                _ => _profile.Caps.SupportsVertexStoreAndAtomics,
            };
            return Record("CreateS2APoolMarkBinding", "stage=" + stage,
                can ? _allocator.PoolMark(_stage.Stage) : new SetBindingPair(-1, -1), can ? "binding-allocator" : ProfileSource);
        }
        public SetBindingPair CreateS2AStorageOobRecordBinding(ShaderStage stage) =>
            Record("CreateS2AStorageOobRecordBinding", "stage=" + stage, new SetBindingPair(-1, -1), "direct-v1:no-storage-oob-recorder");
        public bool QueryHostRequiresLinkedVaryingInterface() => Record("QueryHostRequiresLinkedVaryingInterface", "",
            _requiresLinkedVaryingInterface ? true : _profile.Caps.RequiresLinkedVaryingInterface,
            _requiresLinkedVaryingInterface ? "request:requiresLinkedVaryingInterface" : ProfileSource);
        public bool QueryHostSupportsSpirv15() => Record("QueryHostSupportsSpirv15", "", _profile.Caps.S2ASpirv15, ProfileSource);
        public bool QueryHostSpirvLayerExt() => Record("QueryHostSpirvLayerExt", "", _profile.Caps.S2ASpirvLayerExt, ProfileSource);
        public bool QueryHostSpirvLayerNv() => Record("QueryHostSpirvLayerNv", "", _profile.Caps.S2ASpirvLayerNv, ProfileSource);
        public int QueryHostMaximumVertexOutputComponents() => Record("QueryHostMaximumVertexOutputComponents", "", _profile.Caps.MaximumVertexOutputComponents, ProfileSource);
        public int QueryHostMaximumFragmentInputComponents() => Record("QueryHostMaximumFragmentInputComponents", "", _profile.Caps.MaximumFragmentInputComponents, ProfileSource);
        public int QueryHostMaximumComputeWorkGroupInvocations() => Record("QueryHostMaximumComputeWorkGroupInvocations", "", _profile.Caps.S2AMaximumComputeWorkGroupInvocations, ProfileSource);
        public int QueryHostGatherBiasPrecision() => Record("QueryHostGatherBiasPrecision", "", _profile.Caps.GatherBiasPrecision, ProfileSource);
        public bool QueryHostReducedPrecision() => Record("QueryHostReducedPrecision", "", _profile.Caps.ReduceShaderPrecision, ProfileSource);
        public bool QueryHostHasFrontFacingBug() => Record("QueryHostHasFrontFacingBug", "", _profile.Caps.HasFrontFacingBug, ProfileSource);
        public bool QueryHostHasVectorIndexingBug() => Record("QueryHostHasVectorIndexingBug", "", _profile.Caps.HasVectorIndexingBug, ProfileSource);
        public int QueryHostStorageBufferOffsetAlignment() => Record("QueryHostStorageBufferOffsetAlignment", "", _profile.Caps.StorageBufferOffsetAlignment, ProfileSource);
        public int QueryHostSubgroupSize() => Record("QueryHostSubgroupSize", "", _profile.Caps.ShaderSubgroupSize, ProfileSource);
        // #2436 Metal 端的浮点原子加（OpAtomicFAddEXT 经 uint 指针，只有本树 SPIRV-Cross MSL 后端吃）：Vulkan 消费方不认这种写法，安卓恒答否、保留比较交换循环
        public bool QueryHostSupportsFloatAtomicAdd() => Record("QueryHostSupportsFloatAtomicAdd", "", false, "direct-v1:Vulkan consumer has no float add through a uint word pointer");
        public bool QueryHostSupportsBgraFormat() => Record("QueryHostSupportsBgraFormat", "", _profile.Caps.SupportsBgraFormat, ProfileSource);
        public bool QueryHostSupportsFragmentShaderInterlock() => Record("QueryHostSupportsFragmentShaderInterlock", "", _profile.Caps.SupportsFragmentShaderInterlock, ProfileSource);
        public bool QueryHostSupportsFragmentShaderOrderingIntel() => Record("QueryHostSupportsFragmentShaderOrderingIntel", "", _profile.Caps.SupportsFragmentShaderOrderingIntel, ProfileSource);
        public bool QueryHostSupportsGeometryShader() => Record("QueryHostSupportsGeometryShader", "", _profile.Caps.SupportsGeometryShader, ProfileSource);
        public bool QueryHostSupportsGeometryShaderPassthrough() => Record("QueryHostSupportsGeometryShaderPassthrough", "", _profile.Caps.SupportsGeometryShaderPassthrough, ProfileSource);
        public bool QueryHostSupportsImageLoadFormatted() => Record("QueryHostSupportsImageLoadFormatted", "", _profile.Caps.SupportsImageLoadFormatted, ProfileSource);
        // 按位读（SULD.D）的非缓冲图像也声明无格式：回放按着色器的数值类绑同字节数的视图（rp_draw.c image_view_format），
        //   只在设备报了 shaderStorageImageReadWithoutFormat（profile supportsImageLoadFormatted）时打开；不支持时声明具体格式，回放按声明格式能建就建、建不了报名跳过
        public bool QueryHostSupportsImageLoadFormattedRaw() => Record("QueryHostSupportsImageLoadFormattedRaw", "", _profile.Caps.SupportsImageLoadFormatted, ProfileSource);
        // 11-05 #1485（45bed0f5e）给 IGpuAccessor 加了这一问、接口缺省 true，直连 profile 没有对应能力（DirectDeviceCaps 未采 shaderStorageImageWriteWithoutFormat、
        //   profile JSON 严格键里也没有），合入后安卓直连实际按 true 翻译。这里显式写出同一值、记明来源，行为与合入后一致；接设备能力由 #1485 作者另做
        public bool QueryHostSupportsImageStoreFormatted() => Record("QueryHostSupportsImageStoreFormatted", "", true, "direct-v1:image-store-formatted 未接设备能力（与 #1485 合入时接口缺省一致）");
        public bool QueryHostSupportsLayerVertexTessellation() => Record("QueryHostSupportsLayerVertexTessellation", "", _profile.Caps.SupportsLayerVertexTessellation, ProfileSource);
        public bool QueryHostSupportsNonConstantTextureOffset() => Record("QueryHostSupportsNonConstantTextureOffset", "", _profile.Caps.SupportsNonConstantTextureOffset, ProfileSource);
        public bool QueryHostSupportsScaledVertexFormats() => Record("QueryHostSupportsScaledVertexFormats", "", _profile.Caps.SupportsScaledVertexFormats, ProfileSource);
        public bool QueryHostS2AVertexPull() => Record("QueryHostS2AVertexPull", "", _profile.Caps.S2AVertexPull, ProfileSource);
        public bool QueryHostSupportsSeparateSampler() => Record("QueryHostSupportsSeparateSampler", "", _profile.Caps.SupportsSeparateSampler, ProfileSource);
        public bool QueryHostSupportsShaderBallot() => Record("QueryHostSupportsShaderBallot", "", _profile.Caps.SupportsShaderBallot, ProfileSource);
        public bool QueryHostSupportsShaderBarrierDivergence() => Record("QueryHostSupportsShaderBarrierDivergence", "", _profile.Caps.SupportsShaderBarrierDivergence, ProfileSource);
        public bool QueryHostSupportsShaderFloat64() => Record("QueryHostSupportsShaderFloat64", "", _profile.Caps.SupportsShaderFloat64, ProfileSource);
        public bool QueryHostSupportsShaderNonUniformIndexing() => Record("QueryHostSupportsShaderNonUniformIndexing", "", _profile.Caps.SupportsShaderNonUniformIndexing, ProfileSource);
        public bool QueryHostSupportsSnormBufferTextureFormat() => Record("QueryHostSupportsSnormBufferTextureFormat", "", _profile.Caps.SupportsSnormBufferTextureFormat, ProfileSource);
        public bool QueryHostSupportsTextureGatherOffsets() => Record("QueryHostSupportsTextureGatherOffsets", "", _profile.Caps.SupportsTextureGatherOffsets, ProfileSource);
        public bool QueryHostSupportsTextureShadowLod() => Record("QueryHostSupportsTextureShadowLod", "", _profile.Caps.SupportsTextureShadowLod, ProfileSource);
        public bool QueryHostSupportsTransformFeedback() => Record("QueryHostSupportsTransformFeedback", "", _profile.Caps.SupportsTransformFeedback, ProfileSource);
        public bool QueryHostSupportsViewportIndexVertexTessellation() => Record("QueryHostSupportsViewportIndexVertexTessellation", "", _profile.Caps.SupportsViewportIndexVertexTessellation, ProfileSource);
        public bool QueryHostSupportsViewportMask() => Record("QueryHostSupportsViewportMask", "", _profile.Caps.SupportsViewportMask, ProfileSource);
        public bool QueryHostSupportsDepthClipControl() => Record("QueryHostSupportsDepthClipControl", "", _profile.Caps.SupportsDepthClipControl, ProfileSource);

        // ---------- textures / samplers ----------
        // 直连宿主按 NVN 组合纹理槽给事实：handle=8+2*slot、cbufSlot=-1。着色器把同一个
        // 句柄经 c2 驱动句柄表读取时，查询会带 cbufSlot=2；handle 仍落在同一个组合槽
        // （nvn_vk_first_draw 的 handleIndex→nvn_tex_slot 表）。所以只有 c2 查询没有精确
        // 事实时，才回落到同 (stage, handle) 的直接事实。别的常量缓冲（游戏自己的 UBO，槽 3..18）
        // 里同一个字偏移只是巧合，不是那个组合槽：不借事实（#999：c4 字节 0x20 的句柄曾被当成组合槽 0 绑上）。
        // 没有同句柄直接事实仍然是缺事实，不猜槽位、也不跨句柄借事实。
        private const int HandleTableCbuf = 2;
        // 立即句柄（cbufSlot −1 = 默认贴图缓冲 c2，Ryujinx TextureHandle.UnpackSlots(−1, TextureBufferIndex)）落在 c2 的分离贴图表
        //   （0x168 + 8 槽，字 90..344 偶）：读的就是那个分离贴图槽的句柄字（采样器位为 0，取尺寸 / texelFetch 常见），
        //   宿主按 (字, cbufSlot 2, separate) 给的事实就是它的事实（同 c2 查询回落到 −1 组合事实的对称规则）。空轨 2nd 9000：fs handle 90 / 92 / 124。
        private static bool IsSeparateTextureWord(int word) => word >= 0x168 / 4 && word < 0x568 / 4 && (word & 1) == 0;
        // 贴图事实的每一次查表都记一条依赖（同一 (阶段, 句柄, cbuf) 只记第一次）：「查过这个位置，有 / 没有」。
        //   编译器读贴图事实只经这三个入口（FindTexture / HasDirectTextureFact / HasTextureFact，都按 (阶段, 句柄, cbuf) 查），
        //   所以这组记录就是「结果依赖哪些事实」的完整集合——没查过的位置绑着什么都不影响结果；查过但没有，也是依赖（有了就可能换分支）。
        //   宿主按它算复用键（nvk_shader_fact_cache.h 的探查键），只取这些位置上的事实，分离贴图表 / 高位槽也能复用（12-12）。
        private readonly HashSet<(int, int)> _probed = new();
        private void Probe(int handle, int cbufSlot, bool hit)
        {
            if (_probed.Add((handle, cbufSlot)))
                Record("ProbeTexture", $"handle={handle},cbufSlot={cbufSlot}", hit ? "hit" : "miss",
                    "texture-probe:" + _stage.Stage + ":" + handle + ":" + cbufSlot);
        }
        private DirectTextureFact FindTexture(int handle, int cbufSlot)
        {
            DirectTextureFact fact = _program.Textures.FirstOrDefault(t =>
                t.Stage == _stage.Stage && t.Handle == handle && t.CbufSlot == cbufSlot);
            Probe(handle, cbufSlot, fact != null);
            return fact;
        }

        // 贴图事实按 (阶段, 句柄, cbuf) 查：先精确，再按 c2 / 分离表 / 用户 UBO 的已知坐标回落。
        //   所有 FindTexture 都记 ProbeTexture 依赖；找不到回 null（调用方决定是缺事实报错还是按可选事实处理）。
        private DirectTextureFact FindTextureWithFallback(int handle, int cbufSlot)
        {
            DirectTextureFact fact = FindTexture(handle, cbufSlot);
            if (fact == null && cbufSlot == HandleTableCbuf)
                fact = FindTexture(handle, -1);
            if (fact == null && cbufSlot == -1 && IsSeparateTextureWord(handle))
                fact = FindTexture(handle, HandleTableCbuf) is DirectTextureFact sep && sep.Separate ? sep : null;
            if (fact == null && cbufSlot >= 0)
            {
                if (TrySeparateC2(handle, cbufSlot, out int texWord, out _))
                    fact = FindTexture(texWord, 2);
                else if (TrySeparateConstC2(handle, cbufSlot, out int constTexWord, out _))
                    fact = FindTexture(constTexWord, HandleTableCbuf);
                else if (TrySeparateConstUbo(handle, cbufSlot, out int uboWord, out int uboCbuf, out _))
                    fact = FindTexture(uboWord, uboCbuf);
                else if (TrySeparateUbo(handle, cbufSlot, out int sepWord, out int sepCbuf, out _, out _))
                    fact = FindTexture(sepWord, sepCbuf);
                else if (TrySeparateC2Ubo(handle, cbufSlot, out int mixWord, out _, out _, out _))
                    fact = FindTexture(mixWord, HandleTableCbuf);
            }
            return fact;
        }

        private DirectTextureFact NeedTexture(string method, int handle, int cbufSlot)
        {
            DirectTextureFact fact = FindTextureWithFallback(handle, cbufSlot);
            if (fact != null) return fact;
            // #1594 片 3：类型 3 句柄、贴图字在游戏 UBO 里，缺的是拆开后的精确事实（字, 贴图所在 cbuf）时，MISSING_FACT 里写拆开的坐标，
            //   不写打包坐标：宿主（nvk_shader.c ubo_need_learn）只学「cbuf 3..18、字 < 0x4000」的坐标，打包过的（字高位带类型、cbuf 带高 16 位）它一个也不认，
            //   写了就永远学不到、这份着色器每次现编都 MISSING_FACT。拆开后和普通 UBO 句柄（类型 0）是同一种坐标、同一条学习路径。
            //   事实在却不能取（纹素缓冲 / 分离事实）、或形态不是这一种：仍写打包坐标，宿主不学，原样如实报缺。
            if (TryUnpackConstUbo(handle, cbufSlot, out int missWord, out int missCbuf, out _) && FindTexture(missWord, missCbuf) == null)
                throw Missing(method, $"stage={_stage.Stage},handle={missWord},cbufSlot={missCbuf}");
            //   类型 1 句柄两半都在游戏 UBO（D-H78E）同理：缺的是贴图那一半 (字, cbuf) 的精确事实，写拆开的坐标让宿主学。
            if (TryUnpackSepUbo(handle, cbufSlot, out int sepMissWord, out int sepMissCbuf, out _, out _) && FindTexture(sepMissWord, sepMissCbuf) == null)
                throw Missing(method, $"stage={_stage.Stage},handle={sepMissWord},cbufSlot={sepMissCbuf}");
            throw Missing(method, $"stage={_stage.Stage},handle={handle},cbufSlot={cbufSlot}");
        }

        // #1594：类型 3 句柄（TextureHandleType.SeparateConstantSamplerHandle）= c2 分离贴图表里的贴图字 | 立即数采样器号 << 20。
        //   翻译器给 PackOffsets(贴图字, 采样器号, 3)、PackSlots(贴图所在 cbuf, 0)：第二个偏移是采样器池下标（立即数），不是常量缓冲字，
        //   第二个 cbuf 号没有意义（真机读到的恒为 0），所以只看贴图那一半：贴图在 c2、字在分离贴图表（90..344 偶）、有同字的 c2 分离事实。
        //   同字事实是纹素缓冲（isBuffer）的不取——立即数采样器对纹素缓冲没意义，仍按缺事实拒；采样器号只交给调用方，不参与取事实。
        public bool TrySeparateConstC2(int handle, int cbufSlot, out int texWord, out int samplerIndex)
        {
            texWord = samplerIndex = -1;
            (int word, int sampler, TextureHandleType type) = TextureHandle.UnpackOffsets(handle);
            if (type != TextureHandleType.SeparateConstantSamplerHandle || cbufSlot < 0 ||
                TextureHandle.UnpackSlots(cbufSlot, -1).Item1 != HandleTableCbuf || !IsSeparateTextureWord(word))
                return false;
            DirectTextureFact fact = FindTexture(word, HandleTableCbuf);
            if (fact == null || !fact.Separate || fact.IsBuffer) return false;
            texWord = word; samplerIndex = sampler;
            return true;
        }

        // #1594 片 3：类型 3 句柄的贴图字在游戏自己的 UBO（c3..c18）里。翻译器同样给 PackOffsets(贴图字, 采样器号, 3)、PackSlots(贴图所在 cbuf, 0)；
        //   拆出 (字, 贴图所在 cbuf, 立即数采样器池下标)。只看形态：类型 3、贴图 cbuf 在 3..18；不看事实。
        //   字只有 14 位（0..16383 = 字节 0..65532），不会超出宿主学得到的 64 KiB 范围，所以不另查。贴图 cbuf 是 c2 的另一种（片 1 / 片 2），不在这里。
        private static bool TryUnpackConstUbo(int handle, int cbufSlot, out int word, out int texCbuf, out int samplerIndex)
        {
            word = texCbuf = samplerIndex = -1;
            if (cbufSlot < 0) return false;
            (int w, int sampler, TextureHandleType type) = TextureHandle.UnpackOffsets(handle);
            if (type != TextureHandleType.SeparateConstantSamplerHandle) return false;
            int cbuf = TextureHandle.UnpackSlots(cbufSlot, -1).Item1;
            if (cbuf < DirectShaderCompiler.UserUboFirstCbuf || cbuf > DirectShaderCompiler.UserUboLastCbuf) return false;
            word = w; texCbuf = cbuf; samplerIndex = sampler;
            return true;
        }

        // 取这个句柄的事实：就是宿主按坐标 (字, 贴图所在 cbuf) 给的精确事实（和普通 UBO 句柄同一份：贴图是谁只看那个字的低 20 位，
        //   立即数采样器不改变它）。不借 c2 的分离事实、不借组合槽事实、不借别的 cbuf 的事实；采样器号只交给调用方，不参与取事实。
        //   事实是纹素缓冲（立即数采样器对纹素缓冲没意义）或分离事实（宿主对 UBO 坐标从不给）的不取，仍按缺事实拒。
        public bool TrySeparateConstUbo(int handle, int cbufSlot, out int texWord, out int texCbuf, out int samplerIndex)
        {
            texWord = texCbuf = samplerIndex = -1;
            if (!TryUnpackConstUbo(handle, cbufSlot, out int word, out int cbuf, out int sampler)) return false;
            DirectTextureFact fact = FindTexture(word, cbuf);
            if (fact == null || fact.Separate || fact.IsBuffer) return false;
            texWord = word; texCbuf = cbuf; samplerIndex = sampler;
            return true;
        }

        // D-H78E（#2931）：类型 1 句柄（SeparateSamplerHandle）的两半都在游戏自己的 UBO（c3..c18）里。翻译器给 PackOffsets(贴图字, 采样器字, 1)、
        //   PackSlots(贴图所在 cbuf, 采样器所在 cbuf)；运行时句柄 = 两个字原样相或（Ryujinx TextureBindingsManager.ReadPackedId：类型 1 不移位），
        //   低 20 位贴图号、高 12 位采样器号。第一个偏移是贴图那一半（BindlessElimination 掩码形态把 & 0xFFFFF 的放 src0）。
        //   真机（文明6，Adreno 750）：handle 0x10000000 / 0x10000004 / 0x10018004 / 0x10030000、cbufSlot 0x11000F = 贴图 c15 字 0 / 4、采样器 c16 字 0 / 6 / 12。
        //   只看形态：类型 1、两个 cbuf 都在 3..18；两半都在 c2 的是 TrySeparateC2，一半在 c2 一半在 UBO 的不在这里（仍缺事实）。字只有 14 位，不会超出 64 KiB。
        private static bool TryUnpackSepUbo(int handle, int cbufSlot, out int texWord, out int texCbuf, out int samplerWord, out int samplerCbuf)
        {
            texWord = texCbuf = samplerWord = samplerCbuf = -1;
            if (cbufSlot < 0) return false;
            (int tex, int sampler, TextureHandleType type) = TextureHandle.UnpackOffsets(handle);
            if (type != TextureHandleType.SeparateSamplerHandle) return false;
            (int tc, int sc) = TextureHandle.UnpackSlots(cbufSlot, -1);
            static bool User(int c) => c >= DirectShaderCompiler.UserUboFirstCbuf && c <= DirectShaderCompiler.UserUboLastCbuf;
            if (!User(tc) || !User(sc)) return false;
            texWord = tex; texCbuf = tc; samplerWord = sampler; samplerCbuf = sc;
            return true;
        }

        // 取这个句柄的事实：贴图那一半 (字, 贴图所在 cbuf) 的精确事实（宿主读那个字的低 20 位定贴图，同普通 UBO 句柄）；
        //   采样器那一半只决定采样器号，不参与取事实。纹素缓冲 / 分离事实不取（同类型 3 的 UBO 规则），仍按缺事实拒。
        public bool TrySeparateUbo(int handle, int cbufSlot, out int texWord, out int texCbuf, out int samplerWord, out int samplerCbuf)
        {
            if (!TryUnpackSepUbo(handle, cbufSlot, out texWord, out texCbuf, out samplerWord, out samplerCbuf)) return false;
            DirectTextureFact fact = FindTexture(texWord, texCbuf);
            if (fact != null && !fact.Separate && !fact.IsBuffer) return true;
            texWord = texCbuf = samplerWord = samplerCbuf = -1;
            return false;
        }

        // #3457：类型 1 / 2 句柄的贴图半在 c2 分离贴图表、采样器半在游戏自己的 UBO（c3..c18）。翻译器给 PackOffsets(贴图字, 采样器字, 类型)、
        //   PackSlots(2, 采样器所在 cbuf)；运行时句柄 = 贴图字 | 采样器字（类型 2 = 采样器号，先左移 20；Ryujinx TextureBindingsManager.ReadPackedId），
        //   低 20 位贴图号、高 12 位采样器号。真机（一款大型 3D 游戏，Mali-G720）：handle 0x2000005A / 0x2000405A / 0x2000405C / 0x20028078 / 0x2002807C、
        //   cbufSlot 0xB0002 = 贴图 c2 字 90 / 92 / 120 / 124、采样器号 c10 字 0 / 1 / 10。原先没有这一支：取事实落空、MISSING_FACT 坐标是打包的，宿主学不到，整支拒编。
        //   事实就是那个 c2 分离贴图字的事实（宿主按绑定的分离贴图槽给，cbuf 2、separate）；采样器半只决定采样器号，不参与取事实。
        //   形态全对、事实不在 / 不是分离事实：返回 false，仍按缺事实拒。
        public bool TrySeparateC2Ubo(int handle, int cbufSlot, out int texWord, out int samplerWord, out int samplerCbuf, out bool samplerId)
        {
            texWord = samplerWord = samplerCbuf = -1; samplerId = false;
            if (cbufSlot < 0) return false;
            (int tex, int sampler, TextureHandleType type) = TextureHandle.UnpackOffsets(handle);
            if (type != TextureHandleType.SeparateSamplerHandle && type != TextureHandleType.SeparateSamplerId) return false;
            (int tc, int sc) = TextureHandle.UnpackSlots(cbufSlot, -1);
            if (tc != HandleTableCbuf || !IsSeparateTextureWord(tex) ||
                sc < DirectShaderCompiler.UserUboFirstCbuf || sc > DirectShaderCompiler.UserUboLastCbuf) return false;
            DirectTextureFact fact = FindTexture(tex, HandleTableCbuf);
            if (fact == null || !fact.Separate) return false;
            texWord = tex; samplerWord = sampler; samplerCbuf = sc; samplerId = type == TextureHandleType.SeparateSamplerId;
            return true;
        }

        // The packed operands can occur in either order; require one from each c2 table
        // and the same stage-specific separate texture fact used by translation.
        public bool TrySeparateC2(int handle, int cbufSlot, out int texWord, out int samplerSlot)
        {
            texWord = samplerSlot = -1;
            (int texBuffer, int sampBuffer) = TextureHandle.UnpackSlots(cbufSlot, -1);
            (int a, int b, TextureHandleType type) = TextureHandle.UnpackOffsets(handle);
            const int textureStart = 0x168 / 4, samplerStart = 0x568 / 4, samplerEnd = 0x968 / 4;
            bool IsTextureWord(int w) => w >= textureStart && w < samplerStart && (w & 1) == 0;
            bool IsSamplerWord(int w) => w >= samplerStart && w < samplerEnd && (w & 1) == 0;
            if (texBuffer != 2 || sampBuffer != 2 || type != TextureHandleType.SeparateSamplerHandle) return false;
            int t, s;
            if (IsTextureWord(a) && IsSamplerWord(b)) { t = a; s = b; }
            else if (IsSamplerWord(a) && IsTextureWord(b)) { t = b; s = a; }
            else return false;
            DirectTextureFact fact = FindTexture(t, 2);
            if (fact == null || !fact.Separate) return false;
            texWord = t; samplerSlot = (s - samplerStart) / 2;
            return true;
        }

        // 反射到 cbuf 句柄时能否当作同一个组合槽：只认经 c2 句柄表读的、且有同句柄直接事实
        public bool HasDirectTextureFact(int handle, int cbufSlot) => cbufSlot == HandleTableCbuf &&
            FindTexture(handle, -1) != null;
        // 是否有这个 c2 字本身的精确事实（运行时句柄从驱动句柄表读；类型 / 格式由翻译期的同字事实给出）
        public bool HasTextureFact(int handle, int cbufSlot) => FindTexture(handle, cbufSlot) != null;

        public SamplerType QuerySamplerType(int handle, int cbufSlot = -1) =>
            Record("QuerySamplerType", $"handle={handle},cbufSlot={cbufSlot}",
                NeedTexture("QuerySamplerType", handle, cbufSlot).SamplerType,
                "texture-fact:" + _stage.Stage + ":" + handle + ":" + cbufSlot);
        public bool QueryTextureIsBuffer(int handle, int cbufSlot = -1) =>
            Record("QueryTextureIsBuffer", $"handle={handle},cbufSlot={cbufSlot}",
                NeedTexture("QueryTextureIsBuffer", handle, cbufSlot).IsBuffer,
                "texture-fact:" + _stage.Stage + ":" + handle + ":" + cbufSlot);
        public bool QueryTextureCoordNormalized(int handle, int cbufSlot = -1) =>
            Record("QueryTextureCoordNormalized", $"handle={handle},cbufSlot={cbufSlot}",
                NeedTexture("QueryTextureCoordNormalized", handle, cbufSlot).Normalized,
                "texture-fact:" + _stage.Stage + ":" + handle + ":" + cbufSlot);
        public TextureFormat QueryTextureFormat(int handle, int cbufSlot = -1)
        {
            TextureFormat f = NeedTexture("QueryTextureFormat", handle, cbufSlot).Format;
            // 图像读写才查格式：采样专用贴图（事实里格式 Unknown）被当图像用，格式确实无来源
            if (f == TextureFormat.Unknown) throw Missing("QueryTextureFormat", $"stage={_stage.Stage},handle={handle},cbufSlot={cbufSlot},format=Unknown");
            return Record("QueryTextureFormat", $"handle={handle},cbufSlot={cbufSlot}", f, "texture-fact:" + _stage.Stage + ":" + handle + ":" + cbufSlot);
        }
        public TextureFormat QueryS2ASampledTextureFormat(int handle, int cbufSlot = -1) =>
            Record("QueryS2ASampledTextureFormat", $"handle={handle},cbufSlot={cbufSlot}",
                NeedTexture("QueryS2ASampledTextureFormat", handle, cbufSlot).Format,
                "texture-fact:" + _stage.Stage + ":" + handle + ":" + cbufSlot);
        // 存储图像格式覆盖：只对事实里点名 BGRA8 家族（TextureFormat.Bgra8Unorm）返回该格式，让翻译器声明 Rgba8
        //   并在 imageLoad / imageStore 里互换 R/B；其余格式与缺事实都回 Unknown（旧行为，不把可选查询变成 MISSING_FACT）。
        public TextureFormat QueryS2AStorageImageFormat(int handle, int cbufSlot = -1)
        {
            DirectTextureFact fact = FindTextureWithFallback(handle, cbufSlot);
            TextureFormat f = fact != null && fact.Format == TextureFormat.Bgra8Unorm ? fact.Format : TextureFormat.Unknown;
            return Record("QueryS2AStorageImageFormat", $"handle={handle},cbufSlot={cbufSlot}", f,
                fact != null ? "texture-fact:" + _stage.Stage + ":" + handle + ":" + cbufSlot : "unbound");
        }
        // 请求里的池长（整池数组的长度据此判定，见 DirectShaderCompiler.ResolvePoolSlots）
        public int TexturePoolLength => _program.TextureArrayLength;
        public int SamplerPoolLength => _program.SamplerArrayLength;
        // 整池图像的第二次发射包含布局尾项，原请求和绑定合同里的池容量不变。
        internal int TextureDescriptorCount { get; init; }
        public int QueryTextureArrayLengthFromPool() =>
            Record("QueryTextureArrayLengthFromPool", "stage=" + _stage.Stage, TextureDescriptorCount, "texture-pool-capacity");
        public int QuerySamplerArrayLengthFromPool() =>
            Record("QuerySamplerArrayLengthFromPool", "stage=" + _stage.Stage, _program.SamplerArrayLength, "sampler-pool-capacity");
        public int QueryTextureArrayLengthFromBuffer(int slot)
        {
            int length = 0;
            bool found = _program.StageTextureBufferLengths.TryGetValue(_stage.Stage, out var stageLengths) &&
                         stageLengths.TryGetValue(slot, out length);
            if (!found && !_program.TextureBufferLengths.TryGetValue(slot, out length))
                throw Missing("QueryTextureArrayLengthFromBuffer", "stage=" + _stage.Stage + ",slot=" + slot);   // 宿主按 (阶段, 槽) 学（nvk_shader.c ubo_need_learn）
            return Record("QueryTextureArrayLengthFromBuffer", "slot=" + slot, length, "texture-buffer-lengths:" + slot);
        }

        // ---------- transform feedback ----------
        public bool QueryTransformFeedbackEnabled() =>
            Record("QueryTransformFeedbackEnabled", "stage=" + _stage.Stage, _program.TransformFeedbackEnabled, "transformFeedbackEnabled");
        // 变换反馈布局：本阶段控制段里 NVN 编译器写的四个缓冲（同 iOS 离线链 Dsh.TfLayout 的偏移与校验）：
        //   +0x6dc 四个 u16 步长（字节）、+0x6e8 四个 u8 项数；第 b 个缓冲第 i 项：+0xdc+0x80b+i 输出位置（0x20 + 通用输出号）、
        //   +0x4dc+0x80b+i 分量数（从 x 起连续）、+0x2dc+0x80b+i 起始分量（只认 0）。步长必须等于 4 × 分量总数。
        //   换成翻译器要的逐 4 字节一项「属性字号」：通用输出 o 的第 c 分量 = (0x80 + 16o + 4c) / 4 = 0x20 + 4o + c，按缓冲内顺序排。
        //   只有最后一个顶点处理阶段的布局会生效（翻译器按 LastInVertexPipeline 只给它加装饰）；布局不认识的照实记诊断，整条程序具名拒绝。
        private byte[][] _tfLocations; private int[] _tfStrides;
        private void TfLayout()
        {
            if (_tfLocations != null) return;
            _tfLocations = new byte[4][]; _tfStrides = new int[4];
            byte[] ctl = _stage.Control;
            if (!_program.TransformFeedbackEnabled || ctl == null || ctl.Length < 0x6ec) return;
            for (int b = 0; b < 4; b++)
            {
                int stride = BitConverter.ToUInt16(ctl, 0x6dc + 2 * b), n = ctl[0x6e8 + b];
                if (stride == 0) continue;
                var words = new List<byte>(); int comps = 0; bool ok = n >= 1 && n <= 32;
                for (int i = 0; ok && i < n; i++)
                {
                    int loc = ctl[0xdc + 0x80 * b + i], c = ctl[0x4dc + 0x80 * b + i], first = ctl[0x2dc + 0x80 * b + i];
                    if (loc < 0x20 || loc >= 0x40 || c < 1 || c > 4 || first != 0) { ok = false; break; }
                    for (int k = 0; k < c; k++) words.Add((byte)(0x20 + 4 * (loc - 0x20) + k));
                    comps += c;
                }
                if (!ok || stride != 4 * comps)
                {
                    Log($"Transform feedback buffer {b} has a layout of unknown form (stride {stride}, entries {n}).");
                    continue;
                }
                _tfLocations[b] = words.ToArray(); _tfStrides[b] = stride;
            }
        }
        public ReadOnlySpan<byte> QueryTransformFeedbackVaryingLocations(int bufferIndex)
        {
            TfLayout();
            byte[] l = bufferIndex >= 0 && bufferIndex < 4 ? _tfLocations[bufferIndex] : null;
            Record("QueryTransformFeedbackVaryingLocations", "bufferIndex=" + bufferIndex,
                l == null ? "empty" : Convert.ToHexString(l), "stage control transform feedback layout");
            return l ?? ReadOnlySpan<byte>.Empty;
        }
        public int QueryTransformFeedbackStride(int bufferIndex)
        {
            TfLayout();
            return Record("QueryTransformFeedbackStride", "bufferIndex=" + bufferIndex,
                bufferIndex >= 0 && bufferIndex < 4 ? _tfStrides[bufferIndex] : 0, "stage control transform feedback layout");
        }

        // ---------- Switch 2（Ampere / NVN2）----------
        // 只在 TranslationFlags.Ampere 的程序里调（DecoderAmpere / InstEmitAmpere）；本编译器在阶段控制段是 NVN2 的时候开 Ampere（DirectStage.Ampere），
        //   答案与出库链（Dsh.cs Nvn2Job → translator/dmsh_xlate）同口径，事实只来自本阶段的控制段 / c1。Switch 1 程序走到这里就是翻译器出了岔：照旧报缺事实
        public int QueryConstantBuffer1Size() =>
            _stage.Ampere ? Record("QueryConstantBuffer1Size", "", _stage.C1.Length, _stage.C1Source)   // 跳转表最晚止于 c1 末（DecoderAmpere FindBrxTargetsAmpere）
                : throw Missing("QueryConstantBuffer1Size", "not an NVN2 program");
        public int[] QueryAmpereComputeC0Layout()
        {
            if (!_stage.Ampere) throw Missing("QueryAmpereComputeC0Layout", "not an NVN2 program");
            // 只有计算阶段的 c[0] 按程序排驱动常量（出库链只给 cs 带 nvn2_cs）；图形阶段回 null = 翻译器按固定的 NVN 表读 c[0]
            int[] layout = _stage.IsCompute ? S2A.Direct.Nvn2Control.ComputeC0Layout(_stage.Control) : null;
            Record("QueryAmpereComputeC0Layout", "stage=" + _stage.Stage, layout == null ? "null" : string.Join(",", layout), _stage.ControlSource);
            return layout;
        }
        // 任务 / 网格阶段的阶段内存（ISBERD / 0x927 按它寻址）：本编译器不收任务 / 网格阶段（DirectProgram 只认 vs/fs/gs/tcs/tes/cs），回 null = 不是任务 / 网格，
        //   翻译器对 ISBERD 照普通拷贝、对 0x927 报不支持（InstEmitAmpereMem.cs AIsberd / AStageOut）
        public int[] QueryAmpereStageMemory()
        {
            if (!_stage.Ampere) throw Missing("QueryAmpereStageMemory", "not an NVN2 program");
            return Record<int[]>("QueryAmpereStageMemory", "stage=" + _stage.Stage, null, "direct-v1:no task/mesh stages");
        }

        // ---------- telemetry ----------
        public void RegisterTexture(int handle, int cbufSlot)
        {
            _textureHandle = handle;
            DirectTextureFact fact = FindTexture(handle, cbufSlot);
            if (fact == null && cbufSlot == HandleTableCbuf)
                fact = FindTexture(handle, -1);
            if (fact == null && cbufSlot == -1 && IsSeparateTextureWord(handle))
                fact = FindTexture(handle, HandleTableCbuf) is DirectTextureFact sep && sep.Separate ? sep : null;
            Queries.Add(new DirectQuery("RegisterTexture", $"handle={handle},cbufSlot={cbufSlot}",
                fact == null ? "unbound" : "bound", fact == null ? "unbound" : "texture-fact:" + _stage.Stage + ":" + handle + ":" + cbufSlot));
        }

        public void S2AReportStateUse(uint readFlags, uint attrReadMask)
        {
            StateReadFlags |= readFlags;
            AttributeReadMask |= attrReadMask;
            Queries.Add(new DirectQuery("S2AReportStateUse", $"readFlags={readFlags},attrReadMask={attrReadMask}",
                "recorded", "translator"));
        }

        public void Log(string message)
        {
            message ??= "";
            // 顶点 / 曲面阶段读写 ViewportIndex 而本后端不支持：翻译器照 Ryujinx 原语义读回 0、丢掉写入。
            //   直连回放只建 1 个视口（backend_vulkan.c viewportCount = 1），视口号本来就只能是 0，这样译是对的，
            //   不当致命诊断拒掉整条管线（12-02 01006A800016E000：一条顶点着色器写视口号被拒，上屏那笔被跳过、整屏黑）。
            //   几何阶段写视口号仍走 SPIR-V 内建检查具名拒绝（几何阶段多半是真用多视口）。
            if (IsSingleViewportDrop(message))
            {
                ViewportIndexDropped++;
                Queries.Add(new DirectQuery("Log", "", message, "translator: single viewport, viewport index fixed at 0"));
                return;
            }
            // 几何阶段写视口掩码（a[0x3A0]）：掩码选这个图元发往哪些视口。直连回放只建 1 个视口，丢掉写入 = 一律发往视口 0；
            //   掩码不含视口 0 的图元也会画出来（与下一行 Ryujinx 无扩展宿主的行为相同），比整条管线拒掉、整片场景不画近得多。
            //   Ryujinx 在无视图口数组扩展的宿主（AMD / Intel）上也是丢掉写入、读回 0；不当致命诊断拒掉整条管线
            //   （12-10 尼尔机械纪元一局 370 条几何着色器被拒，场景大面积不画）。
            if (message == "Attribute offset 0x3A0 (ViewportMask) is not supported by the host for stage Geometry.")
            {
                ViewportMaskDropped++;
                Queries.Add(new DirectQuery("Log", "", message, "translator: single viewport, viewport mask write dropped"));
                return;
            }
            // 顶点 / 曲面 / 几何阶段写 a[0x5C]：Switch 2 的编译器给大量顶点着色器加了这个输出，含义未知，
            //   下一阶段不读、Maxwell 属性表也没有它。翻译器照 Ryujinx 原语义丢掉写入，苹果端 ShaderBake 同样照常出管线；
            //   不当致命诊断拒掉整条管线（12-06 安卓 vivo 一局 445 条顶点着色器被拒，上屏那笔被跳过、整屏黑）。片元阶段不放。
            if (message == "Attribute offset 0x5C is not valid." && _stage.Stage is "vs" or "tcs" or "tes" or "gs")
            {
                Queries.Add(new DirectQuery("Log", "", message, "translator: a[0x5C] has no host meaning, write dropped"));
                return;
            }
            Diagnostics.Add(message);
            Queries.Add(new DirectQuery("Log", "", message, "translator"));
        }

        public int ViewportIndexDropped { get; private set; }

        public int ViewportMaskDropped { get; private set; }

        // 文案出自 compat 翻译器 AttributeMap.cs 两处「is not supported by the host」，只认 ViewportIndex 与顶点 / 曲面阶段
        private static bool IsSingleViewportDrop(string message) =>
            message.StartsWith("Attribute offset 0x", StringComparison.Ordinal) &&
            message.Contains(" (ViewportIndex) is not supported by the host for stage ", StringComparison.Ordinal) &&
            (message.EndsWith(" stage Vertex.", StringComparison.Ordinal) ||
             message.EndsWith(" stage TessellationControl.", StringComparison.Ordinal) ||
             message.EndsWith(" stage TessellationEvaluation.", StringComparison.Ordinal));
    }
}
