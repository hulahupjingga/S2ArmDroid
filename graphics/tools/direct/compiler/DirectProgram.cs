// 一个 graphics/compute program 的不可变输入快照：代码、控制段、C1、绑定事实与状态。
// 解析只接受显式字段；缺失/未知/超界一律拒绝，不补默认答案。
using Ryujinx.Common.Memory;
using Ryujinx.Graphics.GAL;
using Ryujinx.Graphics.Gpu.Shader;
using Ryujinx.Graphics.Shader;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;

namespace S2A.DirectCompiler
{
    public sealed class DirectStage
    {
        public readonly string Stage;
        public readonly byte[] Code, Control, C1;
        public readonly uint ConstantBufferUse;
        public readonly string CodeSource, ControlSource, C1Source;
        // Switch 2（NVN2）程序：控制段是 NVN2 的（graphics/tools/direct/nvn2/Nvn2Control.cs）。机器码是 Ampere 的，交翻译器的 Ampere 前端（TranslationFlags.Ampere）；
        //   Code 只留指令区（+0x38，图形阶段含 0x80 字节 SPH v4），c1 常量段等代码区尾巴不进翻译器（同出库链 Dsh.cs Nvn2Job）。CodeSource 仍是请求里整段代码的摘要
        public readonly bool Ampere;
        // NVN2 任务 / 网格阶段（"ts" / "ms"）：交翻译器当计算着色器翻，Code 是去掉 0x80 字节 SPH 后的指令区；阶段内存在 Shared/Peer 包装里按 Mesh.Layout 寻址
        public readonly S2A.Direct.Nvn2MeshInfo Mesh;

        public DirectStage(string stage, byte[] code, byte[] control, byte[] c1, uint cbUse)
        {
            Stage = stage; Control = control; C1 = c1; ConstantBufferUse = cbUse;
            CodeSource = "code:sha256:" + Sha256Hex(code);
            ControlSource = "control:sha256:" + Sha256Hex(control);
            C1Source = "c1:sha256:" + Sha256Hex(c1);
            Ampere = S2A.Direct.Nvn2Control.Is(control);
            bool taskMesh = stage == "ts" || stage == "ms";
            if (taskMesh)
            {
                if (!Ampere)
                    throw new DirectCompileException("UNSUPPORTED_PROGRAM", stage + ": task/mesh stages require an NVN2 control segment");
                int ctlStage = S2A.Direct.Nvn2Control.Stage(control);
                int expected = stage == "ts" ? 6 : 7;
                if (ctlStage != expected)
                    throw new DirectCompileException("INVALID_JSON", $"{stage}: control stage byte {ctlStage} does not match (expected {expected})");
                uint instructions = S2A.Direct.Nvn2Control.InstructionBytes(control);
                if (instructions <= 0x80 || instructions % 8 != 0 || instructions > code.Length)
                    throw new DirectCompileException("CONTROL_INVALID",
                        $"{stage}: NVN2 instruction bytes 0x{instructions:x} do not fit the 0x{code.Length:x}-byte code area (needs 0x80 SPH + instructions)");
                try { Mesh = S2A.Direct.Nvn2Mesh.Parse(control, code); }
                catch (Exception e) { throw new DirectCompileException("CONTROL_INVALID", stage + ": " + e.Message); }
                if (Mesh.Threads < 1 || Mesh.Threads > 1024)
                    throw new DirectCompileException("CONTROL_INVALID", $"{stage}: control +0x58 thread count {Mesh.Threads} is outside 1..1024");
                if (stage == "ms")
                {
                    if (Mesh.MaxV < 1 || Mesh.MaxP < 1)
                        throw new DirectCompileException("CONTROL_INVALID", $"{stage}: control max vertices / primitives {Mesh.MaxV} / {Mesh.MaxP} contains zero");
                    if (!Mesh.Vertex.Exists(v => v.N == null))
                        throw new DirectCompileException("CONTROL_INVALID", $"{stage}: SPH OMAP enables no position component");
                    for (int a = 0; a < 32; a++)
                    {
                        bool v = Mesh.Vertex.Exists(x => x.N == a), p = Mesh.Primitive.Exists(x => x.N == a);
                        if (v && p)
                            throw new DirectCompileException("UNSUPPORTED_PROGRAM", $"{stage}: attribute {a} is both per-vertex and per-primitive");
                    }
                }
                byte[] body = code.AsSpan(0x80, (int)instructions - 0x80).ToArray();
                if (S2A.Direct.Nvn2Mesh.OwnShared(body))
                    throw new DirectCompileException("UNSUPPORTED_PROGRAM",
                        $"{stage}: instruction stream contains its own shared-memory access (LDS / STS / ATOMS) over the stage memory");
                Code = body;
                return;
            }
            if (Ampere)
            {
                if (control.Length < 0xbc)
                    throw new DirectCompileException("MISSING_FACT", stage + ": NVN2 control segment is shorter than 0xbc");
                uint instructions = S2A.Direct.Nvn2Control.InstructionBytes(control);
                if (instructions == 0 || instructions % 8 != 0 || instructions > code.Length || (stage != "cs" && instructions <= 0x80))
                    throw new DirectCompileException("CONTROL_INVALID", $"{stage}: NVN2 instruction bytes 0x{instructions:x} do not fit the 0x{code.Length:x}-byte code area");
                code = code.AsSpan(0, (int)instructions).ToArray();
            }
            Code = code;
        }

        public static string Sha256Hex(byte[] bytes) => Convert.ToHexStringLower(Sha256.HashData(bytes));

        public bool IsFragment => Stage == "fs";
        public bool IsVertex => Stage == "vs";
        public bool IsCompute => Stage == "cs";
        public bool IsTask => Stage == "ts";
        public bool IsMesh => Stage == "ms";
    }

    public sealed class DirectTextureFact
    {
        public readonly string Stage;
        public readonly int Handle, CbufSlot;
        public readonly SamplerType SamplerType;
        public readonly TextureFormat Format;
        public readonly bool IsBuffer, Normalized, Separate;
        public readonly int ArrayLength;

        public DirectTextureFact(string stage, int handle, int cbufSlot, SamplerType samplerType,
            TextureFormat format, bool isBuffer, bool normalized, bool separate, int arrayLength)
        {
            Stage = stage; Handle = handle; CbufSlot = cbufSlot; SamplerType = samplerType;
            Format = format; IsBuffer = isBuffer; Normalized = normalized; Separate = separate;
            ArrayLength = arrayLength;
        }
    }

    public sealed class DirectGraphicsFacts
    {
        public readonly GpuGraphicsState State;
        public readonly bool HasUnalignedStorageBuffer;
        // S2A：颜色目标 0 的 NVN 高级混合（可选键 advancedBlend：位 0–7 模式、8–9 重叠、10 源已预乘；没有 = 0 = 没开，IGpuAccessor.QueryS2AAdvancedBlend）
        public readonly int AdvancedBlend;

        public DirectGraphicsFacts(GpuGraphicsState state, bool hasUnalignedStorageBuffer, int advancedBlend = 0)
        { State = state; HasUnalignedStorageBuffer = hasUnalignedStorageBuffer; AdvancedBlend = advancedBlend; }

        public static readonly string[] Keys =
        [
            "earlyZForce", "topology", "tessCw", "tessPatchType", "tessSpacing",
            "alphaToCoverageEnable", "alphaToCoverageDitherEnable", "viewportTransformDisable", "depthMode",
            "programPointSizeEnable", "pointSize", "alphaTestCompare", "alphaTestReference",
            "attributeTypes", "hasConstantBufferDrawParameters", "fragmentOutputTypes",
            "dualSourceBlendEnable", "yNegateEnabled", "originUpperLeft", "halvePrimitiveId",
            "hasUnalignedStorageBuffer", "advancedBlend",
        ];

        public static DirectGraphicsFacts Parse(JsonElement e, string where)
        {
            JsonStrict.OnlyKeys(e, where, Keys);
            Array32<AttributeType> attrs = default;
            JsonElement attributeTypes = JsonStrict.Array(e, "attributeTypes", where);
            if (attributeTypes.GetArrayLength() != 32)
                throw new DirectCompileException("INVALID_JSON", where + ".attributeTypes must have 32 entries");
            for (int i = 0; i < 32; i++)
                attrs[i] = EnumValue<AttributeType>(attributeTypes[i], where + ".attributeTypes[" + i + "]");
            Array8<AttributeType> outputs = default;
            JsonElement fragmentOutputTypes = JsonStrict.Array(e, "fragmentOutputTypes", where);
            if (fragmentOutputTypes.GetArrayLength() != 8)
                throw new DirectCompileException("INVALID_JSON", where + ".fragmentOutputTypes must have 8 entries");
            for (int i = 0; i < 8; i++)
                outputs[i] = EnumValue<AttributeType>(fragmentOutputTypes[i], where + ".fragmentOutputTypes[" + i + "]");
            var state = new GpuGraphicsState(
                earlyZForce: JsonStrict.Bool(e, "earlyZForce", where),
                topology: EnumValue<InputTopology>(e, "topology", where),
                tessCw: JsonStrict.Bool(e, "tessCw", where),
                tessPatchType: EnumValue<TessPatchType>(e, "tessPatchType", where),
                tessSpacing: EnumValue<TessSpacing>(e, "tessSpacing", where),
                alphaToCoverageEnable: JsonStrict.Bool(e, "alphaToCoverageEnable", where),
                alphaToCoverageDitherEnable: JsonStrict.Bool(e, "alphaToCoverageDitherEnable", where),
                viewportTransformDisable: JsonStrict.Bool(e, "viewportTransformDisable", where),
                depthMode: JsonStrict.Bool(e, "depthMode", where),
                programPointSizeEnable: JsonStrict.Bool(e, "programPointSizeEnable", where),
                pointSize: JsonStrict.Float(e, "pointSize", where),
                alphaTestCompare: EnumValue<AlphaTestOp>(e, "alphaTestCompare", where),
                alphaTestReference: JsonStrict.Float(e, "alphaTestReference", where),
                attributeTypes: attrs,
                hasConstantBufferDrawParameters: JsonStrict.Bool(e, "hasConstantBufferDrawParameters", where),
                fragmentOutputTypes: outputs,
                dualSourceBlendEnable: JsonStrict.Bool(e, "dualSourceBlendEnable", where),
                yNegateEnabled: JsonStrict.Bool(e, "yNegateEnabled", where),
                originUpperLeft: JsonStrict.Bool(e, "originUpperLeft", where),
                halvePrimitiveId: JsonStrict.Bool(e, "halvePrimitiveId", where));
            int advancedBlend = e.TryGetProperty("advancedBlend", out _) ? JsonStrict.Int(e, "advancedBlend", where, 1, 0x7ff) : 0;   // 只在开时出现：别的程序请求逐字节不变
            return new DirectGraphicsFacts(state, JsonStrict.Bool(e, "hasUnalignedStorageBuffer", where), advancedBlend);
        }

        private static T EnumValue<T>(JsonElement value, string where) where T : struct, Enum
        {
            if (value.ValueKind != JsonValueKind.String || !Enum.TryParse(value.GetString(), false, out T result))
                throw new DirectCompileException("INVALID_JSON", where + " is not a known " + typeof(T).Name);
            return result;
        }

        private static T EnumValue<T>(JsonElement parent, string name, string where) where T : struct, Enum
        {
            if (!parent.TryGetProperty(name, out JsonElement value))
                throw new DirectCompileException("MISSING_FIELD", where + "." + name + " is missing");
            return EnumValue<T>(value, where + "." + name);
        }
    }

    public sealed class DirectComputeFacts
    {
        public readonly int LocalSizeX, LocalSizeY, LocalSizeZ, LocalMemoryBytes, SharedMemoryBytes;
        public readonly bool HasUnalignedStorageBuffer;
        public DirectComputeFacts(int x, int y, int z, int local, int shared, bool hasUnalignedStorageBuffer)
        { LocalSizeX = x; LocalSizeY = y; LocalSizeZ = z; LocalMemoryBytes = local; SharedMemoryBytes = shared; HasUnalignedStorageBuffer = hasUnalignedStorageBuffer; }
        internal GpuChannelComputeState State => new(LocalSizeX, LocalSizeY, LocalSizeZ, LocalMemoryBytes, SharedMemoryBytes, HasUnalignedStorageBuffer);

        public static DirectComputeFacts Parse(JsonElement e, string where, DirectProfile profile)
        {
            JsonStrict.OnlyKeys(e, where, "localSize", "localMemoryBytes", "sharedMemoryBytes", "hasUnalignedStorageBuffer");
            JsonElement size = JsonStrict.Array(e, "localSize", where);
            if (size.GetArrayLength() != 3)
                throw new DirectCompileException("INVALID_JSON", where + ".localSize must have three entries");
            int x = JsonStrict.Int(size[0], where + ".localSize[0]"), y = JsonStrict.Int(size[1], where + ".localSize[1]"),
                z = JsonStrict.Int(size[2], where + ".localSize[2]");
            if (x < 1 || y < 1 || z < 1 || x > 1024 || y > 1024 || z > 1024 || (long)x * y * z > 1024)
                throw new DirectCompileException("UNSUPPORTED_PROGRAM", where + ".localSize is outside the 1024-invocation contract");
            int local = JsonStrict.Int(e, "localMemoryBytes", where, 0, 1 << 20);
            // 客体口径是 48 KiB；设备的真实上限在翻译后用于 spill，无法 spill 时保留实际值报红。
            int shared = JsonStrict.Int(e, "sharedMemoryBytes", where, 0, 48 * 1024);
            return new DirectComputeFacts(x, y, z, local, shared, JsonStrict.Bool(e, "hasUnalignedStorageBuffer", where));
        }
    }

    public sealed class DirectProgram
    {
        public readonly string Kind;
        public readonly DirectStage[] Stages;   // graphics: NVN 槽顺序；compute: cs
        public readonly DirectGraphicsFacts Graphics;
        public readonly DirectComputeFacts Compute;
        public readonly DirectTextureFact[] Textures;
        public readonly Dictionary<int, int> TextureBufferLengths;
        // 用户常量缓冲里的贴图句柄表长度：阶段名 → cbuf 槽号 → 8 字节项数（QueryTextureArrayLengthFromBuffer）。
        // VS / FS 的同一 cbuf 槽可绑不同大小的范围，不能共用一个按槽号的字典。
        public readonly Dictionary<string, Dictionary<int, int>> StageTextureBufferLengths;
        public readonly int SamplerArrayLength, TextureArrayLength;
        public readonly bool TransformFeedbackEnabled;

        private DirectProgram(string kind, DirectStage[] stages, DirectGraphicsFacts graphics, DirectComputeFacts compute,
            DirectTextureFact[] textures, Dictionary<int, int> textureBufferLengths,
            Dictionary<string, Dictionary<int, int>> stageTextureBufferLengths, int samplerArrayLength,
            int textureArrayLength, bool transformFeedbackEnabled)
        {
            Kind = kind; Stages = stages; Graphics = graphics; Compute = compute; Textures = textures;
            TextureBufferLengths = textureBufferLengths;
            StageTextureBufferLengths = stageTextureBufferLengths;
            SamplerArrayLength = samplerArrayLength;
            TextureArrayLength = textureArrayLength; TransformFeedbackEnabled = transformFeedbackEnabled;
        }

        public DirectStage StageOf(string stage) => Stages.FirstOrDefault(s => s.Stage == stage);

        public static DirectProgram Parse(JsonElement e, string where, DirectProfile profile, int requestVersion = 1)
        {
            JsonStrict.OnlyKeys(e, where, "kind", "stages", "graphicsState", "computeState", "textures",
                "samplerArrayLength", "textureArrayLength", "textureBufferLengths", "stageTextureBufferLengths",
                "transformFeedbackEnabled");
            string kind = JsonStrict.String(e, "kind", where, 15);
            if (kind != "graphics" && kind != "compute")
                throw new DirectCompileException("UNSUPPORTED_PROGRAM", where + ".kind must be graphics or compute");
            JsonElement stagesJson = JsonStrict.Array(e, "stages", where);
            if (stagesJson.GetArrayLength() < 1 || stagesJson.GetArrayLength() > 6)
                throw new DirectCompileException("RESOURCE_LIMIT", where + ".stages must have 1..6 entries");
            if (requestVersion == 2 && (kind != "graphics" || stagesJson.GetArrayLength() != 5))
                throw new DirectCompileException("INVALID_JSON", where + ".stages v2 requires five graphics slots");
            var stages = new List<DirectStage>();
            long snapshotBytes = 0;
            int slotIndex = 0;
            foreach (JsonElement stageJson in stagesJson.EnumerateArray())
            {
                int stageSlot = slotIndex++;
                string sw = where + ".stages[" + stageSlot + "]";
                if (requestVersion == 2 && stageJson.ValueKind == JsonValueKind.Null) continue;
                JsonStrict.OnlyKeys(stageJson, sw, "stage", "code", "control", "c1", "constantBufferUse");
                string stage = JsonStrict.String(stageJson, "stage", sw, 3);
                if (stage != "vs" && stage != "fs" && stage != "cs" &&
                    !(requestVersion == 2 && (stage is "gs" or "tcs" or "tes" or "ts" or "ms")))
                    throw new DirectCompileException("UNSUPPORTED_PROGRAM", sw + ".stage " + stage + " is not implemented");
                if (requestVersion == 2)
                {
                    string[] slots = { "vs", "fs", "gs", "tcs/ts", "tes/ms" };
                    bool slotOk = stageSlot switch
                    {
                        0 => stage == "vs",
                        1 => stage == "fs",
                        2 => stage == "gs",
                        3 => stage is "tcs" or "ts",
                        4 => stage is "tes" or "ms",
                        _ => false,
                    };
                    if (!slotOk)
                        throw new DirectCompileException("INVALID_JSON", sw + ".stage " + stage + " does not match its NVN slot (" + slots[Math.Min(stageSlot, 4)] + ")");
                }
                if (stages.Any(s => s.Stage == stage))
                    throw new DirectCompileException("INVALID_JSON", sw + ".stage duplicates " + stage);
                byte[] code = JsonStrict.Base64(stageJson, "code", sw, 16 << 20);
                byte[] control = JsonStrict.Base64(stageJson, "control", sw, 64 << 10);
                byte[] c1 = JsonStrict.Base64(stageJson, "c1", sw, 64 << 10);
                if (code.Length == 0 || code.Length % 4 != 0 || code.Length > 16 << 20)
                    throw new DirectCompileException("RESOURCE_LIMIT", sw + ".code must be non-empty, 4-byte aligned and < 16 MiB");
                if (stage != "cs" && code.Length < 0x50)
                    throw new DirectCompileException("INVALID_JSON", sw + ".code has no 0x50-byte Maxwell header");
                if (requestVersion == 2 && (stage is "vs" or "tcs" or "tes" or "gs" or "fs"))
                {
                    int expectedStage = stage switch { "vs" => 1, "tcs" => 2, "tes" => 3, "gs" => 4, "fs" => 5, _ => -1 };
                    if (((BitConverter.ToUInt32(code, 0) >> 10) & 15) != expectedStage)
                        throw new DirectCompileException("INVALID_JSON", sw + ".code header does not match stage");
                }
                if (control.Length == 0)
                    throw new DirectCompileException("MISSING_FIELD", sw + ".control snapshot is empty");
                snapshotBytes += code.Length + control.Length + c1.Length;
                if (snapshotBytes > 16 << 20)
                    throw new DirectCompileException("RESOURCE_LIMIT", where + " snapshot exceeds 16 MiB");
                // 常量缓冲掩码必须是完整 32 位：旧实现截在 0x1F（只表达 0..4 号），
                // 阶段绑定了 >=5 号 cbuf 时信息丢失，生成的着色器与运行时 layout 对不上，
                // 真机表现就是 Adreno “Bind group info mismatches the shader source for symbol fp_c1”
                // → vkCreateGraphicsPipelines failed → abort。
                uint cbUse = JsonStrict.UInt32(stageJson, "constantBufferUse", sw, 0, 0xFFFFFFFFu);
                stages.Add(new DirectStage(stage, code, control, c1, cbUse));
            }
            if (kind == "compute")
            {
                if (stages.Count != 1 || !stages[0].IsCompute)
                    throw new DirectCompileException("UNSUPPORTED_PROGRAM", where + ": compute program must contain exactly cs");
            }
            else
            {
                // v1 接 VS+FS 或只有 VS。v2 也接几何、VS 与成对细分阶段，以及 NVN2 任务 / 网格阶段（ts+ms，片元可选）。
                bool vsFs = stages.Count == 2 && stages.Any(s => s.IsVertex) && stages.Any(s => s.IsFragment);
                bool vsOnly = stages.Count == 1 && stages[0].IsVertex;
                bool vsGsFs = requestVersion == 2 && stages.Count == 3 && stages.Any(s => s.IsVertex) &&
                              stages.Any(s => s.IsFragment) && stages.Any(s => s.Stage == "gs");
                bool tess = requestVersion == 2 && stages.Any(s => s.IsVertex) &&
                            stages.Any(s => s.Stage == "tcs") && stages.Any(s => s.Stage == "tes");
                bool meshGroup = requestVersion == 2 && stages.Any(s => s.IsMesh) &&
                                 stages.All(s => s.Stage is "ts" or "ms" or "fs");
                bool taskOnly = stages.Any(s => s.IsTask) && !stages.Any(s => s.IsMesh);
                if (taskOnly)
                    throw new DirectCompileException("UNSUPPORTED_PROGRAM", where + ": a task stage requires a mesh stage");
                if (!vsFs && !vsOnly && !vsGsFs && !tess && !meshGroup)
                    throw new DirectCompileException("UNSUPPORTED_PROGRAM", where + ": graphics requires VS and paired TCS/TES when tessellating, or NVN2 ts+ms");
                if (stages.Any(s => s.IsTask) && stages.Any(s => s.IsMesh))
                {
                    DirectStage ts = stages.First(s => s.IsTask), ms = stages.First(s => s.IsMesh);
                    if (ms.Mesh.Task != true)
                        throw new DirectCompileException("CONTROL_MISMATCH", where + ": task stage present but mesh control +0x5e says no task shader");
                    if (ts.Mesh.Payload != ms.Mesh.Payload)
                        throw new DirectCompileException("CONTROL_MISMATCH", where + $": task payload {ts.Mesh.Payload} differs from mesh payload {ms.Mesh.Payload}");
                }
                else if (stages.Any(s => s.IsMesh) && stages.First(s => s.IsMesh).Mesh.Task)
                    throw new DirectCompileException("CONTROL_MISMATCH", where + ": mesh control +0x5e expects a task shader but the program binds no task stage");
                if (requestVersion == 1) stages = stages.OrderBy(s => s.IsVertex ? 0 : 1).ToList();
            }
            bool tf = JsonStrict.Bool(e, "transformFeedbackEnabled", where);
            // 变换反馈：设备启用了 VK_EXT_transform_feedback 才编（各阶段从自己的控制段取布局，见 DirectGpuAccessor）；没启用照旧具名拒绝
            if (tf && !profile.Caps.SupportsTransformFeedback)
                throw new DirectCompileException("UNSUPPORTED_PROGRAM", where + ".transformFeedbackEnabled needs a device with VK_EXT_transform_feedback enabled");

            DirectGraphicsFacts graphics = kind == "graphics"
                ? DirectGraphicsFacts.Parse(JsonStrict.Object(e, "graphicsState", where), where + ".graphicsState") : null;
            DirectComputeFacts compute = kind == "compute"
                ? DirectComputeFacts.Parse(JsonStrict.Object(e, "computeState", where), where + ".computeState", profile) : null;

            JsonElement texturesJson = JsonStrict.Array(e, "textures", where);
            var textures = new List<DirectTextureFact>();
            foreach (JsonElement t in texturesJson.EnumerateArray())
            {
                string tw = where + ".textures[" + textures.Count + "]";
                JsonStrict.OnlyKeys(t, tw, "stage", "handle", "cbufSlot", "samplerType", "format",
                    "isBuffer", "normalized", "separate", "arrayLength");
                string stageName = JsonStrict.String(t, "stage", tw, 3);
                if (!stages.Any(s => s.Stage == stageName))
                    throw new DirectCompileException("INVALID_JSON", tw + ".stage is not part of this program");
                string samplerText = JsonStrict.String(t, "samplerType", tw, 31);
                string formatText = JsonStrict.String(t, "format", tw, 63);
                // Unknown = 采样专用贴图（BC / sRGB / 深度 …，不在 TextureFormat 枚举里）：采样器类型、归一化照用；图像读写查格式时才缺事实（DirectGpuAccessor.QueryTextureFormat）
                if (!Enum.TryParse(formatText, false, out TextureFormat format))
                    throw new DirectCompileException("MISSING_FACT", tw + ".format is not a TextureFormat name");
                int handle = JsonStrict.Int(t, "handle", tw, 0, int.MaxValue);
                int cbufSlot = JsonStrict.Int(t, "cbufSlot", tw, -1, int.MaxValue);
                bool packedUserUbo = false;
                if (cbufSlot >= 0)
                {
                    (_, _, TextureHandleType hType) = TextureHandle.UnpackOffsets(handle);
                    if (hType == TextureHandleType.SeparateSamplerHandle || hType == TextureHandleType.SeparateSamplerId)
                    {
                        (int cb0, int cb1) = TextureHandle.UnpackSlots(cbufSlot, -1);
                        packedUserUbo = cb0 >= DirectShaderCompiler.UserUboFirstCbuf && cb0 <= DirectShaderCompiler.UserUboLastCbuf &&
                                        cb1 >= DirectShaderCompiler.UserUboFirstCbuf && cb1 <= DirectShaderCompiler.UserUboLastCbuf;
                    }
                }
                if (!packedUserUbo)
                {
                    if (handle > (1 << 20))
                        throw new DirectCompileException("MISSING_FIELD", tw + ".handle is missing or outside 0.." + (1 << 20));
                    if (cbufSlot > (1 << 20))
                        throw new DirectCompileException("MISSING_FIELD", tw + ".cbufSlot is missing or outside -1.." + (1 << 20));
                }
                var fact = new DirectTextureFact(stageName, handle, cbufSlot, ParseSamplerType(samplerText, tw),
                    format, JsonStrict.Bool(t, "isBuffer", tw), JsonStrict.Bool(t, "normalized", tw),
                    JsonStrict.Bool(t, "separate", tw), JsonStrict.Int(t, "arrayLength", tw, 1, 65536));
                textures.Add(fact);
            }
            var bufferLengths = new Dictionary<int, int>();
            if (e.TryGetProperty("textureBufferLengths", out JsonElement lengths))
            {
                if (lengths.ValueKind != JsonValueKind.Object)
                    throw new DirectCompileException("INVALID_JSON", where + ".textureBufferLengths is not an object");
                foreach (JsonProperty property in lengths.EnumerateObject())
                {
                    if (!int.TryParse(property.Name, out int slot) || slot < 0 || slot > 1 << 20 ||
                        property.Value.ValueKind != JsonValueKind.Number || !property.Value.TryGetInt32(out int length) ||
                        length < 1 || length > 1 << 20)
                        throw new DirectCompileException("INVALID_JSON", where + ".textureBufferLengths entry is invalid");
                    bufferLengths[slot] = length;
                }
            }
            var stageBufferLengths = new Dictionary<string, Dictionary<int, int>>();
            if (e.TryGetProperty("stageTextureBufferLengths", out JsonElement stageLengths))
            {
                if (stageLengths.ValueKind != JsonValueKind.Object)
                    throw new DirectCompileException("INVALID_JSON", where + ".stageTextureBufferLengths is not an object");
                foreach (JsonProperty stageProp in stageLengths.EnumerateObject())
                {
                    if (stageProp.Name is not ("vs" or "fs" or "gs" or "tcs" or "tes" or "ts" or "ms" or "cs"))
                        throw new DirectCompileException("INVALID_JSON", where + ".stageTextureBufferLengths stage is unknown");
                    if (stageProp.Value.ValueKind != JsonValueKind.Object)
                        throw new DirectCompileException("INVALID_JSON", where + ".stageTextureBufferLengths." + stageProp.Name + " is not an object");
                    var map = new Dictionary<int, int>();
                    foreach (JsonProperty lengthProp in stageProp.Value.EnumerateObject())
                    {
                        if (!int.TryParse(lengthProp.Name, out int slot) || slot < 0 || slot > 1 << 20 ||
                            lengthProp.Value.ValueKind != JsonValueKind.Number || !lengthProp.Value.TryGetInt32(out int length) ||
                            length < 1 || length > 1 << 20 || map.ContainsKey(slot))
                            throw new DirectCompileException("INVALID_JSON", where + ".stageTextureBufferLengths." + stageProp.Name + " entry is invalid");
                        map[slot] = length;
                    }
                    stageBufferLengths[stageProp.Name] = map;
                }
            }
            int samplerLength = JsonStrict.Int(e, "samplerArrayLength", where, 1, 1048576);
            int textureLength = JsonStrict.Int(e, "textureArrayLength", where, 1, 1048576);
            return new DirectProgram(kind, stages.ToArray(), graphics, compute, textures.ToArray(),
                bufferLengths, stageBufferLengths, samplerLength, textureLength, tf);
        }

        private static SamplerType ParseSamplerType(string text, string where)
        {
            SamplerType type = SamplerType.None;
            foreach (string part in text.Split('-', StringSplitOptions.RemoveEmptyEntries))
            {
                type |= part switch
                {
                    "1d" => SamplerType.Texture1D,
                    "2d" => SamplerType.Texture2D,
                    "3d" => SamplerType.Texture3D,
                    "buffer" => SamplerType.TextureBuffer,
                    "cube" => SamplerType.TextureCube,
                    "array" => SamplerType.Array,
                    "ms" => SamplerType.Multisample,
                    "shadow" => SamplerType.Shadow,
                    _ => throw new DirectCompileException("INVALID_JSON", where + ".samplerType has unknown part " + part),
                };
            }
            if ((type & SamplerType.Mask) == 0)
                throw new DirectCompileException("INVALID_JSON", where + ".samplerType has no base type");
            return type;
        }
    }
}
