// SPDX-License-Identifier: Apache-2.0
// NVN2 任务 / 网格着色器 SPIR-V 包装：翻译器把它们当计算着色器翻成 GLCompute（阶段内存在 Workgroup 数组里），
//   这里把模块改成 SPV_EXT_mesh_shader 的 TaskEXT / MeshEXT 入口：
//     · 新入口函数（原入口函数保留为被调用的本体，早期返回留在本体里），入口先按 NVN2 语义初始化阶段内存、调本体、汇合屏障；
//     · 任务：把载荷从阶段内存拷到 TaskPayloadWorkgroupEXT，读输出字 1 的网格组数（钳到 1024），OpEmitMeshTasksEXT；
//     · 网格：从任务载荷或参数缓冲取起始号，写阶段内存字 0 / 输入字 0，调本体后按阶段内存属性区写网格输出（Position / Location / PerPrimitiveEXT）
//       与 PrimitiveTriangleIndicesEXT，OpSetMeshOutputsEXT(MaxV, 图元数)；
//     · 任务 / 网格的工作组号 / 局部线程号取内置变量；「起始工作组号」从参数缓冲（回放逐笔绑定，偏移 16 字节）读。
//   本体与包装共用同一份控制段事实（Nvn2Mesh.cs）；SPIR-V 1.4（SPV_EXT_mesh_shader 要求）。
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using S2A.Direct;

namespace S2A.DirectCompiler
{
    internal static class DirectMeshStage
    {
        private const uint Magic = 0x07230203;
        private const uint Spirv13 = 0x00010300;
        private const uint Spirv14 = 0x00010400;

        // Opcodes / enums (SPIR-V unified spec; numeric because the bundled Spv.Generator predates mesh shaders).
        private const uint OpName = 5, OpExtension = 10, OpEntryPoint = 15, OpExecutionMode = 16, OpCapability = 17,
            OpTypeVoid = 19, OpTypeBool = 20, OpTypeInt = 21, OpTypeFloat = 22, OpTypeVector = 23, OpTypeArray = 28,
            OpTypeRuntimeArray = 29, OpTypeStruct = 30, OpTypePointer = 32, OpTypeFunction = 33,
            OpConstant = 43, OpFunction = 54, OpFunctionEnd = 56, OpFunctionCall = 57, OpVariable = 59,
            OpMemoryModel = 14,
            OpLoad = 61, OpStore = 62, OpAccessChain = 65, OpDecorate = 71, OpMemberDecorate = 72,
            OpCompositeConstruct = 80, OpCompositeExtract = 81, OpBitcast = 124,
            OpIAdd = 128, OpFAdd = 129, OpIMul = 132, OpFMul = 133, OpSelect = 169, OpIEqual = 170, OpULessThan = 176,
            OpShiftRightLogical = 194, OpBitwiseAnd = 199,
            OpControlBarrier = 224, OpLoopMerge = 246, OpSelectionMerge = 247, OpLabel = 248,
            OpBranch = 249, OpBranchConditional = 250, OpReturn = 253,
            OpEmitMeshTasksEXT = 5294, OpSetMeshOutputsEXT = 5295;

        private const uint ScInput = 1, ScOutput = 3, ScWorkgroup = 4, ScFunction = 7, ScStorageBuffer = 12,
            ScTaskPayload = 5402;
        private const uint DecBlock = 2, DecArrayStride = 6, DecBuiltIn = 11, DecLocation = 30,
            DecBinding = 33, DecDescriptorSet = 34, DecOffset = 35, DecPerPrimitiveEXT = 5271;
        private const uint DecNonWritable = 24, DecInvariant = 18;
        private const uint BuiltInPosition = 0, BuiltInWorkgroupId = 26, BuiltInLocalInvocationId = 27,
            BuiltInPrimitiveTriangleIndicesEXT = 5296, BuiltInVertexIndex = 42;
        private const uint ExecModelVertex = 0, CapShader = 1;
        private const uint CapMeshShadingEXT = 5283, ExecModeOutputVertices = 26, ExecModeOutputPrimitivesEXT = 5270,
            ExecModeOutputTrianglesEXT = 5298, ExecModelTaskEXT = 5364, ExecModelMeshEXT = 5365;
        private const string ExtMeshShader = "SPV_EXT_mesh_shader";
        private const int MaxTaskGrid = 1024;
        public const int ParamBytes = 32;   // {count, 1, 1, 0, first, 0, 0, 0}

        // ---------------------------------------------------------------- SPIR-V module model
        private sealed class Mod
        {
            public uint[] Header;
            public uint Bound;
            public readonly List<uint[]> Insts = new();
            public readonly Dictionary<uint, uint[]> Types = new();
            public readonly List<uint[]> TypeList = new();
            public readonly Dictionary<uint, (uint Type, uint Value)> Constants = new();
            public readonly Dictionary<uint, string> Names = new();
            public readonly Dictionary<uint, uint> BuiltinOf = new();
            public readonly Dictionary<uint, uint> LocationOf = new();
            public readonly List<uint> GlobalVars = new();
            public readonly Dictionary<uint, uint> VarPointer = new();
            public readonly Dictionary<uint, uint> VarStorage = new();
            public int FirstFunc = -1;
            public int EntryPointIndex = -1;
            public uint EntryFunc;

            public uint FindType(uint op, Func<uint[], bool> pred)
            {
                foreach (uint[] t in TypeList)
                    if ((t[0] & 0xFFFF) == op && pred(t)) return t[1];
                return 0;
            }
        }

        private static uint[] Inst(uint op, params uint[] operands)
        {
            uint[] w = new uint[operands.Length + 1];
            w[0] = (uint)w.Length << 16 | op;
            Array.Copy(operands, 0, w, 1, operands.Length);
            return w;
        }

        private static uint[] StringWords(string text)
        {
            byte[] bytes = Encoding.ASCII.GetBytes(text);
            int n = (bytes.Length + 1 + 3) & ~3;
            byte[] padded = new byte[n];
            Array.Copy(bytes, padded, bytes.Length);
            uint[] words = new uint[n / 4];
            for (int i = 0; i < words.Length; i++)
                words[i] = (uint)(padded[i * 4] | padded[i * 4 + 1] << 8 | padded[i * 4 + 2] << 16 | padded[i * 4 + 3] << 24);
            return words;
        }

        private static string DecodeString(uint[] w, int start)
        {
            int end = start;
            while (end < w.Length && (w[end] & 0xFF) != 0) end++;
            byte[] b = new byte[Math.Max(0, (end - start) * 4)];
            for (int i = start; i < end; i++)
                for (int k = 0; k < 4; k++) b[(i - start) * 4 + k] = (byte)(w[i] >> (8 * k));
            return Encoding.ASCII.GetString(b).TrimEnd('\0');
        }

        private static Mod Parse(byte[] spv)
        {
            if (spv == null || spv.Length < 20 || (spv.Length & 3) != 0)
                throw new DirectCompileException("SPIRV_INVALID", "mesh stage: truncated SPIR-V");
            uint[] all = new uint[spv.Length / 4];
            for (int i = 0; i < all.Length; i++)
                all[i] = (uint)(spv[i * 4] | spv[i * 4 + 1] << 8 | spv[i * 4 + 2] << 16 | spv[i * 4 + 3] << 24);
            if (all[0] != Magic) throw new DirectCompileException("SPIRV_INVALID", "mesh stage: bad SPIR-V magic");
            var m = new Mod { Header = all[..5], Bound = all[3] };
            for (int i = 5; i < all.Length;)
            {
                int n = (int)(all[i] >> 16);
                if (n == 0 || i + n > all.Length)
                    throw new DirectCompileException("SPIRV_INVALID", "mesh stage: truncated instruction");
                uint[] w = all[i..(i + n)]; uint op = w[0] & 0xFFFF;
                m.Insts.Add(w);
                if (op >= 19 && op <= 39 && n >= 2) { m.Types[w[1]] = w; m.TypeList.Add(w); }
                if (op == OpConstant && n == 4) m.Constants[w[2]] = (w[1], w[3]);
                if (op == OpName && n >= 3) m.Names[w[1]] = DecodeString(w, 2);
                if (op == OpDecorate && n == 4 && w[2] == DecBuiltIn) m.BuiltinOf[w[1]] = w[3];
                if (op == OpDecorate && n == 4 && w[2] == DecLocation) m.LocationOf[w[1]] = w[3];
                if (op == OpVariable && m.FirstFunc < 0)
                {
                    m.VarPointer[w[2]] = w[1]; m.VarStorage[w[2]] = w[3]; m.GlobalVars.Add(w[2]);
                }
                if (op == OpEntryPoint && n >= 4 && m.EntryPointIndex < 0)
                {
                    m.EntryPointIndex = m.Insts.Count - 1; m.EntryFunc = w[2];
                }
                if (op == OpFunction && m.FirstFunc < 0) m.FirstFunc = m.Insts.Count - 1;
                i += n;
            }
            if (m.FirstFunc < 0 || m.EntryPointIndex < 0)
                throw new DirectCompileException("SPIRV_INVALID", "mesh stage: no entry point / function");
            return m;
        }

        // ---------------------------------------------------------------- builder
        private sealed class Builder
        {
            public readonly Mod M;
            public uint Next;
            public readonly List<uint[]> NewMetaTypes = new();
            public readonly List<uint[]> NewVectorTypes = new();
            public readonly List<uint[]> NewConstants = new();
            public readonly List<uint[]> NewCompositeTypes = new();
            public readonly List<uint[]> NewPointerTypes = new();
            public readonly List<uint[]> NewGlobals = new();
            public readonly List<uint[]> NewDecorations = new();
            private readonly Dictionary<uint, uint> _u32 = new(), _f32 = new();

            public Builder(Mod m) { M = m; Next = m.Bound; }
            public uint NewId() => Next++;

            public uint MakeType(List<uint[]> list, uint op, params uint[] operands)
            {
                uint id = NewId();
                uint[] w = new uint[operands.Length + 2];
                w[0] = (uint)w.Length << 16 | op; w[1] = id;
                Array.Copy(operands, 0, w, 2, operands.Length);
                list.Add(w); M.Types[id] = w; M.TypeList.Add(w);
                return id;
            }

            public uint GetVoid() => M.FindType(OpTypeVoid, _ => true) is var v && v != 0 ? v : MakeType(NewMetaTypes, OpTypeVoid);
            public uint GetBool() => M.FindType(OpTypeBool, _ => true) is var v && v != 0 ? v : MakeType(NewMetaTypes, OpTypeBool);
            public uint GetU32() => M.FindType(OpTypeInt, w => w.Length >= 4 && w[2] == 32 && w[3] == 0) is var v && v != 0 ? v : MakeType(NewMetaTypes, OpTypeInt, 32, 0);
            public uint GetF32() => M.FindType(OpTypeFloat, w => w.Length >= 3 && w[2] == 32) is var v && v != 0 ? v : MakeType(NewMetaTypes, OpTypeFloat, 32);
            public uint GetVec(uint elem, uint count) => M.FindType(OpTypeVector, w => w.Length >= 4 && w[2] == elem && w[3] == count) is var v && v != 0 ? v : MakeType(NewVectorTypes, OpTypeVector, elem, count);
            // arrays / structs are created fresh so existing annotations (ArrayStride / Block / Offset) never leak onto our declarations
            public uint NewArray(uint elem, uint lenConst) => MakeType(NewCompositeTypes, OpTypeArray, elem, lenConst);
            public uint NewStruct(params uint[] fields) => MakeType(NewCompositeTypes, OpTypeStruct, fields);
            public uint GetPointer(uint storage, uint pointee)
            {
                uint v = M.FindType(OpTypePointer, w => w.Length >= 4 && w[2] == storage && w[3] == pointee);
                return v != 0 ? v : MakeType(NewPointerTypes, OpTypePointer, storage, pointee);
            }
            public uint GetFnType(uint ret)
            {
                foreach (uint[] t in M.TypeList)
                    if ((t[0] & 0xFFFF) == OpTypeFunction && t.Length == 3 && t[2] == ret) return t[1];
                return MakeType(NewCompositeTypes, OpTypeFunction, ret);
            }
            public uint U32(uint value)
            {
                uint u32 = GetU32();
                foreach (var kv in M.Constants)
                    if (kv.Value.Type == u32 && kv.Value.Value == value) return kv.Key;
                if (_u32.TryGetValue(value, out uint c)) return c;
                c = NewId(); NewConstants.Add(Inst(OpConstant, u32, c, value));
                M.Constants[c] = (u32, value); _u32[value] = c;
                return c;
            }
            public uint F32(uint bits)
            {
                uint f32 = GetF32();
                foreach (var kv in M.Constants)
                    if (kv.Value.Type == f32 && kv.Value.Value == bits) return kv.Key;
                if (_f32.TryGetValue(bits, out uint c)) return c;
                c = NewId(); NewConstants.Add(Inst(OpConstant, f32, c, bits));
                M.Constants[c] = (f32, bits); _f32[bits] = c;
                return c;
            }
            public uint AddGlobal(uint ptrType, uint storage)
            {
                uint id = NewId();
                NewGlobals.Add(Inst(OpVariable, ptrType, id, storage));
                M.GlobalVars.Add(id); M.VarPointer[id] = ptrType; M.VarStorage[id] = storage;
                return id;
            }
            public void Decorate(uint target, uint dec, params uint[] rest)
            {
                uint[] w = new uint[3 + rest.Length];
                w[0] = (uint)w.Length << 16 | OpDecorate; w[1] = target; w[2] = dec;
                Array.Copy(rest, 0, w, 3, rest.Length);
                NewDecorations.Add(w);
            }
            public void MemberDecorate(uint target, uint member, uint dec, params uint[] rest)
            {
                uint[] w = new uint[4 + rest.Length];
                w[0] = (uint)w.Length << 16 | OpMemberDecorate; w[1] = target; w[2] = member; w[3] = dec;
                Array.Copy(rest, 0, w, 4, rest.Length);
                NewDecorations.Add(w);
            }

            public readonly List<uint[]> Body = new();
            public uint Label() => NewId();
            public void Emit(uint op, params uint[] operands) => Body.Add(Inst(op, operands));
            public void EmitLabel(uint id) => Body.Add(Inst(OpLabel, id));
            public uint Load(uint type, uint ptr) { uint r = NewId(); Emit(OpLoad, type, r, ptr); return r; }
            public void Store(uint ptr, uint value) => Emit(OpStore, ptr, value);
            public uint AccessChain(uint ptrType, uint baseId, params uint[] indices)
            {
                uint r = NewId();
                uint[] w = new uint[4 + indices.Length];
                w[0] = (uint)w.Length << 16 | OpAccessChain; w[1] = ptrType; w[2] = r; w[3] = baseId;
                Array.Copy(indices, 0, w, 3 + 1, indices.Length);
                Body.Add(w);
                return r;
            }
            public uint IAdd(uint a, uint b) { uint r = NewId(); Emit(OpIAdd, GetU32(), r, a, b); return r; }
            public uint IMul(uint a, uint b) { uint r = NewId(); Emit(OpIMul, GetU32(), r, a, b); return r; }
            public uint FAdd(uint a, uint b) { uint r = NewId(); Emit(OpFAdd, GetF32(), r, a, b); return r; }
            public uint FMul(uint a, uint b) { uint r = NewId(); Emit(OpFMul, GetF32(), r, a, b); return r; }
            public uint Extract(uint type, uint composite, uint index)
            {
                uint r = NewId();
                uint[] w = new uint[5];
                w[0] = 5u << 16 | OpCompositeExtract; w[1] = type; w[2] = r; w[3] = composite; w[4] = index;
                Body.Add(w);
                return r;
            }
            public uint And(uint a, uint b) { uint r = NewId(); Emit(OpBitwiseAnd, GetU32(), r, a, b); return r; }
            public uint Shr(uint a, uint b) { uint r = NewId(); Emit(OpShiftRightLogical, GetU32(), r, a, b); return r; }
            public uint SelectU32(uint cond, uint t, uint f) { uint r = NewId(); Emit(OpSelect, GetU32(), r, cond, t, f); return r; }
            public uint ULess(uint a, uint b) { uint r = NewId(); Emit(OpULessThan, GetBool(), r, a, b); return r; }
            public uint IEq(uint a, uint b) { uint r = NewId(); Emit(OpIEqual, GetBool(), r, a, b); return r; }
            public uint Bitcast(uint type, uint value) { uint r = NewId(); Emit(OpBitcast, type, r, value); return r; }
            public uint Construct(uint type, params uint[] parts)
            {
                uint r = NewId();
                uint[] w = new uint[3 + parts.Length];
                w[0] = (uint)w.Length << 16 | OpCompositeConstruct; w[1] = type; w[2] = r;
                Array.Copy(parts, 0, w, 3, parts.Length);
                Body.Add(w);
                return r;
            }

            public void Loop(uint counterVar, uint init, uint limit, uint stride, Action<uint> body)
            {
                Store(counterVar, init);
                uint hdr = Label(), chk = Label(), b = Label(), cont = Label(), merge = Label();
                Emit(OpBranch, hdr);
                EmitLabel(hdr);
                Emit(OpLoopMerge, merge, cont, 0);
                Emit(OpBranch, chk);
                EmitLabel(chk);
                uint i = Load(GetU32(), counterVar);
                uint cond = ULess(i, limit);
                Emit(OpBranchConditional, cond, b, merge);
                EmitLabel(b);
                body(i);
                Store(counterVar, IAdd(i, stride));
                Emit(OpBranch, cont);
                EmitLabel(cont);
                Emit(OpBranch, hdr);
                EmitLabel(merge);
            }

            public void IfLidZero(uint lid, uint zero, Action body)
            {
                uint cond = IEq(lid, zero);
                uint then = Label(), merge = Label();
                Emit(OpSelectionMerge, merge, 0);
                Emit(OpBranchConditional, cond, then, merge);
                EmitLabel(then);
                body();
                Emit(OpBranch, merge);
                EmitLabel(merge);
            }
        }

        // ---------------------------------------------------------------- wrap
        public static byte[] Wrap(byte[] spv, DirectStage stage, int set, int binding, bool depthMode = false)
        {
            if (stage.Mesh == null) throw new DirectCompileException("UNSUPPORTED_PROGRAM", stage.Stage + ": task/mesh facts are missing");
            Mod m = Parse(spv);
            if (m.EntryFunc == 0) throw new DirectCompileException("SPIRV_INVALID", "mesh stage: no main function");
            var b = new Builder(m);
            var mi = stage.Mesh;
            bool task = stage.IsTask;

            uint voidT = b.GetVoid(), boolT = b.GetBool(), u32 = b.GetU32(), f32 = b.GetF32();
            uint v4f = b.GetVec(f32, 4), v3u = b.GetVec(u32, 3);
            uint zero = b.U32(0), one = b.U32(1), two = b.U32(2), three = b.U32(3), four = b.U32(4), thirtyOne = b.U32(31);
            uint words = b.U32((uint)((mi.Size + 3) / 4)), threads = b.U32((uint)mi.Threads), barSem = b.U32(0x108);
            uint zeroF = b.F32(0), oneF = b.F32(0x3f800000u);

            // Stage memory Workgroup array (translator declares shared_memory when the body touches it; add if absent).
            uint memVar = 0;
            uint wordsN = (uint)((mi.Size + 3) / 4);
            foreach (uint vid in m.GlobalVars)
            {
                if (m.VarStorage[vid] != ScWorkgroup) continue;
                uint ptr = m.VarPointer[vid];
                if (!m.Types.TryGetValue(ptr, out uint[] pt) || pt.Length < 4 || pt[2] != ScWorkgroup) continue;
                uint arr = pt[3];
                if (!m.Types.TryGetValue(arr, out uint[] at) || at.Length < 4 || (at[0] & 0xFFFF) != OpTypeArray || at[2] != u32) continue;
                if (m.Constants.TryGetValue(at[3], out var len) && len.Value == wordsN)
                {
                    memVar = vid;
                    if (m.Names.TryGetValue(vid, out string nm) && nm == "shared_memory") break;
                }
            }
            if (memVar == 0)
            {
                uint memArr = b.NewArray(u32, words);
                memVar = b.AddGlobal(b.GetPointer(ScWorkgroup, memArr), ScWorkgroup);
            }
            uint ptrWGU32 = b.GetPointer(ScWorkgroup, u32);
            uint ptrFuncU32 = b.GetPointer(ScFunction, u32);

            // Input builtins: LocalInvocationId + WorkgroupId (reuse any the body already declared).
            uint lidVar = FindOrAddBuiltin(b, m, BuiltInLocalInvocationId, v3u, ScInput);
            uint wgIdVar = FindOrAddBuiltin(b, m, BuiltInWorkgroupId, v3u, ScInput);
            uint ptrInU32 = b.GetPointer(ScInput, u32);

            // Mesh params storage buffer: fixed 8 u32 words ({count,1,1,0,first,0,0,0}).
            uint arr8 = b.NewArray(u32, b.U32(8));
            uint paramsStruct = b.NewStruct(arr8);
            uint paramsVar = b.AddGlobal(b.GetPointer(ScStorageBuffer, paramsStruct), ScStorageBuffer);
            b.MemberDecorate(paramsStruct, 0, DecOffset, 0);
            b.Decorate(paramsStruct, DecBlock);
            b.Decorate(arr8, DecArrayStride, 4);
            b.Decorate(paramsVar, 24);   // NonWritable：参数只读，spv 存储特性判据按模块真实副作用（无存储写）
            b.Decorate(paramsVar, DecDescriptorSet, (uint)set);
            b.Decorate(paramsVar, DecBinding, (uint)binding);
            uint ptrParamsU32 = b.GetPointer(ScStorageBuffer, u32);

            // Task payload.
            uint pay = (uint)((mi.Payload + 3) / 4);
            uint payloadVar = 0, ptrPayU32 = 0;
            // 无任务的网格没有 TaskPayloadWorkgroupEXT 变量（Vulkan 规范只允许有任务阶段的网格声明它）
            if (pay > 0 && (task || mi.Task))
            {
                uint arrPay = b.NewArray(u32, b.U32(pay));
                payloadVar = b.AddGlobal(b.GetPointer(ScTaskPayload, arrPay), ScTaskPayload);
                ptrPayU32 = b.GetPointer(ScTaskPayload, u32);
            }

            // Mesh output declarations.
            uint posVar = 0, idxVar = 0;
            uint ptrOutV4 = b.GetPointer(ScOutput, v4f);
            uint ptrOutV3u = b.GetPointer(ScOutput, v3u);
            uint maxVConst = b.U32((uint)mi.MaxV), maxPConst = b.U32((uint)mi.MaxP);
            var vtxMembers = Members(mi.Vertex);
            var primMembers = Members(mi.Primitive);
            var vtxVars = new List<(int N, int?[] Idx, uint Var)>();
            var primVars = new List<(int N, int?[] Idx, uint Var)>();
            if (!task)
            {
                uint posStruct = b.NewStruct(v4f);
                b.MemberDecorate(posStruct, 0, DecBuiltIn, BuiltInPosition);
                b.MemberDecorate(posStruct, 0, 18);   // Invariant：深度预通道与着色通道常是两支不同的网格着色器，位置逐位相同（同顶点阶段）
                b.Decorate(posStruct, DecBlock);
                uint arrPos = b.NewArray(posStruct, maxVConst);
                posVar = b.AddGlobal(b.GetPointer(ScOutput, arrPos), ScOutput);
                uint arrV4MaxV = b.NewArray(v4f, maxVConst);
                uint ptrOutArrV4V = b.GetPointer(ScOutput, arrV4MaxV);
                foreach (var mem in vtxMembers)
                {
                    if (mem.N == null) continue;
                    uint v = b.AddGlobal(ptrOutArrV4V, ScOutput);
                    b.Decorate(v, DecLocation, (uint)mem.N.Value);
                    vtxVars.Add((mem.N.Value, mem.Idx, v));
                }
                uint arrV3MaxP = b.NewArray(v3u, maxPConst);
                idxVar = b.AddGlobal(b.GetPointer(ScOutput, arrV3MaxP), ScOutput);
                b.Decorate(idxVar, DecBuiltIn, BuiltInPrimitiveTriangleIndicesEXT);
                if (primMembers.Count > 0)
                {
                    uint arrV4MaxP = b.NewArray(v4f, maxPConst);
                    uint ptrOutArrV4P = b.GetPointer(ScOutput, arrV4MaxP);
                    foreach (var mem in primMembers)
                    {
                        uint v = b.AddGlobal(ptrOutArrV4P, ScOutput);
                        b.Decorate(v, DecLocation, (uint)mem.N.Value);
                        b.Decorate(v, DecPerPrimitiveEXT);
                        primVars.Add((mem.N.Value, mem.Idx, v));
                    }
                }
            }

            // Wrapper function body.
            uint W = b.NewId();
            uint entry = b.Label();
            uint loopVar = b.NewId();
            b.EmitLabel(entry);
            b.Body.Add(Inst(OpVariable, ptrFuncU32, loopVar, ScFunction));

            uint lid = b.Load(u32, b.AccessChain(ptrInU32, lidVar, zero));
            uint wgx = b.Load(u32, b.AccessChain(ptrInU32, wgIdVar, zero));
            uint first = b.Load(u32, b.AccessChain(ptrParamsU32, paramsVar, zero, four));

            b.Loop(loopVar, lid, words, threads, i => b.Store(b.AccessChain(ptrWGU32, memVar, i), zero));
            b.Emit(OpControlBarrier, two, two, barSem);

            if (task)
            {
                b.IfLidZero(lid, zero, () =>
                {
                    b.Store(b.AccessChain(ptrWGU32, memVar, zero), b.IAdd(first, wgx));
                });
                b.Emit(OpControlBarrier, two, two, barSem);
            }
            else if (mi.Task)
            {
                if (pay > 0)
                {
                    uint inpWord = b.U32(4);
                    b.Loop(loopVar, lid, b.U32(pay), threads, i =>
                    {
                        uint val = b.Load(u32, b.AccessChain(ptrPayU32, payloadVar, i));
                        b.Store(b.AccessChain(ptrWGU32, memVar, b.IAdd(inpWord, i)), val);
                    });
                    b.Emit(OpControlBarrier, two, two, barSem);
                }
                b.IfLidZero(lid, zero, () =>
                {
                    b.Store(b.AccessChain(ptrWGU32, memVar, zero), wgx);
                    b.Store(b.AccessChain(ptrWGU32, memVar, four), wgx);
                });
                b.Emit(OpControlBarrier, two, two, barSem);
            }
            else
            {
                b.IfLidZero(lid, zero, () =>
                {
                    b.Store(b.AccessChain(ptrWGU32, memVar, zero), b.IAdd(first, wgx));
                });
                b.Emit(OpControlBarrier, two, two, barSem);
            }

            uint callRes = b.NewId();
            b.Emit(OpFunctionCall, voidT, callRes, m.EntryFunc);
            b.Emit(OpControlBarrier, two, two, barSem);

            if (task)
            {
                uint outw = b.U32((uint)(mi.Layout[2] / 4));
                if (pay > 0)
                {
                    b.Loop(loopVar, lid, b.U32(pay), threads, i =>
                    {
                        uint val = b.Load(u32, b.AccessChain(ptrWGU32, memVar, b.IAdd(outw, i)));
                        b.Store(b.AccessChain(ptrPayU32, payloadVar, i), val);
                    });
                    b.Emit(OpControlBarrier, two, two, barSem);
                }
                uint cntRaw = b.Load(u32, b.AccessChain(ptrWGU32, memVar, b.IAdd(outw, one)));
                uint cap = b.U32(MaxTaskGrid);
                uint cnt = b.SelectU32(b.ULess(cntRaw, cap), cntRaw, cap);
                if (pay > 0) b.Emit(OpEmitMeshTasksEXT, cnt, one, one, payloadVar);
                else b.Emit(OpEmitMeshTasksEXT, cnt, one, one);
            }
            else
            {
                uint outwC = b.U32((uint)(mi.Layout[2] / 4));
                uint primByte = (uint)mi.Layout[3];
                uint primWordC = b.U32(primByte / 4);
                uint vstrideC = b.U32((uint)Math.Max(mi.Vertex.Count, 1) * 32);
                uint pstrideC = b.U32((uint)Math.Max(mi.Primitive.Count, 1) * 32);
                uint pbaseC = b.U32((uint)(((Math.Max(mi.MaxV, 1) + 31) / 32) * Math.Max(mi.Vertex.Count, 1) * 32));
                uint primByteC = b.U32(primByte);
                uint mask255 = b.U32(0xFF), shift2 = b.U32(2), shift3 = b.U32(3), shift4 = b.U32(4), shift5 = b.U32(5),
                    shift8 = b.U32(8), shift24 = b.U32(24), c31 = b.U32(31), c32 = b.U32(32);

                uint countWord = b.Load(u32, b.AccessChain(ptrWGU32, memVar, primWordC));
                uint byteCount = b.Shr(countWord, shift24);
                uint np = b.SelectU32(b.ULess(byteCount, maxPConst), byteCount, maxPConst);
                b.Emit(OpSetMeshOutputsEXT, maxVConst, np);

                var posMem = vtxMembers.First(x => x.N == null);
                b.Loop(loopVar, lid, maxVConst, threads, v =>
                {
                    uint baseW = b.IAdd(b.IAdd(outwC, b.IMul(b.Shr(v, shift5), vstrideC)), b.And(v, c31));
                    uint pos = ReadVector(b, posMem.Idx, baseW, ptrWGU32, memVar, u32, f32, c32, zeroF, oneF, v4f);
                    if (depthMode) {   // 客体的 near = -w 深度约定、设备又没有管线裁剪深度 [-1,1]：把位置 z 换到 Vulkan 的 [0,w]（同顶点阶段的 DepthMode 变换）
                        uint z = b.Extract(f32, pos, 2), w = b.Extract(f32, pos, 3);
                        uint half = b.F32(0x3f000000u);
                        uint z2 = b.FAdd(b.FMul(z, half), b.FMul(w, half));
                        pos = b.Construct(v4f, b.Extract(f32, pos, 0), b.Extract(f32, pos, 1), z2, w);
                    }
                    b.Store(b.AccessChain(ptrOutV4, posVar, v, zero), pos);
                    foreach (var vx in vtxVars)
                    {
                        uint val = ReadVector(b, vx.Idx, baseW, ptrWGU32, memVar, u32, f32, c32, zeroF, oneF, v4f);
                        b.Store(b.AccessChain(ptrOutV4, vx.Var, v), val);
                    }
                });

                foreach (var pm in primVars)
                {
                    b.Loop(loopVar, lid, np, threads, p =>
                    {
                        uint baseW = b.IAdd(b.IAdd(b.IAdd(outwC, pbaseC), b.IMul(b.Shr(p, shift5), pstrideC)), b.And(p, c31));
                        uint val = ReadVector(b, pm.Idx, baseW, ptrWGU32, memVar, u32, f32, c32, zeroF, oneF, v4f);
                        b.Store(b.AccessChain(ptrOutV4, pm.Var, p), val);
                    });
                }

                b.Loop(loopVar, lid, np, threads, p =>
                {
                    uint b0 = b.IAdd(b.IAdd(primByteC, four), b.IMul(p, three));
                    uint i0 = ReadIndexByte(b, b0, ptrWGU32, memVar, u32, mask255, shift2, shift3, shift8, one, two);
                    uint i1 = ReadIndexByte(b, b.IAdd(b0, one), ptrWGU32, memVar, u32, mask255, shift2, shift3, shift8, one, two);
                    uint i2 = ReadIndexByte(b, b.IAdd(b0, two), ptrWGU32, memVar, u32, mask255, shift2, shift3, shift8, one, two);
                    b.Store(b.AccessChain(ptrOutV3u, idxVar, p), b.Construct(v3u, i0, i1, i2));
                });
                b.Emit(OpReturn);
            }

            // ---- Assemble new module
            var outInsts = new List<uint[]>();
            for (int i = 0; i < m.Insts.Count; i++)
            {
                uint[] w = m.Insts[i];
                uint op = w[0] & 0xFFFF;
                if (i == m.EntryPointIndex)
                {
                    var ifaces = new List<uint>();
                    foreach (uint id in m.GlobalVars) if (!ifaces.Contains(id)) ifaces.Add(id);
                    foreach (uint[] v in b.NewGlobals) if (!ifaces.Contains(v[2])) ifaces.Add(v[2]);
                    var np = new List<uint> { task ? ExecModelTaskEXT : ExecModelMeshEXT, W };
                    np.AddRange(StringWords("main"));
                    np.AddRange(ifaces);
                    outInsts.Add(Inst(OpEntryPoint, np.ToArray()));
                    continue;
                }
                if (op == OpExecutionMode && w.Length >= 2 && w[1] == m.EntryFunc)
                {
                    uint[] c = (uint[])w.Clone(); c[1] = W; outInsts.Add(c); continue;
                }
                outInsts.Add(w);
            }

            bool hasCap = outInsts.Any(w => (w[0] & 0xFFFF) == OpCapability && w.Length >= 2 && w[1] == CapMeshShadingEXT);
            bool hasExt = outInsts.Any(w => (w[0] & 0xFFFF) == OpExtension && DecodeString(w, 1) == ExtMeshShader);
            if (!hasCap)
            {
                int lastCap = -1;
                for (int i = 0; i < outInsts.Count; i++) if ((outInsts[i][0] & 0xFFFF) == OpCapability) lastCap = i;
                outInsts.Insert(lastCap + 1, Inst(OpCapability, CapMeshShadingEXT));
            }
            if (!hasExt)
            {
                int lastExt = -1, lastCap = -1;
                for (int i = 0; i < outInsts.Count; i++)
                {
                    uint op = outInsts[i][0] & 0xFFFF;
                    if (op == OpExtension) lastExt = i;
                    if (op == OpCapability) lastCap = i;
                }
                outInsts.Insert((lastExt >= 0 ? lastExt : lastCap) + 1, Inst(OpExtension, StringWords(ExtMeshShader)));
            }

            int firstFunc = outInsts.FindIndex(w => (w[0] & 0xFFFF) == OpFunction);
            if (firstFunc < 0) throw new DirectCompileException("SPIRV_INVALID", "mesh stage: no function definitions");
            int lastDecorate = -1, lastExecMode = -1;
            for (int i = 0; i < outInsts.Count; i++)
            {
                uint op = outInsts[i][0] & 0xFFFF;
                if (op is OpDecorate or OpMemberDecorate or 73 or 74 or 75 or 332) lastDecorate = i;
                if (op == OpExecutionMode) lastExecMode = i;
            }
            if (b.NewDecorations.Count > 0)
            {
                if (lastDecorate < 0) throw new DirectCompileException("SPIRV_INVALID", "mesh stage: module has no annotation section");
                outInsts.InsertRange(lastDecorate + 1, b.NewDecorations);
            }
            // declarations go just before the first function
            firstFunc = outInsts.FindIndex(w => (w[0] & 0xFFFF) == OpFunction);
            var decls = new List<uint[]>();
            decls.AddRange(b.NewMetaTypes); decls.AddRange(b.NewConstants); decls.AddRange(b.NewVectorTypes);
            decls.AddRange(b.NewCompositeTypes); decls.AddRange(b.NewPointerTypes); decls.AddRange(b.NewGlobals);
            outInsts.InsertRange(firstFunc, decls);

            if (!task)
            {
                lastExecMode = -1;
                for (int i = 0; i < outInsts.Count; i++) if ((outInsts[i][0] & 0xFFFF) == OpExecutionMode) lastExecMode = i;
                var modes = new List<uint[]>
                {
                    Inst(OpExecutionMode, W, ExecModeOutputVertices, (uint)mi.MaxV),
                    Inst(OpExecutionMode, W, ExecModeOutputPrimitivesEXT, (uint)mi.MaxP),
                    Inst(OpExecutionMode, W, ExecModeOutputTrianglesEXT),
                };
                outInsts.InsertRange(lastExecMode + 1, modes);
            }

            outInsts.Add(Inst(OpFunction, voidT, W, 0, b.GetFnType(voidT)));
            outInsts.AddRange(b.Body);
            outInsts.Add(Inst(OpFunctionEnd));

            var wordsOut = new List<uint> { Magic, Spirv14, m.Header[2], b.Next, m.Header[4] };
            foreach (uint[] inst in outInsts) wordsOut.AddRange(inst);
            byte[] result = new byte[wordsOut.Count * 4];
            for (int i = 0; i < wordsOut.Count; i++)
            {
                result[i * 4] = (byte)wordsOut[i]; result[i * 4 + 1] = (byte)(wordsOut[i] >> 8);
                result[i * 4 + 2] = (byte)(wordsOut[i] >> 16); result[i * 4 + 3] = (byte)(wordsOut[i] >> 24);
            }
            return result;
        }

        private static uint FindOrAddBuiltin(Builder b, Mod m, uint builtin, uint type, uint storage)
        {
            foreach (var kv in m.BuiltinOf)
            {
                if (kv.Value != builtin || !m.VarStorage.TryGetValue(kv.Key, out uint st) || st != storage) continue;
                uint ptr = m.VarPointer[kv.Key];
                if (m.Types.TryGetValue(ptr, out uint[] pt) && pt.Length >= 4 && pt[3] == type) return kv.Key;
            }
            uint ptrType = b.GetPointer(storage, type);
            uint v = b.AddGlobal(ptrType, storage);
            b.Decorate(v, DecBuiltIn, builtin);
            return v;
        }

        private static List<(int? N, int?[] Idx)> Members(List<(int? N, int C)> comps)
        {
            var res = new List<(int?, int?[])>();
            foreach (var n in comps.Select(x => x.N).Distinct())
            {
                var idx = new int?[4];
                for (int c = 0; c < 4; c++)
                {
                    int k = comps.IndexOf((n, c));
                    idx[c] = k >= 0 ? k : null;
                }
                res.Add((n, idx));
            }
            return res;
        }

        private static uint ReadVector(Builder b, int?[] idx, uint baseWord, uint ptrWGU32, uint memVar,
            uint u32, uint f32, uint strideConst, uint zeroF, uint oneF, uint v4f)
        {
            uint[] c = new uint[4];
            for (int k = 0; k < 4; k++)
            {
                if (idx[k] is int ci)
                {
                    uint at = b.IAdd(baseWord, b.IMul(b.U32((uint)ci), strideConst));
                    c[k] = b.Bitcast(f32, b.Load(u32, b.AccessChain(ptrWGU32, memVar, at)));
                }
                else c[k] = k == 3 ? oneF : zeroF;
            }
            return b.Construct(v4f, c);
        }

        private static uint ReadIndexByte(Builder b, uint byteOff, uint ptrWGU32, uint memVar, uint u32,
            uint mask255, uint shift2, uint shift3, uint shift8, uint one, uint two)
        {
            uint word = b.Load(u32, b.AccessChain(ptrWGU32, memVar, b.Shr(byteOff, shift2)));
            uint bit = b.IMul(b.And(byteOff, b.U32(3)), shift8);
            return b.And(b.Shr(word, bit), mask255);
        }

        // ---------------------------------------------------------------- compute emulation (devices without VK_EXT_mesh_shader)
        // 计算仿真包装与原生 Wrap 共用原计算核本体；数据经交换存储缓冲（一位 u32 数组，回放持久缓冲）在 GPU 上传递：
        //   字 0..63 头（偏移 / 容量由回放 prepare 核写）；任务写载荷与派生数；网格读载荷、写顶点记录与索引；生成的顶点着色器按 gl_VertexIndex 读记录。
        //   gl_VertexIndex 就是索引值（记录号），位置 / 属性每条记录 4 个字一个分量，缺分量 0/0/0/1（同原生网格输出）。
        public static int RecordWords(Nvn2MeshInfo mi)
        {
            int nv = Members(mi.Vertex).Count(x => x.N != null);
            int np = Members(mi.Primitive).Count;
            return 4 + 4 * (nv + np);
        }

        private static uint XoAccess(Builder b, uint ptrXOU32, uint xoVar, uint zero, uint word)
            => b.AccessChain(ptrXOU32, xoVar, zero, word);
        private static uint XoLoad(Builder b, uint ptrXOU32, uint xoVar, uint zero, uint word, uint u32)
            => b.Load(u32, XoAccess(b, ptrXOU32, xoVar, zero, word));
        private static void XoStore(Builder b, uint ptrXOU32, uint xoVar, uint zero, uint word, uint value)
            => b.Store(XoAccess(b, ptrXOU32, xoVar, zero, word), value);
        private static void XoStoreVector(Builder b, uint v4f, uint f32, uint u32, uint ptrXOU32, uint xoVar, uint zero, uint baseWord, uint off, uint vec)
        {
            for (int k = 0; k < 4; k++)
            {
                uint c = b.Extract(f32, vec, (uint)k);
                uint bits = b.Bitcast(u32, c);
                XoStore(b, ptrXOU32, xoVar, zero, b.IAdd(baseWord, b.U32(off + (uint)k)), bits);
            }
        }
        private static uint MinU32(Builder b, uint a, uint c) => b.SelectU32(b.ULess(a, c), a, c);
        private static uint DepthPos(Builder b, uint pos, uint f32, uint v4f)
        {
            uint z = b.Extract(f32, pos, 2), w = b.Extract(f32, pos, 3);
            uint half = b.F32(0x3f000000u);
            uint z2 = b.FAdd(b.FMul(z, half), b.FMul(w, half));
            return b.Construct(v4f, b.Extract(f32, pos, 0), b.Extract(f32, pos, 1), z2, w);
        }

        // 把原计算核包成 GLCompute 仿真入口：任务写载荷 + 派生数；网格写顶点记录 + 索引（全容量，不用的三角形写退化索引）。
        public static byte[] WrapEmu(byte[] spv, DirectStage stage, int set, int binding, bool depthMode = false)
        {
            if (stage.Mesh == null) throw new DirectCompileException("UNSUPPORTED_PROGRAM", stage.Stage + ": task/mesh facts are missing");
            Mod m = Parse(spv);
            if (m.EntryFunc == 0) throw new DirectCompileException("SPIRV_INVALID", "mesh emu: no main function");
            var b = new Builder(m);
            var mi = stage.Mesh;
            bool task = stage.IsTask;
            uint voidT = b.GetVoid(), boolT = b.GetBool(), u32 = b.GetU32(), f32 = b.GetF32();
            uint v4f = b.GetVec(f32, 4), v3u = b.GetVec(u32, 3);
            uint zero = b.U32(0), one = b.U32(1), two = b.U32(2), three = b.U32(3), four = b.U32(4), five = b.U32(5),
                eight = b.U32(8), ten = b.U32(10), eleven = b.U32(11), twelve = b.U32(12), thirtyTwo = b.U32(32), thirtyOne = b.U32(31),
                mask1023 = b.U32(1023), cap1024 = b.U32(1024);
            uint words = b.U32((uint)((mi.Size + 3) / 4)), threads = b.U32((uint)mi.Threads), barSem = b.U32(0x108);
            uint zeroF = b.F32(0), oneF = b.F32(0x3f800000u);

            uint memVar = 0; uint wordsN = (uint)((mi.Size + 3) / 4);
            foreach (uint vid in m.GlobalVars)
            {
                if (m.VarStorage[vid] != ScWorkgroup) continue;
                uint ptr = m.VarPointer[vid];
                if (!m.Types.TryGetValue(ptr, out uint[] pt) || pt.Length < 4 || pt[2] != ScWorkgroup) continue;
                uint arr = pt[3];
                if (!m.Types.TryGetValue(arr, out uint[] at) || at.Length < 4 || (at[0] & 0xFFFF) != OpTypeArray || at[2] != u32) continue;
                if (m.Constants.TryGetValue(at[3], out var len) && len.Value == wordsN)
                {
                    memVar = vid;
                    if (m.Names.TryGetValue(vid, out string nm) && nm == "shared_memory") break;
                }
            }
            if (memVar == 0) memVar = b.AddGlobal(b.GetPointer(ScWorkgroup, b.NewArray(u32, words)), ScWorkgroup);
            uint ptrWGU32 = b.GetPointer(ScWorkgroup, u32);
            uint ptrFuncU32 = b.GetPointer(ScFunction, u32);

            uint lidVar = FindOrAddBuiltin(b, m, BuiltInLocalInvocationId, v3u, ScInput);
            uint wgIdVar = FindOrAddBuiltin(b, m, BuiltInWorkgroupId, v3u, ScInput);
            uint ptrInU32 = b.GetPointer(ScInput, u32);

            // exchange storage buffer: { uint w[]; } set/binding, read_write.
            uint arrXo = b.MakeType(b.NewCompositeTypes, OpTypeRuntimeArray, u32);
            b.Decorate(arrXo, DecArrayStride, 4);
            uint xoStruct = b.NewStruct(arrXo);
            b.MemberDecorate(xoStruct, 0, DecOffset, 0);
            b.Decorate(xoStruct, DecBlock);
            uint xoVar = b.AddGlobal(b.GetPointer(ScStorageBuffer, xoStruct), ScStorageBuffer);
            b.Decorate(xoVar, DecDescriptorSet, (uint)set);
            b.Decorate(xoVar, DecBinding, (uint)binding);
            uint ptrXOU32 = b.GetPointer(ScStorageBuffer, u32);

            uint W = b.NewId();
            uint entry = b.Label();
            uint loopVar = b.NewId();
            b.EmitLabel(entry);
            b.Body.Add(Inst(OpVariable, ptrFuncU32, loopVar, ScFunction));
            uint lid = b.Load(u32, b.AccessChain(ptrInU32, lidVar, zero));
            uint wgx = b.Load(u32, b.AccessChain(ptrInU32, wgIdVar, zero));

            b.Loop(loopVar, lid, words, threads, i => b.Store(b.AccessChain(ptrWGU32, memVar, i), zero));
            b.Emit(OpControlBarrier, two, two, barSem);

            uint first = XoLoad(b, ptrXOU32, xoVar, zero, thirtyTwo, u32);
            uint inpWord = b.U32((uint)(mi.Layout[1] / 4));
            uint outw = b.U32((uint)(mi.Layout[2] / 4));
            if (task)
            {
                b.IfLidZero(lid, zero, () => b.Store(b.AccessChain(ptrWGU32, memVar, zero), b.IAdd(first, wgx)));
                b.Emit(OpControlBarrier, two, two, barSem);
            }
            else if (mi.Task)
            {
                uint payWords = b.U32((uint)((mi.Payload + 3) / 4));
                uint groupOff = XoLoad(b, ptrXOU32, xoVar, zero, two, u32);
                uint payloadOff = XoLoad(b, ptrXOU32, xoVar, zero, one, u32);
                uint entryWord = XoLoad(b, ptrXOU32, xoVar, zero, b.IAdd(groupOff, wgx), u32);
                uint taskGroup = b.Shr(entryWord, ten), localJ = b.And(entryWord, mask1023);
                uint payloadBase = b.IAdd(payloadOff, b.IMul(taskGroup, payWords));
                b.Loop(loopVar, lid, payWords, threads, i =>
                {
                    uint val = XoLoad(b, ptrXOU32, xoVar, zero, b.IAdd(payloadBase, i), u32);
                    b.Store(b.AccessChain(ptrWGU32, memVar, b.IAdd(inpWord, i)), val);
                });
                b.Emit(OpControlBarrier, two, two, barSem);
                b.IfLidZero(lid, zero, () =>
                {
                    b.Store(b.AccessChain(ptrWGU32, memVar, zero), localJ);
                    b.Store(b.AccessChain(ptrWGU32, memVar, inpWord), localJ);
                });
                b.Emit(OpControlBarrier, two, two, barSem);
            }
            else
            {
                b.IfLidZero(lid, zero, () => b.Store(b.AccessChain(ptrWGU32, memVar, zero), b.IAdd(first, wgx)));
                b.Emit(OpControlBarrier, two, two, barSem);
            }

            uint callRes = b.NewId();
            b.Emit(OpFunctionCall, voidT, callRes, m.EntryFunc);
            b.Emit(OpControlBarrier, two, two, barSem);

            if (task)
            {
                uint pay = (uint)((mi.Payload + 3) / 4);
                if (pay > 0)
                {
                    uint payloadOff = XoLoad(b, ptrXOU32, xoVar, zero, one, u32);
                    uint payWords = b.U32(pay);
                    uint payloadBase = b.IAdd(payloadOff, b.IMul(wgx, payWords));
                    b.Loop(loopVar, lid, payWords, threads, i =>
                    {
                        uint val = b.Load(u32, b.AccessChain(ptrWGU32, memVar, b.IAdd(outw, i)));
                        XoStore(b, ptrXOU32, xoVar, zero, b.IAdd(payloadBase, i), val);
                    });
                    b.Emit(OpControlBarrier, two, two, barSem);
                }
                b.IfLidZero(lid, zero, () =>
                {
                    uint raw = b.Load(u32, b.AccessChain(ptrWGU32, memVar, b.IAdd(outw, one)));
                    uint cnt = MinU32(b, raw, cap1024);
                    uint countOff = XoLoad(b, ptrXOU32, xoVar, zero, zero, u32);
                    XoStore(b, ptrXOU32, xoVar, zero, b.IAdd(countOff, wgx), cnt);
                });
                b.Emit(OpReturn);
            }
            else
            {
                uint primByte = (uint)mi.Layout[3];
                uint primWordC = b.U32(primByte / 4);
                uint primByteC = b.U32(primByte);
                uint countWord = b.Load(u32, b.AccessChain(ptrWGU32, memVar, primWordC));
                uint np = MinU32(b, b.Shr(countWord, b.U32(24)), b.U32((uint)mi.MaxP));
                uint vertexOff = XoLoad(b, ptrXOU32, xoVar, zero, eleven, u32);
                uint indexOff = XoLoad(b, ptrXOU32, xoVar, zero, twelve, u32);

                var vtxMembers = Members(mi.Vertex);
                var primMembers = Members(mi.Primitive);
                var posMem = vtxMembers.First(x => x.N == null);
                var nonPos = vtxMembers.Where(x => x.N != null).ToList();
                int nv = Math.Max(mi.Vertex.Count, 1), npc = Math.Max(mi.Primitive.Count, 1);
                uint vstride = b.U32((uint)nv * 32), pstride = b.U32((uint)npc * 32);
                uint pbase = b.U32((uint)(((Math.Max(mi.MaxV, 1) + 31) / 32) * nv * 32));
                uint maxVConst = b.U32((uint)mi.MaxV), maxPConst = b.U32((uint)mi.MaxP);
                uint recWordsC = b.U32((uint)RecordWords(mi));
                uint mask255 = b.U32(0xFF), shift2 = b.U32(2), shift3 = b.U32(3), shift8 = b.U32(8), shift5 = b.U32(5);
                uint pbaseBlock = b.U32((uint)(((Math.Max(mi.MaxV, 1) + 31) / 32) * nv * 32));
                uint maxBytes255 = b.U32(0xFF), oneIdx = one, twoIdx = two;
                uint idxPerGroup = b.U32((uint)mi.MaxP * 3);
                uint idxGroupBase = b.IAdd(indexOff, b.IMul(wgx, idxPerGroup));

                if (primMembers.Count == 0)
                {
                    uint vertexBase = b.IAdd(vertexOff, b.IMul(wgx, b.U32((uint)mi.MaxV * (uint)RecordWords(mi))));
                    b.Loop(loopVar, lid, maxVConst, threads, v =>
                    {
                        uint baseW = b.IAdd(b.IAdd(outw, b.IMul(b.Shr(v, shift5), vstride)), b.And(v, thirtyOne));
                        uint rec = b.IAdd(vertexBase, b.IMul(v, recWordsC));
                        uint pos = ReadVector(b, posMem.Idx, baseW, ptrWGU32, memVar, u32, f32, thirtyTwo, zeroF, oneF, v4f);
                        if (depthMode) pos = DepthPos(b, pos, f32, v4f);
                        XoStoreVector(b, v4f, f32, u32, ptrXOU32, xoVar, zero, rec, 0, pos);
                        for (int j = 0; j < nonPos.Count; j++)
                        {
                            uint val = ReadVector(b, nonPos[j].Idx, baseW, ptrWGU32, memVar, u32, f32, thirtyTwo, zeroF, oneF, v4f);
                            XoStoreVector(b, v4f, f32, u32, ptrXOU32, xoVar, zero, rec, (uint)(4 + 4 * j), val);
                        }
                    });
                    uint groupV = b.IMul(wgx, maxVConst);
                    b.Loop(loopVar, lid, maxPConst, threads, p =>
                    {
                        uint b0 = b.IAdd(b.IAdd(primByteC, four), b.IMul(p, three));
                        uint i0 = MinU32(b, ReadIndexByte(b, b0, ptrWGU32, memVar, u32, mask255, shift2, shift3, shift8, one, two), b.U32((uint)(mi.MaxV - 1)));
                        uint i1 = MinU32(b, ReadIndexByte(b, b.IAdd(b0, one), ptrWGU32, memVar, u32, mask255, shift2, shift3, shift8, one, two), b.U32((uint)(mi.MaxV - 1)));
                        uint i2 = MinU32(b, ReadIndexByte(b, b.IAdd(b0, two), ptrWGU32, memVar, u32, mask255, shift2, shift3, shift8, one, two), b.U32((uint)(mi.MaxV - 1)));
                        uint valid = b.ULess(p, np);
                        uint p3 = b.IMul(p, three);
                        uint q0 = b.SelectU32(valid, b.IAdd(groupV, i0), groupV);
                        uint q1 = b.SelectU32(valid, b.IAdd(groupV, i1), groupV);
                        uint q2 = b.SelectU32(valid, b.IAdd(groupV, i2), groupV);
                        uint baseIdx = b.IAdd(idxGroupBase, p3);
                        XoStore(b, ptrXOU32, xoVar, zero, baseIdx, q0);
                        XoStore(b, ptrXOU32, xoVar, zero, b.IAdd(baseIdx, one), q1);
                        XoStore(b, ptrXOU32, xoVar, zero, b.IAdd(baseIdx, two), q2);
                    });
                }
                else
                {
                    uint recPerGroup = (uint)mi.MaxP * 3u;
                    uint vertexBase = b.IAdd(vertexOff, b.IMul(wgx, b.U32((uint)(recPerGroup * (uint)RecordWords(mi)))));
                    b.Loop(loopVar, lid, maxPConst, threads, p =>
                    {
                        uint b0 = b.IAdd(b.IAdd(primByteC, four), b.IMul(p, three));
                        uint[] vi = new uint[3];
                        for (int k = 0; k < 3; k++)
                        {
                            uint off = k == 0 ? b0 : b.IAdd(b0, b.U32((uint)k));
                            vi[k] = MinU32(b, ReadIndexByte(b, off, ptrWGU32, memVar, u32, mask255, shift2, shift3, shift8, one, two), b.U32((uint)(mi.MaxV - 1)));
                        }
                        uint baseWp = b.IAdd(b.IAdd(outw, pbaseBlock), b.IAdd(b.IMul(b.Shr(p, shift5), pstride), b.And(p, thirtyOne)));
                        uint valid = b.ULess(p, np);
                        uint p3 = b.IMul(p, three);
                        uint groupRec = b.IMul(wgx, b.U32(recPerGroup));
                        for (int k = 0; k < 3; k++)
                        {
                            uint v = vi[k];
                            uint baseWv = b.IAdd(b.IAdd(outw, b.IMul(b.Shr(v, shift5), vstride)), b.And(v, thirtyOne));
                            uint rec = b.IAdd(vertexBase, b.IMul(b.IAdd(p3, b.U32((uint)k)), recWordsC));
                            uint pos = ReadVector(b, posMem.Idx, baseWv, ptrWGU32, memVar, u32, f32, thirtyTwo, zeroF, oneF, v4f);
                            if (depthMode) pos = DepthPos(b, pos, f32, v4f);
                            XoStoreVector(b, v4f, f32, u32, ptrXOU32, xoVar, zero, rec, 0, pos);
                            for (int j = 0; j < nonPos.Count; j++)
                            {
                                uint val = ReadVector(b, nonPos[j].Idx, baseWv, ptrWGU32, memVar, u32, f32, thirtyTwo, zeroF, oneF, v4f);
                                XoStoreVector(b, v4f, f32, u32, ptrXOU32, xoVar, zero, rec, (uint)(4 + 4 * j), val);
                            }
                            for (int j = 0; j < primMembers.Count; j++)
                            {
                                uint val = ReadVector(b, primMembers[j].Idx, baseWp, ptrWGU32, memVar, u32, f32, thirtyTwo, zeroF, oneF, v4f);
                                XoStoreVector(b, v4f, f32, u32, ptrXOU32, xoVar, zero, rec, (uint)(4 + 4 * (nonPos.Count + j)), val);
                            }
                            uint globalIdx = b.SelectU32(valid, b.IAdd(b.IAdd(groupRec, p3), b.U32((uint)k)), b.IAdd(groupRec, p3));
                            XoStore(b, ptrXOU32, xoVar, zero, b.IAdd(idxGroupBase, b.IAdd(p3, b.U32((uint)k))), globalIdx);
                        }
                    });
                }
                b.Emit(OpReturn);
            }

            var outInsts = new List<uint[]>();
            for (int i = 0; i < m.Insts.Count; i++)
            {
                uint[] w = m.Insts[i]; uint op = w[0] & 0xFFFF;
                if (i == m.EntryPointIndex)
                {
                    var ifaces = new List<uint>();
                    foreach (uint id in m.GlobalVars) if (m.VarStorage.TryGetValue(id, out uint storage) && (storage == ScInput || storage == ScOutput) && !ifaces.Contains(id)) ifaces.Add(id);
                    foreach (uint[] v in b.NewGlobals) if (m.VarStorage.TryGetValue(v[2], out uint storage) && (storage == ScInput || storage == ScOutput) && !ifaces.Contains(v[2])) ifaces.Add(v[2]);
                    var np = new List<uint> { w[1], W }; np.AddRange(StringWords("main")); np.AddRange(ifaces);
                    outInsts.Add(Inst(OpEntryPoint, np.ToArray()));
                    continue;
                }
                if (op == OpExecutionMode && w.Length >= 2 && w[1] == m.EntryFunc)
                {
                    uint[] c = (uint[])w.Clone(); c[1] = W; outInsts.Add(c); continue;
                }
                outInsts.Add(w);
            }
            int lastDecorate = -1;
            for (int i = 0; i < outInsts.Count; i++)
            {
                uint op = outInsts[i][0] & 0xFFFF;
                if (op is OpDecorate or OpMemberDecorate or 73 or 74 or 75 or 332) lastDecorate = i;
            }
            if (b.NewDecorations.Count > 0)
            {
                if (lastDecorate < 0) throw new DirectCompileException("SPIRV_INVALID", "mesh emu: module has no annotation section");
                outInsts.InsertRange(lastDecorate + 1, b.NewDecorations);
            }
            int firstFunc = outInsts.FindIndex(w => (w[0] & 0xFFFF) == OpFunction);
            uint fnType = b.GetFnType(voidT);
            var decls = new List<uint[]>();
            decls.AddRange(b.NewMetaTypes); decls.AddRange(b.NewConstants); decls.AddRange(b.NewVectorTypes);
            decls.AddRange(b.NewCompositeTypes); decls.AddRange(b.NewPointerTypes); decls.AddRange(b.NewGlobals);
            outInsts.InsertRange(firstFunc, decls);
            outInsts.Add(Inst(OpFunction, voidT, W, 0, fnType));
            outInsts.AddRange(b.Body);
            outInsts.Add(Inst(OpFunctionEnd));
            var wordsOut = new List<uint> { Magic, m.Header[1], m.Header[2], b.Next, m.Header[4] };
            foreach (uint[] inst in outInsts) wordsOut.AddRange(inst);
            byte[] result = new byte[wordsOut.Count * 4];
            for (int i = 0; i < wordsOut.Count; i++)
            {
                result[i * 4] = (byte)wordsOut[i]; result[i * 4 + 1] = (byte)(wordsOut[i] >> 8);
                result[i * 4 + 2] = (byte)(wordsOut[i] >> 16); result[i * 4 + 3] = (byte)(wordsOut[i] >> 24);
            }
            return result;
        }

        // 生成的顶点着色器：读交换缓冲里的顶点记录（位置 + 各顶点 / 图元属性 float4）写到顶点输出（位置内建 + Location）。
        public static byte[] BuildVertex(Nvn2MeshInfo mi, int set, int binding)
        {
            var m = new Mod { Header = new uint[] { Magic, Spirv13, 0, 0, 0 }, Bound = 1 };
            var b = new Builder(m);
            uint voidT = b.GetVoid(), u32 = b.GetU32(), f32 = b.GetF32(), v4f = b.GetVec(f32, 4);
            uint zero = b.U32(0); uint recWordsC = b.U32((uint)RecordWords(mi)); uint eleven = b.U32(11);

            uint arrXo = b.MakeType(b.NewCompositeTypes, OpTypeRuntimeArray, u32);
            b.Decorate(arrXo, DecArrayStride, 4);
            uint xoStruct = b.NewStruct(arrXo);
            b.MemberDecorate(xoStruct, 0, DecOffset, 0);
            b.Decorate(xoStruct, DecBlock);
            uint xoVar = b.AddGlobal(b.GetPointer(ScStorageBuffer, xoStruct), ScStorageBuffer);
            b.Decorate(xoVar, DecNonWritable);
            b.Decorate(xoVar, DecDescriptorSet, (uint)set);
            b.Decorate(xoVar, DecBinding, (uint)binding);
            uint ptrXOU32 = b.GetPointer(ScStorageBuffer, u32);

            uint vidVar = b.AddGlobal(b.GetPointer(ScInput, u32), ScInput);
            b.Decorate(vidVar, DecBuiltIn, BuiltInVertexIndex);
            uint posVar = b.AddGlobal(b.GetPointer(ScOutput, v4f), ScOutput);
            b.Decorate(posVar, DecBuiltIn, BuiltInPosition);
            b.Decorate(posVar, DecInvariant);
            var vtxMembers = Members(mi.Vertex);
            var primMembers = Members(mi.Primitive);
            var outs = new List<(int N, uint Var)>();
            foreach (var vm in vtxMembers.Where(x => x.N != null))
            {
                uint var = b.AddGlobal(b.GetPointer(ScOutput, v4f), ScOutput);
                b.Decorate(var, DecLocation, (uint)vm.N.Value);
                outs.Add((vm.N.Value, var));
            }
            foreach (var pm in primMembers)
            {
                if (outs.Any(x => x.N == pm.N.Value)) continue;
                uint var = b.AddGlobal(b.GetPointer(ScOutput, v4f), ScOutput);
                b.Decorate(var, DecLocation, (uint)pm.N.Value);
                outs.Add((pm.N.Value, var));
            }

            uint W = b.NewId();
            uint entry = b.Label();
            b.EmitLabel(entry);
            uint vid = b.Load(u32, vidVar);
            uint vertexOff = XoLoad(b, ptrXOU32, xoVar, zero, eleven, u32);
            uint baseWord = b.IAdd(vertexOff, b.IMul(vid, recWordsC));
            uint[] ReadVec(uint off)
            {
                uint[] c = new uint[4];
                for (int k = 0; k < 4; k++)
                {
                    uint bits = XoLoad(b, ptrXOU32, xoVar, zero, b.IAdd(baseWord, b.U32(off + (uint)k)), u32);
                    c[k] = b.Bitcast(f32, bits);
                }
                return c;
            }
            {
                uint[] c = ReadVec(0);
                b.Store(posVar, b.Construct(v4f, c));
            }
            for (int j = 0; j < outs.Count; j++)
            {
                uint[] c = ReadVec((uint)(4 + 4 * j));
                b.Store(outs[j].Var, b.Construct(v4f, c));
            }
            b.Emit(OpReturn);

            // assemble fresh module
            var outInsts = new List<uint[]>();
            outInsts.Add(Inst(OpCapability, CapShader));
            outInsts.Add(Inst(OpMemoryModel, 0, 1));
            var ifaces = new List<uint> { vidVar, posVar };
            foreach (var o in outs) ifaces.Add(o.Var);
            var ep = new List<uint> { ExecModelVertex, W }; ep.AddRange(StringWords("main")); ep.AddRange(ifaces);
            outInsts.Add(Inst(OpEntryPoint, ep.ToArray()));
            outInsts.AddRange(b.NewDecorations);
            uint fnType = b.GetFnType(voidT);
            outInsts.AddRange(b.NewMetaTypes); outInsts.AddRange(b.NewConstants); outInsts.AddRange(b.NewVectorTypes);
            outInsts.AddRange(b.NewCompositeTypes); outInsts.AddRange(b.NewPointerTypes); outInsts.AddRange(b.NewGlobals);
            outInsts.Add(Inst(OpFunction, voidT, W, 0, fnType));
            outInsts.AddRange(b.Body);
            outInsts.Add(Inst(OpFunctionEnd));
            var wordsOut = new List<uint> { Magic, Spirv13, 0, b.Next, 0 };
            foreach (uint[] inst in outInsts) wordsOut.AddRange(inst);
            byte[] result = new byte[wordsOut.Count * 4];
            for (int i = 0; i < wordsOut.Count; i++)
            {
                result[i * 4] = (byte)wordsOut[i]; result[i * 4 + 1] = (byte)(wordsOut[i] >> 8);
                result[i * 4 + 2] = (byte)(wordsOut[i] >> 16); result[i * 4 + 3] = (byte)(wordsOut[i] >> 24);
            }
            return result;
        }

        // Fragment stage input variables that read per-primitive mesh attributes get PerPrimitiveEXT and SPIR-V 1.4 (SPV_EXT_mesh_shader).
        public static byte[] DecoratePerPrimitive(byte[] spv, int[] locations)
        {
            if (locations == null || locations.Length == 0) return spv;
            Mod m = Parse(spv);
            var b = new Builder(m);
            bool any = false;
            foreach (uint vid in m.GlobalVars)
            {
                if (m.VarStorage[vid] != ScInput || !m.LocationOf.TryGetValue(vid, out uint loc)) continue;
                if (!locations.Contains((int)loc)) continue;
                b.Decorate(vid, DecPerPrimitiveEXT);
                any = true;
            }
            if (!any) return spv;
            var outInsts = new List<uint[]>();
            for (int i = 0; i < m.Insts.Count; i++)
            {
                uint[] w = m.Insts[i]; uint op = w[0] & 0xFFFF;
                if (op == OpEntryPoint)
                {
                    var ifaces = new List<uint>();
                    foreach (uint id in m.GlobalVars) if (!ifaces.Contains(id)) ifaces.Add(id);
                    var np = new List<uint> { w[1], w[2] }; np.AddRange(StringWords("main")); np.AddRange(ifaces);
                    outInsts.Add(Inst(OpEntryPoint, np.ToArray()));
                    continue;
                }
                outInsts.Add(w);
            }
            bool hasCap = outInsts.Any(w => (w[0] & 0xFFFF) == OpCapability && w.Length >= 2 && w[1] == CapMeshShadingEXT);
            bool hasExt = outInsts.Any(w => (w[0] & 0xFFFF) == OpExtension && DecodeString(w, 1) == ExtMeshShader);
            if (!hasCap)
            {
                int lastCap = -1;
                for (int i = 0; i < outInsts.Count; i++) if ((outInsts[i][0] & 0xFFFF) == OpCapability) lastCap = i;
                outInsts.Insert(lastCap + 1, Inst(OpCapability, CapMeshShadingEXT));
            }
            if (!hasExt)
            {
                int lastExt = -1, lastCap = -1;
                for (int i = 0; i < outInsts.Count; i++)
                {
                    uint op = outInsts[i][0] & 0xFFFF;
                    if (op == OpExtension) lastExt = i;
                    if (op == OpCapability) lastCap = i;
                }
                outInsts.Insert((lastExt >= 0 ? lastExt : lastCap) + 1, Inst(OpExtension, StringWords(ExtMeshShader)));
            }
            int lastDecorate = -1;
            for (int i = 0; i < outInsts.Count; i++)
            {
                uint op = outInsts[i][0] & 0xFFFF;
                if (op is OpDecorate or OpMemberDecorate or 73 or 74 or 75 or 332) lastDecorate = i;
            }
            if (lastDecorate < 0) throw new DirectCompileException("SPIRV_INVALID", "mesh fragment: module has no decoration section");
            outInsts.InsertRange(lastDecorate + 1, b.NewDecorations);
            var wordsOut = new List<uint> { Magic, Spirv14, m.Header[2], b.Next, m.Header[4] };
            foreach (uint[] inst in outInsts) wordsOut.AddRange(inst);
            byte[] result = new byte[wordsOut.Count * 4];
            for (int i = 0; i < wordsOut.Count; i++)
            {
                result[i * 4] = (byte)wordsOut[i]; result[i * 4 + 1] = (byte)(wordsOut[i] >> 8);
                result[i * 4 + 2] = (byte)(wordsOut[i] >> 16); result[i * 4 + 3] = (byte)(wordsOut[i] >> 24);
            }
            return result;
        }
    }
}
