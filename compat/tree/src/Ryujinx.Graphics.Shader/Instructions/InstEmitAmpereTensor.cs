// Ported from the upstream reference port (MIT), dm/third_party/ryujinx/src/Ryujinx.Graphics.Shader/Instructions/InstEmitAmpereTensor.cs
// at 0a759de7 (Ampere frontend: d3995ca4, a7bd05f4, fdb3710d, 5251763d, c4b0618c, 4de40e62, c8521eeb, 0a759de7); S2Arm keeps it unchanged except where its patch says; synced with 777a5f6c (03d92a9f, 3fe755a2, 641d1480, c94ce657, 1d4b8e82)
using Ryujinx.Graphics.Shader.Decoders;
using Ryujinx.Graphics.Shader.IntermediateRepresentation;
using Ryujinx.Graphics.Shader.Translation;
using static Ryujinx.Graphics.Shader.Instructions.InstEmitAluHelper;
using static Ryujinx.Graphics.Shader.Instructions.InstEmitHelper;
using static Ryujinx.Graphics.Shader.IntermediateRepresentation.OperandHelper;

namespace Ryujinx.Graphics.Shader.Instructions
{
    // Ampere warp-cooperative matrix instructions (HMMA, LDSM, MOVM) and packed-half compares, translated per thread. A matrix fragment is spread over the warp's 32
    // lanes in NVIDIA's documented layouts (PTX mma.m16n8k16 / ldmatrix / movmatrix): lane L holds rows L / 4 (and L / 4 + 8) at columns 2 (L % 4) and + 1. Each lane
    // gathers what it needs from the lanes that hold it with subgroup shuffles (Metal SIMD-groups are 32 wide, as the warp), and computes its own part. Field
    // positions: Mesa NAK sm70_encode.rs (OpHmma, OpLdsm, OpMovm, OpHSetP2, OpHSet2, OpHMnMx2).
    static partial class InstEmit
    {
        public static void RegisterAmpereTensor(AmpereRegistrar x)
        {
            const InstProps N = InstProps.None;

            x(0x23c, InstName.Hfma2, AHmma, N);
            x(0x83b, InstName.Lds, ALdsm, N);
            x(0x23a, InstName.Mov, AMovm, N);
            x(0x3a1, InstName.Vote, AMatch, N);
            x(0x3c4, InstName.Vote, ARedux, N, writesRd: false);
        }

        // REDUX URd, Ra (Mesa NAK OpRedux): Ra of the warp's active lanes reduced into a uniform register; 78..81: and, or, xor, sum, min, max; 73: signed min / max
        public static void ARedux(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);
            int op = x.Bits(78, 81);
            bool signed = x.Bit(73);

            if (op > 5)
            {
                throw AFail(context, $"REDUX operation {op}");
            }

            Operand src = AGpr(x.Ra);
            int warps = AHostWarps(context);
            if (warps > 1 && context.TranslatorContext.Options.TargetLanguage == TargetLanguage.Spirv)
            {
                if (x.Rd != RegisterConsts.UniformZeroIndex)
                {
                    context.Copy(Register(x.Rd, RegisterType.Uniform), AWideRedux(context, src, op, signed, warps));
                }

                return;
            }

            Operand active = AWarpActive(context, warps);
            Operand acc = null;

            for (int lane = 0; lane < 32; lane++)
            {
                Operand v = AWarpShuffle(context, src, Const(lane));
                Operand r = acc == null ? v : op switch
                {
                    0 => context.BitwiseAnd(acc, v),
                    1 => context.BitwiseOr(acc, v),
                    2 => context.BitwiseExclusiveOr(acc, v),
                    3 => context.IAdd(acc, v),
                    4 => signed ? context.IMinimumS32(acc, v) : context.IMinimumU32(acc, v),
                    _ => signed ? context.IMaximumS32(acc, v) : context.IMaximumU32(acc, v),
                };
                Operand on = context.ICompareNotEqual(context.BitwiseAnd(context.ShiftRightU32(active, Const(lane)), Const(1)), Const(0));

                // The first active lane starts the reduction; lanes that are not active leave it as it is
                acc = acc == null ? context.ConditionalSelect(on, v, Const(op == 0 ? -1 : op == 4 ? (signed ? int.MaxValue : -1) : op == 5 ? (signed ? int.MinValue : 0) : 0))
                                  : context.ConditionalSelect(on, r, acc);
            }

            if (x.Rd != RegisterConsts.UniformZeroIndex)
            {
                context.Copy(Register(x.Rd, RegisterType.Uniform), acc);
            }
        }

        // MATCH.ANY / .ALL Rd, Ra (Mesa NAK OpMatch: .U64 73, .ANY 79, the predicate of .ALL 81..84): the active lanes whose value (Ra, or Ra and Ra + 1) equals this lane's,
        // as a lane mask; .ALL gives the active mask only when every active lane agrees, and 0 otherwise, and sets the predicate to whether they do
        public static void AMatch(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);
            bool u64 = x.Bit(73), any = x.Bit(79);
            Operand lo = AGpr(x.Ra), hi = u64 ? AGpr(x.Ra + 1) : null;
            int warps = AHostWarps(context);
            if (!any && warps > 1 && context.TranslatorContext.Options.TargetLanguage == TargetLanguage.Spirv)
            {
                Operand unanimous = AWideMatchAll(context, lo, hi, warps);
                if (x.Rd < RegisterConsts.RegisterZeroIndex)
                {
                    Operand mask = context.ConditionalSelect(unanimous, AWarpActive(context, warps), Const(0));
                    context.Copy(Register(x.Rd, RegisterType.Gpr), mask);
                }

                ASetPred(context, x.Bits(81, 84), unanimous);
                return;
            }

            Operand active = AWarpActive(context, warps);
            Operand same = Const(0);

            for (int lane = 0; lane < 32; lane++)
            {
                Operand eq = context.ICompareEqual(AWarpShuffle(context, lo, Const(lane)), lo);

                if (u64)
                {
                    eq = context.BitwiseAnd(eq, context.ICompareEqual(AWarpShuffle(context, hi, Const(lane)), hi));
                }

                same = context.BitwiseOr(same, context.ConditionalSelect(eq, Const(1 << lane), Const(0)));
            }

            same = context.BitwiseAnd(same, active);
            Operand all = context.ICompareEqual(same, active);
            Operand res = any ? same : context.ConditionalSelect(all, active, Const(0));

            if (x.Rd < RegisterConsts.RegisterZeroIndex)
            {
                context.Copy(Register(x.Rd, RegisterType.Gpr), res);
            }

            if (!any)
            {
                ASetPred(context, x.Bits(81, 84), all);
            }
        }

        public static void RegisterAmpereHalfCompare(AmpereAluRegistrar alu)
        {
            alu(0x034, InstName.Hsetp2, AHsetp2, writesRd: false);
            alu(0x033, InstName.Hset2, AHset2);
            alu(0x040, InstName.Hadd2, AHmnmx2);
        }

        private static Operand ALaneId(EmitterContext context) => EmitLoadSubgroupLaneId(context);

        // The warp is 32 lanes; a host subgroup of any wider size (64 on Adreno, 128) holds several warps, warp w at lanes 32w .. 32w + 31. Lane numbers here are the
        // warp's own (0..31, ALaneId): read that lane of this lane's warp (base = host lane & ~31), and take this warp's word (host lane >> 5) of the active mask.
        // Reading physical lanes 0..31 and ballot word 0 made the second warp of every 64-lane wave reduce the first warp's values. A host subgroup of 32 emits
        // exactly what it did before; one not a whole number of warps cannot hold the warp's lanes: named failure, not wrong values.
        // S2A (#2918): a compute shader on a host subgroup narrower than the warp (16 on Mali) emits the 32-lane form, and S2ANarrowWarp rewrites its lane number,
        // shuffles, ballots and subgroup barriers into the workgroup's linear index, shared memory and workgroup barriers, which do not depend on the host width.
        // When it cannot (an exchange in divergent control flow), the translator fails by name (TranslatorContext.S2AAmpereNarrowWarp). Other stages have no shared
        // memory: named failure.
        private static int AHostWarps(EmitterContext context)
        {
            return AHostWarps(context, TranslatorContext.S2AWarpLanes(context.TranslatorContext.GpuAccessor, context.TranslatorContext.Definitions.Stage));
        }

        private static int AHostWarps(EmitterContext context, int width)
        {
            ShaderStage stage = context.TranslatorContext.Definitions.Stage;

            if (width < 32 && width > 0 && 32 % width == 0 && stage == ShaderStage.Compute)
            {
                context.TranslatorContext.S2AAmpereNarrowWarp = width;

                return 1;
            }

            if (width < 32 || width % 32 != 0 || width > 128)
            {
                throw AFail(context, $"warp-cooperative instruction on a host subgroup of {width} lanes (needs a multiple of 32, at most 128" +
                    (width < 32 ? $"; the 32-lane emulation is for compute shaders, this is {stage}" : "") + ")");
            }

            return width / 32;
        }

        private static Operand AWarpShuffle(EmitterContext context, Operand value, Operand lane)
        {
            if (AHostWarps(context) == 1)
            {
                return context.Shuffle(value, lane);
            }

            Operand warpBase = context.BitwiseAnd(context.Load(StorageKind.Input, IoVariable.SubgroupLaneId), Const(~31));

            return context.Shuffle(value, context.BitwiseOr(warpBase, lane));
        }

        // Both wide paths assume a fixed runtime width of QueryHostSubgroupSize() with SPIR-V 1.3;
        // pin it with requiredSubgroupSize for SPIR-V 1.6 or variable subgroup sizes.
        // Reduce each guest warp independently without an indexed shuffle per lane. All invocations
        // participate in each subgroup reduction. Lanes from other warps contribute the identity.
        private static Operand AWideRedux(EmitterContext context, Operand src, int op, bool signed, int warps)
        {
            (Instruction operation, int identity) = op switch
            {
                0 => (Instruction.BitwiseAnd, -1),
                1 => (Instruction.BitwiseOr, 0),
                2 => (Instruction.BitwiseExclusiveOr, 0),
                3 => (Instruction.Add, 0),
                4 => signed ? (Instruction.Minimum, int.MaxValue) : (Instruction.MinimumU32, -1),
                _ => signed ? (Instruction.Maximum, int.MinValue) : (Instruction.MaximumU32, 0),
            };

            Operand warp = context.ShiftRightU32(context.Load(StorageKind.Input, IoVariable.SubgroupLaneId), Const(5));
            Operand result = null;
            for (int w = 0; w < warps; w++)
            {
                Operand here = context.ICompareEqual(warp, Const(w));
                Operand reduced = AWarpReduce(context, here, src, operation, identity);
                result = result == null ? reduced : context.ConditionalSelect(here, reduced, result);
            }

            return result;
        }

        private static Operand AWarpReduce(EmitterContext context, Operand here, Operand src, Instruction operation, int identity)
        {
            Operand value = context.ConditionalSelect(here, src, Const(identity));
            Operand reduced = Local();
            context.Add(new Operation(Instruction.SubgroupReduce, (int)operation, reduced, value));
            return reduced;
        }

        // Only active lanes participate, so a lane's own warp is nonempty. Other warps supply
        // the unsigned identities. Min == max then means every active lane agrees, even at
        // 0 and UINT_MAX. For U64 both halves must agree independently.
        private static Operand AWideMatchAll(EmitterContext context, Operand lo, Operand hi, int warps)
        {
            Operand warp = context.ShiftRightU32(context.Load(StorageKind.Input, IoVariable.SubgroupLaneId), Const(5));
            Operand result = null;
            for (int w = 0; w < warps; w++)
            {
                Operand here = context.ICompareEqual(warp, Const(w));
                Operand Equal(Operand src)
                {
                    Operand min = AWarpReduce(context, here, src, Instruction.MinimumU32, -1);
                    Operand max = AWarpReduce(context, here, src, Instruction.MaximumU32, 0);
                    return context.ICompareEqual(min, max);
                }

                Operand equal = Equal(lo);
                if (hi != null)
                {
                    equal = context.BitwiseAnd(equal, Equal(hi));
                }

                result = result == null ? equal : context.ConditionalSelect(here, equal, result);
            }

            return result;
        }

        // Reuse the effective width from the opcode. The direct compiler records every width query.
        private static Operand AWarpActive(EmitterContext context, int warps)
        {
            Operand active = context.Ballot(Const(IrConsts.True), 0);

            if (warps == 1)
            {
                return active;
            }

            Operand warp = context.ShiftRightU32(context.Load(StorageKind.Input, IoVariable.SubgroupLaneId), Const(5));

            for (int w = 1; w < warps; w++)
            {
                active = context.ConditionalSelect(context.ICompareEqual(warp, Const(w)), context.Ballot(Const(IrConsts.True), w), active);
            }

            return active;
        }

        private static Operand AGpr(int r) => r >= RegisterConsts.RegisterZeroIndex ? Const(0) : Register(r, RegisterType.Gpr);

        // The low (0) or high (1) half of a packed pair, as a float
        private static Operand AHalf(EmitterContext context, Operand packed, int half)
        {
            return half == 0 ? context.UnpackHalf2x16Low(packed) : context.UnpackHalf2x16High(packed);
        }

        // HMMA.16816 / .1688 Rd, Ra, Rb, Rc: D (16 x 8) = A (16 x 16, or 16 x 8) * B (16 x 8, or 8 x 8) + C. Size 75 / 78 (0 m16n8k8, 1 m16n8k16), F32 accumulator and result
        // (76; else packed halves), source type 82..84 (0 f16). Lane L, g = L / 4, t = L % 4: A regs (row g / g + 8) x (columns 2t, 2t + 1; + 8 in the second half of k), B regs
        // (k 2t, 2t + 1; + 8) x (column g), C / D (row g / g + 8) x (columns 2t, 2t + 1).
        public static void AHmma(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);
            int size = x.Bits(75, 76) | (x.Bits(78, 79) << 1);
            bool f32 = x.Bit(76);

            if (size > 1 || x.Bits(82, 84) != 0)
            {
                throw AFail(context, $"HMMA size {size} source type {x.Bits(82, 84)}");
            }

            // Reference port: HMMA.16816 with an f16 accumulator in a compute shader (agl's upscaler networks: every HMMA of Donkey Kong Bananza's agl_ndsr.pck) becomes
            // MatrixMultiplyAdd, then a call of dmsh_hmma16816_f16 (TensorPass), which the shader build turns into simdgroup_matrix code. Emulated per lane, it took 32
            // shuffles and 64 FMAs a lane per HMMA, 2.3-6.5 ms a frame for the upscaler's dispatch on an M4 Pro, five times the simdgroup_matrix version's cost
            ShaderDefinitions defs = context.TranslatorContext.Definitions;

            if (size == 1 && !f32 && defs.Stage == ShaderStage.Compute)
            {
                // S2A (#2918): the helper exchanges through the scratch block; on a narrow host the warp spans two subgroups (S2ANarrowWarp registers it).
                // One width query, as ALaneId made before (the direct compiler records every query in the result)
                int width = TranslatorContext.S2AWarpLanes(context.TranslatorContext.GpuAccessor, defs.Stage);

                if (width < 32)
                {
                    AHostWarps(context, width);
                }

                int threads = defs.ComputeLocalSizeX * defs.ComputeLocalSizeY * defs.ComputeLocalSizeZ;
                bool vectorRows = context.TranslatorContext.Options.Flags.HasFlag(TranslationFlags.OrderedHmma);
                int memoryId = context.ResourceManager.GetHmmaScratchMemoryId(System.Math.Max(1, (threads + 31) / 32), vectorRows);

                Operand tidX = context.Load(StorageKind.Input, IoVariable.ThreadId, null, Const(0));
                Operand tidY = context.Load(StorageKind.Input, IoVariable.ThreadId, null, Const(1));
                Operand tidZ = context.Load(StorageKind.Input, IoVariable.ThreadId, null, Const(2));
                Operand flat = context.IAdd(tidX, context.IAdd(context.IMultiply(tidY, Const(defs.ComputeLocalSizeX)),
                                                              context.IMultiply(tidZ, Const(defs.ComputeLocalSizeX * defs.ComputeLocalSizeY))));
                Operand block = context.ShiftLeft(context.ShiftRightU32(flat, Const(5)), Const(8));   // the subgroup's 256 words (Metal SIMD-groups are 32 wide, as the warp)

                // the lane as EmitLoadSubgroupLaneId gives it, emitted where ALaneId was (after the block), so wide hosts translate as before
                Operand hmmaLane = context.Load(StorageKind.Input, IoVariable.SubgroupLaneId);

                if (width > 32)
                {
                    hmmaLane = context.BitwiseAnd(hmmaLane, Const(0x1f));
                }

                (Operand d0, Operand d1) = context.Add(Instruction.MatrixMultiplyAdd, (Local(), Local()), Const(memoryId), hmmaLane, block,
                    AGpr(x.Ra), AGpr(x.Ra + 1), AGpr(x.Ra + 2), AGpr(x.Ra + 3), AGpr(x.Rb), AGpr(x.Rb + 1), AGpr(x.Rc), AGpr(x.Rc + 1));

                if (x.Rd < RegisterConsts.RegisterZeroIndex)
                {
                    context.Copy(Register(x.Rd, RegisterType.Gpr), d0);
                }

                if (x.Rd + 1 < RegisterConsts.RegisterZeroIndex)
                {
                    context.Copy(Register(x.Rd + 1, RegisterType.Gpr), d1);
                }

                return;
            }

            int k = size == 1 ? 16 : 8;
            int aRegs = k / 4;   // 4 (k16) or 2 (k8): (row g, k lo), (row g + 8, k lo), (row g, k hi), (row g + 8, k hi)
            int bRegs = k / 8;   // 2 or 1

            Operand lane = ALaneId(context);
            Operand g = context.ShiftRightU32(lane, Const(2));
            Operand t = context.BitwiseAnd(lane, Const(3));

            // A rows g and g + 8, every k: from lanes 4g + j (j = 0..3), which hold k = 2j, 2j + 1 (+ 8)
            Operand[,] a = new Operand[2, 16];

            for (int j = 0; j < 4; j++)
            {
                Operand src = context.IAdd(context.ShiftLeft(g, Const(2)), Const(j));

                for (int r = 0; r < aRegs; r++)
                {
                    Operand v = AWarpShuffle(context, AGpr(x.Ra + r), src);
                    int row = r & 1, kb = (r >> 1) * 8 + 2 * j;
                    a[row, kb] = AHalf(context, v, 0);
                    a[row, kb + 1] = AHalf(context, v, 1);
                }
            }

            // B columns 2t and 2t + 1, every k: from lanes 4 col + j, which hold k = 2j, 2j + 1 (+ 8)
            Operand[,] b = new Operand[2, 16];

            for (int c = 0; c < 2; c++)
            {
                Operand col = context.IAdd(context.ShiftLeft(t, Const(1)), Const(c));

                for (int j = 0; j < 4; j++)
                {
                    Operand src = context.IAdd(context.ShiftLeft(col, Const(2)), Const(j));

                    for (int r = 0; r < bRegs; r++)
                    {
                        Operand v = AWarpShuffle(context, AGpr(x.Rb + r), src);
                        int kb = r * 8 + 2 * j;
                        b[c, kb] = AHalf(context, v, 0);
                        b[c, kb + 1] = AHalf(context, v, 1);
                    }
                }
            }

            // C: (row, column) of this lane's four outputs
            Operand[] acc = new Operand[4];

            for (int i = 0; i < 4; i++)
            {
                int row = i >> 1, c = i & 1;
                acc[i] = f32 ? AGpr(x.Rc + i) : AHalf(context, AGpr(x.Rc + row), c);

                for (int kk = 0; kk < k; kk++)
                {
                    acc[i] = context.FPFusedMultiplyAdd(a[row, kk], b[c, kk], acc[i]);
                }
            }

            if (f32)
            {
                for (int i = 0; i < 4 && x.Rd + i < RegisterConsts.RegisterZeroIndex; i++)
                {
                    context.Copy(Register(x.Rd + i, RegisterType.Gpr), acc[i]);
                }
            }
            else
            {
                for (int row = 0; row < 2 && x.Rd + row < RegisterConsts.RegisterZeroIndex; row++)
                {
                    context.Copy(Register(x.Rd + row, RegisterType.Gpr), context.PackHalf2x16(acc[row * 2], acc[row * 2 + 1]));
                }
            }
        }

        // LDSM.16.M88.n / .MT88.n Rd, [Ra + UR + offset]: n (72..74: 1, 2, 4) 8 x 8 matrices of halves from shared memory; lanes 8i .. 8i + 7 give the addresses of
        // matrix i's rows. Lane L receives, of each matrix, row L / 4 at columns 2 (L % 4), + 1 (one register); transposed (78..80 = 1), column L / 4 at rows 2 (L % 4), + 1.
        public static void ALdsm(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);
            int count = 1 << x.Bits(72, 74);
            int mode = x.Bits(78, 80);

            if (count > 4 || mode > 1)
            {
                throw AFail(context, $"LDSM mode {mode} count {count}");
            }

            Operand addr = context.IAdd(ALocalAddress(context, x, 32, stride: false), Const((int)x.SignedField(40, 64)));
            Operand lane = ALaneId(context);
            Operand g = context.ShiftRightU32(lane, Const(2));
            Operand t = context.BitwiseAnd(lane, Const(3));
            int id = context.ResourceManager.SharedMemoryId;
            Operand[] results = new Operand[count];

            for (int m = 0; m < count; m++)
            {
                if (mode == 0)
                {
                    Operand rowAddr = AWarpShuffle(context, addr, context.IAdd(g, Const(8 * m)));
                    Operand byteOffset = context.IAdd(rowAddr, context.ShiftLeft(t, Const(2)));
                    results[m] = context.Load(StorageKind.SharedMemory, id, context.ShiftRightU32(byteOffset, Const(2)));
                }
                else
                {
                    Operand[] h = new Operand[2];

                    for (int j = 0; j < 2; j++)
                    {
                        Operand row = context.IAdd(context.ShiftLeft(t, Const(1)), Const(j));
                        Operand rowAddr = AWarpShuffle(context, addr, context.IAdd(row, Const(8 * m)));
                        Operand byteOffset = context.IAdd(rowAddr, context.ShiftLeft(g, Const(1)));
                        Operand word = context.Load(StorageKind.SharedMemory, id, context.ShiftRightU32(byteOffset, Const(2)));
                        h[j] = context.BitfieldExtractU32(word, context.ShiftLeft(context.BitwiseAnd(byteOffset, Const(2)), Const(3)), Const(16));
                    }

                    results[m] = context.BitwiseOr(h[0], context.ShiftLeft(h[1], Const(16)));
                }
            }

            for (int m = 0; m < count && x.Rd + m < RegisterConsts.RegisterZeroIndex; m++)
            {
                context.Copy(Register(x.Rd + m, RegisterType.Gpr), results[m]);
            }
        }

        // MOVM.16.MT88 Rd, Ra: the 8 x 8 matrix of halves the warp holds (lane L: row L / 4, columns 2 (L % 4), + 1), transposed into the same layout
        public static void AMovm(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);

            if (x.Bits(78, 80) != 0)
            {
                throw AFail(context, $"MOVM mode {x.Bits(78, 80)}");
            }

            Operand lane = ALaneId(context);
            Operand r = context.ShiftRightU32(lane, Const(2));
            Operand t = context.BitwiseAnd(lane, Const(3));
            Operand src = AGpr(x.Ra);
            Operand[] h = new Operand[2];

            for (int j = 0; j < 2; j++)
            {
                // out (r, c = 2t + j) = in (c, r): held by lane 4c + r / 2, half r % 2
                Operand c = context.IAdd(context.ShiftLeft(t, Const(1)), Const(j));
                Operand v = AWarpShuffle(context, src, context.IAdd(context.ShiftLeft(c, Const(2)), context.ShiftRightU32(r, Const(1))));
                h[j] = context.BitfieldExtractU32(v, context.ShiftLeft(context.BitwiseAnd(r, Const(1)), Const(4)), Const(16));
            }

            if (x.Rd < RegisterConsts.RegisterZeroIndex)
            {
                context.Copy(Register(x.Rd, RegisterType.Gpr), context.BitwiseOr(h[0], context.ShiftLeft(h[1], Const(16))));
            }
        }

        // HSETP2 Pd0, Pd1, a, b, P: each half's comparison (76..80) combined with P (87..90) by the operation at 69..71; with .H_AND (71) the two halves' results ANDed
        // into Pd0 and its negation into Pd1
        public static void AHsetp2(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);
            (Operand[] a, Operand[] b) = AHalfSecond(context, x);

            Operand lo = GetFPComparison(context, (FComp)x.Bits(76, 80), a[0], b[0]);
            Operand hi = GetFPComparison(context, (FComp)x.Bits(76, 80), a[1], b[1]);

            if (x.Bit(71))
            {
                lo = context.BitwiseAnd(lo, hi);
                hi = context.BitwiseNot(lo);
            }

            Operand p = APred(context, x, 87, 90);
            BoolOp bop = (BoolOp)x.Bits(69, 71);

            ASetPred(context, x.Bits(81, 84), GetPredLogicalOp(context, bop, lo, p));
            ASetPred(context, x.Bits(84, 87), GetPredLogicalOp(context, bop, hi, p));
        }

        // HSET2 Rd, a, b, P: each half 1.0 (.BF, 71) or all ones where (comparison bop P) holds, else 0
        public static void AHset2(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);
            (Operand[] a, Operand[] b) = AHalfSecond(context, x);
            Operand p = APred(context, x, 87, 90);
            BoolOp bop = (BoolOp)x.Bits(69, 71);
            Operand res = Const(0);

            for (int i = 0; i < 2; i++)
            {
                Operand cond = GetPredLogicalOp(context, bop, GetFPComparison(context, (FComp)x.Bits(76, 80), a[i], b[i]), p);
                Operand v = context.ConditionalSelect(cond, Const(x.Bit(71) ? 0x3c00 : 0xffff), Const(0));
                res = context.BitwiseOr(res, i == 0 ? v : context.ShiftLeft(v, Const(16)));
            }

            ASet(context, x, res);
        }

        // HMNMX2 Rd, a, b, P: each half's minimum where P (87..90) holds, else maximum
        public static void AHmnmx2(EmitterContext context)
        {
            AmpereOp x = new(context.CurrOp);

            if (x.Bit(78) || x.Bit(81) || x.Bit(82) || x.Bit(85))
            {
                throw AFail(context, "HMNMX2 .F32 / .NAN / .XORSIGN / .BF16");
            }

            (Operand[] a, Operand[] b) = AHalfSecond(context, x);
            Operand p = APred(context, x, 87, 90);
            Operand[] r = new Operand[2];

            for (int i = 0; i < 2; i++)
            {
                r[i] = context.ConditionalSelect(p, context.FPMinimum(a[i], b[i]), context.FPMaximum(a[i], b[i]));
            }

            ASet(context, x, context.PackHalf2x16(r[0], r[1]));
        }
    }
}
