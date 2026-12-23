// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 S2Arm contributors
using System;
using System.Collections.Generic;
using System.Linq;

// Execute REDUX and MATCH fixtures over physical lanes. Supply a different value per lane at the
// input load, then compare each store with a scalar reference over just that warp's active values.
internal static class WideRedux
{
    // At width 128, warp 1 is entirely inactive between active warps 0, 2 and 3.
    private static int[] WithInactiveWarp(int width) =>
        new[] { 0, 31, 64, 77, 95, 97, 126 }.Where(i => i < width).ToArray();

    public static void Verify(uint[] code, int width, int op, bool signed)
    {
        foreach (var lanes in new[] {
            Enumerable.Range(0, width).ToArray(),
            WithInactiveWarp(width),
            new[] { 0, 2, 30, 31, 32, 36, 63, 64, 87, 96, 97, 126 }.Where(i => i < width).ToArray(),
            // Opposite orderings across the two warps catch a leaked MIN/MAX contribution
            // even when the full mask happens to select the right extremum.
            new[] { 0, 32 }, new[] { 4, 36 },
            new[] { width - 1 }
        })
        {
            uint Input(int i) => unchecked(0x9e3779b9u * (uint)(i + 1) ^ (uint)i << 25);
            var output = Execute(code, lanes, (i, _) => Input(i), out int reductions);
            if (reductions != width / 32) throw new Exception($"Expected one reduction per warp, got {reductions}");
            foreach (var warp in lanes.GroupBy(i => i / 32))
            {
                var values = warp.Select(Input);
                uint expected = op switch
                {
                    0 => values.Aggregate((a, b) => a & b),
                    1 => values.Aggregate((a, b) => a | b),
                    2 => values.Aggregate((a, b) => a ^ b),
                    3 => values.Aggregate((a, b) => unchecked(a + b)),
                    4 => signed ? (uint)values.Min(x => (int)x) : values.Min(),
                    5 => signed ? (uint)values.Max(x => (int)x) : values.Max(),
                    _ => throw new ArgumentOutOfRangeException(nameof(op))
                };
                foreach (int lane in warp)
                    if (output[(lane, 1)] != expected)
                        throw new Exception($"REDUX {op} signed={signed} width={width} lane={lane} got={output[(lane, 1)]:x8} expected={expected:x8}");
            }
        }
    }

    public static void VerifyMatch(uint[] code, int width, bool u64, bool any, bool rz)
    {
        int[] full = Enumerable.Range(0, width).ToArray();
        int[] sparse = new[] { 1, 3, 31, 32, 43, 56, 63, 71, 92, 96, 117, 127 }.Where(i => i < width).ToArray();
        Run(full, i => i / 32 % 2 == 0 ? 0 : uint.MaxValue, i => (uint)~(i / 32));
        Run(sparse, _ => uint.MaxValue, _ => 0);
        Run(sparse, _ => 0, _ => uint.MaxValue);
        Run(WithInactiveWarp(width), i => i == 77 ? 0u : (uint)(i / 32), _ => 42);
        // Alternate equal and unequal warps. Change only one half of the pair at a time.
        Run(sparse, i => i % 64 == 63 ? 1u : 0u, _ => 42);
        Run(sparse, _ => 42, i => i % 64 == 31 ? 0u : uint.MaxValue);
        Run(full, i => (uint)(i & 3), i => (uint)(i & 7));
        Run(new[] { width - 1 }, _ => 0, _ => uint.MaxValue);

        void Run(int[] lanes, Func<int, uint> lo, Func<int, uint> hi)
        {
            var output = Execute(code, lanes, (i, word) => word switch
            {
                0 => lo(i), 1 when u64 => hi(i), _ => throw new Exception($"Unexpected input word {word}")
            }, out _);
            foreach (var warp in lanes.GroupBy(i => i / 32))
            {
                uint active = warp.Aggregate(0u, (mask, i) => mask | 1u << (i % 32));
                foreach (int lane in warp)
                {
                    uint same = warp.Where(i => lo(i) == lo(lane) && (!u64 || hi(i) == hi(lane)))
                        .Aggregate(0u, (mask, i) => mask | 1u << (i % 32));
                    bool all = same == active;
                    uint rd = any ? same : all ? active : 0u;
                    if ((!rz && output[(lane, 0)] != rd) || (!any && output[(lane, 1)] != (all ? 1u : 0u)))
                        throw new Exception($"MATCH u64={u64} any={any} rz={rz} width={width} lane={lane} active={active:x8} " +
                            $"expected Rd={rd:x8} P2={all}, got {output.GetValueOrDefault((lane, 0u)):x8} {output.GetValueOrDefault((lane, 1u))}");
                }
            }
        }
    }

    // Only the straight-line SPIR-V emitted for these fixtures. The last constant index of each
    // access chain identifies the input component (lo/hi) or output word (Rd/predicate).
    private static Dictionary<(int, uint), uint> Execute(uint[] code, int[] lanes, Func<int, uint, uint> input, out int reductions)
    {
        var values = lanes.ToDictionary(i => i, i => new uint[code[3]]);
        var output = new Dictionary<(int, uint), uint>();
        var pointers = new Dictionary<uint, uint>();
        var ballots = new Dictionary<uint, uint[]>();
        reductions = 0;
        uint laneId = 0;
        bool body = false;
        for (int p = 5; p < code.Length; p += (int)(code[p] >> 16))
        {
            var q = code.AsSpan(p, (int)(code[p] >> 16));
            uint op = q[0] & 0xffff;
            if (op == 71 && q[2] == 11 && q[3] == 41) laneId = q[1]; // BuiltIn SubgroupLocalInvocationId
            if (op == 54) body = true;
            if (!body && op is not (41 or 43)) continue;
            if (op is 54 or 56 or 59 or 248 or 253) continue;
            if (op == 65) { pointers.Add(q[2], values[lanes[0]][q[^1]]); continue; }
            if (op == 339) // OpGroupNonUniformBallot
            {
                if (values[lanes[0]][q[3]] != 3) throw new Exception("Expected subgroup ballot");
                var mask = new uint[4];
                foreach (int i in lanes)
                    if (values[i][q[4]] != 0) mask[i / 32] |= 1u << (i % 32);
                ballots.Add(q[2], mask);
                continue;
            }
            if (op is 349 or 353 or 354 or 356 or 357 or 359 or 360 or 361)
            {
                if (q.Length != 6 || values[lanes[0]][q[3]] != 3 || q[4] != 0)
                    throw new Exception("Expected subgroup scope and Reduce");
                uint src = q[5];
                uint result = lanes.Select(i => values[i][src]).Aggregate((a, b) => op switch
                {
                    349 => unchecked(a + b),
                    353 => (uint)Math.Min((int)a, (int)b),
                    354 => Math.Min(a, b),
                    356 => (uint)Math.Max((int)a, (int)b),
                    357 => Math.Max(a, b),
                    359 => a & b,
                    360 => a | b,
                    361 => a ^ b,
                    _ => throw new NotSupportedException()
                });
                foreach (int i in lanes) values[i][q[2]] = result;
                reductions++;
                continue;
            }
            foreach (int i in lanes)
            {
                var v = values[i];
                if (op == 62)
                {
                    if (pointers.TryGetValue(q[1], out uint index)) output.Add((i, index), v[q[2]]);
                    else v[q[1]] = v[q[2]];
                    continue;
                }
                v[q[2]] = op switch
                {
                    41 => 1,
                    43 => q[3],
                    61 => q[3] == laneId ? (uint)i : pointers.TryGetValue(q[3], out uint word) ? input(i, word) : v[q[3]],
                    81 => ballots[q[3]][q[4]],
                    83 or 124 => v[q[3]],
                    167 or 199 => v[q[3]] & v[q[4]],
                    168 => v[q[3]] == 0 ? 1u : 0u,
                    169 => v[q[3]] != 0 ? v[q[4]] : v[q[5]],
                    170 => v[q[3]] == v[q[4]] ? 1u : 0u,
                    171 => v[q[3]] != v[q[4]] ? 1u : 0u,
                    194 => v[q[3]] >> (int)v[q[4]],
                    197 => v[q[3]] | v[q[4]],
                    200 => ~v[q[3]],
                    // An inactive shuffle source yields an unspecified value, masked out by MATCH.
                    345 => values.TryGetValue((int)v[q[5]], out var peer) ? peer[q[4]] : 0xdeadbeefu,
                    _ => throw new NotSupportedException($"Unexpected SPIR-V opcode {op} in warp fixture")
                };
            }
        }
        return output;
    }
}
