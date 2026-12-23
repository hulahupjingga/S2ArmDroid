# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 S2Arm contributors
"""Vulkan 1.1 mesh wrapper tests. --backend uses a Vulkan loader with stubbed module
creation. --gpu also runs a real draw. MESH_TEST_CFLAGS enables sanitizers."""
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
import sys

ROOT = Path(__file__).resolve().parents[2]
DIRECT = ROOT / 'android/native/direct'
SDK = Path(os.environ.get('ANDROID_HOME', os.environ.get('ANDROID_SDK_ROOT',
           '/opt/android-sdk' if os.uname().sysname == 'Linux' else Path.home() / 'Library/Android/sdk')))
NDK = Path(os.environ.get('ANDROID_NDK_HOME', SDK / 'ndk/29.0.14206865'))
ENV = ['--target-env', 'vulkan1.1']


def tool(*names):
    for name in names:
        path = shutil.which(name) or next((NDK / 'shader-tools').glob('*/' + name), None)
        if path:
            return str(path)
    raise RuntimeError('Missing SPIR-V tool ' + '/'.join(names))


def compile_shader(tmp, name, src):
    path = tmp / name
    path.write_text('#version 450\n' + src)
    compiler = tool('glslangValidator', 'glslc')
    args = ['-V', *ENV] if 'glslang' in compiler else ['--target-env=vulkan1.1']
    spv = path.with_suffix('.spv')
    subprocess.run([compiler, *args, '-o', spv, path], check=True)
    return spv


def inspect(path):
    subprocess.run([tool('spirv-val'), *ENV, path], check=True)
    return subprocess.check_output([tool('spirv-dis'), '--raw-id', path], text=True)


# PR 1 fixture sizes. ts payload is 33 bytes. ms has 33 vertices, 9 primitives and 6 vertex components.
def raw(tmp, name, words, extra='', body='', helpers=''):
    return compile_shader(tmp, name + '.comp', f"""
layout(local_size_x=32) in;
shared uint shared_memory[{words}];
{extra}
{helpers}
void main() {{
    uint i = gl_LocalInvocationIndex;
    shared_memory[int(i)] = gl_WorkGroupID.x;
    barrier();
    {body}
}}
""")


def stage_checks(s):
    assert ' Coherent' in s, 'stage writes must use a coherent exchange buffer'
    xo = re.search(r'OpDecorate (%\d+) Coherent', s)[1]
    assert f'OpDecorate {xo} Binding 3' in s and f'OpDecorate {xo} DescriptorSet 2' in s
    assert 'OpULessThan' in s and 'OpSelect' in s, 'missing unsigned index clamp'
    constants = dict(re.findall(r'(%\d+) = OpConstant %\d+ (\d+)', s))
    barriers = re.findall(r'OpControlBarrier (%\d+) (%\d+) (%\d+)', s)
    assert len(barriers) >= 3
    assert all(constants[e] == constants[m] == '2' and int(constants[k]) & 0x148 == 0x148 for e, m, k in barriers)


def builtin(s, name):
    return re.search(r'OpDecorate (%\d+) BuiltIn ' + name + r'\b', s)[1]


SUBGROUP = """
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_vote : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle : require
"""


def native_stage(tmp, name, words, body):
    return compile_shader(tmp, name + '.comp', SUBGROUP + f"""
    layout(local_size_x=32) in;
    shared uint shared_memory[{words}];
    void main() {{
        uint i = gl_LocalInvocationIndex;
        shared_memory[i] = gl_WorkGroupID.x;
        barrier();
        {body}
    }}
    """)


def subgroup_checks(tmp, exe, mode, words):
    path = native_stage(tmp, 'native-' + mode, words, """
        uint lane = gl_SubgroupInvocationID;
        if ((lane & 1u) == 0u) {
            bool p = i < 16u;
            bool a = subgroupAll(p), b = subgroupAny(p), c = subgroupAllEqual(p);
            uint votes = subgroupBallot(p).x;
            uint masks = gl_SubgroupEqMask.x ^ gl_SubgroupGeMask.x ^ gl_SubgroupGtMask.x ^
                         gl_SubgroupLeMask.x ^ gl_SubgroupLtMask.x;
            shared_memory[i] = subgroupShuffle(i, lane ^ 2u) + votes + masks + gl_SubgroupSize +
                               uint(a) + uint(b) + uint(c);
        }
    """)
    before = inspect(path)
    wrapped, lowered = tmp / (mode + '-32.spv'), tmp / (mode + '-64.spv')
    subprocess.run([exe, mode, path, wrapped, lowered], cwd=tmp, check=True)
    s, wide = inspect(wrapped), inspect(lowered)
    stage_checks(s)
    ops = ['All', 'Any', 'AllEqual', 'Ballot', 'Shuffle']
    assert re.findall(r'OpGroupNonUniform(\w+)', s) == ops
    for name in ('Size', 'LocalInvocationId', 'EqMask', 'GeMask', 'GtMask', 'LeMask', 'LtMask'):
        assert builtin(before, 'Subgroup' + name) == builtin(s, 'Subgroup' + name)
    assert re.findall(r'OpCapability GroupNonUniform\w*', s) == re.findall(r'OpCapability GroupNonUniform\w*', before)
    assert 'OpGroupNonUniformAll' not in wide and 'OpGroupNonUniformAny' not in wide
    assert wide.count('OpGroupNonUniformBallot') > 1 and wide.count('OpGroupNonUniformShuffle') == 2

    # Only the WorkgroupId.x < header cap branch exits. Strided fills and the
    # leader store reconverge at workgroup barriers before the original body.
    wg = builtin(s, 'WorkgroupId')
    vec = re.search(r'(%\d+) = OpLoad %\d+ ' + wg + r'\b', s)[1]
    tg = re.search(r'(%\d+) = OpCompositeExtract %\d+ ' + vec + r' 0\b', s)[1]
    cond, cap = re.search(r'(%\d+) = OpULessThan %\d+ ' + tg + r' (%\d+)', s).groups()
    ptr = re.search(cap + r' = OpLoad %\d+ (%\d+)', s)[1]
    xo = re.search(r'OpDecorate (%\d+) Coherent', s)[1]
    index = re.search(ptr + r' = OpAccessChain %\d+ ' + xo + r' %\d+ (%\d+)', s)[1]
    assert re.search(index + r' = OpConstant %\d+ ' + ('3' if mode == 'ts' else '4') + r'\b', s)
    first, start, skip = re.search(r'OpBranchConditional (%\d+) (%\d+) (%\d+)', s).groups()
    assert first == cond
    assert re.search(skip + r' = OpLabel\s+OpReturn\s+' + start + r' = OpLabel', s)
    prefix = s.split('OpGroupNonUniformAll ', 1)[0]
    merges = re.findall(r'Op(?:Loop|Selection)Merge (%\d+)', prefix)
    fills = 1 if mode == 'ts' else 2
    assert prefix.count('OpReturn\n') == 1 and prefix.count('OpLoopMerge') == fills and len(merges) == fills + 3
    for merge in merges[1:-1]:  # exclude cap and the original divergent selection
        assert re.search(merge + r' = OpLabel\s+OpControlBarrier ', prefix)


def backend_checks(tmp):
    exe = tmp / 'backend'
    prefix = Path(os.environ.get('HOMEBREW_PREFIX', '/opt/homebrew'))
    inc = ['android/native/nvn', 'android/native/direct', 'android/native', 'graphics/nvn/gfx/nvn',
           'graphics/nvn/gfx/nvn/include', 'graphics/nvn/gfx/tex', 'graphics/nvn/replay', 'runtime/include']
    flags = ['-Wl,--gc-sections']
    ndk_hdr = ROOT / 'build/c883-ndk'
    if (ndk_hdr / 'vulkan/vulkan_core.h').is_file():
        flags = ['-I', str(ndk_hdr), *flags]
    if sys.platform == 'darwin':
        flags = ['-Wl,-dead_strip', '-I', prefix / 'include', '-L', prefix / 'lib', f'-Wl,-rpath,{prefix}/lib']
    subprocess.run([*shlex.split(os.getenv('CC', 'cc')), '-std=c11', '-D_DEFAULT_SOURCE', '-O1', '-pthread',
                    '-Wall', '-Wextra', '-Werror', '-Wno-unused-parameter', '-ffunction-sections', '-fdata-sections',
                    '-DS2A_ANDROID_VK_BACKEND_NVN_VK=1', *shlex.split(os.getenv('MESH_TEST_CFLAGS', '')),
                    *('-I' + p for p in inc), *flags, 'android/tests/vk/t_mesh_subgroup.c', 'runtime/src/s2a_sha256.c',
                    '-lvulkan', '-lm', '-o', exe], cwd=ROOT, check=True)
    for name, kind in [('ts-32', 'native'), ('task-32', 'native'), ('size-ms', 'size'), ('vote-ms', 'vote'),
                       ('warp-ms', 'plain'), ('declared-ms', 'plain')]:
        path = tmp / (name + '.spv')
        subprocess.run([exe, path, kind], cwd=tmp, check=True)
        narrow, wide = inspect(tmp / 'driver-32.spv'), inspect(tmp / 'driver-64.spv')
        if kind in ('native', 'vote'):
            assert 'OpGroupNonUniformAll ' in narrow and 'OpGroupNonUniformAll ' not in wide
            assert wide.count('OpGroupNonUniformBallot') > 1
            if kind == 'native':
                assert 'OpGroupNonUniformShuffle ' in wide
        elif kind == 'size':
            assert 'BuiltIn SubgroupLocalInvocationId' not in narrow and 'BuiltIn SubgroupLocalInvocationId' in wide
        else:
            assert narrow == wide == inspect(path)


def pull_values(s, expanded):
    # Evaluate this straight-line vertex module on distinct word sentinels. These addresses
    # are hand-calculated for group 2, vertex 32, primitive 34 (both cross a 32-item block).
    locations = dict(re.findall(r'OpDecorate (%\d+) Location (\d+)', s))
    vid = builtin(s, 'VertexIndex')
    xo = re.search(r'OpDecorate (%\d+) NonWritable', s)[1]
    assert f'OpDecorate {xo} Binding 3' in s and f'OpDecorate {xo} DescriptorSet 2' in s
    index = 2 * 105 + 103 if expanded else 2 * 33 + 32
    base = 128 + 2 * (560 if expanded else 400)
    vb = base + (16 if expanded else 4) + 192
    pb = base + 16 + 384 + 64 + 2
    memory = {23: 128, **{vb + i * 32: 101 + i for i in range(6)}}
    if expanded:
        # byte offset 103 is the high byte, index 255 must clamp to vertex 32.
        memory.update({base + 529 + 25: 0xff030201, pb: 107, pb + 32: 108})
    ops = {'OpIAdd': int.__add__, 'OpIMul': int.__mul__, 'OpUDiv': int.__floordiv__,
           'OpUMod': int.__mod__, 'OpShiftRightLogical': int.__rshift__,
           'OpBitwiseAnd': int.__and__, 'OpULessThan': int.__lt__}
    values, outputs = {}, {}
    for line in s.splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == 'OpStore':
            outputs[locations.get(words[1], 'position')] = values[words[2]]
        if len(words) < 5 or words[1] != '=':
            continue
        result, _, op, _, *args = words
        if op == 'OpConstant':
            values[result] = int(args[0])
        elif op == 'OpLoad':
            values[result] = index if args[0] == vid else memory[values[args[0]]]
        elif op == 'OpAccessChain' and args[0] == xo:
            values[result] = values[args[2]]
        elif op in ops:
            values[result] = ops[op](*(values[x] for x in args))
        elif op == 'OpSelect':
            values[result] = values[args[1] if values[args[0]] else args[2]]
        elif op == 'OpBitcast':
            values[result] = values[args[0]]
        elif op == 'OpCompositeConstruct':
            values[result] = tuple(values[x] for x in args)
    expected = {'position': (101, 102, 103, 104), '0': (105, 0, 0, 1), '1': (0, 0, 106, 1)}
    if expanded:
        expected.update({'2': (0, 107, 0, 1), '3': (0, 0, 0, 108)})
    assert outputs == expected, (outputs, expected)


def test(tmp):
    # Compile the actual backend gate and its log path, including both the repair and the audit.
    backend = (DIRECT.parent / 'nvn/backend_vulkan.c').read_text()
    flag = backend.index('nvn_plat_flag("nvk_cs_exit_barrier", 1)')
    begin = backend.rindex('        if (', 0, flag)
    end = backend.index('\n        }', flag) + len('\n        }')
    (tmp / 'mesh_backend_exit.inc').write_text(backend[begin:end] + '\n')
    exe = tmp / 'mesh'
    src = ROOT / 'android/tests/spirv_mesh_stage_test.c'
    subprocess.run([*shlex.split(os.getenv('CC', 'cc')), '-std=c11', '-Wall', '-Wextra', '-Werror',
                    *shlex.split(os.getenv('MESH_TEST_CFLAGS', '')), '-I', DIRECT, '-I', tmp, src, '-o', exe], check=True)

    def run(mode, path):
        dest = tmp / (path.stem + '-' + mode + '.spv')
        inspect(path)
        subprocess.run([exe, mode, path, dest], check=True, cwd=tmp)
        if not mode.startswith('reject'):
            return inspect(dest)

    stages = [
        ('ts', raw(tmp, 'base', 25)),
        ('ms', raw(tmp, 'plain', 396, body="""
        float x = uintBitsToFloat(shared_memory[i]);
        shared_memory[i] = floatBitsToUint(((x + 1.0) * x) - 2.0);
        if (i == 0) return;
        shared_memory[i + 1] = i;
        """)),
        ('task', raw(tmp, 'payload', 536, body="""
        uvec3 id = gl_WorkGroupID;
        shared_memory[5] = id.x + id.y + id.z;
        """)),
        ('ms', raw(tmp, 'taskless-global', 396, body='shared_memory[i] = gl_GlobalInvocationID.x;')),
        ('ms', raw(tmp, 'helper', 396, helpers="""
        uint SharedLoad8(uint i) { return shared_memory[i >> 2] & 255u; }
        void SharedStore8(uint i, uint x) {
            uint prev, old = shared_memory[i >> 2];
            do {
                prev = old;
                old = atomicCompSwap(shared_memory[i >> 2], prev, (prev & ~255u) | x);
            } while (old != prev);
        }
        """, body='SharedStore8(i, SharedLoad8(i));')),
        ('ms', raw(tmp, 'loops', 396, body="""
        do { i++; } while (i < 5000);
        do { i--; } while (i > 3);
        shared_memory[0] = i;
        """)),
        ('ms', raw(tmp, 'warp', 396, 'shared uint s2a_warp_xchg[32];',
                   's2a_warp_xchg[i] = i; barrier(); shared_memory[i] = s2a_warp_xchg[31-i];')),
        ('relay', raw(tmp, 'relay', 6980)),
    ]
    ssa = tmp / 'ssa.spv'
    subprocess.run([tool('spirv-opt'), '--ssa-rewrite', tmp / 'loops.spv', '-o', ssa], check=True)
    assert 'OpPhi' in inspect(ssa)
    stages.append(('ms', ssa))
    stripped = tmp / 'no-names.spv'
    subprocess.run([tool('spirv-opt'), '--strip-debug', tmp / 'warp.spv', '-o', stripped], check=True)
    stages.append(('ms', stripped))
    stages.append(('ms', compile_shader(tmp, 'no-inputs.comp', """
    layout(local_size_x=32) in;
    shared uint shared_memory[396];
    void main() { shared_memory[3] = 45; barrier(); }
    """)))
    for mode, path in stages:
        name = path.stem
        before = inspect(path)
        s = run(mode, path)
        stage_checks(s)
        assert s.count('OpFunctionCall') == before.count('OpFunctionCall'), 'entry must stay inline'
        assert s.count('OpReturn\n') == before.count('OpReturn\n') + 1, 'only the group cap adds an exit'
        wg = builtin(s, 'WorkgroupId')
        assert len(re.findall(r'OpLoad %\d+ ' + wg + r'\b', s)) == 1
        if name == 'payload':
            assert not re.search(r'OpAccessChain %\d+ ' + wg + r'\b', s)
            assert 'OpShiftRightLogical' in s and 'OpBitwiseAnd' in s
            assert s.count('OpLoopMerge') == 2 and 'OpCompositeConstruct' in s
            vec = re.search(r'(%\d+) = OpCompositeConstruct %\d+ %\d+ %\d+ %\d+', s)[1]
            private = re.search(r'OpStore (%\d+) ' + vec + r'\b', s)[1]
            assert re.search(private + r' = OpVariable %\d+ Private', s)
            assert re.search(r'OpLoad %\d+ ' + private + r'\b', s)
            assert re.search(r'OpAccessChain %\d+ ' + private + r'\b', s)
        if name == 'plain':
            fp = re.findall(r'(%\d+) = OpF(?:Add|Sub|Mul) ', s)
            assert len(fp) == 3 and all(s.count(f'OpDecorate {i} NoContraction') == 1 for i in fp)
            # Last index byte is in word 395. All invalid writes land in padding.
            pad = re.search(r'(%\d+) = OpConstant %\d+ 399\b', s)[1]
            assert re.search(r'OpSelect %\d+ %\d+ %\d+ ' + pad + r'\b', s)
        if name == 'no-names':
            assert len(re.findall(r'OpVariable %\d+ Workgroup', s)) == 1
        elif name == 'warp':
            warp = re.search(r'OpName (%\d+) "s2a_warp_xchg"', before)[1]
            assert re.search(warp + r' = OpVariable %\d+ Workgroup', s)
            assert len(re.findall(r'OpAccessChain %\d+ ' + warp + r'\b', s)) == 2
        else:
            assert not re.search(r'OpVariable %\d+ Workgroup', s)
        if name in ('helper', 'loops'):
            assert s.count('OpAtomicOr') == (1 if name == 'helper' else 2)
            assert re.search(r'OpConstant %\d+ 4096\b', s) and 'OpLogicalAnd' in s
            if name == 'loops':
                counters = re.findall(r'(%\d+) = OpVariable %\d+ Function %\d+', s)
                assert len(counters) == 1 and s.count(f'OpStore {counters[0]} ') == 2
        if name == 'helper':
            assert 'OpAtomicCompareExchange' in s
            assert s.count('OpFunctionCall') == 2
    early = run('exit', raw(tmp, 'early', 396, body='if (i == 0) return; barrier(); shared_memory[i] = i;'))
    assert early.count('OpReturn\n') == 2 and early.count('OpControlBarrier') >= 3
    run('reject', raw(tmp, 'unconditional', 396, body='while (i < 16) { shared_memory[i++] = i; }'))
    run('reject-task', raw(tmp, 'global', 536, body='shared_memory[i] = gl_GlobalInvocationID.x;'))
    run('reject', raw(tmp, 'ambiguous', 396, 'shared uint other[396];', 'other[i] = i;'))
    run('reject', raw(tmp, 'mismatch', 395))
    run('reject', raw(tmp, 'busy', 396, 'layout(set=2,binding=3) buffer Block {uint x;};', 'x = i;'))
    for mode, words in [('ts', 25), ('task', 536)]:
        subgroup_checks(tmp, exe, mode, words)
    for name, body in [('sg-barrier', 'subgroupBarrier();'),
                       ('broadcast-first', 'shared_memory[i] = subgroupBroadcastFirst(i);'),
                       ('sg-id', 'shared_memory[i] = gl_SubgroupID;')]:
        run('reject', native_stage(tmp, name, 396, body))
    run('ms', native_stage(tmp, 'size', 396, 'shared_memory[i] = gl_SubgroupSize;'))
    vote = run('ms', native_stage(tmp, 'vote', 396, 'shared_memory[i] = uint(subgroupAll(i < 7u));'))
    assert 'BuiltIn Subgroup' not in vote and 'OpGroupNonUniformAll ' in vote
    # SpirvGenerator declares these even when Workgroup memory implements every exchange.
    caps = ''.join('OpCapability GroupNonUniform' + name + '\n' for name in ('Ballot', 'Shuffle', 'Vote', 'Arithmetic'))
    asm = inspect(tmp / 'warp.spv').replace('OpCapability Shader', 'OpCapability Shader\n' + caps)
    declared = tmp / 'declared.spv'
    subprocess.run([tool('spirv-as'), *ENV, '-o', declared, '-'], input=asm, text=True, check=True)
    result = run('ms', declared)
    assert 'GroupNonUniformArithmetic' not in result and result.count('OpCapability GroupNonUniform') == 3
    if '--backend' in sys.argv or '--gpu' in sys.argv:
        backend_checks(tmp)
    fs = compile_shader(tmp, 'link.frag', """
    layout(location=9) in vec4 value;
    layout(location=0) out vec4 color;
    void main() { color = value; }
    """)
    for mode in ('pull', 'pull-prim'):
        s = run(mode, fs)
        pull_values(s, mode == 'pull-prim')
        assert ' NonWritable' in s and ' Invariant' in s and 'BuiltIn Position' in s
        assert s.count('OpReturn') == 1 and 'OpFMul' not in s and ' Fma ' not in s
        assert ('OpShiftRightLogical' in s) == (mode == 'pull-prim')
        assert (' Location 3' in s) == (mode == 'pull-prim')
        assert ' Fma ' in inspect(tmp / 'depth.spv')
        assert ' Location 9' in inspect(tmp / 'padded.spv')
    for name in ('schedule', 'expand'):
        s = inspect(tmp / (name + '.spv'))
        assert 'OpExecutionMode' in s and 'LocalSize 64 1 1' in s
        assert not re.search('GroupNonUniform|Subgroup|OpAtomic|MeshShading', s)
        assert 'OpCapability Shader' in s
    print('Vulkan 1.1 mesh: 17 wrapped stages, 2 subgroup64 rewrites, 2 pulls + 4 depth/link variants, 2 helpers passed')


def gpu(tmp):
    """Optional real, offscreen Vulkan draw on a Mac with MoltenVK and the Khronos validation layer."""
    compile_shader(tmp, 'draw-ts.comp', """
        layout(local_size_x=32) in;
        shared uint shared_memory[12];
        void main() {
            if (gl_LocalInvocationIndex == 0) {
                shared_memory[9] = 1;
                shared_memory[10] = shared_memory[0];
            }
        }
    """)
    compile_shader(tmp, 'draw-ms.comp', """
        layout(local_size_x=32) in;
        shared uint shared_memory[138];
        void main() {
            uint i = gl_LocalInvocationIndex;
            if (i < 3) {
                shared_memory[8+i] = floatBitsToUint(i == 1 ? 0.765625 : -0.75);
                shared_memory[40+i] = floatBitsToUint(i == 2 ? 0.765625 : -0.75);
                shared_memory[72+i] = floatBitsToUint(0.5);
                shared_memory[104+i] = floatBitsToUint(1.0);
            }
            if (i == 0 && (shared_memory[6] == 7 || shared_memory[0] == 7)) {
                shared_memory[136] = 1u << 24;
                shared_memory[137] = 0x00020100u;
            }
        }
    """)
    compile_shader(tmp, 'draw-fs.frag', """
        layout(location=0) out vec4 color;
        void main() { color = vec4(1,0,1,1); }
    """)
    prefix = Path(os.environ.get('HOMEBREW_PREFIX', '/opt/homebrew'))
    env = os.environ.copy()
    env.setdefault('VK_ICD_FILENAMES', str(prefix / 'opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json'))
    env.setdefault('VK_LAYER_PATH', str(prefix / 'share/vulkan/explicit_layer.d'))
    env.setdefault('VK_LAYER_VALIDATE_SYNC', '1')
    src = ROOT / 'android/tests/spirv_mesh_draw.c'
    exe = tmp / 'draw'
    subprocess.run([tool('cc'), '-std=c11', '-Wall', '-Werror', '-I', DIRECT, '-I', prefix / 'include',
                    '-L', prefix / 'lib', f'-Wl,-rpath,{prefix}/lib', src, '-lvulkan', '-o', exe], check=True)
    r = subprocess.run([exe], cwd=tmp, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(r.stdout, end='')
    r.check_returncode()
    assert not re.search(r'VUID-|SYNC-HAZARD|Validation Error', r.stdout)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as temp:
        test(Path(temp))
        if '--gpu' in sys.argv:
            gpu(Path(temp))
