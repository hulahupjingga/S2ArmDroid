#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 S2Arm contributors
"""Exercise the real C pass, validate every result, and evaluate its emitted predicate."""
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
DRIVER = r"""
#include "libpack_alpha.h"
#include <stdio.h>
int main(int argc, char **argv) {
    (void)argc;
    uint8_t *data = malloc(65536), copy[65536];
    size_t size = fread(data, 1, 65536, stdin), original = size;
    memcpy(copy, data, size);
    uint8_t *before = data;
    int ok = lp_adapt_alpha(&data, &size, atoi(argv[1])) > 0;
    if (!ok && (data != before || size != original || memcmp(copy, data, size))) abort();
    if (ok) fwrite(data, 1, size, stdout);
    free(data);
    return ok ? 0 : 1;
}
"""


def fixture(support='', binding=0, output='vec', body='OpStore %out %white', extra='', early=False):
    variable = output != 'none'
    return f"""
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" {'%out' if variable else ''}
OpExecutionMode %main OriginUpperLeft
{'OpExecutionMode %main EarlyFragmentTests' if early else ''}
{'OpName %ub "support_buffer"' if support and binding else ''}
{'OpDecorate %out Location 0' if variable else ''}
{f'''OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpDecorate %ub DescriptorSet 0
OpDecorate %ub Binding {binding}''' if support else ''}
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%true = OpConstantTrue %bool
%float = OpTypeFloat 32
%uint = OpTypeInt 32 0
%int = OpTypeInt 32 1
%vec = OpTypeVector %float 4
%rgb = OpTypeVector %float 3
%uvec = OpTypeVector %uint 4
%ivec = OpTypeVector %int 4
%one = OpConstant %float 1
%zero = OpConstant %uint 0
%three = OpConstant %uint 3
%white = OpConstantComposite %vec %one %one %one %one
%pf = OpTypePointer Output %float
{f'''%po = OpTypePointer Output %{output}
%out = OpVariable %po Output''' if variable else ''}
{f'''%block = OpTypeStruct %{support}
%pu = OpTypePointer Uniform %block
%ub = OpVariable %pu Uniform''' if support else ''}
{extra}
%main = OpFunction %void None %fn
%start = OpLabel
{body}
OpReturn
OpFunctionEnd
"""


def predicate(module, has_alpha):
    # Read actual operands and instructions. An unordered comparison, swapped
    # extract, reversed comparison or inverted kill arm must fail the oracle.
    code = [line.strip().split() for line in module.splitlines() if line.strip()]
    values = (0., 0.5, 1., float('nan'))
    for op in range(1, 9):
        for alpha in values:
            for ref in values:
                ordered = not (math.isnan(alpha) or math.isnan(ref))
                want = (False, alpha < ref, alpha == ref, alpha <= ref, alpha > ref,
                        ordered and alpha != ref, alpha >= ref, True)[op-1] if has_alpha else op != 1
                env = {}
                for row in code:
                    if row[0] == 'OpBranchConditional':
                        selected = row[2] if env[row[1]] else row[3]
                        label = code.index([selected, '=', 'OpLabel'])
                        assert (code[label+1][0] == 'OpReturn') == want, (op, alpha, ref, want)
                        break
                    if len(row) < 3 or row[1] != '=':
                        continue
                    dst, _, ins, *args = row
                    if ins == 'OpConstant':
                        env[dst] = int(args[1])
                    elif ins == 'OpVariable':
                        env[dst] = args[1]
                    elif ins == 'OpAccessChain':
                        assert env[args[1]] == 'Uniform' and env[args[2]] == 0
                        env[dst] = 'Uniform'
                    elif ins == 'OpLoad':
                        env[dst] = (op, ref, 0, 0) if env[args[1]] == 'Uniform' else (0, 0, 0, alpha)
                    elif ins == 'OpCompositeExtract':
                        env[dst] = env[args[1]][int(args[2])]
                    elif ins == 'OpBitcast':
                        env[dst] = env[args[1]]
                    elif ins.startswith(('OpFOrd', 'OpFUnord', 'OpLogical', 'OpIEqual', 'OpINotEqual')):
                        a, b = (env[i] for i in args[1:])
                        env[dst] = {'OpIEqual': a == b, 'OpINotEqual': a != b, 'OpLogicalOr': a or b,
                                    'OpLogicalAnd': a and b, 'OpFOrdEqual': a == b, 'OpFOrdLessThan': a < b,
                                    'OpFOrdGreaterThan': a > b, 'OpFOrdLessThanEqual': a <= b,
                                    'OpFOrdGreaterThanEqual': a >= b, 'OpFOrdNotEqual': ordered and a != b,
                                    'OpFUnordNotEqual': a != b}[ins]
                else:
                    raise AssertionError('missing alpha selection')


def run(tmp, flags):
    exe = tmp/'pass'
    subprocess.run([os.getenv('CC', 'cc'), '-std=c11', '-Werror', '-Wall', '-Wextra', '-O1',
                    *flags, '-I', str(tmp), '-I', str(ROOT/'android/native/direct'), '-x', 'c', '-', '-o', exe],
                   input=DRIVER.encode(), check=True)
    branch = '''OpSelectionMerge %join None
OpBranchConditional %true %other %join
%other = OpLabel
OpStore %out %white
OpReturn
%join = OpLabel'''
    minimal = fixture(output='none', body='')
    minimal = minimal[:minimal.index('%bool =')] + minimal[minimal.index('%main ='):]
    varying = fixture().replace('"main" %out', '"main" %out %input').replace(
        '%void =', 'OpDecorate %input Location 1\nOpDecorate %input Component 2\n%void =').replace(
        '%main =', '%pi = OpTypePointer Input %float\n%input = OpVariable %pi Input\n%main =')
    cases = [
        ('minimal', minimal), ('input component', varying),
        ('new', fixture()), ('uint', fixture('uvec')), ('signed', fixture('ivec')),
        ('float', fixture('vec')), ('remapped', fixture('uvec', 52)),
        ('no output', fixture(output='none', body='')), ('RGB', fixture(output='rgb', body='')),
        ('no alpha', fixture(body='%r = OpAccessChain %pf %out %zero\nOpStore %r %one')),
        ('component', fixture(body='%a = OpInBoundsAccessChain %pf %out %three\nOpStore %a %one')),
        ('returns', fixture(body=branch + '\nOpStore %out %white')),
        ('value helper', fixture(extra='%shade_fn = OpTypeFunction %vec %vec',
                                 body='%color = OpFunctionCall %vec %shade %white\nOpStore %out %color') +
         '%shade = OpFunction %vec None %shade_fn\n%arg = OpFunctionParameter %vec\n'
         '%l = OpLabel\nOpReturnValue %arg\nOpFunctionEnd\n'),
        ('bare', fixture().replace('%uint = OpTypeInt 32 0', '').replace('%zero = OpConstant %uint 0', '')
         .replace('%three = OpConstant %uint 3', '').replace('%uvec = OpTypeVector %uint 4', '')
         .replace('%bool = OpTypeBool', '').replace('%true = OpConstantTrue %bool', '')),
        ('slot 0 busy', fixture())]
    invalid = [
        ('wrong entry', fixture().replace('"main"', '"other"')),
        ('indexed output', fixture().replace('%void =', 'OpDecorate %out Index 1\n%void =')),
        ('early', fixture(early=True)), ('integer', fixture(output='ivec', body='')),
        ('unsigned', fixture(output='uvec', body='')), ('bad UBO', fixture('rgb')),
        ('offset', fixture('uvec').replace('Offset 0', 'Offset 16')),
        ('partial path', fixture(body=branch)), ('spec', fixture(extra='%s = OpSpecConstant %uint 3')),
        ('multiple', fixture().replace('OpExecutionMode', 'OpEntryPoint Fragment %other "other" %out\nOpExecutionMode') +
         '%other = OpFunction %void None %fn\n%l = OpLabel\nOpReturn\nOpFunctionEnd\n'),
        ('helper', fixture(body='%call = OpFunctionCall %void %helper') +
         '%helper = OpFunction %void None %fn\n%l = OpLabel\nOpStore %out %white\nOpReturn\nOpFunctionEnd\n'),
        ('alias', fixture(body='%p = OpCopyObject %po %out\nOpStore %p %white')),
        ('return value', fixture(body='OpStore %out %white\n' + branch).replace('OpReturn', 'OpReturnValue %one', 1))]
    for name, src in cases + invalid:
        raw = subprocess.check_output(['spirv-as', '--target-env', 'vulkan1.1', '-o', '-'], input=src.encode())
        expect = (name, src) in cases
        if expect:
            subprocess.run(['spirv-val', '--target-env', 'vulkan1.1'], input=raw, check=True)
        result = subprocess.run([exe, str(int(name == 'slot 0 busy'))], input=raw, stdout=subprocess.PIPE)
        assert result.returncode == (0 if expect else 1), name
        if not expect:
            continue
        subprocess.run(['spirv-val', '--target-env', 'vulkan1.1'], input=result.stdout, check=True)
        module = subprocess.check_output(['spirv-dis', '--raw-id'], input=result.stdout).decode()
        assert module.count('OpKill') == (2 if name == 'returns' else 1), name
        if name == 'value helper':
            assert module.count('OpReturnValue') == module.count('OpFunctionCall') == 1, name
            assert 'OpFOrdNotEqual' in module, name
        binding = 52 if name == 'remapped' else 4 if name == 'slot 0 busy' else 0
        assert module.count(' Binding ') == 1 and f' Binding {binding}\n' in module, name
        if name in ('new', 'uint', 'signed', 'float', 'no output', 'RGB'):
            predicate(module, name not in ('no output', 'RGB'))
        if name == 'no alpha':
            assert 'OpFOrd' not in module, name
        if name == 'component':
            assert 'OpFOrdNotEqual' in module, name
    for data in (raw[:12], raw[:-1], raw[:20] + bytes(4), raw[:12] + struct.pack('<I', 0xffffffff) + raw[16:]):
        assert subprocess.run([exe, '0'], input=data).returncode == 1
    print(f'PASS alpha: {len(cases)} validated modules, {len(invalid) + 4} refusals, 768 predicate checks')


def mutants(tmp):
    src = (ROOT/'android/native/direct/libpack_alpha.h').read_text()
    # A local copy keeps the product source unchanged, including on interruption.
    src = src.replace('../../../graphics/', str(ROOT/'graphics') + '/')
    cases = [
        ('NaN', 'SpvOpFOrdNotEqual,', 'SpvOpFUnordNotEqual,', '(6, 0.0, nan, False)'),
        ('compare', 'SpvOpFOrdLessThan,', 'SpvOpFOrdGreaterThan,', '(2, 0.0, 0.5, True)'),
        ('Never', 'op, m->constants[1]);', 'op, m->constants[0]);', '(1, 0.0, 0.0, False)'),
        ('early', 'p[2] == SpvExecutionModeEarlyFragmentTests', '0', 'early'),
        ('value helper', 'if (function == m->entry) return 0;', 'return 0;', 'value helper'),
        ('value entry', 'if (function == m->entry) return 0;', '', 'return value'),
        ('offset', '!block->offset0', '0', 'offset'),
        ('path', 'if (complete <= 0)', 'if (complete < 0)', 'partial path'),
        ('component', 'id[p[1]].component == 4', 'id[p[1]].component == 5', 'component'),
        ('signed target', 'type[2] != m->fp', '0', 'integer'),
    ]
    print('【负对照开始】')
    try:
        for label, old, new, expected in cases:
            assert src.count(old) == 1, label
            (tmp/'libpack_alpha.h').write_text(src.replace(old, new))
            try:
                run(tmp, [])
            except AssertionError as err:
                assert str(err) == expected, (label, err)
                print(label, 'caught by', expected)
            else:
                raise AssertionError(f'mutation survived: {label}')
    finally:
        print('【负对照结束】')
    print(f'PASS: {len(cases)} targeted alpha mutations')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        if sys.argv[1:] == ['--mutants']:
            run(Path(tmp), [])
            mutants(Path(tmp))
        else:
            run(Path(tmp), sys.argv[1:])
