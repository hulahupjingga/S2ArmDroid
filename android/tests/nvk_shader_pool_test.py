#!/usr/bin/env python3
"""Real new-layer shader producer and REQUEST builders; synthetic source/compiler boundary."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'android/tests'))
import host_link
sys.path.insert(0, str(ROOT / 'android/core-link'))
import link_symbols

def main():
    out = ROOT / 'build/nvk-shader-pool-test'
    out.mkdir(parents=True, exist_ok=True)
    # host_link's transient objects must also remain in this worktree.
    tempfile.tempdir = str(out)
    native = ROOT / 'android/native'
    gfx = ROOT / 'graphics/nvn'
    ndk = link_symbols.find_ndk()
    if ndk is None:
        raise RuntimeError('requires pinned NDK 29.0.14206865 headers (no download or skip): set ANDROID_NDK_HOME to it, '
                           'or install it at $ANDROID_HOME/ndk/29.0.14206865 or ~/Android/Sdk/ndk/29.0.14206865')
    host = 'darwin-x86_64' if sys.platform == 'darwin' else 'linux-x86_64'
    sysinc = ndk/'toolchains/llvm/prebuilt'/host/'sysroot/usr/include'
    if not (sysinc/'vulkan/vulkan.h').is_file():
        raise RuntimeError('NDK Vulkan headers missing')
    include = out/'include'
    include.mkdir(exist_ok=True)
    for name in ('vulkan', 'vk_video'):
        if (sysinc/name).exists() and not (include/name).exists():
            (include/name).symlink_to(sysinc/name)
    inc = (include, ROOT/'runtime/include', native, native/'nvn', native/'direct', gfx, gfx/'replay', gfx/'gfx/nvn',
           gfx/'gfx/nvn/include', ROOT/'android/tests/vkhost', native/'gfx_plat')
    libs = [gfx/'replay/nvn_unimpl.c', gfx/'replay/rp_state.c', native/'nvn/nvn_vk_compute_request.c',
            native/'nvn/nvn_vk_prog_warm.c']   # nvk_shader.c 的预热发布/清单记账在 nvn_vk_prog_warm.c
    libs += [ROOT/'runtime/src/direct_host.c']
    libs += [native/'direct'/f for f in ('source_store.c', 'control.c', 'input_identity.c',
                                        'texture_facts.c', 'json.c', 'compile_request.c')]
    libs += [ROOT/'runtime/src/s2a_sha256.c']
    strip = '-Wl,-dead_strip' if sys.platform == 'darwin' else '-Wl,--gc-sections'
    base = [os.environ.get('CC', 'cc'), '-std=c11', '-O1', '-Wall', '-Wextra', '-Werror',
            '-Wno-unused-parameter', '-ffunction-sections', '-fdata-sections', '-pthread']
    # glibc 在 -std=c11 下不暴露 POSIX.1-2008 声明（O_CLOEXEC / openat / fstatat / strdup 等），
    # host_link 自动补链的 offline_library.c、program_cache.c 要用。宏只加在测试侧、只加给非 macOS：
    # 这两个文件还要给 NDK 和苹果宿主编，在源文件里定义会改变 macOS 上的可见声明；macOS 的参数与原来逐字相同。
    if sys.platform != 'darwin':
        # glibc 在 -std=c11 下不暴露 POSIX 声明（O_CLOEXEC / openat / fstatat / strdup / realpath 等），
        # host_link 自动补链的 offline_library.c、program_cache.c 要用。用 _GNU_SOURCE（POSIX 宏的超集：
        # 新版 glibc 里 realpath 不算在 _POSIX_C_SOURCE 200809 的可见集里）。宏只加在测试侧、只加给非 macOS：
        # 这两个文件还要给 NDK 和苹果宿主编，在源文件里定义会改变 macOS 上的可见声明。
        base.append('-D_GNU_SOURCE')
    if sys.argv[1:2] == ['--tsan']:
        sys.argv.pop(1)
        base += ['-fsanitize=thread', '-fno-omit-frame-pointer', '-g']
    base += ['-I'+str(p) for p in inc]
    original = native/'gfx_plat/nvk_shader.c'

    def run(name, source, extra_libs=None, args=(), env=None, extra_flags=()):
        exe = out/name
        src = [ROOT/'android/tests/nvk_shader_pool_test.c', source, *(extra_libs if extra_libs is not None else libs)]
        host_link.run(base + list(extra_flags) + [str(p) for p in src] + [strip, '-lm', '-o', str(exe)], check=True, timeout=60)
        return subprocess.run([str(exe), *args], capture_output=True, text=True, timeout=30, env=env)

    if sys.argv[1:] in ([], ['--peek-queue']):
        result = run('peek-queue', ROOT/'android/tests/nvk_shader_peek_queue_test.c',
                     args=('--peek-queue',), extra_flags=['-DS2A_TEST_PEEK_QUEUE'])
        sys.stdout.write(result.stdout)
        sys.stderr.write(result.stderr)
        if result.returncode or sys.argv[1:]:
            return result.returncode

    if len(sys.argv) >= 2 and sys.argv[1] == '--input-sig':
        mode = sys.argv[2:]
        if mode not in ([], ['address'], ['thread'], ['mutants']):
            raise ValueError('--input-sig [address|thread|mutants]')
        flags = ['-DS2A_TEST_INPUT_SIG']
        if mode in (['address'], ['thread']):
            flags += ['-fsanitize=' + mode[0], '-fno-omit-frame-pointer', '-g']
        fixture = ROOT/'android/tests/shader_input_sig_test.c'
        result = run('input-sig', fixture,
                     args=('--input-sig',), extra_flags=flags)
        sys.stdout.write(result.stdout)
        sys.stderr.write(result.stderr)
        if result.returncode or mode != ['mutants']:
            return result.returncode
        variants = (
            ('non-power-of-two', 'const int power_of_two = al && !(al & mask);',
             'const int power_of_two = al != 0;', 'SSBO alignment matches modulo'),
            ('last-ssbo-slot', '{ un = 1; um[st] |= 1u << i; }',
             '{ un = 1; um[st] |= 1u << ((i + 1) & 15); }', 'used slot 15 unaligned'),
            ('unshared-high-zero', '    if (!any) {\n        if (!g_high_zero_sig.ok',
             '    if (0 && !any) {\n        if (!g_high_zero_sig.ok', 'zero high slots share one fact calculation'),
            ('stale-high-zero', 'g_high_zero_sig.rg != rg',
             '0', 'zero cache checks registry generation'),
            ('last-combined-slot', 'handles_equal(c->h, rp_S.tex[st], 32)',
             'handles_equal(c->h, rp_S.tex[st], 31)', 'combined cache sees low-ID zero nonzero handle'),
            ('lost-zero-attributes', 'h *= sig_zero_run[16 - nattr];',
             'h *= sig_zero_run[0];', 'input digest exactly matches prior field order'),
        )
        code = original.read_text()
        print('【负对照开始】', flush=True)
        for name, before, after, expected in variants:
            assert code.count(before) == 1, name
            source = out/f'input-sig-{name}.c'
            source.write_text(code.replace(before, after))
            harness = out/'input-sig-harness.c'
            harness.write_text(fixture.read_text().replace('../native/gfx_plat/nvk_shader.c', str(source)))
            result = run('input-sig-' + name, harness, args=('--input-sig',), extra_flags=flags)
            assert result.returncode == 1 and 'FAIL: shader input signature: ' + expected in result.stderr, (
                name, result.stdout, result.stderr)
            print(f'{name}: expected assertion failure: {expected}', flush=True)
        print('【负对照结束】', flush=True)
        print(f'PASS: input signature and {len(variants)} targeted mutations')
        return 0

    if sys.argv[1:] == ['--graphics-canon']:
        result = run('graphics-canon', original, args=('--graphics-canon',))
        results = [result]
        if result.returncode == 0:
            for variant in ('off', 'note-off', 'check', 'c1-repair'):
                results.append(subprocess.run([str(out / 'graphics-canon'), '--graphics-canon', variant],
                                              capture_output=True, text=True, timeout=30))
            results.append(subprocess.run([str(out / 'graphics-canon'), '--graphics-canon-alias'],
                                          capture_output=True, text=True, timeout=30))
        for result in results:
            sys.stdout.write(result.stdout)
            sys.stderr.write(result.stderr)
        return int(any(result.returncode for result in results))

    if sys.argv[1:] == ['--graphics-canon-mutants']:
        collision = ('return nvn_hm_hash(bytes, len);', 'return 1;')
        cases = (
            ('collision-control', (collision,), None),
            ('digest-only', (collision, ('e->len != n || memcmp(e->bytes, bytes, n)', 'e->len != n')),
             'changed sampled texture format bypasses the warm identity'),
            ('inactive-fs', (('if (!canon || (stages & 2u)) MIX(combined_fact_sig(S, 1));', 'MIX(combined_fact_sig(S, 1));'),),
             'equivalent raw fields hit canonical L1'),
            ('effective-writes', (('MIX(gfx_color_writes(S, q));', 'MIX(0);'),), 'effective colour writes split L1'),
            ('native-rt', (('num_type_code(q->rt_format[i], 0) << (2 * i)', '(q->rt_format[i] & 0xffu) << (2 * i)'),),
             'equivalent raw fields hit canonical L1'),
            ('quad-topology', ((' | ((q->prim == 0x7u) << 4)', ''),), 'quad primitive ID rule keeps its own identity'),
            ('ignore-ssbo', (('MIX(any); MIX(un | (unused << 1));', '(void)unused;'),),
             'changed SSBO gate bypasses the aligned warm identity'),
            ('ignore-registry', (('m->registry == registry && m->snap.id == id', 'm->snap.id == id'),),
             'changed sampled texture format bypasses the warm identity'),
            ('ignore-provider', (('e->session != pc->session || e->generation != pc->generation ||', ''),),
             'old canonical index cannot cross provider generation'),
            ('no-seed', (('if (from_warm && !e->failed) canon_publish_locked(identity, e);', ''),),
             'first draw uses the preseeded canonical index'),
            ('accept-retired', (('if (!p || p != pub->entry || p->failed || p->prog.lib_bad) continue;', 'if (!p || p != pub->entry || p->failed) continue;'),),
             'canonical candidate is rejected before adoption'),
        )
        cases += (
            ('ignore-c1-version', (('note->source_c1[st] == source->stamps[i].version', '((void)i, 1)'),),
             'source version change requires C1 to be acquired again'),
        )
        for name, edits, expected in cases:
            text = original.read_text()
            for old, new in edits:
                assert text.count(old) == 1, (name, old)
                text = text.replace(old, new)
            mutant = out / f'canon-{name}.c'
            mutant.write_text(text)
            args = ('--graphics-canon', 'c1-repair') if name == 'ignore-c1-version' else ('--graphics-canon',)
            result = run('canon-' + name, mutant, args=args)
            sys.stdout.write(result.stdout)
            sys.stderr.write(result.stderr)
            if expected is None:
                assert result.returncode == 0, name
                print('PASS: equal locator hashes still require exact canonical bytes', flush=True)
            else:
                assert result.returncode == 1 and 'FAIL: ' + expected in result.stderr, name
                print('Mutation detected: ' + expected, flush=True)
        return 0

    if sys.argv[1:] == ['--graphics-epoch']:
        result = run('graphics-epoch', original, args=('--graphics-epoch',))
        results = [result]
        if result.returncode == 0:
            for variant in ('off', 'check'):
                results.append(subprocess.run([str(out / 'graphics-epoch'), '--graphics-epoch', variant],
                                              capture_output=True, text=True, timeout=30))
        for result in results:
            sys.stdout.write(result.stdout)
            sys.stderr.write(result.stderr)
        return int(any(result.returncode for result in results))

    if sys.argv[1:] == ['--graphics-epoch-mutants']:
        store = native/'direct/source_store.c'
        for src, removed, replacement, expected in (
            (original, 'nvn_plat_flag("nvk_prog_epoch_reval", 1)', 'nvn_plat_flag("nvk_prog_epoch_reval", 0)',
             'unrelated source: expected 1 fast hit'),
            (store, ' || e->seq != want->version', '',
             'evicted and reinserted active source takes the slow path'),
            (store, 'memcmp(e->content_sha, want->sha, sizeof want->sha)', '0',
             'short key match cannot hide a full SHA mismatch'),
        ):
            contents = src.read_text()
            assert contents.count(removed) == 1, removed
            mutant = out / ('mutant-' + src.name)
            mutant.write_text(contents.replace(removed, replacement))
            result = run('graphics-epoch-mutant', mutant if src == original else original,
                         extra_libs=[mutant if lib == src else lib for lib in libs], args=('--graphics-epoch',))
            sys.stdout.write(result.stdout)
            sys.stderr.write(result.stderr)
            assert result.returncode == 1 and 'FAIL: ' + expected in result.stderr, expected
            print('Mutation detected: ' + expected, flush=True)
        return 0

    if sys.argv[1:] == ['--binding-index']:
        exe = out/'binding-index'
        tests = ROOT/'android/tests'
        host_link.run(base + ['-include', str(tests/'spirv_index_alloc.h'), str(tests/'spirv_binding_index_test.c'),
                              *map(str, libs), str(native/'nvn/nvn_vk_program_result.c'), strip, '-lm', '-o', str(exe)],
                      check=True, timeout=60)
        corpus = sorted((ROOT/'compat/tree/src').rglob('*.spv'))
        assert corpus, "missing checked-in SPIR-V corpus"
        result = subprocess.run([str(exe), *map(str, corpus)], capture_output=True, timeout=30)
        (out/'binding-index.txt').write_bytes(result.stdout)
        sys.stderr.buffer.write(result.stderr)
        if result.returncode:
            return result.returncode
        assert result.stdout == (tests/'golden/spirv_binding_build.txt').read_bytes()
        return 0

    if sys.argv[1:] == ['--fill-facts']:
        identity = out/'fill-facts.bin'
        result = run('fill-facts', ROOT/'android/tests/fill_facts_test.c',
                     args=('--fill-facts', str(identity)), extra_flags=('-DS2A_TEST_FILL_FACTS',))
        sys.stdout.write(result.stdout)
        sys.stderr.write(result.stderr)
        if result.returncode:
            return result.returncode
        assert identity.read_bytes() == bytes.fromhex((ROOT/'android/tests/golden/fill_facts_identity.hex').read_text(encoding='ascii'))
        return 0

    if sys.argv[1:] in (['--lp-prepared'], ['--lp-prepared-plain'], ['--lp-prepared-mutants']):
        cases = [('scalar', 'sampler2D tex', '', 'texture(tex, uv)'),
                 ('array', 'sampler2D tex[2]', '', 'texture(tex[int(gl_FragCoord.x) & 1], uv)'),
                 ('alias', 'sampler2D tex', 'layout(set=0,binding=10) uniform sampler2D aliasTex;',
                  'texture(tex, uv) + texture(aliasTex, uv)'),
                 ('1d-array', 'sampler1DArray tex', '', 'texture(tex, vec2(uv.x, 0))'),
                 ('2d-array', 'sampler2DArray tex', '', 'texture(tex, vec3(uv, 0))'),
                 ('cube-array', 'samplerCubeArray tex', '', 'texture(tex, vec4(uv, 1, 0))'),
                 *((shape, 'sampler2D tex', '', 'texture(tex, uv)')
                   for shape in ('high', 'separate', 'ubo', 'ubo-pair'))]
        fixtures = []
        for shape, sampler, extra, sample in cases:
            glsl = out / f'prepared-{shape}.frag'
            spv = out / f'prepared-{shape}.spv'
            glsl.write_text(f"""#version 450
layout(set=0,binding=4) uniform {sampler};
layout(set=0,binding=16,std430) readonly buffer Constant {{ float bias; }};
layout(location=0) out vec4 color;
{extra}
void main() {{
    vec2 uv = gl_FragCoord.xy + vec2(bias);
    color = {sample};
}}
""")
            command = ['glslc', '--target-env=vulkan1.1'] if shutil.which('glslc') else [
                'glslangValidator', '-V', '--target-env', 'vulkan1.1']
            subprocess.run([*command, str(glsl), '-o', str(spv)], check=True)
            fixtures.append((str(spv), shape))
        sanitized = sys.argv[1:] != ['--lp-prepared-plain']
        flags = ['-DS2A_TEST_LP_PREPARED', '-DS2A_TEST_PREP']
        if sanitized:
            flags += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all']
        unit = ROOT / 'android/tests/lp_prepared_facts_test.c'
        shader_text = original.read_text(encoding='utf-8')
        # 源快照借用计数：被测着色器里的 s2a_source_acquire 换成夹具的计数版（nvk_shader_pool_test.c，S2A_TEST_PREP）。
        shim = '#define s2a_source_acquire prep_test_source_acquire\n'

        def build(name, text, args):
            source = out / f'{name}-nvk-shader.c'
            source.write_text(shim + text, encoding='utf-8')
            return run(name, unit, args=args, extra_flags=(*flags, f'-DLP_PREPARED_SHADER_SOURCE="{source}"'))

        if sys.argv[1:] == ['--lp-prepared-mutants']:
            variants = [
                ('empty-source', 'if (atomic_load_explicit(&g_lp_prep_v2, memory_order_relaxed) &&',
                 'if (0 && atomic_load_explicit(&g_lp_prep_v2, memory_order_relaxed) &&',
                 'scalar', 'empty resident table source acquires'),
                ('float-split', 'prepare->options.v2 ? g.color_outputs : &color', '&color',
                 'scalar', '600 Float identities: one stop report'),
                ('no-c1', 'if (!lp_prepared_c1_ok(&p->prog, q))', 'if (0 && !lp_prepared_c1_ok(&p->prog, q))',
                 'scalar', 'same source SHA with different effective C1 tail'),
                ('no-normalization', '|| t->is_buffer || !t->normalized ||', '|| t->is_buffer ||',
                 'scalar', 'a changed effective target does not reuse the prepared stages'),
                ('no-ubo-prep', 'case NVN_RB_TEX: case NVN_RB_TEXU:',
                 'case NVN_RB_TEX:', 'ubo', 'ubo reuses stage load across Float masks and identities'),
                ('no-separate-coordinate', '*bank = 2; *word = 90 + 2 * (b->src_reg - 128);',
                 '*bank = 2; *word = 88 + 2 * (b->src_reg - 128);',
                 'separate', 'separate starts with a two-stage library program'),
            ]
            by_shape = {shape: (spv, shape) for spv, shape in fixtures}
            print('【负对照开始】', flush=True)
            for name, before, after, shape, expected in variants:
                assert shader_text.count(before) == 1, name
                result = build(f'prepared-mutant-{name}', shader_text.replace(before, after),
                               ('--lp-prepared', *by_shape[shape]))
                if result.returncode != 1 or f'FAIL: {expected}' not in result.stderr:
                    print(result.stdout, result.stderr, file=sys.stderr)
                    raise AssertionError(f'{name}: expected assertion {expected!r}, rc={result.returncode}')
                print(f'PASS: prepared mutant {name}: {expected}')
            print('【负对照结束】', flush=True)
            print(f'PASS: {len(variants)} prepared reuse mutants')
            return 0

        name = 'libpack-prepared' if sanitized else 'libpack-prepared-plain'
        first = build(name, shader_text, ('--lp-prepared',))
        results = [first]
        arms = [('--lp-prepared-off',), ('--lp-prepared-facts',),
                *(('--lp-prepared', *fixture) for fixture in fixtures)]
        for args in arms:
            results.append(subprocess.run([str(out / name), *args],
                                          capture_output=True, text=True, timeout=30))
        for fixture in fixtures:
            if fixture[1] in ('scalar', '2d-array', 'high', 'separate', 'ubo'):
                results.append(subprocess.run([str(out / name), '--lp-prepared', *fixture],
                                              capture_output=True, text=True, timeout=30,
                                              env=dict(os.environ, S2A_TEST_PREP_V2='0')))
        for result in results:
            print(result.stdout, end='')
            print(result.stderr, end='', file=sys.stderr)
        if any(result.returncode for result in results):
            return 1
        if not sanitized:
            return 0

        variants = [
            ('one-class', '    return fi.kind == NVN_FMT_UINT ? 2 : fi.kind == NVN_FMT_SINT ? 3 : 1;',
             '    return 1;', 'prepared rejects cross-class R8Unorm -> R8Uint'),
            ('skip-class-comparison',
             '    if (memcmp(p->num_class, num_class, sizeof num_class)) { lp_diag_add(LP_CLONE_CLASS); return NULL; }\n',
             '', 'prepared rejects cross-class R8Uint -> R16Sint'),
        ]
        print('【负对照开始】', flush=True)
        for variant, before, after, assertion in variants:
            assert shader_text.count(before) == 1, (variant, 'mutation anchor')
            result = build(f'prepared-{variant}', shader_text.replace(before, after), ('--lp-prepared-facts',))
            assert result.returncode == 1 and f'FAIL: {assertion}' in result.stderr, (
                variant, result.returncode, result.stdout, result.stderr)
            assert 'AddressSanitizer' not in result.stderr and 'runtime error:' not in result.stderr, result.stderr
            print(f'{variant}: expected assertion failure: {assertion}')
        print('【负对照结束】', flush=True)
        print(f'PASS: {len(variants)} prepared numeric negative controls')
        return 0

    if sys.argv[1:] == ['--lib-mask-mutants']:
        # 事实复用登记库程序的掩码 fact_cache_mask_lib：fact_mask_lib_test.c 逐类核拒收（真头文件全过）；
        #   负对照：在 fact_cache_mask_lib 函数体里逐类撤掉拒收 / 收窄条件，对应那一行必红（别的函数里同样的文字不动）
        cache_path = native/'gfx_plat/nvk_shader_fact_cache.h'
        cache = cache_path.read_text()
        base.append('-I'+str(native/'gfx_plat'))
        test_c = ROOT/'android/tests/fact_mask_lib_test.c'
        def build_run(tag, header_text):
            d = out/('lib-mask-' + tag); d.mkdir(exist_ok=True)
            (d/'nvk_shader.c').write_text(original.read_text())
            (d/'nvk_shader_fact_cache.h').write_text(header_text)
            src = d/'fact_mask_lib_test.c'
            src.write_text(test_c.read_text().replace('#include "../native/gfx_plat/nvk_shader.c"', f'#include "{d/"nvk_shader.c"}"'))
            exe = d/'test'
            host_link.run(base + ['-I' + str(ROOT/'android/tests'), str(src), *map(str, libs), strip, '-lm', '-o', str(exe)], check=True, timeout=120)
            return subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
        good = build_run('real', cache)
        sys.stdout.write(good.stdout)
        assert good.returncode == 0 and 'all checks passed' in good.stdout, (good.returncode, good.stdout, good.stderr)
        lo = cache.index('static int fact_cache_mask_lib(')
        hi = cache.index('\n}\n', lo) + 3
        body = cache[lo:hi]
        for name, before, after, expected in [
            ('tbuf', 'e->src_kind == NVN_RB_TBUF ', '0 ', 'texture buffer (TBUF) refused'),
            ('texu', 'e->src_kind == NVN_RB_TEXU ', '0 ', 'user-cbuf texture handle (TEXU) refused'),
            ('tbufu', 'e->src_kind == NVN_RB_TBUFU ', '0 ', 'user-cbuf texture buffer handle (TBUFU) refused'),
            ('texp', 'e->src_kind == NVN_RB_TEXP ', '0 ', 'whole texture pool (TEXP) refused'),
            ('sampp', 'e->src_kind == NVN_RB_SAMPP ', '0 ', 'whole sampler pool (SAMPP) refused'),
            ('image', 'e->cls == NVN_GPU_RES_IMAGE ', '0 ', 'storage image refused'),
            ('image-tbuf', 'e->cls == NVN_GPU_RES_IMAGE_TBUF)', '0)', 'storage image buffer refused'),
            ('array', 'e->count != 1 || ', '', 'combined texture array refused'),
            ('high-slot', 'e->src_reg >= 32 || ', '', 'combined slot >= 32 refused'),
            ('second-source', ' || e->src_reg2 != UINT16_MAX', '', 'separate sampler second source refused'),
            ('live', '!pg->lib_sourced || ', '', 'live-compiled program refused'),
            ('compute', ' || pg->is_compute', '', 'compute program refused'),
        ]:
            assert body.count(before) == 1, (name, 'mutation anchor')
            r = build_run(name, cache[:lo] + body.replace(before, after) + cache[hi:])
            assert r.returncode != 0 and ('FAIL: ' + expected) in r.stderr, (name, r.returncode, r.stdout, r.stderr)
            print(f'NEGATIVE CONTROL PASS: lib mask {name} -> FAIL: {expected}', flush=True)
        return 0

    if sys.argv[1:] == ['--fu-reflection']:
        import base64
        exe = out/'graphics-fu-reflection'
        host_link.run(base + [str(ROOT/'android/tests/graphics_image_layout_test.c'), *map(str, libs),
                              strip, '-lm', '-o', str(exe)], check=True, timeout=120)
        source = out/'fu-image.frag'
        binary = out/'fu-image.spv'
        readonly_b64 = None
        for qualifier, operation, writes in [
                ('readonly', 'imageLoad(img, ivec2(0)).r', 0),
                ('', '1u; imageStore(img, ivec2(0), uvec4(1))', 1),
                ('', 'imageAtomicAdd(img, ivec2(0), 1u)', 1)]:
            source.write_text(f'#version 450\nlayout(set=3,binding=0,r32ui) {qualifier} uniform uimage2D img;\n'
                              f'layout(location=0) out uint color; void main() {{ color = {operation}; }}\n')
            cmd = ['glslc', '--target-env=vulkan1.1'] if shutil.which('glslc') else ['glslangValidator', '-V', '--target-env', 'vulkan1.1']
            subprocess.run([*cmd, str(source), '-o', str(binary)], check=True)
            encoded = base64.b64encode(binary.read_bytes()).decode()
            if writes == 0:
                readonly_b64 = encoded
            subprocess.run([str(exe), encoded, str(writes)], check=True)
        # 负对照：将 nvk_shader.c 中 nvk_fu_reflect_safe 缺省改回 0，未设属性分支必红
        old_flag = 'nvn_plat_flag("nvk_fu_reflect_safe", 1) == 1'
        new_flag = 'nvn_plat_flag("nvk_fu_reflect_safe", 0) == 1'
        shader_src = original.read_text()
        assert shader_src.count(old_flag) == 1, 'fu_reflect_safe default anchor'
        mut_shader = out/'nvk_shader_fu_reflect_off.c'
        mut_shader.write_text(shader_src.replace(old_flag, new_flag))
        test_src = (ROOT/'android/tests/graphics_image_layout_test.c').read_text()
        inc_line = '#include "../native/gfx_plat/nvk_shader.c"'
        assert test_src.count(inc_line) == 1, 'graphics_image_layout_test include anchor'
        mut_test = out/'graphics_image_layout_fu_reflect_off.c'
        mut_test.write_text(test_src.replace(inc_line, f'#include "{mut_shader}"'))
        mut_exe = out/'graphics-fu-reflection-mut'
        host_link.run(base + ['-I' + str(ROOT/'android/tests'), str(mut_test), *map(str, libs),
                              strip, '-lm', '-o', str(mut_exe)], check=True, timeout=120)
        mut_res = subprocess.run([str(mut_exe), readonly_b64, '0'], capture_output=True, text=True, timeout=30)
        assert mut_res.returncode != 0 and 'FAIL: final module read-only proof' in mut_res.stderr, (mut_res.returncode, mut_res.stdout, mut_res.stderr)
        print('PASS: loaded image read, store, atomic across live and LibPack graphics programs (+ default negative control)')
        return 0

    if sys.argv[1:] == ['--rs-frag']:
        # 内部分辨率：生产 build 给片元单项贴图记 rs_norm（graphics_image_layout_test.c rs_frag，真片元 SPIR-V 用 glslc 编）。
        #   期望（手算，不跑被测实现）：只按归一化坐标采样、比例 50 → 1；同一份着色器比例 100（开关关）→ 0；
        #   取纹素（没有 Ryujinx 倍率辅助函数）比例 50 → 0。负对照：撤掉「记 1」那一句 → 第一例必红
        import base64
        cmd = ['glslc', '--target-env=vulkan1.1'] if shutil.which('glslc') else ['glslangValidator', '-V', '--target-env', 'vulkan1.1']
        encoded = {}
        for name, body in [('sample', 'texture(t, vec2(0.5))'), ('fetch', 'texelFetch(t, ivec2(0), 0)')]:
            frag = out/f'rs-{name}.frag'; spv = out/f'rs-{name}.spv'
            frag.write_text(f'#version 450\nlayout(set=2,binding=0) uniform sampler2D t;\nlayout(location=0) out vec4 color;\nvoid main() {{ color = {body}; }}\n')
            subprocess.run([*cmd, str(frag), '-o', str(spv)], check=True)
            encoded[name] = base64.b64encode(spv.read_bytes()).decode()
        test_src = (ROOT/'android/tests/graphics_image_layout_test.c').read_text()
        inc_line = '#include "../native/gfx_plat/nvk_shader.c"'
        assert test_src.count(inc_line) == 1, 'graphics_image_layout_test include anchor'
        def build_exe(tag, shader):
            src = out/f'graphics_image_layout_{tag}.c'
            src.write_text(test_src.replace(inc_line, f'#include "{shader}"'))
            exe = out/f'graphics-rs-{tag}'
            host_link.run(base + ['-I' + str(ROOT/'android/tests'), str(src), *map(str, libs), strip, '-lm', '-o', str(exe)], check=True, timeout=120)
            return exe
        exe = build_exe('real', original)
        for name, scale, want in [('sample', 50, 1), ('sample', 100, 0), ('fetch', 50, 0)]:
            r = subprocess.run([str(exe), '--rs-frag', encoded[name], str(scale), str(want)], capture_output=True, text=True, timeout=30)
            sys.stdout.write(r.stdout)
            assert r.returncode == 0, (name, scale, want, r.stdout, r.stderr)
        shader_src = original.read_text()
        old = 'e->prog.rs_norm[ni] = 1;'
        assert shader_src.count(old) == 1, 'rs_norm write anchor'
        mut = out/'nvk_shader_rs_unwired.c'
        mut.write_text(shader_src.replace(old, '(void)0;'))
        r = subprocess.run([str(build_exe('unwired', mut)), '--rs-frag', encoded['sample'], '50', '1'], capture_output=True, text=True, timeout=30)
        assert r.returncode != 0 and 'FAIL: rs_norm[0] = 0 (want 1' in r.stderr, (r.returncode, r.stdout, r.stderr)
        print('NEGATIVE CONTROL PASS: rs_norm write removed -> normalized-only fragment texture reads 0')
        return 0

    if sys.argv[1:] in (['--warm-fout'], ['--warm-fout-mutants']):
        shader = ROOT/'android/tests/vk/shaders/libpack_warm_fout.frag'
        binary = out/'warm-fout.spv'
        cmd = ['glslc', '--target-env=vulkan1.1'] if shutil.which('glslc') else ['glslangValidator', '-V', '--target-env', 'vulkan1.1']
        subprocess.run([*cmd, str(shader), '-o', str(binary)], check=True)
        c1 = out/'warm-fout-c1.spv'
        subprocess.run([*cmd, '-DTEST_C1=1', str(shader), '-o', str(c1)], check=True)
        unsupported = out/'warm-fout-unsupported.spv'
        subprocess.run([*cmd, '-DTEST_UNSUPPORTED=1', str(shader), '-o', str(unsupported)], check=True)
        pipe = native/'nvn/nvn_vk_pipe_warm.c'

        def build_warm(exe, shader_src, pipe_src):
            host_link.run(base + ['-DS2A_TEST_WARM_FOUT', str(ROOT/'android/tests/nvk_shader_pool_test.c'),
                                  str(shader_src), *map(str, libs), str(pipe_src),
                                  strip, '-lm', '-o', str(exe)], check=True, timeout=60)

        def warm_run(exe, case, mode, env, **kwargs):
            module = c1 if case == 'c1' else binary
            if case == 'incompatible' and mode == 'load':
                module = unsupported
            return subprocess.run([str(exe), '--warm-fout', str(module), mode, case],
                                  env=env, timeout=30, **kwargs)

        exe = out/'warm-fout'
        build_warm(exe, original, pipe)
        cases = ('mixed', 'signed', 'partial', 'zero', 'points', 'triangles', 'c1',
                 'missing', 'conflict', 'topology-conflict', 'representative', 'incompatible')
        for case in cases:
            with tempfile.TemporaryDirectory(dir=out) as cache:
                env = dict(os.environ, S2A_PW_TEST_DIR=cache)
                for mode in ('save', 'load'):
                    print(f'warm-fout {case} {mode}', flush=True)
                    warm_run(exe, case, mode, env, check=True)
        if sys.argv[1] == '--warm-fout':
            return 0

        # Save with the real producer; only the next process loads the mutated implementation.
        mutants = (
            (pipe, 'if (nvk_warm_topology(d.prim) != draw->topology) goto done;', '',
             'topology-conflict', 'foreign topology cannot prove a write mask'),
            (pipe, 'found = g.by_program && lo && !memcmp(g.by_program[lo - 1]->prog_identity, identity, 32);',
             'found = 1;', 'missing', 'absent recipe cannot prove a zero write mask'),
            (pipe, 'if (found) *writes = mask;', 'if (found) *writes = mask;\n    found = found && mask;',
             'zero', 'recorded zero write mask is proved'),
            (pipe, 'mask |= channels;', 'mask |= 15u << (4 * i);',
             'partial', 'recipe preserves the exact written components'),
            (pipe, '(fi.kind == NVN_FMT_SINT) != !!(draw->sint_slots & bit)) goto done;',
             '(fi.kind == NVN_FMT_SINT) != !!(draw->sint_slots & bit)) continue;',
             'conflict', 'contradictory numeric classes invalidate all matching recipes'),
            (original, '} else libpack_mark_bad(rec->identity,', '    libpack_mark_bad(rec->identity, NULL);\n        } else libpack_mark_bad(rec->identity,',
             'incompatible', 'first draw retries the library after warm rejection'),
            (original, 'return lib_check_outputs(e, writes, types, 0);', 'return lib_check_outputs(e, writes, types, 1);',
             'incompatible', 'warm rejection does not report a foreground output mismatch'),
            (original, 'return lib_check_outputs(e, writes, types, 0);',
             'return lib_check_outputs(e, writes, types, 0) || e->prog.lib_sourced;',
             'incompatible', 'known Uint recipe refuses a float module that cannot be adapted'),
            (original, 'draw = &rec->draw;', 'draw = NULL;',
             'mixed', 'startup module has the expected output classes'),
            (original, 'draw->sint_slots & bit ? "Sint" : "Float"', 'draw->sint_slots & bit ? "Uint" : "Float"',
             'signed', 'publish saved program at startup'),
            (original, 'struct warm_rep_key key = {.draw = e->draw};',
             'struct warm_rep_key key = {.draw = {.topology = e->draw.topology}};',
             'representative', 'same handles with different numeric classes retain separate representatives'),
            (original, 'if (rec->c1_ok & (1u << st)) { views[st].c1', 'if (0) { views[st].c1',
             'c1', 'publish saved program at startup'),
        )
        for source, before, after, case, expected in mutants:
            src = source.read_text()
            if src.count(before) != 1:
                raise AssertionError(f'{case}: mutation anchor changed in {source.name}: {before}')
            with tempfile.TemporaryDirectory(dir=out) as cache:
                folder = Path(cache)
                mutated = folder/source.name
                mutated.write_text(src.replace(before, after))
                mutant_exe = folder/'mutant'
                build_warm(mutant_exe, mutated if source == original else original,
                           mutated if source == pipe else pipe)
                env = dict(os.environ, S2A_PW_TEST_DIR=cache)
                warm_run(exe, case, 'save', env, check=True)
                result = warm_run(mutant_exe, case, 'load', env, capture_output=True, text=True)
                if result.returncode != 1 or f'FAIL: {expected}' not in result.stderr.splitlines():
                    raise AssertionError(f'{case}: expected "{expected}", got rc={result.returncode}\n'
                                         f'{result.stdout}{result.stderr}')
                print('【负对照开始】', flush=True)
                print(f'{case} load rc={result.returncode}, 命中断言：FAIL: {expected}', flush=True)
                print('【负对照结束】', flush=True)
        print(f'PASS: {len(cases)} warm save/load cases and {len(mutants)} targeted mutations')
        return 0

    if sys.argv[1:2] == ['--lp-alpha']:
        flags = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all'] if 'asan' in sys.argv else []
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)/'alpha.frag'
            src.write_text('''#version 450
layout(location=0) out vec4 c;
float coverage(float x) { return clamp(x * 0.5, 0.0, 1.0); }
vec4 shade(vec3 rgb) { return vec4(rgb, coverage(rgb.g)); }
void main() { c = shade(gl_FragCoord.xyz); }
''')
            spv, adapted = Path(tmp)/'raw.spv', Path(tmp)/'adapted.spv'
            cmd = ['glslc', '--target-env=vulkan1.1'] if shutil.which('glslc') else ['glslangValidator', '-V', '--target-env', 'vulkan1.1']
            subprocess.run([*cmd, str(src), '-o', str(spv)], check=True)
            subprocess.run(['spirv-val', '--target-env', 'vulkan1.1', str(spv)], check=True)
            original_fs = subprocess.check_output(['spirv-dis', str(spv)])
            assert original_fs.count(b'OpReturnValue') == 2 and original_fs.count(b'OpFunctionCall') == 2
            vert, vs = Path(tmp)/'alpha.vert', Path(tmp)/'vs.spv'
            vert.write_text('#version 450\nlayout(set=0,binding=0) uniform VS {vec4 p;} vp_c0; '
                            'layout(location=0) in vec4 vin; void main(){gl_Position=vp_c0.p + vin;}')
            subprocess.run([*cmd, str(vert), '-o', str(vs)], check=True)
            early = Path(tmp)/'early.spv'
            src.write_text(src.read_text().replace('layout(location', 'layout(early_fragment_tests) in; layout(location'))
            subprocess.run([*cmd, str(src), '-o', str(early)], check=True)
            subprocess.run(['spirv-val', '--target-env', 'vulkan1.1', str(early)], check=True)
            # 只在此夹具的 alpha 改写器里注入分配失败，覆盖 ID 表、路径栈、输出模块。
            wrapped = Path(tmp)/'alpha_lib.c'
            wrapped.write_text('''#include <stdlib.h>
extern int alpha_oom;
#define calloc(n, s) (alpha_oom && !--alpha_oom ? NULL : calloc((n), (s)))
#define malloc(n) (alpha_oom && !--alpha_oom ? NULL : malloc(n))
#include "libpack_alpha.h"
#undef malloc
#undef calloc
#include "libpack_vk.c"
''')
            args = ('--lp-alpha', str(spv), str(adapted), str(vs), str(early))
            env = {**os.environ, 'TMPDIR': tmp}
            result = run('alpha', original, [*libs, wrapped], args=args, env=env,
                         extra_flags=[*flags, '-DS2A_TEST_LP_ALPHA'])
            rc = result.returncode
            sys.stdout.write(result.stdout)
            sys.stderr.write(result.stderr)
            # 推演线程池只在首次使用时启动。每档独立进程，拒收测试也各从空缓存开始。
            # 单函数出口能走整数附件改写，含 helper 的原模块会更早退出该改写。
            simple = Path(tmp)/'simple.spv'
            src.write_text('#version 450\nlayout(location=0) out vec4 c; void main(){c=vec4(0.5);}')
            subprocess.run([*cmd, str(src), '-o', str(simple)], check=True)
            subprocess.run(['spirv-val', '--target-env', 'vulkan1.1', str(simple)], check=True)
            for case in ('1', '2', '3', 'vin', 'int-rt', 'oom1', 'oom2', 'oom3', 'io'):
                result = subprocess.run([str(out/'alpha'), '--lp-alpha', str(simple), str(Path(tmp)/case),
                                         str(vs), str(early), case], env=env, timeout=30)
                rc |= result.returncode
            if rc:
                return rc
            assert not list(Path(tmp).rglob('*.program')), 'alpha wrote a disk program'
            outputs = list(Path(tmp).glob('adapted.spv.*'))
            assert len(outputs) == 5, 'expected first use, warm rebuild, and three depth/window combinations'
            for module in outputs:
                subprocess.run(['spirv-val', '--target-env', 'vulkan1.1', str(module)], check=True)
                rewritten = subprocess.check_output(['spirv-dis', str(module)])
                assert rewritten.count(b'OpReturnValue') == 2 and rewritten.count(b'OpFunctionCall') == 2
                assert rewritten.count(b'OpKill') == 1 and b'OpFOrdNotEqual' in rewritten
            assert len({module.read_bytes() for module in outputs}) == 1, 'all runtime fragment modules must match'
        return 0

    if sys.argv[1:] == ['--lp-output']:
        shader = ROOT/'android/tests/vk/shaders/libpack_mrt_outputs.frag'
        compiler = shutil.which('glslc')
        rc = 0
        for numeric_class in (0, 1, 2):
            binary = out/f'mrt-{numeric_class}.spv'
            cmd = [compiler, '--target-env=vulkan1.1'] if compiler else ['glslangValidator', '-V', '--target-env', 'vulkan1.1']
            subprocess.run([*cmd, f'-DMRT_CLASS={numeric_class}', str(shader), '-o', str(binary)], check=True)
            result = run('lp-output', original, args=('--lp-output', str(binary), str(numeric_class)))
            sys.stdout.write(result.stdout)
            sys.stderr.write(result.stderr)
            rc |= result.returncode
        return rc

    live_modes = ('--tess-request', '--live-compile-default', '--live-compile-thread', '--peek-live',
                  '--cs-libpack', '--lp-gate', '--lp-numeric', '--lp-ubo-peek')
    if len(sys.argv) == 2 and sys.argv[1] in live_modes:
        result = run(sys.argv[1][2:], original, args=(sys.argv[1],))
        sys.stdout.write(result.stdout)
        sys.stderr.write(result.stderr)
        return result.returncode

    if len(sys.argv) == 5 and sys.argv[1] in ('--emit-tess', '--execute-tess'):
        with tempfile.TemporaryDirectory(prefix='tess-warm-', dir=out) as td:
            manifest = Path(td) / 'manifest'; manifest.mkdir()
            cache = Path(td) / 'cache'; cache.mkdir()
            env = dict(os.environ, S2A_PW_TEST_DIR=str(manifest), S2A_DIRECT_CACHE_DIR=str(cache))
            result = run(sys.argv[1][2:], original, args=sys.argv[1:], env=env)
        sys.stdout.write(result.stdout)
        sys.stderr.write(result.stderr)
        return result.returncode

    if sys.argv[1:] == ['--link-refused-file']:
        for mode, flags in [('player', []), ('debug', ['-DS2A_ANDROID_DEBUG_ENV=1'])]:
            # 编译实际生产翻译单元。夹具也知道开关和文件名，整份测试可执行文件不能用于这个判据。
            obj = out / ('link-refused-' + mode + '.o')
            subprocess.run(base + flags + ['-c', str(original), '-o', str(obj)], check=True, timeout=60)
            code = obj.read_bytes()
            for marker in (b'nvk_link_refused_file', b'libpack-link-refused-v1.tsv'):
                if (marker in code) != (mode == 'debug'):
                    raise AssertionError(f'{mode} shader object has unexpected diagnostic marker {marker!r}')
            result = run('link-refused-' + mode, original, args=('--link-refused-file',), extra_flags=flags)
            sys.stdout.write(result.stdout)
            sys.stderr.write(result.stderr)
            if result.returncode:
                return result.returncode
        return 0

    if sys.argv[1:] == ['--live-compile-mutants']:
        text = original.read_text()
        off_thread_old = '    const int ran = s2a_compile_request_execute(session, generation, json, len, oc);'
        off_thread_new = (
            '    struct mutant_live_arg ma = {session, generation, json, len, oc, -1};\n'
            '    pthread_t mt; pthread_create(&mt, NULL, mutant_live_worker, &ma); pthread_join(mt, NULL);\n'
            '    const int ran = ma.ran;'
        )
        off_thread_helper = (
            'struct mutant_live_arg { uint64_t session, generation; const char *json; size_t len; struct s2a_compile_outcome *oc; int ran; };\n'
            'static void *mutant_live_worker(void *p) {\n'
            '    struct mutant_live_arg *a = (struct mutant_live_arg *)p;\n'
            '    a->ran = s2a_compile_request_execute(a->session, a->generation, a->json, a->len, a->oc);\n'
            '    return NULL;\n'
            '}\n'
        )
        mutants = [
            ('inline', off_thread_old, off_thread_new,
             '--live-compile-thread', 'graphics live compiler did not run on the submitting thread'),
            ('request-bytes-ignored',
             '    const int ran = s2a_compile_request_execute(session, generation, json, len, oc);',
             '    (void)json; (void)len;\n    const int ran = s2a_compile_request_execute(session, generation, "{}", 2, oc);',
             '--live-compile-thread', 'compute first use publishes the real compiled program'),
            ('compile-count-dropped-gfx',
             '        if (in.link_map_diag) link_map_note(bytes, len, ident, s->identity);\n'
             '        atomic_fetch_add_explicit(&g_n_compiled, 1, memory_order_relaxed);',
             '        if (in.link_map_diag) link_map_note(bytes, len, ident, s->identity);',
             '--live-compile-thread', 'two live programs across graphics, compute and their cache hits'),
            ('compile-count-dropped-cs',
             '            bytes = oc.bytes; len = oc.bytes_len; oc.bytes = NULL; s2a_compile_outcome_free(&oc);\n'
             '            atomic_fetch_add_explicit(&g_n_compiled, 1, memory_order_relaxed);',
             '            bytes = oc.bytes; len = oc.bytes_len; oc.bytes = NULL; s2a_compile_outcome_free(&oc);',
             '--live-compile-thread', 'two live programs across graphics, compute and their cache hits'),
        ]
        for name, old, new, mode, expected in mutants:
            assert text.count(old) == 1, (name, 'mutation anchor')
            mutant = out / ('live-mutant-' + name + '.c')
            src = text.replace(old, new)
            if name == 'inline':
                anchor = 'static enum live_status live_compile('
                assert src.count(anchor) == 1
                src = src.replace(anchor, off_thread_helper + anchor)
            mutant.write_text(src)
            result = run('live-mutant-' + name, mutant, args=(mode,))
            assert result.returncode == 1 and expected in result.stderr, (name, f'returncode={result.returncode}（负数 = 被信号杀）', result.stdout, result.stderr)
            print(f'{name}: expected assertion failure: {expected}', flush=True)
        print(f'PASS: {len(mutants)} live compile negative controls')
        return 0

    if sys.argv[1:] == ['--peek-live-mutants']:
        # 首遇并行的负对照（--peek-live 的合同各自必须红在对应那条断言上）
        text = original.read_text()
        mutants = [
            ('one-thread', 'const unsigned want = peek_threads_want();', 'const unsigned want = peek_threads_want() ? 1u : 1u;',
             'three programs compile at the same time on three peek threads'),
            ('no-cap', '        if (cap && mono_ms() - t0 >= cap) {', '        if (0) {',
             'submit thread gives up F after the 300 ms cap'),
            ('lib-only', '    struct entry *e = work_run(s, NVN_LF_CACHE_MISS, NULL, peek_live() ? WR_BG_LIVE : WR_BG_LIB);',
             '    struct entry *e = work_run(s, NVN_LF_CACHE_MISS, NULL, WR_BG_LIB);',
             'peek fetch B published a program from a background live compile'),
            ('ubo-bytes-overread', '    memcpy(id->ubo_bytes, f->ubo_bytes, sizeof f->ubo_bytes);', '    memcpy(id->ubo_bytes, f->ubo_bytes, sizeof id->ubo_bytes);',
             'replay of B hits the published program without compiling'),
            ('bg-reject-published', '        if (status == LIVE_REJECTED && mode != WR_FG) {', '        if (0) {',
             'background reject raises no compile_failed red'),
            ('ubo-peek-no-seed', '    ubo_need_seed(st, stage_key_of(S, (unsigned)st));', '    if (S == &rp_S) ubo_need_seed(st, stage_key_of(S, (unsigned)st));',
             'ubo peek fetch admits the library program with seeded UBO facts', '--lp-ubo-peek'),
        ]
        for name, old, new, expected, *more in mutants:
            assert text.count(old) == 1, (name, 'mutation anchor')
            mutant = out / ('peek-mutant-' + name + '.c')
            mutant.write_text(text.replace(old, new))
            result = run('peek-mutant-' + name, mutant, args=(more[0] if more else '--peek-live',))
            assert result.returncode == 1 and expected in result.stderr, (name, f'returncode={result.returncode}', result.stdout, result.stderr[-2000:])
            print(f'{name}: expected assertion failure: {expected}', flush=True)
        print(f'PASS: {len(mutants)} peek live negative controls')
        return 0

    if sys.argv[1:] == ['--compute-peek-mutants']:
        # 首遇推演·计算的负对照（--compute-peek 各自必须红在对应那条断言上）
        text = original.read_text()
        mutants = [
            ('no-fetch', '    struct entry *e = warm_work_run(rec, 1);\n    if (!e && crq && crq->json) {',
             '    struct entry *e = NULL; (void)warm_work_run;\n    if (0 && crq) {', 'compute peek publishes the prior session'),
            ('wrong-identity', 'have_rq = 1; memcpy(ident, rq.identity, 32);', 'have_rq = 1; memcpy(ident, rq.canonical, 32);', 'compute peek publishes the prior session'),
            ('lib-only', '    if (!e && crq && crq->json) {', '    if (0 && crq) {', 'the peek thread compiles it in the background'),
            ('no-await', '        const int w = await_inflight(rq.identity, &win);', '        const int w = 0; (void)win;', 'replay waits for the in-flight background compile'),
            ('reject-handback', '        else if (status == LIVE_REJECTED && (e = calloc(1, sizeof *e))) {', '        else if (status == LIVE_REJECTED && (atomic_fetch_add_explicit(&g_fu_bg_rejected, 1, memory_order_relaxed), 0)) {',
             'a deterministic background reject is final'),
            ('missing-fact-final', 'LIVE_REJECTED && strstr(oc.summary, "\\"code\\":\\"MISSING_FACT\\""))', 'LIVE_REJECTED && 0)',
             'after a missing-fact background reject the submit thread compiles it itself'),
        ]
        for name, old, new, expected in mutants:
            assert text.count(old) == 1, (name, 'mutation anchor')
            path = out / ('cs-peek-mutant-' + name + '.c')
            path.write_text(text.replace(old, new))
            with tempfile.TemporaryDirectory(prefix='cs-peek-mutant-', dir=out) as td:
                (Path(td) / 'manifest').mkdir(); (Path(td) / 'cache').mkdir()
                env = dict(os.environ, S2A_PW_TEST_DIR=str(Path(td) / 'manifest'), S2A_DIRECT_CACHE_DIR=str(Path(td) / 'cache'))
                env.pop('S2A_COMPUTE_WARM', None)
                result = run('cs-peek-' + name, path, args=('--compute-peek',), env=env)
                assert result.returncode != 0 and expected in result.stderr, (name, f'returncode={result.returncode}（负数 = 被信号杀）', result.stdout, result.stderr)
                print(f'{name}: expected assertion failure: {expected}', flush=True)
        print(f'PASS: {len(mutants)} compute peek negative controls')
        return 0

    if sys.argv[1:] == ['--compute-warm-mutants']:
        text = original.read_text()
        mutants = [
            ('no-record', '    libpack_note_state(&rec, unaligned ? LIBPACK_SSBO_WINDOW : LIBPACK_ALIGNED, p);\n    prog_warm_note(&rec, p);',
             '    libpack_note_state(&rec, unaligned ? LIBPACK_SSBO_WINDOW : LIBPACK_ALIGNED, p);', '--compute-warm', 'compute program must be recorded in warm manifest'),
            ('wrong-stage', 'memcpy(rec.identity, p->identity, 32); rec.stage_mask = 32;',
             'memcpy(rec.identity, p->identity, 32); rec.stage_mask = 1;', '--compute-warm', 'persisted compute manifest retains identity'),
            ('wrong-build', 'struct entry *e = compute ? build_compute(bytes, len, &views[0], rec->identity, rec->keys[0], 0) : build(bytes, len, views, rec->stage_mask, rec->identity, 0);',
             'struct entry *e = build(bytes, len, views, rec->stage_mask, rec->identity, 0);', '--compute-warm', 'compute program warm builds from prior cache'),
            ('flag-ignored', 'if (!nvn_plat_flag("nvk_compute_warm", 1)) return;',
             '(void)nvn_plat_flag("nvk_compute_warm", 1);', '--compute-warm-off', 'compute warm off must not record programs'),
            ('default-off', 'if (!nvn_plat_flag("nvk_compute_warm", 1)) return;',
             'if (!nvn_plat_flag("nvk_compute_warm", 0)) return;', '--compute-warm', 'compute program must be recorded in warm manifest'),
        ]
        for name, old, new, mode, expected in mutants:
            assert text.count(old) == 1, (name, 'mutation anchor')
            path = out / ('cs-warm-mutant-' + name + '.c')
            path.write_text(text.replace(old, new))
            with tempfile.TemporaryDirectory(prefix='cs-warm-mutant-', dir=out) as td:
                manifest = Path(td) / 'manifest'; manifest.mkdir()
                cache = Path(td) / 'cache'; cache.mkdir()
                env = dict(os.environ, S2A_COMPUTE_WARM='1', S2A_PW_TEST_DIR=str(manifest), S2A_DIRECT_CACHE_DIR=str(cache))
                if name == 'default-off':
                    env.pop('S2A_COMPUTE_WARM')
                if mode == '--compute-warm-off':
                    baseline = run('cs-warm-prepare', original, args=('--compute-warm',), env=env)
                    assert baseline.returncode == 0, (name, baseline.stdout, baseline.stderr)
                    env['S2A_COMPUTE_WARM'] = '0'
                result = run('cs-warm-' + name, path, args=(mode,), env=env)
                assert result.returncode != 0 and expected in result.stderr, (name, f'returncode={result.returncode}（负数 = 被信号杀）', result.stdout, result.stderr)
                print(f'{name}: expected assertion failure: {expected}', flush=True)
        print(f'PASS: {len(mutants)} compute warm negative controls')
        return 0

    if sys.argv[1:] == ['--diag-mutants']:
        code = original.read_text()
        old = 'const uint64_t trace = diag_begin(identity, stages, !bg);'
        assert code.count(old) == 1
        path = out / 'trace-mutant.c'
        path.write_text(code.replace(old, 'const uint64_t trace = 0; (void)identity; (void)stages; (void)diag_begin;'))
        result = run('trace-mutant', path, args=('--diag-compile',))
        assert result.returncode == 1 and 'error:' not in result.stderr, (result.stdout, result.stderr)
        for stage in ('graphics', 'compute'):
            assert f'{stage} live compile emits paired event' in result.stderr, result.stderr
            print(f'PASS: {stage} event removal produces expected behavior failure')
        # 配对接口表诊断（nvk_link_map_diag）：不请求 / 不打印 / 请求不设上限，各撤一处，主用例对应断言必红
        for name, old, new, expected in (
            ('link-map-no-request', 'in.link_map_diag = mode == WR_FG && in.requires_linked_varying_interface && link_map_diag_want();',
             'in.link_map_diag = 0 && mode == WR_FG && link_map_diag_want();', 'link map diag on: paired request asks for the map'),
            ('link-map-no-print', 'if (in.link_map_diag) link_map_note(', 'if (0 && in.link_map_diag) link_map_note(',
             'link map diag on: one line with program key and both sides'),
            ('link-map-level-ignored', 'if (level >= 2 && !link_map_interesting(vs, fs, level)) return;',
             'if (0 && level >= 2 && !link_map_interesting(vs, fs, level)) return;', 'link map diag level 3 skips matching pairs'),
            ('link-map-no-limit', 'memory_order_relaxed) < LINK_MAP_DIAG_MAX;', 'memory_order_relaxed) < 1000;',
             'link map diag stops after 40 pairs and stops asking'),
        ):
            assert code.count(old) == 1, name
            path = out / ('trace-mutant-' + name + '.c')
            path.write_text(code.replace(old, new))
            result = run('trace-mutant-' + name, path)
            assert result.returncode and expected in result.stderr and 'error:' not in result.stderr, (result.stdout, result.stderr)
            print(f'PASS: {name} produces expected behavior failure')
        return 0

    if sys.argv[1:] == ['--lib-fact-mutants']:
        # 负对照：撤掉库程序的事实复用登记，只差未读槽事实的第二个身份不再复用，--lib-fact 必红；
        #   掩码不收组合表槽（漏掉反射出的贴图绑定）→ 读了该槽的库件被不同格式的身份复用，--lib-fact-read 必红
        code = original.read_text()
        print('【负对照开始】库程序事实复用', flush=True)
        reg = 'if (fact_lib_on()) le->fact_ok = (uint8_t)fact_cache_mask_lib(&le->prog, le->fact_mask);'
        assert code.count(reg) == 1, ('lib-fact-not-registered', 'mutation anchor')
        path = out / 'lib-fact-mutant-not-registered.c'
        path.write_text(code.replace(reg, reg.replace('if (fact_lib_on())', 'if (0 && fact_lib_on())')))
        result = run('lib-fact-not-registered', path, args=('--lib-fact',))
        expected = 'reuses the registered library program'
        assert result.returncode != 0 and expected in result.stderr, ('lib-fact-not-registered', result.stdout[-2000:], result.stderr[-2000:])
        print(f'lib-fact-not-registered: expected assertion failure: {expected}', flush=True)
        print('【负对照结束】库程序事实复用', flush=True)
        return 0

    if sys.argv[1:] == ['--tally-line-mutants']:
        # 负对照：「程序累计」行缓冲退回 640 字节（真机被截的那个大小），末段「库件准备复用」读不到，--lp-prepared 必红
        code = original.read_text()
        old, new = 'enum { NVK_TALLY_LINE = 1024 };', 'enum { NVK_TALLY_LINE = 640 };'
        assert code.count(old) == 1, ('mutation anchor', old)
        path = out / 'tally-line-mutant-640.c'
        path.write_text(code.replace(old, new))
        print('【负对照开始】程序累计行缓冲 640 字节', flush=True)
        result = run('tally-line-640', path, args=('--lp-prepared',))
        expected = 'tally line keeps its last field, prepared reuse'
        assert result.returncode != 0 and expected in result.stderr, (f'returncode={result.returncode}', result.stdout[-2000:], result.stderr[-2000:])
        print(f'640: expected assertion failure: {expected}', flush=True)
        print('【负对照结束】程序累计行缓冲', flush=True)
        return 0

    if sys.argv[1:] == ['--spv-override-mutants']:
        # 负对照：着色器替换的接线各撤一处，--spv-override 必红
        code = original.read_text()
        print('【负对照开始】着色器替换接线各撤一处', flush=True)
        for name, old, new, expected in (
            ('not-called', '        if (views[st].key) spv_override(views[st].key, st, &src);\n', '        (void)spv_override;\n',
             'flag on, override present: fragment stage'),
            ('flag-ignored', 'if (!v) return;\n    const char *dir = nvn_plat_dir(NVN_PLAT_DIR_CACHE);', 'const char *dir = nvn_plat_dir(NVN_PLAT_DIR_CACHE);',
             'flag off, override present: fragment stage'),
            ('no-magic-check', '&& b[0] == 0x07230203u', '',
             'file is not SPIR-V: fragment stage'),
        ):
            mutant = code
            if name == 'no-magic-check':
                header = original.parent / 'nvk_spv_override.h'
                htext = header.read_text()
                assert htext.count(old) == 1, (name, 'mutation anchor', old)
                mdir = out / 'spv-override-mutant-hdr'
                mdir.mkdir(exist_ok=True)
                (mdir / 'nvk_spv_override.h').write_text(htext.replace(old, new))
                path = out / ('spv-override-mutant-' + name + '.c')
                path.write_text(code.replace('#include "nvk_spv_override.h"', '#include "' + str(mdir / 'nvk_spv_override.h') + '"'))
            else:
                assert mutant.count(old) == 1, (name, 'mutation anchor', old)
                path = out / ('spv-override-mutant-' + name + '.c')
                path.write_text(mutant.replace(old, new))
            result = run('spv-override-' + name, path, args=('--spv-override-off' if name == 'flag-ignored' else '--spv-override',))
            assert result.returncode != 0 and expected in result.stderr, (name, f'returncode={result.returncode}', result.stdout, result.stderr)
            print(f'{name}: expected assertion failure: {expected}', flush=True)
        print('【负对照结束】着色器替换 3 处', flush=True)
        return 0

    if sys.argv[1:] == ['--gs-libpack-mutants']:
        # 负对照：图形（三段 / 只有顶点）程序查出包预编库的接线各撤一处，--gs-libpack 必红
        code = original.read_text()
        for name, old, new, expected in (
            ('mask-0x3', 'lrc = s2a_libpack_program_v1(lp, keys, stages, &g,', 'lrc = s2a_libpack_program_v1(lp, keys, 0x3, &g,',
             'hit from the library, compiler not called'),
            ('no-topology', '.topology = draw ? nvk_topology_name(draw->topology) : NULL,', '.topology = NULL,',
             'hit from the library, compiler not called'),
            # 取库入口的闸（nvk_shader.c libpack_fetch）：放 0x1 / 0x3 / 0x7。去掉 0x7u：三段（含几何）程序被挡在库外，必须红；
            #   去掉 0x1u：只有顶点的深度程序被挡在库外，必须红在 VS-only 那一例
            ('vs-fs-only', '(!ckey && stages != 0x1u && stages != 0x3u && stages != 0x7u)', '(!ckey && stages != 0x1u && stages != 0x3u)',
             'hit from the library, compiler not called'),
            ('no-vs-only', '(!ckey && stages != 0x1u && stages != 0x3u && stages != 0x7u)', '(!ckey && stages != 0x3u && stages != 0x7u)',
             'libpack VS-only: hit from the library, compiler not called'),
            # 库件结果备忘（11-26）：关掉备忘 = 同一组阶段键每次重读库件、重合成，必须红在「没重读库」那条
            # 变换反馈开着还取出包预编库：库里程序不声明 Xfb（真机崩），必须红在「bypasses the library」那条。
            #   两道闸（取库处 !s->tf_on、状态闸 tf_on → 其他状态）各自都挡得住，单撤一道不红，所以两道一起撤；
            #   取库要用的本笔绘制信息（draw）也只在 !s->tf_on 时算，一并撤——否则变异体拿未初始化的 draw 去取库，
            #   红不红看栈上垃圾（12-17 #3290 把 draw.attr_types 送进库件准入后，垃圾类型被拒收，变异体漏网）
            ('tf-uses-lib', (('if (!bytes && !s->tf_on && libpack_fetch(', 'if (!bytes && libpack_fetch('),
                             ('    if (!bytes && !s->tf_on) {\n        draw = libpack_draw(&s->f);', '    if (!bytes) {\n        draw = libpack_draw(&s->f);'),
                             ('if (tf_on || (gate & ~', 'if ((void)tf_on, (gate & ~')), None,
             'transform feedback on bypasses the library'),
            ('memo-off', 'const int memo_ok = stages != 0x7u;', 'const int memo_ok = 0;',
             'libpack memo: the same stage keys are served from the memo'),
            # 备忘命中不计数：读数里看不出备忘在不在起作用
            ('memo-not-counted', 'atomic_fetch_add_explicit(&g_n_lp_memo_hit, 1, memory_order_relaxed);', '(void)0;',
             'libpack memo: tally counts exactly one more memo hit'),
        ):
            mutant = code
            for o, n in (old if isinstance(old, tuple) else ((old, new),)):
                assert mutant.count(o) == 1, (name, 'mutation anchor', o)
                mutant = mutant.replace(o, n)
            path = out / ('gs-libpack-mutant-' + name + '.c')
            path.write_text(mutant)
            result = run('gs-libpack-' + name, path, args=('--gs-libpack',))
            assert result.returncode != 0 and expected in result.stderr, (name, f'returncode={result.returncode}（负数 = 被信号杀）', result.stdout, result.stderr)
            print(f'{name}: expected assertion failure: {expected}', flush=True)
        guard = 'if (!e->prog.lib_sourced || e->numeric_checked) return 1;'
        assert code.count(guard) == 1
        path = out / 'gs-libpack-mutant-sampled-numeric.c'
        path.write_text(code.replace(guard, 'if (e->prog.lib_sourced || e->numeric_checked) return 1;'))
        result = run('gs-libpack-sampled-numeric', path, args=('--lp-numeric',))
        failures = [line for line in result.stderr.splitlines() if line.startswith('FAIL:')]
        expected = {f'FAIL: {path_kind} sampled numeric admission format {fmt}'
                    for path_kind in ('cold', 'warm') for fmt in (39, 40)}
        assert result.returncode == 1 and len(failures) == 4 and {
            line.split(',')[0] for line in failures} == expected, (f'returncode={result.returncode}（负数 = 被信号杀）', result.stdout, result.stderr)
        print('PASS: 7 libpack graphics negative controls, including cold and warm integer admission')
        return 0

    if sys.argv[1:] == ['--lp-gate-mutants']:
        # 负对照：出包预编库状态闸（libpack_gate_mask）与读数各撤一处，--lp-gate 必红。
        #   五条闸各撤一位：透明测试丢失支撑缓冲，其余错误放行；
        #   直方图的两处累加、闸位集合落到快照上、并列时取位集合小的在前，各撤 / 改一处：读数那一行红。
        code = original.read_text()
        gate_lines = (
            ('depth', '    if (g->depth_mode && !depth_clip_cap()) m |= LPG_DEPTH;\n', "gate case 'depth mode' #0: library not used"),
            ('alpha', '    if (g->alpha_test_compare && strcmp(g->alpha_test_compare, "Always")) m |= LPG_ALPHA;\n', "gate case 'alpha test' #0: alpha support is bound"),
            ('a2c', '    if (g->alpha_to_coverage_enable) m |= LPG_A2C;\n', "gate case 'alpha to coverage' #0: library not used"),
            ('dual', '    if (g->dual_source_blend) m |= LPG_DUAL;\n', "gate case 'dual source blend' #0: library not used"),
            ('unaligned', '    if (g->has_unaligned_ssbo && g->unaligned_ssbo) m |= LPG_UNALIGNED;', "gate case 'unaligned storage, slot the program uses (fs)' #0: library not used"),
        )
        cases = [(f'gate-{n}-dropped', old, ('    (void)0;' if n == 'unaligned' else ''), exp) for n, old, exp in gate_lines]
        cases += [
            ('snap-not-counted', '        atomic_fetch_add_explicit(&g_lp_gate_snap[s->lp_gate], 1, memory_order_relaxed);\n', '', 'gate readout line'),
            ('live-not-counted', '        atomic_fetch_add_explicit(&g_lp_gate_live[s->lp_gate], 1, memory_order_relaxed);\n', '', 'gate readout line'),
            ('gate-not-on-snapshot', '    s->lp_gate = libpack_gate_mask(&s->f.gfx);',
             '    s->lp_gate = 0;', "library not used"),
            ('ties-pick-larger-mask', 'for (unsigned m = 1; m < (1u << LPG_N); m++) if (v[m] > v[best]) best = m;',
             'for (unsigned m = 1; m < (1u << LPG_N); m++) if (v[m] >= v[best] && v[m]) best = m;', 'gate readout line'),
            # 「放开闸会怎样」的只读探测：缺省关、两样记录都要在、没有的不算有、探过的份数要记，各撤一处，探测读数那一行红。
            ('probe-flag-ignored', ' || !nvn_plat_flag("nvk_gate_probe", 0)', '', 'gate probe line'),
            ('probe-json-only', 'for (unsigned k = 0; k < 2 && has; k++) {', 'for (unsigned k = 0; k < 1 && has; k++) {', 'gate probe line'),
            ('probe-miss-counted-as-has', 'sizeof w) != 0) has = 0;', 'sizeof w) != 0) (void)0;', 'gate probe line'),
            ('probe-count-dropped', '    atomic_fetch_add_explicit(&g_lp_probe_n[s->lp_gate], 1, memory_order_relaxed);\n', '', 'gate probe line'),
            # 存储缓冲「非对齐」只看程序真用到的槽（gfx_ssbo_align）：用到的槽集合、逐阶段、逐槽、说不准退回旧口径、开关、快路摘要、读数，各改坏一处，--lp-gate 必红。
            #   「没用到」也放行 / 用到了也放行 / 说不准当没用到 / 阶段并在一起 / 槽并在一起 / 槽号错位 / 取错阶段 / 开关不管用 / 缺省改回开：库件被错放或错挡，对应用例红；
            #   快路摘要不带这一位：槽翻成非对齐后还拿到按对齐翻的库件（「快路」用例红）；三个读数各少记一类、或每笔绘制都记：读数那一行红。
            ('ssbo-any-known-stage-blocks',
             '            else if (used & um[st]) used_unaligned = 1;', '            else used_unaligned = 1;',
             "gate case 'unaligned storage, slot the program does not use': hit from the library"),
            ('ssbo-used-slot-never-blocks',
             '            else if (used & um[st]) used_unaligned = 1;', '            else if (0) used_unaligned = 1;',
             "gate case 'unaligned storage, slot the program uses (fs)' #0: library not used"),
            ('ssbo-unknown-as-unused',   # 库里没有的程序读不出用到哪几个槽：现编也必须按非对齐编（编出来的代码要对得上真实绑定）
             'if (r != SBU_KNOWN) { unknown = 1; by_addr = r == SBU_PSB; }', 'if (r != SBU_KNOWN) { by_addr = r == SBU_PSB; }',
             "gate case 'unaligned storage, program not in library' #0: live compile request carries hasUnalignedStorageBuffer=true"),
            ('ssbo-fill-facts-unrefined',   # 程序身份（fill_facts）不跟新口径、快路摘要跟：身份说非对齐，库件放不出来
             '    if (un && nst <= RP_PROG_INLINE_STAGES && ssbo_used_slots_on()) {', '    if (un && !count && nst <= RP_PROG_INLINE_STAGES && ssbo_used_slots_on()) {',
             "gate case 'unaligned storage, slot the program does not use': hit from the library"),
            ('ssbo-stages-merged',
             '            else if (used & um[st]) used_unaligned = 1;', '            else if (used & (um[0] | um[1] | um[2])) used_unaligned = 1;',
             "gate case 'unaligned storage, crossed between stages': hit from the library"),   # 「各段各算各的」要靠两段交叉的那一行才抓得到：只有一段有非对齐绑定时，另一段本来就不读库
            ('ssbo-slots-merged',
             '            else if (used & um[st]) used_unaligned = 1;', '            else if (used && um[st]) used_unaligned = 1;',
             "gate case 'unaligned storage, another slot of the same stage': hit from the library"),
            ('ssbo-slot-bit-shifted',
             '{ un = 1; um[st] |= 1u << i; }', '{ un = 1; um[st] |= 1u << ((i + 1) & 15); }',
             "gate case 'unaligned storage, slot the program uses (fs)' #0: library not used"),
            ('ssbo-wrong-stage-read',
             'sbu_stage_slots(stage_key_of(S, (unsigned)st), (unsigned)st, q->prim, &used)', 'sbu_stage_slots(stage_key_of(S, (unsigned)st), 0u, q->prim, &used)',
             "gate case 'unaligned storage, slot the program does not use': hit from the library"),   # 片元段（有非对齐绑定才会被问）当成顶点段去读：stage 对不上 → 说不准 → 被挡下
            ('ssbo-switch-ignored',
             '    if (un && nst <= RP_PROG_INLINE_STAGES && ssbo_used_slots_on()) {', '    if (un && nst <= RP_PROG_INLINE_STAGES && (ssbo_used_slots_on() || 1)) {',
             "gate case 'unaligned storage, switch off' #0: library not used"),
            ('ssbo-default-off',
             'nvn_plat_flag("nvk_lp_used_slots", 1) != 0', 'nvn_plat_flag("nvk_lp_used_slots", 0) != 0',
             "gate case 'unaligned storage, property not set (production default)': hit from the library"),
            ('window-memo-shared',
             '    memcpy(k + 52, &state, 4);', '    (void)state; memset(k + 52, 0, 4);',
             'quick path: used slot turning unaligned'),
            ('ssbo-quick-path-blind',
             'MIX(any); MIX(un | (unused << 1)); MIX(pc->storage_buffer_offset_alignment);',
             'MIX(any); MIX(unused << 1); MIX(pc->storage_buffer_offset_alignment);',
             'quick path: used slot turning unaligned'),
            ('ssbo-cleared-not-counted',
             '            else atomic_fetch_add_explicit(&g_sbu_cleared, 1, memory_order_relaxed);', '            else (void)0;',
             'ssbo readout line'),
            ('ssbo-used-not-counted',
             '            if (used_unaligned) atomic_fetch_add_explicit(&g_sbu_used, 1, memory_order_relaxed);', '            if (used_unaligned) (void)0;',
             'ssbo readout line'),
            ('ssbo-unknown-not-counted',
             '                atomic_fetch_add_explicit(&g_sbu_unknown, 1, memory_order_relaxed);\n', '',
             'ssbo readout line'),
            ('ssbo-counted-on-every-call',
             '        if (count) {\n            atomic_fetch_add_explicit(&g_sbu_calls,', '        if (count || 1) {\n            atomic_fetch_add_explicit(&g_sbu_calls,',
             'ssbo readout line'),
            # 只读真有非对齐绑定的阶段、按阶段键缓存、按地址访问内存的能力单列、判定本身的开销有读数：各撤一处，--lp-gate 必红。
            #   没有非对齐绑定的阶段也去读（顶点键库里没有 → 读不出 → 退回旧口径）：「顶点段绑定全对齐」那一行红；
            #   缓存永远不命中：每次判定都重读库，「按阶段键缓存」那几条红；读库次数 / 命中次数 / 读库耗时没记：读数行红
            ('ssbo-unaligned-free-stage-read',
             '            if (!um[st]) continue;   // 这个阶段没有非对齐的绑定：它用哪些槽都不受影响，不必读库\n', '',
             "gate case 'unaligned storage, stage without unaligned binding is not in library' #0: live compile request carries hasUnalignedStorageBuffer=false"),
            ('ssbo-psb-not-counted',
             '                if (by_addr) atomic_fetch_add_explicit(&g_sbu_psb, 1, memory_order_relaxed);\n', '                (void)by_addr;\n',
             'ssbo readout line'),
            ('ssbo-cache-never-hits',
             '    if (e && e->state) {\n        atomic_store_explicit(&g_sbu_hits,', '    if (0 && e && e->state) {\n        atomic_store_explicit(&g_sbu_hits,',
             'stage-key cache: two stage keys read the library once each'),
            ('ssbo-reads-not-counted',
             '        atomic_fetch_add_explicit(&g_sbu_reads, 1, memory_order_relaxed);\n', '',
             'ssbo readout line'),
            ('ssbo-hits-not-counted',
             '        atomic_store_explicit(&g_sbu_hits, atomic_load_explicit(&g_sbu_hits, memory_order_relaxed) + 1, memory_order_relaxed);   // 单写者：不用带锁的加法\n', '',
             'ssbo readout line: cache hits cover every new program'),
            ('ssbo-read-time-not-counted',
             '        atomic_fetch_add_explicit(&g_sbu_read_ns, dt, memory_order_relaxed);\n', '',
             'ssbo readout line: library read time is recorded'),
        ]
        for name, old, new, expected in cases:
            assert code.count(old) == 1, (name, 'mutation anchor')
            path = out / ('lp-gate-mutant-' + name + '.c')
            path.write_text(code.replace(old, new))
            result = run('lp-gate-' + name, path, args=('--lp-gate',))
            assert result.returncode != 0 and expected in result.stderr, (name, f'returncode={result.returncode}（负数 = 被信号杀）', result.stdout, result.stderr)
            print(f'{name}: expected assertion failure: {expected}', flush=True)
        print(f'PASS: {len(cases)} libpack state gate negative controls')
        return 0

    if sys.argv[1:] == ['--cs-libpack-mutants']:
        # 负对照：计算出库的非对齐闸撤掉（state_ok 对 ckey 不生效），--cs-libpack 必红
        code = original.read_text()
        for name, old, new, expected in (
            ('unaligned-gate', 'if (!root || !state_ok || (!ckey && stages != 0x1u && stages != 0x3u && stages != 0x7u) || nvn_plat_flag("no_libpack", 0)) {',
             'if (!root || (!ckey && ((stages != 0x1u && stages != 0x3u && stages != 0x7u) || !state_ok)) || nvn_plat_flag("no_libpack", 0)) {',
             'unaligned CS storage refuses the library'),
            # 诊断（对齐闸拒查日志 / 没走库原因备忘）：各撤一处，--cs-libpack 必红在对应断言
            ('no-summary-line', 'else if (!((n + 1) & 63)) {', 'else if (0) {', '141 refusals log two summary lines'),
            ('no-unaligned-note', '            cs_note_set(ckey, cs_note_of_lib(S2A_LIBPACK_REJECT, S2A_LIBPACK_WHY_UNALIGNED));\n', '', 'unaligned refuse is remembered'),
            # 原因按码分类（libpack_vk.h enum s2a_libpack_why）：映射表里各撤一处 / 命中不清备忘 / 记坏路径各撤一处，--cs-libpack 必红在对应断言
            ('shared-code-unmapped', '    case S2A_LIBPACK_WHY_SHARED_LIMIT: return CSN_SHARED;\n', '', 'shared-memory gate refusal is remembered'),
            ('reflect-code-unmapped', '    case S2A_LIBPACK_WHY_REFLECT: return CSN_REFLECT;\n', '', 'SPIR-V capability refusal is remembered as a reflection refusal'),
            ('hit-keeps-note', '    if (lrc == S2A_LIBPACK_HIT) return CSN_NONE;\n', '    if (lrc == S2A_LIBPACK_HIT) return CSN_UNALIGNED;\n', 'a library hit clears the remembered reason'),
            ('mark-bad-no-note', '    if (ckey) cs_note_set(ckey, CSN_BUILD);', '    (void)ckey;', 'a marked-bad library program is remembered as a build failure'),
            ('bad-hit-no-note', '    if (bad && ckey) cs_note_set(ckey, (uintptr_t)bad == LPBAD_BUILD ? CSN_BUILD : CSN_REJECT);\n', '', 'a bad-table hit is reported as a build failure'),
            ('bad-reason-dropped', '(void *)(uintptr_t)LPBAD_BUILD);', '(void *)(uintptr_t)99);', 'a bad-table hit is reported as a build failure'),
        ):
            assert code.count(old) == 1, (name, 'mutation anchor')
            path = out / ('cs-libpack-mutant-' + name + '.c')
            path.write_text(code.replace(old, new))
            result = run('cs-libpack-' + name, path, args=('--cs-libpack',))
            assert result.returncode != 0 and expected in result.stderr, (name, f'returncode={result.returncode}（负数 = 被信号杀）', result.stdout, result.stderr)
            print(f'{name}: expected assertion failure: {expected}', flush=True)
        # 正控：把 why 文本清空（模拟改了报错文案 / 文案消失）备忘仍归对类——分类读的是码，不是文本
        text_gone = code.replace('pc->translator_closure, pf.max_shared, &g, bytes, len, lw, sizeof lw, &lwhy);',
                                 'pc->translator_closure, pf.max_shared, &g, bytes, len, lw, sizeof lw, &lwhy); lw[0] = 0;')
        assert text_gone != code, 'text-independence anchor'
        path = out / 'cs-libpack-text-gone.c'
        path.write_text(text_gone)
        result = run('cs-libpack-text-gone', path, args=('--cs-libpack',))
        assert result.returncode == 0 and ' 0 failures' in result.stdout, ('text-independence control', f'returncode={result.returncode}（负数 = 被信号杀）', result.stdout, result.stderr)
        print('text-gone: PASS with the why text blanked (classification is by code)', flush=True)
        print('PASS: 9 libpack CS negative controls + 1 text-independence control')
        return 0

    if sys.argv[1:] == ['--graphics-image-mutants']:
        # 负对照（#999 / #698 图形半边）：图形阶段存储图像与存储缓冲 UBO 来源的接线各改坏一处，graphics_image_layout_test 必红。
        #   解析的几处改的是 nvn_vk_program_result.c（拷贝顶替原文件进链接）；声明那处改的是 nvk_shader.c（测试里的 #include 指到拷贝）
        test_c = ROOT/'android/tests/graphics_image_layout_test.c'
        parse_text = (native/'nvn/nvn_vk_program_result.c').read_text(encoding='utf-8')
        shader_text = original.read_text(encoding='utf-8')
        gate = ('if (dst->kind == 3 && dst->count == 1 && dst->slot >= 72 && dst->slot < 88 && !(dst->slot & 1))\n'
                '            dst->tex_slot = (int16_t)((dst->slot - 72) / 2);')
        decl = 'if (le->src_kind == NVN_RB_IMG) sampled_decl('
        cases = [
            ('parse-slot-unset', 'parse', gate, 'if (0)\n            dst->tex_slot = (int16_t)((dst->slot - 72) / 2);', 'maps to image slot 0'),
            ('parse-slot-formula', 'parse', gate, gate.replace('(dst->slot - 72) / 2', '(dst->slot - 70) / 2'), 'maps to image slot 0'),
            ('parse-odd-word', 'parse', gate, gate.replace(' && !(dst->slot & 1)', ''), 'odd word 73: tex_slot stays -1'),
            ('parse-table-widened', 'parse', gate, gate.replace('dst->slot < 88', 'dst->slot < 90'), 'word 88 above the image table: tex_slot stays -1'),
            ('parse-array-accepted', 'parse', gate, gate.replace(' && dst->count == 1', ''), 'image array at word 72: tex_slot stays -1'),
            ('build-decl-tbuf-only', 'shader', decl, 'if (le->cls == NVN_GPU_RES_IMAGE_TBUF) sampled_decl(', 'image 0: cls 5 reg 0 target 0 class 0 format 0'),
            ('build-over16-unchecked', 'shader', 'if (binding_over_16bit(b, views[st].key ? views[st].key : identity, b->stage)) { e->failed = 1; break; }', '',
             'binding 65536 is refused by the named over-16-bit check'),
            # #698 图形半边：存储缓冲的 UBO 来源撤掉 / 错映射，graphics_image_layout_test 的 UBOA / UBOP 用例必红
            ('build-uboa-slot-unmapped', 'shader', '        e->src_kind = NVN_RB_UBOA;', '        e->src_kind = NVN_RB_SBUFP;',
             'UBO slot/offset storage maps to NVN_RB_UBOA'),
            ('build-ubop-slot-unmapped', 'shader', '        e->src_kind = NVN_RB_UBOP;', '        e->src_kind = NVN_RB_SBUFP;',
             'uboPtr storage maps to NVN_RB_UBOP'),
            # NVN2 推常量槽：c[24 + k] 的映射撤掉 / 槽号错一位，push slot 用例必红
            ('build-push-unmapped', 'shader', '{ e->src_kind = NVN_RB_PUSH; e->src_reg = (uint16_t)(b->slot - NVN2_PUSH_BANK); }', 'return 0;',
             'push slot 24 maps to NVN_RB_PUSH reg 0'),
            ('build-push-storage-unmapped', 'shader', '        e->src_kind = NVN_RB_SBUFQ;\n', '        e->src_kind = NVN_RB_UBOA;\n',
             'push slot 1 + 16 storage maps to NVN_RB_SBUFQ reg 1 off 16'),
            ('parse-push-storage-unchecked', 'parse', '(has_cb_slot && cb_slot != 24 + push_slot) || ', '',
             'push storage source 0 is refused at parse'),
            ('build-push-reg-off', 'shader', 'e->src_reg = (uint16_t)(b->slot - NVN2_PUSH_BANK); }', 'e->src_reg = (uint16_t)(b->slot - NVN2_PUSH_BANK + 1); }',
             'push slot 24 maps to NVN_RB_PUSH reg 0'),
        ]
        for name, which, old, new, expected in cases:
            text = parse_text if which == 'parse' else shader_text
            assert text.count(old) == 1, (name, 'mutation anchor')
            mutated = out/('gfx-image-mutant-' + name + '.c')
            mutated.write_text(text.replace(old, new), encoding='utf-8')
            exe = out/('gfx-image-' + name)
            if which == 'parse':
                files = [test_c, mutated, *libs]
            else:
                fixture = out/('gfx-image-mutant-' + name + '-test.c')
                fixture.write_text(test_c.read_text(encoding='utf-8').replace('#include "../native/gfx_plat/nvk_shader.c"', '#include "' + str(mutated) + '"')
                                   .replace('#include "tbuf_spirv_fixtures.h"', '#include "' + str(ROOT/'android/tests/tbuf_spirv_fixtures.h') + '"'), encoding='utf-8')
                files = [fixture, *libs]
            host_link.run(base + [str(p) for p in files] + [strip, '-lm', '-o', str(exe)], check=True, timeout=120)
            result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
            assert result.returncode != 0 and expected in result.stderr, (name, f'returncode={result.returncode}（负数 = 被信号杀）', result.stdout, result.stderr)
            print(f'{name}: expected assertion failure: {expected}', flush=True)
        print(f'PASS: {len(cases)} graphics image negative controls')
        return 0

    if sys.argv[1:] == ['--ubo-len-mutants']:
        # 负对照：句柄数组长度只给学过的槽（nvk_shader.c ubo_len_mask）。改回「所有槽都给」/ 不学 / 快路摘要不按学过的槽，各自必红
        code = original.read_text()
        variants = (
            ('all-slots', '    if (!g_ubo_need_n) return 0;\n    const struct ubo_need *e = ubo_need_at(st, stage_key_of(S, (unsigned)st), 0);\n    return e ? e->len_mask : 0;\n',
             '    (void)st; return 0xffff;\n', 'a shader that never asked for a buffer length gets no length in its request'),
            ('no-learn', '    if (len_query) {', '    if (0 && len_query) {', 'missing cs c6 length is learned and compiled in the same dispatch'),
            ('cs-sig-every-slot', '        if (lm >> i & 1u) MIX(ubo_len_bytes(S, 5, i));', '        (void)lm; MIX(ubo_len_bytes(S, 5, i));',
             "an unlearned slot's binding size changes nothing"),
            ('gfx-sig-every-slot', '            if (lm >> i & 1u) MIX(ubo_len_bytes(S, st, i));', '            (void)lm; MIX(ubo_len_bytes(S, st, i));',
             'unlearned vs c3 size change reuses the program'),
        )
        print('【负对照开始】', flush=True)
        for name, before, after, expected in variants:
            assert code.count(before) == 1, (name, 'mutation anchor')
            path = out / ('ubo-len-mutant-' + name + '.c')
            path.write_text(code.replace(before, after))
            result = run('ubo-len-' + name, path)
            assert result.returncode != 0 and 'FAIL: ' + expected in result.stderr, (name, f'returncode={result.returncode}', result.stdout[-2000:], result.stderr[-4000:])
            print(f'{name}: expected assertion failure: {expected}', flush=True)
        print('【负对照结束】', flush=True)
        print(f'PASS: {len(variants)} buffer-length learning negative controls')
        return 0

    if sys.argv[1:] == ['--cs-ubo-sampler-mutants']:
        # 负对照（#1594 片 10）：计算程序装载时把游戏 UBO 形态的类型 3 句柄放进程序的 usrc 表（build_compute 的 usrc_put），撤掉 / 改成对所有项都放，默认流程里的用例必红
        code = original.read_text()
        guard = '        if ((le->src_kind == NVN_RB_TEXU || le->src_kind == NVN_RB_TBUFU) && !usrc_put(&e->prog, b, le)) { red1("too_many_uniform_handles", "cs"); e->failed = 1; break; }\n'
        for name, new, expected in (
            ('no-usrc-put', '', 'compute UBO constant sampler layout entry'),
            ('usrc-put-for-all', '        if (!usrc_put(&e->prog, b, le)) { red1("too_many_uniform_handles", "cs"); e->failed = 1; break; }\n',
             'the c2 constant sampler entry of the same program stays a plain TEX entry'),
        ):
            assert code.count(guard) == 1, (name, 'mutation anchor')
            path = out / ('cs-ubo-sampler-mutant-' + name + '.c')
            path.write_text(code.replace(guard, new))
            result = run('cs-ubo-sampler-' + name, path)
            assert result.returncode != 0 and expected in result.stderr, (name, f'returncode={result.returncode}（负数 = 被信号杀）', result.stdout, result.stderr)
            print(f'{name}: expected assertion failure: {expected}', flush=True)
        print('PASS: 2 compute UBO constant sampler negative controls')
        return 0

    if len(sys.argv) in (3, 4) and sys.argv[1] == '--tbuf-layout':
        exe = out/'tbuf-layout'
        src = [ROOT/'android/tests/tbuf_layout_test.c', *libs]
        host_link.run(base + [str(p) for p in src] + [strip, '-lm', '-o', str(exe)], check=True, timeout=60)
        result = subprocess.run([str(exe), *sys.argv[2:]], capture_output=True, text=True, timeout=30)
        sys.stdout.write(result.stdout); sys.stderr.write(result.stderr)
        return result.returncode

    if len(sys.argv) == 6 and sys.argv[1] in ('--emit-nowindow', '--execute-nowindow', '--nowindow-arms'):
        result = run('nowindow-real', original, args=sys.argv[1:], extra_flags=['-DS2A_ANDROID_DEBUG_ENV=1'])
        sys.stdout.write(result.stdout)
        sys.stderr.write(result.stderr)
        return result.returncode

    if len(sys.argv) == 6 and sys.argv[1] in ('--emit-high-slot', '--execute-high-slot', '--emit-reuse-texture', '--emit-reuse-rt', '--emit-reuse-inactive', '--emit-real', '--emit-real-tbuf', '--execute-tbuf', '--emit-compute-tbuf', '--execute-compute-tbuf', '--reject-graphics-tbufu', '--reject-compute-tbufu'):
        result = run('emit-real', original, args=sys.argv[1:])
        sys.stdout.write(result.stdout); sys.stderr.write(result.stderr)
        return result.returncode

    if len(sys.argv) == 7 and sys.argv[1] == '--tbuf-withdraw':
        profile, closure, src_dir, gfx_result, cs_result = sys.argv[2:]
        code = original.read_text(encoding='utf-8')
        layout_anchor = 'if (b->kind == 2 && b->texel_buffer && b->count == 1 && b->tex_slot >= 0)'
        assert code.count(layout_anchor) == 1
        mutated = out/'tbuf-withdraw-layout.c'
        mutated.write_text(code.replace(layout_anchor, layout_anchor.replace('&& b->texel_buffer', '&& 0 && b->texel_buffer')))
        fixture = out/'tbuf-withdraw-layout-test.c'
        fixture.write_text((ROOT/'android/tests/tbuf_layout_test.c').read_text().replace(
            '#include "../native/gfx_plat/nvk_shader.c"', '#include "' + str(mutated) + '"'))
        exe = out/'tbuf-withdraw-layout-test'
        host_link.run(base + [str(p) for p in [fixture, *libs]] + [strip, '-lm', '-o', str(exe)], check=True, timeout=60)
        for path, extra in [(gfx_result, ()), (cs_result, ('--compute',))]:
            result = subprocess.run([str(exe), path, *extra], capture_output=True, text=True, timeout=30)
            assert result.returncode == 1 and 'FAIL: BUFFER layout must be TBUF' in result.stderr, result.stderr
        print('NEGATIVE CONTROL PASS: removing TBUF layout fails graphics and compute assertions')
        type_anchor = 'case 5: target = NVN_TEXTURE_TARGET_BUFFER; break;'
        assert code.count(type_anchor) == 1
        mutated = out/'tbuf-withdraw-type.c'
        mutated.write_text(code.replace(type_anchor, 'case 5: return;'))
        for mode, path in [('--execute-tbuf', gfx_result), ('--execute-compute-tbuf', cs_result)]:
            result = run('tbuf-withdraw-type', mutated, args=(mode, profile, closure, src_dir, path))
            assert result.returncode == 1 and 'FAIL: real' in result.stderr and 'declared TBUF layout' in result.stderr, result.stderr
        print('NEGATIVE CONTROL PASS: unproven TBUF shader type rejects graphics and compute')
        # Mutate the actual dependency cache header independently for each
        # guard; the compiler sees the copied producer and copied header.
        cache = (native/'gfx_plat/nvk_shader_fact_cache.h').read_text()
        base.append('-I'+str(native/'gfx_plat'))
        def scoped(text, scope):
            # scope = 函数头前缀：变异只在这个函数体里找锚点、只改这一处；别的函数里出现同样的文字不影响
            if scope is None:
                return 0, len(text)
            start = text.index(scope)
            assert text.count(scope) == 1, (scope, 'scope anchor')
            return start, text.index('\n}\n', start) + 3
        for name, scope, before, after in [
            # 锚点取组合表那一行：事实复用放宽（#2166）后，表后高槽事实的检查里也有一模一样的尾巴（那处由 --fact-wide-mutants 的 tail-buffer-accepted 钉）
            ('input', None, 't->handle != 8 + 2 * slot || t->cbuf_slot != -1 || t->separate || t->is_buffer) return 0;',
                      't->handle != 8 + 2 * slot || t->cbuf_slot != -1 || t->separate) return 0;'),
            # 反射段在 fact_cache_mask 里；库程序掩码 fact_cache_mask_lib 也有同样的拒收前缀，所以限定在函数体内找
            ('reflection', 'static int fact_cache_mask(', 'e->src_kind == NVN_RB_TBUF || ', ''),
        ]:
            lo, hi = scoped(cache, scope)
            assert cache[lo:hi].count(before) == 1, (name, 'mutation anchor')
            directory = out/('tbuf-cache-' + name)
            directory.mkdir(exist_ok=True)
            shader = directory/'nvk_shader.c'
            shader.write_text(code)
            (directory/'nvk_shader_fact_cache.h').write_text(cache[:lo] + cache[lo:hi].replace(before, after) + cache[hi:])
            if name == 'input':
                result = run('tbuf-cache-input-test', shader)
                expected = 'TBUF input fact prevents dependency identity reuse'
            else:
                fixture = directory/'tbuf-layout-test.c'
                fixture.write_text((ROOT/'android/tests/tbuf_layout_test.c').read_text().replace(
                    '#include "../native/gfx_plat/nvk_shader.c"', '#include "' + str(shader) + '"'))
                exe = directory/'test'
                host_link.run(base + [str(p) for p in [fixture, *libs]] + [strip, '-lm', '-o', str(exe)], check=True, timeout=60)
                result = subprocess.run([str(exe), gfx_result], capture_output=True, text=True, timeout=30)
                expected = 'reflected TBUF prevents dependency identity reuse'
            assert result.returncode == 1 and expected in result.stderr, (name, f'returncode={result.returncode}（负数 = 被信号杀）', result.stdout, result.stderr)
            print('NEGATIVE CONTROL PASS: TBUF cache ' + name + ' guard -> ' + expected, flush=True)
        return 0

    if len(sys.argv) == 6 and sys.argv[1] == '--execute-reuse':
        result = run('execute-reuse', original, args=tuple(sys.argv[1:]))
        sys.stdout.write(result.stdout); sys.stderr.write(result.stderr)
        return result.returncode
    if sys.argv[1:] == ['--withdraw']:
        text = original.read_text(encoding='utf-8')
        legacy_gs = ('--gs-legacy-source-epoch',)
        control = run('gs-legacy-source-epoch-control', original, args=legacy_gs)
        assert control.returncode == 0, (control.stdout, control.stderr)
        changes = [
            # 出包预编库缺失 / 坏要说出来（--gs-libpack 单独进程；offline-shader-miss 修法）
            ('libpack-missing-silent', "                nvn_plat_log(NVN_PLAT_LOG_WARN, \"shader\", b);\n            }\n        }\n    }\n    return lp;",
             "                (void)b;\n            }\n        }\n    }\n    return lp;", 1, 'missing libpack directory is one yellow line', ('--gs-libpack',)),
            ('libpack-missing-every-call', 'else if (strcmp(said_root, root)) {', 'else if (1) {', 1, 'missing libpack directory is one yellow line', ('--gs-libpack',)),
            ('libpack-state-not-set', 'atomic_store(&g_lp_state, orc == S2A_LIBPACK_ROOT_BAD ? LP_ST_BAD : orc == S2A_LIBPACK_ROOT_STALE ? LP_ST_STALE : LP_ST_MISSING);', '(void)0;', 1, 'libpack tally says the library is missing', ('--gs-libpack',)),
            ('libpack-bad-as-missing', 'atomic_store(&g_lp_state, orc == S2A_LIBPACK_ROOT_BAD ? LP_ST_BAD : orc == S2A_LIBPACK_ROOT_STALE ? LP_ST_STALE : LP_ST_MISSING);', 'atomic_store(&g_lp_state, orc == S2A_LIBPACK_ROOT_STALE ? LP_ST_STALE : LP_ST_MISSING);', 1, 'broken container: tally says bad', ('--gs-libpack',)),
            ('libpack-stale-as-missing', 'orc == S2A_LIBPACK_ROOT_STALE ? LP_ST_STALE : LP_ST_MISSING', 'LP_ST_MISSING', 1, 'stale libpack: tally says old', ('--gs-libpack',)),
            ('gs-source-epoch', 'if (hit && reval) {', 'if (hit && reval && !(stages & 4u)) {',
             1, 'poisoned GS source cannot hit fast cache'),
            ('gs-legacy-source-epoch', 'MIX(prog_epoch_reval_on() ? 0 : s2a_source_epoch());', 'MIX(0);',
             1, 'poisoned GS source cannot hit fast cache', legacy_gs),
            ('cs-query-proof-omitted', 'e->prog.sampler_unused[0][e->prog.nent[0]] = (uint8_t)s2a_spirv_sampler_unused(',
             'e->prog.sampler_unused[0][e->prog.nent[0]] = 0 && (uint8_t)s2a_spirv_sampler_unused(', 1,
             'production compute builder retains sampler use proof: query=1'),
            ('cs-query-proof-forced', 'e->prog.sampler_unused[0][e->prog.nent[0]] = (uint8_t)s2a_spirv_sampler_unused(',
             'e->prog.sampler_unused[0][e->prog.nent[0]] = 1 || (uint8_t)s2a_spirv_sampler_unused(', 1,
             'production compute builder retains sampler use proof: query=0'),
            ('gs-slot', 'st == 2 ? "gs" : st == 3 ? "tcs"',
             'st == 2 ? "fs" : st == 3 ? "tcs"', 1, 'GS production request reaches compiler'),
            ('ubo-learn-reported-red', 'g_ubo_learned = 1;\n            else red1("compile_failed", oc.summary);',
             'g_ubo_learned = 1;\n            red1("compile_failed", oc.summary);', 1, 'a rejection that taught a coordinate is a learning step'),
            ('gs-wrong-stage', 'src.stage = (nvn_gpu_stage)st;',
             'src.stage = st == 2 ? NVN_GPU_SH_FS : (nvn_gpu_stage)st;', 1, 'result loads VS FS and GS'),
            ('gs-key-omitted', 'for (uint32_t active = stages; active; active &= active - 1) MIX(stage_keys[__builtin_ctz(active)]);',
             'for (uint32_t active = stages & ~(1u << 2); active; active &= active - 1) MIX(stage_keys[__builtin_ctz(active)]);', 1,
             'changed GS key recompiles'),
            ('gs-texture-omitted', 'MIX(rp_tex_fact_sig(S->tex[st], 32, S->tex_base, S->tex_pool_n));',
             'if (st != 2) MIX(rp_tex_fact_sig(S->tex[st], 32, S->tex_base, S->tex_pool_n));', 1, 'changed GS texture fact recompiles'),
            ('gs-separate-fast-omitted', 'MIX(sep_fact_sig(S, st));',
             'if (st != 2) MIX(sep_fact_sig(S, st));', 1, 'GS separate texture fact reaches compiler'),
            ('gs-separate-generation-omitted', 'const uint64_t sg = rp_tex_sep_gen[st], rg = rp_tex_reg_gen();',
             'const uint64_t sg = st == 2 ? 0 : rp_tex_sep_gen[st], rg = rp_tex_reg_gen();', 1, 'changed GS separate slot invalidates cached signature and recompiles'),
            ('gs-separate-stage-wrong', 'ubo_st_name(st), (uint32_t)(90',
             '(st == 2 ? "fs" : ubo_st_name(st)), (uint32_t)(90', 1, 'GS separate texture fact reaches compiler'),
            ('gs-cap-ignored', 'if ((stages & 4u) && !(caps.caps & NVN_GPU_CAP_GEOMETRY))',
             'if (0 && (stages & 4u) && !(caps.caps & NVN_GPU_CAP_GEOMETRY))', 1, 'disabled GS fails before compiler'),
            ('withdraw-guard', 'if (!shader_texture_pool_ready()) return -1;',
             'if (0 && !shader_texture_pool_ready()) return -1;', 2, 'expected accounting=texture_pool_over_limit'),
            ('wrong-gfx-length', 'in.texture_array_length = s->tex_pool_n;',
             'in.texture_array_length = 1;', 1, 'gfx n=7 request retains exact capacity'),
            ('wrong-cs-length', 'st_->tex_pool_n = (uint32_t)S->tex_pool_n;',
             'st_->tex_pool_n = 1;', 1, 'cs n=7 request retains exact capacity'),
            ('wrong-identity', 'id.texture_array_length = (uint32_t)rp_S.tex_pool_n;',
             'id.texture_array_length = 1;', 1, 'rebind changes request and identity'),
            ('drop-debug-log', 'nvn_plat_flag("nvk_texpool_log", 0)',
             '(0 && nvn_plat_flag("nvk_texpool_log", 0))', 1, 'debug one line records first bound value'),
            ('wrong-array-red', 'nvn_unimpl("shader", "texture_pool_array_unsupported", NULL);',
             'nvn_unimpl("shader", "texture_pool_array_wrong", NULL);', 1,
             'reports the dedicated unimplemented'),
            ('drop-final-summary', 's2a_direct_summary_register(pool_final_summary);',
             '(void)pool_final_summary;', 1, 'normal process-exit callback emits final stats'),
            ('timeout-is-not-final', 'if (normal && (g_pool_programs || g_pool_request_rejected || g_pool_reason_count)) pool_stats("final");',
             'if (g_pool_programs || g_pool_request_rejected || g_pool_reason_count) pool_stats("final");', 1, 'timeout summary is never labelled final'),
            ('flatten-missing-fact', 'else if (!strcmp(code, "MISSING_FACT")) {',
             'else if (0 && !strcmp(code, "MISSING_FACT")) {', 1, 'compiler reason counted accurately'),
            ('drop-request-count', 'g_pool_request_rejected++;',
             '(void)g_pool_request_rejected;', 1, 'request failure is counted separately'),
            ('drop-separate-vs', 'if (stages & (1u << st)) for (int slot = 0; slot < 128; slot++) {',
             'if (st != 0 && (stages & (1u << st))) for (int slot = 0; slot < 128; slot++) {', 1, 'separate VS registered view fact is sent'),
            ('drop-separate-cs', 'for (int slot = 0; slot < 128; slot++) {\n        uint64_t h = S->tex[5][128 + slot];',
             'for (int slot = 0; slot < 0; slot++) {\n        uint64_t h = S->tex[5][128 + slot];', 1, 'separate CS registered texture fact is sent'),
            ('drop-separate-fast-identity', 'MIX(sep_fact_sig(S, 0));',
             '(void)S->tex[0][128];', 1, 'separate texture rebind invalidates fast identity'),
            # 计算程序快路：摘要里每一项各去掉一次，对应的负对照用例必须变红；快路本身关掉，「换地址仍复用」那条必须变红。
            ('cs-fast-path-disabled', 'const struct rp_prog *hit = fast ? last_find(key, pc.session, pc.generation, bad_gen) : NULL;',
             'const struct rp_prog *hit = (fast && 0) ? last_find(key, pc.session, pc.generation, bad_gen) : NULL;', 1,
             'CS new addresses and same-fact handles reuse the program without a request'),
            ('cs-epoch-omitted', 'MIX(0xC5C5C5C5C5C5C5C5ull); MIX(s2a_source_epoch());',
             'MIX(0xC5C5C5C5C5C5C5C5ull); (void)s2a_source_epoch();', 1, 'CS source poison advances the epoch'),
            ('cs-source-key-omitted', '{ uint64_t k; memcpy(&k, S->skey[5], 8); MIX(k); }',
             '{ (void)S->skey[5]; }', 1, 'changed CS source key recompiles'),
            # 计算键里用户常量缓冲「有没有」的掩码不进摘要（学过长度的槽另 MIX 长度，见 cs-sig-every-slot）
            ('cs-ubo-use-omitted', '        if (lm >> i & 1u) MIX(ubo_len_bytes(S, 5, i));   // 同图形：只有学过的槽（见 ubo_len_mask）\n    } MIX(m); }',
             '        if (lm >> i & 1u) MIX(ubo_len_bytes(S, 5, i));   // 同图形：只有学过的槽（见 ubo_len_mask）\n    } MIX(m & 0); }', 1, 'changed CS constant-buffer use recompiles'),
            ('cs-unaligned-omitted', 'S->ssbo[5][i].addr % pc->storage_buffer_offset_alignment) un = 1; MIX(un);',
             'S->ssbo[5][i].addr % pc->storage_buffer_offset_alignment) un = 1; MIX(un & 0);', 1, 'unaligned CS storage address recompiles'),
            ('cs-pool-omitted', 'MIX(S->tex_pool_n); MIX(S->samp_pool_n); MIX(S->tex_base);',
             'MIX(0);', 1, 'CS pool size update recompiles'),
            ('cs-combined-omitted', 'MIX(combined_fact_sig(S, 5));', '(void)0;', 1, 'changed CS texture fact recompiles'),
            ('cs-separate-omitted', 'MIX(sep_fact_sig(S, 5));', '(void)0;', 1, 'changed CS separate texture fact recompiles'),
            ('cs-separate-generation-omitted', 'const uint64_t sg = rp_tex_sep_gen[st], rg = rp_tex_reg_gen();',
             'const uint64_t sg = st == 5 ? 0 : rp_tex_sep_gen[st], rg = rp_tex_reg_gen();', 1, 'changed CS separate texture fact recompiles'),
            # 图形 / 计算共用的快表（#1146）：桶数退回 512，「同一旧桶里的 5 个键共存」必须变红；收尾不释放表，「会话收尾释放」必须变红；
            # 存项时不分配（表永远建不起来），所有访问都落空，同一条必须变红。
            ('last-table-512', 'enum { LAST_BITS = 12,', 'enum { LAST_BITS = 9,', 1, 'coexist in the fast table'),
            ('last-table-kept', 'last_tab_free(g_last_tab); g_last_tab = NULL;',
             '(void)g_last_tab;', 1, 'released at session retirement'),
            ('last-table-never-built', 'if (posix_memalign(&p, 64, sizeof *t)) return 0;',
             'if (1 || posix_memalign(&p, 64, sizeof *t)) return 0;', 1, 'coexist in the fast table'),
            # 结果合并（#1355）前台路径：每一道判据撤一次，对应的用例必须变红
            ('alias-fg-disabled', '    if (!runtime_alpha && alias_on()) {\n        int a_adopted = 0;', '    if (0 && !runtime_alpha && alias_on()) {\n        int a_adopted = 0;', 1,
             'same result -> same program object'),
            ('alias-result-ignored', 'memcpy(head, res, 32); n += 32;', 'memset(head, 0, 32); n += 32;', 1,
             'different result is not merged'),
            ('alias-c1-ignored', 's2a_sha256_update(&h, len4, 4); s2a_sha256_update(&h, k->c1[st], k->c1_len[st]);',
             '(void)len4;', 1, 'different c1 is not merged'),
            ('alias-fact-registration-omitted', 'if (reusable && ae->fact_ok) fact_cache_keep_mask(&id, fact_base, ae->fact_mask, &ae->fact_probes, shape_ok, &ae->prog);',
             '(void)ae->fact_mask;', 1, 'reuses the program (no live compile'),
            # 预热线程建的那份也要算事实掩码：撤掉后，合并命中它的前台身份登记不上事实复用（真机现编 3 → 198 次的另一半）
            # 事实复用（#1187）：身份不同、编译器读到的事实相同 → 复用同一程序，不再编
            ('fact-reuse-disabled', 'if (reusable && (*out = fact_cache_find(&id, fact_base, shape_ok))',
             'if (0 && reusable && (*out = fact_cache_find(&id, fact_base, shape_ok))', 1, 'unqueried combined texture reuses compiled program'),
            # 高槽（c2 字 72–86）事实、签名与图像优先：撤掉任一处，对应断言必须变红
            ('high-facts-withdraw', 'for (int slot = 0; slot < 8; slot++) {\n            long id = handles[slot]',
             'for (int slot = 0; slot < 0; slot++) {\n            long id = handles[slot]', 1, 'high-slot texture fact'),
            ('high-signature-withdraw', 'MIX(graphics_high_fact_sig(S, st));', '(void)st; (void)graphics_high_fact_sig;', 1,
             'high-slot image precedence invalidates identity'),
            ('high-image-precedence-withdraw', 'S->img[st][slot] ? S->img[st][slot] : S->tex[st][32 + slot]',
             'S->tex[st][32 + slot]', 1, 'high-slot image precedence invalidates identity'),
            # 会话重置清空事实复用的别名表与依赖索引（rp_shader_reset → fact_cache_reset）
            ('fact-reset-withdraw', '    fact_cache_reset();', '    (void)fact_cache_reset;', 1, 'reset clears aliases and dependency index'),
            # 只有活动阶段的 UBO 使用进图形请求事实（不活动阶段的 UBO 不改身份）
            ('inactive-ubo-withdraw', 'for (int st = 0; st < nst; st++) if (stages & (1u << st)) {\n        uint32_t m = 0;\n        const uint16_t lm = ubo_len_mask(S, st);',
             'for (int st = 0; st < 6; st++) {\n        uint32_t m = 0;\n        const uint16_t lm = ubo_len_mask(S, st);', 1,
             'inactive stage UBO keeps graphics identity'),
            ('alias-bg-fact-mask-omitted', 'if (!compute && e && !e->failed && !(rec->stage_mask & 0x18u)) e->fact_ok = (uint8_t)fact_cache_mask(bytes, len, &e->prog, e->fact_mask, &e->fact_probes);',
             '(void)0;', 1, 'alias fact-bg[on] s2: identity differing only in an unread texture fact reuses the program'),
            # 开关关闭态（--alias-off 另起进程）：开关读了不用，关闭态下 B 就会被合并，「B 读自己的文件」必须变红
            ('alias-flag-ignored', 'if (v < 0) v = nvn_plat_flag("nvk_alias", 1) ? 1 : 0; return v;',
             'if (v < 0) { (void)nvn_plat_flag("nvk_alias", 1); v = 1; } return v;', 1, 'alias[off] s2: B reads its own file', ('--alias-off',)),
            # 编译被拒时的上下文日志（#999，只加日志）：每个分类、每个打印项、每道预算各撤一次，对应用例必须变红
            ('img-unbound-as-no-texture', 'miss->why = handles[slot] ? IMGF_NO_TEXTURE : IMGF_UNBOUND; continue;',
             'miss->why = IMGF_NO_TEXTURE; continue;', 1, 'slot unbound, pool entry 0 not registered: counter image_fact_unbound'),
            ('img-no-texture-as-unbound', 'miss->why = handles[slot] ? IMGF_NO_TEXTURE : IMGF_UNBOUND; continue;',
             'miss->why = IMGF_UNBOUND; continue;', 1, 'image handle names an unregistered texture: counter image_fact_no_texture'),
            ('img-no-fact-dropped', '{ miss->why = IMGF_NO_FACT; continue; }', '{ continue; }', 1,
             'registered texture whose format has no fact: counter image_fact_no_fact'),
            ('img-format-not-printed', '(unsigned)m->fmt, (unsigned)m->target, (unsigned)m->layers', '0u, (unsigned)m->target, (unsigned)m->layers', 1,
             'registered texture whose format has no fact: image line says why'),
            ('img-texture-not-printed', '" handle=0x%x texture=%d", (unsigned)m->handle, (int)m->id', '" handle=0x%x texture=%d", (unsigned)m->handle, 0', 1,
             'image handle names an unregistered texture: image line says why'),
            ('reject-context-never-called', '    if (snap) reject_context(snap, reason, message);', '    if (0 && snap) reject_context(snap, reason, message);', 1,
             'one program line and one image line, both with the program key'),
            ('learning-step-logs', 'compiler_rejected(oc.summary, learned ? NULL : s);', 'compiler_rejected(oc.summary, s);', 1,
             'a rejection that only taught a coordinate prints no program-key line'),
            ('final-rejection-silent', 'compiler_rejected(oc.summary, learned ? NULL : s);', 'compiler_rejected(oc.summary, learned ? NULL : NULL);', 1,
             'a rejection nothing can be learned from prints its program key'),
            ('key-from-stage-0', 'o += snprintf(key + o, sizeof key - (size_t)o, "%02x", s->keys[st][b]);', 'o += snprintf(key + o, sizeof key - (size_t)o, "%02x", s->keys[0][b]);', 1,
             'one program line and one image line, both with the program key'),
            ('program-line-budget-removed', 'if (g_reject_lines < REJECT_LINES_MAX) {', 'if (1) {', 1, 'each kind of line stops at 128 per session'),
            ('image-line-budget-removed', 'if (g_img_reject_lines >= REJECT_LINES_MAX) return;', 'if (0) return;', 1, 'each kind of line stops at 128 per session'),
            ('line-budget-halved', 'enum { REJECT_LINES_MAX = 128 };', 'enum { REJECT_LINES_MAX = 64 };', 1, 'each kind of line stops at 128 per session'),
            ('line-budget-not-reset', '    g_reject_lines = g_img_reject_lines = g_reject_total = g_img_reject_total = 0;\n', '    (void)g_reject_lines;\n', 1, 'a new session gets its line budget back'),
            ('reject-total-not-reset', '    g_reject_lines = g_img_reject_lines = g_reject_total = g_img_reject_total = 0;\n', '    g_reject_lines = g_img_reject_lines = 0;\n', 1,
             'a new session gets its line budget back (and no stale truncation notice)'),
            # 超预算时的「已截断，共 N 条」：读数整条撤掉 / 两个总数各撤一次，对应用例必须变红
            ('truncation-notice-dropped', 'if (g_reject_total > g_reject_lines || g_img_reject_total > g_img_reject_lines) {', 'if (0) {', 1,
             'a truncated session says how many rejections there were'),
            ('program-total-not-counted', '    g_reject_total++;\n', '', 1, 'a truncated session says how many rejections there were'),
            ('image-total-not-counted', '    g_img_reject_total++;\n', '', 1, 'a truncated session says how many rejections there were'),
            # 常量缓冲槽号：只有 2 才是 c2 图像句柄表；槽号检查撤掉 / 其它槽也算出 c2 槽位 / 行里不带槽号，对应用例必须变红
            ('cbuf-slot-ignored', 'const int c2 = cbuf == 2;', 'const int c2 = 1;', 1, 'user cbuf slot 3, word 74: counter image_fact_cbuf_other'),
            ('cbuf-other-slot-computed', 'const int slot = c2 && w && word >= 72', 'const int slot = w && word >= 72', 1,
             'user cbuf slot 3, word 74: the image line names the cbuf slot and reads no c2 record'),
            ('cbuf-not-printed', 'st == 2 ? "gs" : "?", cbuf, slot, word, key);', 'st == 2 ? "gs" : "?", 2ul, slot, word, key);', 1,
             'user cbuf slot 3, word 74: the image line names the cbuf slot and reads no c2 record'),
            ('word-range-widened', 'word >= 72 && word <= 86 && !(word & 1)', 'word >= 72 && word <= 90 && !(word & 1)', 1, 'word 88 is outside the image table: counter'),
            ('odd-word-accepted', 'word >= 72 && word <= 86 && !(word & 1)', 'word >= 72 && word <= 86', 1, 'odd word: counter'),
            ('stage-prefix-ignored', 'const int st = !strncmp(message, "vs:", 3) ? 0 : !strncmp(message, "fs:", 3) ? 1 : !strncmp(message, "gs:", 3) ? 2 : -1;', 'const int st = 1;', 1,
             'vertex stage slot 0 (word 72)'),
            ('texture-kind-counted-as-image', 'const char *img = strstr(message, "[kind=image ");', 'const char *img = strstr(message, "[kind=");', 1,
             'a texture-kind rejection prints only the program line'),
            ('image-counter-not-recorded', '    nvn_unimpl("shader", name, NULL);\n    g_img_reject_total++;',
             '    (void)0;\n    g_img_reject_total++;', 1, 'slot unbound, pool entry 0 not registered: counter image_fact_unbound'),
        ]
        for name, before, after, count, expected, *more in changes:
            assert text.count(before) == count, (name, 'mutation anchor')
            path = out/(name+'.c')
            path.write_text(text.replace(before, after), encoding='utf-8')
            result = run(name, path, args=(more[0] if more else ()))
            assert result.returncode != 0 and expected in result.stderr, (name, f'returncode={result.returncode}（负数 = 被信号杀）', result.stdout, result.stderr)
            print(f'{name}: expected assertion failure: {expected}', flush=True)
        print(f'PASS: {len(changes)} negative controls')
        return 0
    if sys.argv[1:] == ['--fact-wide-mutants']:
        # 事实复用放宽（#2166）的负对照：头文件里每一道判据、nvk_shader.c 里的开关与计数各撤一次，对应用例必须变红。
        # 改的是拷贝（nvk_shader.c 与 nvk_shader_fact_cache.h 各拷一份进临时目录），不动仓库里的文件。
        header = (native/'gfx_plat/nvk_shader_fact_cache.h').read_text(encoding='utf-8')
        code = original.read_text(encoding='utf-8')
        wide = 'fact wide: '
        changes = [
            # (名字, 改哪份, 原文, 改成, 必须变红的用例, 进程参数)
            # 完整组合表之后的尾部事实：整道判据撤掉（分离表 / UBO 学来的 / 缓冲贴图事实都被放进复用）；缓冲贴图那一条单独撤；整个放宽撤掉
            ('tail-accepts-any', 'header', 't->handle < 72 || t->handle > 86 || (t->handle & 1) || t->cbuf_slot != -1 || t->separate || t->is_buffer) return 0;',
             '0) return 0;', (wide + 'a separate-table fact keeps the exact identity path', wide + 'a trailing buffer-texture fact keeps the exact identity path',
                              wide + 'a UBO-learned fact keeps the exact identity path')),
            ('tail-buffer-accepted', 'header', 't->cbuf_slot != -1 || t->separate || t->is_buffer) return 0;\n    }\n    return 1;',
             't->cbuf_slot != -1 || t->separate) return 0;\n    }\n    return 1;', wide + 'a trailing buffer-texture fact keeps the exact identity path'),
            ('shape-rejects-trailing', 'header', '(id->texture_count != combined && !fact_wide())', '(id->texture_count != combined)',
             wide + 'a trailing fs high-slot fact does not split the program'),
            # 掩码只管完整组合表：越过 96 条时第 4 个字（常量缓冲使用位）会把第 97 条选进键
            ('hash-unbounded', 'header', 'i < id->texture_count && i < combined', 'i < id->texture_count && i < combined + 64',
             wide + 'the 97th fact is outside the key although a constant-buffer bit is set'),
            # 计算阶段的复用：撤掉查表 / 不登记 / 键里漏掉计算的探查 / 控制段来源不认，各自变红
            ('cs-no-lookup', 'source', 'fa = fact_cache_find(&fid.id, fact_base, 0);', 'fa = NULL;',
             'cs fact reuse: a fact the compiler never probed does not recompile'),
            ('cs-no-register', 'source', 'if (reusable && e && !e->failed && e->fact_ok) fact_cache_keep_mask(&fid.id', 'if (0) fact_cache_keep_mask(&fid.id',
             'cs fact reuse: a fact the compiler never probed does not recompile'),
            ('cs-probe-not-in-key', 'header', 'if (t->stage && !strcmp(t->stage, sn) && t->handle', 'if (t->stage && strcmp(sn, "cs") && !strcmp(t->stage, sn) && t->handle',
             'cs fact reuse: a probed fact that changed recompiles'),
            ('cs-fact-repeats-fill-cap', 'header', 'while (dup < ntf && ', 'dup = ntf; while (dup < ntf && ',
             'cs fact reuse: repeated reads of one fact do not exhaust the cap'),
            ('cs-state-source-rejected', 'header', 'pg->is_compute && !strcmp(text, "computeState")', '0',
             'cs fact reuse: a fact the compiler never probed does not recompile'),
            # 请求开关依赖来源：不认 / 认全部 request:*
            ('request-flag-not-accepted', 'header', '} else if (fact_wide() && !strcmp(text, "request:requiresLinkedVaryingInterface")) {',
             '} else if (0 && !strcmp(text, "request:requiresLinkedVaryingInterface")) {',
             wide + 'vs+fs program naming the request flag reuses for an unqueried slot'),
            ('request-any-accepted', 'header', '} else if (fact_wide() && !strcmp(text, "request:requiresLinkedVaryingInterface")) {',
             '} else if (fact_wide() && !strncmp(text, "request:", 8)) {',
             wide + 'another request:* source keeps the exact identity path'),
            # 问过高槽句柄（没有这条事实）的程序不进复用
            ('high-handle-guard-removed', 'header', 'fact_args_high_handle(text)) pos_ok = 0;', 'fact_args_high_handle(text) && 0) pos_ok = 0;',
             wide + 'a handle-72 query is never answered from another identity (unbound'),
            # 探查键（12-12）：键里不放查过位置上的事实 / 解析时丢掉分离表（cbuf 2）的查询记录 → 查过的位置换贴图也被复用，必红
            ('probe-key-drops-fact', 'header', 'tex[selected.texture_count++] = *t; break;', 'break;',
             'fact probe: a probed separate-table word stays in the key'),
            ('probe-record-dropped', 'header', 'if (npb < g_fact_probe_hard && fact_grow((void **)&t_fp_pb, &t_fp_pb_cap, npb + 1, sizeof *t_fp_pb)) t_fp_pb[npb++] =', 'if (cb == 2 && handle == 90) {} else if (npb < g_fact_probe_hard && fact_grow((void **)&t_fp_pb, &t_fp_pb_cap, npb + 1, sizeof *t_fp_pb)) t_fp_pb[npb++] =',
             'fact probe: a probed separate-table word stays in the key'),
            ('bypass-source-accepted', 'header', 'strcmp(text, "first-version-four-sets") && strcmp(text, "first-version-no-transform-feedback")) {',
             'strcmp(text, "first-version-four-sets") && strcmp(text, "first-version-no-transform-feedback") && strncmp(text, "texture-buffer-lengths:", 23)) {',
             'fact probe: a non-probe fact source keeps the exact identity path'),
            # 超硬顶：不计数 → 读数断言必红；硬顶不生效（用编译期常量）→ 超顶程序被复用，必红
            ('probe-hard-uncounted', 'header', 'const unsigned long long k = atomic_fetch_add_explicit(&g_n_probe_hard, 1, memory_order_relaxed);',
             'const unsigned long long k = 99;', 'fact probe hard cap: the tally counts the over-cap program'),
            ('probe-hard-ignored', 'header', 'if (npb < g_fact_probe_hard && fact_grow(', 'if (npb < FACT_PROBE_HARD && fact_grow(',
             'fact probe hard cap: an over-cap program is not reused'),
            # v2 内容契约被整份拒收（12-12 前的行为）→ 带探查记录的 v2 程序不复用，必红；位置掩码收 v2 → 无探查的 v2 被复用，必红
            ('probe-v2-rejected', 'header', '(strcmp(text, "s2a-direct-program-content-v1") && strcmp(text, "s2a-direct-program-content-v2"))',
             'strcmp(text, "s2a-direct-program-content-v1")', 'fact probe v2: a v2 program with probes reuses for an unprobed word'),
            ('pos-accepts-v2', 'header', '    if (contract_v2) {', '    if (0 && contract_v2) {',
             'fact probe v2: a v2 program without probes keeps the exact identity path'),
            ('probe-miss-dropped', 'header', 'if (npb < g_fact_probe_hard && fact_grow((void **)&t_fp_pb, &t_fp_pb_cap, npb + 1, sizeof *t_fp_pb)) t_fp_pb[npb++] =', 'if (cb == 2 && handle == 94) {} else if (npb < g_fact_probe_hard && fact_grow((void **)&t_fp_pb, &t_fp_pb_cap, npb + 1, sizeof *t_fp_pb)) t_fp_pb[npb++] =',
             'fact probe: a probed-absent word that appears forces a recompile'),
            # 计数与读数
            ('fact-counter-not-counted', 'source', 'nvn_hm_put(&g_fact_aliases, sha, (void *)*out);\n        atomic_fetch_add_explicit(&g_n_fact, 1, memory_order_relaxed);', 'nvn_hm_put(&g_fact_aliases, sha, (void *)*out);\n        (void)0;',
             wide + 'tally counts the 4 new identities served by reuse'),
            ('fact-tally-not-printed', 'source', 'if (used + 1 < bn) snprintf(b + used, bn - used, "、事实复用 命中 %llu（预热登记 %llu；探查键 收 %llu / 超硬顶 %llu / 没覆盖 %llu，每程序探查 最大 %u / P99 %u）、',
             'if (0) snprintf(b + used, bn - used, "、事实复用 命中 %llu（预热登记 %llu；探查键 收 %llu / 超硬顶 %llu / 没覆盖 %llu，每程序探查 最大 %u / P99 %u）、', wide + 'tally counts the 4 new identities served by reuse'),
            # 开关：读了不用（开关关闭态另起进程跑），以及头文件里每处放宽各自不看开关
            ('flag-ignored', 'source', 'if (v < 0) v = nvn_plat_flag("nvk_fact_wide", NVK_FACT_WIDE_DEFAULT) ? 1 : 0; return v;',
             'if (v < 0) { (void)nvn_plat_flag("nvk_fact_wide", NVK_FACT_WIDE_DEFAULT); v = 1; } return v;', 'fact wide off: the request-flag source still blocks reuse', ('--fact-wide-off',)),
            # 生产缺省：出包版只走缺省，缺省值没传到 fact_wide()（取反，与宏当前取值无关）就必红
            ('default-ignored', 'source', 'nvn_plat_flag("nvk_fact_wide", NVK_FACT_WIDE_DEFAULT)', 'nvn_plat_flag("nvk_fact_wide", !NVK_FACT_WIDE_DEFAULT)',
             'fact wide default: production default flows into fact_wide()', ('--fact-wide-default',)),
            ('flag-ignored-request', 'header', '} else if (fact_wide() && !strcmp(text, "request:requiresLinkedVaryingInterface")) {',
             '} else if (!strcmp(text, "request:requiresLinkedVaryingInterface")) {', 'fact wide off: the request-flag source still blocks reuse', ('--fact-wide-off',)),
            ('flag-ignored-shape', 'header', '(id->texture_count != combined && !fact_wide())', '(id->texture_count != combined && 0)',
             'fact wide off: a trailing high-slot fact still blocks reuse', ('--fact-wide-off',)),
            ('flag-ignored-guard', 'header', 'if (fact_wide() && !s2a_jv_obj_find(item, "arguments", &v)', 'if (!s2a_jv_obj_find(item, "arguments", &v)',
             'fact wide off: no extra handle guard, old behavior unchanged', ('--fact-wide-off',)),
        ]
        for name, where, before, after, expected, *more in changes:
            assert (header if where == 'header' else code).count(before) == 1, (name, 'mutation anchor')
            directory = out/('fact-wide-src-' + name)   # 与可执行文件 fact-wide-<名字> 分开，不重名
            directory.mkdir(exist_ok=True)
            (directory/'nvk_shader_fact_cache.h').write_text(header.replace(before, after) if where == 'header' else header, encoding='utf-8')
            shader = directory/'nvk_shader.c'
            shader.write_text(code.replace(before, after) if where == 'source' else code, encoding='utf-8')
            result = run('fact-wide-' + name, shader, args=(more[0] if more else ()))
            expected = (expected,) if isinstance(expected, str) else expected
            assert result.returncode != 0 and all(e in result.stderr for e in expected), (name, f'returncode={result.returncode}（负数 = 被信号杀）', result.stdout, result.stderr)
            print(f'{name}: expected assertion failure: {" / ".join(expected)}', flush=True)
        print(f'PASS: {len(changes)} negative controls')
        return 0
    if sys.argv[1:]:
        raise ValueError('usage: nvk_shader_pool_test.py [--withdraw | --ubo-len-mutants | --rs-frag | --lib-mask-mutants | --fact-wide-mutants | --gs-libpack-mutants | --lp-prepared | --lp-prepared-plain | --cs-libpack-mutants | --lp-gate-mutants | --compute-warm-mutants | --diag-mutants | --live-compile-mutants | --graphics-image-mutants | --cs-ubo-sampler-mutants]'
                         '（其余参数是 gs_compiler_chain_test.py / tbuf_compiler_chain_test.py 的子命令）')
    # 存储图像的声明（数值类 + SPIR-V Image Format）落程序记录：生产 sampled_decl，手搭 SPIR-V
    exe = out/'image-decl'
    host_link.run(base + [str(ROOT/'android/tests/image_decl_test.c'), *[str(p) for p in libs]] + [strip, '-lm', '-o', str(exe)], check=True, timeout=60)
    decl = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
    sys.stdout.write(decl.stdout); sys.stderr.write(decl.stderr)
    if decl.returncode:
        return decl.returncode
    # #1594：类型 3 句柄（常量采样器）的布局映射：真实结果解析 + 生产 layout_ent（编码 / 下标 0 与 4095 / 其它来源不变）
    exe = out/'const-sampler-layout'
    host_link.run(base + [str(ROOT/'android/tests/const_sampler_layout_test.c'), *[str(p) for p in libs]] + [strip, '-lm', '-o', str(exe)], check=True, timeout=60)
    csl = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
    sys.stdout.write(csl.stdout); sys.stderr.write(csl.stderr)
    if csl.returncode:
        return csl.returncode
    # #999：图形阶段的存储图像：真实结果解析 + 生产 layout_ent + 生产 build（句柄字 → 图像槽 / 声明）；负对照在 --graphics-image-mutants
    exe = out/'graphics-image-layout'
    host_link.run(base + [str(ROOT/'android/tests/graphics_image_layout_test.c'), *[str(p) for p in libs]] + [strip, '-lm', '-o', str(exe)], check=True, timeout=120)
    gil = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
    sys.stdout.write(gil.stdout); sys.stderr.write(gil.stderr)
    if gil.returncode:
        return gil.returncode
    diag = run('diag-compile', original, args=('--diag-compile',))
    sys.stdout.write(diag.stdout); sys.stderr.write(diag.stderr)
    if diag.returncode:
        return diag.returncode
    result = run('test', original)
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    live_rc = 0
    for mode in live_modes:
        live = subprocess.run([str(out/'test'), mode], capture_output=True, text=True, timeout=30)
        sys.stdout.write(live.stdout); sys.stderr.write(live.stderr)
        live_rc = live_rc or live.returncode
    # 三段程序（vs + fs + gs）查出包预编库：环境变量与深度能力缓存是进程级的，单独起一个进程
    gsl = run('test-gs-libpack', original, args=('--gs-libpack',))
    sys.stdout.write(gsl.stdout); sys.stderr.write(gsl.stderr)
    # 调试开关 nvk_spv_override：开关在进程内只读一次，开（替换 / 没文件 / 不是 SPIR-V）与关各起一个进程；负对照见 --spv-override-mutants
    spo = run('test-spv-override', original, args=('--spv-override',))
    sys.stdout.write(spo.stdout); sys.stderr.write(spo.stderr)
    # 事实复用登记出包预编库程序（fact_cache_mask_lib）：开（生产缺省）/ 关（nvk_fact_lib=0）各一个进程，开关进程内只读一次
    lfact = run('test-lib-fact', original, args=('--lib-fact',))
    sys.stdout.write(lfact.stdout); sys.stderr.write(lfact.stderr)
    lfact_off = subprocess.run([str(out/'test-lib-fact'), '--lib-fact-off'], capture_output=True, text=True, timeout=30)
    sys.stdout.write(lfact_off.stdout); sys.stderr.write(lfact_off.stderr)
    spo_off = subprocess.run([str(out/'test-spv-override'), '--spv-override-off'], capture_output=True, text=True, timeout=30)
    sys.stdout.write(spo_off.stdout); sys.stderr.write(spo_off.stderr)
    # 计算程序查出包预编库的非对齐闸（#496085）：库根环境变量进程级，单独起一个进程
    csl2 = run('test-cs-libpack', original, args=('--cs-libpack',))
    sys.stdout.write(csl2.stdout); sys.stderr.write(csl2.stderr)
    # 结果合并开关关闭态（debug.s2a.nvk_alias=0）：开关在进程内只读一次，单独起一个进程
    off = run('test-alias-off', original, args=('--alias-off',))
    sys.stdout.write(off.stdout)
    sys.stderr.write(off.stderr)
    # 事实复用放宽关闭态（debug.s2a.nvk_fact_wide=0）：同上，开关在进程内只读一次，单独起一个进程
    fact_off = run('test-fact-wide-off', original, args=('--fact-wide-off',))
    sys.stdout.write(fact_off.stdout)
    sys.stderr.write(fact_off.stderr)
    # 生产缺省档单独起进程，由用例独立断言属性未设时启用
    fact_default = run('test-fact-wide-default', original, args=('--fact-wide-default',))
    sys.stdout.write(fact_default.stdout)
    sys.stderr.write(fact_default.stderr)
    with tempfile.TemporaryDirectory(prefix='compute-warm-', dir=out) as td:
        warm_dir = Path(td) / 'manifest'; warm_dir.mkdir()
        cache_on = Path(td) / 'cache-on'; cache_on.mkdir()
        cache_off = Path(td) / 'cache-off'; cache_off.mkdir()
        env = dict(os.environ, S2A_PW_TEST_DIR=str(warm_dir), S2A_DIRECT_CACHE_DIR=str(cache_on))
        env.pop('S2A_COMPUTE_WARM', None)
        on = run('test-compute-warm', original, args=('--compute-warm',), env=env)
        sys.stdout.write(on.stdout); sys.stderr.write(on.stderr)
        env.update(S2A_COMPUTE_WARM='0', S2A_DIRECT_CACHE_DIR=str(cache_off))
        cs_off = run('test-compute-warm-off', original, args=('--compute-warm-off',), env=env)
        sys.stdout.write(cs_off.stdout); sys.stderr.write(cs_off.stderr)
    with tempfile.TemporaryDirectory(prefix='compute-peek-', dir=out) as td:   # 首遇推演·计算：上一局存进跨局缓存，下一局推演后台取
        (Path(td) / 'manifest').mkdir(); (Path(td) / 'cache').mkdir()
        env = dict(os.environ, S2A_PW_TEST_DIR=str(Path(td) / 'manifest'), S2A_DIRECT_CACHE_DIR=str(Path(td) / 'cache'))
        env.pop('S2A_COMPUTE_WARM', None)
        cpeek = run('test-compute-peek', original, args=('--compute-peek',), env=env)
        sys.stdout.write(cpeek.stdout); sys.stderr.write(cpeek.stderr)
    return (result.returncode or live_rc or gsl.returncode or spo.returncode or spo_off.returncode or lfact.returncode or lfact_off.returncode or csl2.returncode or off.returncode or fact_off.returncode or
            fact_default.returncode or on.returncode or cs_off.returncode or cpeek.returncode)

if __name__ == '__main__':
    raise SystemExit(main())
