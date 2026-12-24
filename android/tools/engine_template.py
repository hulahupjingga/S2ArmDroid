#!/usr/bin/env python3
"""构建通用 S2Arm 安卓 App（每个引擎提交编一次，在构建机 / 发版时跑；玩家电脑不跑）。

  engine_template.py --out <引擎目录> --payload-dir <build_payload.sh 的输出目录>
  engine_template.py --out <引擎目录> --without-payload      # 只给内部一次性测试包

从已提交源码导出构建树，同一后端（macOS 宿主原生 / Linux docker）、nativeMode=game 正式构建，不带任何游戏
（不给游戏目录：包名 org.s2arm.android，没有 assets/game），核游戏运行时链接报告、verify-apk.py、优化参数。
Gradle 正式构建用的是构建机本地钥，这里按条目重写一遍 ZIP（apk_assemble.unsigned_copy：去掉签名块与 META-INF 签名文件，
原生库按 16 KB、其余不压缩条目按 4 字节对齐），出只含 ZIP 数据、从没签过名的 APK，发版时用发版钥（apk_sign.py sign_file）签。

输出 <引擎目录>/：
  universal-unsigned.apk  通用 App（未签名），发版签成 S2Arm-android.apk
  identity.json           App 里直连编译器的构建身份（同一次构建的 --direct-identity）；随启动器发（<引擎>/Binaries/Android/engine/），
                          出包时直连描述符绑它（pack/targets/android/package.py）
--payload-dir：手机出包环境包的戳记与清单（payload-stamp、manifest.json）打进 APK 的 assets/payload/（app/build.gradle 的
  -Ps2arm.payloadDir，App 解包前按它核环境包）。必给：对外发的 APK 不带它，玩家点「在手机上出包」只会失败，所以缺了判红、不出 APK。
  只有内部一次性测试包（不对外发）显式给 --without-payload 才不带，构建时打黄提醒。环境包里的 identity.json 要与本 APK
  同一份直连身份：先出身份（android/host/build.sh --direct-identity），再出环境包，最后带 --payload-dir 构建本 APK。
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from pack.targets.android import package as pkg   # noqa: E402
import apk_assemble   # noqa: E402
import axml   # noqa: E402

PACKAGE = 'org.s2arm.android'
APK_NAME = 'universal-unsigned.apk'
SIGNING_BLOCK_MAGIC = b'APK Sig Block 42'


def check_universal(apk):
    """通用 App 的三条硬要求，不满足报 ValueError：包名 org.s2arm.android、没有 assets/game/（不带任何游戏）、
    完全没签过名（中央目录前没有签名块、没有 META-INF 签名文件：带了 sign_file 会拒签）。"""
    with zipfile.ZipFile(apk) as z:
        names = z.namelist()
        package = axml.identity(z.read('AndroidManifest.xml'))[0]
    if package != PACKAGE:
        raise ValueError(f'通用 App 包名是 {package}，不是 {PACKAGE}')
    if any(n.startswith('assets/game/') for n in names):
        raise ValueError('通用 App 里带了 assets/game/（不该带任何游戏）')
    signed = [n for n in names if apk_assemble.SIGNATURE_FILE.match(n)]
    if signed:
        raise ValueError(f'通用 App 里还有签名文件：{signed[0]}')
    with open(apk, 'rb') as f:
        data = f.read()
    eocd = data.rfind(b'PK\x05\x06')
    cd_off = int.from_bytes(data[eocd + 16:eocd + 20], 'little') if eocd >= 0 else 0
    if cd_off >= 16 and data[cd_off - 16:cd_off] == SIGNING_BLOCK_MAGIC:
        raise ValueError('通用 App 还带着 APK 签名块')


def build(out, payload_dir=None, variant='release'):
    if variant not in ('release', 'debug'):
        raise ValueError(f'不支持的 Android 构建类型：{variant}')
    out = Path(out).resolve()
    if out.exists():
        raise ValueError(f'{out} 已存在；换一个目录')
    env = pkg.build_environment(os.environ)
    with tempfile.TemporaryDirectory(prefix='.android-engine-', dir=pkg.build_parent(out.parent)) as tmp:
        src = Path(tmp) / 'src'
        pkg.export_sources(src, env)
        # The Docker backend mounts only the exported source tree at /src. Stage
        # the two small payload metadata files inside that tree so Gradle can
        # read them in both Docker and host builds; payload.pkg itself is
        # downloaded by the app and must not be embedded in the APK.
        payload_root = None
        if payload_dir:
            supplied_payload = Path(payload_dir).resolve()
            for name in ('payload-stamp', 'manifest.json'):
                if not (supplied_payload / name).is_file():
                    raise ValueError(f'手机出包环境目录缺少 {name}：{supplied_payload}')
            payload_root = src / 'build' / 'android-builder'
            payload_root.mkdir(parents=True, exist_ok=True)
            for name in ('payload-stamp', 'manifest.json'):
                shutil.copyfile(supplied_payload / name, payload_root / name)
        backend = pkg.build_backend(env)
        builder = src / ('android/docker/build.sh' if backend == 'docker' else 'android/host/build.sh')
        # Explicitly prepare dependencies in the same cache/backend that will
        # compile the APK. Docker owns /cache, so preparing codec archives on
        # the host would populate a different cache and the offline build would
        # fail to find them. The Docker command also creates the rewriter tree
        # under this exported /src mount; the host backend prepares both locally.
        if backend == 'docker':
            # Pass an explicit cache volume to the Docker backend. The host
            # helper's default volume name differs from the release workflow's
            # shared build volume; keep this aligned with env S2ARM_ANDROID_CACHE.
            subprocess.run(['bash', str(builder), '--prepare-sources'], env=env, check=True)
        else:
            subprocess.run(['bash', str(src / 'android/codecs/build.sh'), '--prepare-sources'],
                           cwd=str(src / 'android'), env=env, check=True)
            rewriter_deps = src / 'build' / 'rewriter-deps'
            subprocess.run([sys.executable, str(src / 'runtime/rewriter/prepare_deps.py'),
                            str(rewriter_deps)], env=env, check=True)
            env['S2A_REWRITER_DEPS'] = str(rewriter_deps)
        subprocess.run(['bash', str(builder), '--direct-identity'], env=env, check=True)
        subprocess.run(['bash', str(builder)], env=env, check=True)
        start_ns = time.time_ns()
        gradle_payload = '/src/build/android-builder' if backend == 'docker' else str(payload_root)
        payload = ['-Ps2arm.payloadDir=' + gradle_payload] if payload_dir else []
        task_variant = variant.capitalize()
        subprocess.run(['bash', str(builder), '-Ps2arm.nativeMode=game', *payload, ':app:clean',
                        f':app:assemble{task_variant}', f':app:lint{task_variant}'], env=env, check=True)
        built = src / pkg.apk_output(variant)
        pkg.verify_game_provider(src, start_ns, built, containerized=backend == 'docker')
        pkg.verify_native_optimized(src, variant, start_ns)
        stage = Path(tmp) / 'engine'
        stage.mkdir()
        apk = stage / APK_NAME
        apk_assemble.unsigned_copy(built, apk)
        check_universal(apk)
        subprocess.run([sys.executable, str(src / 'android/verify-apk.py'), str(apk)], env=env, check=True)   # 16 KB 对齐在去签名重写之后核
        shutil.copyfile(src / 'build/android-direct/identity.json', stage / 'identity.json')
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(stage), str(out))
    return dict(apk=str(out / APK_NAME), identity=str(out / 'identity.json'), apkSha256=apk_assemble.sha256(out / APK_NAME))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--out', required=True)
    p.add_argument('--variant', choices=('release', 'debug'), default='release', help='Android build variant (default: release)')
    g = p.add_mutually_exclusive_group()
    g.add_argument('--payload-dir', help='build_payload.sh 的输出目录（payload-stamp + manifest.json）；对外发的 APK 必给')
    g.add_argument('--without-payload', action='store_true', help='内部一次性测试包：不带手机出包环境（这样的 APK 不得对外发）')
    a = p.parse_args()
    if not a.payload_dir and not a.without_payload:
        print('【红】没给 --payload-dir：对外发的 APK 必须带手机出包环境（先跑 android/builder/build_payload.sh）；'
              '内部一次性测试包才显式给 --without-payload', file=sys.stderr)
        return 2
    if a.without_payload:
        print('【黄】--without-payload：这个 APK 不带手机出包环境，只能内部测试用，不得对外发', file=sys.stderr)
    try:
        doc = build(a.out, a.payload_dir, a.variant)
    except subprocess.CalledProcessError as error:
        print(f'【红】通用 App 构建步骤失败，退出码 {error.returncode}', file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        print('【红】通用 App 构建失败：' + str(error), file=sys.stderr)
        return 1
    print(json.dumps(doc, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
