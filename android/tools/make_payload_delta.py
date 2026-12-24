#!/usr/bin/env python3
"""Create a manual source-file delta for the S2ArmDroid payload tree.

The payload embeds the Git archive roots under tool/s2a/. This emits only
changed tracked files from those roots, preserving their installed paths.
Deletions are listed separately because copying files cannot remove old ones.
Generated files outside the Git archive are deliberately not guessed.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOTS = ("pack", "runtime", "android", "tools", "launchers", "graphics", "translator", "services")

def git(*args):
    return subprocess.check_output(["git", *args], text=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="base commit (usually github.event.before)")
    ap.add_argument("--head", required=True, help="payload source commit")
    ap.add_argument("--payload", required=True, help="built payload.pkg")
    ap.add_argument("--out", required=True, help="delta output directory")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    files_root = out / "files"
    files_root.mkdir(parents=True)

    # The tar contains rootfs/, tool/, s2a-fonts/. We need the embedded
    # source tree only to select current versions of changed archived files.
    import tempfile
    with tempfile.TemporaryDirectory(prefix="s2a-payload-delta-") as tmp:
        subprocess.run(["tar", "-xzf", args.payload, "-C", tmp], check=True)
        staged = Path(tmp)
        # These two files are generated from the current compiler identity and
        # source commit, not tracked source files. Always include them so the
        # existing environment can be manually synchronized with this APK.
        generated = [
            "Binaries/Android/engine/identity.json",
            "Binaries/Android/engine/engine.json",
        ]
        for rel in generated:
            src = staged / "tool/s2a" / rel
            if not src.is_file():
                raise SystemExit(f"built payload is missing required generated metadata: {rel}")
            dst = files_root / "tool/s2a" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        raw = git("diff", "--name-status", "-z", "--find-renames", args.base, args.head, "--", *ROOTS)
        fields = raw.split("\0")
        changes = []
        i = 0
        while i < len(fields) and fields[i]:
            status = fields[i]; i += 1
            if status.startswith(("R", "C")):
                old, new = fields[i], fields[i + 1]; i += 2
                changes.append(("D", old))
                changes.append(("M", new))
            else:
                path = fields[i]; i += 1
                changes.append((status[0], path))

        copied = ["tool/s2a/" + rel for rel in generated]
        deleted, skipped, unmapped = [], [], []
        for status, rel in changes:
            if not any(rel == root or rel.startswith(root + "/") for root in ROOTS):
                continue
            installed = Path("tool/s2a") / rel
            if status == "D":
                deleted.append(installed.as_posix())
                continue
            src = staged / "tool/s2a" / rel
            dst = files_root / installed
            if not src.is_file() and not src.is_symlink():
                skipped.append(rel)
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_symlink():
                os.symlink(os.readlink(src), dst)
            else:
                shutil.copy2(src, dst)
            copied.append(installed.as_posix())

        # Generated payload outputs are not represented by ordinary Git
        # archive paths. Map known build inputs to their exact output subtree.
        derived = []
        for status, rel in changes:
            if rel.startswith("android/builder/execld/"):
                derived += ["rootfs/usr/lib/s2a"]
            if rel.startswith("android/builder/shmredirect/"):
                derived += ["tool/lib"]
            if rel.startswith("android/builder/prebuilt_vklib") or rel.startswith("graphics/tools/direct/vklib/"):
                derived += ["tool/s2a/Binaries/Prepare/dsh_vklib"]
            if rel.startswith("android/builder/prebuilt_host") or rel.startswith("android/builder/hostguest/"):
                derived += ["tool/s2a/Binaries/Prepare/host"]
            if rel.startswith("android/builder/prebuilt_tools"):
                derived += ["tool/s2a/Binaries/Prepare/Tzdata", "tool/s2a/Binaries/Prepare/romfs"]
            if rel.startswith("runtime/rewriter/"):
                derived += ["tool/s2a/Binaries/Prepare/rewriter"]
            if rel.startswith("pack/fonts/"):
                derived += ["s2a-fonts"]
            if rel == "android/builder/inputs.lock":
                derived += ["rootfs", "tool/toolchain/dotnet"]
            if rel.startswith("android/builder/build_payload_bin"):
                derived += ["tool/nx_unpack", "tool/bin"]
            if rel in ("android/builder/build_payload.sh", "android/builder/fetch_inputs.sh"):
                unmapped.append(rel)

        replacements = []
        for rel in sorted(set(derived)):
            src = staged / rel
            dst = files_root / rel
            if not src.exists():
                deleted.append(rel)
                replacements.append(rel)
                continue
            if src.is_dir():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst, symlinks=True)
                for f in sorted(dst.rglob("*")):
                    if f.is_file() or f.is_symlink():
                        copied.append(f.relative_to(files_root).as_posix())
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                copied.append(rel)
            replacements.append(rel)

    (out / "REPLACE_DIRECTORIES.txt").write_text("\n".join(replacements) + ("\n" if replacements else ""))
    (out / "UNMAPPED_BUILD_INPUTS.txt").write_text("\n".join(sorted(set(unmapped))) + ("\n" if unmapped else ""))
    (out / "CHANGED_FILES.txt").write_text("\n".join(sorted(copied)) + ("\n" if copied else ""))
    (out / "DELETIONS.txt").write_text("\n".join(sorted(deleted)) + ("\n" if deleted else ""))
    (out / "SKIPPED.txt").write_text("\n".join(sorted(skipped)) + ("\n" if skipped else ""))
    (out / "README.txt").write_text(
        "Manual source-file delta only. Merge the contents of files/ into the app's existing pack-env directory, preserving paths.\n"
        "Before copying, remove every directory listed in REPLACE_DIRECTORIES.txt; then merge files/ into pack-env.\n"
        "Also apply DELETIONS.txt by removing those relative paths from pack-env.\n"
        "This delta includes tracked source files plus mapped generated outputs when known build inputs change.\n"
        "Check UNMAPPED_BUILD_INPUTS.txt; any listed builder logic change needs manual generated-output review.\n"
        "Do not use this delta to initialize a missing pack-env; a complete base environment is required.\n"
    )
    print(f"delta files: {len(copied)}, deletions: {len(deleted)}, skipped: {len(skipped)}")

if __name__ == "__main__":
    main()
