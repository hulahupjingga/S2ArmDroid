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
        subprocess.run(["tar", "-xzf", args.payload, "-C", tmp, "tool/s2a"], check=True)
        staged = Path(tmp) / "tool/s2a"
        # These two files are generated from the current compiler identity and
        # source commit, not tracked source files. Always include them so the
        # existing environment can be manually synchronized with this APK.
        generated = [
            "Binaries/Android/engine/identity.json",
            "Binaries/Android/engine/engine.json",
        ]
        for rel in generated:
            src = staged / rel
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

        copied, deleted, skipped = [], [], []
        for status, rel in changes:
            if not any(rel == root or rel.startswith(root + "/") for root in ROOTS):
                continue
            installed = Path("tool/s2a") / rel
            if status == "D":
                deleted.append(installed.as_posix())
                continue
            src = staged / rel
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

    (out / "CHANGED_FILES.txt").write_text("\n".join(sorted(copied)) + ("\n" if copied else ""))
    (out / "DELETIONS.txt").write_text("\n".join(sorted(deleted)) + ("\n" if deleted else ""))
    (out / "SKIPPED.txt").write_text("\n".join(sorted(skipped)) + ("\n" if skipped else ""))
    (out / "README.txt").write_text(
        "Manual source-file delta only. Merge the contents of files/ into the app's existing pack-env directory, preserving paths.\n"
        "Apply DELETIONS.txt manually by removing those relative paths from pack-env.\n"
        "This delta covers tracked source files archived under tool/s2a. It does not claim to include generated rootfs,\n"
        "prebuilt binaries, fonts, or other build outputs whose source-to-output dependency is not one-to-one.\n"
        "Do not use this delta to initialize a missing pack-env; a complete base environment is required.\n"
    )
    print(f"delta files: {len(copied)}, deletions: {len(deleted)}, skipped: {len(skipped)}")

if __name__ == "__main__":
    main()
