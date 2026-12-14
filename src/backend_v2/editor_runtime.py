"""Prepare the source checkout's pinned editor binaries before starting children."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from src.backend_v2.paths import project_root


WEB_ROOT = Path("src/backend_v2/static/photocraft")
STAMP = Path("native/editor-runtime.json")
WINDOWS_EDITOR = Path("native/saber-editor.exe")
NATIVE_EDITOR = WINDOWS_EDITOR if os.name == "nt" else WINDOWS_EDITOR.with_suffix("")
RUNTIME_REPOSITORY = "MashiroSaber03/Saber-Translator-Runtimes"
LEGACY_REPOSITORY = "MashiroSaber03/Saber-Translator"
NOTICE_FILES = (
    "LICENSE-MIT", "LICENSE-APACHE", "NOTICE", "ATTRIBUTION.md", "UPSTREAM.json",
    "assets/fonts/OFL-Inter.txt", "assets/fonts/OFL-JetBrainsMono.txt",
    "assets/icons/LICENSE-lucide.txt", "assets/icons/LICENSE-symmetry-axes.txt",
    "assets/icons/LICENSE-noun-magnetic-lasso.txt", "assets/dict/LICENSE-SCOWL.txt",
    "assets/app-icon/LICENSE.txt", "crates/ui-egui/src/LICENSE-solarized.txt",
    "crates/algo/data/LICENSE-libfacedetection.txt", "craft-i18n.rev",
    "assets/craft-i18n/LICENSE-MIT", "assets/craft-i18n/LICENSE-APACHE", "assets/craft-i18n/ATTRIBUTION.md",
)


def require_windows_x64() -> None:
    system, machine = platform.system(), platform.machine().lower()
    if system != "Windows" or machine not in {"amd64", "x86_64"}:
        raise RuntimeError("当前预编译编辑内核支持 Windows x64；其他平台请使用 scripts/build_editor.py 构建")


def runtime_files(root: Path | ZipFile | None = None, *, native: Path | None = None) -> tuple[Path, ...]:
    # wasm-bindgen imports inline JS under a build-specific directory. Only ship
    # modules referenced by this build, never stale files from a previous run.
    snippets = set()
    if root is not None:
        script = WEB_ROOT / "photocraft.js"
        glue = root.read(script.as_posix()) if isinstance(root, ZipFile) else (root / script).read_bytes()
        snippets = set(re.findall(rb"""["']\./(snippets/[\w-]+/inline\d+\.js)["']""", glue))
    return (native or NATIVE_EDITOR, *(WEB_ROOT / name for name in (
        "index.html", "host.js", "photocraft.js", "photocraft_bg.wasm",
        "photocraft.d.ts", "photocraft_bg.wasm.d.ts",
    )), *(WEB_ROOT / name.decode("ascii") for name in sorted(snippets)),
            *(Path("native/licenses") / name for name in NOTICE_FILES))


def checksum(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def runtime_stamp(root: Path, build: str, *, native: Path | None = None) -> dict:
    return {"build": build, "files": {
        path.as_posix(): checksum(root / path) for path in runtime_files(root, native=native)
    }}


def runtime_ready(root: Path, build: str, *, native: Path | None = None) -> bool:
    try:
        recorded = json.loads((root / STAMP).read_text("utf-8"))
        return isinstance(recorded, dict) and recorded.get("build") == build and recorded == runtime_stamp(root, build, native=native)
    except (OSError, ValueError):
        return False


def pinned_build(root: Path) -> str:
    build = json.loads((root / "editor-runtime.json").read_text("utf-8"))["build"]
    if not isinstance(build, str) or len(build) != 24 or any(c not in "0123456789abcdef" for c in build):
        raise ValueError("editor-runtime.json 的 build 必须是 24 位源码指纹")
    return build


def bundle_name(build: str) -> str:
    # The published ZIP pairs the Windows program with a platform-independent web editor.
    return f"saber-editor-{build}-windows-x86_64.zip"


def bundle_url(build: str, repository: str = RUNTIME_REPOSITORY) -> str:
    return f"https://github.com/{repository}/releases/download/editor-{build}/{bundle_name(build)}"


def _install(root: Path, staged: Path) -> None:
    """Replace files under the startup lock; commit the stamp last.

    Windows can retain directory handles after a rename. Keep the directories
    in place and back up old files until the complete replacement succeeds.
    """
    backup = staged.parent / "previous"
    installed = []
    try:
        for relative in (*runtime_files(staged), STAMP):
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_file():
                (backup / relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, backup / relative)
            (staged / relative).replace(target)
            installed.append(relative)
    except OSError:
        for relative in reversed(installed):
            if (backup / relative).is_file():
                (backup / relative).replace(root / relative)
            else:
                (root / relative).unlink()
        raise


def _expected_checksum(content: bytes) -> str:
    fields = content.decode("ascii").split()
    if not fields or len(fields[0]) != 64 or any(c not in "0123456789abcdef" for c in fields[0]):
        raise ValueError("编辑内核校验文件无效")
    return fields[0]


def download_runtime_bundle(
    build: str, directory: Path, progress=print, *, repository: str = RUNTIME_REPOSITORY,
) -> Path:
    url = bundle_url(build, repository)
    with urlopen(url + ".sha256", timeout=30) as response:
        sidecar = response.read(1024)
    _expected_checksum(sidecar)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / bundle_name(build)
    with urlopen(url, timeout=30) as response, path.open("wb") as output:
        total = int(response.headers.get("Content-Length", 0))
        received, last_percent = 0, -1
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
            received += len(chunk)
            percent = received * 100 // total if total else 0
            if total and percent // 10 != last_percent // 10:
                progress(f"正在下载编辑内核：{min(percent, 100)}%")
                last_percent = percent
    path.with_suffix(".zip.sha256").write_bytes(sidecar)
    return path


def unpack_runtime_bundle(archive_path: Path, staged: Path, build: str) -> None:
    with archive_path.with_suffix(".zip.sha256").open("rb") as sidecar:
        expected = _expected_checksum(sidecar.read(1024))
    if checksum(archive_path) != expected:
        raise ValueError("编辑内核下载不完整或校验失败")
    with ZipFile(archive_path) as archive:
        entries = archive.infolist()
        names = {item.filename for item in entries}
        if ((WEB_ROOT / "photocraft.js").as_posix() not in names or len(names) != len(entries)
                or sum(item.file_size for item in entries) > 512 * 1024 * 1024
                or names != {path.as_posix() for path in (*runtime_files(archive, native=WINDOWS_EDITOR), STAMP)}):
            raise ValueError("编辑内核包的文件清单不正确")
        archive.extractall(staged, members=entries)
    if not runtime_ready(staged, build, native=WINDOWS_EDITOR):
        raise ValueError("编辑内核包与当前源码不匹配或内容损坏")


def ensure_editor_runtime(
    progress=print, *, root: Path | None = None, bundle: Path | None = None,
) -> None:
    if getattr(sys, "frozen", False):
        return  # Release packages already contain their matching runtime.
    root = (root or project_root()).resolve()
    build = pinned_build(root)
    if bundle is None and runtime_ready(root, build):
        return
    require_windows_x64()
    url = bundle_url(build)
    # Reuse the project's OS lock; different data directories share these binaries.
    from src.storage_migrator.control import DataRootAlreadyLocked, DataRootLock

    try:
        with DataRootLock(root / "native"):
            if bundle is None and runtime_ready(root, build):
                return
            with TemporaryDirectory(prefix=".tmp-editor-", dir=root) as directory:
                temporary = Path(directory)
                if bundle is None:
                    progress("正在准备编辑内核，首次使用或内核更新时需要下载一次…")
                    try:
                        archive_path = download_runtime_bundle(build, temporary, progress)
                    except HTTPError as error:
                        if error.code != 404:
                            raise
                        url = bundle_url(build, LEGACY_REPOSITORY)
                        archive_path = download_runtime_bundle(build, temporary, progress, repository=LEGACY_REPOSITORY)
                else:
                    archive_path = bundle
                staged = temporary / "unpacked"
                unpack_runtime_bundle(archive_path, staged, build)
                progress("编辑内核校验通过，正在安装…")
                _install(root, staged)
            progress("编辑内核已就绪")
    except DataRootAlreadyLocked as error:
        raise RuntimeError("另一个实例正在准备编辑内核，请稍后重新启动") from error
    except (OSError, ValueError, IndexError, BadZipFile) as error:
        if bundle is not None:
            raise RuntimeError(f"编辑内核包安装失败：{error}") from error
        detail = ("当前源码对应的内核包尚未发布，请联系维护者确认该指纹的 ZIP 和校验文件"
                  if isinstance(error, HTTPError) and error.code == 404 else str(error))
        raise RuntimeError(
            f"编辑内核准备失败：{detail}\n请检查网络或项目目录写入权限后重启。"
            f"也可手动下载下列 ZIP 和 .sha256 校验文件，校验后将 ZIP 解压到项目根目录：\n{url}"
        ) from error


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, help="Install a local runtime ZIP and verify its .sha256 sidecar")
    args = parser.parse_args()
    try:
        ensure_editor_runtime(bundle=args.bundle)
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
