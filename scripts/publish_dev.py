"""Prepare the Windows runtime before optionally pushing the checked dev commit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from zipfile import BadZipFile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_editor import source_fingerprint
from src.backend_v2.editor_runtime import (
    LEGACY_REPOSITORY, RUNTIME_REPOSITORY, download_runtime_bundle, unpack_runtime_bundle,
)


def git_output(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def run(*args: str) -> None:
    subprocess.run(args, cwd=ROOT, check=True)


def publish_runtime(commit: str, build: str) -> None:
    origin = git_output("remote", "get-url", "--push", "origin").removesuffix(".git")
    if origin not in {f"git@github.com:{LEGACY_REPOSITORY}", f"https://github.com/{LEGACY_REPOSITORY}"}:
        raise ValueError("构建缺失内核时，origin 必须指向 Saber-Translator 的官方仓库")
    if not shutil.which("gh"):
        raise ValueError("请安装 GitHub CLI 并登录有内核仓库 Actions 写入权限的账户")
    run("gh", "auth", "status", "--hostname", "github.com")
    run("git", "push", "--no-follow-tags", "origin", f"{commit}:refs/tags/editor-source-{commit}")
    result = subprocess.run(
        ["gh", "api", f"repos/{RUNTIME_REPOSITORY}/actions/workflows/publish.yml/dispatches",
         "--method", "POST", "--header", "X-GitHub-Api-Version: 2026-03-10", "--input", "-"],
        cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True, encoding="utf-8",
        input=json.dumps({
            "ref": "main",
            "inputs": {"source_commit": commit, "fingerprint": build},
            "return_run_details": True,
        }),
    )
    workflow = json.loads(result.stdout)
    print(f"正在构建并发布编辑内核 {build}\n{workflow['html_url']}", flush=True)
    run("gh", "run", "watch", str(workflow["workflow_run_id"]), "--repo", RUNTIME_REPOSITORY,
        "--exit-status", "--interval", "10")


def verify_public_runtime(build: str, directory: Path) -> None:
    archive = download_runtime_bundle(build, directory)
    unpack_runtime_bundle(archive, directory / "unpacked", build)


def prepare_dev(*, push: bool) -> None:
    if git_output("branch", "--show-current") != "dev" or git_output("status", "--porcelain"):
        raise ValueError("请先在干净的 dev 工作区提交待发布的变更")
    commit = git_output("rev-parse", "refs/heads/dev")
    build = source_fingerprint(ROOT)
    manifest = json.loads(git_output("show", f"{commit}:editor-runtime.json"))
    if not isinstance(manifest, dict) or manifest.get("build") != build:
        raise ValueError("源码指纹已变化，请执行 scripts/build_editor.py --pin 并提交 editor-runtime.json")
    with TemporaryDirectory(prefix="saber-dev-runtime-") as directory:
        temporary = Path(directory)
        try:
            verify_public_runtime(build, temporary)
        except HTTPError as error:
            if error.code != 404:
                raise
            publish_runtime(commit, build)
            verify_public_runtime(build, temporary)
    print(f"编辑内核 {build} 的公开 ZIP、SHA-256 和文件清单校验通过", flush=True)
    if push:
        run("git", "push", "--no-follow-tags", "origin", f"{commit}:refs/heads/dev")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--push", action="store_true", help="Push the verified commit to origin/dev")
    args = parser.parse_args()
    try:
        prepare_dev(push=args.push)
    except (OSError, ValueError, RuntimeError, BadZipFile, subprocess.CalledProcessError) as error:
        raise SystemExit(f"dev 发布准备失败：{error}") from None


if __name__ == "__main__":
    main()
