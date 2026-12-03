from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import yaml

from src.backend_v2.dispatch import _parser


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_packaged_entrypoint_defaults_to_desktop_shell() -> None:
    defaults = _parser().parse_args([])
    assert defaults.role == "desktop"
    assert defaults.host == "127.0.0.1"


def test_production_spec_uses_only_the_backend_first_entrypoint() -> None:
    spec = (PROJECT_ROOT / "app.spec").read_text(encoding="utf-8")

    assert "'saber_v2.py'" in spec
    assert "name='Saber-Translator'" in spec
    assert "'src.backend_v2.api.entrypoint'" in spec
    assert "'src.backend_v2.worker.entrypoint'" in spec
    assert "'src.backend_v2.launcher.entrypoint'" in spec
    assert "'src.backend_v2.desktop.entrypoint'" in spec
    assert "'PySide6'" not in spec.split("excludes =", 1)[1].split("]", 1)[0]
    assert "'desktop', 'assets'" in spec
    assert "'desktop', 'assets', 'app-icon.ico'" in spec
    assert "console=False" in spec
    assert "hide_console=" not in spec
    assert "'openapi', 'v2.yaml'" in spec
    assert "'src', 'backend_v2', 'static'" in spec
    assert "'src', 'backend_v2', 'resources'" in spec
    assert "'src', 'shared', 'prompt_defaults_factory.json'" in spec
    assert "datas.append((pic_path, 'pic'))" not in spec
    assert "'rapidocr'" in spec
    assert "accelerate" not in spec
    assert "required packaging dependency is missing" in spec
    assert "shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo')" in spec
    assert "os.stat(bundle_plugins_path).st_mode | stat.S_IWRITE" in spec
    assert "'plugin.json'" in spec
    assert "collect_all({pkg}) FAILED" not in spec
    assert "except:" not in spec
    assert "'app.py'" not in spec
    assert "'src.app" not in spec
    assert not (PROJECT_ROOT / "saber_v2.spec").exists()


def test_production_spec_imports_its_dependency_probe() -> None:
    spec = (PROJECT_ROOT / "app.spec").read_text(encoding="utf-8")

    assert "from importlib.util import find_spec" in spec


def test_packaged_interpreter_initializes_standard_streams_as_utf8() -> None:
    tree = ast.parse((PROJECT_ROOT / "app.spec").read_text(encoding="utf-8"))
    executable = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "EXE"
    )

    assert ("X utf8", None, "OPTION") in ast.literal_eval(executable.args[2])


def test_production_spec_does_not_bundle_foreign_windows_icu() -> None:
    spec = (PROJECT_ROOT / "app.spec").read_text(encoding="utf-8")

    assert "os.path.basename(entry[0]).lower() != 'icuuc.dll'" in spec


def test_production_spec_has_no_missing_project_hidden_imports() -> None:
    spec_path = PROJECT_ROOT / "app.spec"
    tree = ast.parse(spec_path.read_text(encoding="utf-8"), filename=str(spec_path))
    hidden_imports: set[str] = set()

    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.AugAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "hiddenimports"
            and isinstance(node.value, ast.List)
        ):
            continue
        hidden_imports.update(
            element.value
            for element in node.value.elts
            if isinstance(element, ast.Constant)
            and isinstance(element.value, str)
            and (element.value == "src" or element.value.startswith("src."))
        )

    missing = []
    for module_name in sorted(hidden_imports):
        module_path = PROJECT_ROOT.joinpath(*module_name.split("."))
        if not module_path.is_dir() and not module_path.with_suffix(".py").is_file():
            missing.append(module_name)

    assert missing == []


def test_production_spec_lists_only_current_ctd_runtime_modules() -> None:
    spec = (PROJECT_ROOT / "app.spec").read_text(encoding="utf-8")

    for module_name in (
        "src.interfaces.ctd.basemodel",
        "src.interfaces.ctd.detector",
        "src.interfaces.ctd.utils.db_utils",
        "src.interfaces.ctd.utils.imgproc_utils",
        "src.interfaces.ctd.utils.yolov5_utils",
        "src.interfaces.ctd.yolov5.common",
        "src.interfaces.ctd.yolov5.yolo",
    ):
        assert repr(module_name) in spec
    assert "完整 - 包含所有子模块" not in spec


def test_release_workflow_builds_the_triggering_revision() -> None:
    workflow = (PROJECT_ROOT / ".github" / "workflows" / "release.yml").read_text(
        encoding="utf-8"
    )

    assert "github.event.inputs.branch" not in workflow
    assert "default: 'release'" not in workflow
    # The guard creates/verifies the tag at github.sha before creating the release.
    assert "prepare_release.cjs" in workflow
    assert "if: steps.release_target.outputs.create_release == 'true'" in workflow
    assert "EVENT_NAME: ${{ github.event_name }}" in workflow
    assert "MANIFEST_VERSION=$(python" in workflow
    assert '"$VERSION" != "$MANIFEST_VERSION"' in workflow
    assert "contract_sql(STORAGE_VERSION)" in workflow
    assert "prerelease: false" in workflow
    assert "git status --porcelain -- src/backend_v2/static/vue" in workflow
    assert "python -m pytest tests_backend -q" in workflow
    assert "npm test" in workflow
    assert "npm run lint:ui:audit" in workflow
    assert 'echo "Build result: ${{ needs.build.result }}"' in workflow
    assert 'if [ "${{ needs.build.result }}" = "success" ]; then' in workflow


def test_validation_builds_both_packages_without_publishing() -> None:
    workflow = yaml.load(
        (PROJECT_ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    assert workflow["on"]["push"] == {"tags": ["v*"]}
    assert workflow["on"]["pull_request"]["branches"] == ["dev"]
    assert workflow["on"]["workflow_dispatch"]["inputs"]["publish"]["default"] == "false"
    prepare = workflow["jobs"]["prepare"]
    release_guard = next(step for step in prepare["steps"] if step.get("id") == "release_target")
    assert release_guard["if"] == "steps.version.outputs.PUBLISH == 'true'"
    build = workflow["jobs"]["build"]
    assert {entry["variant"] for entry in build["strategy"]["matrix"]["include"]} == {"cpu", "gpu"}
    runtime_call = workflow["jobs"]["editor_runtime"]
    assert "if" not in runtime_call
    assert runtime_call["needs"] == "prepare"
    assert runtime_call["with"]["publish"] == "${{ needs.prepare.outputs.publish == 'true' }}"
    assert build["needs"] == ["prepare", "editor_runtime"]
    uploads = [step for step in build["steps"] if "upload_release_assets.py" in step.get("run", "")]
    assert len(uploads) == 2
    assert all("needs.prepare.outputs.publish == 'true'" in step["if"] for step in uploads)
    runtime = yaml.load(
        (PROJECT_ROOT / ".github/workflows/editor-runtime.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    runtime_build, runtime_publish = (runtime["jobs"][key] for key in ("build", "publish"))
    assert set(runtime["on"]) == {"workflow_dispatch", "workflow_call"}
    assert runtime["permissions"]["contents"] == "read"
    assert runtime["env"]["PYTHONUTF8"] == "1"
    assert runtime_publish["needs"] == "build"
    assert "inputs.publish" in runtime_publish["if"]
    assert "github.event_name != 'pull_request'" in runtime_publish["if"]
    artifact = next(step["with"]["name"] for step in runtime_build["steps"]
                    if step.get("uses", "").startswith("actions/upload-artifact@"))
    for job in (runtime_publish, build):
        download = next(step for step in job["steps"] if step.get("uses", "").startswith("actions/download-artifact@"))
        assert download["with"]["name"] == artifact
    assert any("editor_runtime --bundle" in step.get("run", "") for step in build["steps"])
    assert any("cargo test" in step.get("run", "") and "text_overflow" in step["run"] for step in runtime_build["steps"])


def test_docker_publishes_verified_cpu_and_gpu_images_on_dev_push() -> None:
    workflow = yaml.load(
        (PROJECT_ROOT / ".github/workflows/docker.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    assert set(workflow["on"]) == {"push", "pull_request", "workflow_dispatch"}
    assert workflow["on"]["push"] == {"branches": ["dev"]}
    assert workflow["on"]["pull_request"] == {"branches": ["dev"]}
    assert workflow["permissions"] == {"contents": "read"}
    image, publish = (workflow["jobs"][key] for key in ("image", "publish"))
    username = workflow["env"]["DOCKERHUB_USERNAME"]
    repository = workflow["env"]["IMAGE_REPOSITORY"]
    assert repository == f"docker.io/{username}/saber-translator"
    for filename, tag in (("compose.yaml", "dev-cpu"), ("compose.gpu.yaml", "dev-gpu")):
        compose = yaml.safe_load((PROJECT_ROOT / filename).read_text(encoding="utf-8"))
        assert compose["services"]["saber"]["image"] == f"{repository}:${{SABER_IMAGE_TAG:-{tag}}}"
    for job in (image, publish):
        login = next(step for step in job["steps"] if step.get("uses", "").startswith("docker/login-action@"))
        assert login["with"] == {
            "username": "${{ env.DOCKERHUB_USERNAME }}",
            "password": "${{ secrets.DOCKERHUB_TOKEN }}",
        }
    assert image["strategy"]["matrix"]["include"] == [
        {"torch": "cpu", "variant": "cpu"},
        {"torch": "cu130", "variant": "gpu"},
    ]
    assert publish["needs"] == "image"
    assert publish["if"] == "github.event_name == 'push' && github.repository == 'MashiroSaber03/Saber-Translator'"
    for step in image["steps"][-2:]:
        assert step["if"] == publish["if"]
    assert 'docker push "$versioned"' in image["steps"][-1]["run"]
    assert "imagetools create" in publish["steps"][-1]["run"]


def test_direct_runtime_dependencies_are_declared() -> None:
    direct_dependencies = {
        "fonttools": "fontTools",
        "img2pdf": "img2pdf",
        "numpy": "numpy",
        "packaging": "packaging",
        "reportlab": "reportlab",
    }
    requirements = {
        line.strip().split("#", 1)[0].strip().lower()
        for line in (PROJECT_ROOT / "requirements-common.txt").read_text(encoding="utf-8").splitlines()
    }
    assert direct_dependencies.keys() <= requirements

    for import_name in direct_dependencies.values():
        assert importlib.util.find_spec(import_name) is not None


def test_manga_ocr_is_pinned_to_the_transformers_5_compatible_release() -> None:
    requirements = {
        line.strip().split("#", 1)[0].strip().lower()
        for line in (PROJECT_ROOT / "requirements-common.txt").read_text(encoding="utf-8").splitlines()
    }
    assert "manga-ocr==0.1.16" in requirements
    assert "transformers==5.17.0" in requirements
