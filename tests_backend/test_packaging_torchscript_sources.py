import pathlib
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


class PackagingTorchscriptSourceTests(unittest.TestCase):
    def test_app_spec_collects_litelama_and_kornia_sources_for_torchscript(self) -> None:
        spec_text = (REPO_ROOT / "app.spec").read_text(encoding="utf-8")

        self.assertIn("module_collection_mode", spec_text)
        self.assertIn("'litelama': 'pyz+py'", spec_text)
        self.assertIn("'kornia': 'pyz+py'", spec_text)

    def test_runtime_requirements_share_model_dependencies_without_build_tools(self) -> None:
        cpu_text = (REPO_ROOT / "requirements-cpu.txt").read_text(encoding="utf-8")
        gpu_text = (REPO_ROOT / "requirements-gpu.txt").read_text(encoding="utf-8")
        common_text = (REPO_ROOT / "requirements-common.txt").read_text(encoding="utf-8")

        self.assertIn("torch==2.11.0", cpu_text)
        self.assertIn("torchvision==0.26.0", cpu_text)
        requirements = {line.partition("#")[0].strip() for line in common_text.splitlines()}
        for dependency in (
            "kornia==0.8.2",
            "comfy-kitchen==0.2.37", "comfy-aimdo==0.5.6", "gguf==0.19.0", "torchsde==0.2.6",
            "aiohttp>=3.11.8", "av>=17.0.0", "simpleeval>=1.0.0", "blake3>=1.0.0",
        ):
            self.assertIn(dependency, requirements)
        self.assertRegex(
            common_text,
            r"(?m)^litelama @ https://github\.com/novitalabs/litelama/archive/"
            r"6b9441248a25c48b58a98a7384853617349a5916\.zip#sha256=[0-9a-f]{64}$",
        )
        for manifest in (cpu_text, gpu_text):
            self.assertIn("-r requirements-common.txt", manifest)
        for manifest in (cpu_text, gpu_text, common_text):
            self.assertNotIn("pyinstaller", manifest.lower())

    def test_release_workflow_verifies_torchscript_source_files_in_bundle(self) -> None:
        workflow_text = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")

        self.assertIn("PYTHON_VERSION: '3.12'", workflow_text)
        self.assertIn('python -m pip install "pyinstaller==6.19.0"', workflow_text)
        self.assertIn("python -m PyInstaller app.spec", workflow_text)
        self.assertIn("Verify TorchScript source files", workflow_text)
        self.assertIn("dist\\Saber-Translator\\_internal\\litelama\\litelama.py", workflow_text)
        self.assertIn("dist\\Saber-Translator\\_internal\\kornia\\geometry\\epipolar\\_metrics.py", workflow_text)
        self.assertIn("TORCH_VARIANT: ${{ matrix.variant == 'gpu' && 'cu130' || 'cpu' }}", workflow_text)
        self.assertIn('"torch==2.11.0+$env:TORCH_VARIANT"', workflow_text)
        self.assertIn('"torchvision==0.26.0+$env:TORCH_VARIANT"', workflow_text)
        self.assertIn('"https://download.pytorch.org/whl/$env:TORCH_VARIANT"', workflow_text)


if __name__ == "__main__":
    unittest.main()
