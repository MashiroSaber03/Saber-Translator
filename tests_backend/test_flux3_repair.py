from contextlib import contextmanager
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from src.backend_v2.dispatch import dispatch
from src.backend_v2.jobs.repository import AttemptFenced
from src.core.inpainting import inpaint_bubbles, repair_image
from src.interfaces import flux3_child, flux3_interface


def test_flux3_generates_once_and_pastes_only_the_final_page_mask(monkeypatch):
    shape = 13, 19
    source = np.arange(np.prod(shape) * 3, dtype=np.uint8).reshape(*shape, 3)
    precise = np.zeros(shape, dtype=np.uint8)
    precise[1:5, 2:8] = 255
    precise[7:11, 12:17] = 255
    manual = np.full(shape, 127, dtype=np.uint8)
    manual[1, 2] = 0       # A previous repair must remain intact.
    manual[12, 18] = 255   # Manually selected outside both text boxes.
    expected = precise.copy()
    expected[1, 2] = 0
    expected[12, 18] = 255
    seen = []

    def check_active():
        pass

    def generate(image, *, check_active):
        seen.append((np.array(image), check_active))
        generated = source.copy()
        generated[expected != 0] = (21, 66, 204)
        return Image.fromarray(generated)

    monkeypatch.setattr(flux3_interface, "generate_flux3_background", generate)
    with Image.fromarray(source) as image, inpaint_bubbles(
        image, [(2, 1, 8, 5), (12, 7, 17, 11)], method="flux3",
        precise_mask=precise, user_mask=manual, regional_inpainting=True,
        check_active=check_active,
    ) as result:
        actual = np.asarray(result)
        assert len(seen) == 1
        reference, checker = seen[0]
        assert checker is check_active
        np.testing.assert_array_equal(reference, source)
        np.testing.assert_array_equal(actual[expected == 0], source[expected == 0])
        assert np.all(actual[expected != 0] == (21, 66, 204))


@pytest.mark.parametrize("size", [(2, 1), (1, 12), (12, 1), (16, 12)])
def test_flux3_references_original_and_pastes_into_current_base(monkeypatch, size):
    target = (size[0] - 1, size[1] - 1)

    def generate(image, *, check_active):
        assert image is original
        generated = Image.new("RGB", image.size, "black")
        generated.putpixel(target, (0, 128, 0))
        return generated

    monkeypatch.setattr(flux3_interface, "generate_flux3_background", generate)
    with (
        Image.new("RGB", size, "white") as original,
        Image.new("RGB", original.size, "black") as base,
        Image.new("L", original.size) as mask,
    ):
        mask.putpixel(target, 255)
        with repair_image(base, mask, "flux3", reference_image=original) as result:
            assert result.getpixel((0, 0)) == (0, 0, 0)
            assert result.getpixel(target) == (0, 128, 0)


def test_flux3_blends_color_without_reusing_removed_ink(monkeypatch):
    y, x = np.indices((36, 48))
    texture = 30 + (x + 2 * y) % 17
    predicted = np.stack((texture, texture + 10, texture + 30), axis=2).astype(np.uint8)
    offset = np.array([9, 5, -4])
    expected = (predicted + offset).astype(np.uint8)
    selected = np.zeros(texture.shape, dtype=np.uint8)
    selected[:24, 7:26] = 255
    selected[26:32, 38:44] = 255
    base = expected.copy()
    base[selected != 0] = 0

    monkeypatch.setattr(
        flux3_interface, "generate_flux3_background",
        lambda _image, **_kwargs: Image.fromarray(predicted),
    )
    with Image.fromarray(base) as source, Image.fromarray(selected) as mask, repair_image(source, mask, "flux3") as result:
        actual = np.asarray(result)
        np.testing.assert_array_equal(actual[selected == 0], base[selected == 0])
        np.testing.assert_allclose(actual[selected != 0], expected[selected != 0], atol=1)


def test_empty_selection_skips_flux3_loading(monkeypatch):
    def unexpected(_image, **_kwargs):
        raise AssertionError("FLUX.3 must not load for an empty mask")

    monkeypatch.setattr(flux3_interface, "generate_flux3_background", unexpected)
    with Image.new("RGB", (17, 19), "white") as image, Image.new("L", image.size) as mask:
        with repair_image(image, mask, "flux3") as result:
            assert result.tobytes() == image.tobytes()


def test_flux3_cancellation_stops_the_owned_inference_process(tmp_path, monkeypatch):
    started = tmp_path / "sampling-started"
    child_script = (
        "from pathlib import Path\n"
        "import sys, time\n"
        "Path(sys.argv[1]).touch()\n"
        "time.sleep(10)\n"
    )
    monkeypatch.setattr(flux3_interface, "require_local_models", lambda _models: None)
    monkeypatch.setattr(
        flux3_interface, "application_command",
        lambda: [sys.executable, "-c", child_script, str(started)],
    )
    processes = []
    owned_process = flux3_interface.owned_process

    @contextmanager
    def capture_process(command, **kwargs):
        with owned_process(command, **kwargs) as process:
            processes.append(process)
            yield process

    def check_active():
        if started.exists():
            assert processes[0].poll() is None
            raise AttemptFenced("inference cancelled")

    monkeypatch.setattr(flux3_interface, "owned_process", capture_process)
    with Image.new("RGB", (2, 2)) as image, pytest.raises(AttemptFenced, match="inference cancelled"):
        flux3_interface.generate_flux3_background(image, check_active=check_active)
    assert len(processes) == 1 and processes[0].poll() is not None


def test_flux3_prompt_cache_preserves_conditioning_and_follows_weights(tmp_path, monkeypatch):
    encoder = tmp_path / flux3_child.TEXT_ENCODER
    encoder.write_bytes(b"weights")
    calls = []

    def encode(_clip, prompt):
        calls.append(prompt)
        return ([[torch.tensor([1.5, 2.5]), {"pooled_output": None}]],)

    nodes = SimpleNamespace(
        CLIPTextEncode=lambda: SimpleNamespace(encode=encode),
    )
    monkeypatch.setattr(flux3_child, "load_text_encoder", lambda *_: object())
    stored, cached = flux3_child.encode_prompt(tmp_path, "cpu", torch, nodes)
    assert not cached
    loaded, cached = flux3_child.encode_prompt(tmp_path, "cpu", torch, nodes)
    assert cached and len(calls) == 1
    assert torch.equal(stored[0][0], loaded[0][0]) and stored[0][1] == loaded[0][1]

    encoder.write_bytes(b"updated weights")
    _, cached = flux3_child.encode_prompt(tmp_path, "cpu", torch, nodes)
    assert not cached and len(calls) == 2


def test_flux3_uses_cpu_torch_without_querying_cuda():
    cpu = SimpleNamespace(version=SimpleNamespace(cuda=None), device=torch.device)
    assert flux3_child.inference_device(cpu) == torch.device("cpu")


@pytest.mark.parametrize(("version", "available"), [("12.8", True), ("13.0", False)])
def test_flux3_gpu_requires_a_working_cu130_build(version, available):
    gpu = SimpleNamespace(
        version=SimpleNamespace(cuda=version),
        cuda=SimpleNamespace(is_available=lambda: available),
    )
    with pytest.raises(RuntimeError, match="CUDA 13.0"):
        flux3_child.inference_device(gpu)


def test_flux3_uses_the_current_device_in_sabers_cu130_build():
    gpu = SimpleNamespace(
        version=SimpleNamespace(cuda="13.0"),
        cuda=SimpleNamespace(is_available=lambda: True, current_device=lambda: 1),
        device=torch.device,
    )
    assert flux3_child.inference_device(gpu) == torch.device("cuda:1")


def test_flux3_child_reports_a_failure_to_the_worker(tmp_path, monkeypatch, caplog):
    def fail(directory):
        assert directory == tmp_path
        raise RuntimeError("test FLUX.3 pipeline failure")

    monkeypatch.setattr(flux3_child, "run_page", fail)
    assert dispatch(["--role", "flux3", "--flux3-work-dir", str(tmp_path)]) == 1
    assert "test FLUX.3 pipeline failure" in caplog.text
