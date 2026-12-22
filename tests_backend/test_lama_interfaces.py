from __future__ import annotations

from unittest import mock

import numpy as np
from PIL import Image
import pytest
import torch

from src.interfaces import lama_interface, lama_mpe_interface


@pytest.mark.parametrize("size, expected", [
    ((1200, 1800), (688, 1024)),
    ((512, 8192), (256, 4096)),
    ((8192, 512), (4096, 256)),
])
def test_page_repair_keeps_strip_detail_within_a_square_pixel_budget(monkeypatch, size, expected):
    model = mock.Mock(side_effect=lambda image, mask: torch.ones_like(image))
    inpainter = lama_interface.LamaMangaInpainter()
    inpainter._model = model
    inpainter._device = "cpu"
    monkeypatch.setattr(lama_interface, "_lama_manga_inpainter", inpainter)
    with Image.new("RGB", size) as page, Image.new("L", size, 255) as mask:
        mask.paste(0, (100, 100, 140, 140))
        with lama_interface.clean_image_with_lama(page, mask, "lama_manga") as result:
            assert result.size == size
            assert result.getpixel((100, 100)) == (255, 255, 255)
            assert result.getpixel((99, 100)) == (0, 0, 0)
    model.assert_called_once()
    image, mask_tensor = model.call_args.args
    assert image.shape[-2:] == mask_tensor.shape[-2:] == expected[::-1]
    assert mask_tensor.any()


@pytest.mark.parametrize("disable_resize", [False, True])
def test_manga_routes_masks_and_preserves_original_pixels(monkeypatch, disable_resize):
    class WhiteModel:
        def __call__(self, image, mask):
            assert image.shape[-1] % 8 == image.shape[-2] % 8 == 0
            assert set(mask.unique().tolist()) <= {0.0, 1.0}
            return torch.ones_like(image)

    inpainter = lama_interface.LamaMangaInpainter()
    inpainter._model = WhiteModel()
    inpainter._device = "cpu"
    monkeypatch.setattr(lama_interface, "_lama_manga_inpainter", inpainter)
    source = np.zeros((1031, 67, 3), dtype=np.uint8)
    keep = np.full(source.shape[:2], 255, dtype=np.uint8)
    keep[100:400, 15:50] = 0
    result = lama_interface.clean_image_with_lama(
        Image.fromarray(source), Image.fromarray(keep),
        lama_model="lama_manga", disable_resize=disable_resize,
    )
    actual = np.array(result)
    assert actual.shape == source.shape
    assert np.all(actual[keep == 255] == 0)
    assert np.all(actual[keep == 0] == 255)


def test_manga_missing_weights_does_not_fall_back(monkeypatch, tmp_path):
    monkeypatch.setenv("SABER_MODELS_DIR", str(tmp_path / "models"))
    inpainter = lama_interface.LamaMangaInpainter()
    inpainter.model_path = str(tmp_path / "missing.safetensors")
    monkeypatch.setattr(lama_interface, "_lama_manga_inpainter", inpainter)
    with pytest.raises(FileNotFoundError, match="模型管理"):
        lama_interface.lama_clean_object(
            Image.new("RGB", (8, 8)), Image.new("L", (8, 8), 255),
            lama_model="lama_manga",
        )
    assert inpainter._model is None


def test_lama_mpe_preserves_unmasked_pixels_and_original_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class WhiteModel:
        def __call__(self, image, _mask):
            return torch.ones_like(image)

    monkeypatch.setattr(lama_mpe_interface.LamaMPEInpainter, "_loaded", True)
    monkeypatch.setattr(
        lama_mpe_interface.LamaMPEInpainter,
        "_model",
        WhiteModel(),
    )
    monkeypatch.setattr(lama_mpe_interface.LamaMPEInpainter, "_device", "cpu")
    image = np.zeros((5, 7, 3), dtype=np.uint8)
    mask = np.zeros((5, 7), dtype=np.uint8)
    mask[2, 3] = 255

    result = lama_mpe_interface.LamaMPEInpainter().inpaint(
        image,
        mask,
        disable_resize=True,
    )

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert result[2, 3].tolist() == [255, 255, 255]
    assert np.count_nonzero(result) == 3


def test_lama_mpe_allocation_failure_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingModel:
        def __call__(self, _image, _mask):
            raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(lama_mpe_interface.LamaMPEInpainter, "_loaded", True)
    monkeypatch.setattr(
        lama_mpe_interface.LamaMPEInpainter,
        "_model",
        FailingModel(),
    )
    monkeypatch.setattr(lama_mpe_interface.LamaMPEInpainter, "_device", "cpu")

    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        lama_mpe_interface.LamaMPEInpainter().inpaint(
            np.zeros((8, 8, 3), dtype=np.uint8),
            np.full((8, 8), 255, dtype=np.uint8),
        )


def test_lama_mpe_rejects_non_finite_model_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class NonFiniteModel:
        def __call__(self, image, _mask):
            return torch.full_like(image, float("nan"))

    monkeypatch.setattr(lama_mpe_interface.LamaMPEInpainter, "_loaded", True)
    monkeypatch.setattr(
        lama_mpe_interface.LamaMPEInpainter,
        "_model",
        NonFiniteModel(),
    )
    monkeypatch.setattr(lama_mpe_interface.LamaMPEInpainter, "_device", "cpu")

    with pytest.raises(RuntimeError, match="无效张量"):
        lama_mpe_interface.LamaMPEInpainter().inpaint(
            np.zeros((8, 8, 3), dtype=np.uint8),
            np.full((8, 8), 255, dtype=np.uint8),
        )


def test_lama_mpe_rejects_malformed_inputs() -> None:
    inpainter = lama_mpe_interface.LamaMPEInpainter()
    image = np.zeros((8, 8, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="同尺寸"):
        inpainter.inpaint(image, np.zeros((7, 8), dtype=np.uint8))
    with pytest.raises(ValueError, match="正整数"):
        inpainter.inpaint(image, np.zeros((8, 8), dtype=np.uint8), 0)
    with pytest.raises(ValueError, match="布尔值"):
        inpainter.inpaint(
            image,
            np.zeros((8, 8), dtype=np.uint8),
            disable_resize=1,
        )


def test_selected_lama_model_failure_does_not_switch_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inpainter = mock.Mock()
    inpainter.inpaint.side_effect = RuntimeError("selected model failed")
    load = mock.Mock(return_value=inpainter)
    monkeypatch.setattr(lama_interface, "_loaded_lama_inpainter", load)

    with Image.new("RGB", (8, 8), "white") as image, Image.new(
        "L",
        (8, 8),
        255,
    ) as mask:
        with pytest.raises(RuntimeError, match="selected model failed"):
            lama_interface.lama_clean_object(
                image,
                mask,
                lama_model="lama_mpe",
            )

    load.assert_called_once_with("lama_mpe")
    inpainter.inpaint.assert_called_once()


def test_litelama_preserves_pixels_outside_the_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RedModel:
        @staticmethod
        def predict(image, _mask):
            return Image.new("RGB", image.size, "red")

    monkeypatch.setattr(lama_interface.LiteLamaInpainter, "_loaded", True)
    monkeypatch.setattr(lama_interface.LiteLamaInpainter, "_model", RedModel())
    monkeypatch.setattr(lama_interface.LiteLamaInpainter, "_device", "cpu")
    with Image.new("RGB", (8, 8), "white") as image, Image.new(
        "L",
        (8, 8),
        0,
    ) as mask:
        mask.putpixel((3, 4), 255)
        result = lama_interface.LiteLamaInpainter().inpaint(image, mask)
    try:
        assert result.getpixel((3, 4)) == (255, 0, 0)
        assert result.getpixel((0, 0)) == (255, 255, 255)
    finally:
        result.close()
