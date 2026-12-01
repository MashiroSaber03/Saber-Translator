"""Fixed 2x Waifu2x inference shared by the page jobs."""

from collections.abc import Callable
from time import perf_counter

from PIL import Image

from src.shared.model_catalog import WAIFU2X_MODEL, file_matches, installed_root, require_local_models
from src.shared.user_logging import user_log


class Waifu2xUpscaler:
    def __init__(self) -> None:
        import torch

        from src.vendor.nunif_swin.swin_unet import SwinUNet4x

        started = perf_counter()
        model_id = WAIFU2X_MODEL.model_id
        require_local_models((model_id,))
        weights, = WAIFU2X_MODEL.files
        path = installed_root(model_id) / weights.path
        if not file_matches(path, weights):
            raise ValueError("Waifu2x 权重校验失败，请在模型管理中修复")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = SwinUNet4x(**checkpoint["kwargs"])
        model.load_state_dict(checkpoint["state_dict"])
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = model.to_2x().to(self.device, dtype=torch.float32).eval()
        self.model.mode = "bicubic_onnx"
        user_log("system", f"Waifu2x Art/Scan 2×｜{self.device.type.upper()} FP32｜加载 {perf_counter() - started:.2f} 秒")

    def run(self, image: Image.Image, check_active: Callable[[], None]) -> Image.Image:
        import numpy as np
        import torch
        from torch.nn.functional import pad

        from src.vendor.nunif_swin.seam_blending import SeamBlending

        started = perf_counter()
        model = self.model
        tile_size = 256
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        with torch.inference_mode(), image.convert("RGB") as rgb:
            pixels = torch.from_numpy(np.array(rgb, dtype=np.float32)).permute(2, 0, 1).div_(255)
            # Keep the full-page stitch buffers on the host. Only one tile is sent to the device at a time.
            blend = SeamBlending(pixels.shape, model.i2i_scale, model.i2i_offset, tile_size, model.i2i_blend_size)
            padded = pad(pixels.unsqueeze(0), blend.pad, mode="replicate")
            for row in range(blend.h_blocks):
                y = row * blend.input_tile_step
                for column in range(blend.w_blocks):
                    check_active()
                    x = column * blend.input_tile_step
                    tile = padded[:, :, y:y + tile_size, x:x + tile_size].to(self.device)
                    blend(model(tile)[0].cpu(), row, column)
            check_active()
            output = blend.get_output().mul_(255).round_().to(torch.uint8).permute(1, 2, 0).contiguous().numpy()
        result = Image.fromarray(output)
        memory = f"｜CUDA 峰值 {torch.cuda.max_memory_allocated(self.device) / 2 ** 20:.0f} MiB" if cuda else ""
        user_log("result", f"超分 {image.width}×{image.height} → {result.width}×{result.height}｜"
                           f"{perf_counter() - started:.2f} 秒{memory}")
        return result

    def release(self) -> None:
        import torch

        self.model = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        elif self.device.type == "mps":
            torch.mps.empty_cache()
