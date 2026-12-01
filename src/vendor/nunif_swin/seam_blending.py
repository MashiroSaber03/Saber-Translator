"""Nunif's overlapping tile geometry and weighted stitcher (MIT)."""

import math

import torch
import torch.nn.functional as F


class SeamBlending(torch.nn.Module):
    def __init__(self, x_shape, scale, offset, tile_size, blend_size, dtype=torch.float32, device="cpu"):
        super().__init__()

        C, H, W = x_shape
        config = SeamBlending.create_config((H, W), scale, offset, tile_size, blend_size)
        pixels = torch.zeros((C, config["y_buffer_h"], config["y_buffer_w"]), dtype=dtype, device=device)
        if blend_size > 0:
            weights = torch.zeros((C, config["y_buffer_h"], config["y_buffer_w"]), dtype=dtype, device=device)
            blend_filter = SeamBlending.create_blend_filter(
                scale, offset, tile_size, blend_size, C, dtype=dtype, device=device
            )
        else:
            weights = None
            blend_filter = None

        self.register_buffer("pixels", pixels)
        self.register_buffer("weights", weights)
        self.register_buffer("blend_filter", blend_filter)
        self.output_tile_step = config["output_tile_step"]
        self.input_tile_step = config["input_tile_step"]
        self.h_blocks = config["h_blocks"]
        self.w_blocks = config["w_blocks"]
        self.y_h = config["y_h"]
        self.y_w = config["y_w"]
        self.pad = config["pad"]
        self.blend_size = blend_size

    def forward(self, x: torch.Tensor, i: int, j: int):
        return SeamBlending.update(
            x, self.blend_filter, self.output_tile_step, self.blend_size, self.pixels, self.weights, i, j
        )

    def get_output(self):
        return torch.clamp(self.pixels[:, 0 : self.y_h, 0 : self.y_w], 0.0, 1.0)

    @staticmethod
    def create_config(x_size, scale, offset, tile_size, blend_size):
        x_h = x_size[0]
        x_w = x_size[1]

        input_offset = math.ceil(offset / scale)
        input_blend_size = math.ceil(blend_size / scale)

        input_tile_step = tile_size - (input_offset * 2 + input_blend_size)
        h_blocks = w_blocks = input_h = input_w = 0
        while input_h < x_h + input_offset * 2:
            input_h = h_blocks * input_tile_step + tile_size
            h_blocks += 1
        while input_w < x_w + input_offset * 2:
            input_w = w_blocks * input_tile_step + tile_size
            w_blocks += 1

        output_tile_step = input_tile_step * scale
        output_h = input_h * scale
        output_w = input_w * scale

        p = {}
        p["y_h"] = math.floor(x_h * scale)
        p["y_w"] = math.floor(x_w * scale)
        p["h_blocks"] = h_blocks
        p["w_blocks"] = w_blocks
        p["pad"] = (input_offset, input_w - (x_w + input_offset), input_offset, input_h - (x_h + input_offset))
        p["y_buffer_h"] = output_h
        p["y_buffer_w"] = output_w
        p["input_tile_step"] = input_tile_step
        p["output_tile_step"] = output_tile_step

        return p

    @staticmethod
    def create_blend_filter(scale, offset, tile_size, blend_size, out_channels, dtype=torch.float32, device="cpu"):
        model_output_size = tile_size * scale - offset * 2
        inner_tile_size = model_output_size - blend_size * 2
        x = torch.ones((out_channels, inner_tile_size, inner_tile_size), dtype=dtype, device=device)
        for i in range(blend_size):
            value = 1 - (1 / (blend_size + 1)) * (i + 1)
            x = F.pad(x, (1, 1, 1, 1), mode="constant", value=value)
        return x

    @staticmethod
    def update(output_x, blend_filter, step_size, blend_size, pixels, weights, i, j):
        C, H, W = output_x.shape
        index = (slice(None, None), slice(step_size * i, step_size * i + H), slice(step_size * j, step_size * j + W))
        if blend_size > 0:
            assert blend_filter.shape == output_x.shape
            old_weight = weights[index]
            next_weight = old_weight + blend_filter
            old_weight = old_weight / next_weight  # old_weight <= next_weight
            new_weight = 1 - old_weight
            pixels[index] = pixels[index] * old_weight + output_x * new_weight
            weights[index] += blend_filter

            return pixels[index]
        else:
            # No blending
            pixels[index] = output_x
            return output_x
