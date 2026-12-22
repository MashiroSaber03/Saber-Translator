# Copyright (c) 2022 Microsoft
# Licensed under The MIT License [see LICENSE for details]
#
# XPOS相对位置编码模块

import torch
import torch.nn as nn


class XPOS(nn.Module):
    def __init__(self, head_dim, scale_base=512):
        super().__init__()
        self.head_dim = head_dim
        self.scale_base = scale_base
        self.register_buffer(
            "scale", (torch.arange(0, head_dim, 2) + 0.4 * head_dim) / (1.4 * head_dim)
        )
        dim = head_dim // 2
        self.register_buffer("inv_freq", 1 / (10000 ** (torch.arange(dim) / dim)), persistent=False)

    def forward(self, x, offset=0, downscale=False):
        # 只计算当前位置的旋转量。逐字解码时查询长度始终为一。
        length = x.size(-2)
        pos = torch.arange(offset, offset + length, device=self.scale.device, dtype=self.scale.dtype)
        angles = pos[:, None] * self.inv_freq
        power = (pos - (length + offset + 1) // 2) / self.scale_base
        scale = self.scale ** power[:, None]
        if downscale:
            scale = 1 / scale
        sin, cos = angles.sin() * scale, angles.cos() * scale
        a, b = x[..., ::2], x[..., 1::2]
        return torch.stack((a * cos - b * sin, b * cos + a * sin), dim=-1).flatten(-2)
