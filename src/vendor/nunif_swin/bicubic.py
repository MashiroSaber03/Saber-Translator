"""Nunif's Gaussian prefilter and bicubic downsampling (MIT)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def kernel2d_to_conv2d_weight(in_channels, kernel):
    assert kernel.ndim == 2
    kernel = kernel.reshape(1, 1, *kernel.shape)
    kernel = kernel.expand(in_channels, 1, *kernel.shape[2:]).contiguous()
    return kernel


def get_gaussian_kernel1d(kernel_size, dtype=None, device=None, sigma=None):
    if kernel_size == 1:
        return torch.ones((kernel_size,), dtype=dtype, device=device)

    # gaussin kernel formula is from torchvision
    if sigma is None:
        sigma = kernel_size * 0.15 + 0.35
    ksize_half = (kernel_size - 1) * 0.5
    x = torch.linspace(-ksize_half, ksize_half, steps=kernel_size, dtype=dtype, device=device)
    gaussian_kernel = torch.exp(-0.5 * (x / sigma).pow(2))
    gaussian_kernel = gaussian_kernel / gaussian_kernel.sum()
    return gaussian_kernel


def get_gaussian_kernel2d(kernel_size, dtype=None, device=None, sigma=None):
    if isinstance(kernel_size, (int,)):
        kernel_size = [kernel_size, kernel_size]

    kernel1d_y = get_gaussian_kernel1d(kernel_size[0], sigma=sigma, dtype=dtype, device=device)
    kernel1d_x = get_gaussian_kernel1d(kernel_size[1], sigma=sigma, dtype=dtype, device=device)
    kernel2d = torch.mm(kernel1d_y[:, None], kernel1d_x[None, :])
    return kernel2d


class GaussianFilter2d(nn.Module):
    def __init__(self, in_channels, kernel_size, padding=None, sigma=None):
        super().__init__()
        with torch.no_grad():
            kernel = get_gaussian_kernel2d(kernel_size, sigma=sigma)
            kernel = kernel2d_to_conv2d_weight(in_channels, kernel)
        self.register_buffer("kernel", kernel, persistent=False)

        if padding is not None:
            if isinstance(padding, int):
                padding = (padding,) * 4
            self.pad = nn.ReplicationPad2d(padding)
        else:
            self.pad = nn.Identity()

    def forward(self, x):
        return F.conv2d(self.pad(x), weight=self.kernel, bias=None, groups=self.kernel.shape[0])


class AntialiasedBicubic(nn.Module):
    def __init__(self, in_channels, downscale_factor, sigma=None):
        super().__init__()
        assert downscale_factor in {2, 4}
        self.downscale_factor = downscale_factor
        if sigma is None:
            sigma = {2: 0.74, 4: 0.66}[self.downscale_factor]
        self.antialias = GaussianFilter2d(in_channels, kernel_size=3, sigma=sigma, padding=1)

    def forward(self, x):
        if self.downscale_factor == 2:
            x = self.antialias(x)
            x = F.interpolate(x, scale_factor=0.5, mode="bicubic", antialias=False, align_corners=False)
        else:
            x = self.antialias(x)
            x = F.interpolate(x, scale_factor=0.5, mode="bicubic", antialias=False, align_corners=False)
            x = self.antialias(x)
            x = F.interpolate(x, scale_factor=0.5, mode="bicubic", antialias=False, align_corners=False)
        return x
