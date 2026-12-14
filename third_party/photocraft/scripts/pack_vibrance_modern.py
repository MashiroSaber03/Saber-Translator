"""Pack the measured current-method Vibrance / Saturation responses into crates/compose/src/adjust/vibrance_modern.bin.

The responses are the reference application's flattened exports of a Color and vibrance layer with Use Legacy
off and only Vibrance or only Saturation set, over the 33-level input grid we generate (issue #18837; the same
grid image as Temperature and Tint, scripts/pack_temperature_tint.py). This script reads those exports from a
local folder (they are observation data and are not committed) and writes the table file the compose crate
embeds. Usage:

    python scripts/pack_vibrance_modern.py <folder with g33/ exports>

Export names: g33/<temperature>_<tint>_<vibrance>_<saturation>.png. The grid image is 1089x33: input colour
(r, g, b) (level indices 0..32 over 0, 8, ..., 248, 255) sits at flat pixel index r*1089 + g*33 + b.

File layout (zlib stream): for each slider (Vibrance, Saturation), each sign (+ with the slider values in
POSITIVE, - with those in NEGATIVE, ascending), one table of 33^3 RGB triplets in .cube order (red fastest, then
green, then blue). A table is stored as its difference from the previous table of that slider and sign (the
first one: from the input grid itself), and each byte of that difference minus the previous triplet's along
red (0 before the first of a line), all wrapping at 256. Positive values are measured more densely: their
response changes faster with the slider.
"""
import argparse
import os
import tempfile
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

POSITIVE = [1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100]
NEGATIVE = [1, 3, 10, 25, 50, 75, 90, 100]
N = 33


def table(folder, v, s):
    img = np.asarray(Image.open(os.path.join(folder, 'g33', '0_0_%d_%d.png' % (v, s))).convert('RGB'), dtype=np.int16)
    out = img.reshape(-1, 3)[: N ** 3].reshape(N, N, N, 3)  # measured order: index r*n*n + g*n + b
    return out.transpose(2, 1, 0, 3)  # -> .cube order [b][g][r]


def identity():
    lv = np.minimum(np.arange(N) * (256 // (N - 1)), 255)
    b, g, r = np.meshgrid(lv, lv, lv, indexing='ij')
    return np.stack([r, g, b], axis=-1).astype(np.int16)


def main(folder):
    checkout = Path(__file__).resolve().parents[1]
    dest = checkout / "crates/compose/src/adjust/vibrance_modern.bin"
    if dest.resolve() != dest:
        raise SystemExit("Expected the table destination at its regular checkout path.")
    raw = bytearray()
    for axis in range(2):
        for sign, anchors in ((1, POSITIVE), (-1, NEGATIVE)):
            prev = identity()
            for a in anchors:
                v, s = (sign * a, 0) if axis == 0 else (0, sign * a)
                t = table(folder, v, s)
                d = np.diff(t - prev, axis=2, prepend=0)
                raw += (d & 255).astype(np.uint8).tobytes()
                prev = t
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        packed = Path(staging) / dest.name
        packed.write_bytes(zlib.compress(bytes(raw), 9))
        packed.replace(dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Pack current-method Vibrance / Saturation response grids.")
    parser.add_argument("folder", help="folder containing the g33 exports")
    main(parser.parse_args().folder)
