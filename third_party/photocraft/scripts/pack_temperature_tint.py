"""Pack the measured Temperature / Tint responses into crates/compose/src/adjust/temperature_tint.bin.

The responses are the reference application's flattened exports of a Color and vibrance layer with only
Temperature or only Tint set, over input grids we generate (issue #18836). This script reads those exports
from a local folder (they are observation data and are not committed) and writes the table file the
compose crate embeds. Usage:

    python scripts/pack_temperature_tint.py <folder with g17/ and g33/ exports>

File layout (zlib stream): for each axis (Temperature, Tint), each sign (+, -), each slider value in
ANCHORS, one table of n^3 RGB triplets (n = 33 for 25, 50 and 100, else 17) in .cube order (red fastest,
then green, then blue) over the grid levels min(k * (256 / (n - 1)), 255): 0, 8, ..., 248, 255 or 0, 16, ..., 240, 255.
Each byte is the 8-bit output minus the previous triplet's output along red (0 before the first), wrapping
at 256.
"""
import argparse
import os
import tempfile
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

ANCHORS = [1, 5, 10, 25, 40, 50, 60, 75, 90, 100]



def table(folder, t, tint, n):
    sub = 'g33' if n == 33 else 'g17'
    img = np.asarray(Image.open(os.path.join(folder, sub, '%d_%d_0_0.png' % (t, tint))).convert('RGB'), dtype=np.int16)
    out = img.reshape(-1, 3)[: n ** 3].reshape(n, n, n, 3)  # measured order: index r*n*n + g*n + b
    d = out.transpose(2, 1, 0, 3)  # -> [b][g][r]
    f = np.diff(d, axis=2, prepend=0)
    return (f & 255).astype(np.uint8).tobytes()


def main(folder):
    checkout = Path(__file__).resolve().parents[1]
    dest = checkout / "crates/compose/src/adjust/temperature_tint.bin"
    if dest.resolve() != dest:
        raise SystemExit("Expected the table destination at its regular checkout path.")
    raw = bytearray()
    for axis in range(2):
        for sign in (1, -1):
            for a in ANCHORS:
                n = 33 if a in (25, 50, 100) else 17
                t, tint = (sign * a, 0) if axis == 0 else (0, sign * a)
                raw += table(folder, t, tint, n)
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        packed = Path(staging) / dest.name
        packed.write_bytes(zlib.compress(bytes(raw), 9))
        packed.replace(dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Pack Temperature / Tint response grids.")
    parser.add_argument("folder", help="folder containing the g17 and g33 exports")
    main(parser.parse_args().folder)
