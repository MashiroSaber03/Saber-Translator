#!/usr/bin/env python3
"""Stream and check output from the gate's lavapipe GPU test shard.

The shard launcher selects the Vulkan driver and starts the test binary. This
filter only forwards the log and checks parity tests for skips and Vulkan evidence.
"""
import re
import sys


def validate_log(lines):
    vulkan = False
    rejected = []
    for line in lines:
        vulkan |= 'GPU parity backend: Vulkan' in line
        # Authored skips, not nextest's summary of ignored/filtered-out tests.
        if re.search(r'\bskipping\b|\bno (?:GPU )?adapter\b', line):
            rejected.append(line.rstrip())
        if 'SKIP ' in line and not (
            ('SKIP gpu timing:' in line and 'is a software adapter' in line)
            or 'SKIP the comparison: this GPU finishes' in line
            or 'SKIP the sum: this refresh still fit one command buffer' in line
        ):
            rejected.append(line.rstrip())
    if not vulkan:
        rejected.append('GPU parity tests did not report the Vulkan backend')
    return rejected


def check_stream(lines, out, err):
    """Report skips or missing Vulkan parity evidence without buffering the whole log."""
    def forward():
        for line in lines:
            print(line, end='', file=out, flush=True)
            yield line

    errors = validate_log(forward())
    for error in errors:
        print(f'::error::{error}', file=err)
    return int(bool(errors))


if __name__ == '__main__':
    sys.exit(check_stream(sys.stdin, sys.stdout, sys.stderr))
