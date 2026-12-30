"""Export baked Maxwell views in the wired Eyes GPU evaluator's bit order."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ga_playable import HEIGHT, WIDTH, bake


def packed_views(levels):
    """Store one view per pose, with RGB-free 4-bit values in sensor order.

    Each sensor's most significant bit comes first in the logical signal.
    Within each little-endian word, logical bit zero is the least significant bit.
    """
    pixels = levels.reshape(648, -1)
    bits = ((pixels[..., None] >> np.arange(3, -1, -1)) & 1).reshape(648, -1)
    return np.packbits(bits, axis=1, bitorder="little").view("<u4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    start = perf_counter()
    levels = bake()
    words = packed_views(levels)
    np.save(args.output, words, allow_pickle=False)
    metadata = dict(poses=648, eyes=2, rows=HEIGHT, columns=WIDTH, bits_per_pixel=4,
                    words_per_pose=words.shape[1], view_bits=words.shape[1]*32,
                    combined_bits=words.shape[1]*64, packed_bytes=words.nbytes)
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(f"Baked {words.nbytes:,} bytes in {perf_counter()-start:.2f} seconds.")


if __name__ == "__main__":
    main()
