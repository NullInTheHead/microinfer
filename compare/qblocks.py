"""Lossless repacking between GGML split-half and MINF adjacent INT4 nibbles."""

import numpy as np


def from_q4(blocks):
    """Preserve signed FP16 scales and convert offset binary to two's complement."""
    if blocks.ndim != 2 or blocks.shape[1] != 18 or blocks.dtype != np.uint8:
        raise ValueError("Expected an array of 18-byte Q4_0 blocks")
    data = blocks[:, 2:]
    unpacked = np.concatenate([data & 15, data >> 4], axis=1) ^ 8
    packed = unpacked[:, ::2] | (unpacked[:, 1::2] << 4)
    return np.concatenate([blocks[:, :2], packed], axis=1)


def expand(blocks, bits):
    scale = blocks[:, :2].copy().view("<f2").astype(np.float32)
    data = blocks[:, 2:]
    if bits == 4:
        codes = np.stack([data & 15, data >> 4], axis=-1).reshape(-1, 32)
        return scale * ((codes ^ 8).astype(np.int8) - 8)
    return scale * data.view(np.int8)
