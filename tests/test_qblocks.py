"""Exercise every Q4_0 byte pattern independently of the gguf package."""

import sys

import numpy as np

sys.path.insert(0, "compare")
from qblocks import expand, from_q4

blocks = np.empty((256, 18), dtype=np.uint8)
scales = np.resize(np.array([1, -1, 0, -(2**-24)], dtype="<f2"), 256)
blocks[:, :2] = scales.view(np.uint8).reshape(-1, 2)
blocks[:, 2:] = np.arange(4096).reshape(256, 16).astype(np.uint8)
packed = from_q4(blocks)
np.testing.assert_array_equal(packed[:, :2], blocks[:, :2])
actual = expand(packed, 4)
for row, block in enumerate(blocks):
    for i in range(32):
        code = (int(block[2 + i % 16]) >> (4 * (i // 16))) & 15
        assert actual[row, i] == float(scales[row]) * (code - 8)
