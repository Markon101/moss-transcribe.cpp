"""Shape accounting for verbose Hexagon logs."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/termux'))
from profile_kernels import summarize


class KernelProfileTests(unittest.TestCase):
    def test_group_history_lengths_and_projection_layers(self):
        rows = [
            f'ggml-hex: HTP0 profile-op FLASH_ATTN_EXT: q x k x v -> out : '
            f'128:1:16:1 x 128:{n}:8:1 x 128:{n}:8:1 -> 128:16 : '
            'f32 x f16 x f16 -> f32 : strides : usec 200 cycles 400000 start 0'
            for n in (260, 259)
        ]
        rows.extend(
            f'HTP0 profile-op MUL_MAT: qwen3.blk.{layer}.ffn_gate_up.weight x x -> out : '
            '1024:6144 x 1024:1 -> 6144:1 : q8_0 x f32 -> f32 : strides : usec 90 cycles 180000'
            for layer in (1, 2)
        )
        grouped = summarize(rows)
        self.assertEqual(grouped['decode', 'attention', 'f32', '128:1:16:1', 8],
                         [2, 400, 800000, 259, 260])
        self.assertEqual(grouped['decode', 'ffn_gate_up', 'q8_0', '1024:6144 x 1024:1', ''],
                         [2, 180, 360000, None, None])

    def test_unavailable_shapes(self):
        for rows in ([], ['profile-op MUL_MAT|0|usec 10 cycles 20000']):
            with self.assertRaises(ValueError):
                summarize(rows)
