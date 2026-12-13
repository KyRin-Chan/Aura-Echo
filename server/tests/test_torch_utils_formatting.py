import sys
import unittest
from pathlib import Path

import torch

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from voice_changer.common.TorchUtils import (
    StaticCUDAGraphRunner,
    _is_c_contiguous,
)


class IsCContiguousTests(unittest.TestCase):
    def test_zero_dimensional(self):
        self.assertTrue(_is_c_contiguous((), ()))

    def test_one_and_three_dimensions(self):
        self.assertTrue(_is_c_contiguous((5,), (1,)))
        self.assertTrue(_is_c_contiguous((2, 3, 4), (12, 4, 1)))

    def test_size_one_dimension_accepts_any_stride(self):
        self.assertTrue(_is_c_contiguous((2, 1, 3), (3, 999, 1)))

    def test_zero_sized_dimension(self):
        self.assertTrue(_is_c_contiguous((2, 0, 3), (3, 3, 1)))

    def test_transpose_is_not_contiguous(self):
        self.assertFalse(_is_c_contiguous((3, 2), (1, 3)))

    def test_sliced_stride_is_not_contiguous(self):
        self.assertFalse(_is_c_contiguous((4,), (2,)))

    def test_broadcast_stride_is_not_contiguous(self):
        self.assertFalse(_is_c_contiguous((2, 3), (0, 1)))

    def test_shape_and_stride_length_must_match(self):
        self.assertFalse(_is_c_contiguous((2, 3), (3,)))


class FormatSignatureTests(unittest.TestCase):
    @staticmethod
    def tensor(shape, stride, dtype, dev_idx=0):
        return (shape, stride, dtype, dev_idx)

    def format(self, tensors, scalars=()):
        return StaticCUDAGraphRunner._format_signature((tuple(tensors), tuple(scalars)))

    def test_pitchpost_example(self):
        self.assertEqual(
            self.format(
                [
                    self.tensor((44,), (1,), torch.float32),
                    self.tensor((44,), (1,), torch.float32),
                    self.tensor((), (), torch.float32),
                ],
                ("speech",),
            ),
            ("f32[44]×2, f32[] | scalars=('speech',)", "cuda:0"),
        )

    def test_indexprep_example(self):
        tensors = [
            self.tensor((1, 53, 768), (40704, 768, 1), torch.float16),
            self.tensor((16960,), (1,), torch.float32),
            self.tensor((1, 107), (107, 1), torch.int64),
            self.tensor((1, 107), (107, 1), torch.float16),
            self.tensor((1, 107), (107, 1), torch.float32),
            self.tensor((25, 768), (768, 1), torch.float16),
            self.tensor((25, 768), (768, 1), torch.float16),
            *[self.tensor((), (), torch.float32) for _ in range(5)],
        ]
        self.assertEqual(
            self.format(tensors, (28, 106, 16, True, "gpu")),
            (
                "f16[1x53x768], f32[16960], i64[1x107], f16[1x107], f32[1x107], "
                "f16[25x768]×2, f32[]×5 | scalars=(28, 106, 16, True, 'gpu')",
                "cuda:0",
            ),
        )

    def test_non_contiguous_tensor_includes_stride(self):
        self.assertEqual(
            self.format([self.tensor((3, 2), (1, 3), torch.float32)]),
            ("f32[3x2@s(1,3)]", "cuda:0"),
        )

    def test_multi_device_tensors_include_per_item_device(self):
        self.assertEqual(
            self.format(
                [
                    self.tensor((4,), (1,), torch.float32, 0),
                    self.tensor((4,), (1,), torch.float32, 1),
                ]
            ),
            ("f32[4]@cuda:0, f32[4]@cuda:1", "cuda:0/1"),
        )

    def test_empty_scalars_are_omitted(self):
        sig, _ = self.format([self.tensor((2,), (1,), torch.float32)])
        self.assertEqual(sig, "f32[2]")
        self.assertNotIn("| scalars=", sig)

    def test_unknown_dtype_falls_back_to_torch_name_without_prefix(self):
        self.assertEqual(
            self.format([self.tensor((2,), (1,), torch.complex64)]),
            ("complex64[2]", "cuda:0"),
        )

    def test_none_device_index(self):
        self.assertEqual(self.format([self.tensor((2,), (1,), torch.float32, None)]), ("f32[2]", "cuda"))
        self.assertEqual(
            self.format(
                [
                    self.tensor((2,), (1,), torch.float32, 0),
                    self.tensor((3,), (1,), torch.float16, None),
                ]
            ),
            ("f32[2]@cuda:0, f16[3]@cuda:None", "cuda:0/?"),
        )


if __name__ == "__main__":
    unittest.main()
