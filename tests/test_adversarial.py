"""Tests for adversarial input generator, canary guards, and CUDA Graph safety."""

import unittest

import torch

from kernprobe.adversarial import (
    CanaryGuard,
    check_cuda_graph_safety,
    generate_adversarial_suite,
    make_strided_view,
)


class TestAdversarial(unittest.TestCase):
    def test_strided_views_and_offsets(self) -> None:
        base = torch.arange(14 * 71, dtype=torch.float32).reshape(14, 71)
        t_view = make_strided_view(base, "transpose")
        self.assertFalse(t_view.is_contiguous())
        self.assertEqual(t_view.shape, (71, 14))

        s_view = make_strided_view(base, "strided_slice")
        self.assertFalse(s_view.is_contiguous())

        b_view = make_strided_view(base, "broadcast")
        self.assertEqual(b_view.stride(0), 0)

        o_view = make_strided_view(base, "offset_1")
        self.assertEqual(o_view.storage_offset(), 1)

    def test_suite_contains_all_adversarial_categories(self) -> None:
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        cases = generate_adversarial_suite(target_dtype=torch.float16, device=dev)
        names = {c.name for c in cases}
        for shape_name in ("prime_shape_1x71", "prime_shape_7x71", "prime_shape_13x71", "prime_shape_129x71"):
            self.assertIn(shape_name, names)
        for req_name in (
            "stride_transpose_29x71",
            "stride_slice_step2_step3",
            "stride_broadcast_zero",
            "offset_unaligned_1",
            "extreme_signed_zeros",
            "extreme_infs_nans",
            "extreme_f16_overflow_edges",
            "extreme_subnormals",
            "all_masked_route",
        ):
            self.assertIn(req_name, names)

        # Verify fp64 and target inputs represent identical subnormal values
        sub_case = next(c for c in cases if c.name == "extreme_subnormals")
        self.assertTrue(torch.allclose(sub_case.inputs_fp64[0], sub_case.inputs_target[0].to(torch.float64), atol=0.0, rtol=1e-3))

    def test_canary_guard_detects_oob(self) -> None:
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        guard = CanaryGuard((13, 71), dtype=torch.float32, device=dev)
        self.assertFalse(guard.check_oob()[0])
        # Simulate OOB write past tail
        guard.backing[guard.guard_elems + guard.payload_elems + 3] = 42.0
        hit, info = guard.check_oob()
        self.assertTrue(hit)
        self.assertEqual(info["tail_corrupted_elems"], 1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_graph_safety_clean_and_unsafe(self) -> None:
        x = torch.randn((129, 71), dtype=torch.float16, device="cuda")
        clean_res = check_cuda_graph_safety(lambda t: t * 2.0 + 1.0, [x])
        self.assertTrue(clean_res.safe, clean_res.error)

        def _sync_fn(t: torch.Tensor) -> torch.Tensor:
            v = float(t.sum().item())
            return t + v

        bad_res = check_cuda_graph_safety(_sync_fn, [x])
        self.assertFalse(bad_res.safe)


if __name__ == "__main__":
    unittest.main()
