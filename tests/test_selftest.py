"""End-to-end fault-injection self-test suite."""

import unittest

import torch

from kernprobe.selftest.suite import run_fault_injection_suite


class TestSelftest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fault_injection_catches_all(self) -> None:
        res = run_fault_injection_suite(include_triton=True, include_vulkan=True)
        self.assertTrue(res["all_passed"], res)
        self.assertEqual(res["failed"], 0)


if __name__ == "__main__":
    unittest.main()
