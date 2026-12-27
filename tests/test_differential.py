#!/usr/bin/env python3
"""Automated unittest suite for the C++17 softmax/attention CLI and Python differential oracle."""

from __future__ import annotations

import math
import subprocess
import tempfile
import unittest
from pathlib import Path

import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from verify_differential import (  # noqa: E402
    decimal_attention_1d,
    decimal_safe_softmax,
    run_cpp_attention,
    run_cpp_softmax,
    run_differential_suite,
)


class DifferentialSoftmaxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.cli_path = Path(cls._tmpdir.name) / "softmax_cli"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{REPO_ROOT / 'cpp' / 'include'}",
                str(REPO_ROOT / "cpp" / "src" / "softmax_cli.cpp"),
                "-o",
                str(cls.cli_path),
            ],
            check=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_extreme_overflow_regime_fp64(self) -> None:
        xs = [1000.0, 1001.0, 999.0, 1000.5]
        _, _, ref = decimal_safe_softmax(xs)
        res = run_cpp_softmax(self.cli_path, "online64", xs)
        self.assertAlmostEqual(sum(res["probs"]), 1.0, places=13)
        for a, b in zip(res["probs"], ref):
            self.assertAlmostEqual(a, b, places=13)

    def test_extreme_overflow_regime_fp32(self) -> None:
        xs = [90.0, 91.5, 89.0, 90.25]
        _, _, ref = decimal_safe_softmax(xs)
        res = run_cpp_softmax(self.cli_path, "online32", xs)
        self.assertTrue(all(math.isfinite(p) for p in res["probs"]))
        self.assertAlmostEqual(sum(res["probs"]), 1.0, places=5)
        for a, b in zip(res["probs"], ref):
            self.assertAlmostEqual(a, b, places=5)

    def test_shift_invariance(self) -> None:
        base = [-4.0, 0.5, 3.25, 3.25, -1.5]
        r0 = run_cpp_softmax(self.cli_path, "online64", base)
        for shift in (-900.0, -25.0, 25.0, 900.0):
            rs = run_cpp_softmax(self.cli_path, "online64", [x + shift for x in base])
            for a, b in zip(r0["probs"], rs["probs"]):
                self.assertAlmostEqual(a, b, places=13)

    def test_tiled_attention_matches_decimal_oracle(self) -> None:
        scores = [800.0, 801.5, 798.2, 800.7, 799.1, 802.0, 797.5]
        values = [-2.5, 4.0, 1.25, -0.75, 3.5, 0.5, -1.0]
        ref = decimal_attention_1d(scores, values)
        for ts in (1, 2, 3, 4, 7):
            res = run_cpp_attention(self.cli_path, "attention64", scores, values, tile_size=ts)
            self.assertAlmostEqual(res["output"], ref, places=12)
            self.assertAlmostEqual(res["output"], res["two_pass_output"], places=12)

    def test_empty_input_rejected(self) -> None:
        proc = subprocess.run(
            [str(self.cli_path), "--mode", "online64"],
            input="",
            text=True,
            capture_output=True,
        )
        self.assertEqual(proc.returncode, 2)

    def test_full_randomized_differential_suite(self) -> None:
        summary = run_differential_suite(self.cli_path, seed=20261227, num_random=40)
        self.assertEqual(summary["softmax_runs_checked"], 141)
        self.assertEqual(summary["attention_runs_checked"], 100)
        self.assertLess(summary["max_prob_abs_err_fp64"], 1e-12)
        self.assertLess(summary["max_sum_err_fp64"], 1e-12)
        self.assertLess(summary["max_attn_abs_err_fp64"], 1e-11)


if __name__ == "__main__":
    unittest.main()
