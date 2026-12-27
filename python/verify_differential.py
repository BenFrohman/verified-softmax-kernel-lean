#!/usr/bin/env python3
"""Differential verification harness comparing the C++17 softmax/attention CLI
against an independent high-precision Python Decimal reference."""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Sequence


def decimal_safe_softmax(xs: Sequence[float], prec: int = 80) -> tuple[float, float, list[float]]:
    if not xs:
        raise ValueError("Input vector must be nonempty")
    with localcontext() as ctx:
        ctx.prec = prec
        dxs = [Decimal(str(x)) for x in xs]
        m = max(dxs)
        exps = [(dx - m).exp() for dx in dxs]
        denom = sum(exps, Decimal(0))
        probs = [float(e / denom) for e in exps]
        return float(m), float(denom), probs


def decimal_attention_1d(
    scores: Sequence[float], values: Sequence[float], prec: int = 80
) -> float:
    if len(scores) != len(values) or not scores:
        raise ValueError("scores and values must be nonempty and equal length")
    with localcontext() as ctx:
        ctx.prec = prec
        ds = [Decimal(str(s)) for s in scores]
        dv = [Decimal(str(v)) for v in values]
        m = max(ds)
        exps = [(s - m).exp() for s in ds]
        denom = sum(exps, Decimal(0))
        num = sum((e * v for e, v in zip(exps, dv)), Decimal(0))
        return float(num / denom)


def run_cpp_softmax(cli_path: Path, mode: str, xs: Sequence[float], tile_size: int = 4) -> dict:
    payload = " ".join(f"{x:.17g}" for x in xs) + "\n"
    proc = subprocess.run(
        [str(cli_path), "--mode", mode, "--tile-size", str(tile_size)],
        input=payload,
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(proc.stdout)


def run_cpp_attention(
    cli_path: Path,
    mode: str,
    scores: Sequence[float],
    values: Sequence[float],
    tile_size: int = 4,
) -> dict:
    lines = [
        str(len(scores)),
        " ".join(f"{s:.17g}" for s in scores),
        " ".join(f"{v:.17g}" for v in values),
    ]
    proc = subprocess.run(
        [str(cli_path), "--mode", mode, "--tile-size", str(tile_size)],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(proc.stdout)


def run_differential_suite(cli_path: Path, seed: int = 20261227, num_random: int = 40) -> dict:
    rng = random.Random(seed)
    adversarial_cases: list[tuple[str, list[float]]] = [
        ("singleton", [42.0]),
        ("uniform_large", [750.0] * 16),
        ("extreme_pos_fp64", [1000.0, 1001.0, 999.5, 1000.25, -1000.0]),
        ("extreme_neg_fp64", [-1000.0, -999.0, -1001.0, -999.5]),
        ("wide_dynamic_range", [-500.0, -50.0, 0.0, 50.0, 500.0]),
        ("ties_at_max", [3.14, 10.0, 10.0, -2.0, 10.0]),
        ("alternating_signs", [(-1) ** i * (i + 1) * 1.5 for i in range(25)]),
    ]
    for k in range(num_random):
        n = rng.randint(1, 64)
        shift = rng.choice([-800.0, -50.0, 0.0, 50.0, 800.0])
        xs = [shift + rng.uniform(-15.0, 15.0) for _ in range(n)]
        adversarial_cases.append((f"rand_{k}", xs))

    max_err_fp64 = 0.0
    max_sum_err_fp64 = 0.0
    cases_checked = 0

    for name, xs in adversarial_cases:
        ref_m, ref_d, ref_p = decimal_safe_softmax(xs)
        for mode, ts in (("safe64", 4), ("online64", 4), ("tiled64", 7)):
            res = run_cpp_softmax(cli_path, mode, xs, tile_size=ts)
            if not (math.isfinite(res["m"]) and math.isfinite(res["d"])):
                raise AssertionError(f"{name}/{mode}: non-finite state")
            if abs(res["m"] - ref_m) > 1e-12:
                raise AssertionError(f"{name}/{mode}: max mismatch {res['m']} vs {ref_m}")
            if not (1.0 - 1e-12 <= res["d"] <= len(xs) + 1e-12):
                raise AssertionError(f"{name}/{mode}: normalizer {res['d']} out of [1, {len(xs)}]")
            sum_err = abs(sum(res["probs"]) - 1.0)
            max_sum_err_fp64 = max(max_sum_err_fp64, sum_err)
            if sum_err > 1e-12:
                raise AssertionError(f"{name}/{mode}: sum error {sum_err}")
            for p_cpp, p_ref in zip(res["probs"], ref_p):
                err = abs(p_cpp - p_ref)
                max_err_fp64 = max(max_err_fp64, err)
                if err > 1e-12:
                    raise AssertionError(f"{name}/{mode}: prob error {err}")
            cases_checked += 1

    # Attention differential cases
    max_attn_err_fp64 = 0.0
    attn_checked = 0
    for k in range(25):
        n = rng.randint(1, 64)
        shift = rng.choice([-750.0, 0.0, 750.0])
        scores = [shift + rng.uniform(-12.0, 12.0) for _ in range(n)]
        values = [rng.uniform(-10.0, 10.0) for _ in range(n)]
        ref_out = decimal_attention_1d(scores, values)
        for ts in (1, 3, 8, 32):
            res = run_cpp_attention(cli_path, "attention64", scores, values, tile_size=ts)
            err = abs(res["output"] - ref_out)
            max_attn_err_fp64 = max(max_attn_err_fp64, err)
            if err > 1e-11:
                raise AssertionError(f"attn_{k}/ts={ts}: output error {err}")
            lo, hi = min(values), max(values)
            if not (lo - 1e-11 <= res["output"] <= hi + 1e-11):
                raise AssertionError(f"attn_{k}/ts={ts}: convex bound violated")
            attn_checked += 1

    return {
        "softmax_runs_checked": cases_checked,
        "attention_runs_checked": attn_checked,
        "max_prob_abs_err_fp64": max_err_fp64,
        "max_sum_err_fp64": max_sum_err_fp64,
        "max_attn_abs_err_fp64": max_attn_err_fp64,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Differential verification of C++ softmax/attention CLI.")
    parser.add_argument("--cli", required=True, help="Path to compiled softmax_cli binary")
    parser.add_argument("--num-random", type=int, default=40, help="Number of randomized softmax vectors")
    args = parser.parse_args()

    summary = run_differential_suite(Path(args.cli), num_random=args.num_random)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
