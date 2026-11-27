"""Compare next-token distributions on a shared, teacher-forced token sequence."""

from __future__ import annotations

import math
from statistics import mean

import numpy as np

from kernprobe.schema import validate_token_ids

_PHASES = ("prefill", "decode", "verify")


def _rows(capture: dict, size: int, side: str) -> dict[int, dict]:
    rows = capture.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{side} rows must be a nonempty array")
    indexed = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{side} rows must contain objects")
        position = row.get("position")
        if type(position) is not int or not 1 <= position < size or position in indexed:
            raise ValueError(f"{side} has an invalid or duplicate scored position: {position}")
        if row.get("phase") not in _PHASES:
            raise ValueError(f"{side} has an invalid phase at position {position}")
        indexed[position] = row
    return indexed


def _logits(row: dict, side: str) -> np.ndarray:
    logits = np.asarray(row.get("logits"))
    if logits.ndim != 1 or logits.size < 2 or logits.dtype.kind not in "iuf" or not np.isfinite(logits).all():
        raise ValueError(f"{side} logits at position {row['position']} must be a vector of finite numbers")
    return logits.astype(np.float64, copy=False)


def _distribution(logits: np.ndarray) -> tuple[np.ndarray, int, float]:
    top = int(np.argmax(logits))
    centered = logits - logits[top]
    margin = -float(np.partition(centered, -2)[-2])
    return centered - np.log(np.exp(centered).sum()), top, margin


def _summarize(rows: list[dict]) -> dict:
    klds = [row["kld"] for row in rows]
    try:
        base_ppl = math.exp(mean(row["base_nll"] for row in rows))
        target_ppl = math.exp(mean(row["target_nll"] for row in rows))
    except OverflowError as exc:
        raise ValueError("Perplexity exceeds the floating-point range") from exc
    mismatches = [row for row in rows if row["base_top1_id"] != row["target_top1_id"]]
    return {
        "count": len(rows),
        "mean_kld": mean(klds), "p95_kld": float(np.percentile(klds, 95)), "max_kld": max(klds),
        "base_ppl": base_ppl, "target_ppl": target_ppl, "ppl_delta": target_ppl - base_ppl,
        "top1_match_rate": (len(rows) - len(mismatches)) / len(rows),
        "near_tie_count": sum(row["near_tie"] for row in rows),
        "near_tie_mismatch_count": sum(row["near_tie"] for row in mismatches),
        "first_top1_mismatch": mismatches[0] if mismatches else None,
    }


def evaluate_quality(base: dict, target: dict, *, near_tie_margin: float = 0.1) -> dict:
    """Score D_KL(base || target) and ground-truth PPL, bucketed by target phase."""
    if not math.isfinite(near_tie_margin) or near_tie_margin < 0:
        raise ValueError("near_tie_margin must be finite and nonnegative")
    tokens = validate_token_ids(base.get("token_ids"), "base token_ids")
    if tokens != validate_token_ids(target.get("token_ids"), "target token_ids"):
        raise ValueError("Both captures must contain identical token_ids")
    a_rows, b_rows = _rows(base, len(tokens), "Base"), _rows(target, len(tokens), "Target")
    if a_rows.keys() != b_rows.keys():
        raise ValueError("Both captures must score the same positions")

    buckets: dict[str, list[dict]] = {phase: [] for phase in _PHASES}
    vocab_size = None
    for position in sorted(a_rows):
        a, b = a_rows[position], b_rows[position]
        if (a["phase"] == "prefill") != (b["phase"] == "prefill"):
            raise ValueError(f"Prefill can only pair with prefill (position {position})")
        logits_a, logits_b = _logits(a, "Base"), _logits(b, "Target")
        if vocab_size is None:
            vocab_size = logits_a.size
            if max(tokens) >= vocab_size:
                raise ValueError("token_ids contains an ID outside the vocabulary")
        if logits_a.size != vocab_size or logits_b.size != vocab_size:
            raise ValueError(f"Vocabulary size mismatch at position {position}")
        token = tokens[position]
        try:
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                log_a, top_a, margin_a = _distribution(logits_a)
                log_b, top_b, margin_b = _distribution(logits_b)
                kld = max(0.0, float(np.exp(log_a) @ (log_a - log_b)))
        except FloatingPointError as exc:
            raise ValueError(f"Logit range is too large at position {position}") from exc
        buckets[b["phase"]].append({
            "position": position, "token_id": token, "base_phase": a["phase"], "kld": kld,
            "base_nll": -float(log_a[token]), "target_nll": -float(log_b[token]),
            "base_top1_id": top_a, "target_top1_id": top_b,
            "base_margin": margin_a, "target_margin": margin_b,
            "near_tie": min(margin_a, margin_b) <= near_tie_margin,
        })
    return {
        "near_tie_margin": near_tie_margin,
        "buckets": {phase: _summarize(rows) for phase, rows in buckets.items() if rows},
    }


def format_quality_markdown(result: dict) -> str:
    lines = [
        "# Paired logit quality", "",
        f"A top-two logit gap of {result['near_tie_margin']:.6g} or less counts as a near tie.", "",
        "| Phase | Tokens | Mean KLD | p95 KLD | Max KLD | Base PPL | Target PPL | PPL delta | Top-1 match | Near-tie mismatches |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for phase, row in result["buckets"].items():
        lines.append(
            f"| {phase} | {row['count']} | {row['mean_kld']:.6g} | {row['p95_kld']:.6g} | {row['max_kld']:.6g} | "
            f"{row['base_ppl']:.6g} | {row['target_ppl']:.6g} | {row['ppl_delta']:+.6g} | {row['top1_match_rate']:.2%} | "
            f"{row['near_tie_mismatch_count']} |"
        )
    for phase, row in result["buckets"].items():
        first = row["first_top1_mismatch"]
        if first:
            lines.extend([
                "", f"First {phase} top-1 mismatch at token index {first['position']}. "
                f"Base chose {first['base_top1_id']} (margin {first['base_margin']:.6g}), "
                f"target chose {first['target_top1_id']} (margin {first['target_margin']:.6g}).",
            ])
    return "\n".join(lines) + "\n"
