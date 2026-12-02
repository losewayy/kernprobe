"""Statistical A/B comparison across matching bench_report.v1.json reports."""

from __future__ import annotations

import math
from typing import Any, Sequence

from kernprobe.device import normalize_device_uuid
from kernprobe.schema import finite_number, has_valid_timing


def _to_us(value: float, unit: str) -> float:
    if unit == "us":
        return float(value)
    if unit == "ms":
        return float(value) * 1000.0
    if unit == "ns":
        return float(value) / 1000.0
    raise ValueError(f"Unsupported timing unit {unit!r}")


def mann_whitney_u(samples_a: Sequence[float], samples_b: Sequence[float]) -> dict[str, float]:
    """Compute two-sided Mann-Whitney U statistic and normal-approx p-value."""
    na = len(samples_a)
    nb = len(samples_b)
    if na == 0 or nb == 0:
        raise ValueError("Sample sequences must be non-empty")

    combined = [(float(x), 0) for x in samples_a] + [(float(y), 1) for y in samples_b]
    combined.sort(key=lambda item: item[0])

    ranks_a = 0.0
    tie_correction = 0.0
    i = 0
    n = na + nb
    while i < n:
        j = i + 1
        while j < n and combined[j][0] == combined[i][0]:
            j += 1
        t = j - i
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if combined[k][1] == 0:
                ranks_a += avg_rank
        if t > 1:
            tie_correction += t * t * t - t
        i = j

    u_a = ranks_a - na * (na + 1) / 2.0
    u_b = na * nb - u_a
    u_stat = min(u_a, u_b)

    mu = na * nb / 2.0
    var_factor = (n + 1.0) - (tie_correction / (n * (n - 1.0)) if n > 1 else 0.0)
    sigma = math.sqrt(max(0.0, na * nb * var_factor / 12.0))
    if sigma == 0.0:
        return {"u_stat": round(u_stat, 4), "z_score": 0.0, "p_value": 1.0}

    z = (u_stat - mu) / sigma
    # Two-sided normal survival approximation via erfc
    p_val = math.erfc(abs(z) / math.sqrt(2.0))
    return {
        "u_stat": round(u_stat, 4),
        "z_score": round(z, 6),
        "p_value": round(min(1.0, max(0.0, p_val)), 8),
    }


def _summary_mann_whitney_approx(
    med_a: float,
    iqr_a: float,
    n_a: int,
    med_b: float,
    iqr_b: float,
    n_b: int,
) -> dict[str, float]:
    """Non-parametric normal-approx U / z-test derived from median, IQR, and sample counts."""
    sigma_a = (iqr_a / 1.349) if iqr_a > 0 else max(med_a * 1e-4, 1e-9)
    sigma_b = (iqr_b / 1.349) if iqr_b > 0 else max(med_b * 1e-4, 1e-9)
    se = math.sqrt((sigma_a ** 2) / max(1, n_a) + (sigma_b ** 2) / max(1, n_b))
    if se <= 0.0:
        return {"z_score": 0.0, "p_value": 1.0}
    # Shift-location z scaled for median variance (~pi/2 * sigma^2/n)
    z = (med_b - med_a) / (se * math.sqrt(math.pi / 2.0))
    p_val = math.erfc(abs(z) / math.sqrt(2.0))
    return {
        "z_score": round(z, 6),
        "p_value": round(min(1.0, max(0.0, p_val)), 8),
    }


def _workload_contract(report: dict, entry: dict) -> dict:
    backend = entry.get("backend")
    physical_backend = "cuda" if backend in ("pytorch", "triton") else backend
    methodology = report.get("methodology", {})
    resolved = methodology.get("resolved_backend", physical_backend)
    index = entry.get("device_index")
    devices = [
        device for device in report.get("hardware", {}).get("devices", [])
        if device.get("backend") == resolved and (index is None or device.get("index") == index)
    ]
    device = devices[0] if len(devices) == 1 else {}
    if resolved == "cpu":
        identity = device.get("name") or report.get("hardware", {}).get("host", {}).get("cpu_model")
    else:
        identity = normalize_device_uuid(device.get("device_uuid"))
    return {
        "name": entry.get("name"),
        "shape": entry.get("shape"),
        "dtype": entry.get("dtype"),
        "backend": backend,
        "resolved_backend": resolved,
        "device_identity": identity,
    }


def _timing_contract(report: dict) -> dict:
    methodology = report.get("methodology") or {}
    timer = methodology.get("timer_backend")
    if timer == "cuda_graph_split" and report.get("tool", {}).get("name") == "kernprobe":
        # Older kernprobe versions reported the optional secondary measurement
        # here, even though primary samples were timed by ordinary CUDA events.
        timer = "cuda_event"
    flush = methodology.get("l2_flush") or {}
    enabled = flush.get("enabled")
    buffer_bytes = flush.get("buffer_bytes") if enabled is True else 0
    interleave = methodology.get("interleaved_ab") or {}
    interleaved = interleave.get("enabled")
    pattern = interleave.get("pattern") if interleaved is True else "none"
    warmup = interleave.get("warmup_iters")
    return {
        "timer_backend": timer,
        "l2_flush_enabled": enabled if type(enabled) is bool else None,
        "l2_flush_buffer_bytes": buffer_bytes if type(buffer_bytes) is int and buffer_bytes >= 0 else None,
        "interleaved_ab": interleaved if type(interleaved) is bool else None,
        "interleaved_pattern": pattern if isinstance(pattern, str) and pattern else None,
        "warmup_iters": warmup if type(warmup) is int and warmup >= 0 else None,
    }


def compare_reports(
    base_report: dict[str, Any],
    target_report: dict[str, Any],
    regression_threshold_pct: float = 5.0,
    alpha: float = 0.05,
    *,
    strict_contract: bool = False,
) -> dict[str, Any]:
    """Compare two bench_report.v1.json dicts across matching benchmark IDs."""
    if finite_number(regression_threshold_pct) is None or regression_threshold_pct < 0:
        raise ValueError("Regression threshold must be finite and nonnegative")
    if finite_number(alpha) is None or not 0 < alpha < 1:
        raise ValueError("Significance alpha must be finite and between 0 and 1")
    base_map: dict[str, dict[str, Any]] = {
        b["id"]: b for b in base_report.get("benchmarks", []) if isinstance(b, dict) and "id" in b
    }
    target_map: dict[str, dict[str, Any]] = {
        b["id"]: b for b in target_report.get("benchmarks", []) if isinstance(b, dict) and "id" in b
    }

    common_ids = [bid for bid in target_map if bid in base_map]
    only_base = [bid for bid in base_map if bid not in target_map]
    missing_expected = [bid for bid in only_base if base_map[bid].get("status") not in ("skip", "skipped")]
    only_target = [bid for bid in target_map if bid not in base_map]

    comparisons: list[dict[str, Any]] = []
    regressions = 0
    improvements = 0
    unchanged = 0
    comparable = 0
    incomparable_ids: list[str] = []

    for bid in common_ids:
        b_entry = base_map[bid]
        t_entry = target_map[bid]

        b_tim = b_entry.get("timing")
        t_tim = t_entry.get("timing")

        entry_res: dict[str, Any] = {
            "id": bid,
            "suite": t_entry.get("suite", b_entry.get("suite", "")),
            "name": t_entry.get("name", b_entry.get("name", bid)),
            "backend": t_entry.get("backend", b_entry.get("backend", "")),
            "base_status": b_entry.get("status"),
            "target_status": t_entry.get("status"),
        }

        if b_entry.get("status") not in ("skip", "skipped"):
            base_contract = _workload_contract(base_report, b_entry)
            target_contract = _workload_contract(target_report, t_entry)
            if has_valid_timing(b_entry) and has_valid_timing(t_entry):
                base_contract.update(_timing_contract(base_report))
                target_contract.update(_timing_contract(target_report))
            mismatches = {}
            for field, base_value in base_contract.items():
                target_value = target_contract[field]
                missing = base_value in (None, "") or target_value in (None, "")
                if (strict_contract and missing) or (not missing and base_value != target_value):
                    mismatches[field] = {"base": base_value, "target": target_value}
            if mismatches:
                entry_res.update(verdict="incomparable", contract_mismatches=mismatches)
                incomparable_ids.append(bid)
                comparisons.append(entry_res)
                continue

        # Check numerical regression if audit blocks exist
        b_aud = b_entry.get("numerical_audit")
        t_aud = t_entry.get("numerical_audit")
        num_regression = False
        if b_aud and t_aud:
            if b_aud.get("passed") is True and t_aud.get("passed") is False:
                num_regression = True
            entry_res["numerical_delta"] = {
                "base_passed": b_aud.get("passed"),
                "target_passed": t_aud.get("passed"),
                "base_rel_l2": b_aud.get("rel_l2"),
                "target_rel_l2": t_aud.get("rel_l2"),
            }

        base_passed = b_entry.get("status") == "pass"
        target_passed = t_entry.get("status") == "pass"
        base_timed = has_valid_timing(b_entry)
        target_timed = has_valid_timing(t_entry)
        lost_result = base_passed and (
            not target_passed or (base_timed and not target_timed) or (b_aud and not t_aud)
        )
        if base_passed and target_passed and base_timed and target_timed:
            comparable += 1
            b_unit = b_tim["unit"]
            t_unit = t_tim["unit"]
            b_med = _to_us(b_tim["median"], b_unit)
            t_med = _to_us(t_tim["median"], t_unit)
            b_iqr = _to_us(b_tim["iqr"], b_unit)
            t_iqr = _to_us(t_tim["iqr"], t_unit)
            b_p95 = _to_us(b_tim["p95"], b_unit)
            t_p95 = _to_us(t_tim["p95"], t_unit)

            b_ci = b_tim["bootstrap_ci"]
            t_ci = t_tim["bootstrap_ci"]
            b_low = _to_us(b_ci["low"], b_unit)
            b_high = _to_us(b_ci["high"], b_unit)
            t_low = _to_us(t_ci["low"], t_unit)
            t_high = _to_us(t_ci["high"], t_unit)

            ci_overlap = max(b_low, t_low) <= min(b_high, t_high)

            if isinstance(b_tim.get("samples"), list) and isinstance(t_tim.get("samples"), list) and b_tim["samples"] and t_tim["samples"]:
                b_samps = [_to_us(x, b_unit) for x in b_tim["samples"]]
                t_samps = [_to_us(x, t_unit) for x in t_tim["samples"]]
                stat = mann_whitney_u(b_samps, t_samps)
                stat_method = "mann_whitney_u_exact"
            else:
                stat = _summary_mann_whitney_approx(
                    b_med, b_iqr, int(b_tim["samples_count"]),
                    t_med, t_iqr, int(t_tim["samples_count"]),
                )
                stat_method = "summary_iqr_z"

            delta_us = t_med - b_med
            delta_pct = (delta_us / b_med * 100.0) if b_med > 0.0 else 0.0
            speedup = (b_med / t_med) if t_med > 0.0 else 1.0
            significant = (not ci_overlap) or (stat["p_value"] < alpha)

            if num_regression or lost_result or (delta_pct > regression_threshold_pct and significant):
                verdict = "regression"
                regressions += 1
            elif delta_pct < -regression_threshold_pct and significant:
                verdict = "improvement"
                improvements += 1
            elif abs(delta_pct) > regression_threshold_pct and not significant:
                verdict = "noisy_overlap"
                unchanged += 1
            else:
                verdict = "unchanged"
                unchanged += 1

            entry_res.update(
                {
                    "base_median_us": round(b_med, 4),
                    "target_median_us": round(t_med, 4),
                    "base_p95_us": round(b_p95, 4),
                    "target_p95_us": round(t_p95, 4),
                    "delta_us": round(delta_us, 4),
                    "delta_pct": round(delta_pct, 2),
                    "speedup": round(speedup, 4),
                    "ci_overlap": ci_overlap,
                    "stat_method": stat_method,
                    "p_value": stat["p_value"],
                    "z_score": stat["z_score"],
                    "verdict": verdict,
                }
            )
            if "u_stat" in stat:
                entry_res["u_stat"] = stat["u_stat"]
        else:
            if base_passed and b_aud and b_aud.get("passed") is True and t_aud and isinstance(t_aud.get("passed"), bool):
                comparable += 1
            if num_regression or lost_result:
                verdict = "regression"
                regressions += 1
            else:
                verdict = "unchanged"
                unchanged += 1
            entry_res["verdict"] = verdict

        comparisons.append(entry_res)

    return {
        "schema_version": "kernprobe_compare.v1",
        "regression_threshold_pct": regression_threshold_pct,
        "alpha": alpha,
        "summary": {
            "matched_count": len(common_ids),
            "comparable_count": comparable,
            "incomparable_count": len(incomparable_ids),
            "missing_expected_count": len(missing_expected),
            "only_in_base": len(only_base),
            "only_in_target": len(only_target),
            "improvements": improvements,
            "regressions": regressions,
            "unchanged": unchanged,
            "has_regression": regressions > 0,
        },
        "only_base_ids": only_base,
        "missing_expected_ids": missing_expected,
        "incomparable_ids": incomparable_ids,
        "only_target_ids": only_target,
        "comparisons": comparisons,
    }


def format_compare_markdown(result: dict[str, Any]) -> str:
    """Render a compare_reports result dict as a clean Markdown table."""
    s = result["summary"]
    lines = [
        "# kernprobe A/B Comparison Report",
        "",
        (
            f"- Matched benchmarks: **{s['matched_count']}** | "
            f"Improvements: **{s['improvements']}** | "
            f"Regressions: **{s['regressions']}** | "
            f"Unchanged/Noisy: **{s['unchanged']}**"
        ),
        "",
        "| ID | Backend | Base (us) | Target (us) | Delta % | Speedup | CI Overlap | p-value | Verdict |",
        "|---|---|---:|---:|---:|---:|:---:|---:|---|",
    ]
    if not s["comparable_count"]:
        lines[3:3] = ["- No comparable measurements or numerical audit results."]
    if result["missing_expected_ids"]:
        missing = ", ".join(f"`{bid}`" for bid in result["missing_expected_ids"])
        lines[3:3] = [f"- Missing expected baseline benchmarks: {missing}"]
    for comparison in result["comparisons"]:
        if comparison.get("contract_mismatches"):
            fields = ", ".join(comparison["contract_mismatches"])
            lines[3:3] = [f"- Incomparable benchmark `{comparison['id']}` ({fields})."]
    for c in result["comparisons"]:
        b_us = f"{c['base_median_us']:.3f}" if "base_median_us" in c else "-"
        t_us = f"{c['target_median_us']:.3f}" if "target_median_us" in c else "-"
        dpct = f"{c['delta_pct']:+.2f}%" if "delta_pct" in c else "-"
        spd = f"{c['speedup']:.3f}x" if "speedup" in c else "-"
        ov = "yes" if c.get("ci_overlap") else ("no" if "ci_overlap" in c else "-")
        pv = f"{c['p_value']:.4g}" if "p_value" in c else "-"
        lines.append(
            f"| `{c['id']}` | {c.get('backend', '')} | {b_us} | {t_us} | {dpct} | {spd} | {ov} | {pv} | **{c['verdict']}** |"
        )
    return "\n".join(lines) + "\n"
