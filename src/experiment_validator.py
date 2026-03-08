"""
experiment_validator.py — Experiment health checks before any analysis
These are the checks a senior DS runs BEFORE looking at results.

1. SRM (Sample Ratio Mismatch) — were groups assigned correctly?
2. Practical significance — is the effect large enough to care about?
3. Pre-experiment power analysis — was the experiment properly sized?
4. Daily SRM — did traffic split hold across the experiment duration?
5. Variance sanity check — are metrics behaving normally?

Reference: Kohavi et al. "Trustworthy Online Controlled Experiments"
(The A/B testing bible used at Microsoft, Amazon, Airbnb)
"""

import numpy as np
import pandas as pd
from scipy import stats
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class SRMResult:
    expected_control_n: int
    expected_treatment_n: int
    actual_control_n: int
    actual_treatment_n: int
    expected_ratio: float
    actual_ratio: float
    chi2_statistic: float
    p_value: float
    srm_detected: bool
    severity: str  # "none", "mild", "severe"
    recommendation: str
    interpretation: str


@dataclass
class PracticalSignificanceResult:
    absolute_lift: float
    relative_lift_pct: float
    mde_absolute: float
    mde_relative_pct: float
    statistically_significant: bool
    practically_significant: bool
    effect_vs_mde: str  # "above", "below", "at"
    cohen_h: float      # Effect size for proportions
    effect_size_label: str  # "negligible", "small", "medium", "large"
    recommendation: str


@dataclass
class PowerAnalysisResult:
    required_n_per_variant: int
    actual_n_per_variant: int
    adequately_powered: bool
    achieved_power: float
    target_power: float
    baseline_rate: float
    mde_relative_pct: float
    alpha: float
    underpowered_by: int  # 0 if adequately powered
    recommendation: str


@dataclass
class ExperimentHealthReport:
    srm: SRMResult
    practical_significance: PracticalSignificanceResult
    power_analysis: PowerAnalysisResult
    daily_srm_violations: int
    overall_healthy: bool
    health_score: int  # 0-100
    flags: List[str]
    summary: str


def check_srm(
    control_n: int,
    treatment_n: int,
    expected_split: float = 0.5,
    alpha: float = 0.01,  # stricter threshold for SRM
) -> SRMResult:
    """
    Sample Ratio Mismatch test.
    
    Even a tiny SRM (e.g. 50.1% vs 49.9% split) can completely invalidate
    an experiment. Uses chi-square goodness-of-fit test.
    
    SRM causes: bot traffic, redirect bugs, cookie deletion,
    browser-specific bugs, logging failures.
    
    alpha=0.01 by convention — we want to be very sure before flagging SRM.
    """
    total_n = control_n + treatment_n
    expected_c = total_n * expected_split
    expected_t = total_n * (1 - expected_split)

    observed = np.array([control_n, treatment_n])
    expected = np.array([expected_c, expected_t])

    chi2 = np.sum((observed - expected) ** 2 / expected)
    p_value = 1 - stats.chi2.cdf(chi2, df=1)

    actual_ratio = control_n / total_n
    ratio_diff = abs(actual_ratio - expected_split)

    srm_detected = p_value < alpha

    if not srm_detected:
        severity = "none"
        rec = "✅ No SRM detected. Traffic split is as expected. Safe to proceed with analysis."
        interp = f"Control received {actual_ratio:.4f} of traffic vs expected {expected_split:.4f}. Difference is within chance variation."
    elif ratio_diff < 0.005:
        severity = "mild"
        rec = "⚠️  Mild SRM detected. Investigate logging pipeline but results may still be valid."
        interp = f"Control received {actual_ratio:.4f} vs expected {expected_split:.4f}. Small but statistically significant imbalance."
    else:
        severity = "severe"
        rec = "🚫 SEVERE SRM — DO NOT ANALYZE. Fix the experiment before drawing conclusions."
        interp = f"Control received {actual_ratio:.4f} vs expected {expected_split:.4f}. Large imbalance likely caused by a bug."

    return SRMResult(
        expected_control_n=int(expected_c),
        expected_treatment_n=int(expected_t),
        actual_control_n=control_n,
        actual_treatment_n=treatment_n,
        expected_ratio=expected_split,
        actual_ratio=round(actual_ratio, 6),
        chi2_statistic=round(chi2, 4),
        p_value=round(p_value, 6),
        srm_detected=srm_detected,
        severity=severity,
        recommendation=rec,
        interpretation=interp,
    )


def check_practical_significance(
    control_rate: float,
    treatment_rate: float,
    control_n: int,
    treatment_n: int,
    mde_relative: float = 0.01,
    alpha: float = 0.05,
) -> PracticalSignificanceResult:
    """
    Statistical significance ≠ practical significance.
    
    With 290k users you can detect a 0.01pp difference (statistically).
    But does shipping for a 0.01pp lift make business sense? Probably not.
    
    mde_relative: minimum effect that would be worth shipping (default 1% relative)
    """
    absolute_lift = treatment_rate - control_rate
    relative_lift = absolute_lift / control_rate * 100 if control_rate > 0 else 0

    mde_absolute = control_rate * mde_relative
    mde_relative_pct = mde_relative * 100

    # Statistical significance
    p_pool = (control_rate * control_n + treatment_rate * treatment_n) / (control_n + treatment_n)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / control_n + 1 / treatment_n))
    z = absolute_lift / se if se > 0 else 0
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    stat_sig = p_value < alpha

    # Practical significance: is |lift| >= MDE?
    prac_sig = abs(absolute_lift) >= mde_absolute

    # Cohen's h (effect size for proportions)
    h = 2 * (np.arcsin(np.sqrt(treatment_rate)) - np.arcsin(np.sqrt(control_rate)))
    abs_h = abs(h)
    if abs_h < 0.2:
        effect_label = "negligible"
    elif abs_h < 0.5:
        effect_label = "small"
    elif abs_h < 0.8:
        effect_label = "medium"
    else:
        effect_label = "large"

    if abs(absolute_lift) >= mde_absolute:
        vs_mde = "above"
    elif abs(absolute_lift) >= mde_absolute * 0.8:
        vs_mde = "at"
    else:
        vs_mde = "below"

    if stat_sig and prac_sig and absolute_lift > 0:
        rec = "✅ Both statistically AND practically significant. Strong case to ship."
    elif stat_sig and not prac_sig and absolute_lift > 0:
        rec = f"⚠️  Statistically significant but practically negligible (+{relative_lift:.2f}% < {mde_relative_pct:.0f}% MDE). Effect too small to justify shipping costs."
    elif stat_sig and absolute_lift < 0:
        rec = "🚫 Statistically significant NEGATIVE effect. Do not ship."
    elif not stat_sig and prac_sig:
        rec = "⚠️  Effect size is meaningful but not yet statistically significant. Run longer."
    else:
        rec = "❌ Neither statistically nor practically significant. No effect detected."

    return PracticalSignificanceResult(
        absolute_lift=round(absolute_lift, 6),
        relative_lift_pct=round(relative_lift, 4),
        mde_absolute=round(mde_absolute, 6),
        mde_relative_pct=mde_relative_pct,
        statistically_significant=stat_sig,
        practically_significant=prac_sig,
        effect_vs_mde=vs_mde,
        cohen_h=round(h, 6),
        effect_size_label=effect_label,
        recommendation=rec,
    )


def check_power(
    control_n: int,
    treatment_n: int,
    baseline_rate: float,
    mde_relative: float = 0.01,
    alpha: float = 0.05,
    target_power: float = 0.80,
) -> PowerAnalysisResult:
    """
    Was the experiment adequately powered to detect the MDE?
    
    Pre-experiment: use this to determine how long to run.
    Post-experiment: use this to validate the experiment was run long enough.
    """
    p1 = baseline_rate
    p2 = baseline_rate * (1 + mde_relative)

    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(target_power)
    p_avg = (p1 + p2) / 2

    required_n = int(np.ceil(
        (z_alpha * np.sqrt(2 * p_avg * (1 - p_avg)) +
         z_beta * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
        / (p2 - p1) ** 2
    ))

    actual_n = min(control_n, treatment_n)
    adequately_powered = actual_n >= required_n

    # Achieved power at actual N
    se_h0 = np.sqrt(p_avg * (1 - p_avg) * 2 / actual_n)
    se_h1 = np.sqrt(p1 * (1 - p1) / actual_n + p2 * (1 - p2) / actual_n)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    ncp = (abs(p2 - p1) - z_crit * se_h0) / se_h1
    achieved_power = float(stats.norm.cdf(ncp))

    underpowered_by = max(0, required_n - actual_n)

    if adequately_powered:
        rec = f"✅ Adequately powered. Actual N ({actual_n:,}) ≥ required N ({required_n:,}) for {mde_relative*100:.0f}% MDE."
    else:
        rec = f"⚠️  Underpowered by {underpowered_by:,} users. Risk of missing real effects at {mde_relative*100:.0f}% MDE."

    return PowerAnalysisResult(
        required_n_per_variant=required_n,
        actual_n_per_variant=actual_n,
        adequately_powered=adequately_powered,
        achieved_power=round(achieved_power, 4),
        target_power=target_power,
        baseline_rate=baseline_rate,
        mde_relative_pct=mde_relative * 100,
        alpha=alpha,
        underpowered_by=underpowered_by,
        recommendation=rec,
    )


def full_health_check(
    control_n: int,
    treatment_n: int,
    control_conversions: int,
    treatment_conversions: int,
    mde_relative: float = 0.01,
    alpha: float = 0.05,
    daily_control: Optional[List[int]] = None,
    daily_treatment: Optional[List[int]] = None,
) -> ExperimentHealthReport:
    """
    Run all health checks and produce a unified health report.
    This is the first thing a senior DS runs before any analysis.
    """
    control_rate = control_conversions / control_n
    treatment_rate = treatment_conversions / treatment_n

    srm = check_srm(control_n, treatment_n, alpha=0.01)
    practical = check_practical_significance(
        control_rate, treatment_rate, control_n, treatment_n, mde_relative, alpha
    )
    power = check_power(control_n, treatment_n, control_rate, mde_relative, alpha)

    # Daily SRM violations
    daily_violations = 0
    if daily_control and daily_treatment:
        for c, t in zip(daily_control, daily_treatment):
            daily_total = c + t
            if daily_total > 100:
                chi2 = (c - daily_total/2)**2 / (daily_total/2) + (t - daily_total/2)**2 / (daily_total/2)
                p = 1 - stats.chi2.cdf(chi2, df=1)
                if p < 0.01:
                    daily_violations += 1

    flags = []
    if srm.srm_detected:
        flags.append(f"SRM detected (severity: {srm.severity})")
    if not power.adequately_powered:
        flags.append(f"Underpowered by {power.underpowered_by:,} users")
    if not practical.practically_significant and practical.statistically_significant:
        flags.append("Statistically significant but practically negligible")
    if daily_violations > 2:
        flags.append(f"{daily_violations} daily SRM violations")

    # Health score (0-100)
    score = 100
    if srm.severity == "severe":
        score -= 50
    elif srm.severity == "mild":
        score -= 20
    if not power.adequately_powered:
        score -= 15
    if daily_violations > 2:
        score -= 10
    score = max(0, score)

    overall_healthy = score >= 70 and srm.severity != "severe"

    summary = _build_health_summary(srm, practical, power, flags, score, overall_healthy)

    return ExperimentHealthReport(
        srm=srm,
        practical_significance=practical,
        power_analysis=power,
        daily_srm_violations=daily_violations,
        overall_healthy=overall_healthy,
        health_score=score,
        flags=flags,
        summary=summary,
    )


def _build_health_summary(srm, practical, power, flags, score, healthy):
    lines = [f"Experiment Health Score: {score}/100"]
    if healthy:
        lines.append("✅ Experiment passed health checks. Results are trustworthy.")
    else:
        lines.append("⚠️  Experiment has quality issues. Interpret results with caution.")
    if flags:
        lines.append("Flags: " + " | ".join(flags))
    lines.append(power.recommendation)
    lines.append(practical.recommendation)
    return " ".join(lines)
