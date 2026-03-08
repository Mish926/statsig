"""
decision_engine.py — Synthesizes ALL experiment checks into a structured GO/NO-GO decision.

This is what separates a junior DS (p < 0.05 = ship) from a senior DS.
Real companies use a checklist like this before any experiment ships.

Checks:
  1. SRM (experiment validity)
  2. Statistical significance
  3. Practical significance (effect >= MDE)
  4. Bayesian confirmation (P(treatment better) >= threshold)
  5. Novelty effect (is the lift stable over time?)
  6. Power (was experiment adequately sized?)
  7. Multiple testing correction (if part of a batch)

Reference: Kohavi, Tang, Xu — "Trustworthy Online Controlled Experiments"
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional
from scipy import stats


@dataclass
class CheckResult:
    name: str
    passed: bool
    status: str        # "pass", "warn", "fail", "skip"
    value: str         # human-readable metric value
    threshold: str     # what it needed to be
    explanation: str


@dataclass
class DecisionReport:
    decision: str                  # "SHIP", "NO_SHIP", "INCONCLUSIVE", "INVALID"
    decision_label: str            # emoji + label for UI
    confidence: str                # "HIGH", "MEDIUM", "LOW"
    checks: List[CheckResult]
    checks_passed: int
    checks_total: int
    checks_warned: int
    checks_failed: int
    # Key metrics
    control_rate: float
    treatment_rate: float
    absolute_lift: float
    relative_lift_pct: float
    p_value: float
    prob_treatment_better: float
    # Narrative
    headline: str
    reasoning: str
    next_steps: List[str]


def run_decision_engine(
    # Core experiment data
    control_conversions: int,
    control_n: int,
    treatment_conversions: int,
    treatment_n: int,
    # Thresholds (all have sensible defaults)
    alpha: float = 0.05,
    mde_relative: float = 0.01,
    bayesian_threshold: float = 0.95,
    target_power: float = 0.80,
    # Optional enrichment
    prob_treatment_better: Optional[float] = None,
    novelty_detected: Optional[bool] = None,
    srm_p_value: Optional[float] = None,
    corrected_p_value: Optional[float] = None,
) -> DecisionReport:
    """
    Run all checks and produce a final GO/NO-GO decision.
    """
    control_rate = control_conversions / control_n
    treatment_rate = treatment_conversions / treatment_n
    absolute_lift = treatment_rate - control_rate
    relative_lift = absolute_lift / control_rate * 100 if control_rate > 0 else 0

    # ── Compute stats ───────────────────────────────────────────────────────
    p_pool = (control_conversions + treatment_conversions) / (control_n + treatment_n)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / control_n + 1 / treatment_n))
    z_stat = absolute_lift / se if se > 0 else 0
    p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

    # Bayesian (Beta-Binomial closed form)
    if prob_treatment_better is None:
        prob_treatment_better = _fast_bayesian(
            control_conversions, control_n, treatment_conversions, treatment_n
        )

    # Power
    p2 = control_rate * (1 + mde_relative)
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(target_power)
    p_avg = (control_rate + p2) / 2
    required_n = int(np.ceil(
        (z_a * np.sqrt(2 * p_avg * (1 - p_avg)) +
         z_b * np.sqrt(control_rate * (1 - control_rate) + p2 * (1 - p2))) ** 2
        / (p2 - control_rate) ** 2
    ))
    adequately_powered = min(control_n, treatment_n) >= required_n

    # MDE
    mde_absolute = control_rate * mde_relative
    practically_significant = abs(absolute_lift) >= mde_absolute

    # ── Run checks ──────────────────────────────────────────────────────────
    checks: List[CheckResult] = []

    # 1. SRM
    if srm_p_value is not None:
        srm_pass = srm_p_value >= 0.01
        checks.append(CheckResult(
            name="Sample Ratio Mismatch",
            passed=srm_pass,
            status="pass" if srm_pass else "fail",
            value=f"p={srm_p_value:.4f}",
            threshold="p ≥ 0.01",
            explanation="Traffic split matches expected 50/50 assignment." if srm_pass
                else "⚠️  Groups received unequal traffic — possible assignment bug.",
        ))
    else:
        total = control_n + treatment_n
        expected = total / 2
        chi2 = ((control_n - expected)**2 + (treatment_n - expected)**2) / expected
        srm_p = 1 - stats.chi2.cdf(chi2, df=1)
        srm_pass = srm_p >= 0.01
        checks.append(CheckResult(
            name="Sample Ratio Mismatch",
            passed=srm_pass,
            status="pass" if srm_pass else "warn",
            value=f"p={srm_p:.4f}",
            threshold="p ≥ 0.01",
            explanation="Traffic split is balanced." if srm_pass
                else "Slight imbalance detected — investigate logging.",
        ))

    # 2. Statistical significance
    stat_sig = p_value < alpha
    checks.append(CheckResult(
        name="Statistical Significance",
        passed=stat_sig,
        status="pass" if stat_sig else ("warn" if p_value < 0.15 else "fail"),
        value=f"p={p_value:.4f}",
        threshold=f"p < {alpha}",
        explanation=f"Result is {'statistically significant' if stat_sig else 'not statistically significant'} at α={alpha}.",
    ))

    # 3. Effect direction
    positive_direction = absolute_lift > 0
    checks.append(CheckResult(
        name="Effect Direction",
        passed=positive_direction,
        status="pass" if positive_direction else "fail",
        value=f"{relative_lift:+.2f}%",
        threshold="> 0%",
        explanation=f"Treatment {'improves' if positive_direction else 'degrades'} the metric by {abs(relative_lift):.2f}%.",
    ))

    # 4. Practical significance
    checks.append(CheckResult(
        name="Practical Significance",
        passed=practically_significant,
        status="pass" if practically_significant else ("warn" if abs(absolute_lift) >= mde_absolute * 0.5 else "fail"),
        value=f"|lift|={abs(absolute_lift)*100:.4f}pp",
        threshold=f"≥ {mde_absolute*100:.4f}pp ({mde_relative*100:.0f}% MDE)",
        explanation=f"Effect is {'large enough to justify shipping' if practically_significant else 'too small — may not be worth the engineering cost'}.",
    ))

    # 5. Bayesian confirmation
    bayes_pass = prob_treatment_better >= bayesian_threshold
    checks.append(CheckResult(
        name="Bayesian Confirmation",
        passed=bayes_pass,
        status="pass" if bayes_pass else ("warn" if prob_treatment_better >= 0.80 else "fail"),
        value=f"P(B>A)={prob_treatment_better:.1%}",
        threshold=f"≥ {bayesian_threshold:.0%}",
        explanation=f"{prob_treatment_better:.1%} probability treatment is better than control.",
    ))

    # 6. Power
    checks.append(CheckResult(
        name="Adequate Power",
        passed=adequately_powered,
        status="pass" if adequately_powered else "warn",
        value=f"N={min(control_n,treatment_n):,}",
        threshold=f"≥ {required_n:,} for {mde_relative*100:.0f}% MDE",
        explanation=f"Experiment {'was' if adequately_powered else 'was NOT'} sized to detect the target MDE.",
    ))

    # 7. Novelty effect
    if novelty_detected is not None:
        checks.append(CheckResult(
            name="Novelty Effect",
            passed=not novelty_detected,
            status="warn" if novelty_detected else "pass",
            value="Detected" if novelty_detected else "Not detected",
            threshold="Not detected",
            explanation="Early lift may decay over time — consider holdout." if novelty_detected
                else "Effect is stable across experiment duration.",
        ))

    # 8. Multiple testing
    if corrected_p_value is not None:
        mt_pass = corrected_p_value < alpha
        checks.append(CheckResult(
            name="Multiple Testing Correction",
            passed=mt_pass,
            status="pass" if mt_pass else "warn",
            value=f"adj p={corrected_p_value:.4f}",
            threshold=f"< {alpha}",
            explanation="Significance holds after BH correction." if mt_pass
                else "Significance lost after multiple testing correction.",
        ))

    # ── Final decision ──────────────────────────────────────────────────────
    n_passed = sum(1 for c in checks if c.status == "pass")
    n_warned = sum(1 for c in checks if c.status == "warn")
    n_failed = sum(1 for c in checks if c.status == "fail")

    decision, label, confidence, headline, reasoning, next_steps = _make_decision(
        checks, stat_sig, practically_significant, positive_direction,
        prob_treatment_better, bayesian_threshold, p_value,
        absolute_lift, relative_lift, control_rate, treatment_rate,
        novelty_detected,
    )

    return DecisionReport(
        decision=decision,
        decision_label=label,
        confidence=confidence,
        checks=checks,
        checks_passed=n_passed,
        checks_total=len(checks),
        checks_warned=n_warned,
        checks_failed=n_failed,
        control_rate=round(control_rate, 6),
        treatment_rate=round(treatment_rate, 6),
        absolute_lift=round(absolute_lift, 6),
        relative_lift_pct=round(relative_lift, 4),
        p_value=round(p_value, 6),
        prob_treatment_better=round(prob_treatment_better, 4),
        headline=headline,
        reasoning=reasoning,
        next_steps=next_steps,
    )


def _make_decision(checks, stat_sig, prac_sig, positive, prob_t,
                   bayes_threshold, p_value, abs_lift, rel_lift,
                   ctrl_rate, trt_rate, novelty):

    # Hard fail: SRM severe
    srm_check = next((c for c in checks if c.name == "Sample Ratio Mismatch"), None)
    if srm_check and not srm_check.passed and "possible assignment bug" in srm_check.explanation:
        return (
            "INVALID",
            "🚫 INVALID — DO NOT ANALYZE",
            "LOW",
            "Experiment is invalid due to Sample Ratio Mismatch.",
            "A significant traffic imbalance was detected, indicating a likely bug in experiment assignment or logging. Results cannot be trusted.",
            ["Audit experiment assignment logic", "Check for redirect bugs or bot traffic", "Rerun the experiment after fixing the issue"],
        )

    # Hard fail: negative and significant
    if stat_sig and not positive:
        return (
            "NO_SHIP",
            "🚫 DO NOT SHIP",
            "HIGH",
            f"Treatment significantly degrades conversion by {abs(rel_lift):.2f}%.",
            f"The new page reduces conversions from {ctrl_rate:.2%} to {trt_rate:.2%} — a {abs(abs_lift)*100:.4f}pp drop. Result is statistically significant (p={p_value:.4f}) and confirmed by Bayesian analysis ({1-prob_t:.1%} probability control is better).",
            ["Revert or discard the treatment", "Investigate what caused the degradation", "Run qualitative research on the new design"],
        )

    # Positive, stat sig, prac sig, bayesian confirms
    if stat_sig and positive and prac_sig and prob_t >= bayes_threshold:
        confidence = "HIGH" if not novelty else "MEDIUM"
        novelty_note = " Monitor for novelty effect decay post-launch." if novelty else ""
        return (
            "SHIP",
            "✅ SHIP IT",
            confidence,
            f"Treatment improves conversion by {rel_lift:.2f}% — both statistically and practically significant.",
            f"All key checks passed. Conversion improved from {ctrl_rate:.2%} to {trt_rate:.2%} (+{abs_lift*100:.4f}pp). p={p_value:.4f}, P(B>A)={prob_t:.1%}.{novelty_note}",
            ["Ship to 100% of traffic", "Monitor post-launch metrics for 2 weeks", "Log results in experiment tracker"],
        )

    # Stat sig, positive, but not practically significant
    if stat_sig and positive and not prac_sig:
        return (
            "NO_SHIP",
            "⚠️  DO NOT SHIP (negligible effect)",
            "MEDIUM",
            f"Statistically significant but effect ({rel_lift:.2f}%) is below business MDE threshold.",
            f"With {min(checks[0].value, '') or 'large'} sample size, even tiny differences become significant. The actual lift ({abs_lift*100:.4f}pp) is too small to justify shipping costs.",
            ["Set a higher MDE threshold for future experiments", "Investigate whether a larger design change could produce a meaningful lift", "Archive experiment results"],
        )

    # Trending positive, not sig yet
    if not stat_sig and positive and p_value < 0.15:
        return (
            "INCONCLUSIVE",
            "🔄 INCONCLUSIVE — NEEDS MORE DATA",
            "LOW",
            f"Trending positive ({rel_lift:+.2f}%) but not yet statistically significant.",
            f"Current p={p_value:.4f} is trending but hasn't crossed α=0.05. Bayesian P(B>A)={prob_t:.1%}. The experiment may simply need more runtime.",
            ["Extend experiment runtime", "Do not peek — use sequential testing boundaries", "Revisit in 3–5 days"],
        )

    # No effect
    return (
        "NO_SHIP",
        "❌ NO EFFECT DETECTED",
        "HIGH",
        "No meaningful difference between control and treatment.",
        f"p={p_value:.4f} provides no evidence of a treatment effect. Conversion rates are nearly identical ({ctrl_rate:.2%} vs {trt_rate:.2%}).",
        ["Archive experiment", "Explore larger design changes", "Consider qualitative research to identify better intervention points"],
    )


def _fast_bayesian(c_conv, c_n, t_conv, t_n, n_samples=50_000):
    """Fast Beta-Binomial Monte Carlo for decision engine."""
    rng = np.random.default_rng(42)
    c_samples = rng.beta(1 + c_conv, 1 + (c_n - c_conv), n_samples)
    t_samples = rng.beta(1 + t_conv, 1 + (t_n - t_conv), n_samples)
    return float(np.mean(t_samples > c_samples))
