"""
business_impact.py — Convert statistical results into business impact
Quantifies: revenue lift, user impact, annualized value, ROI framing.
This is what separates a DS portfolio project from a textbook exercise.
"""

import numpy as np
from scipy import stats
from dataclasses import dataclass
from typing import Optional


@dataclass
class BusinessImpactResult:
    # Experiment inputs
    daily_traffic: int
    control_rate: float
    treatment_rate: float
    revenue_per_conversion: float
    experiment_days: int
    # Lift estimates
    absolute_lift: float
    relative_lift_pct: float
    # Revenue impact
    daily_revenue_impact: float
    monthly_revenue_impact: float
    annual_revenue_impact: float
    # User impact
    additional_conversions_per_day: float
    additional_conversions_per_month: float
    # Confidence intervals (on revenue)
    ci_lower_annual: float
    ci_upper_annual: float
    # Decision
    p_value: float
    significant: bool
    recommendation: str
    executive_summary: str


def compute_business_impact(
    daily_traffic: int,
    control_conversions: int,
    control_n: int,
    treatment_conversions: int,
    treatment_n: int,
    revenue_per_conversion: float,
    experiment_days: int = 14,
    alpha: float = 0.05,
) -> BusinessImpactResult:
    """
    Translate A/B test results into business impact metrics.

    Args:
        daily_traffic:           Total daily users (both variants)
        revenue_per_conversion:  Average revenue per converted user ($)
        experiment_days:         How long the experiment ran
    """
    p_c = control_conversions / control_n
    p_t = treatment_conversions / treatment_n
    lift = p_t - p_c

    # Statistical test
    p_pool = (control_conversions + treatment_conversions) / (control_n + treatment_n)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / control_n + 1 / treatment_n))
    z_stat = lift / se if se > 0 else 0.0
    p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

    # 95% CI on lift
    se_diff = np.sqrt(p_c * (1 - p_c) / control_n + p_t * (1 - p_t) / treatment_n)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    lift_ci_lower = lift - z_crit * se_diff
    lift_ci_upper = lift + z_crit * se_diff

    # Business metrics
    additional_conv_day = lift * daily_traffic
    daily_rev = additional_conv_day * revenue_per_conversion
    monthly_rev = daily_rev * 30
    annual_rev = daily_rev * 365

    ci_lower_annual = lift_ci_lower * daily_traffic * revenue_per_conversion * 365
    ci_upper_annual = lift_ci_upper * daily_traffic * revenue_per_conversion * 365

    rel_lift = lift / p_c * 100 if p_c > 0 else 0.0
    significant = p_value < alpha

    rec, summary = _build_recommendation(
        significant, lift, p_value, annual_rev, rel_lift, ci_lower_annual, ci_upper_annual
    )

    return BusinessImpactResult(
        daily_traffic=daily_traffic,
        control_rate=round(p_c, 6),
        treatment_rate=round(p_t, 6),
        revenue_per_conversion=revenue_per_conversion,
        experiment_days=experiment_days,
        absolute_lift=round(lift, 6),
        relative_lift_pct=round(rel_lift, 4),
        daily_revenue_impact=round(daily_rev, 2),
        monthly_revenue_impact=round(monthly_rev, 2),
        annual_revenue_impact=round(annual_rev, 2),
        additional_conversions_per_day=round(additional_conv_day, 1),
        additional_conversions_per_month=round(additional_conv_day * 30, 1),
        ci_lower_annual=round(ci_lower_annual, 2),
        ci_upper_annual=round(ci_upper_annual, 2),
        p_value=round(p_value, 6),
        significant=significant,
        recommendation=rec,
        executive_summary=summary,
    )


def _build_recommendation(
    significant, lift, p_value, annual_rev, rel_lift, ci_lower, ci_upper
):
    if significant and lift > 0:
        rec = "SHIP IT"
        summary = (
            f"Treatment drives a {rel_lift:.1f}% relative lift in conversion rate. "
            f"Estimated annual revenue impact: ${annual_rev:,.0f} "
            f"(95% CI: ${ci_lower:,.0f} – ${ci_upper:,.0f}). "
            f"Result is statistically significant (p={p_value:.4f}). Recommend shipping."
        )
    elif significant and lift < 0:
        rec = "DO NOT SHIP"
        summary = (
            f"Treatment reduces conversion rate by {abs(rel_lift):.1f}%. "
            f"Estimated annual revenue loss: ${abs(annual_rev):,.0f}. "
            f"Do not ship — statistically significant degradation (p={p_value:.4f})."
        )
    elif not significant and p_value < 0.15:
        rec = "INCONCLUSIVE — COLLECT MORE DATA"
        summary = (
            f"Trending positive ({rel_lift:.1f}% lift) but not statistically significant (p={p_value:.4f}). "
            f"Potential annual upside: ${annual_rev:,.0f} but estimate is unreliable. "
            f"Recommend extending experiment."
        )
    else:
        rec = "NO EFFECT"
        summary = (
            f"No meaningful difference detected between control and treatment (p={p_value:.4f}). "
            f"Estimated impact is near zero. Consider testing a larger change."
        )
    return rec, summary
