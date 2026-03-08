"""
frequentist.py — Frequentist A/B testing methods
Includes: z-test, t-test, chi-square, power analysis, sample size calculator
"""

import numpy as np
from scipy import stats
from scipy.stats import chi2_contingency
from dataclasses import dataclass
from typing import Optional


@dataclass
class FrequentistResult:
    test_type: str
    control_mean: float
    treatment_mean: float
    control_n: int
    treatment_n: int
    absolute_lift: float
    relative_lift_pct: float
    p_value: float
    statistic: float
    ci_lower: float
    ci_upper: float
    alpha: float
    significant: bool
    power: float
    recommendation: str


def two_proportion_z_test(
    control_conversions: int,
    control_n: int,
    treatment_conversions: int,
    treatment_n: int,
    alpha: float = 0.05,
) -> FrequentistResult:
    """
    Two-proportion z-test for conversion rate experiments.
    Used when metric is binary (converted / not converted).
    """
    p_c = control_conversions / control_n
    p_t = treatment_conversions / treatment_n

    # Pooled proportion under H0
    p_pool = (control_conversions + treatment_conversions) / (control_n + treatment_n)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / control_n + 1 / treatment_n))

    z_stat = (p_t - p_c) / se
    p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))  # two-tailed

    # Confidence interval on difference
    se_diff = np.sqrt(p_c * (1 - p_c) / control_n + p_t * (1 - p_t) / treatment_n)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    ci_lower = (p_t - p_c) - z_crit * se_diff
    ci_upper = (p_t - p_c) + z_crit * se_diff

    # Observed power
    power = _compute_power_proportion(p_c, p_t, control_n, treatment_n, alpha)

    significant = p_value < alpha
    rec = _recommendation(significant, p_t - p_c, p_value, alpha)

    return FrequentistResult(
        test_type="Two-Proportion Z-Test",
        control_mean=round(p_c, 6),
        treatment_mean=round(p_t, 6),
        control_n=control_n,
        treatment_n=treatment_n,
        absolute_lift=round(p_t - p_c, 6),
        relative_lift_pct=round((p_t - p_c) / p_c * 100, 4),
        p_value=round(p_value, 6),
        statistic=round(z_stat, 4),
        ci_lower=round(ci_lower, 6),
        ci_upper=round(ci_upper, 6),
        alpha=alpha,
        significant=significant,
        power=round(power, 4),
        recommendation=rec,
    )


def two_sample_t_test(
    control_values: np.ndarray,
    treatment_values: np.ndarray,
    alpha: float = 0.05,
) -> FrequentistResult:
    """
    Welch's t-test for continuous metrics (revenue, session duration, etc).
    Uses Welch's (unequal variance) by default — more robust than Student's.
    """
    control_values = np.asarray(control_values, dtype=float)
    treatment_values = np.asarray(treatment_values, dtype=float)

    c_mean, t_mean = control_values.mean(), treatment_values.mean()
    c_n, t_n = len(control_values), len(treatment_values)

    t_stat, p_value = stats.ttest_ind(treatment_values, control_values, equal_var=False)

    # 95% CI on difference of means
    diff = t_mean - c_mean
    se_diff = np.sqrt(control_values.var(ddof=1) / c_n + treatment_values.var(ddof=1) / t_n)
    df = _welch_df(control_values, treatment_values)
    t_crit = stats.t.ppf(1 - alpha / 2, df)
    ci_lower = diff - t_crit * se_diff
    ci_upper = diff + t_crit * se_diff

    # Power (post-hoc)
    pooled_std = np.sqrt((control_values.var(ddof=1) + treatment_values.var(ddof=1)) / 2)
    effect_size = abs(diff) / pooled_std if pooled_std > 0 else 0
    power = _compute_power_ttest(effect_size, c_n, t_n, alpha)

    significant = p_value < alpha
    rec = _recommendation(significant, diff, p_value, alpha)

    return FrequentistResult(
        test_type="Welch's Two-Sample T-Test",
        control_mean=round(c_mean, 6),
        treatment_mean=round(t_mean, 6),
        control_n=c_n,
        treatment_n=t_n,
        absolute_lift=round(diff, 6),
        relative_lift_pct=round(diff / c_mean * 100, 4) if c_mean != 0 else 0.0,
        p_value=round(p_value, 6),
        statistic=round(t_stat, 4),
        ci_lower=round(ci_lower, 6),
        ci_upper=round(ci_upper, 6),
        alpha=alpha,
        significant=significant,
        power=round(power, 4),
        recommendation=rec,
    )


def chi_square_test(
    control_conversions: int,
    control_n: int,
    treatment_conversions: int,
    treatment_n: int,
    alpha: float = 0.05,
) -> FrequentistResult:
    """
    Chi-square test of independence for conversion rates.
    Equivalent to z-test for proportions but uses contingency table.
    """
    contingency = np.array([
        [control_conversions, control_n - control_conversions],
        [treatment_conversions, treatment_n - treatment_conversions],
    ])
    chi2, p_value, _, _ = chi2_contingency(contingency, correction=False)

    p_c = control_conversions / control_n
    p_t = treatment_conversions / treatment_n

    power = _compute_power_proportion(p_c, p_t, control_n, treatment_n, alpha)
    significant = p_value < alpha
    rec = _recommendation(significant, p_t - p_c, p_value, alpha)

    return FrequentistResult(
        test_type="Chi-Square Test",
        control_mean=round(p_c, 6),
        treatment_mean=round(p_t, 6),
        control_n=control_n,
        treatment_n=treatment_n,
        absolute_lift=round(p_t - p_c, 6),
        relative_lift_pct=round((p_t - p_c) / p_c * 100, 4),
        p_value=round(p_value, 6),
        statistic=round(chi2, 4),
        ci_lower=0.0,
        ci_upper=0.0,
        alpha=alpha,
        significant=significant,
        power=round(power, 4),
        recommendation=rec,
    )


def sample_size_calculator(
    baseline_rate: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.80,
    two_tailed: bool = True,
) -> dict:
    """
    Minimum sample size per variant for a given MDE (minimum detectable effect).
    MDE is relative — e.g. 0.10 means 10% relative lift.
    """
    p1 = baseline_rate
    p2 = baseline_rate * (1 + mde)

    z_alpha = stats.norm.ppf(1 - alpha / (2 if two_tailed else 1))
    z_beta = stats.norm.ppf(power)

    p_avg = (p1 + p2) / 2
    n = (z_alpha * np.sqrt(2 * p_avg * (1 - p_avg)) + z_beta * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    n = int(np.ceil(n / (p2 - p1) ** 2))

    return {
        "n_per_variant": n,
        "total_n": n * 2,
        "baseline_rate": baseline_rate,
        "target_rate": round(p2, 6),
        "mde_relative_pct": round(mde * 100, 2),
        "mde_absolute": round(p2 - p1, 6),
        "alpha": alpha,
        "power": power,
    }


# ── Internal helpers ──────────────────────────────────────────────────────────

def _welch_df(a: np.ndarray, b: np.ndarray) -> float:
    va, vb = a.var(ddof=1), b.var(ddof=1)
    na, nb = len(a), len(b)
    num = (va / na + vb / nb) ** 2
    den = (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
    return num / den if den > 0 else na + nb - 2


def _compute_power_proportion(p_c, p_t, n_c, n_t, alpha):
    p_pool = (p_c * n_c + p_t * n_t) / (n_c + n_t)
    se_h0 = np.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t))
    se_h1 = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    z = (abs(p_t - p_c) - z_crit * se_h0) / se_h1
    return float(stats.norm.cdf(z))


def _compute_power_ttest(effect_size, n_c, n_t, alpha):
    from scipy.stats import norm
    z_crit = norm.ppf(1 - alpha / 2)
    n_harm = 2 / (1 / n_c + 1 / n_t)
    ncp = effect_size * np.sqrt(n_harm / 2)
    return float(norm.cdf(ncp - z_crit) + norm.cdf(-ncp - z_crit))


def _recommendation(significant: bool, lift: float, p_value: float, alpha: float) -> str:
    if significant and lift > 0:
        return "SHIP IT — Treatment is statistically significantly better."
    elif significant and lift < 0:
        return "DO NOT SHIP — Treatment is significantly worse than control."
    elif not significant and p_value < 0.15:
        return "INCONCLUSIVE — Trending positive but needs more data."
    else:
        return "NO EFFECT — Insufficient evidence to distinguish from control."
