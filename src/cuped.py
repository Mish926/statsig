"""
cuped.py — CUPED (Controlled-experiment Using Pre-Experiment Data)
Variance reduction technique used at Netflix, Microsoft, Booking.com.

Key idea: Use a pre-experiment covariate (e.g. pre-experiment revenue)
to reduce variance in the metric, increasing statistical power without
collecting more data.

Reference: Deng et al. (2013) "Improving the Sensitivity of Online
Controlled Experiments by Utilizing Pre-Experiment Data"
"""

import numpy as np
from scipy import stats
from dataclasses import dataclass
from typing import Optional
from src.frequentist import FrequentistResult


@dataclass
class CUPEDResult:
    test_type: str
    # Raw (unadjusted)
    raw_control_mean: float
    raw_treatment_mean: float
    raw_absolute_lift: float
    raw_p_value: float
    raw_variance_control: float
    raw_variance_treatment: float
    # CUPED adjusted
    cuped_control_mean: float
    cuped_treatment_mean: float
    cuped_absolute_lift: float
    cuped_p_value: float
    cuped_variance_control: float
    cuped_variance_treatment: float
    # Variance reduction
    theta: float
    covariate_correlation: float
    variance_reduction_pct: float
    relative_lift_pct: float
    significant: bool
    alpha: float
    recommendation: str


def cuped_adjustment(
    control_metric: np.ndarray,
    treatment_metric: np.ndarray,
    control_covariate: np.ndarray,
    treatment_covariate: np.ndarray,
    alpha: float = 0.05,
) -> CUPEDResult:
    """
    Apply CUPED variance reduction.

    Args:
        control_metric:     Post-experiment metric for control group
        treatment_metric:   Post-experiment metric for treatment group
        control_covariate:  Pre-experiment covariate for control (e.g. pre-exp revenue)
        treatment_covariate: Pre-experiment covariate for treatment
        alpha:              Significance level

    The CUPED-adjusted metric is:
        Y_cuped = Y - theta * (X - E[X])
    where theta = Cov(Y, X) / Var(X) minimizes variance of adjusted metric.
    """
    control_metric = np.asarray(control_metric, dtype=float)
    treatment_metric = np.asarray(treatment_metric, dtype=float)
    control_covariate = np.asarray(control_covariate, dtype=float)
    treatment_covariate = np.asarray(treatment_covariate, dtype=float)

    # Pool all data to estimate theta (must be estimated independently of treatment)
    all_metric = np.concatenate([control_metric, treatment_metric])
    all_covariate = np.concatenate([control_covariate, treatment_covariate])

    # Optimal theta: minimizes variance of adjusted estimator
    cov_matrix = np.cov(all_metric, all_covariate)
    theta = cov_matrix[0, 1] / cov_matrix[1, 1] if cov_matrix[1, 1] > 0 else 0.0

    # Global covariate mean (pre-experiment)
    global_cov_mean = all_covariate.mean()

    # Apply CUPED adjustment
    control_adjusted = control_metric - theta * (control_covariate - global_cov_mean)
    treatment_adjusted = treatment_metric - theta * (treatment_covariate - global_cov_mean)

    # Raw stats
    raw_t, raw_p = stats.ttest_ind(treatment_metric, control_metric, equal_var=False)
    raw_var_c = control_metric.var(ddof=1)
    raw_var_t = treatment_metric.var(ddof=1)

    # CUPED stats
    cuped_t, cuped_p = stats.ttest_ind(treatment_adjusted, control_adjusted, equal_var=False)
    cuped_var_c = control_adjusted.var(ddof=1)
    cuped_var_t = treatment_adjusted.var(ddof=1)

    # Variance reduction
    raw_avg_var = (raw_var_c + raw_var_t) / 2
    cuped_avg_var = (cuped_var_c + cuped_var_t) / 2
    var_reduction_pct = (1 - cuped_avg_var / raw_avg_var) * 100 if raw_avg_var > 0 else 0.0

    # Correlation of metric with covariate
    corr = float(np.corrcoef(all_metric, all_covariate)[0, 1])

    c_mean_raw = float(control_metric.mean())
    t_mean_raw = float(treatment_metric.mean())
    c_mean_cuped = float(control_adjusted.mean())
    t_mean_cuped = float(treatment_adjusted.mean())

    lift_raw = t_mean_raw - c_mean_raw
    lift_cuped = t_mean_cuped - c_mean_cuped
    rel_lift = lift_cuped / c_mean_cuped * 100 if c_mean_cuped != 0 else 0.0

    significant = cuped_p < alpha
    rec = _recommendation(significant, lift_cuped, cuped_p, var_reduction_pct)

    return CUPEDResult(
        test_type="CUPED Variance Reduction",
        raw_control_mean=round(c_mean_raw, 6),
        raw_treatment_mean=round(t_mean_raw, 6),
        raw_absolute_lift=round(lift_raw, 6),
        raw_p_value=round(raw_p, 6),
        raw_variance_control=round(raw_var_c, 6),
        raw_variance_treatment=round(raw_var_t, 6),
        cuped_control_mean=round(c_mean_cuped, 6),
        cuped_treatment_mean=round(t_mean_cuped, 6),
        cuped_absolute_lift=round(lift_cuped, 6),
        cuped_p_value=round(cuped_p, 6),
        cuped_variance_control=round(cuped_var_c, 6),
        cuped_variance_treatment=round(cuped_var_t, 6),
        theta=round(theta, 6),
        covariate_correlation=round(corr, 4),
        variance_reduction_pct=round(var_reduction_pct, 2),
        relative_lift_pct=round(rel_lift, 4),
        significant=significant,
        alpha=alpha,
        recommendation=rec,
    )


def _recommendation(significant: bool, lift: float, p_value: float, var_reduction_pct: float) -> str:
    base = f"CUPED reduced variance by {var_reduction_pct:.1f}%. "
    if significant and lift > 0:
        return base + "SHIP IT — Treatment is significantly better after variance reduction."
    elif significant and lift < 0:
        return base + "DO NOT SHIP — Treatment is significantly worse after variance reduction."
    else:
        return base + "INCONCLUSIVE — No significant effect detected even after variance reduction."
