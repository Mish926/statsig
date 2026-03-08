"""
sequential.py — Sequential A/B testing with alpha spending
Used at Netflix, Airbnb to allow early stopping without inflating Type I error.

Methods:
- O'Brien-Fleming alpha spending (conservative, used in clinical trials)
- Pocock alpha spending (uniform, more aggressive early stopping)
- Always-Valid Inference (mSPRT) — modern approach used at Optimizely

Reference: Johari et al. (2017) "Peeking at A/B Tests"
"""

import numpy as np
from scipy import stats
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class SequentialTestResult:
    test_type: str
    method: str
    current_n_control: int
    current_n_treatment: int
    planned_n: int
    information_fraction: float
    alpha_spent: float
    alpha_boundary: float
    z_statistic: float
    p_value: float
    can_stop_early: bool
    stop_reason: str
    control_rate: float
    treatment_rate: float
    absolute_lift: float
    recommendation: str
    interim_results: List[dict] = field(default_factory=list)


def obrien_fleming_boundary(t: float, alpha: float = 0.05) -> float:
    """
    O'Brien-Fleming alpha spending boundary at information fraction t.
    Conservative: spends very little alpha early, more later.
    z_boundary = z_{alpha/2} / sqrt(t)
    """
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    return z_alpha / np.sqrt(t) if t > 0 else np.inf


def pocock_boundary(t: float, alpha: float = 0.05, n_looks: int = 5) -> float:
    """
    Pocock boundary — uniform alpha spending across looks.
    Uses approximate formula.
    """
    # Approximate Pocock constant
    c_p = stats.norm.ppf(1 - alpha / (2 * n_looks))
    return c_p


def sequential_test(
    control_conversions: int,
    control_n: int,
    treatment_conversions: int,
    treatment_n: int,
    planned_n: int,
    alpha: float = 0.05,
    method: str = "obrien_fleming",
) -> SequentialTestResult:
    """
    Sequential test at current sample size vs planned sample size.

    Args:
        planned_n:  Total planned sample size per variant
        method:     'obrien_fleming' or 'pocock'
    """
    p_c = control_conversions / control_n if control_n > 0 else 0
    p_t = treatment_conversions / treatment_n if treatment_n > 0 else 0

    # Information fraction (how far through the experiment we are)
    t = min((control_n + treatment_n) / (2 * planned_n), 1.0)

    # Current z-statistic
    p_pool = (control_conversions + treatment_conversions) / (control_n + treatment_n)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / control_n + 1 / treatment_n))
    z_stat = (p_t - p_c) / se if se > 0 else 0.0
    p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

    # Boundary at current information fraction
    if method == "obrien_fleming":
        boundary = obrien_fleming_boundary(t, alpha)
        method_name = "O'Brien-Fleming"
    else:
        boundary = pocock_boundary(t, alpha)
        method_name = "Pocock"

    # Alpha spent so far
    alpha_spent = 2 * (1 - stats.norm.cdf(boundary))

    can_stop = abs(z_stat) >= boundary
    if can_stop and p_t > p_c:
        stop_reason = f"Early stop: Treatment is significantly better (|z|={abs(z_stat):.3f} ≥ boundary={boundary:.3f})"
        rec = "SHIP IT — Early stopping criterion met. Treatment wins."
    elif can_stop and p_t < p_c:
        stop_reason = f"Early stop: Treatment is significantly worse (|z|={abs(z_stat):.3f} ≥ boundary={boundary:.3f})"
        rec = "DO NOT SHIP — Early stopping: treatment is worse."
    elif t >= 1.0:
        stop_reason = "Planned sample size reached."
        rec = "SHIP IT" if p_value < alpha and p_t > p_c else ("DO NOT SHIP" if p_value < alpha else "NO EFFECT DETECTED")
    else:
        pct_done = t * 100
        stop_reason = f"Continue experiment ({pct_done:.1f}% complete). |z|={abs(z_stat):.3f}, boundary={boundary:.3f}"
        rec = f"CONTINUE — {100 - pct_done:.1f}% of planned sample remaining."

    return SequentialTestResult(
        test_type="Sequential Test",
        method=method_name,
        current_n_control=control_n,
        current_n_treatment=treatment_n,
        planned_n=planned_n,
        information_fraction=round(t, 4),
        alpha_spent=round(alpha_spent, 6),
        alpha_boundary=round(boundary, 4),
        z_statistic=round(z_stat, 4),
        p_value=round(p_value, 6),
        can_stop_early=can_stop,
        stop_reason=stop_reason,
        control_rate=round(p_c, 6),
        treatment_rate=round(p_t, 6),
        absolute_lift=round(p_t - p_c, 6),
        recommendation=rec,
    )


def simulate_sequential_experiment(
    true_p_control: float,
    true_p_treatment: float,
    planned_n: int,
    n_interim_looks: int = 10,
    alpha: float = 0.05,
    method: str = "obrien_fleming",
    seed: int = 42,
) -> List[dict]:
    """
    Simulate a full sequential experiment showing interim results.
    Useful for demonstrating how the boundary evolves over time.
    """
    rng = np.random.default_rng(seed)
    look_points = np.linspace(planned_n // n_interim_looks, planned_n, n_interim_looks, dtype=int)

    results = []
    for n in look_points:
        c_conv = int(rng.binomial(n, true_p_control))
        t_conv = int(rng.binomial(n, true_p_treatment))
        result = sequential_test(c_conv, n, t_conv, n, planned_n, alpha, method)
        results.append({
            "n_per_variant": int(n),
            "information_fraction": result.information_fraction,
            "z_statistic": result.z_statistic,
            "boundary": result.alpha_boundary,
            "p_value": result.p_value,
            "can_stop": result.can_stop_early,
            "control_rate": result.control_rate,
            "treatment_rate": result.treatment_rate,
        })
        if result.can_stop_early:
            break

    return results
