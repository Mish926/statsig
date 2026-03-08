"""
bayesian.py — Bayesian A/B testing with Beta-Binomial model
Includes: posterior estimation, probability to be best, expected loss, credible intervals
No PyMC dependency — uses conjugate Beta prior for speed and portability.
"""

import numpy as np
from scipy import stats
from dataclasses import dataclass
from typing import Optional


@dataclass
class BayesianResult:
    test_type: str
    control_conversions: int
    control_n: int
    treatment_conversions: int
    treatment_n: int
    control_rate: float
    treatment_rate: float
    control_alpha_post: float
    control_beta_post: float
    treatment_alpha_post: float
    treatment_beta_post: float
    prob_treatment_better: float
    prob_control_better: float
    expected_loss_treatment: float
    expected_loss_control: float
    credible_interval_lower: float
    credible_interval_upper: float
    relative_lift_pct: float
    recommendation: str
    n_samples: int


def beta_binomial_test(
    control_conversions: int,
    control_n: int,
    treatment_conversions: int,
    treatment_n: int,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    n_samples: int = 100_000,
    threshold: float = 0.95,
) -> BayesianResult:
    """
    Beta-Binomial conjugate model for conversion rate experiments.

    Prior: Beta(alpha, beta) — default is uniform Beta(1,1)
    Posterior: Beta(alpha + conversions, beta + non-conversions)

    Args:
        threshold: probability threshold to declare winner (default 0.95)
    """
    rng = np.random.default_rng(seed=42)

    # Posterior parameters (conjugate update)
    c_alpha = prior_alpha + control_conversions
    c_beta = prior_beta + (control_n - control_conversions)
    t_alpha = prior_alpha + treatment_conversions
    t_beta = prior_beta + (treatment_n - treatment_conversions)

    # Draw samples from posteriors
    control_samples = rng.beta(c_alpha, c_beta, n_samples)
    treatment_samples = rng.beta(t_alpha, t_beta, n_samples)

    # Probability treatment > control
    prob_t_better = float(np.mean(treatment_samples > control_samples))
    prob_c_better = 1.0 - prob_t_better

    # Expected loss (regret of choosing the wrong variant)
    # Loss of choosing treatment = E[max(control - treatment, 0)]
    # Loss of choosing control   = E[max(treatment - control, 0)]
    loss_treatment = float(np.mean(np.maximum(control_samples - treatment_samples, 0)))
    loss_control = float(np.mean(np.maximum(treatment_samples - control_samples, 0)))

    # 95% credible interval on difference (treatment - control)
    diff_samples = treatment_samples - control_samples
    ci_lower = float(np.percentile(diff_samples, 2.5))
    ci_upper = float(np.percentile(diff_samples, 97.5))

    # Posterior means
    c_rate = c_alpha / (c_alpha + c_beta)
    t_rate = t_alpha / (t_alpha + t_beta)
    rel_lift = (t_rate - c_rate) / c_rate * 100 if c_rate > 0 else 0.0

    rec = _recommendation(prob_t_better, prob_c_better, threshold, t_rate - c_rate)

    return BayesianResult(
        test_type="Beta-Binomial Bayesian Test",
        control_conversions=control_conversions,
        control_n=control_n,
        treatment_conversions=treatment_conversions,
        treatment_n=treatment_n,
        control_rate=round(c_rate, 6),
        treatment_rate=round(t_rate, 6),
        control_alpha_post=c_alpha,
        control_beta_post=c_beta,
        treatment_alpha_post=t_alpha,
        treatment_beta_post=t_beta,
        prob_treatment_better=round(prob_t_better, 4),
        prob_control_better=round(prob_c_better, 4),
        expected_loss_treatment=round(loss_treatment, 6),
        expected_loss_control=round(loss_control, 6),
        credible_interval_lower=round(ci_lower, 6),
        credible_interval_upper=round(ci_upper, 6),
        relative_lift_pct=round(rel_lift, 4),
        recommendation=rec,
        n_samples=n_samples,
    )


def plot_posteriors(result: BayesianResult) -> dict:
    """
    Returns posterior distribution data for plotting.
    Returns x, control_pdf, treatment_pdf arrays for frontend chart.
    """
    x = np.linspace(0, 1, 500)

    control_pdf = stats.beta.pdf(
        x, result.control_alpha_post, result.control_beta_post
    )
    treatment_pdf = stats.beta.pdf(
        x, result.treatment_alpha_post, result.treatment_beta_post
    )

    # Focus x range on meaningful region
    c_mean = result.control_rate
    t_mean = result.treatment_rate
    spread = max(
        stats.beta.std(result.control_alpha_post, result.control_beta_post),
        stats.beta.std(result.treatment_alpha_post, result.treatment_beta_post),
    )
    x_min = max(0, min(c_mean, t_mean) - 4 * spread)
    x_max = min(1, max(c_mean, t_mean) + 4 * spread)
    x_focused = np.linspace(x_min, x_max, 300)

    return {
        "x": x_focused.tolist(),
        "control_pdf": stats.beta.pdf(
            x_focused, result.control_alpha_post, result.control_beta_post
        ).tolist(),
        "treatment_pdf": stats.beta.pdf(
            x_focused, result.treatment_alpha_post, result.treatment_beta_post
        ).tolist(),
        "control_mean": result.control_rate,
        "treatment_mean": result.treatment_rate,
    }


def _recommendation(prob_t: float, prob_c: float, threshold: float, lift: float) -> str:
    if prob_t >= threshold and lift > 0:
        return f"SHIP IT — {prob_t:.1%} probability treatment is better."
    elif prob_c >= threshold and lift < 0:
        return f"DO NOT SHIP — {prob_c:.1%} probability control is better."
    elif prob_t >= 0.80:
        return f"LEANING TREATMENT — {prob_t:.1%} probability better, but below {threshold:.0%} threshold."
    else:
        return f"INCONCLUSIVE — {prob_t:.1%} probability treatment better. Collect more data."
