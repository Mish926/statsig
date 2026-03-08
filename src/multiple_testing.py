"""
multiple_testing.py — Multiple testing corrections + novelty effect detection

Multiple testing: when running N experiments simultaneously, 
false positive rate inflates. Fix with Benjamini-Hochberg (FDR control).

Novelty effect: users behave differently just because something is new.
Detect by comparing early-period effect vs late-period effect.
"""

import numpy as np
from scipy import stats
from dataclasses import dataclass
from typing import List, Tuple, Optional


# ── Multiple Testing Correction ───────────────────────────────────────────────

@dataclass
class MultipleTestingResult:
    method: str
    n_tests: int
    alpha: float
    original_p_values: List[float]
    adjusted_p_values: List[float]
    rejected: List[bool]
    n_rejected: int
    fdr_estimate: float
    experiment_names: List[str]


def benjamini_hochberg(
    p_values: List[float],
    alpha: float = 0.05,
    experiment_names: Optional[List[str]] = None,
) -> MultipleTestingResult:
    """
    Benjamini-Hochberg FDR correction.
    Controls False Discovery Rate (FDR) — expected proportion of false positives
    among rejected hypotheses. Less conservative than Bonferroni.

    Used at companies running many simultaneous experiments.
    """
    from typing import Optional
    n = len(p_values)
    if experiment_names is None:
        experiment_names = [f"Experiment_{i+1}" for i in range(n)]

    p_array = np.array(p_values)
    sorted_idx = np.argsort(p_array)
    sorted_p = p_array[sorted_idx]

    # BH critical values: (i/n) * alpha
    bh_critical = (np.arange(1, n + 1) / n) * alpha

    # Find largest k where p(k) <= (k/n) * alpha
    below = sorted_p <= bh_critical
    if below.any():
        k = np.where(below)[0].max()
        reject_sorted = np.arange(n) <= k
    else:
        reject_sorted = np.zeros(n, dtype=bool)

    # Adjusted p-values (Benjamini-Hochberg step-up)
    adjusted = np.zeros(n)
    adjusted[sorted_idx] = np.minimum.accumulate(
        (n / np.arange(1, n + 1)) * sorted_p[::-1]
    )[::-1]
    adjusted = np.minimum(adjusted, 1.0)

    rejected = np.zeros(n, dtype=bool)
    rejected[sorted_idx] = reject_sorted

    fdr = float(adjusted[rejected].mean()) if rejected.any() else 0.0

    return MultipleTestingResult(
        method="Benjamini-Hochberg (FDR)",
        n_tests=n,
        alpha=alpha,
        original_p_values=[round(float(p), 6) for p in p_values],
        adjusted_p_values=[round(float(p), 6) for p in adjusted],
        rejected=rejected.tolist(),
        n_rejected=int(rejected.sum()),
        fdr_estimate=round(fdr, 4),
        experiment_names=experiment_names,
    )


def bonferroni_correction(
    p_values: List[float],
    alpha: float = 0.05,
    experiment_names: Optional[List[str]] = None,
) -> MultipleTestingResult:
    """
    Bonferroni correction — most conservative.
    Divides alpha by number of tests: alpha_adjusted = alpha / n
    Use when you need strict FWER (family-wise error rate) control.
    """
    from typing import Optional
    n = len(p_values)
    if experiment_names is None:
        experiment_names = [f"Experiment_{i+1}" for i in range(n)]

    alpha_adjusted = alpha / n
    p_array = np.array(p_values)
    adjusted = np.minimum(p_array * n, 1.0)
    rejected = p_array <= alpha_adjusted

    return MultipleTestingResult(
        method="Bonferroni (FWER)",
        n_tests=n,
        alpha=alpha,
        original_p_values=[round(float(p), 6) for p in p_values],
        adjusted_p_values=[round(float(p), 6) for p in adjusted],
        rejected=rejected.tolist(),
        n_rejected=int(rejected.sum()),
        fdr_estimate=0.0,
        experiment_names=experiment_names,
    )


# ── Novelty Effect Detection ──────────────────────────────────────────────────

@dataclass
class NoveltyEffectResult:
    detected: bool
    early_period_lift: float
    late_period_lift: float
    early_period_p: float
    late_period_p: float
    lift_decay_pct: float
    early_n_control: int
    early_n_treatment: int
    late_n_control: int
    late_n_treatment: int
    recommendation: str
    interpretation: str


def detect_novelty_effect(
    control_time_series: np.ndarray,
    treatment_time_series: np.ndarray,
    early_fraction: float = 0.25,
    decay_threshold: float = 0.30,
) -> NoveltyEffectResult:
    """
    Detect novelty effect by comparing early vs late period performance.

    A novelty effect is flagged when:
    - Early lift is significantly positive
    - Late lift is substantially smaller (decay > decay_threshold)

    Args:
        control_time_series:   Daily/hourly metric for control (n_periods,)
        treatment_time_series: Daily/hourly metric for treatment (n_periods,)
        early_fraction:        Fraction of data considered "early" (default 25%)
        decay_threshold:       Flag if late lift is <(1-threshold) of early lift
    """
    control_time_series = np.asarray(control_time_series, dtype=float)
    treatment_time_series = np.asarray(treatment_time_series, dtype=float)

    n = min(len(control_time_series), len(treatment_time_series))
    split = max(1, int(n * early_fraction))

    c_early = control_time_series[:split]
    t_early = treatment_time_series[:split]
    c_late = control_time_series[split:]
    t_late = treatment_time_series[split:]

    early_lift = float(t_early.mean() - c_early.mean())
    late_lift = float(t_late.mean() - c_late.mean())

    _, early_p = stats.ttest_ind(t_early, c_early, equal_var=False)
    _, late_p = stats.ttest_ind(t_late, c_late, equal_var=False)

    # Decay: how much of the early lift disappeared
    if abs(early_lift) > 1e-10:
        decay = (early_lift - late_lift) / abs(early_lift)
    else:
        decay = 0.0

    detected = (early_p < 0.05) and (decay > decay_threshold)

    if detected:
        rec = "⚠️  NOVELTY EFFECT DETECTED — Early lift may not persist. Extend experiment or use late-period data only."
        interp = (
            f"Early lift ({early_lift:.4f}) decayed by {decay:.1%} to late lift ({late_lift:.4f}). "
            f"Users may be engaging with the new design out of curiosity, not genuine preference."
        )
    elif early_p >= 0.05:
        rec = "No significant early effect — novelty effect not applicable."
        interp = "No significant lift detected in either period."
    else:
        rec = "✅ No novelty effect — lift appears stable across experiment duration."
        interp = (
            f"Early lift ({early_lift:.4f}) is consistent with late lift ({late_lift:.4f}). "
            f"Effect appears genuine."
        )

    return NoveltyEffectResult(
        detected=detected,
        early_period_lift=round(early_lift, 6),
        late_period_lift=round(late_lift, 6),
        early_period_p=round(float(early_p), 6),
        late_period_p=round(float(late_p), 6),
        lift_decay_pct=round(float(decay) * 100, 2),
        early_n_control=len(c_early),
        early_n_treatment=len(t_early),
        late_n_control=len(c_late),
        late_n_treatment=len(t_late),
        recommendation=rec,
        interpretation=interp,
    )
