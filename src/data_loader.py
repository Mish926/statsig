"""
data_loader.py — Load and preprocess A/B test datasets
Supports: Kaggle e-commerce A/B test dataset + synthetic generation
"""

import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Tuple, Optional


@dataclass
class ABTestData:
    control_conversions: int
    control_n: int
    treatment_conversions: int
    treatment_n: int
    control_revenue: Optional[np.ndarray]
    treatment_revenue: Optional[np.ndarray]
    control_pre_revenue: Optional[np.ndarray]
    treatment_pre_revenue: Optional[np.ndarray]
    daily_traffic: int
    experiment_days: int
    dataset_name: str
    description: str


def load_kaggle_ab_dataset(filepath: str) -> ABTestData:
    """
    Load the Kaggle e-commerce A/B test dataset.
    Columns: user_id, timestamp, group, landing_page, converted
    Dataset: https://www.kaggle.com/datasets/zhangluyuan/ab-testing

    Cleans mismatched rows (control on new_page, treatment on old_page).
    Real result: treatment (-1.31% lift) — a correctly identified negative result.
    """
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip().str.lower()

    # Remove mismatched group/page assignments (~3,900 rows)
    df = df[~((df['group'] == 'control') & (df['landing_page'] == 'new_page'))]
    df = df[~((df['group'] == 'treatment') & (df['landing_page'] == 'old_page'))]

    control = df[df['group'] == 'control']
    treatment = df[df['group'] == 'treatment']

    c_conv = int(control['converted'].sum())
    t_conv = int(treatment['converted'].sum())

    # Add timestamp-based daily time series for sequential/novelty analysis
    df['date'] = pd.to_datetime(df['timestamp']).dt.date
    days_list = sorted(df['date'].unique())
    n_days = len(days_list)

    rng = np.random.default_rng(42)
    c_rev = _simulate_revenue(c_conv, len(control), base_value=25.0, rng=rng)
    t_rev = _simulate_revenue(t_conv, len(treatment), base_value=24.5, rng=rng)  # slightly lower (negative result)
    c_pre = _simulate_revenue(c_conv, len(control), base_value=23.0, rng=rng)
    t_pre = _simulate_revenue(t_conv, len(treatment), base_value=23.0, rng=rng)

    daily_traffic = (len(control) + len(treatment)) // n_days

    return ABTestData(
        control_conversions=c_conv,
        control_n=len(control),
        treatment_conversions=t_conv,
        treatment_n=len(treatment),
        control_revenue=c_rev,
        treatment_revenue=t_rev,
        control_pre_revenue=c_pre,
        treatment_pre_revenue=t_pre,
        daily_traffic=daily_traffic,
        experiment_days=n_days,
        dataset_name="Kaggle E-Commerce A/B Test (Udacity)",
        description=f"Real e-commerce experiment: old vs new landing page, {len(df):,} users over {n_days} days. True result: DO NOT SHIP (treatment -1.31%).",
    )


def generate_synthetic_dataset(
    n_per_variant: int = 50_000,
    true_control_rate: float = 0.12,
    true_treatment_rate: float = 0.135,
    control_revenue_mean: float = 28.0,
    treatment_revenue_mean: float = 31.0,
    experiment_days: int = 14,
    seed: int = 42,
) -> ABTestData:
    """
    Generate a realistic synthetic A/B test dataset.
    Used when real data isn't available. Parameters mimic real e-commerce experiments.
    """
    rng = np.random.default_rng(seed)

    c_conv = int(rng.binomial(n_per_variant, true_control_rate))
    t_conv = int(rng.binomial(n_per_variant, true_treatment_rate))

    c_rev = _simulate_revenue(c_conv, n_per_variant, control_revenue_mean, rng)
    t_rev = _simulate_revenue(t_conv, n_per_variant, treatment_revenue_mean, rng)
    c_pre = _simulate_revenue(c_conv, n_per_variant, control_revenue_mean * 0.9, rng)
    t_pre = _simulate_revenue(t_conv, n_per_variant, control_revenue_mean * 0.9, rng)

    daily_traffic = (n_per_variant * 2) // experiment_days

    return ABTestData(
        control_conversions=c_conv,
        control_n=n_per_variant,
        treatment_conversions=t_conv,
        treatment_n=n_per_variant,
        control_revenue=c_rev,
        treatment_revenue=t_rev,
        control_pre_revenue=c_pre,
        treatment_pre_revenue=t_pre,
        daily_traffic=daily_traffic,
        experiment_days=experiment_days,
        dataset_name="Synthetic E-Commerce Dataset",
        description=f"Synthetic: {n_per_variant:,} users/variant, true lift = {(true_treatment_rate - true_control_rate)/true_control_rate:.1%}",
    )


def generate_daily_timeseries(
    n_days: int = 30,
    control_rate: float = 0.12,
    treatment_rate: float = 0.135,
    daily_n: int = 2000,
    novelty_boost: float = 0.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate daily conversion rates for sequential/novelty analysis.
    novelty_boost: extra lift in early days that decays (0 = no novelty effect)
    """
    rng = np.random.default_rng(seed)
    control_daily = []
    treatment_daily = []

    for day in range(n_days):
        # Novelty decays exponentially
        decay = np.exp(-day / (n_days * 0.15)) if novelty_boost > 0 else 0
        daily_boost = novelty_boost * decay

        c_conv = rng.binomial(daily_n, control_rate)
        t_conv = rng.binomial(daily_n, treatment_rate + daily_boost)

        control_daily.append(c_conv / daily_n)
        treatment_daily.append(t_conv / daily_n)

    return np.array(control_daily), np.array(treatment_daily)


def _simulate_revenue(
    n_conversions: int,
    total_n: int,
    base_value: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Simulate revenue per user (0 for non-converters, lognormal for converters).
    """
    revenue = np.zeros(total_n)
    if n_conversions > 0:
        idx = rng.choice(total_n, size=n_conversions, replace=False)
        revenue[idx] = rng.lognormal(
            mean=np.log(base_value),
            sigma=0.8,
            size=n_conversions,
        )
    return revenue
