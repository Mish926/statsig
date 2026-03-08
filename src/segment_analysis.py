"""
segment_analysis.py — Slice experiment results by subgroups and time.

A senior DS never trusts the overall result alone.
Segment analysis answers: "does the treatment work consistently,
or only for a specific subgroup?"

Heterogeneous Treatment Effects (HTE):
- If treatment works for mobile but not desktop, you ship to mobile only
- If treatment works in week 2 but not week 1, there's a novelty effect
- If treatment works for new users but harms returning users, you have a problem

Includes:
- Time-based segmentation (daily conversion trend)
- Subgroup analysis with interaction testing
- Simpson's Paradox detection
"""

import numpy as np
import pandas as pd
from scipy import stats
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple


@dataclass
class SegmentResult:
    segment_name: str
    segment_value: str
    control_conversions: int
    control_n: int
    treatment_conversions: int
    treatment_n: int
    control_rate: float
    treatment_rate: float
    absolute_lift: float
    relative_lift_pct: float
    p_value: float
    significant: bool
    direction: str  # "positive", "negative", "neutral"


@dataclass
class SegmentAnalysisReport:
    overall_lift: float
    segments: List[SegmentResult]
    consistent_direction: bool        # all segments point same way?
    n_positive_segments: int
    n_negative_segments: int
    n_neutral_segments: int
    heterogeneity_detected: bool      # significant HTE?
    heterogeneity_chi2: float
    heterogeneity_p: float
    simpsons_paradox: bool
    best_segment: Optional[str]
    worst_segment: Optional[str]
    recommendation: str
    interpretation: str


def analyze_time_segments(
    daily_control_conversions: List[int],
    daily_control_n: List[int],
    daily_treatment_conversions: List[int],
    daily_treatment_n: List[int],
    dates: Optional[List[str]] = None,
    alpha: float = 0.05,
) -> SegmentAnalysisReport:
    """
    Analyze conversion rates day by day.
    Key use: detect novelty effect, learning effects, or day-of-week patterns.
    """
    n_days = len(daily_control_n)
    if dates is None:
        dates = [f"Day {i+1}" for i in range(n_days)]

    overall_c_conv = sum(daily_control_conversions)
    overall_c_n = sum(daily_control_n)
    overall_t_conv = sum(daily_treatment_conversions)
    overall_t_n = sum(daily_treatment_n)
    overall_lift = (overall_t_conv/overall_t_n) - (overall_c_conv/overall_c_n)

    segments = []
    for i in range(n_days):
        c_conv = daily_control_conversions[i]
        c_n = daily_control_n[i]
        t_conv = daily_treatment_conversions[i]
        t_n = daily_treatment_n[i]

        if c_n == 0 or t_n == 0:
            continue

        c_rate = c_conv / c_n
        t_rate = t_conv / t_n
        lift = t_rate - c_rate

        p_pool = (c_conv + t_conv) / (c_n + t_n)
        se = np.sqrt(p_pool * (1 - p_pool) * (1/c_n + 1/t_n))
        z = lift / se if se > 0 else 0
        p_val = 2 * (1 - stats.norm.cdf(abs(z)))

        direction = "positive" if lift > 0.001 else ("negative" if lift < -0.001 else "neutral")

        segments.append(SegmentResult(
            segment_name="Date",
            segment_value=str(dates[i]),
            control_conversions=c_conv,
            control_n=c_n,
            treatment_conversions=t_conv,
            treatment_n=t_n,
            control_rate=round(c_rate, 6),
            treatment_rate=round(t_rate, 6),
            absolute_lift=round(lift, 6),
            relative_lift_pct=round(lift/c_rate*100 if c_rate > 0 else 0, 4),
            p_value=round(p_val, 6),
            significant=p_val < alpha,
            direction=direction,
        ))

    return _build_report(segments, overall_lift)


def analyze_subgroups(
    df: pd.DataFrame,
    group_col: str = "group",
    converted_col: str = "converted",
    segment_cols: Optional[List[str]] = None,
    alpha: float = 0.05,
) -> Dict[str, SegmentAnalysisReport]:
    """
    Analyze treatment effect across multiple segment dimensions.
    Returns a dict of {segment_col: SegmentAnalysisReport}.
    """
    if segment_cols is None:
        segment_cols = [c for c in df.columns if c not in [group_col, converted_col, "user_id", "timestamp"]]

    reports = {}
    overall_c = df[df[group_col] == "control"]
    overall_t = df[df[group_col] == "treatment"]
    overall_lift = overall_t[converted_col].mean() - overall_c[converted_col].mean()

    for col in segment_cols:
        segments = []
        for val in df[col].unique():
            subset = df[df[col] == val]
            c = subset[subset[group_col] == "control"]
            t = subset[subset[group_col] == "treatment"]

            if len(c) < 100 or len(t) < 100:
                continue

            c_rate = c[converted_col].mean()
            t_rate = t[converted_col].mean()
            lift = t_rate - c_rate

            p_pool = (c[converted_col].sum() + t[converted_col].sum()) / (len(c) + len(t))
            se = np.sqrt(p_pool * (1 - p_pool) * (1/len(c) + 1/len(t)))
            z = lift / se if se > 0 else 0
            p_val = 2 * (1 - stats.norm.cdf(abs(z)))
            direction = "positive" if lift > 0.001 else ("negative" if lift < -0.001 else "neutral")

            segments.append(SegmentResult(
                segment_name=col,
                segment_value=str(val),
                control_conversions=int(c[converted_col].sum()),
                control_n=len(c),
                treatment_conversions=int(t[converted_col].sum()),
                treatment_n=len(t),
                control_rate=round(c_rate, 6),
                treatment_rate=round(t_rate, 6),
                absolute_lift=round(lift, 6),
                relative_lift_pct=round(lift/c_rate*100 if c_rate > 0 else 0, 4),
                p_value=round(p_val, 6),
                significant=p_val < alpha,
                direction=direction,
            ))

        if segments:
            reports[col] = _build_report(segments, overall_lift)

    return reports


def compute_daily_from_df(df: pd.DataFrame) -> Tuple[List, List, List, List, List]:
    """
    Extract daily control/treatment counts from raw dataframe.
    Returns: dates, ctrl_conv, ctrl_n, trt_conv, trt_n
    """
    df = df.copy()
    df['date'] = pd.to_datetime(df['timestamp']).dt.date
    daily = df.groupby(['date', 'group'])['converted'].agg(['sum', 'count']).reset_index()
    daily.columns = ['date', 'group', 'conversions', 'n']

    dates = sorted(daily['date'].unique())
    ctrl_conv, ctrl_n, trt_conv, trt_n = [], [], [], []

    for d in dates:
        c = daily[(daily['date'] == d) & (daily['group'] == 'control')]
        t = daily[(daily['date'] == d) & (daily['group'] == 'treatment')]
        ctrl_conv.append(int(c['conversions'].values[0]) if len(c) else 0)
        ctrl_n.append(int(c['n'].values[0]) if len(c) else 0)
        trt_conv.append(int(t['conversions'].values[0]) if len(t) else 0)
        trt_n.append(int(t['n'].values[0]) if len(t) else 0)

    return [str(d) for d in dates], ctrl_conv, ctrl_n, trt_conv, trt_n


def _build_report(segments: List[SegmentResult], overall_lift: float) -> SegmentAnalysisReport:
    n_pos = sum(1 for s in segments if s.direction == "positive")
    n_neg = sum(1 for s in segments if s.direction == "negative")
    n_neu = sum(1 for s in segments if s.direction == "neutral")

    consistent = n_pos == len(segments) or n_neg == len(segments)

    # Heterogeneity test (Breslow-Day-style): do segments have different treatment effects?
    lifts = [s.absolute_lift for s in segments]
    ns = [s.control_n + s.treatment_n for s in segments]
    if len(lifts) >= 2:
        pooled_lift = np.average(lifts, weights=ns)
        variances = [1/(s.control_n + s.treatment_n) for s in segments]
        chi2_het = sum((l - pooled_lift)**2 / v for l, v in zip(lifts, variances))
        p_het = 1 - stats.chi2.cdf(chi2_het, df=len(segments)-1)
    else:
        chi2_het, p_het = 0.0, 1.0

    heterogeneity = p_het < 0.05

    # Simpson's Paradox: overall lift direction differs from majority of segments
    majority_positive = n_pos > n_neg
    simpsons = (overall_lift > 0 and n_neg > n_pos) or (overall_lift < 0 and n_pos > n_neg)

    best = max(segments, key=lambda s: s.relative_lift_pct).segment_value if segments else None
    worst = min(segments, key=lambda s: s.relative_lift_pct).segment_value if segments else None

    if simpsons:
        rec = "⚠️  Simpson's Paradox detected. Overall result is misleading — examine segment results."
        interp = f"The overall lift ({overall_lift*100:+.4f}pp) conflicts with the majority of individual segments."
    elif heterogeneity and not consistent:
        rec = f"⚠️  Heterogeneous treatment effects. Consider targeted rollout to '{best}' only."
        interp = f"Treatment effect varies significantly across segments (heterogeneity p={p_het:.4f}). Not all users benefit equally."
    elif consistent and n_neg == len(segments):
        rec = "🚫 Treatment is consistently harmful across all segments. Do not ship."
        interp = "Every segment shows a negative treatment effect."
    elif consistent and n_pos == len(segments):
        rec = "✅ Treatment effect is consistent across all segments. Safe to ship broadly."
        interp = "Every segment shows a positive treatment effect."
    else:
        rec = f"Mixed results. {n_pos} positive, {n_neg} negative, {n_neu} neutral segments."
        interp = "Consider whether a targeted rollout makes sense."

    return SegmentAnalysisReport(
        overall_lift=round(overall_lift, 6),
        segments=segments,
        consistent_direction=consistent,
        n_positive_segments=n_pos,
        n_negative_segments=n_neg,
        n_neutral_segments=n_neu,
        heterogeneity_detected=heterogeneity,
        heterogeneity_chi2=round(chi2_het, 4),
        heterogeneity_p=round(p_het, 6),
        simpsons_paradox=simpsons,
        best_segment=best,
        worst_segment=worst,
        recommendation=rec,
        interpretation=interp,
    )
