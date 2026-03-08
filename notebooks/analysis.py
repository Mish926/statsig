"""
StatSig — A/B Test Analysis Notebook
=====================================
Full walkthrough of the Kaggle e-commerce A/B test dataset.
Runs all statistical methods and saves figures to results/figures/.

Dataset: 290,585 users, 23 days, Jan 2017
Experiment: Old landing page (control) vs New landing page (treatment)
Result: DO NOT SHIP — treatment is -1.31% worse

To run:
    cd ~/Desktop/projects/statsig
    python3 notebooks/analysis.py

Outputs saved to results/figures/
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.frequentist import two_proportion_z_test, sample_size_calculator
from src.bayesian import beta_binomial_test, plot_posteriors
from src.sequential import sequential_test, simulate_sequential_experiment
from src.multiple_testing import benjamini_hochberg
from src.business_impact import compute_business_impact
from src.experiment_validator import check_srm, check_practical_significance, check_power, full_health_check
from src.decision_engine import run_decision_engine
from src.segment_analysis import analyze_time_segments, compute_daily_from_df
from src.data_loader import load_kaggle_ab_dataset

# ── Setup ─────────────────────────────────────────────────────────────────────

FIGURES_DIR = Path(__file__).parent.parent / "results" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
DATA_PATH = Path(__file__).parent.parent / "data" / "ab_data.csv"

# Dark theme matching the dashboard
plt.rcParams.update({
    'figure.facecolor': '#111318',
    'axes.facecolor': '#181c23',
    'axes.edgecolor': '#1e2330',
    'axes.labelcolor': '#8892a4',
    'xtick.color': '#4a5568',
    'ytick.color': '#4a5568',
    'text.color': '#e2e8f0',
    'grid.color': '#1e2330',
    'grid.linewidth': 0.8,
    'font.family': 'monospace',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'legend.facecolor': '#111318',
    'legend.edgecolor': '#1e2330',
})

GREEN = '#00d4aa'
RED = '#ff4d6d'
BLUE = '#4d9fff'
PURPLE = '#a78bfa'
YELLOW = '#f5c842'
GRAY = '#4a5568'

def save(name):
    path = FIGURES_DIR / name
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#111318')
    plt.close()
    print(f"  ✓ Saved {name}")

print("\n" + "="*60)
print("  StatSig — A/B Test Analysis")
print("  Kaggle E-Commerce Dataset")
print("="*60)

# ── 1. Load & Clean Data ──────────────────────────────────────────────────────

print("\n[1/8] Loading and cleaning data...")

df = pd.read_csv(DATA_PATH)
print(f"  Raw rows: {len(df):,}")

# Remove mismatched assignments
df = df[~((df['group'] == 'control') & (df['landing_page'] == 'new_page'))]
df = df[~((df['group'] == 'treatment') & (df['landing_page'] == 'old_page'))]
print(f"  After cleaning: {len(df):,} rows")

control = df[df['group'] == 'control']
treatment = df[df['group'] == 'treatment']

C_CONV = int(control['converted'].sum())
C_N = len(control)
T_CONV = int(treatment['converted'].sum())
T_N = len(treatment)
C_RATE = C_CONV / C_N
T_RATE = T_CONV / T_N

print(f"  Control:   {C_CONV:,} / {C_N:,} = {C_RATE:.4%}")
print(f"  Treatment: {T_CONV:,} / {T_N:,} = {T_RATE:.4%}")
print(f"  Lift: {(T_RATE - C_RATE)*100:+.4f}pp ({(T_RATE-C_RATE)/C_RATE*100:+.2f}%)")

# ── 2. EDA — Daily Conversion Rates ──────────────────────────────────────────

print("\n[2/8] Generating EDA plots...")

df['date'] = pd.to_datetime(df['timestamp']).dt.date
dates, ctrl_conv, ctrl_n, trt_conv, trt_n = compute_daily_from_df(df)

ctrl_rates = [c/n*100 if n > 0 else 0 for c, n in zip(ctrl_conv, ctrl_n)]
trt_rates  = [c/n*100 if n > 0 else 0 for c, n in zip(trt_conv, trt_n)]
date_labels = [str(d)[5:] for d in dates]  # MM-DD

fig, axes = plt.subplots(2, 1, figsize=(14, 9))
fig.suptitle('EDA — Daily Conversion Rates & Traffic Volume', fontsize=14, color='#e2e8f0', y=0.98)

# Daily rates
ax = axes[0]
ax.plot(date_labels, ctrl_rates, color=RED, linewidth=2, marker='o', markersize=4, label='Control (old page)')
ax.plot(date_labels, trt_rates, color=GREEN, linewidth=2, marker='o', markersize=4, label='Treatment (new page)')
ax.axhline(C_RATE*100, color=RED, linestyle='--', linewidth=1, alpha=0.5)
ax.axhline(T_RATE*100, color=GREEN, linestyle='--', linewidth=1, alpha=0.5)
ax.set_ylabel('Conversion Rate (%)')
ax.set_title('Daily Conversion Rate: Control vs Treatment')
ax.legend()
ax.grid(True, alpha=0.4)
ax.set_xticks(range(0, len(date_labels), 3))
ax.set_xticklabels(date_labels[::3], rotation=45)

# Daily traffic
ax2 = axes[1]
x = range(len(dates))
ax2.bar([i - 0.2 for i in x], ctrl_n, width=0.4, color=RED, alpha=0.7, label='Control')
ax2.bar([i + 0.2 for i in x], trt_n, width=0.4, color=GREEN, alpha=0.7, label='Treatment')
ax2.set_ylabel('Users per Day')
ax2.set_title('Daily Traffic Volume by Group')
ax2.legend()
ax2.grid(True, alpha=0.4, axis='y')
ax2.set_xticks(range(0, len(date_labels), 3))
ax2.set_xticklabels(date_labels[::3], rotation=45)

plt.tight_layout()
save('01_eda_daily_rates.png')

# ── 3. SRM Check ─────────────────────────────────────────────────────────────

print("\n[3/8] Running experiment health checks...")

srm = check_srm(C_N, T_N)
health = full_health_check(C_N, T_N, C_CONV, T_CONV,
                            daily_control=ctrl_n, daily_treatment=trt_n)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Experiment Health Checks', fontsize=14, color='#e2e8f0')

# SRM pie
ax = axes[0]
expected = [(C_N + T_N) * 0.5, (C_N + T_N) * 0.5]
actual = [C_N, T_N]
x_pos = [0, 1]
width = 0.35
bars1 = ax.bar([p - width/2 for p in x_pos], [C_N, T_N], width, color=[RED, GREEN], alpha=0.8, label='Actual')
bars2 = ax.bar([p + width/2 for p in x_pos], [(C_N+T_N)*0.5, (C_N+T_N)*0.5], width, color=[RED, GREEN], alpha=0.3, label='Expected')
ax.set_xticks(x_pos)
ax.set_xticklabels(['Control', 'Treatment'])
ax.set_ylabel('Users')
ax.set_title(f'SRM Check\np={srm.p_value:.4f} — {"✓ No SRM" if not srm.srm_detected else "⚠ SRM Detected"}',
             color=GREEN if not srm.srm_detected else RED)
ax.legend()
ax.grid(True, alpha=0.3, axis='y')
for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 500,
            f'{bar.get_height():,.0f}', ha='center', va='bottom', fontsize=9, color='#e2e8f0')

# Health scorecard
ax2 = axes[1]
ax2.set_xlim(0, 10)
ax2.set_ylim(0, 10)
ax2.axis('off')
checks = [
    ('Sample Ratio Mismatch', not srm.srm_detected, f'p={srm.p_value:.4f}'),
    ('Adequate Power', health.power_analysis.adequately_powered,
     f'N={C_N:,}'),
    ('Practical Significance', health.practical_significance.practically_significant,
     f'|lift|={abs(T_RATE-C_RATE)*100:.4f}pp'),
]
ax2.set_title('Health Scorecard', fontsize=12, color='#e2e8f0')
for i, (name, passed, val) in enumerate(checks):
    y = 7.5 - i * 2.5
    color = GREEN if passed else RED
    symbol = '✓' if passed else '✗'
    ax2.text(0.5, y, symbol, fontsize=18, color=color, va='center')
    ax2.text(1.5, y + 0.3, name, fontsize=11, color='#e2e8f0', va='center')
    ax2.text(1.5, y - 0.4, val, fontsize=9, color=GRAY, va='center')

score = health.health_score
score_color = GREEN if score >= 80 else YELLOW if score >= 60 else RED
ax2.text(5, 1, f'Health Score: {score}/100', fontsize=13,
         color=score_color, ha='center', fontweight='bold')

plt.tight_layout()
save('02_health_checks.png')

# ── 4. Frequentist Analysis ───────────────────────────────────────────────────

print("\n[4/8] Frequentist analysis...")

freq = two_proportion_z_test(C_CONV, C_N, T_CONV, T_N)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Frequentist Analysis — Two-Proportion Z-Test', fontsize=14, color='#e2e8f0')

# Conversion rates with CI
ax = axes[0]
rates = [C_RATE * 100, T_RATE * 100]
colors = [RED, GREEN]
labels = [f'Control\n{C_RATE:.4%}', f'Treatment\n{T_RATE:.4%}']
bars = ax.bar(labels, rates, color=colors, alpha=0.8, width=0.5)
# Add CI error bars
ci_half = (freq.ci_upper - freq.ci_lower) / 2 * 100
ax.errorbar([0, 1], rates, yerr=[0, ci_half], fmt='none', color='white', capsize=8, linewidth=2)
ax.set_ylabel('Conversion Rate (%)')
ax.set_title(f'Conversion Rates\np={freq.p_value:.4f} | {"Significant ✓" if freq.significant else "Not Significant ✗"}',
             color=GREEN if freq.significant else RED)
ax.set_ylim(11, 13)
ax.grid(True, alpha=0.3, axis='y')
for bar, rate in zip(bars, rates):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
            f'{rate:.4f}%', ha='center', va='bottom', fontsize=10, color='#e2e8f0')

# Z-distribution
ax2 = axes[1]
x = np.linspace(-5, 5, 1000)
y = stats.norm.pdf(x)
ax2.plot(x, y, color=BLUE, linewidth=2)
z_crit = 1.96
ax2.fill_between(x, y, where=(x <= -z_crit), color=GREEN, alpha=0.3, label='Rejection region')
ax2.fill_between(x, y, where=(x >= z_crit), color=GREEN, alpha=0.3)
ax2.axvline(freq.statistic, color=RED, linewidth=2.5, linestyle='--',
            label=f'z={freq.statistic:.3f}')
ax2.axvline(-z_crit, color=GREEN, linewidth=1, linestyle=':')
ax2.axvline(z_crit, color=GREEN, linewidth=1, linestyle=':')
ax2.set_xlabel('Z Statistic')
ax2.set_ylabel('Density')
ax2.set_title(f'Z-Distribution\n95% CI on Lift: [{freq.ci_lower*100:.3f}%, {freq.ci_upper*100:.3f}%]')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
save('03_frequentist_analysis.png')

# ── 5. Bayesian Analysis ──────────────────────────────────────────────────────

print("\n[5/8] Bayesian analysis...")

bayes = beta_binomial_test(C_CONV, C_N, T_CONV, T_N)
posterior_data = plot_posteriors(bayes)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Bayesian Analysis — Beta-Binomial Model', fontsize=14, color='#e2e8f0')

# Posterior distributions
ax = axes[0]
x = posterior_data['x']
ax.plot(x, posterior_data['control_pdf'], color=RED, linewidth=2.5, label=f'Control posterior')
ax.plot(x, posterior_data['treatment_pdf'], color=GREEN, linewidth=2.5, label=f'Treatment posterior')
ax.fill_between(x, posterior_data['control_pdf'], alpha=0.15, color=RED)
ax.fill_between(x, posterior_data['treatment_pdf'], alpha=0.15, color=GREEN)
ax.axvline(C_RATE, color=RED, linestyle='--', linewidth=1, alpha=0.7)
ax.axvline(T_RATE, color=GREEN, linestyle='--', linewidth=1, alpha=0.7)
ax.set_xlabel('Conversion Rate')
ax.set_ylabel('Posterior Density')
ax.set_title(f'Posterior Distributions\nP(Treatment > Control) = {bayes.prob_treatment_better:.1%}')
ax.legend()
ax.grid(True, alpha=0.3)

# Probability bar
ax2 = axes[1]
ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1)
ax2.axis('off')
ax2.set_title('Decision Summary', fontsize=12, color='#e2e8f0')

prob_t = bayes.prob_treatment_better
prob_c = bayes.prob_control_better

# Stacked bar
bar_y = 0.7
bar_h = 0.1
rect_t = mpatches.FancyBboxPatch((0.05, bar_y), prob_t * 0.9, bar_h,
                                   boxstyle="round,pad=0.01", color=GREEN, alpha=0.8)
rect_c = mpatches.FancyBboxPatch((0.05 + prob_t * 0.9, bar_y), prob_c * 0.9, bar_h,
                                   boxstyle="round,pad=0.01", color=RED, alpha=0.8)
ax2.add_patch(rect_t)
ax2.add_patch(rect_c)
ax2.text(0.5, bar_y - 0.08, f'P(Control Better) = {prob_c:.1%}',
         ha='center', color=RED, fontsize=11)
ax2.text(0.5, bar_y + bar_h + 0.04, f'P(Treatment Better) = {prob_t:.1%}',
         ha='center', color=GREEN, fontsize=11)

metrics = [
    ('Expected Loss (Treatment)', f'{bayes.expected_loss_treatment*100:.5f}%'),
    ('95% Credible Interval', f'[{bayes.credible_interval_lower*100:.3f}%, {bayes.credible_interval_upper*100:.3f}%]'),
    ('Relative Lift', f'{bayes.relative_lift_pct:+.2f}%'),
    ('Recommendation', bayes.recommendation[:35] + '...'),
]
for i, (label, val) in enumerate(metrics):
    y = 0.55 - i * 0.12
    ax2.text(0.05, y, label + ':', fontsize=9, color=GRAY, va='center')
    ax2.text(0.95, y, val, fontsize=9, color='#e2e8f0', va='center', ha='right')

plt.tight_layout()
save('04_bayesian_analysis.png')

# ── 6. Sequential Testing ─────────────────────────────────────────────────────

print("\n[6/8] Sequential testing simulation...")

# Simulate sequential experiment using real observed rates
sim_results = simulate_sequential_experiment(
    true_p_control=C_RATE,
    true_p_treatment=T_RATE,
    planned_n=C_N,
    n_interim_looks=20,
    method='obrien_fleming',
)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Sequential Testing — O'Brien-Fleming Alpha Spending", fontsize=14, color='#e2e8f0')

# Boundary chart
ax = axes[0]
fracs = [r['information_fraction'] for r in sim_results]
z_stats = [r['z_statistic'] for r in sim_results]
boundaries = [r['boundary'] for r in sim_results]

ax.plot(fracs, boundaries, color=RED, linestyle='--', linewidth=1.5, label='Upper boundary')
ax.plot(fracs, [-b for b in boundaries], color=RED, linestyle='--', linewidth=1.5, label='Lower boundary')
ax.plot(fracs, z_stats, color=GREEN, linewidth=2.5, marker='o', markersize=4, label='Z statistic')
ax.axhline(0, color=GRAY, linewidth=0.8, alpha=0.5)
ax.fill_between(fracs, boundaries, [max(z_stats)] * len(fracs), alpha=0.05, color=RED)
ax.fill_between(fracs, [-b for b in boundaries], [-max(z_stats)] * len(fracs), alpha=0.05, color=RED)
ax.set_xlabel('Information Fraction (% of planned N)')
ax.set_ylabel('Z Statistic')
ax.set_title("Sequential Boundary vs Z Statistic\n(Simulated at real observed rates)")
ax.legend()
ax.grid(True, alpha=0.3)

# Alpha spending
ax2 = axes[1]
alphas_spent = [2 * (1 - stats.norm.cdf(b)) for b in boundaries]
ax2.plot(fracs, alphas_spent, color=PURPLE, linewidth=2.5, marker='o', markersize=4)
ax2.axhline(0.05, color=YELLOW, linestyle='--', linewidth=1.5, label='Total α=0.05')
ax2.fill_between(fracs, alphas_spent, alpha=0.2, color=PURPLE)
ax2.set_xlabel('Information Fraction')
ax2.set_ylabel('Alpha Spent')
ax2.set_title("Cumulative Alpha Spending\n(O'Brien-Fleming conserves alpha early)")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
save('05_sequential_testing.png')

# ── 7. Power Analysis ─────────────────────────────────────────────────────────

print("\n[7/8] Power analysis...")

mde_values = np.linspace(0.005, 0.10, 50)
required_ns = []
for mde in mde_values:
    p2 = C_RATE * (1 + mde)
    z_a, z_b = stats.norm.ppf(0.975), stats.norm.ppf(0.80)
    p_avg = (C_RATE + p2) / 2
    n = int(np.ceil((z_a * np.sqrt(2 * p_avg * (1-p_avg)) +
                     z_b * np.sqrt(C_RATE*(1-C_RATE) + p2*(1-p2)))**2 / (p2 - C_RATE)**2))
    required_ns.append(n)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Power Analysis — Pre-Experiment Sizing', fontsize=14, color='#e2e8f0')

# Sample size vs MDE
ax = axes[0]
ax.plot(mde_values * 100, [n/1000 for n in required_ns], color=GREEN, linewidth=2.5)
ax.axhline(C_N/1000, color=YELLOW, linestyle='--', linewidth=1.5, label=f'Our N={C_N:,}')
ax.axvline(1.31, color=RED, linestyle=':', linewidth=1.5, label='Actual lift=-1.31%')
ax.fill_between(mde_values * 100, [n/1000 for n in required_ns],
                max(required_ns)/1000, alpha=0.1, color=GREEN, label='Underpowered region')
ax.set_xlabel('Minimum Detectable Effect (%)')
ax.set_ylabel('Required N per Variant (thousands)')
ax.set_title('Required Sample Size vs MDE\n(α=0.05, power=80%)')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# Power curve at our N
ax2 = axes[1]
true_lifts = np.linspace(-0.03, 0.03, 100)
powers = []
for lift in true_lifts:
    p2 = C_RATE + lift
    if p2 <= 0 or p2 >= 1:
        powers.append(0)
        continue
    p_pool = (C_RATE * C_N + p2 * T_N) / (C_N + T_N)
    se_h0 = np.sqrt(p_pool * (1-p_pool) * (1/C_N + 1/T_N))
    se_h1 = np.sqrt(C_RATE*(1-C_RATE)/C_N + p2*(1-p2)/T_N)
    z_crit = 1.96
    ncp = (abs(lift) - z_crit * se_h0) / se_h1 if se_h1 > 0 else 0
    powers.append(float(stats.norm.cdf(ncp)))

ax2.plot(true_lifts * 100, powers, color=BLUE, linewidth=2.5)
ax2.axhline(0.80, color=YELLOW, linestyle='--', linewidth=1.5, label='80% power target')
ax2.axvline(T_RATE*100 - C_RATE*100, color=RED, linestyle=':', linewidth=1.5,
            label=f'Actual lift={((T_RATE-C_RATE)*100):+.3f}pp')
ax2.fill_between(true_lifts * 100, powers, alpha=0.15, color=BLUE)
ax2.set_xlabel('True Lift (percentage points)')
ax2.set_ylabel('Statistical Power')
ax2.set_title(f'Power Curve at N={C_N:,}\n(We have high power at this sample size)')
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
save('06_power_analysis.png')

# ── 8. Decision Summary ───────────────────────────────────────────────────────

print("\n[8/8] Decision summary figure...")

decision = run_decision_engine(C_CONV, C_N, T_CONV, T_N,
                                prob_treatment_better=bayes.prob_treatment_better,
                                srm_p_value=srm.p_value)

fig, ax = plt.subplots(figsize=(12, 7))
ax.set_xlim(0, 12)
ax.set_ylim(0, 10)
ax.axis('off')
fig.patch.set_facecolor('#0a0c0f')

# Title
ax.text(6, 9.3, 'StatSig — Experiment Decision Report', fontsize=16,
        color='#e2e8f0', ha='center', fontweight='bold')
ax.text(6, 8.8, 'Kaggle E-Commerce A/B Test | 290,585 Users | 23 Days', fontsize=10,
        color=GRAY, ha='center')

# Decision box
dec_color = GREEN if decision.decision == 'SHIP' else RED if decision.decision == 'NO_SHIP' else YELLOW
rect = mpatches.FancyBboxPatch((0.5, 7.5), 11, 1.0,
                                boxstyle="round,pad=0.1",
                                facecolor=dec_color + '22',
                                edgecolor=dec_color, linewidth=2)
ax.add_patch(rect)
ax.text(6, 8.05, decision.decision_label, fontsize=18, color=dec_color,
        ha='center', va='center', fontweight='bold')

# Checklist
check_items = decision.checks
y_start = 7.0
for i, check in enumerate(check_items):
    y = y_start - i * 0.9
    status_color = GREEN if check.status == 'pass' else RED if check.status == 'fail' else YELLOW
    symbol = '✓' if check.status == 'pass' else ('⚠' if check.status == 'warn' else '✗')
    ax.text(0.7, y, symbol, fontsize=14, color=status_color, va='center')
    ax.text(1.3, y + 0.12, check.name, fontsize=10, color='#e2e8f0', va='center')
    ax.text(1.3, y - 0.18, check.explanation, fontsize=8, color=GRAY, va='center')
    ax.text(11.3, y, check.value, fontsize=9, color=status_color, va='center', ha='right')

# Key metrics on right
metrics_x = 7.5
ax.text(metrics_x + 1.5, 6.8, 'KEY METRICS', fontsize=9, color=GRAY,
        ha='center', fontweight='bold')
kv_pairs = [
    ('Control Rate', f'{C_RATE:.4%}'),
    ('Treatment Rate', f'{T_RATE:.4%}'),
    ('Relative Lift', f'{(T_RATE-C_RATE)/C_RATE*100:+.2f}%'),
    ('p-value', f'{freq.p_value:.4f}'),
    ('P(B>A)', f'{bayes.prob_treatment_better:.1%}'),
    ('Health Score', f'{health.health_score}/100'),
]
for i, (k, v) in enumerate(kv_pairs):
    y = 6.4 - i * 0.55
    ax.text(metrics_x, y, k + ':', fontsize=9, color=GRAY, va='center')
    v_color = RED if ('+' not in v and 'Rate' not in k and 'Health' not in k
                      and 'p-value' not in k) else '#e2e8f0'
    if k == 'Relative Lift':
        v_color = GREEN if '+' in v else RED
    ax.text(metrics_x + 3, y, v, fontsize=9, color=v_color, va='center', ha='right')

plt.tight_layout()
save('07_decision_summary.png')

# ── Final Summary ─────────────────────────────────────────────────────────────

print("\n" + "="*60)
print("  Analysis Complete!")
print("="*60)
print(f"\n  Decision:  {decision.decision_label}")
print(f"  Reasoning: {decision.reasoning[:80]}...")
print(f"\n  Figures saved to: {FIGURES_DIR}")
print(f"  Files generated:")
for f in sorted(FIGURES_DIR.glob('*.png')):
    size_kb = f.stat().st_size / 1024
    print(f"    {f.name} ({size_kb:.0f}KB)")
print()
