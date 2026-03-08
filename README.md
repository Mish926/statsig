# StatSig — A/B Test Analysis Engine

> A production-grade A/B testing framework implementing the full experiment decision pipeline used at Netflix, Airbnb, and Microsoft — from validity checks through statistical inference to a structured GO/NO-GO verdict.

---

## Demo

![Full Report](api/screenshots/01_full_report.png)
*The Full Report tab runs every check on the real dataset and synthesizes a single GO/NO-GO decision with confidence level, reasoning, and next steps.*

![Daily Time Series](api/screenshots/02_daily_time_series.png)
*Daily conversion rate segment analysis — control vs treatment across 23 days, with heterogeneity detection.*

---

## What This Project Does

Most A/B testing projects stop at running a t-test and checking p < 0.05. That's not how experimentation works at scale.

StatSig implements the **full senior DS decision pipeline**:

1. **Experiment validity first** — Before any analysis, run a Sample Ratio Mismatch (SRM) check. If groups didn't receive equal traffic, the experiment is invalid regardless of the p-value. This is the first thing any senior DS does and most portfolios skip it entirely.

2. **Statistical significance is necessary but not sufficient** — With 290k users you can detect a 0.001pp difference. But is that worth shipping? StatSig separates statistical significance from practical significance using a configurable MDE threshold.

3. **Two schools of inference** — Frequentist (z-test, p-value, CI) and Bayesian (Beta-Binomial posterior, P(treatment > control), expected loss) run in parallel. They often agree — when they don't, that's a signal.

4. **Variance reduction without more data** — CUPED adjusts metrics using pre-experiment covariates, increasing statistical power without collecting more users. Used at Netflix, Booking.com, and Microsoft.

5. **Sequential testing for early stopping** — O'Brien-Fleming and Pocock alpha-spending boundaries let you peek at results without inflating Type I error. The standard approach used at Airbnb and Optimizely.

6. **Multiple testing correction** — Running N experiments simultaneously inflates false positives. Benjamini-Hochberg FDR correction keeps the experiment program honest.

7. **Business impact translation** — Statistical results translated into daily/monthly/annual revenue impact with 95% confidence intervals. Answers the question executives actually ask: *how much money does this move?*

8. **Structured GO/NO-GO decision** — A decision engine synthesizes every check into a single verdict with confidence level, per-check pass/warn/fail status, and recommended next steps.

---

## Results — Real Dataset Analysis

**Dataset:** [Kaggle E-Commerce A/B Test](https://www.kaggle.com/datasets/zhangluyuan/ab-testing) — 294,478 rows, cleaned to 290,585 users after removing mismatched group/page assignments.

**Experiment:** Old landing page (control) vs new landing page (treatment), January 2–24 2017.

| Metric | Value |
|--------|-------|
| Control conversion rate | 12.0386% |
| Treatment conversion rate | 11.8807% |
| Absolute lift | −0.1579pp |
| Relative lift | −1.31% |
| p-value (z-test) | 0.1897 |
| P(treatment better) — Bayesian | 9.36% |
| SRM check | p=0.9453 ✅ No mismatch |
| Health score | 85/100 |
| **Final decision** | **🚫 DO NOT SHIP** |

**Why this result matters:** A negative result is not a failure — it's the whole point of A/B testing. The framework correctly identified that the new page underperforms control on 14 of 23 days, with 90.6% Bayesian probability that the old page is better. Shipping this would cost an estimated −$218K/year. The system prevented a bad ship.

---

## Architecture

```
statsig/
├── src/
│   ├── frequentist.py          # z-test, t-test, chi-square, power analysis
│   ├── bayesian.py             # Beta-Binomial posterior, expected loss, credible intervals
│   ├── cuped.py                # Variance reduction via pre-experiment covariate
│   ├── sequential.py           # O'Brien-Fleming & Pocock alpha spending
│   ├── multiple_testing.py     # Benjamini-Hochberg FDR, Bonferroni FWER
│   ├── business_impact.py      # Revenue lift, annualized impact, CI
│   ├── experiment_validator.py # SRM check, practical significance, power check
│   ├── decision_engine.py      # Synthesizes all checks → GO/NO-GO verdict
│   ├── segment_analysis.py     # Time-based & subgroup heterogeneity detection
│   └── data_loader.py          # Real dataset loader + synthetic data generator
├── api/
│   └── app.py                  # FastAPI backend — 12 endpoints
├── frontend/
│   └── index.html              # Interactive dashboard — 8 tabs
├── notebooks/
│   └── analysis.py             # Full analysis script → saves 7 figures
├── results/
│   ├── metrics.json            # All results from real dataset
│   └── figures/                # Generated plots (EDA, posteriors, power curves, etc.)
└── data/
    └── ab_data.csv             # Kaggle dataset (not committed — see setup)
```

---

## Statistical Methods Reference

| Module | Method | What It Solves |
|--------|--------|----------------|
| `frequentist.py` | Two-proportion z-test | Binary conversion rate comparison |
| `frequentist.py` | Welch's t-test | Continuous metrics (revenue, session time) |
| `frequentist.py` | Sample size calculator | Pre-experiment power planning |
| `bayesian.py` | Beta-Binomial conjugate | Uncertainty quantification without p-value thresholds |
| `bayesian.py` | Expected loss | Decision-theoretic risk of choosing wrong variant |
| `cuped.py` | CUPED | Variance reduction via covariate — more power, same N |
| `sequential.py` | O'Brien-Fleming | Conservative early stopping with alpha spending |
| `sequential.py` | Pocock | Aggressive early stopping |
| `multiple_testing.py` | Benjamini-Hochberg | FDR control across simultaneous experiments |
| `experiment_validator.py` | SRM check | Detect broken experiment assignment |
| `experiment_validator.py` | Practical significance | Separate stat sig from business sig |
| `decision_engine.py` | Full decision pipeline | Structured GO/NO-GO with all checks |
| `segment_analysis.py` | Time segmentation | Novelty effect & daily heterogeneity |

---

## Setup & Running

### Prerequisites
- Python 3.9+
- pip

### 1. Clone the repo

```bash
git clone https://github.com/Mish926/statsig.git
cd statsig
```

### 2. Install dependencies

```bash
pip install fastapi uvicorn scipy numpy pandas pydantic python-multipart
```

### 3. Download the dataset

Download `ab_data.csv` from [Kaggle](https://www.kaggle.com/datasets/zhangluyuan/ab-testing) and place it at:

```
statsig/data/ab_data.csv
```

### 4. Run the API

```bash
python3 api/app.py
```

You should see:
```
INFO: Uvicorn running on http://0.0.0.0:8000
```

### 5. Open the dashboard

Double-click `frontend/index.html` in Finder, or open it in any browser.

Click **★ Full Report → Run Full Analysis** to run every check on the real dataset.

### 6. Generate analysis figures (optional)

```bash
python3 notebooks/analysis.py
```

Saves 7 figures to `results/figures/` — EDA, health checks, frequentist, Bayesian posteriors, sequential boundaries, power curves, and decision summary.

---

## API Endpoints

The FastAPI backend exposes 12 endpoints. Full interactive docs at `http://localhost:8000/docs`.

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/frequentist/z-test` | POST | Two-proportion z-test |
| `/api/frequentist/sample-size` | POST | Sample size calculator |
| `/api/bayesian/test` | POST | Beta-Binomial posterior analysis |
| `/api/sequential/test` | POST | Sequential test with alpha spending |
| `/api/sequential/simulate` | GET | Simulate sequential experiment |
| `/api/multiple-testing/correct` | POST | BH or Bonferroni correction |
| `/api/business-impact` | POST | Revenue impact calculator |
| `/api/novelty-effect` | POST | Novelty effect detection |
| `/api/health` | POST | SRM + power + practical significance |
| `/api/decision` | POST | Full GO/NO-GO decision engine |
| `/api/full-report` | GET | Complete analysis on real dataset |
| `/api/demo` | GET | Demo analysis on synthetic data |

---

## Tech Stack

`Python` · `FastAPI` · `SciPy` · `NumPy` · `Pandas` · `Matplotlib` · `Uvicorn` · `Chart.js`

---

## Key References

- Kohavi, Tang, Xu — *Trustworthy Online Controlled Experiments* (the A/B testing bible)
- Deng et al. (2013) — *Improving Sensitivity of Online Controlled Experiments* (CUPED paper)
- Johari et al. (2017) — *Peeking at A/B Tests* (sequential testing at Optimizely)
- O'Brien & Fleming (1979) — *A Multiple Testing Procedure for Clinical Trials*
