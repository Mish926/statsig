"""
app.py — StatSig FastAPI backend
Serves all statistical analysis endpoints
"""

import json
import numpy as np
from pathlib import Path
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.frequentist import two_proportion_z_test, two_sample_t_test, sample_size_calculator
from src.bayesian import beta_binomial_test, plot_posteriors
from src.cuped import cuped_adjustment
from src.sequential import sequential_test, simulate_sequential_experiment
from src.multiple_testing import benjamini_hochberg, bonferroni_correction, detect_novelty_effect
from src.business_impact import compute_business_impact
from src.data_loader import load_kaggle_ab_dataset, generate_synthetic_dataset, generate_daily_timeseries

app = FastAPI(
    title="StatSig — A/B Test Analysis Engine",
    description="Production-grade A/B testing: Frequentist, Bayesian, CUPED, Sequential, Business Impact",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request Models ──────────────────────────────────────────────────────────

class ProportionTestRequest(BaseModel):
    control_conversions: int = Field(..., gt=0)
    control_n: int = Field(..., gt=0)
    treatment_conversions: int = Field(..., gt=0)
    treatment_n: int = Field(..., gt=0)
    alpha: float = Field(0.05, gt=0, lt=1)

class SampleSizeRequest(BaseModel):
    baseline_rate: float = Field(..., gt=0, lt=1)
    mde: float = Field(..., gt=0, description="Relative MDE e.g. 0.10 = 10% lift")
    alpha: float = Field(0.05, gt=0, lt=1)
    power: float = Field(0.80, gt=0, lt=1)

class SequentialTestRequest(BaseModel):
    control_conversions: int
    control_n: int
    treatment_conversions: int
    treatment_n: int
    planned_n: int
    alpha: float = 0.05
    method: str = "obrien_fleming"

class BusinessImpactRequest(BaseModel):
    daily_traffic: int = Field(..., gt=0)
    control_conversions: int
    control_n: int
    treatment_conversions: int
    treatment_n: int
    revenue_per_conversion: float = Field(..., gt=0)
    experiment_days: int = Field(14, gt=0)
    alpha: float = 0.05

class MultipleTestingRequest(BaseModel):
    p_values: list
    alpha: float = 0.05
    method: str = "benjamini_hochberg"
    experiment_names: Optional[list] = None

class DatasetRequest(BaseModel):
    dataset: str = "synthetic"
    filepath: Optional[str] = None


# ── Helpers ──────────────────────────────────────────────────────────────────

def _to_dict(obj):
    """Recursively convert dataclass to JSON-serializable dict."""
    if hasattr(obj, '__dataclass_fields__'):
        return {k: _to_dict(getattr(obj, k)) for k in obj.__dataclass_fields__}
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, list):
        return [_to_dict(i) for i in obj]
    elif isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    elif isinstance(obj, tuple):
        return [_to_dict(i) for i in obj]
    return obj


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def root():
    frontend = Path(__file__).parent.parent / "frontend" / "index.html"
    if frontend.exists():
        return HTMLResponse(frontend.read_text())
    return HTMLResponse("<h1>StatSig API running. Visit /docs for API reference.</h1>")


@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0.0"}


@app.post("/api/frequentist/z-test")
async def z_test(req: ProportionTestRequest):
    result = two_proportion_z_test(
        req.control_conversions, req.control_n,
        req.treatment_conversions, req.treatment_n,
        req.alpha,
    )
    return _to_dict(result)


@app.post("/api/frequentist/sample-size")
async def sample_size(req: SampleSizeRequest):
    return sample_size_calculator(req.baseline_rate, req.mde, req.alpha, req.power)


@app.post("/api/bayesian/test")
async def bayesian_test(req: ProportionTestRequest):
    result = beta_binomial_test(
        req.control_conversions, req.control_n,
        req.treatment_conversions, req.treatment_n,
    )
    posterior_data = plot_posteriors(result)
    return {**_to_dict(result), "posterior_plot_data": posterior_data}


@app.post("/api/sequential/test")
async def run_sequential_test(req: SequentialTestRequest):
    result = sequential_test(
        req.control_conversions, req.control_n,
        req.treatment_conversions, req.treatment_n,
        req.planned_n, req.alpha, req.method,
    )
    return _to_dict(result)


@app.get("/api/sequential/simulate")
async def simulate_sequential(
    true_p_control: float = 0.10,
    true_p_treatment: float = 0.115,
    planned_n: int = 50000,
    method: str = "obrien_fleming",
):
    results = simulate_sequential_experiment(
        true_p_control, true_p_treatment, planned_n, method=method
    )
    return {"simulation": results, "method": method}


@app.post("/api/multiple-testing/correct")
async def multiple_testing(req: MultipleTestingRequest):
    if req.method == "bonferroni":
        result = bonferroni_correction(req.p_values, req.alpha, req.experiment_names)
    else:
        result = benjamini_hochberg(req.p_values, req.alpha, req.experiment_names)
    return _to_dict(result)


@app.post("/api/business-impact")
async def business_impact(req: BusinessImpactRequest):
    result = compute_business_impact(
        req.daily_traffic,
        req.control_conversions, req.control_n,
        req.treatment_conversions, req.treatment_n,
        req.revenue_per_conversion,
        req.experiment_days, req.alpha,
    )
    return _to_dict(result)


@app.post("/api/novelty-effect")
async def novelty_effect(req: ProportionTestRequest):
    """Detect novelty effect using simulated daily time series."""
    p_c = req.control_conversions / req.control_n
    p_t = req.treatment_conversions / req.treatment_n

    control_ts, treatment_ts = generate_daily_timeseries(
        n_days=30, control_rate=p_c, treatment_rate=p_t,
        novelty_boost=max(0, (p_t - p_c) * 1.5),
    )
    from src.multiple_testing import detect_novelty_effect as _detect
    result = _detect(control_ts, treatment_ts)
    return _to_dict(result)


@app.get("/api/demo")
async def demo_analysis():
    """Run full analysis pipeline on real Kaggle dataset (or synthetic fallback)."""
    data_path = Path(__file__).parent.parent / "data" / "ab_data.csv"
    if data_path.exists():
        data = load_kaggle_ab_dataset(str(data_path))
    else:
        data = generate_synthetic_dataset(
            n_per_variant=50_000,
            true_control_rate=0.12,
            true_treatment_rate=0.118,
        )

    freq = two_proportion_z_test(
        data.control_conversions, data.control_n,
        data.treatment_conversions, data.treatment_n,
    )
    bayes = beta_binomial_test(
        data.control_conversions, data.control_n,
        data.treatment_conversions, data.treatment_n,
    )
    seq = sequential_test(
        data.control_conversions, data.control_n,
        data.treatment_conversions, data.treatment_n,
        planned_n=data.control_n,
    )
    impact = compute_business_impact(
        daily_traffic=data.daily_traffic,
        control_conversions=data.control_conversions,
        control_n=data.control_n,
        treatment_conversions=data.treatment_conversions,
        treatment_n=data.treatment_n,
        revenue_per_conversion=28.0,
        experiment_days=data.experiment_days,
    )
    posterior = plot_posteriors(bayes)

    return {
        "dataset": data.description,
        "frequentist": _to_dict(freq),
        "bayesian": {**_to_dict(bayes), "posterior_plot_data": posterior},
        "sequential": _to_dict(seq),
        "business_impact": _to_dict(impact),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)


# ── New endpoints: Validator, Decision Engine, Segments ──────────────────────

from src.experiment_validator import check_srm, check_practical_significance, check_power, full_health_check
from src.decision_engine import run_decision_engine
from src.segment_analysis import analyze_time_segments, compute_daily_from_df
import pandas as pd


class FullAnalysisRequest(BaseModel):
    control_conversions: int
    control_n: int
    treatment_conversions: int
    treatment_n: int
    alpha: float = 0.05
    mde_relative: float = 0.01
    bayesian_threshold: float = 0.95
    daily_traffic: int = 10000
    revenue_per_conversion: float = 30.0


@app.post("/api/decision")
async def decision_report(req: FullAnalysisRequest):
    """Full GO/NO-GO decision — runs ALL checks and synthesizes into one verdict."""
    result = run_decision_engine(
        control_conversions=req.control_conversions,
        control_n=req.control_n,
        treatment_conversions=req.treatment_conversions,
        treatment_n=req.treatment_n,
        alpha=req.alpha,
        mde_relative=req.mde_relative,
        bayesian_threshold=req.bayesian_threshold,
    )
    return _to_dict(result)


@app.post("/api/health")
async def experiment_health(req: ProportionTestRequest):
    """Run SRM, power, and practical significance health checks."""
    result = full_health_check(
        control_n=req.control_n,
        treatment_n=req.treatment_n,
        control_conversions=req.control_conversions,
        treatment_conversions=req.treatment_conversions,
    )
    return _to_dict(result)


@app.get("/api/full-report")
async def full_report():
    """Complete analysis of real Kaggle dataset — every check, every method."""
    data_path = Path(__file__).parent.parent / "data" / "ab_data.csv"
    if data_path.exists():
        data = load_kaggle_ab_dataset(str(data_path))
        df = pd.read_csv(str(data_path))
        df = df[~((df['group']=='control') & (df['landing_page']=='new_page'))]
        df = df[~((df['group']=='treatment') & (df['landing_page']=='old_page'))]
        df['date'] = pd.to_datetime(df['timestamp']).dt.date
        dates, ctrl_conv, ctrl_n, trt_conv, trt_n = compute_daily_from_df(df)
    else:
        data = generate_synthetic_dataset(50000, 0.12, 0.118)
        dates, ctrl_conv, ctrl_n, trt_conv, trt_n = None, None, None, None, None

    freq = two_proportion_z_test(data.control_conversions, data.control_n,
                                  data.treatment_conversions, data.treatment_n)
    bayes = beta_binomial_test(data.control_conversions, data.control_n,
                                data.treatment_conversions, data.treatment_n)
    health = full_health_check(data.control_n, data.treatment_n,
                                data.control_conversions, data.treatment_conversions)
    decision = run_decision_engine(
        data.control_conversions, data.control_n,
        data.treatment_conversions, data.treatment_n,
        prob_treatment_better=bayes.prob_treatment_better,
        srm_p_value=health.srm.p_value,
    )
    impact = compute_business_impact(
        daily_traffic=data.daily_traffic,
        control_conversions=data.control_conversions, control_n=data.control_n,
        treatment_conversions=data.treatment_conversions, treatment_n=data.treatment_n,
        revenue_per_conversion=30.0, experiment_days=data.experiment_days,
    )

    time_segments = None
    if dates:
        seg_report = analyze_time_segments(ctrl_conv, ctrl_n, trt_conv, trt_n, dates)
        time_segments = _to_dict(seg_report)

    return {
        "dataset": data.description,
        "frequentist": _to_dict(freq),
        "bayesian": {**_to_dict(bayes), "posterior_plot_data": plot_posteriors(bayes)},
        "health": _to_dict(health),
        "decision": _to_dict(decision),
        "business_impact": _to_dict(impact),
        "time_segments": time_segments,
    }
