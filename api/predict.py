import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from .feature_store import _load_hourly_daily

router = APIRouter(prefix="/predict", tags=["predict"])

def _forecast_daily_avg_fee(daily: pd.DataFrame, periods: int):
    s = daily.sort_values("day").set_index("day")
    if "avg_fee_eth" not in s.columns:
        raise HTTPException(400, "avg_fee_eth not available for forecasting.")
    y = s["avg_fee_eth"].asfreq("D").ffill()
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        model = ExponentialSmoothing(y, trend="add", seasonal=None)
        fit = model.fit(optimized=True)
        f = fit.forecast(periods)
        return f
    except Exception as e:
        raise HTTPException(500, f"Forecast failed: {e}")

@router.get("/{chain}/month_best_day")
def month_best_day(chain: str,
                   year: int = Query(..., ge=2015, le=2100),
                   month: int = Query(..., ge=1, le=12)):
    _, d = _load_hourly_daily(chain)
    d = d.sort_values("day")
    start = pd.Timestamp(year=year, month=month, day=1)
    end   = start + pd.offsets.MonthBegin(1)
    periods = (end - start).days
    if periods <= 0:
        raise HTTPException(400, "Invalid month")
    f = _forecast_daily_avg_fee(d, periods)
    f = f[(f.index >= start) & (f.index < end)]
    if f.empty:
        raise HTTPException(400, "No forecast produced for that window.")
    rec_day = f.idxmin().date()
    return {
        "ok": True,
        "chain": chain,
        "month": f"{year:04d}-{month:02d}",
        "recommendation": {"best_day": str(rec_day), "expected_avg_fee_eth": float(f.min())},
        "daily_forecast": [{"day": str(idx.date()), "avg_fee_eth": float(val)} for idx, val in f.items()]
    }
