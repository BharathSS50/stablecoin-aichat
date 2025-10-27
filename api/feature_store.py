import os, glob, pandas as pd
from fastapi import APIRouter, HTTPException, Query

router = APIRouter(prefix="/features", tags=["features"])
BASE_DATA = os.getenv("DATA_DIR", "./data")  # expects per-chain subfolders: data/eth, data/tron, ...

def list_chains():
    if not os.path.isdir(BASE_DATA): return []
    return sorted([d for d in os.listdir(BASE_DATA) if os.path.isdir(os.path.join(BASE_DATA, d))])

def _paths(chain: str):
    root = os.path.join(BASE_DATA, chain)
    return {
        "hourly_csv": os.path.join(root, "hourly_metrics.csv"),
        "daily_csv" : os.path.join(root, "daily_metrics.csv"),
        "parquet_glob": os.path.join(root, "*.parquet"),
        "root": root,
    }

def _load_hourly_daily(chain: str):
    P = _paths(chain)
    if not os.path.isdir(P["root"]):
        raise HTTPException(404, f"Chain '{chain}' not found under {BASE_DATA}")

    # Prefer aggregated CSVs if present
    if os.path.exists(P["hourly_csv"]) and os.path.exists(P["daily_csv"]):
        h = pd.read_csv(P["hourly_csv"], parse_dates=[0])
        d = pd.read_csv(P["daily_csv"],  parse_dates=[0])
        if "date_hour" not in h.columns: h.rename(columns={h.columns[0]:"date_hour"}, inplace=True)
        if "day" not in d.columns: d.rename(columns={d.columns[0]:"day"}, inplace=True)
        return h, d

    # Otherwise, load parquet and aggregate
    files = sorted(glob.glob(P["parquet_glob"]))
    if not files:
        raise HTTPException(404, f"No hourly/daily CSVs or parquet files found for '{chain}' in {P['root']}")
    df = pd.concat(pd.read_parquet(f) for f in files)
    tscol = "block_timestamp" if "block_timestamp" in df.columns else df.columns[0]
    df[tscol] = pd.to_datetime(df[tscol], utc=True)
    df = df.sort_values(tscol)
    df["date_hour"] = df[tscol].dt.floor("h")
    df["day"] = df[tscol].dt.date

    txcol = "tx_hash" if "tx_hash" in df.columns else ("hash" if "hash" in df.columns else None)
    if txcol is None:
        df["__row"] = 1
        txcol = "__row"

    fee_col = "fee_eth" if "fee_eth" in df.columns else None
    gas_col = "gas_price_gwei" if "gas_price_gwei" in df.columns else None
    val_col = "value_eth" if "value_eth" in df.columns else None

    agg_h = {"tx_count": (txcol, "count")}
    if fee_col: agg_h["avg_fee_eth"] = (fee_col, "mean")
    if gas_col: agg_h["avg_gas_price_gwei"] = (gas_col, "mean")
    if val_col: agg_h["avg_value_eth"] = (val_col, "mean")

    h = df.groupby("date_hour", as_index=False).agg(**agg_h)

    agg_d = {"tx_count": ("tx_count", "sum")}
    if "avg_fee_eth" in h.columns: agg_d["avg_fee_eth"] = ("avg_fee_eth", "mean")
    if "avg_gas_price_gwei" in h.columns: agg_d["avg_gas_price_gwei"] = ("avg_gas_price_gwei", "mean")
    if "avg_value_eth" in h.columns: agg_d["avg_value_eth"] = ("avg_value_eth", "mean")

    d = h.copy()
    d["day"] = d["date_hour"].dt.date
    d = d.groupby("day", as_index=False).agg(**agg_d)
    d["day"] = pd.to_datetime(d["day"])
    return h, d

@router.get("/chains")
def chains():
    return {"ok": True, "chains": list_chains()}

@router.get("/{chain}/hourly")
def hourly(chain: str, start: str | None = Query(None), end: str | None = Query(None)):
    h, _ = _load_hourly_daily(chain)
    if start: h = h[h["date_hour"] >= pd.to_datetime(start)]
    if end:   h = h[h["date_hour"] <= pd.to_datetime(end)]
    return {"ok": True, "rows": h.to_dict(orient="records")}

@router.get("/{chain}/daily")
def daily(chain: str, start: str | None = Query(None), end: str | None = Query(None)):
    _, d = _load_hourly_daily(chain)
    if start: d = d[d["day"] >= pd.to_datetime(start)]
    if end:   d = d[d["day"] <= pd.to_datetime(end)]
    return {"ok": True, "rows": d.to_dict(orient="records")}

@router.get("/{chain}/hod_stats")
def hour_of_day_stats(
    chain: str,
    days: int = Query(7, ge=1, le=60),
    metric: str = Query("avg_fee_eth")
):
    """
    Aggregate by hour-of-day (UTC) over the last N days and return ranking by mean(metric).
    """
    h, d = _load_hourly_daily(chain)
    if metric not in h.columns:
        raise HTTPException(400, f"Metric '{metric}' not found in hourly data. Available: {list(h.columns)}")

    import pandas as pd
    max_ts = pd.to_datetime(h["date_hour"]).max()
    start_cut = max_ts - pd.Timedelta(days=days)
    hs = h[h["date_hour"] > start_cut].copy()
    if hs.empty:
        raise HTTPException(400, f"No hourly rows in the last {days} days for chain={chain}.")

    hs["hour"] = pd.to_datetime(hs["date_hour"]).dt.hour
    grouped = (
        hs.groupby("hour")
          .agg(
              mean_metric=(metric, "mean"),
              p25_metric=(metric, lambda s: s.quantile(0.25)),
              p50_metric=(metric, "median"),
              p75_metric=(metric, lambda s: s.quantile(0.75)),
              mean_tx=("tx_count", "mean") if "tx_count" in hs.columns else ("date_hour", "count")
          )
          .reset_index()
          .sort_values("mean_metric", ascending=True)
    )
    best = grouped.iloc[0].to_dict()
    return {
        "ok": True,
        "chain": chain,
        "days": days,
        "metric": metric,
        "best_hour_utc": int(best["hour"]),
        "best": best,
        "ranking": grouped.to_dict(orient="records")
    }

