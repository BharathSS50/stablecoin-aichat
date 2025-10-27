import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from .feature_store import _load_hourly_daily, list_chains

router = APIRouter(prefix="/datacard", tags=["datacard"])

def _card_for_chain(chain: str, days: int) -> str:
    h, d = _load_hourly_daily(chain)
    d = d.sort_values("day").tail(days)
    if d.empty:
        raise HTTPException(400, f"No daily data for {chain}")
    last72 = h.sort_values("date_hour").tail(72)

    head = [f"[{chain.upper()} Trend Data Card] (last {len(d)} days)"]
    for _, row in d.iterrows():
        f_fee = f"{row['avg_fee_eth']:.6f}" if "avg_fee_eth" in row else "NA"
        f_gas = f"{row['avg_gas_price_gwei']:.2f}" if "avg_gas_price_gwei" in row else "NA"
        head.append(f"- {row['day'].date()}: tx={int(row['tx_count'])}, avg_fee_eth={f_fee}, avg_gas_gwei={f_gas}")

    lines = head
    if not last72.empty and "avg_fee_eth" in last72.columns:
        top = last72.sort_values("avg_fee_eth", ascending=False).head(5)
        bot = last72.sort_values("avg_fee_eth", ascending=True).head(5)
        lines.append("Recent high-fee hours:")
        for _, r in top.iterrows():
            lines.append(f"  • {r['date_hour']}: fee_eth≈{r['avg_fee_eth']:.6f}, tx={int(r['tx_count'])}")
        lines.append("Recent low-fee hours:")
        for _, r in bot.iterrows():
            lines.append(f"  • {r['date_hour']}: fee_eth≈{r['avg_fee_eth']:.6f}, tx={int(r['tx_count'])}")
            # Add hour-of-day (UTC) summary across recent days
        try:
            import pandas as pd
            max_ts = pd.to_datetime(h["date_hour"]).max()
            start_cut = max_ts - pd.Timedelta(days=days)
            hs = h[h["date_hour"] > start_cut].copy()
            if "avg_fee_eth" in hs.columns and not hs.empty:
                hs["hour"] = pd.to_datetime(hs["date_hour"]).dt.hour
                hod = hs.groupby("hour")["avg_fee_eth"].mean().sort_values()
                best_hour = int(hod.index[0])
                best_val = float(hod.iloc[0])
                lines.append(
                    f"Hour-of-day (UTC) with lowest mean avg_fee_eth over last {days} days: {best_hour:02d}:00 (≈{best_val:.6f} ETH)."
                )
                top3 = ", ".join([f"{int(h):02d}" for h in hod.index[:3]])
                bot3 = ", ".join([f"{int(h):02d}" for h in hod.index[-3:]])
                lines.append(f"Top-3 cheapest hours (UTC): {top3}.  Top-3 expensive: {bot3}.")
        except Exception:
            pass
    
    return "\n".join(lines)

@router.get("/multi")
def multi(chains: str = Query("eth"), days: int = Query(7, ge=1, le=31)):
    requested = [c.strip().lower() for c in chains.split(",") if c.strip()]
    available = set(list_chains())
    found = [c for c in requested if c in available]
    if not found:
        raise HTTPException(404, f"No matching chains found. Available: {sorted(list(available))}")
    cards = [_card_for_chain(c, days) for c in found]
    return {"ok": True, "card": "\n\n".join(cards), "chains": found}
