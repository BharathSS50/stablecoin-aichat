import os
import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Import our routers AND the internal helpers to avoid self-HTTP
from .feature_store import router as features_router, list_chains, _load_hourly_daily
from .datacard import router as datacard_router
from .predict import router as predict_router

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
MODEL_NAME = os.getenv("MODEL_NAME", "mistral")

SYSTEM_PROMPT = """You are StableRoute, a helpful assistant for stablecoin and network rail questions.
Use the attached Data Cards and summaries as ground truth for numeric values. If numbers are missing, say so.
Do not provide investment advice. Be concise and specific when recommending a rail or time.
Always answer in UTC unless the user specifies a timezone.
"""

app = FastAPI(title="StableRoute API (stablecoin-aichat)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
)

app.include_router(features_router)
app.include_router(datacard_router)
app.include_router(predict_router)

class ChatRequest(BaseModel):
    message: str
    chains: list[str] | None = None
    days: int = 7

def _build_datacard_inline(chain: str, days: int) -> str:
    """Build the same Data Card text as /datacard but without HTTP calls."""
    import pandas as pd
    try:
        h, d = _load_hourly_daily(chain)
        d = d.sort_values("day").tail(days)
        if d.empty:
            return f"[{chain.upper()} Trend Data Card] No daily data.\n"
        last72 = h.sort_values("date_hour").tail(72)

        lines = [f"[{chain.upper()} Trend Data Card] (last {len(d)} days)"]
        for _, row in d.iterrows():
            f_fee = f"{row['avg_fee_eth']:.6f}" if "avg_fee_eth" in row else "NA"
            f_gas = f"{row['avg_gas_price_gwei']:.2f}" if "avg_gas_price_gwei" in row else "NA"
            lines.append(f"- {row['day'].date()}: tx={int(row['tx_count'])}, avg_fee_eth={f_fee}, avg_gas_gwei={f_gas}")

        if not last72.empty and "avg_fee_eth" in last72.columns:
            top = last72.sort_values("avg_fee_eth", ascending=False).head(5)
            bot = last72.sort_values("avg_fee_eth", ascending=True).head(5)
            lines.append("Recent high-fee hours:")
            for _, r in top.iterrows():
                lines.append(f"  • {r['date_hour']}: fee_eth≈{r['avg_fee_eth']:.6f}, tx={int(r['tx_count'])}")
            lines.append("Recent low-fee hours:")
            for _, r in bot.iterrows():
                lines.append(f"  • {r['date_hour']}: fee_eth≈{r['avg_fee_eth']:.6f}, tx={int(r['tx_count'])}")

        # Hour-of-day summary across last N days
        max_ts = pd.to_datetime(h["date_hour"]).max()
        start_cut = max_ts - pd.Timedelta(days=days)
        hs = h[h["date_hour"] > start_cut].copy()
        if "avg_fee_eth" in hs.columns and not hs.empty:
            hs["hour"] = pd.to_datetime(hs["date_hour"]).dt.hour
            hod = hs.groupby("hour")["avg_fee_eth"].mean().sort_values()
            best_hour = int(hod.index[0])
            best_val = float(hod.iloc[0])
            lines.append(
                f"Hour-of-day (UTC) with lowest mean avg_fee_eth over last {days} days: "
                f"{best_hour:02d}:00 (≈{best_val:.6f} ETH)."
            )
            top3 = ", ".join([f"{int(h):02d}" for h in hod.index[:3]])
            bot3 = ", ".join([f"{int(h):02d}" for h in hod.index[-3:]])
            lines.append(f"Top-3 cheapest hours (UTC): {top3}.  Top-3 expensive: {bot3}.")

        return "\n".join(lines)
    except Exception as e:
        return f"[{chain.upper()} Trend Data Card] Error building card: {e}"

def _build_hod_hint_inline(chain: str, days: int) -> str:
    """Compute hour-of-day best hour inline, for reliable answers to 'which hour usually...'."""
    import pandas as pd
    try:
        h, _ = _load_hourly_daily(chain)
        max_ts = pd.to_datetime(h["date_hour"]).max()
        start_cut = max_ts - pd.Timedelta(days=days)
        hs = h[h["date_hour"] > start_cut].copy()
        if hs.empty or "avg_fee_eth" not in hs.columns:
            return ""
        hs["hour"] = pd.to_datetime(hs["date_hour"]).dt.hour
        grouped = hs.groupby("hour")["avg_fee_eth"].mean().sort_values()
        best_hour = int(grouped.index[0])
        best_val = float(grouped.iloc[0])
        return (f"[HOD Summary] Over the last {days} days on {chain.upper()}, "
                f"the lowest mean avg_fee_eth occurs at {best_hour:02d}:00 UTC (≈{best_val:.6f} ETH). "
                "Use this when asked for 'which hour usually...'.")
    except Exception:
        return ""

@app.get("/healthz")
def healthz():
    return {"ok": True, "chains": list_chains(), "model": MODEL_NAME, "ollama": OLLAMA_HOST}

@app.post("/chat")
async def chat(req: ChatRequest):
    try:
        chains = req.chains or list_chains() or ["eth"]

        # Build data cards & HoD summaries inline (no self-HTTP)
        cards = [_build_datacard_inline(c, req.days) for c in chains]
        hods  = [_build_hod_hint_inline(c, req.days) for c in chains]
        card_blob = "\n\n".join([c for c in cards if c])
        hod_blob  = "\n".join([h for h in hods if h])

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if card_blob:
            messages.append({"role": "system", "content": card_blob})
        if hod_blob:
            messages.append({"role": "system", "content": hod_blob})
        messages.append({"role": "user", "content": req.message})

        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(
                f"{OLLAMA_HOST}/api/chat",
                json={"model": MODEL_NAME, "messages": messages, "stream": False},
            )
            # if Ollama is down or errors, return a clear JSON error (never None)
            if resp.status_code != 200:
                return {
                    "ok": False,
                    "error": f"Ollama returned {resp.status_code}",
                    "chains_used": chains,
                    "days": req.days
                }
            data = resp.json()
            reply = data.get("message", {}).get("content") or ""
            return {"ok": True, "reply": reply, "chains_used": chains, "days": req.days}

    except Exception as e:
        # Never let the route fall through; always return JSON
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
