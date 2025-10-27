import streamlit as st, requests, pandas as pd

API_ROOT = "http://localhost:8000"  # FastAPI port
API_CHAINS = f"{API_ROOT}/features/chains"
API_DATACARD = f"{API_ROOT}/datacard/multi"
API_CHAT = f"{API_ROOT}/chat"

st.set_page_config(page_title="StableRoute", layout="wide")
st.title("🧭 StableRoute — Data-aware Stablecoin Chat")

# Sidebar: chains + days
try:
    chains = requests.get(API_CHAINS, timeout=5).json().get("chains", [])
except Exception:
    chains = []
sel = st.sidebar.multiselect("Chains (auto-detected from data/)", chains or ["eth"], default=chains or ["eth"])
days = st.sidebar.slider("Days of history in Data Card", 3, 31, 7)

# Data Card preview
with st.expander("Trend Data Card (preview)"):
    try:
        qs = ",".join(sel or ["eth"])
        card = requests.get(API_DATACARD, params={"chains": qs, "days": days}, timeout=10).json().get("card","")
        st.code(card or "No data card available.", language="markdown")
    except Exception as e:
        st.warning(f"DataCard not available: {e}")

# Chat
if "history" not in st.session_state: st.session_state.history = []

prompt = st.text_area("Ask anything about fees, rails, timing, etc.", height=120,
                      placeholder="e.g., Which rail has lowest fee now? Best day in Nov 2025 on ETH?")
col_a, col_b = st.columns([1,1])
send = col_a.button("Send")
clear = col_b.button("Clear")

if clear: st.session_state.history = []

if send and prompt.strip():
    st.session_state.history.append(("You", prompt))
    try:
        resp = requests.post(API_CHAT, json={"message": prompt, "chains": sel, "days": days}, timeout=120).json()
        st.session_state.history.append(("StableRoute", resp.get("reply","(no reply)")))
    except Exception as e:
        st.session_state.history.append(("StableRoute", f"Error contacting API: {e}"))

for speaker, text in st.session_state.history:
    if speaker == "You":
        st.markdown(f"**You:** {text}")
    else:
        st.markdown(f"**StableRoute:** {text}")
