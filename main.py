
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime

st.set_page_config(page_title="US Indices Macro Bias Engine", layout="wide")

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background-color:#080b10; color:#e5e7eb; }
.block { background:#111827; border:1px solid #1f2937; padding:16px; border-radius:14px; margin-bottom:12px; }
.big { font-size:30px; font-weight:900; }
.sub { color:#9ca3af; font-size:13px; }
.bull { color:#22c55e; font-size:32px; font-weight:900; }
.bear { color:#ef4444; font-size:32px; font-weight:900; }
.neutral { color:#eab308; font-size:32px; font-weight:900; }
</style>
""", unsafe_allow_html=True)

SYMBOLS = {
    "NQ": "NQ=F",
    "ES": "ES=F",
    "YM": "YM=F",
    "RTY": "RTY=F",
    "VIX": "^VIX",
    "DXY": "DX-Y.NYB",
    "10Y Yield": "^TNX",
    "2Y Yield": "^IRX",
    "QQQ": "QQQ",
    "SPY": "SPY",
    "DIA": "DIA",
    "IWM": "IWM",
    "XLK": "XLK",
    "XLF": "XLF",
    "XLE": "XLE",
    "XLY": "XLY",
    "XLP": "XLP",
    "TLT": "TLT",
    "HYG": "HYG",
    "LQD": "LQD",
}

@st.cache_data(ttl=900)
def get_data():
    data = {}
    for name, ticker in SYMBOLS.items():
        try:
            df = yf.download(ticker, period="60d", interval="1d", progress=False, auto_adjust=False)
            if not df.empty:
                data[name] = df.dropna()
        except Exception:
            pass
    return data

def get_close(df):
    if df is None or df.empty:
        return pd.Series(dtype=float)
    c = df["Close"]
    if isinstance(c, pd.DataFrame):
        c = c.iloc[:, 0]
    return c.dropna()

def last(df):
    c = get_close(df)
    return float(c.iloc[-1]) if len(c) else 0.0

def pct(df, days=1):
    c = get_close(df)
    if len(c) <= days:
        return 0.0
    return float((c.iloc[-1] - c.iloc[-1-days]) / c.iloc[-1-days] * 100)

def trend(df, short=5, long=20):
    c = get_close(df)
    if len(c) < long:
        return 0
    s = c.rolling(short).mean().iloc[-1]
    l = c.rolling(long).mean().iloc[-1]
    return 1 if s > l else -1 if s < l else 0

def clamp(x):
    return int(max(min(round(x), 100), -100))

def label(score):
    if score >= 25:
        return "Bullish"
    if score <= -25:
        return "Bearish"
    return "Neutral"

def label_class(x):
    return "bull" if x == "Bullish" else "bear" if x == "Bearish" else "neutral"

def confidence(score):
    a = abs(score)
    if a >= 65:
        return "High"
    if a >= 35:
        return "Medium"
    return "Low"

def market_mode(score):
    if score >= 30:
        return "Risk-On"
    if score <= -30:
        return "Risk-Off"
    return "Balanced"

def macro_score(data, event_risk, fed_tone):
    score = 0
    drivers = []

    dxy = pct(data.get("DXY"), 1)
    vix = pct(data.get("VIX"), 1)
    vix_level = last(data.get("VIX"))
    y10 = pct(data.get("10Y Yield"), 1)
    y2 = pct(data.get("2Y Yield"), 1)
    hyg = pct(data.get("HYG"), 1)
    tlt = pct(data.get("TLT"), 1)

    if dxy < -0.15:
        score += 18; drivers.append("DXY down")
    elif dxy > 0.15:
        score -= 18; drivers.append("DXY up")

    if vix < -2:
        score += 20; drivers.append("VIX falling")
    elif vix > 2:
        score -= 20; drivers.append("VIX rising")

    if vix_level and vix_level < 16:
        score += 8; drivers.append("low VIX regime")
    elif vix_level > 22:
        score -= 10; drivers.append("high VIX regime")

    if y10 < -1:
        score += 14; drivers.append("10Y yield falling")
    elif y10 > 1:
        score -= 14; drivers.append("10Y yield rising")

    if y2 < -1:
        score += 8; drivers.append("2Y yield falling")
    elif y2 > 1:
        score -= 8; drivers.append("2Y yield rising")

    if hyg > 0.25:
        score += 8; drivers.append("credit strong")
    elif hyg < -0.25:
        score -= 8; drivers.append("credit weak")

    if tlt > 0.40:
        score += 6; drivers.append("bonds bid")
    elif tlt < -0.40:
        score -= 6; drivers.append("bonds weak")

    avg_indices = np.mean([pct(data.get("NQ"),1), pct(data.get("ES"),1), pct(data.get("YM"),1), pct(data.get("RTY"),1)])
    if avg_indices > 0.35:
        score += 14; drivers.append("broad index strength")
    elif avg_indices < -0.35:
        score -= 14; drivers.append("broad index weakness")

    xlk = pct(data.get("XLK"), 1)
    xly = pct(data.get("XLY"), 1)
    xlp = pct(data.get("XLP"), 1)

    if xlk > 0.40:
        score += 8; drivers.append("tech strong")
    elif xlk < -0.40:
        score -= 8; drivers.append("tech weak")

    if xly > xlp:
        score += 5; drivers.append("cyclicals leading defensives")
    elif xly < xlp:
        score -= 5; drivers.append("defensives leading cyclicals")

    if event_risk == "High":
        score -= 10; drivers.append("high news risk")
    elif event_risk == "Medium":
        score -= 4; drivers.append("medium news risk")

    if fed_tone == "Dovish":
        score += 10; drivers.append("dovish Fed tone")
    elif fed_tone == "Hawkish":
        score -= 10; drivers.append("hawkish Fed tone")

    return clamp(score), drivers

def index_score(index, data, base):
    score = base
    chg = pct(data.get(index), 1)
    tr = trend(data.get(index))

    if chg > 0.30:
        score += 10
    elif chg < -0.30:
        score -= 10

    if tr == 1:
        score += 8
    elif tr == -1:
        score -= 8

    if index == "NQ":
        if pct(data.get("XLK"), 1) > 0.40: score += 8
        if pct(data.get("XLK"), 1) < -0.40: score -= 8
        if pct(data.get("10Y Yield"), 1) < -1: score += 5
        if pct(data.get("10Y Yield"), 1) > 1: score -= 5

    if index == "YM":
        if pct(data.get("XLF"), 1) > 0.35: score += 5
        if pct(data.get("XLE"), 1) > 0.35: score += 4
        if pct(data.get("XLF"), 1) < -0.35: score -= 5
        if pct(data.get("XLE"), 1) < -0.35: score -= 4

    return clamp(score)

data = get_data()

st.sidebar.title("Daily Controls")
event_risk = st.sidebar.selectbox("News Risk Today", ["Low", "Medium", "High"])
fed_tone = st.sidebar.selectbox("Fed Tone / Narrative", ["Neutral", "Dovish", "Hawkish"])
manual_note = st.sidebar.text_area("Manual Note")

score, drivers = macro_score(data, event_risk, fed_tone)
macro_label = label(score)

st.markdown("<div class='big'>US Indices Macro Bias Engine</div>", unsafe_allow_html=True)
st.markdown(f"<div class='sub'>Daily bias for NQ / ES / YM • Updated {datetime.now().strftime('%d %b %Y %H:%M')}</div>", unsafe_allow_html=True)
st.divider()

a, b, c, d = st.columns(4)
with a:
    st.markdown("<div class='block'>Macro Bias", unsafe_allow_html=True)
    st.markdown(f"<div class='{label_class(macro_label)}'>{macro_label}</div>", unsafe_allow_html=True)
    st.write(f"Score: {score}/100")
    st.markdown("</div>", unsafe_allow_html=True)
with b:
    st.markdown("<div class='block'>Market Mode", unsafe_allow_html=True)
    st.markdown(f"## {market_mode(score)}")
    st.markdown("</div>", unsafe_allow_html=True)
with c:
    st.markdown("<div class='block'>Confidence", unsafe_allow_html=True)
    st.markdown(f"## {confidence(score)}")
    st.markdown("</div>", unsafe_allow_html=True)
with d:
    st.markdown("<div class='block'>Main Drivers", unsafe_allow_html=True)
    st.write(", ".join(drivers[:3]) if drivers else "Mixed")
    st.markdown("</div>", unsafe_allow_html=True)

st.subheader("Final Index Bias")
cols = st.columns(3)
for col, idx in zip(cols, ["NQ", "ES", "YM"]):
    s = index_score(idx, data, score)
    l = label(s)
    with col:
        st.markdown("<div class='block'>", unsafe_allow_html=True)
        st.markdown(f"### {idx}")
        st.markdown(f"<div class='{label_class(l)}'>{l}</div>", unsafe_allow_html=True)
        st.write(f"Score: {s}/100")
        st.write(f"Confidence: {confidence(s)}")
        st.write(f"1D Change: {round(pct(data.get(idx),1), 2)}%")
        st.write(f"5D Change: {round(pct(data.get(idx),5), 2)}%")
        st.markdown("</div>", unsafe_allow_html=True)

st.subheader("Relative Strength")
rows = []
for idx in ["NQ", "ES", "YM", "RTY"]:
    rows.append({
        "Index": idx,
        "1D %": round(pct(data.get(idx), 1), 2),
        "5D %": round(pct(data.get(idx), 5), 2),
        "20D %": round(pct(data.get(idx), 20), 2),
        "Trend": "Up" if trend(data.get(idx)) == 1 else "Down" if trend(data.get(idx)) == -1 else "Flat"
    })
st.dataframe(pd.DataFrame(rows).sort_values("1D %", ascending=False), use_container_width=True, hide_index=True)

st.subheader("Macro Inputs")
macro_rows = []
for name in ["DXY","10Y Yield","2Y Yield","VIX","TLT","HYG","LQD","XLK","XLF","XLE","XLY","XLP"]:
    macro_rows.append({
        "Input": name,
        "Last": round(last(data.get(name)), 2),
        "1D %": round(pct(data.get(name), 1), 2),
        "5D %": round(pct(data.get(name), 5), 2),
        "Trend": "Up" if trend(data.get(name)) == 1 else "Down" if trend(data.get(name)) == -1 else "Flat"
    })
st.dataframe(pd.DataFrame(macro_rows), use_container_width=True, hide_index=True)

st.subheader("Trading Decision")
scores = {idx: index_score(idx, data, score) for idx in ["NQ","ES","YM"]}
best = max(scores, key=lambda k: abs(scores[k]))
best_l = label(scores[best])

if best_l == "Bullish":
    decision = f"{best} has the cleanest bullish macro alignment. Use only with bullish technical confirmation."
elif best_l == "Bearish":
    decision = f"{best} has the cleanest bearish macro alignment. Use only with bearish technical confirmation."
else:
    decision = "Macro is balanced. Let your technical model decide."

st.markdown(f"<div class='block'><b>{decision}</b></div>", unsafe_allow_html=True)

st.subheader("Active Drivers")
for x in drivers:
    st.write("•", x)

if manual_note:
    st.subheader("Manual Note")
    st.markdown(f"<div class='block'>{manual_note}</div>", unsafe_allow_html=True)
