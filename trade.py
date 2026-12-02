import numpy as np, pandas as pd, streamlit as st, yfinance as yf

st.set_page_config(page_title="Stock Market Agents", layout="wide")
INDICES = {"Nifty 50": "^NSEI", "Sensex": "^BSESN", "India VIX": "^INDIAVIX"}
SECTORS = {"Bank": "^NSEBANK", "IT": "^CNXIT", "Auto": "^CNXAUTO",
           "Pharma": "^CNXPHARMA", "FMCG": "^CNXFMCG", "Metal": "^CNXMETAL"}
WATCH = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS", "ITC.NS", "SBIN.NS", "LT.NS"]
POS_WORDS = {"surge", "gain", "profit", "growth", "beat", "record", "upgrade", "rally", "strong", "dividend"}
NEG_WORDS = {"fall", "loss", "miss", "probe", "downgrade", "fraud", "weak", "decline", "penalty", "default"}

@st.cache_data(ttl=600)
def prices(sym, period="1y"):
    df = yf.download(sym, period=period, interval="1d", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()

def indicators(df):
    d, c = df.copy(), df["Close"]
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    d["RSI"] = 100 - 100 / (1 + up / dn)
    d["MACD"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d["MACDsig"] = d["MACD"].ewm(span=9, adjust=False).mean()
    d["EMA20"] = c.ewm(span=20, adjust=False).mean()
    d["EMA50"] = c.ewm(span=50, adjust=False).mean()
    tp = (d["High"] + d["Low"] + c) / 3
    d["VWAP"] = (tp * d["Volume"]).rolling(20).sum() / d["Volume"].rolling(20).sum()
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - c.shift()).abs(), (d["Low"] - c.shift()).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.rolling(14).mean()
    return d.dropna()

# ---- Agent 1: Market Research
def market_research():
    rows = []
    for n, s in {**INDICES, **SECTORS}.items():
        c = prices(s, "3mo")["Close"]
        if len(c) > 6:
            rows.append({"Name": n, "Last": round(float(c.iloc[-1]), 2),
                         "1D %": round(float(c.iloc[-1] / c.iloc[-2] - 1) * 100, 2),
                         "5D %": round(float(c.iloc[-1] / c.iloc[-6] - 1) * 100, 2)})
    above = 0
    for s in WATCH:
        d = indicators(prices(s))
        above += int(d["Close"].iloc[-1] > d["EMA50"].iloc[-1])
    return pd.DataFrame(rows), above / len(WATCH)

# ---- Agent 2: News & Sentiment
def news_sentiment(sym):
    out, score = [], 0
    for n in (yf.Ticker(sym).news or [])[:10]:
        title = n.get("title") or n.get("content", {}).get("title", "")
        words = set(title.lower().split())
        s = len(words & POS_WORDS) - len(words & NEG_WORDS)
        score += np.sign(s)
        out.append({"Headline": title, "Sentiment": int(np.sign(s))})
    return pd.DataFrame(out), (score / len(out) if out else 0.0)

# ---- Agent 3: Technical Analysis
def technical(d):
    r = d.iloc[-1]
    checks = {"RSI > 50": r.RSI > 50, "MACD above signal": r.MACD > r.MACDsig,
              "Price above EMA50": r.Close > r.EMA50, "Price above VWAP": r.Close > r.VWAP}
    return checks, sum(1 if v else -1 for v in checks.values())

# ---- Agent 4: Fundamental Analysis
def fundamental(sym):
    i = yf.Ticker(sym).info or {}
    tests = {"Revenue growth > 10%": (i.get("revenueGrowth") or 0) > 0.10,
             "Earnings growth > 10%": (i.get("earningsGrowth") or 0) > 0.10,
             "Debt/Equity < 100": (i.get("debtToEquity") or 999) < 100,
             "Free cash flow positive": (i.get("freeCashflow") or 0) > 0,
             "P/E under 30": 0 < (i.get("trailingPE") or 999) < 30}
    return i, tests, sum(tests.values())

# ---- Agent 5: Quant Strategy
def quant(tech, sent, fund):
    score = tech / 4 + sent + (fund - 2.5) / 2.5
    return score, ("BUY" if score > 0.5 else "SELL" if score < -0.5 else "HOLD")

# ---- Agent 6: Backtesting (EMA20/EMA50 trend rule, 0.1% cost per trade)
def backtest(d, cost=0.001):
    ret = d["Close"].pct_change().fillna(0)
    pos = (d["EMA20"] > d["EMA50"]).astype(int).shift(1).fillna(0)
    trades = pos.diff().abs().fillna(0)
    strat = pos * ret - trades * cost
    eq, bh = (1 + strat).cumprod(), (1 + ret).cumprod()
    sharpe = strat.mean() / strat.std() * np.sqrt(252) if strat.std() > 0 else 0
    stats = {"Strategy return %": (eq.iloc[-1] - 1) * 100, "Buy & hold %": (bh.iloc[-1] - 1) * 100,
             "Sharpe": sharpe, "Max drawdown %": (eq / eq.cummax() - 1).min() * 100, "Trades": int(trades.sum())}
    return eq, bh, stats

# ---- Agent 7: Risk Management
def risk(capital, risk_pct, price, atr, max_pos_pct=20):
    stop_dist = 2 * atr
    qty = int((capital * risk_pct / 100) // stop_dist)
    qty = min(qty, int(capital * max_pos_pct / 100 // price))
    return qty, price - stop_dist

# ---- Sidebar
st.sidebar.title("Controls")
sym = st.sidebar.text_input("Symbol (Yahoo format)", "RELIANCE.NS")
capital = st.sidebar.number_input("Capital (INR)", value=1_000_000, step=50_000)
risk_pct = st.sidebar.slider("Risk per trade %", 0.25, 3.0, 1.0, 0.25)
dd_limit = st.sidebar.slider("Max drawdown limit %", 5, 40, 15)

raw = prices(sym, "2y")
if raw.empty:
    st.error("No data for this symbol."); st.stop()
d = indicators(raw)
st.session_state.setdefault("fills", [])
st.session_state.setdefault("broker", {})

tabs = st.tabs(["1 Market", "2 News", "3 Technical", "4 Fundamental", "5 Quant", "6 Backtest", "7 Risk", "8 Execution"])

with tabs[0]:
    table, breadth = market_research()
    st.dataframe(table, use_container_width=True)
    st.metric("Watchlist above 50-day EMA", f"{breadth:.0%}")

with tabs[1]:
    news_df, sent = news_sentiment(sym)
    st.dataframe(news_df, use_container_width=True)
    st.metric("Average sentiment (-1 to 1)", f"{sent:.2f}")

with tabs[2]:
    checks, tech = technical(d)
    st.write(checks); st.metric("Technical score (-4 to 4)", tech)
    st.line_chart(d[["Close", "EMA20", "EMA50", "VWAP"]].tail(180))

with tabs[3]:
    info, tests, fund = fundamental(sym)
    st.write(tests); st.metric("Fundamental score (0 to 5)", fund)
    st.write({k: info.get(k) for k in ["trailingPE", "priceToBook", "debtToEquity", "revenueGrowth", "earningsGrowth", "freeCashflow"]})

with tabs[4]:
    qscore, signal = quant(tech, sent, fund)
    st.metric("Combined score", f"{qscore:.2f}"); st.subheader(f"Signal: {signal}")

with tabs[5]:
    eq, bh, stats = backtest(d)
    st.dataframe(pd.DataFrame([stats]).round(2))
    st.line_chart(pd.DataFrame({"Strategy": eq, "Buy & hold": bh}))

with tabs[6]:
    price, atr = float(d["Close"].iloc[-1]), float(d["ATR"].iloc[-1])
    qty, stop = risk(capital, risk_pct, price, atr)
    halted = stats["Max drawdown %"] < -dd_limit
    st.write({"Price": round(price, 2), "Position size (shares)": qty, "Stop-loss": round(stop, 2),
              "Backtest drawdown breaches limit": halted})

with tabs[7]:
    if st.button("Place paper order for current signal"):
        if signal != "BUY" or qty <= 0 or halted:
            st.error(f"Order rejected (signal={signal}, qty={qty}, halted={halted})")
        else:
            st.session_state.fills.append({"Symbol": sym, "Qty": qty, "Price": price, "Stop": round(stop, 2)})
            st.session_state.broker[sym] = st.session_state.broker.get(sym, 0) + qty
            st.success("Paper order filled")
    fills = pd.DataFrame(st.session_state.fills)
    st.dataframe(fills)
    if not fills.empty:
        mine = fills.groupby("Symbol")["Qty"].sum().to_dict()
        st.write("Reconciliation:", "OK" if mine == st.session_state.broker else "MISMATCH", mine)