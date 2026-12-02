import datetime as dt
import numpy as np, pandas as pd, streamlit as st, yfinance as yf
import plotly.graph_objects as go

st.set_page_config(page_title="Stock Market Agents", layout="wide")
INDICES = {"Nifty 50": "^NSEI", "Sensex": "^BSESN", "India VIX": "^INDIAVIX"}
SECTORS = {"Bank": "^NSEBANK", "IT": "^CNXIT", "Auto": "^CNXAUTO",
           "Pharma": "^CNXPHARMA", "FMCG": "^CNXFMCG", "Metal": "^CNXMETAL"}
DEFAULT_WATCH = ("RELIANCE.NS, TCS.NS, HDFCBANK.NS, INFY.NS, ICICIBANK.NS, ITC.NS, SBIN.NS, LT.NS, "
                 "BHARTIARTL.NS, AXISBANK.NS, KOTAKBANK.NS, HINDUNILVR.NS, MARUTI.NS, SUNPHARMA.NS, WIPRO.NS")
POS_WORDS = {"surge", "gain", "profit", "growth", "beat", "record", "upgrade", "rally", "strong", "dividend"}
NEG_WORDS = {"fall", "loss", "miss", "probe", "downgrade", "fraud", "weak", "decline", "penalty", "default"}

st.session_state.setdefault("positions", {})
st.session_state.setdefault("trades", [])

@st.cache_data(ttl=600)
def prices(sym, period="1y"):
    df = yf.download(sym, period=period, interval="1d", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()

def indicators(df, fast, slow):
    d, c = df.copy(), df["Close"]
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    d["RSI"] = 100 - 100 / (1 + up / dn)
    d["MACD"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d["MACDsig"] = d["MACD"].ewm(span=9, adjust=False).mean()
    d["EMA_F"] = c.ewm(span=fast, adjust=False).mean()
    d["EMA_S"] = c.ewm(span=slow, adjust=False).mean()
    tp = (d["High"] + d["Low"] + c) / 3
    d["VWAP"] = (tp * d["Volume"]).rolling(20).sum() / d["Volume"].rolling(20).sum()
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - c.shift()).abs(), (d["Low"] - c.shift()).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.rolling(14).mean()
    return d.dropna()

# ---- Agent 1: Market Research
def market_research(watch, fast, slow):
    rows = []
    for n, s in {**INDICES, **SECTORS}.items():
        c = prices(s, "3mo")["Close"]
        if len(c) > 6:
            rows.append({"Name": n, "Last": round(float(c.iloc[-1]), 2),
                         "1D %": round(float(c.iloc[-1] / c.iloc[-2] - 1) * 100, 2),
                         "5D %": round(float(c.iloc[-1] / c.iloc[-6] - 1) * 100, 2)})
    above = 0
    for s in watch:
        d = indicators(prices(s, "1y"), fast, slow)
        above += int(d["Close"].iloc[-1] > d["EMA_S"].iloc[-1])
    return pd.DataFrame(rows), above / max(len(watch), 1)

# ---- Agent 2: News & Sentiment
@st.cache_data(ttl=3600)
def news_sentiment(sym):
    out, score = [], 0
    try:
        items = (yf.Ticker(sym).news or [])[:10]
    except Exception:
        items = []
    for n in items:
        title = n.get("title") or n.get("content", {}).get("title", "")
        words = set(title.lower().split())
        s = len(words & POS_WORDS) - len(words & NEG_WORDS)
        score += float(np.sign(s))
        out.append({"Headline": title, "Sentiment": int(np.sign(s))})
    return pd.DataFrame(out), (score / len(out) if out else 0.0)

# ---- Agent 3: Technical Analysis
def technical(d):
    r = d.iloc[-1]
    checks = {"RSI above 50": bool(r.RSI > 50), "MACD above signal": bool(r.MACD > r.MACDsig),
              "Price above slow EMA": bool(r.Close > r.EMA_S), "Price above VWAP": bool(r.Close > r.VWAP)}
    return checks, sum(1 if v else -1 for v in checks.values())

# ---- Agent 4: Fundamental Analysis
@st.cache_data(ttl=86400)
def fundamental(sym):
    try:
        i = yf.Ticker(sym).info or {}
    except Exception:
        i = {}
    tests = {"Revenue growth above 10%": (i.get("revenueGrowth") or 0) > 0.10,
             "Earnings growth above 10%": (i.get("earningsGrowth") or 0) > 0.10,
             "Debt/Equity below 100": (i.get("debtToEquity") or 999) < 100,
             "Free cash flow positive": (i.get("freeCashflow") or 0) > 0,
             "P/E under 30": 0 < (i.get("trailingPE") or 999) < 30}
    tests = {k: bool(v) for k, v in tests.items()}
    return i, tests, sum(tests.values())

# ---- Agent 5: Quant Strategy
def quant(tech, sent, fund):
    score = tech / 4 + sent + (fund - 2.5) / 2.5
    return score, ("BUY" if score > 0.5 else "SELL" if score < -0.5 else "HOLD")

# ---- Agent 6: Backtesting
def backtest(d, fast, slow, cost=0.001):
    ret = d["Close"].pct_change().fillna(0)
    pos = (d["EMA_F"] > d["EMA_S"]).astype(int).shift(1).fillna(0)
    trades = pos.diff().abs().fillna(0)
    strat = pos * ret - trades * cost
    eq, bh = (1 + strat).cumprod(), (1 + ret).cumprod()
    sharpe = strat.mean() / strat.std() * np.sqrt(252) if strat.std() > 0 else 0
    stats = {"Strategy return %": (eq.iloc[-1] - 1) * 100, "Buy & hold %": (bh.iloc[-1] - 1) * 100,
             "Sharpe": sharpe, "Max drawdown %": (eq / eq.cummax() - 1).min() * 100, "Trades": int(trades.sum())}
    return eq, bh, stats

# ---- Agent 7: Risk Management
def size(capital, risk_pct, price, atr, max_pos_pct=20):
    qty = int((capital * risk_pct / 100) // (2 * atr))
    return max(min(qty, int(capital * max_pos_pct / 100 // price)), 0)

def analyze(sym, period, fast, slow, capital, risk_pct, rr, extra):
    raw = prices(sym, period)
    if len(raw) < 80:
        return None
    d = indicators(raw, fast, slow)
    r = d.iloc[-1]
    checks, tech = technical(d)
    sent = news_sentiment(sym)[1] if extra else 0.0
    fund = fundamental(sym)[2] if extra else 2.5
    score, signal = quant(tech, sent, fund)
    if signal == "BUY" and not r.EMA_F > r.EMA_S:
        signal = "HOLD"
    price, atr = float(r.Close), float(r.ATR)
    return dict(symbol=sym, d=d, checks=checks, tech=tech, sent=sent, fund=fund, score=score, signal=signal,
                price=price, atr=atr, stop=price - 2 * atr, target=price + rr * 2 * atr,
                qty=size(capital, risk_pct, price, atr))

# ---- Agent 8: Execution & Monitoring
def exit_reason(p, r):
    px = float(r.Close)
    if px <= p["stop"]: return "SELL: stop-loss hit"
    if px >= p["target"]: return "SELL: target reached"
    if r.EMA_F < r.EMA_S: return "SELL: trend broke (fast EMA below slow EMA)"
    if r.MACD < r.MACDsig and r.RSI > 70: return "SELL: overbought and momentum fading"
    return "HOLD"

def now(): return dt.datetime.now().strftime("%d-%b %H:%M")

def buy(sym, qty, price, stop, target):
    p = st.session_state.positions.get(sym)
    if p:
        n = p["qty"] + qty
        entry = (p["entry"] * p["qty"] + price * qty) / n
        st.session_state.positions[sym] = dict(qty=n, entry=entry, stop=stop, target=target)
    else:
        st.session_state.positions[sym] = dict(qty=qty, entry=price, stop=stop, target=target)
    st.session_state.trades.append({"Time": now(), "Symbol": sym, "Side": "BUY", "Qty": qty,
                                    "Price": round(price, 2), "Reason": "Buy signal", "PnL": 0.0})

def sell(sym, price, reason):
    p = st.session_state.positions.pop(sym)
    st.session_state.trades.append({"Time": now(), "Symbol": sym, "Side": "SELL", "Qty": p["qty"],
                                    "Price": round(price, 2), "Reason": reason,
                                    "PnL": round((price - p["entry"]) * p["qty"], 2)})

def invested():
    return sum(p["qty"] * p["entry"] for p in st.session_state.positions.values())

# ---- Sidebar
st.sidebar.title("Controls")
watch_text = st.sidebar.text_area("Watchlist (Yahoo symbols, comma separated)", DEFAULT_WATCH, height=130)
watch = [s.strip().upper() for s in watch_text.replace("\n", ",").split(",") if s.strip()]
sym = st.sidebar.selectbox("Focus stock", watch)
period = st.sidebar.selectbox("History for focus stock", ["6mo", "1y", "2y", "5y"], index=2)
capital = st.sidebar.number_input("Capital (INR)", value=1_000_000, step=50_000)
risk_pct = st.sidebar.slider("Risk per trade %", 0.25, 3.0, 1.0, 0.25)
rr = st.sidebar.slider("Target reward : risk", 1.0, 4.0, 1.5, 0.5)
dd_limit = st.sidebar.slider("Max drawdown limit %", 5, 40, 15)
fast = st.sidebar.slider("Fast EMA", 5, 50, 20)
slow = st.sidebar.slider("Slow EMA", 20, 200, 50)
show = st.sidebar.multiselect("Chart overlays", ["EMA_F", "EMA_S", "VWAP"], default=["EMA_F", "EMA_S"])
extra = st.sidebar.checkbox("Include news and fundamentals in scan (slower)", value=False)
if fast >= slow:
    st.sidebar.error("Fast EMA must be smaller than slow EMA"); st.stop()

A = analyze(sym, period, fast, slow, capital, risk_pct, rr, True)
if A is None:
    st.error("Not enough data for this symbol."); st.stop()
d = A["d"]
eq, bh, stats = backtest(d, fast, slow)

tabs = st.tabs(["Today's Plan", "1 Market", "2 News", "3 Technical", "4 Fundamental", "5 Quant", "6 Backtest", "7 Risk", "8 Execution"])

with tabs[0]:
    st.subheader("Today's plan")
    st.caption("Signals use the latest daily close. Buy at the next market open, and never chase a gap above the entry by more than about 1%. Prices from Yahoo can be delayed.")
    if st.button("Scan watchlist now", type="primary"):
        results, bar = [], st.progress(0.0)
        for i, s in enumerate(watch):
            try:
                a = analyze(s, "1y", fast, slow, capital, risk_pct, rr, extra)
            except Exception:
                a = None
            if a: results.append(a)
            bar.progress((i + 1) / len(watch))
        st.session_state.scan = results
    scan = st.session_state.get("scan", [])
    if not scan:
        st.info("Click 'Scan watchlist now' to find today's targets.")
    else:
        df = pd.DataFrame([{"Symbol": a["symbol"], "Signal": a["signal"], "Score": round(a["score"], 2),
                            "Buy near": round(a["price"], 2), "Stop-loss": round(a["stop"], 2),
                            "Target": round(a["target"], 2), "Shares": a["qty"],
                            "Capital INR": round(a["qty"] * a["price"]),
                            "Max loss INR": round(a["qty"] * (a["price"] - a["stop"])),
                            "Sell when": f"close <= {a['stop']:.2f}, or >= {a['target']:.2f}, or EMA{fast} drops below EMA{slow}"}
                           for a in scan]).sort_values("Score", ascending=False)
        buys = df[df["Signal"] == "BUY"]
        st.markdown("### Stocks to buy today")
        if buys.empty:
            st.info("No stock meets the buy rules today. Staying in cash is a valid decision.")
        else:
            st.dataframe(buys, use_container_width=True, hide_index=True)
            pick = st.selectbox("Paper-buy one of these", list(buys["Symbol"]))
            if st.button("Paper-buy at last close"):
                a = next(x for x in scan if x["symbol"] == pick)
                dd = backtest(indicators(prices(pick, "2y"), fast, slow), fast, slow)[2]["Max drawdown %"]
                if a["qty"] <= 0:
                    st.error("Risk agent sized this at 0 shares.")
                elif dd < -dd_limit:
                    st.error(f"Rejected: backtest drawdown {dd:.1f}% is worse than your limit.")
                elif invested() + a["qty"] * a["price"] > capital:
                    st.error("Rejected: this would exceed your total capital.")
                else:
                    buy(pick, a["qty"], a["price"], a["stop"], a["target"])
                    st.success(f"Bought {a['qty']} {pick}. Track it in the Execution tab.")
        st.markdown("### Full scan")
        st.dataframe(df, use_container_width=True, hide_index=True)

with tabs[1]:
    table, breadth = market_research(watch, fast, slow)
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.metric("Watchlist above slow EMA", f"{breadth:.0%}")

with tabs[2]:
    news_df, sent = news_sentiment(sym)
    st.dataframe(news_df, use_container_width=True)
    st.metric("Average sentiment (-1 to 1)", f"{sent:.2f}")

with tabs[3]:
    st.write(A["checks"]); st.metric("Technical score (-4 to 4)", A["tech"])
    days = st.slider("Days shown", 30, len(d), min(180, len(d)))
    v = d.tail(days)
    fig = go.Figure(go.Candlestick(x=v.index, open=v.Open, high=v.High, low=v.Low, close=v.Close, name="Price"))
    for col in show:
        fig.add_scatter(x=v.index, y=v[col], name=col)
    fig.update_layout(height=500, xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)
    st.line_chart(v["RSI"])

with tabs[4]:
    info, tests, fund = fundamental(sym)
    st.write(tests); st.metric("Fundamental score (0 to 5)", fund)
    st.write({k: info.get(k) for k in ["trailingPE", "priceToBook", "debtToEquity", "revenueGrowth", "earningsGrowth", "freeCashflow"]})

with tabs[5]:
    st.metric("Combined score", f"{A['score']:.2f}"); st.subheader(f"Signal for {sym}: {A['signal']}")
    st.caption("BUY needs a score above 0.5 and fast EMA above slow EMA. SELL is below -0.5.")

with tabs[6]:
    st.dataframe(pd.DataFrame([stats]).round(2), hide_index=True)
    st.line_chart(pd.DataFrame({"Strategy": eq, "Buy & hold": bh}))

with tabs[7]:
    st.write({"Buy near": round(A["price"], 2), "Stop-loss (2 x ATR)": round(A["stop"], 2),
              "Target": round(A["target"], 2), "Shares": A["qty"],
              "Max loss INR": round(A["qty"] * (A["price"] - A["stop"])),
              "Position size % of capital": round(A["qty"] * A["price"] / capital * 100, 1),
              "Backtest drawdown breaches limit": stats["Max drawdown %"] < -dd_limit})

with tabs[8]:
    st.subheader("Open positions and exit signals")
    pos, latest, rows, flagged = st.session_state.positions, {}, [], []
    for s, p in pos.items():
        r2 = indicators(prices(s, "1y"), fast, slow).iloc[-1]
        px = float(r2.Close); latest[s] = (px, float(r2.ATR))
        act = exit_reason(p, r2)
        if act.startswith("SELL"): flagged.append((s, px, act))
        rows.append({"Symbol": s, "Shares": p["qty"], "Entry": round(p["entry"], 2), "Now": round(px, 2),
                     "P&L INR": round((px - p["entry"]) * p["qty"]),
                     "P&L %": round((px / p["entry"] - 1) * 100, 2),
                     "Stop": round(p["stop"], 2), "Target": round(p["target"], 2), "Action": act})
    if not rows:
        st.info("No open positions. Buy from the Today's Plan tab.")
    else:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        c1, c2 = st.columns(2)
        if c1.button("Trail stops up (2 x ATR below price)"):
            for s, p in pos.items():
                p["stop"] = max(p["stop"], latest[s][0] - 2 * latest[s][1])
            st.rerun()
        if c2.button(f"Sell all flagged ({len(flagged)})", disabled=not flagged):
            for s, px, act in flagged:
                sell(s, px, act)
            st.rerun()
        manual = st.selectbox("Or sell one manually", list(pos))
        if st.button("Sell selected now"):
            sell(manual, latest[manual][0], "Manual sell")
            st.rerun()
    st.subheader("Trade log")
    log = pd.DataFrame(st.session_state.trades)
    if not log.empty:
        st.dataframe(log, use_container_width=True, hide_index=True)
        st.metric("Realised P&L (INR)", f"{log['PnL'].sum():,.0f}")
        net = log.assign(Q=np.where(log["Side"] == "BUY", log["Qty"], -log["Qty"])).groupby("Symbol")["Q"].sum()
        net = {k: int(v) for k, v in net.items() if v != 0}
        held = {k: p["qty"] for k, p in pos.items()}
        st.write("Reconciliation:", "OK" if net == held else "MISMATCH", net)
        st.download_button("Download trade log CSV", log.to_csv(index=False), "trades.csv")
