import datetime as dt
import numpy as np, pandas as pd, streamlit as st, yfinance as yf
import plotly.graph_objects as go

st.set_page_config(page_title="Stock Practice Assistant", layout="wide")
INDICES = {"Nifty 50": "^NSEI", "Sensex": "^BSESN", "India VIX": "^INDIAVIX"}
SECTORS = {"Bank": "^NSEBANK", "IT": "^CNXIT", "Auto": "^CNXAUTO",
           "Pharma": "^CNXPHARMA", "FMCG": "^CNXFMCG", "Metal": "^CNXMETAL"}
DEFAULT_WATCH = ("RELIANCE.NS, TCS.NS, HDFCBANK.NS, INFY.NS, ICICIBANK.NS, ITC.NS, SBIN.NS, LT.NS, "
                 "BHARTIARTL.NS, AXISBANK.NS, KOTAKBANK.NS, HINDUNILVR.NS, MARUTI.NS, SUNPHARMA.NS, WIPRO.NS")
POS_WORDS = {"surge", "gain", "profit", "growth", "beat", "record", "upgrade", "rally", "strong", "dividend"}
NEG_WORDS = {"fall", "loss", "miss", "probe", "downgrade", "fraud", "weak", "decline", "penalty", "default"}
GLOSSARY = {
    "Stock / share": "A small slice of ownership in a company. If the company does well, the price usually rises over time, but it can also fall.",
    "Practice (paper) trading": "Pretend buying and selling with fake money, so you can learn without risking anything.",
    "Stop-loss (safety exit)": "A price you decide in advance to sell at if things go wrong. It stops a small loss from becoming a big one.",
    "Target": "The price where you plan to sell and take your profit.",
    "Position size": "How many shares to buy. This tool picks a number so that hitting your stop-loss costs you about 1% of your money.",
    "Trend": "The general direction of the price over weeks or months, up or down.",
    "EMA (moving average)": "The average price over recent days, giving more weight to the latest days. Price above it suggests an uptrend.",
    "RSI": "A 0 to 100 score of how strong recent moves were. Above 70 can mean the price rose too fast. Below 30 can mean it fell too fast.",
    "MACD": "A momentum gauge. When it is above its signal line, buyers are gaining strength.",
    "VWAP": "The average price traders have paid, weighted by volume. Price above it suggests buyers are in control.",
    "ATR": "How much a stock typically moves in a day. Volatile stocks get wider stop-losses and fewer shares.",
    "Drawdown": "How far your money fell from its highest point. A 20% drawdown means you were down 20% from the peak.",
    "Backtest": "Replaying a rule on past prices to see how it would have done. Past results do not guarantee future results.",
    "P/E ratio": "Share price divided by yearly profit per share. A high P/E means investors expect big growth, or the stock is expensive.",
    "Sentiment": "Whether recent news about a company sounds mostly good or mostly bad.",
}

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

def technical(d):
    r = d.iloc[-1]
    checks = {"RSI above 50": bool(r.RSI > 50), "MACD above signal": bool(r.MACD > r.MACDsig),
              "Price above slow EMA": bool(r.Close > r.EMA_S), "Price above VWAP": bool(r.Close > r.VWAP)}
    return checks, sum(1 if v else -1 for v in checks.values())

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

def quant(tech, sent, fund):
    score = tech / 4 + sent + (fund - 2.5) / 2.5
    return score, ("BUY" if score > 0.5 else "SELL" if score < -0.5 else "HOLD")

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

def why(a):
    c, r = a["checks"], []
    if c["Price above slow EMA"]: r.append("the price has been trending up")
    if c["MACD above signal"]: r.append("buying momentum is building")
    if c["Price above VWAP"]: r.append("it trades above the average price recent buyers paid")
    if c["RSI above 50"]: r.append("recent moves have mostly been upward")
    if a["fund"] >= 3: r.append(f"the company passes {int(a['fund'])} of 5 basic financial health checks")
    if a["sent"] > 0.2: r.append("recent news is mostly positive")
    return ("Why: " + ", ".join(r) + ".") if r else "Why: the overall score is positive."

def exit_reason(p, r):
    px = float(r.Close)
    if px <= p["stop"]: return "SELL: price hit your safety exit, selling limits the loss"
    if px >= p["target"]: return "SELL: price reached your profit target, time to take profit"
    if r.EMA_F < r.EMA_S: return "SELL: the uptrend has broken"
    if r.MACD < r.MACDsig and r.RSI > 70: return "SELL: price rose fast and momentum is fading"
    return "HOLD: nothing says sell yet"

def now(): return dt.datetime.now().strftime("%d-%b %H:%M")

def buy(sym, qty, price, stop, target):
    p = st.session_state.positions.get(sym)
    if p:
        n = p["qty"] + qty
        st.session_state.positions[sym] = dict(qty=n, entry=(p["entry"] * p["qty"] + price * qty) / n, stop=stop, target=target)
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

# ---------------- Sidebar ----------------
st.sidebar.title("Settings")
mode = st.sidebar.radio("Mode", ["Beginner", "Advanced"], help="Beginner shows simple suggestions. Advanced shows all 8 agents and every control.")
adv = mode == "Advanced"
with st.sidebar.expander("Stock list"):
    watch_text = st.text_area("Stocks to scan (Yahoo symbols, comma separated)", DEFAULT_WATCH, height=130)
watch = [s.strip().upper() for s in watch_text.replace("\n", ",").split(",") if s.strip()]
capital = st.sidebar.number_input("Practice money (INR)", value=100000, step=10000, help="Fake money used for sizing your practice trades.")
if adv:
    sym = st.sidebar.selectbox("Focus stock", watch)
    period = st.sidebar.selectbox("History for focus stock", ["6mo", "1y", "2y", "5y"], index=2)
    risk_pct = st.sidebar.slider("Risk per trade %", 0.25, 3.0, 1.0, 0.25, help="How much of your money you accept losing if the stop-loss is hit.")
    rr = st.sidebar.slider("Target reward : risk", 1.0, 4.0, 1.5, 0.5, help="1.5 means the profit target is 1.5 times the distance to your stop-loss.")
    dd_limit = st.sidebar.slider("Max drawdown limit %", 5, 40, 15, help="Buying is blocked if the strategy's past worst fall exceeds this.")
    fast = st.sidebar.slider("Fast EMA", 5, 50, 20)
    slow = st.sidebar.slider("Slow EMA", 20, 200, 50)
    show = st.sidebar.multiselect("Chart overlays", ["EMA_F", "EMA_S", "VWAP"], default=["EMA_F", "EMA_S"])
    extra = st.sidebar.checkbox("Include news and fundamentals in scan (slower)", value=False)
    if fast >= slow:
        st.sidebar.error("Fast EMA must be smaller than slow EMA"); st.stop()
else:
    risk_pct, rr, dd_limit, fast, slow, extra = 1.0, 1.5, 15, 20, 50, True

# ---------------- Shared screens ----------------
def run_scan():
    results, bar = [], st.progress(0.0, text="Scanning stocks...")
    for i, s in enumerate(watch):
        try:
            a = analyze(s, "1y", fast, slow, capital, risk_pct, rr, extra)
        except Exception:
            a = None
        if a: results.append(a)
        bar.progress((i + 1) / len(watch), text=f"Scanned {i + 1} of {len(watch)}")
    bar.empty()
    st.session_state.scan = results
    st.session_state.scan_time = now()

def try_buy(a):
    dd = backtest(indicators(prices(a["symbol"], "2y"), fast, slow), fast, slow)[2]["Max drawdown %"]
    if a["qty"] <= 0:
        return False, "Too expensive for your practice money, or too risky to size."
    if dd < -dd_limit:
        return False, f"Skipped: this stock's past worst fall ({dd:.0f}%) is beyond your limit."
    if invested() + a["qty"] * a["price"] > capital:
        return False, "Skipped: this would use more than your practice money."
    buy(a["symbol"], a["qty"], a["price"], a["stop"], a["target"])
    return True, f"Practice-bought {a['qty']} shares of {a['symbol']}. Follow it in your portfolio."

def plan_tab():
    st.subheader("Today's picks" if not adv else "Today's plan")
    st.caption("Based on the latest daily prices from Yahoo, which can be delayed. A real buyer would place the order at the next market open and skip it if the price jumped more than about 1% above the suggested price.")
    if st.button("Find today's picks" if not adv else "Scan watchlist now", type="primary"):
        run_scan()
    scan = st.session_state.get("scan", [])
    if not scan:
        st.info("Press the button to scan your stock list. It can take a minute the first time.")
        return
    st.caption(f"Last scan: {st.session_state.get('scan_time')}")
    buys = sorted([a for a in scan if a["signal"] == "BUY"], key=lambda a: -a["score"])
    others = [a for a in scan if a["signal"] != "BUY"]
    if not buys:
        st.info("No stock looks good enough today. Waiting and keeping your money is a smart choice too.")
    for a in buys:
        s = a["symbol"].replace(".NS", "")
        loss, gain = a["qty"] * (a["price"] - a["stop"]), a["qty"] * (a["target"] - a["price"])
        if adv:
            continue
        with st.container(border=True):
            st.markdown(f"### {s}: {'Strong' if a['score'] > 0.9 else 'Moderate'} signal")
            if a["qty"] <= 0:
                st.write("This stock is too expensive for your practice money at safe sizing, so it is skipped.")
                continue
            st.write(f"**Consider buying {a['qty']} shares near ₹{a['price']:,.2f}**, about ₹{a['qty'] * a['price']:,.0f} in total.")
            st.write(f"**Your exit plan:** sell if the price falls to ₹{a['stop']:,.2f}, which limits your loss to about ₹{loss:,.0f}. "
                     f"Sell to take profit if it rises to ₹{a['target']:,.2f}, a gain of about ₹{gain:,.0f}.")
            st.write(why(a))
            if st.button(f"Practice-buy {s}", key="buy_" + a["symbol"]):
                ok, msg = try_buy(a)
                (st.success if ok else st.error)(msg)
    if adv:
        df = pd.DataFrame([{"Symbol": a["symbol"], "Signal": a["signal"], "Score": round(a["score"], 2),
                            "Buy near": round(a["price"], 2), "Stop-loss": round(a["stop"], 2),
                            "Target": round(a["target"], 2), "Shares": a["qty"],
                            "Capital INR": round(a["qty"] * a["price"]),
                            "Max loss INR": round(a["qty"] * (a["price"] - a["stop"])),
                            "Sell when": f"close <= {a['stop']:.2f}, or >= {a['target']:.2f}, or EMA{fast} drops below EMA{slow}"}
                           for a in scan]).sort_values("Score", ascending=False)
        st.dataframe(df, use_container_width=True, hide_index=True)
        if buys:
            pick = st.selectbox("Paper-buy one of the BUY signals", [a["symbol"] for a in buys])
            if st.button("Paper-buy at last close"):
                ok, msg = try_buy(next(x for x in buys if x["symbol"] == pick))
                (st.success if ok else st.error)(msg)
    else:
        with st.expander("Stocks to skip for now"):
            st.dataframe(pd.DataFrame([{"Stock": a["symbol"].replace(".NS", ""),
                                        "Verdict": "Avoid: signs of weakness" if a["signal"] == "SELL" else "Wait: no clear uptrend"}
                                       for a in others]), hide_index=True, use_container_width=True)

def positions_tab():
    st.subheader("My practice portfolio" if not adv else "Open positions and exit signals")
    pos, latest, rows, flagged = st.session_state.positions, {}, [], []
    for s, p in pos.items():
        r2 = indicators(prices(s, "1y"), fast, slow).iloc[-1]
        px = float(r2.Close); latest[s] = (px, float(r2.ATR))
        act = exit_reason(p, r2)
        if act.startswith("SELL"): flagged.append((s, px, act))
        rows.append({"Stock": s, "Shares": p["qty"], "Bought at": round(p["entry"], 2), "Now": round(px, 2),
                     "Profit/Loss INR": round((px - p["entry"]) * p["qty"]),
                     "Profit/Loss %": round((px / p["entry"] - 1) * 100, 2),
                     "Safety exit": round(p["stop"], 2), "Profit target": round(p["target"], 2), "What to do": act})
    if not rows:
        st.info("You have no practice positions yet. Practice-buy a pick first.")
    else:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        if flagged:
            st.warning(f"{len(flagged)} position(s) say SELL. See the 'What to do' column.")
        c1, c2 = st.columns(2)
        if c1.button("Raise my safety exits to lock in gains"):
            for s, p in pos.items():
                p["stop"] = max(p["stop"], latest[s][0] - 2 * latest[s][1])
            st.rerun()
        if c2.button(f"Sell all flagged ({len(flagged)})", disabled=not flagged):
            for s, px, act in flagged:
                sell(s, px, act)
            st.rerun()
        manual = st.selectbox("Or sell one yourself", list(pos))
        if st.button("Sell selected now"):
            sell(manual, latest[manual][0], "Manual sell")
            st.rerun()
    st.subheader("History")
    log = pd.DataFrame(st.session_state.trades)
    if log.empty:
        st.caption("Your practice trades will appear here.")
        return
    st.dataframe(log, use_container_width=True, hide_index=True)
    st.metric("Total profit/loss from closed trades (INR)", f"{log['PnL'].sum():,.0f}")
    if adv:
        net = log.assign(Q=np.where(log["Side"] == "BUY", log["Qty"], -log["Qty"])).groupby("Symbol")["Q"].sum()
        net = {k: int(v) for k, v in net.items() if v != 0}
        st.write("Reconciliation:", "OK" if net == {k: p["qty"] for k, p in pos.items()} else "MISMATCH", net)
    st.download_button("Download history CSV", log.to_csv(index=False), "trades.csv")

def learn_tab():
    st.subheader("Learn the basics")
    st.markdown("**Golden rules for beginners**")
    st.markdown("- Only ever invest money you can afford to lose, never rent or emergency savings.\n"
                "- Practice here for weeks before using real money.\n"
                "- Always decide your exit price before you buy.\n"
                "- Do not put all your money in one stock.\n"
                "- No tool can predict the market. Signals are wrong often enough that your safety exits matter.")
    for term, text in GLOSSARY.items():
        with st.expander(term):
            st.write(text)

# ---------------- Page ----------------
st.title("Stock Practice Assistant")
st.warning("Learning tool only. This app uses fake money and places no real orders. Signals come from past prices and simple rules, "
           "can be wrong, and are not investment advice. Before using real money, consider speaking to a SEBI-registered adviser.")
if not adv:
    with st.expander("How this works", expanded=not st.session_state.trades):
        st.markdown("1. Press **Find today's picks** to scan a list of large Indian companies.\n"
                    "2. Each pick shows how many shares to consider, where to exit if it falls, and where to take profit.\n"
                    "3. Press **Practice-buy** to try it with fake money, then follow it in **My practice portfolio**.\n"
                    "4. The portfolio tab tells you in plain words when to sell and why.")
    tabs = st.tabs(["Today's picks", "My practice portfolio", "Learn"])
    with tabs[0]: plan_tab()
    with tabs[1]: positions_tab()
    with tabs[2]: learn_tab()
else:
    A = analyze(sym, period, fast, slow, capital, risk_pct, rr, True)
    if A is None:
        st.error("Not enough data for this symbol."); st.stop()
    d = A["d"]
    eq, bh, stats = backtest(d, fast, slow)
    tabs = st.tabs(["Today's Plan", "1 Market", "2 News", "3 Technical", "4 Fundamental", "5 Quant",
                    "6 Backtest", "7 Risk", "8 Execution", "Learn"])
    with tabs[0]: plan_tab()
    with tabs[1]:
        table, breadth = market_research(watch, fast, slow)
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.metric("Stocks in your list above their slow EMA", f"{breadth:.0%}")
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
    with tabs[8]: positions_tab()
    with tabs[9]: learn_tab()
