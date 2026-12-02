import datetime as dt
import numpy as np, pandas as pd, streamlit as st, yfinance as yf
import plotly.graph_objects as go

st.set_page_config(page_title="Stock Practice Assistant", layout="wide")
INDICES = {"Nifty 50": "^NSEI", "Sensex": "^BSESN", "India VIX": "^INDIAVIX"}
SECTORS = {"Bank": "^NSEBANK", "IT": "^CNXIT", "Auto": "^CNXAUTO",
           "Pharma": "^CNXPHARMA", "FMCG": "^CNXFMCG", "Metal": "^CNXMETAL"}
DEFAULT_WATCH = (
    "ADANIENT.NS, ADANIPORTS.NS, APOLLOHOSP.NS, ASIANPAINT.NS, AXISBANK.NS, BAJAJ-AUTO.NS, BAJFINANCE.NS, "
    "BAJAJFINSV.NS, BHARTIARTL.NS, CIPLA.NS, COALINDIA.NS, DRREDDY.NS, EICHERMOT.NS, ETERNAL.NS, GRASIM.NS, "
    "HCLTECH.NS, HDFCBANK.NS, HDFCLIFE.NS, HINDALCO.NS, HINDUNILVR.NS, ICICIBANK.NS, INDUSINDBK.NS, INFY.NS, "
    "ITC.NS, JIOFIN.NS, JSWSTEEL.NS, KOTAKBANK.NS, LT.NS, M&M.NS, MARUTI.NS, NESTLEIND.NS, NTPC.NS, ONGC.NS, "
    "POWERGRID.NS, RELIANCE.NS, SBILIFE.NS, SBIN.NS, SHRIRAMFIN.NS, SUNPHARMA.NS, TATACONSUM.NS, TATASTEEL.NS, "
    "TCS.NS, TECHM.NS, TITAN.NS, TRENT.NS, ULTRACEMCO.NS, WIPRO.NS"
)
POS_WORDS = {"surge", "gain", "profit", "growth", "beat", "record", "upgrade", "rally", "strong", "dividend"}
NEG_WORDS = {"fall", "loss", "miss", "probe", "downgrade", "fraud", "weak", "decline", "penalty", "default"}
SHORT, LONG = "Short-term", "Long-term"
VERDICT = {"SELL": "Avoid: signs of weakness", "HOLD": "Wait: no clear uptrend",
           "WATCH": "Watch: good company, but not a good entry yet", "AVOID": "Avoid: weak financials or downtrend"}
GLOSSARY = {
    "Short-term vs long-term": "Short-term trades last days to weeks and aim for smaller, quicker gains. Long-term investing means holding good companies for months or years and ignoring daily noise.",
    "Stock / share": "A small slice of ownership in a company. If the company does well, the price usually rises over time, but it can also fall.",
    "Practice (paper) trading": "Pretend buying and selling with fake money, so you can learn without risking anything.",
    "Stop-loss (safety exit)": "A price you decide in advance to sell at if things go wrong. It stops a small loss from becoming a big one.",
    "Target": "The price where you plan to sell and take your profit. For long-term picks it is only a review point.",
    "Position size": "How many shares to buy. This tool picks a number so that hitting your stop-loss costs you about 1% of your money.",
    "200-day trend": "The average price over about 10 months. A stock that stays above it is in a long-term uptrend. Falling clearly below it is a warning sign.",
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

@st.cache_data(ttl=120)
def prices(sym, period="1y"):
    df = yf.download(sym, period=period, interval="1d", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()

@st.cache_data(ttl=86400)
def universe():
    try:
        import io, requests
        t = requests.get("https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
                         headers={"User-Agent": "Mozilla/5.0"}, timeout=15).text
        df = pd.read_csv(io.StringIO(t))
        return [s + ".NS" for s in df[df["Series"] == "EQ"]["Symbol"]]
    except Exception:
        return [s.strip() for s in DEFAULT_WATCH.split(",")]

@st.cache_data(ttl=900, show_spinner=False)
def batch_history(symbols, period):
    out = {}
    for i in range(0, len(symbols), 100):
        chunk = list(symbols[i:i + 100])
        try:
            raw = yf.download(chunk, period=period, interval="1d", auto_adjust=True,
                              group_by="ticker", threads=True, progress=False)
        except Exception:
            continue
        for s in chunk:
            try:
                df = raw[s].dropna()
                if len(df) > 80: out[s] = df
            except Exception:
                pass
    return out

@st.cache_data(ttl=30)
def live_price(sym):
    try:
        h = yf.Ticker(sym).history(period="1d", interval="1m")
        return float(h["Close"].iloc[-1])
    except Exception:
        return None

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

def size_long(capital, risk_pct, price, stop, max_pos_pct=15):
    qty = int((capital * risk_pct / 100) // (price - stop))
    return max(min(qty, int(capital * max_pos_pct / 100 // price)), 0)

# ---- Short-term analysis
def analyze(sym, period, fast, slow, capital, risk_pct, rr, extra, df=None):
    raw = df if df is not None else prices(sym, period)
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

# ---- Long-term analysis
def analyze_long(sym, capital, risk_pct, lstop, df=None):
    raw = df if df is not None else prices(sym, "5y")
    if len(raw) < 250:
        return None
    d = indicators(raw, 50, 200)
    r = d.iloc[-1]
    _, tests, fund = fundamental(sym)
    price = float(r.Close)
    trend_ok = bool(r.EMA_F > r.EMA_S and r.Close > r.EMA_S)
    not_stretched = price < float(r.EMA_S) * 1.25
    signal = "BUY" if (fund >= 4 and trend_ok and not_stretched) else ("WATCH" if fund >= 3 else "AVOID")
    stop = price * (1 - lstop / 100)
    return dict(symbol=sym, d=d, tests=tests, fund=fund, score=fund, signal=signal, price=price,
                stop=stop, target=price * 1.5, qty=size_long(capital, risk_pct, price, stop))

def why(a):
    c, r = a["checks"], []
    if c["Price above slow EMA"]: r.append("the price has been trending up")
    if c["MACD above signal"]: r.append("buying momentum is building")
    if c["Price above VWAP"]: r.append("it trades above the average price recent buyers paid")
    if c["RSI above 50"]: r.append("recent moves have mostly been upward")
    if a["fund"] >= 3: r.append(f"the company passes {int(a['fund'])} of 5 basic financial health checks")
    if a["sent"] > 0.2: r.append("recent news is mostly positive")
    return ("Why: " + ", ".join(r) + ".") if r else "Why: the overall score is positive."

def why_long(a):
    ok = ", ".join(k for k, v in a["tests"].items() if v)
    return f"Why: the price is in a long-term uptrend, and the company passes {int(a['fund'])} of 5 financial checks ({ok})."

def exit_reason(p, r, px=None):
    px = float(r.Close) if px is None else px
    if px <= p["stop"]: return "SELL: price hit your safety exit, selling limits the loss"
    if px >= p["target"]: return "SELL: price reached your profit target, time to take profit"
    if r.EMA_F < r.EMA_S: return "SELL: the uptrend has broken"
    if r.MACD < r.MACDsig and r.RSI > 70: return "SELL: price rose fast and momentum is fading"
    return "HOLD: nothing says sell yet"

def exit_reason_long(p, r, px, fund):
    if px <= p["stop"]: return "SELL: price hit your safety exit, selling limits the loss"
    if px < float(r.EMA_S) * 0.97: return "SELL: price fell clearly below its 200-day trend"
    if fund < 3: return "SELL: the company's financial health checks weakened"
    if px >= p["target"]: return "REVIEW: reached your profit idea, consider selling part"
    return "HOLD: long-term case still intact"

def now(): return dt.datetime.now().strftime("%d-%b %H:%M")

def buy(sym, qty, price, stop, target, horizon):
    p = st.session_state.positions.get(sym)
    if p:
        n = p["qty"] + qty
        st.session_state.positions[sym] = dict(qty=n, entry=(p["entry"] * p["qty"] + price * qty) / n,
                                               stop=stop, target=target, horizon=horizon)
    else:
        st.session_state.positions[sym] = dict(qty=qty, entry=price, stop=stop, target=target, horizon=horizon)
    st.session_state.trades.append({"Time": now(), "Type": horizon, "Symbol": sym, "Side": "BUY", "Qty": qty,
                                    "Price": round(price, 2), "Reason": "Buy signal", "PnL": 0.0})

def sell(sym, price, reason):
    p = st.session_state.positions.pop(sym)
    st.session_state.trades.append({"Time": now(), "Type": p.get("horizon", SHORT), "Symbol": sym, "Side": "SELL",
                                    "Qty": p["qty"], "Price": round(price, 2), "Reason": reason,
                                    "PnL": round((price - p["entry"]) * p["qty"], 2)})

def invested():
    return sum(p["qty"] * p["entry"] for p in st.session_state.positions.values())

# ---------------- Sidebar ----------------
st.sidebar.title("Settings")
mode = st.sidebar.radio("Mode", ["Beginner", "Advanced"], help="Beginner shows simple suggestions. Advanced shows all 8 agents and every control.")
adv = mode == "Advanced"
with st.sidebar.expander("Your own stock list"):
    watch_text = st.text_area("Used only when 'My own list' is chosen below (Yahoo symbols, comma separated)", DEFAULT_WATCH, height=130)
watch = [s.strip().upper() for s in watch_text.replace("\n", ",").split(",") if s.strip()]
scope = st.sidebar.radio("What to scan", ["Whole market (Nifty 500)", "My own list"])
universe_list = universe() if scope.startswith("Whole") else watch
capital = st.sidebar.number_input("Practice money (INR)", value=100000, step=10000, help="Fake money used for sizing your practice trades.")
if adv:
    sym = st.sidebar.selectbox("Focus stock", universe_list)
    period = st.sidebar.selectbox("History for focus stock", ["6mo", "1y", "2y", "5y"], index=2)
    risk_pct = st.sidebar.slider("Risk per trade %", 0.25, 3.0, 1.0, 0.25, help="How much of your money you accept losing if the stop-loss is hit.")
    rr = st.sidebar.slider("Short-term target reward : risk", 1.0, 4.0, 1.5, 0.5, help="1.5 means the profit target is 1.5 times the distance to your stop-loss.")
    lstop = st.sidebar.slider("Long-term safety exit % below price", 8, 30, 15)
    dd_limit = st.sidebar.slider("Max drawdown limit %", 5, 40, 15, help="Short-term buying is blocked if the strategy's past worst fall exceeds this.")
    fast = st.sidebar.slider("Short-term fast EMA", 5, 50, 20)
    slow = st.sidebar.slider("Short-term slow EMA", 20, 200, 50)
    show = st.sidebar.multiselect("Chart overlays", ["EMA_F", "EMA_S", "VWAP"], default=["EMA_F", "EMA_S"])
    extra = st.sidebar.checkbox("Include news and fundamentals in short-term scan (slower)", value=False)
    if fast >= slow:
        st.sidebar.error("Fast EMA must be smaller than slow EMA"); st.stop()
else:
    risk_pct, rr, lstop, dd_limit, fast, slow, extra = 1.0, 1.5, 15, 15, 20, 50, True

# ---------------- Shared screens ----------------
def run_scan(h):
    lt = h == LONG
    syms = tuple(universe_list)
    with st.spinner(f"Downloading prices for {len(syms)} stocks. The first scan can take a few minutes..."):
        data = batch_history(syms, "3y" if lt else "1y")
    cands = []
    for s, df in data.items():
        try:
            d = indicators(df, 50, 200) if lt else indicators(df, fast, slow)
            r = d.iloc[-1]
            if float(d["Volume"].tail(20).mean() * r.Close) < 2e7:
                continue
            if lt:
                if r.EMA_F > r.EMA_S and r.Close > r.EMA_S and r.Close < r.EMA_S * 1.25:
                    cands.append((float(r.Close / d["Close"].iloc[-126] - 1), s))
            else:
                tech = technical(d)[1]
                if tech >= 3 and r.EMA_F > r.EMA_S:
                    cands.append(((tech, float(r.Close / d["Close"].iloc[-21] - 1)), s))
        except Exception:
            continue
    cands.sort(reverse=True)
    top = [s for _, s in cands[:(40 if lt else 25)]]
    results, bar = [], st.progress(0.0, text="Analysing the best candidates...")
    for i, s in enumerate(top):
        try:
            a = (analyze_long(s, capital, risk_pct, lstop, df=data[s]) if lt
                 else analyze(s, "1y", fast, slow, capital, risk_pct, rr, extra, df=data[s]))
        except Exception:
            a = None
        if a: results.append(a)
        bar.progress((i + 1) / max(len(top), 1), text=f"Analysed {i + 1} of {len(top)} candidates")
    bar.empty()
    st.session_state["scan_" + h] = results
    st.session_state["time_" + h] = now()
    st.session_state["funnel_" + h] = (len(data), len(cands), len(top))

def try_buy(a, h):
    held = st.session_state.positions.get(a["symbol"])
    if held and held.get("horizon") != h:
        return False, "You already hold this stock in the other section."
    if a["qty"] <= 0:
        return False, "Too expensive for your practice money, or too risky to size."
    if h == SHORT:
        dd = backtest(indicators(prices(a["symbol"], "2y"), fast, slow), fast, slow)[2]["Max drawdown %"]
        if dd < -dd_limit:
            return False, f"Skipped: this stock's past worst fall ({dd:.0f}%) is beyond your limit."
    if invested() + a["qty"] * a["price"] > capital:
        return False, "Skipped: this would use more than your practice money."
    buy(a["symbol"], a["qty"], a["price"], a["stop"], a["target"], h)
    return True, f"Practice-bought {a['qty']} shares of {a['symbol']}. Follow it in your portfolio."

def plan_tab(h):
    lt = h == LONG
    st.subheader("Long-term investments" if lt else "Short-term trades")
    if lt:
        st.caption("For money you can leave alone for a year or more. These picks need a healthy company in a lasting uptrend that is not stretched too far above its 200-day average. The exit rules are wider so normal ups and downs do not shake you out.")
    else:
        st.caption("Trades that last days to a few weeks, based on trend and momentum. A real buyer would place the order at the next market open and skip it if the price jumped more than about 1% above the suggested price.")
    if st.button("Find long-term picks" if lt else "Find short-term picks", type="primary", key="scan_btn_" + h):
        run_scan(h)
    scan = st.session_state.get("scan_" + h, [])
    if not scan:
        st.info("Press the button to scan the market. The first scan can take a few minutes.")
        return
    st.caption(f"Last scan: {st.session_state.get('time_' + h)}")
    f = st.session_state.get("funnel_" + h)
    if f:
        st.caption(f"Screened {f[0]} stocks, {f[1]} passed the first filter, and the best {f[2]} were analysed in detail.")
    buys = sorted([a for a in scan if a["signal"] == "BUY"], key=lambda a: -a["score"])
    others = [a for a in scan if a["signal"] != "BUY"]
    if not buys:
        st.info("No stock looks good enough today. Waiting and keeping your money is a smart choice too.")
    for a in buys:
        if adv:
            break
        s = a["symbol"].replace(".NS", "")
        loss, gain = a["qty"] * (a["price"] - a["stop"]), a["qty"] * (a["target"] - a["price"])
        with st.container(border=True):
            st.markdown(f"### {s}")
            if a["qty"] <= 0:
                st.write("This stock is too expensive for your practice money at safe sizing, so it is skipped.")
                continue
            st.write(f"**Consider buying {a['qty']} shares near ₹{a['price']:,.2f}**, about ₹{a['qty'] * a['price']:,.0f} in total.")
            if lt:
                st.write(f"**Your exit plan:** there is no fixed sell date, so review it every 3 months. Sell if the price falls to ₹{a['stop']:,.2f} "
                         f"(a loss of about ₹{loss:,.0f}), if it falls clearly below its 200-day trend, or if the company's financial checks drop below 3 of 5. "
                         f"If it reaches ₹{a['target']:,.2f}, consider selling part to lock in the gain.")
                st.write(why_long(a))
            else:
                st.write(f"**Your exit plan:** sell if the price falls to ₹{a['stop']:,.2f}, which limits your loss to about ₹{loss:,.0f}. "
                         f"Sell to take profit if it rises to ₹{a['target']:,.2f}, a gain of about ₹{gain:,.0f}. Typical holding time: days to a few weeks.")
                st.write(why(a))
            lp = live_price(a["symbol"])
            if lp:
                st.caption(f"Price right now: ₹{lp:,.2f}" + (" (more than 1% above the suggested price, consider skipping)" if lp > a["price"] * 1.01 else ""))
            if st.button(f"Practice-buy {s}", key=f"buy_{h}_{a['symbol']}"):
                ok, msg = try_buy(a, h)
                (st.success if ok else st.error)(msg)
    if adv:
        if lt:
            df = pd.DataFrame([{"Symbol": a["symbol"], "Signal": a["signal"], "Health checks (of 5)": int(a["fund"]),
                                "Buy near": round(a["price"], 2), "Safety exit": round(a["stop"], 2),
                                "Review price": round(a["target"], 2), "Shares": a["qty"],
                                "Capital INR": round(a["qty"] * a["price"]),
                                "Max loss INR": round(a["qty"] * (a["price"] - a["stop"]))} for a in scan])
        else:
            df = pd.DataFrame([{"Symbol": a["symbol"], "Signal": a["signal"], "Score": round(a["score"], 2),
                                "Buy near": round(a["price"], 2), "Stop-loss": round(a["stop"], 2),
                                "Target": round(a["target"], 2), "Shares": a["qty"],
                                "Capital INR": round(a["qty"] * a["price"]),
                                "Max loss INR": round(a["qty"] * (a["price"] - a["stop"])),
                                "Sell when": f"close <= {a['stop']:.2f}, or >= {a['target']:.2f}, or EMA{fast} drops below EMA{slow}"}
                               for a in scan]).sort_values("Score", ascending=False)
        st.dataframe(df, use_container_width=True, hide_index=True)
        if buys:
            pick = st.selectbox("Paper-buy one of the BUY signals", [a["symbol"] for a in buys], key="pick_" + h)
            if st.button("Paper-buy at last close", key="pbuy_" + h):
                ok, msg = try_buy(next(x for x in buys if x["symbol"] == pick), h)
                (st.success if ok else st.error)(msg)
    elif others:
        with st.expander("Stocks to skip for now"):
            st.dataframe(pd.DataFrame([{"Stock": a["symbol"].replace(".NS", ""), "Verdict": VERDICT[a["signal"]]}
                                       for a in others]), hide_index=True, use_container_width=True)

@st.fragment(run_every=30)
def positions_tab():
    st.subheader("My practice portfolio")
    st.caption(f"Prices updated at {now()}. This section refreshes every 30 seconds. Yahoo prices can be about 15 minutes delayed.")
    pos, latest, flagged = st.session_state.positions, {}, []
    rows = {SHORT: [], LONG: []}
    for s, p in pos.items():
        h = p.get("horizon", SHORT); lt = h == LONG
        r2 = indicators(prices(s, "5y" if lt else "1y"), 50 if lt else fast, 200 if lt else slow).iloc[-1]
        px = live_price(s) or float(r2.Close)
        latest[s] = (px, float(r2.ATR))
        act = exit_reason_long(p, r2, px, fundamental(s)[2]) if lt else exit_reason(p, r2, px)
        if act.startswith("SELL"): flagged.append((s, px, act))
        rows[h].append({"Stock": s, "Shares": p["qty"], "Bought at": round(p["entry"], 2), "Now": round(px, 2),
                        "Profit/Loss INR": round((px - p["entry"]) * p["qty"]),
                        "Profit/Loss %": round((px / p["entry"] - 1) * 100, 2),
                        "Safety exit": round(p["stop"], 2), "Profit target": round(p["target"], 2), "What to do": act})
    for h, title in [(SHORT, "Short-term trades (days to weeks)"), (LONG, "Long-term investments (months to years)")]:
        st.markdown(f"#### {title}")
        if rows[h]:
            st.dataframe(pd.DataFrame(rows[h]), use_container_width=True, hide_index=True)
        else:
            st.caption("Nothing here yet. Practice-buy a pick from the matching tab.")
    if pos:
        if flagged:
            st.warning(f"{len(flagged)} position(s) say SELL. See the 'What to do' column.")
        c1, c2 = st.columns(2)
        if c1.button("Raise my safety exits to lock in gains", key="trail"):
            for s, p in pos.items():
                px, atr = latest[s]
                new = px * (1 - lstop / 100) if p.get("horizon") == LONG else px - 2 * atr
                p["stop"] = max(p["stop"], new)
            st.rerun()
        if c2.button(f"Sell all flagged ({len(flagged)})", disabled=not flagged, key="sellflag"):
            for s, px, act in flagged:
                sell(s, px, act)
            st.rerun()
        manual = st.selectbox("Or sell one yourself", list(pos), key="manual_sell")
        if st.button("Sell selected now", key="sellone"):
            sell(manual, latest[manual][0], "Manual sell")
            st.rerun()
    st.subheader("History")
    log = pd.DataFrame(st.session_state.trades)
    if log.empty:
        st.caption("Your practice trades will appear here.")
        return
    st.dataframe(log, use_container_width=True, hide_index=True)
    c1, c2 = st.columns(2)
    c1.metric("Short-term profit/loss, closed trades (INR)", f"{log[log['Type'] == SHORT]['PnL'].sum():,.0f}")
    c2.metric("Long-term profit/loss, closed trades (INR)", f"{log[log['Type'] == LONG]['PnL'].sum():,.0f}")
    if adv:
        net = log.assign(Q=np.where(log["Side"] == "BUY", log["Qty"], -log["Qty"])).groupby("Symbol")["Q"].sum()
        net = {k: int(v) for k, v in net.items() if v != 0}
        st.write("Reconciliation:", "OK" if net == {k: p["qty"] for k, p in pos.items()} else "MISMATCH", net)
    st.download_button("Download history CSV", log.to_csv(index=False), "trades.csv", key="dl")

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
        st.markdown("1. Choose **Short-term trades** (days to weeks) or **Long-term investments** (months to years).\n"
                    "2. Press the find button. The app screens the Nifty 500 and shows the best picks, with how many shares to consider, where to exit, and why.\n"
                    "3. Press **Practice-buy** to try it with fake money.\n"
                    "4. **My practice portfolio** keeps the two groups apart and tells you in plain words when to sell.")
    tabs = st.tabs(["Short-term trades", "Long-term investments", "My practice portfolio", "Learn"])
    with tabs[0]: plan_tab(SHORT)
    with tabs[1]: plan_tab(LONG)
    with tabs[2]: positions_tab()
    with tabs[3]: learn_tab()
else:
    A = analyze(sym, period, fast, slow, capital, risk_pct, rr, True)
    if A is None:
        st.error("Not enough data for this symbol."); st.stop()
    d = A["d"]
    eq, bh, stats = backtest(d, fast, slow)
    tabs = st.tabs(["Short-term plan", "Long-term plan", "1 Market", "2 News", "3 Technical", "4 Fundamental",
                    "5 Quant", "6 Backtest", "7 Risk", "8 Execution", "Learn"])
    with tabs[0]: plan_tab(SHORT)
    with tabs[1]: plan_tab(LONG)
    with tabs[2]:
        table, breadth = market_research(watch, fast, slow)
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.metric("Stocks in your own list above their slow EMA", f"{breadth:.0%}")
    with tabs[3]:
        news_df, sent = news_sentiment(sym)
        st.dataframe(news_df, use_container_width=True)
        st.metric("Average sentiment (-1 to 1)", f"{sent:.2f}")
    with tabs[4]:
        st.write(A["checks"]); st.metric("Technical score (-4 to 4)", A["tech"])
        days = st.slider("Days shown", 30, len(d), min(180, len(d)))
        v = d.tail(days)
        fig = go.Figure(go.Candlestick(x=v.index, open=v.Open, high=v.High, low=v.Low, close=v.Close, name="Price"))
        for col in show:
            fig.add_scatter(x=v.index, y=v[col], name=col)
        fig.update_layout(height=500, xaxis_rangeslider_visible=False)
        st.plotly_chart(fig, use_container_width=True)
        st.line_chart(v["RSI"])
    with tabs[5]:
        info, tests, fund = fundamental(sym)
        st.write(tests); st.metric("Fundamental score (0 to 5)", fund)
        st.write({k: info.get(k) for k in ["trailingPE", "priceToBook", "debtToEquity", "revenueGrowth", "earningsGrowth", "freeCashflow"]})
    with tabs[6]:
        st.metric("Combined score", f"{A['score']:.2f}"); st.subheader(f"Short-term signal for {sym}: {A['signal']}")
        st.caption("BUY needs a score above 0.5 and fast EMA above slow EMA. SELL is below -0.5.")
    with tabs[7]:
        st.dataframe(pd.DataFrame([stats]).round(2), hide_index=True)
        st.line_chart(pd.DataFrame({"Strategy": eq, "Buy & hold": bh}))
    with tabs[8]:
        st.write({"Buy near": round(A["price"], 2), "Stop-loss (2 x ATR)": round(A["stop"], 2),
                  "Target": round(A["target"], 2), "Shares": A["qty"],
                  "Max loss INR": round(A["qty"] * (A["price"] - A["stop"])),
                  "Position size % of capital": round(A["qty"] * A["price"] / capital * 100, 1),
                  "Backtest drawdown breaches limit": stats["Max drawdown %"] < -dd_limit})
    with tabs[9]: positions_tab()
    with tabs[10]: learn_tab()
