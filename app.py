import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import ccxt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="Binance Pro Scanner v2", page_icon="📈", layout="wide")

TIMEFRAMES = ["5m", "15m", "30m", "1h", "4h"]
KIND_LABEL = {
    "trend": "Trend Pullback",
    "bounce": "Low Bounce",
    "pump_short": "Pump Reversal",
    "dump_long": "Dump Bounce",
}


# ----------------------------------------------------------------------------
# Exchange / data
# ----------------------------------------------------------------------------
@st.cache_resource
def get_exchange():
    ex = ccxt.binanceusdm({"enableRateLimit": True, "timeout": 15000})
    ex.load_markets()
    return ex


@st.cache_data(ttl=300, show_spinner=False)
def get_top_symbols(limit):
    """Top USDT perpetual futures, sorted by 24h quote volume."""
    ex = get_exchange()
    tickers = ex.fetch_tickers()
    rows = []
    for s, t in tickers.items():
        m = ex.markets.get(s)
        if not m or not m.get("swap") or not m.get("linear"):
            continue
        if m.get("quote") != "USDT" or m.get("expiry") or not m.get("active", True):
            continue
        rows.append((s, t.get("quoteVolume") or 0))
    rows.sort(key=lambda x: -x[1])
    return [s for s, _ in rows[:limit]]


def fetch_df(ex, symbol, tf, limit=499):
    for attempt in range(3):
        try:
            o = ex.fetch_ohlcv(symbol, timeframe=tf, limit=limit)
            return pd.DataFrame(o, columns=["time", "open", "high", "low", "close", "volume"])
        except (ccxt.RateLimitExceeded, ccxt.DDoSProtection):
            time.sleep(1.5 * (attempt + 1))
        except ccxt.NetworkError:
            time.sleep(1)
        except Exception:
            return None
    return None


# ----------------------------------------------------------------------------
# Indicators
# ----------------------------------------------------------------------------
def add_indicators(df):
    c, h, l, o, v = df["close"], df["high"], df["low"], df["open"], df["volume"]

    df["ema20"] = c.ewm(span=20, adjust=False).mean()
    df["ema50"] = c.ewm(span=50, adjust=False).mean()
    df["ema200"] = c.ewm(span=200, adjust=False).mean()

    # RSI (Wilder, same as TradingView)
    delta = c.diff()
    up = delta.clip(lower=0)
    dn = -delta.clip(upper=0)
    avg_up = up.ewm(alpha=1 / 14, adjust=False).mean()
    avg_dn = dn.ewm(alpha=1 / 14, adjust=False).mean()
    rs = avg_up / avg_dn.replace(0, np.nan)
    df["rsi"] = (100 - 100 / (1 + rs)).fillna(50)

    # ATR (Wilder)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    # MACD histogram
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    df["macd_hist"] = macd - macd.ewm(span=9, adjust=False).mean()

    # Bollinger bands
    sma = c.rolling(20).mean()
    sd = c.rolling(20).std()
    df["bb_up"] = sma + 2 * sd
    df["bb_lo"] = sma - 2 * sd

    # Volume spike
    df["vol_ratio"] = v / v.rolling(20).mean().shift(1)

    # Candle wicks
    rng = (h - l).replace(0, np.nan)
    df["uw"] = ((h - np.maximum(o, c)) / rng).fillna(0)
    df["lw"] = ((np.minimum(o, c) - l) / rng).fillna(0)

    # Range position (50 candles)
    low50 = l.rolling(50).min()
    high50 = h.rolling(50).max()
    df["dist_low"] = (c / low50 - 1) * 100
    df["dist_high"] = (high50 / c - 1) * 100
    return df


def generate_signals(df, p):
    c, o = df["close"], df["open"]
    df["ret"] = (c / c.shift(p["pump_bars"]) - 1) * 100
    bull_c, bear_c = c > o, c < o

    pump = (df["ret"] >= p["pump_pct"]) & (df["vol_ratio"] >= p["vol_spike"]) & (
        (df["rsi"] > 75) | (c > df["bb_up"])
    )
    if p["pump_confirm"]:
        pump = pump & ((df["uw"] >= 0.3) | bear_c)

    dump = (df["ret"] <= -p["pump_pct"]) & (df["vol_ratio"] >= p["vol_spike"]) & (
        (df["rsi"] < 25) | (c < df["bb_lo"])
    )
    if p["pump_confirm"]:
        dump = dump & ((df["lw"] >= 0.3) | bull_c)

    bounce = (df["dist_low"] <= 1.5) & (df["rsi"] < 32) & bull_c
    t_long = (c > df["ema200"]) & (df["rsi"] < p["rsi_long"])
    t_short = (c < df["ema200"]) & (df["rsi"] > p["rsi_short"])

    conds = [x.to_numpy() for x in (pump, dump, bounce, t_long, t_short)]
    side = np.select(conds, [-1, 1, 1, 1, -1], default=0)
    kind = np.select(conds, ["pump_short", "dump_long", "bounce", "trend", "trend"], default="")
    return side, kind


def confluence_score(row, prev, side, kind):
    s = 30.0
    close, ema50, ema200 = row["close"], row["ema50"], row["ema200"]
    if kind == "trend":
        if side == 1:
            s += 7.5 * (close > ema200) + 7.5 * (ema50 > ema200)
        else:
            s += 7.5 * (close < ema200) + 7.5 * (ema50 < ema200)
    else:  # counter-trend: reward stretched price
        stretched = (side == -1 and close >= row["bb_up"]) or (side == 1 and close <= row["bb_lo"])
        s += 15 if stretched else 5
    rsi = row["rsi"]
    s += min(15, max(0, 40 - rsi)) if side == 1 else min(15, max(0, rsi - 60))
    s += min(15, max(0, (np.nan_to_num(row["vol_ratio"]) - 1) * 7.5))
    if side == 1 and row["macd_hist"] > prev["macd_hist"]:
        s += 10
    if side == -1 and row["macd_hist"] < prev["macd_hist"]:
        s += 10
    if (side == 1 and close > row["open"]) or (side == -1 and close < row["open"]):
        s += 10
    return min(100.0, s)


def backtest(df, side, kind, p, start, end_pos):
    """Historical hit-rate of the same rule: TP1 before SL within `horizon` candles."""
    h, l, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    atr = df["atr"].to_numpy()
    n, H = len(df), p["horizon"]
    out = []
    for j in np.flatnonzero(side[:end_pos] != 0):
        if j < start or np.isnan(atr[j]):
            continue
        d = p["sl_mult"] * atr[j]
        long = side[j] == 1
        sl = c[j] - d if long else c[j] + d
        tp = c[j] + p["rr1"] * d if long else c[j] - p["rr1"] * d
        res = None
        for k in range(j + 1, min(j + H, n - 1) + 1):
            if long:
                if l[k] <= sl:
                    res = 0
                    break
                if h[k] >= tp:
                    res = 1
                    break
            else:
                if h[k] >= sl:
                    res = 0
                    break
                if l[k] <= tp:
                    res = 1
                    break
        if res is None:
            if j + H > n - 1:
                continue  # outcome not known yet
            res = 0
        out.append((kind[j], int(side[j]), res))
    return out


def fmt_price(ex, symbol, x):
    try:
        return float(ex.price_to_precision(symbol, x))
    except Exception:
        return float(f"{x:.8g}")


# ----------------------------------------------------------------------------
# Scan one symbol / timeframe
# ----------------------------------------------------------------------------
def scan_symbol(ex, symbol, tf, p):
    df = fetch_df(ex, symbol, tf)
    if df is None or len(df) < 210:
        return None
    df = add_indicators(df)
    side, kind = generate_signals(df, p)
    n = len(df)
    pos = n - 1 if p["live"] else n - 2
    coin = symbol.replace(":USDT", "")

    # ---- radar row (always live candle) ----
    last = df.iloc[-1]
    bull = int(
        (last["close"] > last["ema20"])
        + (last["ema20"] > last["ema50"])
        + (last["ema50"] > last["ema200"])
        + (last["close"] > last["ema200"])
        + (last["macd_hist"] > 0)
        + (last["rsi"] > 50)
    )
    flags = []
    if last["ret"] >= p["pump_pct"]:
        flags.append("🚀 PUMP")
    if last["ret"] <= -p["pump_pct"]:
        flags.append("💥 DUMP")
    if last["dist_low"] <= 2:
        flags.append("📉 Low par")
    if last["dist_high"] <= 2:
        flags.append("📈 High par")
    if np.nan_to_num(last["vol_ratio"]) >= p["vol_spike"]:
        flags.append("🔊 Volume spike")
    radar = {
        "Coin": coin,
        "TF": tf,
        "Price": float(last["close"]),
        f"Change % ({p['pump_bars']} candles)": round(float(last["ret"]), 2),
        "Vol x": round(float(np.nan_to_num(last["vol_ratio"])), 1),
        "RSI": round(float(last["rsi"]), 1),
        "Low se %": round(float(last["dist_low"]), 2),
        "High se %": round(float(last["dist_high"]), 2),
        "Flags": " ".join(flags),
        "Bias": "🟢 Bullish" if bull >= 5 else ("🔴 Bearish" if bull <= 1 else "⚪ Neutral"),
        "Bull %": round(bull / 6 * 100),
        "_above200": bool(last["close"] > last["ema200"]),
    }

    # ---- history stats (backtest) ----
    outcomes = backtest(df, side, kind, p, start=150, end_pos=pos)
    coin_stats = {}
    for k, s, w in outcomes:
        st_ = coin_stats.setdefault((k, s), [0, 0])
        st_[0] += w
        st_[1] += 1

    # ---- current signal ----
    sig = None
    if side[pos] != 0 and not np.isnan(df["atr"].iloc[pos]):
        row, prev = df.iloc[pos], df.iloc[pos - 1]
        sd, kd = int(side[pos]), str(kind[pos])
        price, atr = float(row["close"]), float(row["atr"])
        d = p["sl_mult"] * atr
        sgn = 1 if sd == 1 else -1
        cw, cn = coin_stats.get((kd, sd), [0, 0])
        why = [f"RSI {row['rsi']:.0f}", f"Vol {np.nan_to_num(row['vol_ratio']):.1f}x"]
        if kd in ("pump_short", "dump_long"):
            why.append(f"{row['ret']:+.1f}% / {p['pump_bars']} candles")
        sig = {
            "Coin": coin,
            "TF": tf,
            "Signal": "🟢 LONG" if sd == 1 else "🔴 SHORT",
            "Type": KIND_LABEL[kd],
            "Entry": fmt_price(ex, symbol, price),
            "Stop Loss": fmt_price(ex, symbol, price - sgn * d),
            "TP 1": fmt_price(ex, symbol, price + sgn * p["rr1"] * d),
            "TP 2": fmt_price(ex, symbol, price + sgn * p["rr2"] * d),
            "Score": round(confluence_score(row, prev, sd, kd)),
            "RSI": round(float(row["rsi"]), 1),
            "Vol x": round(float(np.nan_to_num(row["vol_ratio"])), 1),
            "Bias": radar["Bias"],
            "Why": ", ".join(why),
            "_kind": kd,
            "_side": sd,
            "_cw": cw,
            "_cn": cn,
        }
    return {"signal": sig, "radar": radar, "outcomes": [(tf,) + o for o in outcomes]}


def win_probability(sig, pool, p):
    base = 1 / (1 + p["rr1"])  # break-even hit rate for this reward:risk
    pw, pn = pool.get((sig["TF"], sig["_kind"], sig["_side"]), (0, 0))
    pooled = (pw + base * 10) / (pn + 10)
    est = (sig["_cw"] + pooled * 10) / (sig["_cn"] + 10)
    est = est * 100 + (sig["Score"] - 50) / 50 * 8
    return float(min(90, max(10, est))), pn


# ----------------------------------------------------------------------------
# Chart
# ----------------------------------------------------------------------------
@st.cache_data(ttl=20, show_spinner=False)
def get_chart_df(symbol, tf):
    df = fetch_df(get_exchange(), symbol, tf, 300)
    return None if df is None else add_indicators(df)


def draw_chart(symbol, tf, sig):
    df = get_chart_df(symbol, tf)
    if df is None:
        st.error("Chart data load nahi hua.")
        return
    d = df.tail(150).copy()
    x = pd.to_datetime(d["time"], unit="ms", utc=True).dt.tz_convert("Asia/Karachi").dt.tz_localize(None)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03)
    fig.add_trace(
        go.Candlestick(x=x, open=d["open"], high=d["high"], low=d["low"], close=d["close"], name="Price"),
        row=1, col=1,
    )
    for col, color in (("ema20", "#f1c40f"), ("ema50", "#3498db"), ("ema200", "#e67e22")):
        fig.add_trace(go.Scatter(x=x, y=d[col], name=col.upper(), line=dict(width=1.2, color=color)), row=1, col=1)
    for col in ("bb_up", "bb_lo"):
        fig.add_trace(
            go.Scatter(x=x, y=d[col], name=col, line=dict(width=0.8, dash="dot", color="#95a5a6"), showlegend=False),
            row=1, col=1,
        )
    if sig is not None:
        for label, key, color in (
            ("Entry", "Entry", "#ecf0f1"), ("SL", "Stop Loss", "#e74c3c"),
            ("TP1", "TP 1", "#2ecc71"), ("TP2", "TP 2", "#27ae60"),
        ):
            fig.add_hline(y=sig[key], line_dash="dash", line_color=color, annotation_text=label,
                          annotation_position="right", row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=d["rsi"], name="RSI", line=dict(color="#9b59b6")), row=2, col=1)
    for lvl in (30, 70):
        fig.add_hline(y=lvl, line_dash="dot", line_color="#7f8c8d", row=2, col=1)
    fig.update_layout(height=720, template="plotly_dark", xaxis_rangeslider_visible=False,
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
def check_password():
    """Password sirf tab maanga jata hai jab SCANNER_PW environment variable set ho."""
    import os

    secret = os.environ.get("SCANNER_PW", "")
    if not secret or st.session_state.get("auth"):
        return True
    pw = st.text_input("🔒 Password", type="password")
    if pw:
        if pw == secret:
            st.session_state["auth"] = True
            st.rerun()
        else:
            st.error("Galat password")
    return False


def main():
    if not check_password():
        st.stop()
    st.title("📈 Binance Futures Live Scanner v2")
    st.caption("Trend pullback + Low bounce + Pump/Dump reversal | ATR based SL/TP | Backtest based Win %")

    sb = st.sidebar
    sb.header("⚙️ Settings")
    tfs = sb.multiselect("Timeframes", TIMEFRAMES, default=["15m", "1h"])
    coin_limit = sb.slider("Top coins (volume ke hisab se)", 20, 200, 100, 10)
    live = sb.checkbox("Chalti (open) candle use karein", value=False,
                       help="Off = sirf band candle par signal (zyada reliable). On = foran signal, lekin badal sakta hai.")
    sb.subheader("Strategy")
    rsi_long = sb.number_input("LONG: RSI se neeche", value=35)
    rsi_short = sb.number_input("SHORT: RSI se upar", value=65)
    sl_mult = sb.number_input("SL = ATR x", value=1.5, step=0.1)
    rr1 = sb.number_input("TP1 Risk:Reward", value=1.5, step=0.25)
    rr2 = sb.number_input("TP2 Risk:Reward", value=3.0, step=0.25)
    sb.subheader("Pump / Dump")
    pump_pct = sb.number_input("Pump/Dump % (kam se kam)", value=5.0, step=0.5)
    pump_bars = sb.number_input("Kitni candles mein", value=6, min_value=1, step=1)
    vol_spike = sb.number_input("Volume spike (x average)", value=2.0, step=0.5)
    pump_confirm = sb.checkbox("Reversal candle ka intezar (safe)", value=True,
                               help="Off karne par pump hote hi SHORT signal aa jata hai, lekin risk bohat zyada hai.")
    sb.subheader("Filters")
    min_win = sb.slider("Minimum Win %", 0, 90, 0)
    min_score = sb.slider("Minimum Score", 0, 100, 0)
    sb.subheader("Auto refresh")
    auto = sb.checkbox("Auto refresh", value=False)
    interval = sb.slider("Har kitne second baad", 60, 600, 120, 30)
    workers = sb.slider("Parallel requests", 2, 10, 6)

    p = dict(rsi_long=rsi_long, rsi_short=rsi_short, sl_mult=sl_mult, rr1=rr1, rr2=rr2,
             pump_pct=pump_pct, pump_bars=int(pump_bars), vol_spike=vol_spike,
             pump_confirm=pump_confirm, live=live, horizon=24)

    if not tfs:
        st.warning("Kam se kam ek timeframe chunein.")
        return

    run = st.button("🚀 Start Live Scan", type="primary", use_container_width=True)
    last = st.session_state.get("scan")
    if auto and last and (time.time() - last["ts"]) >= interval:
        run = True

    if run:
        status, bar = st.empty(), st.progress(0)
        try:
            status.text("Top coins load ho rahe hain...")
            symbols = get_top_symbols(coin_limit)
        except Exception as e:
            st.error(f"Binance se connect nahi ho saka: {e}")
            return
        ex = get_exchange()
        jobs = [(s, tf) for tf in tfs for s in symbols]
        sigs, radars, pool, failed = [], [], {}, 0
        with ThreadPoolExecutor(max_workers=workers) as ex_pool:
            futs = {ex_pool.submit(scan_symbol, ex, s, tf, p): (s, tf) for s, tf in jobs}
            for i, f in enumerate(as_completed(futs)):
                bar.progress((i + 1) / len(jobs))
                status.text(f"Scanning {i + 1}/{len(jobs)} ...")
                try:
                    r = f.result()
                except Exception:
                    r = None
                if r is None:
                    failed += 1
                    continue
                radars.append(r["radar"])
                if r["signal"]:
                    sigs.append(r["signal"])
                for tf_, k, s, w in r["outcomes"]:
                    e = pool.setdefault((tf_, k, s), [0, 0])
                    e[0] += w
                    e[1] += 1
        for s in sigs:
            s["Win %"], s["Samples"] = win_probability(s, pool, p)
            s["Win %"] = round(s["Win %"])
        st.session_state["scan"] = {
            "ts": time.time(), "time": datetime.now().strftime("%I:%M:%S %p"),
            "signals": pd.DataFrame(sigs), "radar": pd.DataFrame(radars),
            "symbols": symbols, "failed": failed, "total": len(jobs), "p": p,
        }
        status.empty()
        bar.empty()

    data = st.session_state.get("scan")
    if not data:
        st.info("Upar 'Start Live Scan' dabayein. 100 coins x 2 timeframes mein takreeban 30-60 second lagte hain.")
        return

    sigs_df, radar_df = data["signals"], data["radar"]
    st.success(f"Last scan: {data['time']} | {len(radar_df)}/{data['total']} successful"
               + (f" | {data['failed']} fail (rate limit/network)" if data["failed"] else ""))

    tab1, tab2, tab3, tab4 = st.tabs(["🎯 Signals", "🚀 Pump / Dump / Low Radar", "🌍 Market", "📉 Live Chart"])

    sig_cols = ["Coin", "TF", "Signal", "Type", "Entry", "Stop Loss", "TP 1", "TP 2", "Win %", "Score",
                "RSI", "Vol x", "Bias", "Why"]
    cfg = {
        "Win %": st.column_config.ProgressColumn("Win %", min_value=0, max_value=100, format="%d%%"),
        "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%d"),
    }

    filtered = pd.DataFrame()
    if not sigs_df.empty:
        filtered = sigs_df[(sigs_df["Win %"] >= min_win) & (sigs_df["Score"] >= min_score)]

    with tab1:
        if filtered.empty:
            st.warning("Is waqt filters ke hisab se koi signal nahi hai.")
        else:
            c1, c2 = st.columns(2)
            types = c1.multiselect("Signal type", list(KIND_LABEL.values()), default=list(KIND_LABEL.values()))
            dirs = c2.multiselect("Direction", ["🟢 LONG", "🔴 SHORT"], default=["🟢 LONG", "🔴 SHORT"])
            view = filtered[filtered["Type"].isin(types) & filtered["Signal"].isin(dirs)]
            view = view.sort_values(["Win %", "Score"], ascending=False)
            st.subheader(f"🎯 {len(view)} Trade Setups")
            st.dataframe(view[sig_cols], use_container_width=True, hide_index=True, column_config=cfg)
        st.caption("Win % = isi coin/timeframe aur baqi coins ki pichli history mein same rule ka TP1-before-SL hit rate, "
                   "aur Score (indicators ka ittefaq) se thora adjust. Yeh andaza hai, guarantee nahi.")

    with tab2:
        st.subheader("⚡ Instant SHORT: Pump Reversal")
        pumps = filtered[filtered["Type"] == KIND_LABEL["pump_short"]] if not filtered.empty else filtered
        if pumps.empty:
            st.info("Abhi koi confirmed pump-reversal SHORT signal nahi.")
        else:
            st.dataframe(pumps[sig_cols], use_container_width=True, hide_index=True, column_config=cfg)
        st.warning("Pump par SHORT bohat risky hai: coin pump jari rakh sakta hai. Chhota size aur SL zaroor lagayein.")

        chg_col = [c for c in radar_df.columns if c.startswith("Change %")][0]
        show = radar_df[radar_df["Flags"] != ""].copy()
        st.subheader("👀 Watchlist: Pump / Dump / Low / High par coins")
        if show.empty:
            st.info("Koi coin flag nahi hua.")
        else:
            f1, f2 = st.columns(2)
            pick = f1.multiselect("Flag filter", ["🚀 PUMP", "💥 DUMP", "📉 Low par", "📈 High par", "🔊 Volume spike"],
                                  default=["🚀 PUMP", "💥 DUMP", "📉 Low par"])
            if pick:
                show = show[show["Flags"].apply(lambda s: any(x in s for x in pick))]
            show = show.assign(_abs=show[chg_col].abs()).sort_values("_abs", ascending=False)
            st.dataframe(show.drop(columns=["_abs", "_above200"]), use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("🌍 Market overview (technical bias)")
        for tf in tfs:
            r = radar_df[radar_df["TF"] == tf]
            if r.empty:
                continue
            breadth = r["_above200"].mean() * 100
            bias = "🟢 Bullish" if breadth >= 60 else ("🔴 Bearish" if breadth <= 40 else "⚪ Mixed")
            chg_col = [c for c in r.columns if c.startswith("Change %")][0]
            btc = r[r["Coin"] == "BTC/USDT"]
            s_tf = sigs_df[sigs_df["TF"] == tf] if not sigs_df.empty else sigs_df
            st.markdown(f"**{tf}** → {bias}")
            m = st.columns(5)
            m[0].metric("EMA200 ke upar coins", f"{breadth:.0f}%")
            m[1].metric("BTC change", f"{btc[chg_col].iloc[0]:+.2f}%" if not btc.empty else "-")
            m[2].metric("Pump / Dump", f"{(r[chg_col] >= p['pump_pct']).sum()} / {(r[chg_col] <= -p['pump_pct']).sum()}")
            m[3].metric("LONG signals", int((s_tf["_side"] == 1).sum()) if not s_tf.empty else 0)
            m[4].metric("SHORT signals", int((s_tf["_side"] == -1).sum()) if not s_tf.empty else 0)
        st.caption("Bias sirf indicators (EMA, MACD, RSI) ka technical andaza hai, asal market prediction nahi.")

    with tab4:
        c1, c2 = st.columns(2)
        sym_list = [s.replace(":USDT", "") for s in data["symbols"]]
        default = 0
        if not filtered.empty:
            top = filtered.sort_values("Win %", ascending=False).iloc[0]["Coin"]
            default = sym_list.index(top) if top in sym_list else 0
        coin = c1.selectbox("Coin", sym_list, index=default)
        tf = c2.selectbox("Timeframe", tfs)
        sig = None
        if not sigs_df.empty:
            m = sigs_df[(sigs_df["Coin"] == coin) & (sigs_df["TF"] == tf)]
            if not m.empty:
                sig = m.iloc[0].to_dict()
                st.info(f"{sig['Signal']} ({sig['Type']}) | Entry {sig['Entry']} | SL {sig['Stop Loss']} | "
                        f"TP1 {sig['TP 1']} | TP2 {sig['TP 2']} | Win ~{sig['Win %']}%")
        draw_chart(coin + ":USDT", tf, sig)

    if auto:
        remaining = interval - (time.time() - data["ts"])
        st.caption(f"🔄 Auto refresh on: agla scan ~{max(0, int(remaining))} second mein")
        time.sleep(5 if remaining > 5 else max(1, remaining))
        st.rerun()


if __name__ == "__main__":
    main()
