import time
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(layout="wide", page_title="Institutional Markov Screener")
st.title("🏛️ Institutional Volatility-Adaptive Markov Regime Screener")

# --- SIDEBAR ROUTING ENGINE ---
st.sidebar.header("System Controls")
universe = st.sidebar.selectbox(
    "Asset Universe", ["Nifty 50", "Nifty Next 50", "Custom Watchlist"]
)
horizon = st.sidebar.selectbox(
    "Execution Horizon", ["1 Month (Tactical)", "1 Year (Strategic)"]
)
engine_profile = st.sidebar.radio(
    "Risk Filtering Engine",
    [
        "Adaptive Core (Recommended)",
        "Pure Momentum (Aggressive)",
        "Strict Quantitative (Conservative)",
    ],
)

# Initialize timeframe anchors based on selection
if horizon == "1 Month (Tactical)":
    base_lookback = "1y"
    resample_period = "3D"
    atr_multiplier = 1.5
    fixed_p_thresh = 0.30
else:
    base_lookback = "5y"
    resample_period = "W"
    atr_multiplier = 3.0
    fixed_p_thresh = 0.35


# --- AUTHORITATIVE TICKER DATA FEEDS ---
@st.cache_data(ttl=86400)
def fetch_dynamic_universe(universe_name):
    try:
        if universe_name == "Nifty 50":
            url = "https://nseindia.com"
            return pd.read_csv(url)["Symbol"].tolist()
        elif universe_name == "Nifty Next 50":
            url = "https://nseindia.com"
            return pd.read_csv(url)["Symbol"].tolist()
        else:
            return [
                "PARADEEP",
                "WIPRO",
                "FIRSTCRY",
                "REDINGTON",
                "AWL",
                "MHRIL",
                "MOTISONS",
                "SEPC",
                "PCJEWELLER",
                "NSDL.BO",
            ]
    except Exception:
        if universe_name == "Nifty 50":
            return [
                "ADANIENT",
                "ADANIPORTS",
                "APOLLOHOSP",
                "ASIANPAINT",
                "AXISBANK",
                "BAJAJ-AUTO",
                "BAJAJFINSV",
                "BAJFINANCE",
                "BEL",
                "BHARTIARTL",
                "CIPLA",
                "COALINDIA",
                "DRREDDY",
                "EICHERMOT",
                "ETERNAL",
                "GRASIM",
                "HCLTECH",
                "HDFCBANK",
                "HDFCLIFE",
                "HINDALCO",
                "HINDUNILVR",
                "ICICIBANK",
                "INDIGO",
                "INFY",
                "ITC",
                "JIOFIN",
                "JSWSTEEL",
                "KOTAKBANK",
                "LT",
                "M&M",
                "MARUTI",
                "MAXHEALTH",
                "NESTLEIND",
                "NTPC",
                "ONGC",
                "POWERGRID",
                "RELIANCE",
                "SBILIFE",
                "SBIN",
                "SHRIRAMFIN",
                "SUNPHARMA",
                "TATACONSUM",
                "TATASTEEL",
                "TCS",
                "TECHM",
                "TITAN",
                "TMPV",
                "TRENT",
                "ULTRACEMCO",
                "WIPRO",
            ]
        elif universe_name == "Nifty Next 50":
            return [
                "ABB",
                "ABCAPITAL",
                "ADANIENSOL",
                "ADANIGREEN",
                "ADANIPOWER",
                "AMBUJACEM",
                "AUROPHARMA",
                "AVENUE",
                "BANKBARODA",
                "BHEL",
                "BOSCHLTD",
                "BPCL",
                "BRITANNIA",
                "CANBK",
                "CGPOWER",
                "CHOLAFIN",
                "COLPAL",
                "CUMMINSIND",
                "DABUR",
                "DIVISLAB",
                "DLF",
                "DMART",
                "ENRIN",
                "GAIL",
                "GODREJCP",
                "HAL",
                "HDFCAMC",
                "HINDZINC",
                "HYUNDAI",
                "INDHOTEL",
                "IOC",
                "IRFC",
                "JINDALSTEL",
                "LODHA",
                "MAZDOCK",
                "MOTHERSON",
                "MUTHOOTFIN",
                "PFC",
                "PIDILITIND",
                "PNB",
                "RECLTD",
                "SHREECEM",
                "SIEMENS",
                "SOLARINDS",
                "TATAPOWER",
                "TORNTPHARM",
                "TVSMOTOR",
                "UNIONBANK",
                "UNITDSPR",
                "VBL",
            ]
        return ["WIPRO", "RELIANCE", "TCS"]


ticker_pool = fetch_dynamic_universe(universe)


def execute_adaptive_screener(
    tickers, lookback_p, resample_p, atr_mult, base_thresh, engine_mode
):
    results = []
    total_tickers = len(tickers)
    if total_tickers == 0:
        return pd.DataFrame()

    progress_bar = st.progress(0)
    status_text = st.empty()

    for idx, raw_ticker in enumerate(tickers):
        t_str = str(raw_ticker).strip()

        # --- YAHOO FINANCE DATA FEED CLEANING MODULE ---
        if t_str.endswith((".NS", ".BO")):
            ticker_symbol = t_str
        elif t_str == "544467":
            ticker_symbol = "NSDL.BO"
        elif t_str.isdigit():
            ticker_symbol = f"{t_str}.BO"
        else:
            cleaned_str = t_str.replace("&", "%26").replace("-", "")
            ticker_symbol = f"{cleaned_str}.NS"

        status_text.text(
            f"⏳ Quant Scan {idx + 1}/{total_tickers}: "
            f"Analyzing vectors for {ticker_symbol}..."
        )

        try:
            ticker_obj = yf.Ticker(ticker_symbol)

            # Pad history length dynamically for robust lookbacks
            hist_p = "2y" if lookback_p == "1y" else lookback_p
            ticker_df = ticker_obj.history(period=hist_p, interval="1d")

            if ticker_df.empty or len(ticker_df) < 15:
                ticker_df = ticker_obj.history(period="1y", interval="1d")
            if ticker_df.empty or len(ticker_df) < 15:
                ticker_df = ticker_obj.history(period="max", interval="1d")

            if ticker_df.empty or len(ticker_df) < 15:
                continue

            if not isinstance(ticker_df.index, pd.DatetimeIndex):
                ticker_df.index = pd.to_datetime(ticker_df.index)

            # --- DYNAMIC MOVING AVERAGE (DMA) COMPUTING BLOCK ---
            raw_close = ticker_df["Close"]
            dma_50 = (
                float(raw_close.rolling(50).mean().dropna().iloc[-1])
                if len(raw_close) >= 50
                else np.nan
            )
            dma_200 = (
                float(raw_close.rolling(200).mean().dropna().iloc[-1])
                if len(raw_close) >= 200
                else np.nan
            )
            current_price = float(raw_close.iloc[-1])

            if pd.isna(dma_50) or pd.isna(dma_200):
                dma_alignment = "Insufficient Data"
            elif current_price > dma_50 and dma_50 > dma_200:
                dma_alignment = "🚀 Bullish Alignment"
            elif current_price < dma_50 and dma_50 < dma_200:
                dma_alignment = "🩸 Bearish Alignment"
            else:
                dma_alignment = "🔄 Neutral / Mixed"

            # --- STATE SPACE ENGINE ---
            resampled_prices = raw_close.resample(resample_p).last().ffill()
            returns = np.log(
                resampled_prices / resampled_prices.shift(1)
            ).dropna()

            if len(returns) < 5:
                continue

            # Kaufman's Efficiency Ratio Integration
            net_change = np.abs(
                resampled_prices.iloc[-1]
                - resampled_prices.iloc[-len(returns)]
            )
            sum_indiv = np.sum(np.abs(resampled_prices.diff().dropna()))
            efficiency_ratio = (
                float(net_change / sum_indiv) if sum_indiv != 0 else 0.5
            )

            dynamic_theta = max(float(returns.std() * 0.85), 0.006)

            # Define historical matrix indices
            states = np.where(
                returns > dynamic_theta,
                0,
                np.where(returns < -dynamic_theta, 2, 1),
            )
            tpm = np.zeros((3, 3))
            for t in range(len(states) - 1):
                tpm[states[t]][states[t + 1]] += 1

            row_sums = tpm.sum(axis=1, keepdims=True)
            tpm = np.divide(
                tpm,
                row_sums,
                out=np.zeros_like(tpm),
                where=row_sums != 0,
            )

            current_state = states[-1]
            p_00 = float(tpm[0][0])
            p_22 = float(tpm[2][2])

            # Volatility pricing calculation (ATR Engine Validation)
            high_low = ticker_df["High"] - ticker_df["Low"]
            high_cp = np.abs(ticker_df["High"] - ticker_df["Close"].shift(1))
            low_cp = np.abs(ticker_df["Low"] - ticker_df["Close"].shift(1))
            tr = pd.concat([high_low, high_cp, low_cp], axis=1).max(axis=1)
            atr = float(tr.rolling(min(14, len(tr))).mean().dropna().iloc[-1])

            if engine_mode == "Adaptive Core (Recommended)":
                dynamic_p_gate = max(0.45 - (efficiency_ratio * 0.20), 0.25)
            elif engine_mode == "Pure Momentum (Aggressive)":
                dynamic_p_gate = 0.00
            else:
                dynamic_p_gate = base_thresh + 0.10

            # --- QUANT SIGNAL LOGIC EXECUTION ASSIGNMENT ---
            risk_unit = atr * atr_mult

            is_mom = engine_mode == "Pure Momentum (Aggressive)"
            if current_state == 0 and (p_00 >= dynamic_p_gate or is_mom):
                signal = "🟢 BUY (Strong Momentum)"
                stop_loss = current_price - risk_unit
                t1 = current_price + risk_unit
                t2 = current_price + (risk_unit * 2)
                t3 = current_price + (risk_unit * 3)
            elif current_state == 2 and (p_22 >= dynamic_p_gate or is_mom):
                signal = "🔴 AVOID / SHORT (Downside Trend)"
                stop_loss = current_price + risk_unit
                t1 = current_price - risk_unit
                t2 = current_price - (risk_unit * 2)
                t3 = current_price - (risk_unit * 3)
            else:
                signal = "🟡 HOLD / WAIT (Consolidating Range)"
                stop_loss = np.nan
                t1, t2, t3 = np.nan, np.nan, np.nan

            # --- QUANTITATIVE TRADE SCORE ENGINE (SCALE 0 - 100) ---
            trade_score = 0
            if "BUY" in signal or "AVOID" in signal:
                trade_score += int(efficiency_ratio * 40)
                persistence_metric = p_00 if current_state == 0 else p_22
                trade_score += int(persistence_metric * 30)

                if dma_alignment in [
                    "🚀 Bullish Alignment",
                    "🩸 Bearish Alignment",
                ]:
                    trade_score += 30
                elif dma_alignment == "🔄 Neutral / Mixed":
                    trade_score += 15
            else:
                trade_score = int(efficiency_ratio * 30)

            trade_score = min(max(trade_score, 0), 100)

            display_name = (
                ticker_symbol.replace(".NS", "")
                .replace(".BO", "")
                .replace("%26", "&")
            )
            results.append(
                {
                    "Ticker": display_name,
                    "Trade Score": trade_score,
                    "CMP (₹)": round(current_price, 2),
                    "50 DMA (₹)": (
                        round(dma_50, 2) if not pd.isna(dma_50) else "N/A"
                    ),
                    "200 DMA (₹)": (
                        round(dma_200, 2) if not pd.isna(dma_200) else "N/A"
                    ),
                    "DMA Trend Alignment": dma_alignment,
                    "Markov State Today": (
                        "🟢 Sunny"
                        if current_state == 0
                        else ("🟡 Cloudy" if current_state == 1 else "🔴 Rainy")
                    ),
                    "Action Signal": signal,
                    "Stop-Loss (₹)": (
                        round(stop_loss, 2) if pd.notna(stop_loss) else "N/A"
                    ),
                    "Target 1 (1:1)": round(t1, 2) if pd.notna(t1) else "N/A",
                    "Target 2 (1:2)": round(t2, 2) if pd.notna(t2) else "N/A",
                    "Target 3 (1:3)": round(t3, 2) if pd.notna(t3) else "N/A",
                    "Trend Efficiency (ER)": round(efficiency_ratio, 2),
                    "P_00 (Uptrend Repeat)": round(p_00, 2),
                    "P_22 (Downtrend Repeat)": round(p_22, 2),
                }
            )
        except Exception:
            continue

        progress_bar.progress(min(int(((idx + 1) / total_tickers) * 100), 100))
        time.sleep(0.02)

    status_text.empty()
    progress_bar.empty()

    # --- FORCES BEST QUALITY TRADES TO THE TOP ---
    df_raw = pd.DataFrame(results)
    if not df_raw.empty:
        df_raw = df_raw.sort_values(by="Trade Score", ascending=False)
    return df_raw


# --- FRONTEND RENDERING MECHANISM ---
if st.sidebar.button("Execute Institutional Scan"):
    df_output = execute_adaptive_screener(
        ticker_pool,
        base_lookback,
        resample_period,
        atr_multiplier,
        fixed_p_thresh,
        engine_profile,
    )

    if not df_output.empty:
        st.subheader(f"📊 Market Regime Matrix: {universe} ({horizon})")
        st.caption(
            f"Active Filter Configuration: {engine_profile} | "
            f"Ranked by Trade Score (Highest First)"
        )

        def style_signals(val):
            if "BUY" in str(val):
                return (
                    "background-color: rgba(46, 204, 113, 0.15); "
                    "color: #2ecc71; font-weight: bold;"
                )
            elif "AVOID" in str(val):
                return (
                    "background-color: rgba(231, 76, 60, 0.15); "
                    "color: #e74c3c; font-weight: bold;"
                )
            return "color: #f1c40f;"

        styled_df = df_output.style.map(style_signals, subset=["Action Signal"])
        st.dataframe(
            styled_df, use_container_width=True, height=450, hide_index=True
        )

        st.download_button(
            label="📥 Download Signals Sheet as CSV",
            data=df_output.to_csv(index=False).encode("utf-8"),
            file_name=f"markov_signals_{universe.lower().replace(' ', '_')}.csv",
            mime="text/csv",
        )

        st.markdown("---")
        st.subheader("🎯 Quick Action Watchlist Summary")

        # Segregate asset tickers safely
        buy_df = df_output["Action Signal"].str.contains("BUY")
        avoid_df = df_output["Action Signal"].str.contains("AVOID")

        buys = df_output[buy_df]["Ticker"].tolist()
        shorts = df_output[avoid_df]["Ticker"].tolist()

        c1, c2 = st.columns(2)
        with c1:
            st.success(f"🟢 Active Momentum Long Triggers ({len(buys)})")
            st.write(
                ", ".join(buys) if buys else "No clean breakouts found."
            )
        with c2:
            st.error(f"🔴 Active Downside Breaches ({len(shorts)})")
            st.write(
                ", ".join(shorts) if shorts else "No structural breakdowns."
            )
    else:
        st.error(
            "No valid assets parsed. Verify that securities "
            "have active ticker data records."
        )
else:
    st.info(
        "Set up your choices in the sidebar controls and click "
        "'Execute Institutional Scan' to build the real-time matrix."
    )
