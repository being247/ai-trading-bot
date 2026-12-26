#!/usr/bin/env python3
"""
AI-style paper-trading bot: Gold (GC=F), US Oil / WTI (CL=F), Nasdaq (NQ=F).

Honest description: this is an adaptive ensemble of trading strategies
(trend, momentum, breakout, SMC market structure, volume flow, and
rolling VWAP) whose weights are re-learned from recent performance.
It is NOT a crystal ball and it does NOT trade
real money. Paper mode only, until results prove otherwise.

Usage:
  python3 bot.py backtest     # 2-year ensemble backtest with fees/slippage
  python3 bot.py backtest-rr  # SMC vs ICT vs VP+VWAP 1:4 backtest (optional range: 5y, 10y)
  python3 bot.py signal       # show today's signals, no trading
  python3 bot.py paper        # one SMC+ICT 1:3 paper-trading cycle
  python3 bot.py run          # loop paper cycles hourly (for a VPS)
  python3 bot.py report       # paper account summary + dashboard.html
"""
import json, math, os, sys, time, urllib.parse, urllib.request
from datetime import datetime, timezone

ASSETS = {
    "GC=F": "Gold",
    "CL=F": "US Oil (WTI)",
    "NQ=F": "Nasdaq",
}
START_CASH = 10_000.0
MAX_ASSET_WEIGHT = 0.50      # max 50% of equity in one market
MAX_GROSS = 1.00             # no leverage
TARGET_VOL = 0.20            # 20% annualised vol target per asset
LONG_ONLY = True             # long/flat only: shorting these trending markets hurt in testing
FEE_BPS = 2.0                # commission, basis points of turnover
SLIPPAGE_BPS = 3.0           # assumed slippage, basis points of turnover
DAILY_LOSS_LIMIT = 0.03      # flatten if down 3% in a day
MAX_DRAWDOWN_HALT = 0.15     # stop opening positions after 15% drawdown
REBALANCE_BAND = 0.02        # ignore target changes under 2% of equity
# --- 1:3 / 1:4 trade management ---
ENTRY_SCORE = 0.5            # combined score needed (5m entries)
EXIT_SCORE = 0.0             # score at/below this closes a trade early
RISK_PER_TRADE = 0.01        # stop-out loses ~1% of equity
RR_TARGET = 3.0              # single 1:3 target (Duke logic, 2026-12-26)
BREAKEVEN_AT_R = 1.5         # legacy breakeven trigger
# Stepped trailing stop (Duke, 2026-12-26): at +1R move stop to -0.5R
# (0.5R below entry), at +2R move stop to +0.5R above entry.
TRAIL_STEPS = ((1.0, -0.5), (2.0, 0.5))
SMC_ENTRY_MIN = 0.0          # gate score must be above this to enter
ENTRY_GATE = "ict_smc"       # live entries: SMC and ICT must each confirm
# Duke's chosen config 2026-12-26 (Dukascopy 2y tests): TWO slots,
# drop oil. Daily slot +13.6%/2y; 15m-entry/30m-confirm +7.2%/2y.
# Both: SMC>0, ICT>0, 1:3, stepped trail, exit score<=0, 1% risk/slot.
TIMEFRAME_MODE = "two_slot"
LIVE_ASSETS = {"GC=F": "Gold", "NQ=F": "Nasdaq"}  # oil dropped from live paper
SLOTS = {
    "daily":    {"entry_tf": "1d",  "confirm_tf": None,  "entry_score": 0.35,
                 "range": "2y"},
    "intraday": {"entry_tf": "15m", "confirm_tf": "30m", "entry_score": 0.5,
                 "range": "60d"},
}
MTF_TFS = ("5m",)            # legacy MTF mode (kept for comparison)
MTF_ENTRY_TF = "5m"
MTF_CONFIRM = "all"  # "any": either TF A+ triggers; "all": every TF must confirm
STOP_MIN_ATR = 0.75          # stop distance bounds, in 14-day ATRs
STOP_MAX_ATR = 1.50
STOP_COOLDOWN = 5            # bars to wait after a stop-out before re-entry
HERE = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(HERE, "paper_state.json")
TRADES_FILE = os.path.join(HERE, "paper_trades.jsonl")

# ---------------------------------------------------------------- data
def fetch(symbol, range_="2y", interval="1d"):
    url = ("https://query1.finance.yahoo.com/v8/finance/chart/"
           + urllib.parse.quote(symbol) + f"?range={range_}&interval={interval}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=25) as r:
        data = json.load(r)
    res = data["chart"]["result"][0]
    ts = res["timestamp"]
    q = res["indicators"]["quote"][0]
    bars = []
    for i, t in enumerate(ts):
        c = q["close"][i]
        if c is None:
            continue
        bars.append({
            "t": t,
            "date": datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d"),
            "open": q["open"][i] or c, "high": q["high"][i] or c,
            "low": q["low"][i] or c, "close": c,
            "volume": (q.get("volume") or [0] * len(ts))[i] or 0,
        })
    return bars

# ---------------------------------------------------------------- indicators
def ema(values, n):
    k = 2 / (n + 1)
    out, cur = [], values[0]
    for v in values:
        cur = v * k + cur * (1 - k)
        out.append(cur)
    return out

def stdev(values):
    if len(values) < 2:
        return 0.0
    m = sum(values) / len(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))

def clip(x, lo=-1.0, hi=1.0):
    return max(lo, min(hi, x))

def _prefix(values):
    out, total = [], 0.0
    for v in values:
        total += v
        out.append(total)
    return out

def _window_sum(prefix, i, n):
    """Sum of the last n values ending at i (fewer near the start)."""
    return prefix[i] - (prefix[i - n] if i - n >= 0 else 0.0)

def smc_scores(highs, lows, closes):
    """Smart Money Concepts on daily bars, causal (no lookahead).

    Swing highs/lows (2-bar fractals, known 2 bars later) define market
    structure. A close through the last swing high/low is a break of
    structure (BOS) / change of character (CHoCH) and flips the structure
    state. A wick through a swing that closes back inside is a liquidity
    sweep (stop hunt) and scores against the sweep direction. Fair value
    gaps (3-bar imbalance) add a smaller event score. Price in the lower
    half of the swing range is 'discount' (bullish bias), upper half is
    'premium' (bearish bias). Event scores decay over a few days.
    """
    n = len(closes)
    swing_high, swing_low = {}, {}   # confirmation bar -> swing price
    for j in range(2, n - 2):
        if highs[j] > max(highs[j-2:j] + highs[j+1:j+3]):
            swing_high[j + 2] = highs[j]
        if lows[j] < min(lows[j-2:j] + lows[j+1:j+3]):
            swing_low[j + 2] = lows[j]
    out, structure, event = [], 0, 0.0
    last_sh = last_sl = None
    for i in range(n):
        event *= 0.75
        if i in swing_high:
            last_sh = swing_high[i]
        if i in swing_low:
            last_sl = swing_low[i]
        prev = closes[i-1] if i else closes[i]
        if last_sh is not None and closes[i] > last_sh >= prev:
            structure, event = 1, max(event, 0.6)          # bullish BOS
        if last_sl is not None and closes[i] < last_sl <= prev:
            structure, event = -1, min(event, -0.6)        # bearish BOS/CHoCH
        if last_sl is not None and lows[i] < last_sl < closes[i]:
            event = max(event, 0.7)                        # sell-side sweep, reclaimed
        if last_sh is not None and highs[i] > last_sh > closes[i]:
            event = min(event, -0.7)                       # buy-side sweep, rejected
        if i >= 2 and lows[i] > highs[i-2]:
            event = max(event, 0.4)                        # bullish fair value gap
        if i >= 2 and highs[i] < lows[i-2]:
            event = min(event, -0.4)                       # bearish fair value gap
        premium_discount = 0.0
        if last_sh is not None and last_sl is not None and last_sh > last_sl:
            pos = clip((closes[i] - last_sl) / (last_sh - last_sl), 0.0, 1.0)
            premium_discount = 0.5 - pos
        out.append(clip(0.55 * structure + 0.45 * event + 0.35 * premium_discount))
    return out

def ict_scores(bars):
    """ICT (Inner Circle Trader) concepts on daily bars, causal.

    Liquidity raid (sweep of a swing low, reclaimed), market structure
    shift with displacement (large-body candle closing through a swing
    high), fair value gaps, order-block retracement (price returning to
    the last down candle before displacement), and premium/discount with
    an optimal-trade-entry (62-79% retracement) bonus. Killzones and
    session timing need intraday bars and are not in this daily score.
    """
    opens = [b["open"] for b in bars]
    highs = [b["high"] for b in bars]
    lows = [b["low"] for b in bars]
    closes = [b["close"] for b in bars]
    n = len(closes)
    swing_high, swing_low = {}, {}
    for j in range(2, n - 2):
        if highs[j] > max(highs[j-2:j] + highs[j+1:j+3]):
            swing_high[j + 2] = highs[j]
        if lows[j] < min(lows[j-2:j] + lows[j+1:j+3]):
            swing_low[j + 2] = lows[j]
    trs = [highs[0] - lows[0]] + [
        max(highs[i] - lows[i], abs(highs[i] - closes[i-1]),
            abs(lows[i] - closes[i-1])) for i in range(1, n)]
    tr_prefix = _prefix(trs)
    out, event, fvg_event = [], 0.0, 0.0
    last_sh = last_sl = None
    order_block = None      # (low, high, expiry bar) bullish OB zone
    for i in range(n):
        event *= 0.8
        fvg_event *= 0.85
        if i in swing_high:
            last_sh = swing_high[i]
        if i in swing_low:
            last_sl = swing_low[i]
        atr14 = _window_sum(tr_prefix, i, 14) / min(i + 1, 14)
        body = closes[i] - opens[i]
        rng = highs[i] - lows[i]
        displacement_up = (body > 0 and rng >= 1.2 * atr14
                           and body >= 0.6 * rng)
        displacement_down = (body < 0 and rng >= 1.2 * atr14
                             and -body >= 0.6 * rng)
        prev = closes[i-1] if i else closes[i]
        # Liquidity raid / judas swing, then reclaim
        if last_sl is not None and lows[i] < last_sl < closes[i]:
            event = max(event, 0.8)
        if last_sh is not None and highs[i] > last_sh > closes[i]:
            event = min(event, -0.8)
        # Market structure shift with displacement
        if displacement_up and last_sh is not None and closes[i] > last_sh >= prev:
            event = max(event, 0.9)
            for j in range(i - 1, max(-1, i - 6), -1):   # last down candle = OB
                if closes[j] < opens[j]:
                    order_block = (lows[j], highs[j], i + 15)
                    break
        if displacement_down and last_sl is not None and closes[i] < last_sl <= prev:
            event = min(event, -0.9)
            order_block = None
        # Fair value gaps
        if i >= 2 and lows[i] > highs[i-2]:
            fvg_event = max(fvg_event, 0.6)
        if i >= 2 and highs[i] < lows[i-2]:
            fvg_event = min(fvg_event, -0.6)
        # Order-block retracement: price back inside the OB zone
        ob_score = 0.0
        if order_block and i <= order_block[2]:
            if order_block[0] <= closes[i] <= order_block[1]:
                ob_score = 0.6
        elif order_block:
            order_block = None
        # Premium/discount + OTE zone in the dealing range
        pd_score = 0.0
        if last_sh is not None and last_sl is not None and last_sh > last_sl:
            pos = clip((closes[i] - last_sl) / (last_sh - last_sl), 0.0, 1.0)
            pd_score = (0.5 - pos) * 2
            if 0.21 <= pos <= 0.38:      # 62-79% retracement = OTE
                pd_score = max(pd_score, 0.8)
        out.append(clip(0.45 * event + 0.25 * fvg_event
                        + 0.30 * ob_score + 0.30 * pd_score))
    return out

def volume_scores(highs, lows, closes, volumes):
    """Volume flow: on-balance volume trend + accumulation/distribution
    (where closes sit inside each bar's range, volume-weighted), with a
    relative-volume confirmation boost when a move happens on heavy volume."""
    n = len(closes)
    obv, running = [], 0.0
    mfv = []
    for i in range(n):
        if i:
            running += (1 if closes[i] > closes[i-1] else
                        -1 if closes[i] < closes[i-1] else 0) * volumes[i]
        obv.append(running)
        span = highs[i] - lows[i]
        mfm = ((closes[i] - lows[i]) - (highs[i] - closes[i])) / span if span else 0.0
        mfv.append(mfm * volumes[i])
    vol_prefix, mfv_prefix = _prefix(volumes), _prefix(mfv)
    out = []
    for i in range(n):
        if i < 20:
            out.append(0.0)
            continue
        vol10 = _window_sum(vol_prefix, i, 10)
        obv_score = clip((obv[i] - obv[i-10]) / vol10) if vol10 else 0.0
        ad_score = clip(_window_sum(mfv_prefix, i, 10) / vol10) if vol10 else 0.0
        avg_vol20 = _window_sum(vol_prefix, i, 20) / 20
        rvol = volumes[i] / avg_vol20 if avg_vol20 else 1.0
        direction = 1 if closes[i] > closes[i-5] else -1 if closes[i] < closes[i-5] else 0
        confirmation = direction * clip(rvol - 1, 0.0, 1.0) * 0.5
        out.append(clip(0.45 * obv_score + 0.40 * ad_score + 0.30 * confirmation))
    return out

def vwap_scores(highs, lows, closes, volumes, window=20):
    """Rolling VWAP (daily bars, so a 20-day volume-weighted average price
    rather than an intraday session VWAP). Above a rising VWAP = buyers in
    control; below a falling VWAP = sellers in control."""
    n = len(closes)
    typical = [(highs[i] + lows[i] + closes[i]) / 3 for i in range(n)]
    tpv_prefix = _prefix([typical[i] * volumes[i] for i in range(n)])
    vol_prefix, typ_prefix = _prefix(volumes), _prefix(typical)
    vwap = []
    for i in range(n):
        vol = _window_sum(vol_prefix, i, window)
        if vol:
            vwap.append(_window_sum(tpv_prefix, i, window) / vol)
        else:  # no volume data: fall back to a plain average of typical price
            vwap.append(_window_sum(typ_prefix, i, window) / min(i + 1, window))
    out = []
    for i in range(n):
        if i < 20:
            out.append(0.0)
            continue
        distance = clip((closes[i] - vwap[i]) / closes[i] * 40)
        slope = clip((vwap[i] - vwap[i-5]) / closes[i] * 80)
        out.append(clip(0.75 * distance + 0.45 * slope))
    return out

def volume_profile(bars, lookback=60, bins=24):
    """Volume profile over the last `lookback` daily bars: each bar's
    volume spread across the price bins its range covers. Returns
    (POC, value-area low, value-area high) with a 70% value area."""
    window = bars[-lookback:]
    lo = min(b["low"] for b in window)
    hi = max(b["high"] for b in window)
    if hi <= lo:
        return lo, lo, hi
    width = (hi - lo) / bins
    profile = [0.0] * bins
    for b in window:
        vol = b.get("volume", 0) or 0
        if not vol:
            continue
        if b["high"] <= b["low"]:
            profile[min(bins - 1, int((b["close"] - lo) / width))] += vol
            continue
        first = max(0, int((b["low"] - lo) / width))
        last = min(bins - 1, int((b["high"] - lo) / width))
        for k in range(first, last + 1):
            overlap = min(b["high"], lo + (k + 1) * width) - max(b["low"], lo + k * width)
            if overlap > 0:
                profile[k] += vol * overlap / (b["high"] - b["low"])
    total = sum(profile)
    if not total:
        mid = (lo + hi) / 2
        return mid, lo, hi
    poc_idx = max(range(bins), key=lambda k: profile[k])
    poc = lo + (poc_idx + 0.5) * width
    lo_i = hi_i = poc_idx
    covered = profile[poc_idx]
    while covered < 0.70 * total and (lo_i > 0 or hi_i < bins - 1):
        below = profile[lo_i - 1] if lo_i > 0 else -1
        above = profile[hi_i + 1] if hi_i < bins - 1 else -1
        if above >= below:
            hi_i += 1
            covered += profile[hi_i]
        else:
            lo_i -= 1
            covered += profile[lo_i]
    return poc, lo + lo_i * width, lo + (hi_i + 1) * width

def vp_vwap_scores(bars, lookback=60):
    """Volume Profile & VWAP score: acceptance above the POC / value area
    plus rolling and anchored (from the 60-day swing low) VWAP. Above
    POC, VAH and both VWAPs = buyers in control; below VAL = rejection."""
    closes = [b["close"] for b in bars]
    highs = [b["high"] for b in bars]
    lows = [b["low"] for b in bars]
    volumes = [b.get("volume", 0) for b in bars]
    n = len(closes)
    vwap = vwap_scores(highs, lows, closes, volumes)
    typical = [(highs[i] + lows[i] + closes[i]) / 3 for i in range(n)]
    tpv_prefix = _prefix([typical[i] * volumes[i] for i in range(n)])
    vol_prefix = _prefix(volumes)
    out = []
    for i in range(n):
        if i < lookback:
            out.append(0.0)
            continue
        poc, val, vah = volume_profile(bars[i - lookback + 1:i + 1], lookback)
        poc_score = clip((closes[i] - poc) / closes[i] * 40)
        if closes[i] > vah:
            va_score = 0.6 + 0.4 * clip((closes[i] - vah) / closes[i] * 40)
        elif closes[i] < val:
            va_score = -0.6 - 0.4 * clip((val - closes[i]) / closes[i] * 40)
        else:
            pos = (closes[i] - val) / (vah - val) if vah > val else 0.5
            va_score = (pos - 0.5) * 0.8
        anchor = min(range(i - lookback + 1, i + 1), key=lambda j: lows[j])
        vol = vol_prefix[i] - (vol_prefix[anchor - 1] if anchor else 0.0)
        avwap = ((tpv_prefix[i] - (tpv_prefix[anchor - 1] if anchor else 0.0)) / vol
                 if vol else closes[i])
        avwap_score = clip((closes[i] - avwap) / closes[i] * 30)
        out.append(clip(0.30 * poc_score + 0.30 * va_score
                        + 0.25 * vwap[i] + 0.30 * avwap_score))
    return out

def strategy_scores(bars):
    """Return dict of strategy -> score in [-1, 1] for every bar
    (for backtesting / weight learning)."""
    closes = [b["close"] for b in bars]
    highs = [b["high"] for b in bars]
    lows = [b["low"] for b in bars]
    volumes = [b.get("volume", 0) for b in bars]
    n = len(closes)
    e20, e50 = ema(closes, 20), ema(closes, 50)
    rets = [0.0] + [closes[i] / closes[i-1] - 1 for i in range(1, n)]
    series = {"trend": [], "momentum": [], "breakout": [],
              "smc": smc_scores(highs, lows, closes),
              "volume": volume_scores(highs, lows, closes, volumes),
              "vwap": vwap_scores(highs, lows, closes, volumes)}
    for i in range(n):
        p = closes[i]
        # Trend: fast EMA vs slow EMA + price vs slow EMA
        series["trend"].append(clip(((e20[i] - e50[i]) / p) * 40 + ((p - e50[i]) / p) * 10))
        # Momentum: 20-day return scaled by volatility
        if i >= 20:
            vol = stdev(rets[i-19:i+1]) or 0.01
            series["momentum"].append(clip((closes[i] / closes[i-20] - 1) / (vol * math.sqrt(20)) * 0.7))
        else:
            series["momentum"].append(0.0)
        # Breakout: where price sits in its 20-day range
        if i >= 20:
            window = closes[i-19:i+1]
            lo, hi = min(window), max(window)
            pos = (p - lo) / (hi - lo) if hi > lo else 0.5
            series["breakout"].append(clip((pos - 0.5) * 2))
        else:
            series["breakout"].append(0.0)
    return series

def learn_weights(series, closes, lookback=60):
    """Adaptive part: weight each strategy by how well its recent signals
    lined up with next-day moves. Bounded so no strategy can dominate."""
    n = len(closes)
    start = max(1, n - lookback)
    raw = {}
    for name, scores in series.items():
        pnl = sum(scores[i-1] * (closes[i] / closes[i-1] - 1) for i in range(start, n))
        raw[name] = pnl
    # Softmax-ish: shift so worst is small-but-nonzero, cap the spread.
    lo = min(raw.values())
    shifted = {k: (v - lo) + 0.01 for k, v in raw.items()}
    total = sum(shifted.values())
    weights = {k: 0.10 + 0.60 * (v / total) for k, v in shifted.items()}  # 10% floor each
    s = sum(weights.values())
    return {k: v / s for k, v in weights.items()}, raw

def signal_at(series, closes, i):
    """Combined signal at bar i from precomputed strategy series.
    Weight learning only needs the last ~70 bars, so backtests stay fast
    even over 10 years of daily data."""
    base = [k for k in ("trend", "momentum", "breakout", "smc",
                        "volume", "vwap") if k in series]
    start = max(0, i - 69)
    truncated = {k: series[k][start:i+1] for k in base}
    weights, _ = learn_weights(truncated, closes[start:i+1])
    score = sum(weights[k] * series[k][i] for k in base)
    # Volatility for position sizing (annualised, last 20 days)
    rets = [closes[j] / closes[j-1] - 1 for j in range(i - 19, i + 1)]
    vol = (stdev(rets) or 0.01) * math.sqrt(252)
    return {
        "score": clip(score),
        "strategies": {k: round(series[k][i], 3) for k in base},
        "weights": {k: round(v, 3) for k, v in weights.items()},
        "vol": vol,
    }

def combined_signal(bars):
    closes = [b["close"] for b in bars]
    sig = signal_at(strategy_scores(bars), closes, len(closes) - 1)
    sig["ict"] = round(ict_scores(bars)[-1], 3)
    sig["vp"] = round(vp_vwap_scores(bars)[-1], 3)
    poc, val, vah = volume_profile(bars, 60)
    sig["profile"] = {"poc": poc, "val": val, "vah": vah}
    return sig

def target_weights(signals):
    """Score -> portfolio weight, volatility-scaled, capped, no leverage."""
    targets = {}
    for sym, sig in signals.items():
        vol_scale = min(1.5, TARGET_VOL / sig["vol"]) if sig["vol"] > 0 else 1.0
        score = max(0.0, sig["score"]) if LONG_ONLY else sig["score"]
        w = score * (MAX_ASSET_WEIGHT) * vol_scale
        targets[sym] = clip(w, -MAX_ASSET_WEIGHT, MAX_ASSET_WEIGHT)
    gross = sum(abs(w) for w in targets.values())
    if gross > MAX_GROSS:
        targets = {k: v * MAX_GROSS / gross for k, v in targets.items()}
    return targets

# ------------------------------------------------- 1:3 / 1:4 trade engine
def atr(bars, i, period=14):
    trs = []
    for j in range(max(1, i - period + 1), i + 1):
        trs.append(max(bars[j]["high"] - bars[j]["low"],
                       abs(bars[j]["high"] - bars[j-1]["close"]),
                       abs(bars[j]["low"] - bars[j-1]["close"])))
    return sum(trs) / len(trs) if trs else 0.0

def last_swing_low(bars, i):
    """Most recent confirmed swing low known at bar i (2-bar fractal)."""
    found = None
    for j in range(2, i - 1):
        if bars[j]["low"] < min([b["low"] for b in bars[j-2:j]] +
                                [b["low"] for b in bars[j+1:j+3]]):
            found = bars[j]["low"]
    return found

def plan_trade(entry, bars, i, equity, units=None, risk=None):
    """SMC invalidation stop under the last swing low, bounded to
    [0.75, 1.5] x ATR so the 1:4 target stays reachable; sized so a
    stop-out loses ~1% of equity."""
    a = atr(bars, i) or entry * 0.02
    swing = last_swing_low(bars, i)
    dist = entry - swing if swing is not None and swing < entry else 1.25 * a
    dist = clip(dist, STOP_MIN_ATR * a, STOP_MAX_ATR * a)
    if units is None:
        units = min((RISK_PER_TRADE if risk is None else risk) * equity / dist,
                    MAX_ASSET_WEIGHT * equity / entry)
    return {"entry": entry, "stop": entry - dist, "initial_dist": dist,
            "tp": entry + RR_TARGET * dist,
            "be_trigger": entry + BREAKEVEN_AT_R * dist,
            "units": units, "initial_units": units,
            "be_done": False, "tp1_done": False, "risk": units * dist}

def simulate_rr(aligned, common, tp_mode="smc14", smc_gate=None, breakeven=None,
                gate="smc", a_risk=0.005, aplus_risk=0.01):
    """Backtest discrete trades.
    tp_mode: 'smc14' SMC-confirmed entry, single 1:3 target, stop to
             breakeven at +1.5R (the live paper mode);
             'tp4' all out at 1:4, 'split' half at 1:3 + rest at 1:4,
             'tp3' all out at 1:3 (comparison modes).
    Entries fill at next bar's open; if stop and target are both touched
    in one daily bar, the stop is assumed hit first (conservative)."""
    if smc_gate is None:
        smc_gate = tp_mode == "smc14"
    if breakeven is None:
        breakeven = tp_mode == "smc14"
    closes = {s: [b["close"] for b in aligned[s]] for s in ASSETS}
    series_all = {s: strategy_scores(aligned[s]) for s in ASSETS}
    combo_gates = {"all3", "maj", "avg", "vp_ict", "vp_smc", "ict_smc",
                   "vp_maj", "tiered", "tiered_soft"}
    if gate == "ict" or gate in combo_gates:
        for s in ASSETS:
            series_all[s]["ict"] = ict_scores(aligned[s])
    if gate == "vp" or gate in combo_gates:
        for s in ASSETS:
            series_all[s]["vp"] = vp_vwap_scores(aligned[s])
    # Entry confirmation per bar: single gate, or combinations where each
    # method must individually confirm (all3 / pairs), a 2-of-3 majority,
    # VP plus one of SMC/ICT (vp_maj), or the average score.
    def _gate_pass(smc, ict, vp):
        if gate == "all3":
            return smc > 0 and ict > 0 and vp > 0
        if gate == "maj":
            return (smc > 0) + (ict > 0) + (vp > 0) >= 2
        if gate == "avg":
            return (smc + ict + vp) / 3 > 0
        if gate == "vp_ict":
            return vp > 0 and ict > 0
        if gate == "vp_smc":
            return vp > 0 and smc > 0
        if gate == "ict_smc":
            return ict > 0 and smc > 0
        if gate == "vp_maj":
            return vp > 0 and (smc > 0 or ict > 0)
        if gate == "tiered":     # A: one confirms, A+: both confirm
            return smc > 0 or ict > 0
        if gate == "tiered_soft":  # A only if the other is not strongly against
            return (smc > 0 and ict > -0.3) or (ict > 0 and smc > -0.3)
        return {"smc": smc, "ict": ict, "vp": vp}[gate] > SMC_ENTRY_MIN
    gate_ok = {}
    for s in ASSETS:
        smc_s = series_all[s]["smc"]
        ict_s = series_all[s].get("ict", [0.0] * len(common))
        vp_s = series_all[s].get("vp", [0.0] * len(common))
        gate_ok[s] = [_gate_pass(smc_s[i], ict_s[i], vp_s[i])
                      for i in range(len(common))]
    tier_at = {s: [2 if series_all[s]["smc"][i] > 0
                   and series_all[s].get("ict", [0] * len(common))[i] > 0
                   else 1 for i in range(len(common))] for s in ASSETS}
    cash, trades, pending = START_CASH, {s: None for s in ASSETS}, {}
    cooldown_until = {s: -1 for s in ASSETS}
    closed, curve, daily_rets = [], [], []
    peak, max_dd, halted, prev_equity = START_CASH, 0.0, False, START_CASH
    cost_rate = (FEE_BPS + SLIPPAGE_BPS) / 10_000

    def equity_at(prices):
        return cash + sum(trades[s]["units"] * prices[s]
                          for s in ASSETS if trades[s])

    def close_portion(sym, fraction, price, reason, date):
        nonlocal cash
        t = trades[sym]
        units_out = t["initial_units"] * fraction if fraction < 1 else t["units"]
        units_out = min(units_out, t["units"])
        cash += units_out * price - units_out * price * cost_rate
        r = (price - t["entry"]) / t["initial_dist"]
        t.setdefault("exits", []).append(
            {"date": date, "reason": reason, "price": price,
             "fraction": units_out / t["initial_units"], "r": r})
        t["units"] -= units_out
        if t["units"] <= 1e-12:
            t["total_r"] = sum(e["fraction"] * e["r"] for e in t["exits"])
            closed.append({"symbol": sym, **t})
            trades[sym] = None

    for i in range(70, len(common)):
        bars_i = {s: aligned[s][i] for s in ASSETS}
        # 1) pending entries fill at today's open
        for sym in list(pending):
            if halted:
                del pending[sym]
                continue
            entry = bars_i[sym]["open"]
            equity = equity_at({s: aligned[s][i]["open"] for s in ASSETS})
            tier = pending[sym] if isinstance(pending[sym], int) else 2
            risk = aplus_risk if tier == 2 else a_risk
            t = plan_trade(entry, aligned[sym], i - 1, equity,
                           risk=risk if gate in ("tiered", "tiered_soft") else None)
            t["tier"] = tier
            cash -= t["units"] * entry + t["units"] * entry * cost_rate
            t["opened"] = common[i]
            trades[sym] = t
            del pending[sym]
        # 2) intrabar stop / target exits (stop first if both touched)
        for sym in ASSETS:
            t = trades[sym]
            if not t:
                continue
            bar = bars_i[sym]
            if bar["low"] <= t["stop"]:
                fill = min(bar["open"], t["stop"])
                close_portion(sym, 1.0, fill, "stop", common[i])
                cooldown_until[sym] = i + STOP_COOLDOWN
                continue
            if breakeven and TRAIL_STEPS:
                for trigger_r, lock_r in TRAIL_STEPS:
                    if bar["high"] >= t["entry"] + trigger_r * t["initial_dist"]:
                        t["stop"] = max(t["stop"],
                                        t["entry"] + lock_r * t["initial_dist"])
            elif breakeven and not t["be_done"] and bar["high"] >= t["be_trigger"]:
                t["stop"] = t["entry"]
                t["be_done"] = True
            tp1_price = t["entry"] + 3.0 * t["initial_dist"]
            if tp_mode in ("split", "tp3") and not t["tp1_done"] \
                    and bar["high"] >= tp1_price:
                fill = max(bar["open"], tp1_price)
                if tp_mode == "tp3":
                    close_portion(sym, 1.0, fill, "tp1", common[i])
                    continue
                close_portion(sym, 0.5, fill, "tp1", common[i])
                if trades[sym]:
                    trades[sym]["tp1_done"] = True
                    trades[sym]["stop"] = trades[sym]["entry"]  # breakeven
            t = trades[sym]
            if t and bar["high"] >= t["tp"]:
                fill = max(bar["open"], t["tp"])
                close_portion(sym, 1.0, fill, "tp 1:4", common[i])
        # 3) mark to market, then signal exits / new entries at the close
        equity = equity_at({s: closes[s][i] for s in ASSETS})
        curve.append(equity)
        daily_rets.append(equity / prev_equity - 1)
        prev_equity = equity
        peak = max(peak, equity)
        max_dd = max(max_dd, 1 - equity / peak)
        if max_dd > MAX_DRAWDOWN_HALT:
            halted = True
        if i == len(common) - 1:
            break
        for sym in ASSETS:
            score = signal_at(series_all[sym], closes[sym], i)["score"]
            if trades[sym] and (score <= EXIT_SCORE or halted):
                close_portion(sym, 1.0, closes[sym][i],
                              "halt" if halted else "signal", common[i])
            elif (not trades[sym] and not halted and score >= ENTRY_SCORE
                    and i >= cooldown_until[sym]
                    and (not smc_gate
                         or gate_ok[sym][i])):
                pending[sym] = tier_at[sym][i]
    equity = equity_at({s: closes[s][-1] for s in ASSETS})
    days = len(daily_rets)
    ann = (equity / START_CASH) ** (252 / days) - 1 if days else 0
    vol = (stdev(daily_rets) or 0) * math.sqrt(252)
    wins = [t for t in closed if t["total_r"] > 0]
    return {"equity": equity, "total_return": equity / START_CASH - 1,
            "ann_return": ann, "sharpe": ann / vol if vol else 0,
            "max_drawdown": max_dd, "trades": len(closed),
            "open_trades": sum(1 for s in ASSETS if trades[s]),
            "win_rate": len(wins) / len(closed) if closed else 0,
            "avg_r": sum(t["total_r"] for t in closed) / len(closed) if closed else 0,
            "total_r": sum(t["total_r"] for t in closed),
            "closed": closed,
            "closed": closed, "halted": halted}

def backtest_rr(range_="2y"):
    print(f"Fetching {range_} of daily data...")
    data = {sym: fetch(sym, range_=range_) for sym in ASSETS}
    common = sorted(set.intersection(*[{b["date"] for b in bars} for bars in data.values()]))
    aligned = {sym: [{b["date"]: b for b in data[sym]}[d] for d in common]
               for sym in ASSETS}
    print(f"{len(common)} trading days: {common[0]} -> {common[-1]}\n")
    for mode, label, gate in [("smc14", "SMC + 1:4", "smc"),
                              ("smc14", "ICT + 1:4", "ict"),
                              ("smc14", "VP+VWAP + 1:4", "vp"),
                              ("smc14", "ALL 3 confirm + 1:4", "all3"),
                              ("smc14", "average mix + 1:4", "avg"),
                              ("tp4", "plain 1:4", "smc"),
                              ("split", "split 1:3 + 1:4", "smc")]:
        r = simulate_rr(aligned, common, mode, gate=gate)
        print(f"{label:<18} ${r['equity']:>9,.0f}  {r['total_return']:+.1%}  "
              f"Sharpe {r['sharpe']:.2f}  maxDD {r['max_drawdown']:.1%}  "
              f"trades {r['trades']}  win {r['win_rate']:.0%}  "
              f"avg {r['avg_r']:+.2f}R  total {r['total_r']:+.1f}R"
              f"{'  HALTED' if r['halted'] else ''}")
    return aligned, common

# ---------------------------------------------------------------- backtest
def backtest():
    print("Fetching 2 years of daily data...")
    data = {sym: fetch(sym) for sym in ASSETS}
    # Align on common dates
    common = sorted(set.intersection(*[{b["date"] for b in bars} for bars in data.values()]))
    aligned = {sym: [{b["date"]: b for b in data[sym]}[d] for d in common]
               for sym in ASSETS}
    closes = {sym: [b["close"] for b in aligned[sym]] for sym in ASSETS}
    series_all = {sym: strategy_scores(aligned[sym]) for sym in ASSETS}
    print(f"{len(common)} trading days: {common[0]} -> {common[-1]}\n")

    equity, peak, max_dd = START_CASH, START_CASH, 0.0
    curve, weights_prev = [], {s: 0.0 for s in ASSETS}
    daily_rets, halted = [], False
    warmup = 70
    for i in range(warmup, len(common) - 1):
        if halted:
            targets = {s: 0.0 for s in ASSETS}
        else:
            signals = {s: signal_at(series_all[s], closes[s], i) for s in ASSETS}
            targets = target_weights(signals)
        turnover = sum(abs(targets[s] - weights_prev[s]) for s in ASSETS)
        cost = turnover * (FEE_BPS + SLIPPAGE_BPS) / 10_000
        port_ret = -cost
        for s in ASSETS:
            port_ret += targets[s] * (closes[s][i+1] / closes[s][i] - 1)
        if port_ret < -DAILY_LOSS_LIMIT:
            port_ret = max(port_ret, -DAILY_LOSS_LIMIT - 0.01)  # stop roughly caps the day
        equity *= (1 + port_ret)
        daily_rets.append(port_ret)
        peak = max(peak, equity)
        max_dd = max(max_dd, 1 - equity / peak)
        if max_dd > MAX_DRAWDOWN_HALT:
            halted = True
        curve.append((common[i+1], round(equity, 2)))
        weights_prev = targets

    days = len(daily_rets)
    total_ret = equity / START_CASH - 1
    ann_ret = (equity / START_CASH) ** (252 / days) - 1 if days else 0
    ann_vol = (stdev(daily_rets) or 0) * math.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol else 0
    wins = sum(1 for r in daily_rets if r > 0)
    print(f"BACKTEST RESULT (paper, after {FEE_BPS+SLIPPAGE_BPS:.0f}bps costs)")
    print(f"  Start: ${START_CASH:,.0f}   End: ${equity:,.2f}   Total: {total_ret:+.1%}")
    print(f"  Annualised return: {ann_ret:+.1%}   Volatility: {ann_vol:.1%}   Sharpe: {sharpe:.2f}")
    print(f"  Max drawdown: {max_dd:.1%}   Positive days: {wins}/{days} ({wins/days:.0%})")
    if halted:
        print("  NOTE: drawdown halt triggered during the backtest.")
    print("\n  Buy-and-hold comparison (same period, no costs):")
    for s, name in ASSETS.items():
        bh = closes[s][-1] / closes[s][warmup] - 1
        print(f"    {name:<14} {bh:+.1%}")
    result = {"equity": round(equity, 2), "total_return": total_ret,
              "ann_return": ann_ret, "ann_vol": ann_vol, "sharpe": sharpe,
              "max_drawdown": max_dd, "days": days, "curve": curve[::5]}
    with open(os.path.join(HERE, "backtest_result.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result

# ---------------------------------------------------------------- paper trading
def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            return json.load(f)
    return {"cash": START_CASH, "positions": {s: 0.0 for s in ASSETS},
            "peak_equity": START_CASH, "started": datetime.now(timezone.utc).isoformat()}

def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)

def current_data():
    signals, prices, bars_by_sym = {}, {}, {}
    for sym in ASSETS:
        bars = fetch(sym, range_="1y")
        bars_by_sym[sym] = bars
        signals[sym] = combined_signal(bars)
        prices[sym] = bars[-1]["close"]
    return signals, prices, bars_by_sym

def current_signals():
    signals, prices, _ = current_data()
    return signals, prices

def show_signals(signals, prices, targets):
    for sym, name in ASSETS.items():
        s = signals[sym]
        direction = "LONG" if targets[sym] > 0.01 else "SHORT" if targets[sym] < -0.01 else "FLAT"
        print(f"{name:<14} ${prices[sym]:>10,.2f}  score {s['score']:+.2f}  "
              f"target {targets[sym]:+.0%} of equity  [{direction}]")
        st = s['strategies']
        print(f"               trend {st['trend']:+.2f} | momentum {st['momentum']:+.2f} "
              f"| breakout {st['breakout']:+.2f} | SMC {st['smc']:+.2f} "
              f"| volume {st['volume']:+.2f} | VWAP {st['vwap']:+.2f} "
              f"| ICT {s.get('ict', 0):+.2f} | VP+VWAP {s.get('vp', 0):+.2f} "
              f"| vol {s['vol']:.0%}")
        print("               weights " + " ".join(
            f"{k} {v:.0%}" for k, v in s['weights'].items()))

def paper_cycle_ensemble():
    """Original continuous-rebalance paper mode (kept for comparison)."""
    signals, prices = current_signals()
    targets = target_weights(signals)
    state = load_state()
    equity = state["cash"] + sum(state["positions"][s] * prices[s] for s in ASSETS)
    state["peak_equity"] = max(state["peak_equity"], equity)
    drawdown = 1 - equity / state["peak_equity"]
    print(f"Paper equity: ${equity:,.2f}  (started ${START_CASH:,.0f}, "
          f"{equity/START_CASH-1:+.1%}, drawdown {drawdown:.1%})")
    show_signals(signals, prices, targets)
    if drawdown > MAX_DRAWDOWN_HALT:
        print("DRAWDOWN HALT: flattening, no new positions.")
        targets = {s: 0.0 for s in ASSETS}
    now = datetime.now(timezone.utc).isoformat()
    for sym in ASSETS:
        target_value = targets[sym] * equity
        current_value = state["positions"][sym] * prices[sym]
        delta = target_value - current_value
        if abs(delta) < REBALANCE_BAND * equity:
            continue
        units = delta / prices[sym]
        cost = abs(delta) * (FEE_BPS + SLIPPAGE_BPS) / 10_000
        state["cash"] -= delta + cost
        state["positions"][sym] += units
        trade = {"time": now, "symbol": sym, "name": ASSETS[sym],
                 "side": "BUY" if delta > 0 else "SELL",
                 "value": round(delta, 2), "price": prices[sym], "cost": round(cost, 2)}
        with open(TRADES_FILE, "a") as f:
            f.write(json.dumps(trade) + "\n")
        print(f"  PAPER {trade['side']} {ASSETS[sym]} ${abs(delta):,.2f} @ ${prices[sym]:,.2f}")
    save_state(state)
    return state


def mtf_signals():
    """Latest SMC/ICT/combined readings on the MTF timeframes."""
    out, bars_entry, prices = {}, {}, {}
    for sym in ASSETS:
        out[sym] = {}
        for tf in MTF_TFS:
            bars = fetch(sym, range_="60d", interval=tf)
            series = strategy_scores(bars)
            closes = [b["close"] for b in bars]
            sig = signal_at(series, closes, len(bars) - 1)
            out[sym][tf] = {"score": sig["score"],
                            "smc": series["smc"][-1],
                            "ict": ict_scores(bars)[-1]}
            if tf == MTF_ENTRY_TF:
                bars_entry[sym] = bars
                prices[sym] = bars[-1]["close"]
    return out, bars_entry, prices

def paper_cycle_mtf():
    """Paper trading, MTF mix: entry on the entry timeframe only when
    SMC and ICT confirm on every timeframe in the mix and the entry
    timeframe combined score is strong. 1% risk, BE at +1.5R, 1:3."""
    mtf, bars_by_sym, prices = mtf_signals()
    state = load_state()
    cost_rate = (FEE_BPS + SLIPPAGE_BPS) / 10_000
    equity = state["cash"] + sum(state["positions"][s] * prices[s] for s in ASSETS)
    state["peak_equity"] = max(state["peak_equity"], equity)
    drawdown = 1 - equity / state["peak_equity"]
    halted = drawdown > MAX_DRAWDOWN_HALT
    print(f"Paper equity: ${equity:,.2f}  (started ${START_CASH:,.0f}, "
          f"{equity/START_CASH-1:+.1%}, drawdown {drawdown:.1%})  "
          f"[{' OR '.join(MTF_TFS) if MTF_CONFIRM == 'any' else '/' .join(MTF_TFS)} "
          f"confirm, {MTF_ENTRY_TF} entry]")
    for sym, name in ASSETS.items():
        parts = " | ".join(
            f"{tf} score {mtf[sym][tf]['score']:+.2f} SMC {mtf[sym][tf]['smc']:+.2f} "
            f"ICT {mtf[sym][tf]['ict']:+.2f}" for tf in MTF_TFS)
        print(f"{name:<14} ${prices[sym]:>10,.2f}  {parts}")
    if halted:
        print("DRAWDOWN HALT: closing trades, no new entries.")

    def log(sym, side, value, price, reason):
        trade = {"time": datetime.now(timezone.utc).isoformat(), "symbol": sym,
                 "name": ASSETS[sym], "side": side, "value": round(value, 2),
                 "price": price, "cost": round(abs(value) * cost_rate, 2),
                 "reason": reason}
        with open(TRADES_FILE, "a") as f:
            f.write(json.dumps(trade) + "\n")
        print(f"  PAPER {side} {ASSETS[sym]} ${abs(value):,.2f} @ ${price:,.2f} ({reason})")

    state.setdefault("trades", {})
    state.setdefault("cooldowns", {})
    for sym in ASSETS:
        bars = bars_by_sym[sym]
        t = state["trades"].get(sym)
        if t:
            if "last_checked_t" not in t:
                t["last_checked_t"] = bars[-1]["t"]
            for bar in [b for b in bars if b["t"] > t["last_checked_t"]]:
                if bar["low"] <= t["stop"]:
                    fill = min(bar["open"], t["stop"])
                    value = t["units"] * fill
                    state["cash"] += value - value * cost_rate
                    log(sym, "SELL", -value, fill, "stop")
                    state["cooldowns"][sym] = bar["t"]
                    t = None
                    break
                for trigger_r, lock_r in TRAIL_STEPS:
                    if bar["high"] >= t["entry"] + trigger_r * t["initial_dist"]:
                        new_stop = t["entry"] + lock_r * t["initial_dist"]
                        if new_stop > t["stop"]:
                            t["stop"] = new_stop
                            print(f"  {ASSETS[sym]} +{trigger_r}R: stop moved to "
                                  f"{lock_r:+.1f}R (${new_stop:,.2f})")
                if t and bar["high"] >= t["tp"]:
                    fill = max(bar["open"], t["tp"])
                    value = t["units"] * fill
                    state["cash"] += value - value * cost_rate
                    log(sym, "SELL", -value, fill, "tp 1:3")
                    t = None
                    break
                t["last_checked_t"] = bar["t"]
            if t:
                t["last_checked_t"] = bars[-1]["t"]
                if halted or mtf[sym][MTF_ENTRY_TF]["score"] <= EXIT_SCORE:
                    value = t["units"] * prices[sym]
                    state["cash"] += value - value * cost_rate
                    log(sym, "SELL", -value, prices[sym],
                        "halt" if halted else "signal exit")
                    t = None
            if t:
                state["trades"][sym] = t
            else:
                state["trades"].pop(sym, None)
        if sym not in state["trades"] and not halted:
            cooled = True
            if sym in state["cooldowns"]:
                after = [b for b in bars if b["t"] > state["cooldowns"][sym]]
                cooled = len(after) >= 20
            if MTF_CONFIRM == "any":
                confirmed = any(mtf[sym][tf]["score"] >= ENTRY_SCORE
                                and mtf[sym][tf]["smc"] > 0
                                and mtf[sym][tf]["ict"] > 0 for tf in MTF_TFS)
            else:
                confirmed = (all(mtf[sym][tf]["smc"] > 0 and mtf[sym][tf]["ict"] > 0
                                 for tf in MTF_TFS)
                             and mtf[sym][MTF_ENTRY_TF]["score"] >= ENTRY_SCORE)
            if cooled and confirmed:
                t = plan_trade(prices[sym], bars, len(bars) - 1, equity)
                value = t["units"] * prices[sym]
                state["cash"] -= value + value * cost_rate
                t["opened"] = bars[-1]["date"]
                t["last_checked"] = bars[-1]["date"]
                t["last_checked_t"] = bars[-1]["t"]
                state["trades"][sym] = t
                log(sym, "BUY", value, prices[sym],
                    f"MTF {'/'.join(MTF_TFS)} entry, stop ${t['stop']:,.2f} TP ${t['tp']:,.2f} (1:3)")
    for sym in ASSETS:
        state["positions"][sym] = state["trades"].get(sym, {}).get("units", 0.0)
    for sym, t in state["trades"].items():
        progress = (prices[sym] - t["entry"]) / t["initial_dist"]
        print(f"  OPEN {ASSETS[sym]}: entry ${t['entry']:,.2f} stop ${t['stop']:,.2f} "
              f"TP ${t['tp']:,.2f} (1:3) | now {progress:+.2f}R | "
              f"risk ${t['risk']:,.0f} ({t['risk']/equity:.1%} of equity)")
    save_state(state)
    return state

def _tf_reading(sym, tf, range_):
    bars = fetch(sym, range_=range_, interval=tf)
    series = strategy_scores(bars)
    closes = [b["close"] for b in bars]
    sig = signal_at(series, closes, len(bars) - 1)
    return bars, {"score": sig["score"], "smc": series["smc"][-1],
                  "ict": ict_scores(bars)[-1]}

def slot_signals():
    """Latest readings per live pair per slot (entry TF + confirm TF)."""
    out, bars_by_key, prices = {}, {}, {}
    for sym in LIVE_ASSETS:
        out[sym] = {}
        for slot, cfg in SLOTS.items():
            bars, reading = _tf_reading(sym, cfg["entry_tf"], cfg["range"])
            entry = {"entry": reading}
            if cfg["confirm_tf"]:
                _, entry["confirm"] = _tf_reading(sym, cfg["confirm_tf"], "60d")
            out[sym][slot] = entry
            bars_by_key[(sym, slot)] = bars
            prices[sym] = bars[-1]["close"]  # intraday slot fetched last = freshest
    return out, bars_by_key, prices

def _slot_confirmed(slot, entry):
    cfg = SLOTS[slot]
    e = entry["entry"]
    if not (e["score"] >= cfg["entry_score"] and e["smc"] > 0 and e["ict"] > 0):
        return False
    if cfg["confirm_tf"]:
        c = entry["confirm"]
        return c["score"] >= cfg["entry_score"] and c["smc"] > 0 and c["ict"] > 0
    return True

def show_slot_signals(slots, prices):
    for sym, name in LIVE_ASSETS.items():
        print(f"{name:<14} ${prices[sym]:>10,.2f}")
        for slot, cfg in SLOTS.items():
            e = slots[sym][slot]["entry"]
            line = (f"  {slot:<9} {cfg['entry_tf']} score {e['score']:+.2f} "
                    f"SMC {e['smc']:+.2f} ICT {e['ict']:+.2f} "
                    f"(need >={cfg['entry_score']})")
            if cfg["confirm_tf"]:
                c = slots[sym][slot]["confirm"]
                line += (f" | {cfg['confirm_tf']} confirm score {c['score']:+.2f} "
                         f"SMC {c['smc']:+.2f} ICT {c['ict']:+.2f}")
            line += "  -> ENTRY" if _slot_confirmed(slot, slots[sym][slot]) else "  -> no entry"
            print(line)

def paper_cycle_slots():
    """Duke's two-slot paper mode (2026-12-26), gold + Nasdaq only.
    Daily slot (score>=0.35) and 15m-entry/30m-confirm slot (>=0.5)
    hold separate positions per pair, keyed 'SYM|slot' in state.
    Each: SMC+ICT confirm, 1:3, stepped trail, exit score<=0, 1% risk."""
    slots, bars_by_key, prices = slot_signals()
    state = load_state()
    cost_rate = (FEE_BPS + SLIPPAGE_BPS) / 10_000
    state.setdefault("trades", {})
    state.setdefault("cooldowns", {})
    state.setdefault("positions", {})
    for s in ASSETS:
        state["positions"].setdefault(s, 0.0)
    # Migrate legacy single-trade keys (SYM) to the daily slot.
    for sym in list(state["trades"]):
        if "|" not in sym:
            state["trades"][f"{sym}|daily"] = state["trades"].pop(sym)
    equity = state["cash"] + sum(
        t["units"] * prices[key.split("|")[0]]
        for key, t in state["trades"].items() if key.split("|")[0] in prices)
    state["peak_equity"] = max(state["peak_equity"], equity)
    drawdown = 1 - equity / state["peak_equity"]
    halted = drawdown > MAX_DRAWDOWN_HALT
    print(f"Paper equity: ${equity:,.2f}  (started ${START_CASH:,.0f}, "
          f"{equity/START_CASH-1:+.1%}, drawdown {drawdown:.1%})  "
          f"[two slots: daily + 15m/30m-confirm, gold+Nasdaq, oil dropped]")
    show_slot_signals(slots, prices)
    if halted:
        print("DRAWDOWN HALT: closing trades, no new entries.")

    def log(sym, slot, side, value, price, reason):
        trade = {"time": datetime.now(timezone.utc).isoformat(), "symbol": sym,
                 "name": LIVE_ASSETS[sym], "slot": slot, "side": side,
                 "value": round(value, 2), "price": price,
                 "cost": round(abs(value) * cost_rate, 2), "reason": reason}
        with open(TRADES_FILE, "a") as f:
            f.write(json.dumps(trade) + "\n")
        print(f"  PAPER {side} {LIVE_ASSETS[sym]} [{slot}] "
              f"${abs(value):,.2f} @ ${price:,.2f} ({reason})")

    for sym in LIVE_ASSETS:
        for slot, cfg in SLOTS.items():
            key = f"{sym}|{slot}"
            bars = bars_by_key[(sym, slot)]
            price = bars[-1]["close"]
            t = state["trades"].get(key)
            if t:
                if "last_checked_t" not in t:
                    t["last_checked_t"] = bars[-1]["t"]
                for bar in [b for b in bars if b["t"] > t["last_checked_t"]]:
                    if bar["low"] <= t["stop"]:
                        fill = min(bar["open"], t["stop"])
                        value = t["units"] * fill
                        state["cash"] += value - value * cost_rate
                        log(sym, slot, "SELL", -value, fill, "stop")
                        state["cooldowns"][key] = bar["t"]
                        t = None
                        break
                    for trigger_r, lock_r in TRAIL_STEPS:
                        if bar["high"] >= t["entry"] + trigger_r * t["initial_dist"]:
                            new_stop = t["entry"] + lock_r * t["initial_dist"]
                            if new_stop > t["stop"]:
                                t["stop"] = new_stop
                                print(f"  {LIVE_ASSETS[sym]} [{slot}] +{trigger_r}R: "
                                      f"stop moved to {lock_r:+.1f}R (${new_stop:,.2f})")
                    if t and bar["high"] >= t["tp"]:
                        fill = max(bar["open"], t["tp"])
                        value = t["units"] * fill
                        state["cash"] += value - value * cost_rate
                        log(sym, slot, "SELL", -value, fill, "tp 1:3")
                        t = None
                        break
                    t["last_checked_t"] = bar["t"]
                if t:
                    t["last_checked_t"] = bars[-1]["t"]
                    if halted or slots[sym][slot]["entry"]["score"] <= EXIT_SCORE:
                        value = t["units"] * price
                        state["cash"] += value - value * cost_rate
                        log(sym, slot, "SELL", -value, price,
                            "halt" if halted else "signal exit")
                        t = None
                if t:
                    state["trades"][key] = t
                else:
                    state["trades"].pop(key, None)
            if key not in state["trades"] and not halted:
                cooled = True
                if key in state["cooldowns"]:
                    after = [b for b in bars if b["t"] > state["cooldowns"][key]]
                    cooled = len(after) >= STOP_COOLDOWN
                if cooled and _slot_confirmed(slot, slots[sym][slot]):
                    t = plan_trade(price, bars, len(bars) - 1, equity)
                    value = t["units"] * price
                    state["cash"] -= value + value * cost_rate
                    t["opened"] = bars[-1]["date"]
                    t["last_checked"] = bars[-1]["date"]
                    t["last_checked_t"] = bars[-1]["t"]
                    t["slot"] = slot
                    state["trades"][key] = t
                    log(sym, slot, "BUY", value, price,
                        f"{slot} entry, stop ${t['stop']:,.2f} TP ${t['tp']:,.2f} (1:3)")
    for sym in ASSETS:
        state["positions"][sym] = sum(
            t["units"] for key, t in state["trades"].items()
            if key.split("|")[0] == sym)
    for key, t in state["trades"].items():
        sym, slot = key.split("|")
        price = bars_by_key[(sym, slot)][-1]["close"]
        progress = (price - t["entry"]) / t["initial_dist"]
        print(f"  OPEN {LIVE_ASSETS[sym]} [{slot}]: entry ${t['entry']:,.2f} "
              f"stop ${t['stop']:,.2f} TP ${t['tp']:,.2f} (1:3) | "
              f"now {progress:+.2f}R | risk ${t['risk']:,.0f} "
              f"({t['risk']/equity:.1%} of equity)")
    if not state["trades"]:
        print("  No open positions.")
    save_state(state)
    return state

def paper_cycle():
    """Paper trading, SMC + ICT + 1:3: enter only when the combined
    score is strong AND SMC and ICT each individually confirm (both
    scores > 0), stop under the swing
    low (ATR-bounded), single 1:3 target, stop to breakeven at +1.5R,
    early exit if the score collapses. Each trade risks ~1% of equity."""
    if TIMEFRAME_MODE == "two_slot":
        return paper_cycle_slots()
    if TIMEFRAME_MODE.startswith("mtf"):
        return paper_cycle_mtf()
    signals, prices, bars_by_sym = current_data()
    state = load_state()
    cost_rate = (FEE_BPS + SLIPPAGE_BPS) / 10_000
    equity = state["cash"] + sum(state["positions"][s] * prices[s] for s in ASSETS)
    state["peak_equity"] = max(state["peak_equity"], equity)
    drawdown = 1 - equity / state["peak_equity"]
    halted = drawdown > MAX_DRAWDOWN_HALT
    print(f"Paper equity: ${equity:,.2f}  (started ${START_CASH:,.0f}, "
          f"{equity/START_CASH-1:+.1%}, drawdown {drawdown:.1%})")
    show_signals(signals, prices, target_weights(signals))
    if halted:
        print("DRAWDOWN HALT: closing trades, no new entries.")

    def log(sym, side, value, price, reason):
        trade = {"time": datetime.now(timezone.utc).isoformat(), "symbol": sym,
                 "name": ASSETS[sym], "side": side, "value": round(value, 2),
                 "price": price, "cost": round(abs(value) * cost_rate, 2),
                 "reason": reason}
        with open(TRADES_FILE, "a") as f:
            f.write(json.dumps(trade) + "\n")
        print(f"  PAPER {side} {ASSETS[sym]} ${abs(value):,.2f} @ ${price:,.2f} ({reason})")

    # Migrate a pre-RR position into a managed trade at its current size.
    if "trades" not in state:
        state["trades"] = {}
        for sym in ASSETS:
            units = state["positions"][sym]
            if units > 0:
                bars = bars_by_sym[sym]
                t = plan_trade(prices[sym], bars, len(bars) - 1, equity, units=units)
                t["opened"] = bars[-1]["date"]
                t["last_checked"] = bars[-1]["date"]
                state["trades"][sym] = t
                print(f"  Converted {ASSETS[sym]} position to an SMC 1:4 trade: "
                      f"entry ${t['entry']:,.2f} stop ${t['stop']:,.2f} "
                      f"TP ${t['tp']:,.2f}")
    state.setdefault("cooldowns", {})
    for sym, t in state["trades"].items():
        if "tp" not in t and "tp2" in t:
            t["tp"] = t.pop("tp2")
            t.pop("tp1", None)
            t["be_trigger"] = t["entry"] + BREAKEVEN_AT_R * t["initial_dist"]
            t["be_done"] = bool(t.get("tp1_done"))
            print(f"  Converted {ASSETS[sym]} to SMC 1:4: stop ${t['stop']:,.2f} "
                  f"breakeven at ${t['be_trigger']:,.2f} TP ${t['tp']:,.2f}")

    for sym in ASSETS:
        bars = bars_by_sym[sym]
        t = state["trades"].get(sym)
        if t:
            for bar in [b for b in bars if b["date"] > t["last_checked"]]:
                if bar["low"] <= t["stop"]:
                    fill = min(bar["open"], t["stop"])
                    value = t["units"] * fill
                    state["cash"] += value - value * cost_rate
                    log(sym, "SELL", -value, fill, "stop")
                    state["cooldowns"][sym] = bar["date"]
                    t = None
                    break
                for trigger_r, lock_r in TRAIL_STEPS:
                    if bar["high"] >= t["entry"] + trigger_r * t["initial_dist"]:
                        new_stop = t["entry"] + lock_r * t["initial_dist"]
                        if new_stop > t["stop"]:
                            t["stop"] = new_stop
                            print(f"  {ASSETS[sym]} +{trigger_r}R: stop moved to "
                                  f"{lock_r:+.1f}R (${new_stop:,.2f})")
                if t and bar["high"] >= t["tp"]:
                    fill = max(bar["open"], t["tp"])
                    value = t["units"] * fill
                    state["cash"] += value - value * cost_rate
                    log(sym, "SELL", -value, fill, "tp 1:3")
                    t = None
                    break
                t["last_checked"] = bar["date"]
            if t:
                t["last_checked"] = bars[-1]["date"]
                if halted or signals[sym]["score"] <= EXIT_SCORE:
                    value = t["units"] * prices[sym]
                    state["cash"] += value - value * cost_rate
                    log(sym, "SELL", -value, prices[sym],
                        "halt" if halted else "signal exit")
                    t = None
            if t:
                state["trades"][sym] = t
            else:
                state["trades"].pop(sym, None)
        if sym not in state["trades"] and not halted:
            cooled = True
            if sym in state["cooldowns"]:
                after = [b for b in bars if b["date"] > state["cooldowns"][sym]]
                cooled = len(after) >= STOP_COOLDOWN
            if (cooled and signals[sym]["score"] >= ENTRY_SCORE
                    and signals[sym]["strategies"]["smc"] > 0
                    and signals[sym].get("ict", 0) > 0):
                t = plan_trade(prices[sym], bars, len(bars) - 1, equity)
                value = t["units"] * prices[sym]
                state["cash"] -= value + value * cost_rate
                t["opened"] = bars[-1]["date"]
                t["last_checked"] = bars[-1]["date"]
                state["trades"][sym] = t
                log(sym, "BUY", value, prices[sym],
                    f"SMC+ICT entry, stop ${t['stop']:,.2f} TP ${t['tp']:,.2f} (1:3)")

    for sym in ASSETS:
        state["positions"][sym] = state["trades"].get(sym, {}).get("units", 0.0)
    for sym, t in state["trades"].items():
        progress = (prices[sym] - t["entry"]) / t["initial_dist"]
        print(f"  OPEN {ASSETS[sym]}: entry ${t['entry']:,.2f} stop ${t['stop']:,.2f} "
              f"TP ${t["tp"]:,.2f} (1:3) | now {progress:+.2f}R | "
              f"risk ${t['risk']:,.0f} ({t['risk']/equity:.1%} of equity)")
    save_state(state)
    return state

def report():
    state = load_state()
    _, prices = current_signals()
    equity = state["cash"] + sum(state["positions"][s] * prices[s] for s in ASSETS)
    print(f"Paper account: ${equity:,.2f} ({equity/START_CASH-1:+.1%} since {state['started'][:10]})")
    print(f"Cash: ${state['cash']:,.2f}")
    for s, name in ASSETS.items():
        val = state["positions"][s] * prices[s]
        print(f"  {name:<14} ${val:>10,.2f}  ({val/equity:+.0%} of equity)")
    trades = []
    if os.path.exists(TRADES_FILE):
        trades = [json.loads(l) for l in open(TRADES_FILE) if l.strip()]
    print(f"Paper trades so far: {len(trades)}")
    # Simple dashboard
    rows = "".join(f"<tr><td>{t['time'][:16]}</td><td>{t['side']}</td><td>{t['name']}</td>"
                   f"<td>${abs(t['value']):,.2f}</td><td>${t['price']:,.2f}</td></tr>"
                   for t in trades[-25:][::-1])
    html = f"""<!doctype html><meta charset=utf-8><title>Paper Trading Bot</title>
<body style="font-family:system-ui;max-width:720px;margin:40px auto;padding:0 16px">
<h1>Gold / Oil / Nasdaq — Paper Bot</h1>
<p style="font-size:28px"><b>${equity:,.2f}</b> <span>({equity/START_CASH-1:+.1%})</span></p>
<p>Paper money only. Started {state['started'][:10]} with ${START_CASH:,.0f}.</p>
<table border=1 cellspacing=0 cellpadding=6 style="border-collapse:collapse">
<tr><th>Time (UTC)</th><th>Side</th><th>Market</th><th>Value</th><th>Price</th></tr>{rows}</table>
</body>"""
    path = os.path.join(HERE, "dashboard.html")
    with open(path, "w") as f:
        f.write(html)
    print(f"Dashboard: {path}")

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "signal"
    if cmd == "backtest":
        backtest()
    elif cmd == "backtest-rr":
        backtest_rr(sys.argv[2] if len(sys.argv) > 2 else "2y")
    elif cmd == "signal":
        if TIMEFRAME_MODE == "two_slot":
            slots, _, prices = slot_signals()
            show_slot_signals(slots, prices)
        else:
            signals, prices = current_signals()
            show_signals(signals, prices, target_weights(signals))
    elif cmd == "paper":
        paper_cycle()
    elif cmd == "paper-ensemble":
        paper_cycle_ensemble()
    elif cmd == "run":
        while True:
            try:
                paper_cycle()
            except Exception as e:
                print("cycle error:", e)
            time.sleep(3600)
    elif cmd == "report":
        report()
    else:
        print(__doc__)
