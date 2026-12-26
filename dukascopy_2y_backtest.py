#!/usr/bin/env python3
"""Backtest Duke's live 5m stepped-trail logic on Dukascopy 2y CSVs (VPS).

Exact bot.simulate_rr(tp_mode="tp3", breakeven=True, gate="ict_smc"):
combined score >= ENTRY_SCORE (0.5), SMC>0 and ICT>0, 1:3 target,
stepped trail (+1R -> -0.5R, +2R -> +0.5R), early exit score<=0,
~1% risk (capped 50% notional), long/flat, next-bar-open fills,
stop-first if stop+target in same bar, 15% DD halt, 5-bar cooldown.
Costs: bot default 5bp/side (2 fee + 3 slippage) on bid bars.
Variant: cost_rate set to half the mean observed bid/ask spread per side
(approx. buy ask / sell bid), no extra slippage.

Speed-only monkeypatches (identical results):
- vp_vwap_scores -> zeros (gate ict_smc never reads vp)
- signal_at -> precomputed combined scores via prefix sums, replicating
  learn_weights' 60-bar lookback on the 70-bar truncation exactly
- last_swing_low -> precomputed array (original is O(n) per entry)
"""
import csv, glob, json, math, os, statistics, sys, time
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bot

DATA = os.environ.get("CHART_DATA", "/root/chart_data")
PAIRS = {"GC=F": "xauusd", "CL=F": "usoil", "NQ=F": "nas100"}


def load(pair, side="bid"):
    path = sorted(glob.glob(f"{DATA}/{pair}/{pair}-m5-{side}-*.csv"))[-1]
    bars = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            ts = int(row["timestamp"])
            bars[ts] = {"date": datetime.fromtimestamp(
                            ts / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M"),
                        "open": float(row["open"]), "high": float(row["high"]),
                        "low": float(row["low"]), "close": float(row["close"]),
                        "volume": float(row["volume"])}
    return bars


def spread_bps(pair):
    bid, ask = load(pair, "bid"), load(pair, "ask")
    vals = [(ask[t]["close"] - bid[t]["close"]) / bid[t]["close"] * 1e4
            for t in bid if t in ask and bid[t]["close"] > 0]
    return {"mean_bps": statistics.mean(vals),
            "median_bps": statistics.median(vals), "n": len(vals)}


# --- exact-result speed patches ---
bot.vp_vwap_scores = lambda bars, lookback=60: [0.0] * len(bars)

_sig_cache = {}
def fast_signal_at(series, closes, i):
    key = id(series)
    if key not in _sig_cache:
        base = [k for k in ("trend", "momentum", "breakout", "smc",
                            "volume", "vwap") if k in series]
        n = len(closes)
        rets = [0.0] + [closes[j] / closes[j-1] - 1 for j in range(1, n)]
        prefix = {}
        for k in base:
            p, tot = [0.0], 0.0
            for j in range(n):
                tot += (series[k][j-1] * rets[j]) if j else 0.0
                p.append(tot)
            prefix[k] = p
        scores = []
        for idx in range(n):
            # learn_weights on truncated series[start:idx+1], start=idx-69,
            # lookback 60: raw = sum scores[t-1]*rets[t], t in [idx-59, idx]
            lo = max(1, idx - 59)
            raw = {k: prefix[k][idx + 1] - prefix[k][lo] for k in base}
            mn = min(raw.values())
            shifted = {k: (v - mn) + 0.01 for k, v in raw.items()}
            total = sum(shifted.values())
            weights = {k: 0.10 + 0.60 * (v / total) for k, v in shifted.items()}
            s = sum(weights.values())
            scores.append(bot.clip(sum(weights[k] / s * series[k][idx]
                                       for k in base)))
        _sig_cache[key] = (series, scores)  # keep ref: id() reuse guard
    return {"score": _sig_cache[key][1][i]}
bot.signal_at = fast_signal_at

_swing_cache = {}
def fast_last_swing_low(bars, i):
    key = id(bars)
    if key not in _swing_cache:
        lows = [b["low"] for b in bars]
        out, found = [None] * len(bars), None
        # original: last fractal j in range(2, i-1) i.e. j <= i-2
        fractal = {}
        for j in range(2, len(bars) - 2):
            if lows[j] < min(lows[j-2:j] + lows[j+1:j+3]):
                fractal[j] = lows[j]
        for idx in range(len(bars)):
            if idx - 2 in fractal:
                found = fractal[idx - 2]
            out[idx] = found
        _swing_cache[key] = (bars, out)
    return _swing_cache[key][1][i]
bot.last_swing_low = fast_last_swing_low


def summarise(r, common, label):
    closed = r["closed"]
    days = (datetime.strptime(common[-1], "%Y-%m-%d %H:%M")
            - datetime.strptime(common[0], "%Y-%m-%d %H:%M")).days or 1
    out = {"label": label, "bars": len(common), "from": common[0],
           "to": common[-1], "calendar_days": days,
           "total_return": r["total_return"], "equity": r["equity"],
           "max_drawdown": r["max_drawdown"], "halted": r["halted"],
           "trades": r["trades"], "trades_per_day": r["trades"] / days,
           "win_rate": r["win_rate"], "avg_r": r["avg_r"],
           "total_r": r["total_r"], "open_trades": r["open_trades"]}
    by_year, by_pair = {}, {}
    for t in closed:
        y = t["opened"][:4]
        for bucket, k in ((by_year, y), (by_pair, t["symbol"])):
            b = bucket.setdefault(k, {"trades": 0, "wins": 0, "total_r": 0.0})
            b["trades"] += 1
            b["wins"] += t["total_r"] > 0
            b["total_r"] += t["total_r"]
    for bucket in (by_year, by_pair):
        for b in bucket.values():
            b["win_rate"] = b["wins"] / b["trades"] if b["trades"] else 0
            b["avg_r"] = b["total_r"] / b["trades"] if b["trades"] else 0
    out["by_year"], out["by_pair"] = by_year, by_pair
    print(f"{label}: return {out['total_return']:+.2%} equity ${out['equity']:,.0f} "
          f"DD {out['max_drawdown']:.2%} halted={out['halted']} "
          f"trades {out['trades']} ({out['trades_per_day']:.2f}/day) "
          f"win {out['win_rate']:.1%} avgR {out['avg_r']:+.3f} "
          f"totalR {out['total_r']:+.1f}", flush=True)
    print("  by_year", json.dumps(by_year), flush=True)
    print("  by_pair", json.dumps(by_pair), flush=True)
    return out


def main():
    t0 = time.time()
    raw = {sym: load(pair) for sym, pair in PAIRS.items()}
    for sym, bars in raw.items():
        print(sym, PAIRS[sym], len(bars), "m5 bid bars", flush=True)
    common_ts = sorted(set.intersection(*[set(b) for b in raw.values()]))
    aligned = {s: [raw[s][t] for t in common_ts] for s in PAIRS}
    common = [aligned["GC=F"][i]["date"] for i in range(len(common_ts))]
    print("common bars", len(common), common[0], "->", common[-1], flush=True)

    spreads = {PAIRS[s]: spread_bps(PAIRS[s]) for s in PAIRS}
    print("spreads bps", json.dumps(spreads), flush=True)

    results = {"spreads_bps": spreads, "config": {
        "entry_score": bot.ENTRY_SCORE, "gate": "ict_smc", "tp": "1:3",
        "trail_steps": bot.TRAIL_STEPS, "risk_per_trade": bot.RISK_PER_TRADE,
        "cost_bps_per_side": bot.FEE_BPS + bot.SLIPPAGE_BPS,
        "bars": "m5 bid, common timestamps across 3 pairs"}}

    r = bot.simulate_rr(aligned, common, "tp3", smc_gate=True,
                        breakeven=True, gate="ict_smc")
    results["combined_5bp"] = summarise(r, common, "COMBINED 5bp/side")

    # per-pair standalone ($10k each)
    all_assets = dict(bot.ASSETS)
    for sym in PAIRS:
        bot.ASSETS = {sym: all_assets[sym]}
        # single-pair alignment on its own timestamps
        ts = sorted(raw[sym])
        al = {sym: [raw[sym][t] for t in ts]}
        cm = [b["date"] for b in al[sym]]
        r = bot.simulate_rr(al, cm, "tp3", smc_gate=True,
                            breakeven=True, gate="ict_smc")
        results[f"pair_{PAIRS[sym]}_5bp"] = summarise(
            r, cm, f"{PAIRS[sym].upper()} standalone 5bp/side")
    bot.ASSETS = all_assets

    # diagnostic: same logic, 15% DD halt disabled, to see full 2y / 2026
    bot.MAX_DRAWDOWN_HALT = 9.0
    r = bot.simulate_rr(aligned, common, "tp3", smc_gate=True,
                        breakeven=True, gate="ict_smc")
    results["combined_5bp_no_halt"] = summarise(
        r, common, "COMBINED 5bp/side NO-HALT (diagnostic)")
    bot.MAX_DRAWDOWN_HALT = 0.15

    # spread-cost variant: mean spread/2 per side, combined
    mean_spread = statistics.mean(s["mean_bps"] for s in spreads.values())
    bot.FEE_BPS, bot.SLIPPAGE_BPS = mean_spread / 2, 0.0
    r = bot.simulate_rr(aligned, common, "tp3", smc_gate=True,
                        breakeven=True, gate="ict_smc")
    results["combined_spread_cost"] = summarise(
        r, common, f"COMBINED spread-cost {mean_spread/2:.2f}bp/side")
    results["combined_spread_cost"]["mean_spread_bps"] = mean_spread

    results["runtime_s"] = round(time.time() - t0, 1)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "dukascopy_2y_result.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=1)
    print("wrote", out, "runtime", results["runtime_s"], "s", flush=True)


if __name__ == "__main__":
    main()
