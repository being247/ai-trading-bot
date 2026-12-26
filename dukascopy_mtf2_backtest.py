#!/usr/bin/env python3
"""Duke's NEW two-slot multi-timeframe logic on Dukascopy 2y data (VPS).

Interpretation: TWO independent entry slots per pair, can be open at once.
  Slot HTF: confirmed on BOTH 30m and 1h (combined score >= 0.5 on each,
            SMC > 0 and ICT > 0 on each), executed/managed on 30m bars.
  Slot LTF: confirmed on BOTH 5m and 15m (same thresholds),
            executed/managed on 5m bars.
Each slot: long/flat, max one open trade per slot per pair, 1:3 target,
stepped trail (+1R stop -> -0.5R, +2R stop -> +0.5R), early exit when
entry-TF combined score <= 0, stop under swing low bounded 0.75-1.5xATR
(bot.plan_trade mechanics), 5-bar (entry-TF) cooldown after a stop-out,
next-entry-bar-open fills, stop-first if stop+target in same entry bar.
Shared $10k equity, 15% max-DD halt (closes all, no new entries).
Risk variants: 1% per slot and 0.5% per slot. Sizing capped at 50% of
equity notional per slot (bot.MAX_ASSET_WEIGHT), as in simulate_rr.
Costs: real mean half-spread per side, per pair, measured on the slot's
execution TF (m5 for LTF, m30 for HTF); plus a zero-cost diagnostic.
No lookahead: confirm-TF score is from the last confirm bar CLOSED by the
entry bar's close. Scores are bot.strategy_scores + bot.ict_scores with
the adaptive-weight combined score replicated exactly (prefix-sum version
of bot.signal_at, as in dukascopy_2y_backtest.py). Warmup 70 bars on both
entry and confirm TFs. Timeline: common m5 timestamps across the 3 pairs
(HTF bars processed at their close within that timeline; HTF positions
marked on m5 closes for equity/DD).
"""
import bisect, csv, glob, json, math, os, statistics, sys, time
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bot

DATA = os.environ.get("CHART_DATA", "/root/chart_data")
PAIRS = ["xauusd", "usoil", "nas100"]
TFS = {"m5": 5, "m15": 15, "m30": 30, "h1": 60}  # minutes
ENTRY_SCORE = 0.5
WARMUP = 70


def load(pair, tf, side="bid"):
    path = sorted(glob.glob(f"{DATA}/{pair}/{pair}-{tf}-{side}-*.csv"))[-1]
    ts, bars = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            ts.append(int(row["timestamp"]))
            bars.append({"open": float(row["open"]), "high": float(row["high"]),
                         "low": float(row["low"]), "close": float(row["close"]),
                         "volume": float(row["volume"])})
    return ts, bars


def combined_scores(series, closes):
    """Exact bot.signal_at score for every bar (prefix-sum weights)."""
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
    out = []
    for idx in range(n):
        lo = max(1, idx - 59)
        raw = {k: prefix[k][idx + 1] - prefix[k][lo] for k in base}
        mn = min(raw.values())
        shifted = {k: (v - mn) + 0.01 for k, v in raw.items()}
        total = sum(shifted.values())
        weights = {k: 0.10 + 0.60 * (v / total) for k, v in shifted.items()}
        s = sum(weights.values())
        out.append(bot.clip(sum(weights[k] / s * series[k][idx] for k in base)))
    return out


def atr_array(bars, period=14):
    trs = [bars[0]["high"] - bars[0]["low"]] + [
        max(bars[i]["high"] - bars[i]["low"],
            abs(bars[i]["high"] - bars[i-1]["close"]),
            abs(bars[i]["low"] - bars[i-1]["close"]))
        for i in range(1, len(bars))]
    out, tot = [], 0.0
    for i, tr in enumerate(trs):
        tot += tr
        if i >= period:
            tot -= trs[i - period]
        # bot.atr(bars, i): mean of TRs j in [max(1,i-13)..i]; note TR at
        # j uses bars[j-1].close; trs[0] only enters when i < period.
        if i < period:
            vals = trs[1:i+1]
            out.append(sum(vals) / len(vals) if vals else 0.0)
        else:
            out.append(tot / period)
    return out


def swing_low_array(bars):
    """last_swing_low(bars, i) for every i (2-bar fractal, j <= i-2)."""
    lows = [b["low"] for b in bars]
    fractal = {}
    for j in range(2, len(bars) - 2):
        if lows[j] < min(lows[j-2:j] + lows[j+1:j+3]):
            fractal[j] = lows[j]
    out, found = [], None
    for idx in range(len(bars)):
        if idx - 2 in fractal:
            found = fractal[idx - 2]
        out.append(found)
    return out


class TFData:
    def __init__(self, pair, tf):
        self.pair, self.tf = pair, tf
        self.ts, self.bars = load(pair, tf)
        closes = [b["close"] for b in self.bars]
        series = bot.strategy_scores(self.bars)
        self.score = combined_scores(series, closes)
        self.smc = series["smc"]
        self.ict = bot.ict_scores(self.bars)
        self.atr = atr_array(self.bars)
        self.swing = swing_low_array(self.bars)
        self.index = {t: i for i, t in enumerate(self.ts)}

    def confirm_ok(self, entry_close_ms):
        """Last bar closed by entry_close_ms passes score/SMC/ICT gates."""
        dur = TFS[self.tf] * 60_000
        j = bisect.bisect_right(self.ts, entry_close_ms - dur) - 1
        if j < WARMUP:
            return False
        return (self.score[j] >= ENTRY_SCORE and self.smc[j] > 0
                and self.ict[j] > 0)


def spread_bps(pair, tf):
    bid_ts, bid = load(pair, tf, "bid")
    ask_ts, ask = load(pair, tf, "ask")
    ask_close = {t: b["close"] for t, b in zip(ask_ts, ask)}
    vals = [(ask_close[t] - b["close"]) / b["close"] * 1e4
            for t, b in zip(bid_ts, bid) if t in ask_close and b["close"] > 0]
    return {"mean_bps": statistics.mean(vals),
            "median_bps": statistics.median(vals), "n": len(vals)}


# ------------------------------------------------------------------ engine
def run(data, common_ts, pairs, slots, risk, cost_rate):
    """data[pair][tf]=TFData; cost_rate[pair][slot]=rate per side.
    slots subset of ("HTF","LTF"). Returns result dict."""
    # slot -> (entry_tf, confirm_tf)
    slot_tf = {"HTF": ("m30", "h1"), "LTF": ("m5", "m15")}
    common_set = set(common_ts)
    cash = bot.START_CASH
    peak, max_dd, halted = cash, 0.0, False
    # state[(pair,slot)]: trade dict or None; pending: (fill_ts, signal_idx)
    trade = {(p, s): None for p in pairs for s in slots}
    pending = {}
    cooldown_until = {(p, s): -1 for p in pairs for s in slots}  # entry idx
    closed = []
    # pre-map: for each pair, m30 bar index closing at each common m5 ts
    m30_close_at = {}
    for p in pairs:
        d = data[p]["m30"]
        m = {}
        for j, t in enumerate(d.ts):
            m[t + 25 * 60_000] = j  # last m5 bar inside the m30 bar
        m30_close_at[p] = m

    def equity_at(price_of):
        return cash + sum(t["units"] * price_of[p]
                          for (p, s), t in trade.items() if t)

    def close_trade(key, price, reason, ts):
        nonlocal cash
        p, s = key
        t = trade[key]
        rate = cost_rate[p][s]
        cash += t["units"] * price * (1 - rate)
        r = (price - t["entry"]) / t["initial_dist"]
        # net R incl. both-side costs, in units of initial risk $
        cost_r = rate * t["units"] * (t["entry"] + price) / t["risk_dollars"] \
            if t["risk_dollars"] else 0.0
        closed.append({"pair": p, "slot": s, "opened_ts": t["opened_ts"],
                       "closed_ts": ts, "reason": reason, "r_gross": r,
                       "r_net": r - cost_r, "entry": t["entry"],
                       "exit": price, "units": t["units"],
                       "dist_frac": t["initial_dist"] / t["entry"],
                       "risk_frac": t["risk_frac"],
                       "notional_frac": t["notional_frac"]})
        trade[key] = None

    def intrabar(key, bar, entry_idx, ts):
        """Stop-first, then stepped trail, then 1:3 TP. Mirrors simulate_rr."""
        t = trade[key]
        if not t:
            return
        if bar["low"] <= t["stop"]:
            close_trade(key, min(bar["open"], t["stop"]), "stop", ts)
            cooldown_until[key] = entry_idx + bot.STOP_COOLDOWN
            return
        for trigger_r, lock_r in bot.TRAIL_STEPS:
            if bar["high"] >= t["entry"] + trigger_r * t["initial_dist"]:
                t["stop"] = max(t["stop"],
                                t["entry"] + lock_r * t["initial_dist"])
        tp = t["entry"] + bot.RR_TARGET * t["initial_dist"]
        if bar["high"] >= tp:
            close_trade(key, max(bar["open"], tp), "tp", ts)

    for i, ts in enumerate(common_ts):
        m5 = {p: data[p]["m5"].bars[data[p]["m5"].index[ts]] for p in pairs}
        # 1) pending fills at this bar's open
        for key in list(pending):
            p, s = key
            fill_ts, sig_idx = pending[key]
            if fill_ts != ts:
                continue
            del pending[key]
            if halted or trade[key]:
                continue
            etf = slot_tf[s][0]
            d = data[p][etf]
            entry = d.bars[d.index[ts]]["open"] if s == "HTF" else m5[p]["open"]
            equity = equity_at({q: (data[q]["m5"].bars[
                data[q]["m5"].index[ts]]["open"]) for q in pairs})
            a = d.atr[sig_idx] or entry * 0.02
            swing = d.swing[sig_idx]
            dist = entry - swing if swing is not None and swing < entry \
                else 1.25 * a
            dist = bot.clip(dist, bot.STOP_MIN_ATR * a, bot.STOP_MAX_ATR * a)
            units = min(risk * equity / dist,
                        bot.MAX_ASSET_WEIGHT * equity / entry)
            rate = cost_rate[p][s]
            cash -= units * entry * (1 + rate)
            trade[key] = {"entry": entry, "stop": entry - dist,
                          "initial_dist": dist, "units": units,
                          "risk_dollars": units * dist, "opened_ts": ts,
                          "risk_frac": units * dist / equity,
                          "notional_frac": units * entry / equity}
        # 2) intrabar exits: LTF on this m5 bar; HTF when its m30 bar closes
        for p in pairs:
            if "LTF" in slots and trade[(p, "LTF")]:
                intrabar((p, "LTF"), m5[p], data[p]["m5"].index[ts], ts)
            if "HTF" in slots and trade[(p, "HTF")]:
                j = m30_close_at[p].get(ts)
                if j is not None:
                    intrabar((p, "HTF"), data[p]["m30"].bars[j], j, ts)
        # 3) mark to market / drawdown halt
        closes = {p: m5[p]["close"] for p in pairs}
        equity = equity_at(closes)
        peak = max(peak, equity)
        max_dd = max(max_dd, 1 - equity / peak)
        if max_dd > bot.MAX_DRAWDOWN_HALT:
            halted = True
        if i == len(common_ts) - 1:
            break
        # 4) signal exits / entries at the close
        for p in pairs:
            for s in slots:
                key = (p, s)
                etf, ctf = slot_tf[s]
                d = data[p][etf]
                if s == "LTF":
                    idx = d.index[ts]
                    close_ms = ts + 5 * 60_000
                    next_ts = common_ts[i + 1]
                    # fill must be the pair's actual next m5 bar
                    if idx + 1 >= len(d.ts) or d.ts[idx + 1] != next_ts:
                        next_ts = None
                else:
                    idx = m30_close_at[p].get(ts)
                    if idx is None:
                        continue
                    close_ms = ts + 5 * 60_000
                    next_ts = d.ts[idx + 1] if idx + 1 < len(d.ts) else None
                    if next_ts is not None and next_ts not in common_set:
                        next_ts = None
                if idx < WARMUP:
                    continue
                score = d.score[idx]
                if trade[key] and (score <= bot.EXIT_SCORE or halted):
                    close_trade(key, d.bars[idx]["close"],
                                "halt" if halted else "signal", ts)
                elif (not trade[key] and key not in pending and not halted
                      and next_ts is not None
                      and idx >= cooldown_until[key]
                      and score >= ENTRY_SCORE and d.smc[idx] > 0
                      and d.ict[idx] > 0
                      and data[p][ctf].confirm_ok(close_ms)):
                    pending[key] = (next_ts, idx)
    closes = {p: data[p]["m5"].bars[data[p]["m5"].index[common_ts[-1]]]["close"]
              for p in pairs}
    equity = equity_at(closes)
    return {"equity": equity, "total_return": equity / bot.START_CASH - 1,
            "max_drawdown": max_dd, "halted": halted, "closed": closed,
            "open_trades": sum(1 for t in trade.values() if t)}


def summarise(r, common_ts, label):
    closed = r["closed"]
    days = (common_ts[-1] - common_ts[0]) / 86_400_000 or 1
    def agg(trades):
        n = len(trades)
        return {"trades": n,
                "win_rate": sum(t["r_net"] > 0 for t in trades) / n if n else 0,
                "avg_r_net": sum(t["r_net"] for t in trades) / n if n else 0,
                "total_r_net": sum(t["r_net"] for t in trades),
                "avg_r_gross": sum(t["r_gross"] for t in trades) / n if n else 0,
                "avg_risk_frac": sum(t["risk_frac"] for t in trades) / n if n else 0,
                "avg_notional_frac": sum(t["notional_frac"] for t in trades) / n if n else 0,
                "total_r_gross": sum(t["r_gross"] for t in trades)}
    out = {"label": label, "total_return": r["total_return"],
           "equity": r["equity"], "max_drawdown": r["max_drawdown"],
           "halted": r["halted"], "open_trades": r["open_trades"],
           "calendar_days": days, "trades_per_day": len(closed) / days,
           **agg(closed)}
    out["by_slot"] = {s: agg([t for t in closed if t["slot"] == s])
                      for s in ("HTF", "LTF")}
    out["by_pair"] = {p: agg([t for t in closed if t["pair"] == p])
                      for p in PAIRS}
    out["by_pair_slot"] = {f"{p}/{s}": agg(
        [t for t in closed if t["pair"] == p and t["slot"] == s])
        for p in PAIRS for s in ("HTF", "LTF")}
    out["by_year"] = {}
    for t in closed:
        y = str(datetime.fromtimestamp(t["opened_ts"] / 1000,
                                       timezone.utc).year)
        out["by_year"].setdefault(y, []).append(t)
    out["by_year"] = {y: agg(v) for y, v in sorted(out["by_year"].items())}
    # overlap: HTF trades overlapping an LTF trade on same pair
    ov = 0
    for p in PAIRS:
        h = [t for t in closed if t["pair"] == p and t["slot"] == "HTF"]
        l = [t for t in closed if t["pair"] == p and t["slot"] == "LTF"]
        ov += sum(1 for a in h if any(a["opened_ts"] <= b["closed_ts"]
                                      and b["opened_ts"] <= a["closed_ts"]
                                      for b in l))
    out["htf_trades_overlapping_ltf"] = ov
    out["exit_reasons"] = {}
    for t in closed:
        out["exit_reasons"][t["reason"]] = \
            out["exit_reasons"].get(t["reason"], 0) + 1
    print(f"{label}: return {out['total_return']:+.2%} "
          f"equity ${out['equity']:,.0f} DD {out['max_drawdown']:.2%} "
          f"halted={out['halted']} trades {out['trades']} "
          f"({out['trades_per_day']:.2f}/day) win {out['win_rate']:.1%} "
          f"avgRnet {out['avg_r_net']:+.3f} totalRnet {out['total_r_net']:+.1f} "
          f"open {out['open_trades']}", flush=True)
    for s in ("HTF", "LTF"):
        b = out["by_slot"][s]
        if b["trades"]:
            print(f"  {s}: {b['trades']} trades win {b['win_rate']:.1%} "
                  f"avgRnet {b['avg_r_net']:+.3f} totalRnet "
                  f"{b['total_r_net']:+.1f} gross {b['total_r_gross']:+.1f}",
                  flush=True)
    print("  by_pair", json.dumps({p: {k: round(v, 3) if isinstance(v, float)
                                       else v for k, v in b.items()}
                                   for p, b in out["by_pair"].items()}),
          flush=True)
    print("  by_year", json.dumps({y: {k: round(v, 3) if isinstance(v, float)
                                       else v for k, v in b.items()}
                                   for y, b in out["by_year"].items()}),
          flush=True)
    return out


def main():
    t0 = time.time()
    data = {}
    for p in PAIRS:
        data[p] = {}
        for tf in TFS:
            data[p][tf] = TFData(p, tf)
            print(p, tf, len(data[p][tf].ts), "bars, scores done",
                  f"{time.time()-t0:.0f}s", flush=True)
    common_ts = sorted(set.intersection(
        *[set(data[p]["m5"].ts) for p in PAIRS]))
    print("common m5 bars", len(common_ts),
          datetime.fromtimestamp(common_ts[0]/1000, timezone.utc),
          "->", datetime.fromtimestamp(common_ts[-1]/1000, timezone.utc),
          flush=True)

    spreads = {p: {tf: spread_bps(p, tf) for tf in ("m5", "m30")}
               for p in PAIRS}
    print("spreads bps", json.dumps(spreads), flush=True)
    cost_spread = {p: {"LTF": spreads[p]["m5"]["mean_bps"] / 2 / 1e4,
                       "HTF": spreads[p]["m30"]["mean_bps"] / 2 / 1e4}
                   for p in PAIRS}
    cost_zero = {p: {"LTF": 0.0, "HTF": 0.0} for p in PAIRS}

    results = {"config": {
        "logic": "two slots/pair: HTF 30m+1h confirm exec 30m; "
                 "LTF 5m+15m confirm exec 5m",
        "entry_score_each_tf": ENTRY_SCORE, "gate_each_tf": "SMC>0 and ICT>0",
        "tp": "1:3", "trail_steps": bot.TRAIL_STEPS,
        "exit_score_entry_tf": bot.EXIT_SCORE,
        "stop": "swing low bounded 0.75-1.5xATR14 (entry TF)",
        "cooldown_entry_bars": bot.STOP_COOLDOWN,
        "notional_cap_per_slot": bot.MAX_ASSET_WEIGHT,
        "halt_dd": bot.MAX_DRAWDOWN_HALT, "warmup_bars": WARMUP,
        "timeline": "common m5 timestamps across 3 pairs",
        "cost": "mean half-spread/side per pair on execution TF"},
        "spreads_bps": spreads,
        "common_bars": len(common_ts),
        "from": datetime.fromtimestamp(common_ts[0]/1000,
                                       timezone.utc).isoformat(),
        "to": datetime.fromtimestamp(common_ts[-1]/1000,
                                     timezone.utc).isoformat()}

    runs = [
        ("both_risk1_spread", PAIRS, ("HTF", "LTF"), 0.01, cost_spread),
        ("both_risk05_spread", PAIRS, ("HTF", "LTF"), 0.005, cost_spread),
        ("both_risk1_zero", PAIRS, ("HTF", "LTF"), 0.01, cost_zero),
        ("htf_only_risk1_spread", PAIRS, ("HTF",), 0.01, cost_spread),
        ("ltf_only_risk1_spread", PAIRS, ("LTF",), 0.01, cost_spread),
        ("htf_only_risk1_zero", PAIRS, ("HTF",), 0.01, cost_zero),
        ("ltf_only_risk1_zero", PAIRS, ("LTF",), 0.01, cost_zero),
        ("both_no_oil_risk1_spread", ["xauusd", "nas100"], ("HTF", "LTF"),
         0.01, cost_spread),
        ("ltf_no_oil_risk1_spread", ["xauusd", "nas100"], ("LTF",),
         0.01, cost_spread),
    ]
    for name, pairs, slots, risk, cost in runs:
        r = run(data, common_ts, pairs, slots, risk, cost)
        results[name] = summarise(r, common_ts, name)
    # per-pair standalone, both slots, 1% (own $10k, own halt)
    for p in PAIRS:
        r = run(data, common_ts, [p], ("HTF", "LTF"), 0.01, cost_spread)
        results[f"pair_{p}_both_risk1_spread"] = summarise(
            r, common_ts, f"{p} standalone both slots 1% spread")
        r = run(data, common_ts, [p], ("HTF", "LTF"), 0.01, cost_zero)
        results[f"pair_{p}_both_risk1_zero"] = summarise(
            r, common_ts, f"{p} standalone both slots 1% zero-cost")

    results["runtime_s"] = round(time.time() - t0, 1)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "dukascopy_mtf2_result.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=1)
    print("wrote", out, "runtime", results["runtime_s"], "s", flush=True)


if __name__ == "__main__":
    main()
