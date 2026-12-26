#!/usr/bin/env python3
"""Backtest Duke's DAILY SMC+ICT stepped-trail logic on Dukascopy 2y d1 CSVs.

Exact bot.simulate_rr(tp_mode="tp3", breakeven=True, gate="ict_smc"):
combined score >= ENTRY_SCORE (0.35 primary daily A+, 0.5 variant),
SMC>0 and ICT>0, 1:3 target, stepped trail (+1R -> stop -0.5R,
+2R -> stop +0.5R), early exit score<=0, ~1% risk (capped 50%
notional), long/flat, next-bar-open fills, stop-first intrabar,
15% DD halt, 5-bar cooldown. Warmup: simulate_rr starts at bar 70.

Costs, both reported:
- bot default 5bp/side (2 fee + 3 slippage) on bid bars
- real spread: half the mean observed d1 bid/ask spread per side
  (approx. buy ask / sell bid), no extra slippage/commission.
  Per-pair runs use that pair's own spread; the combined run uses
  the mean of the three pair spreads (bot has one global cost rate),
  same approach as the 5m run.
Note bot's total_r/avg_r are price R before costs; avg_net_r here
deducts entry+exit cost expressed in initial-risk units.
"""
import csv, glob, json, os, statistics, sys, time
from collections import Counter
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bot

DATA = os.environ.get("CHART_DATA", "/root/chart_data")
PAIRS = {"GC=F": "xauusd", "CL=F": "usoil", "NQ=F": "nas100"}


def load(pair, side="bid"):
    path = sorted(glob.glob(f"{DATA}/{pair}/{pair}-d1-{side}-*.csv"))[-1]
    bars = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            ts = int(row["timestamp"])
            bars[ts] = {
                "date": datetime.fromtimestamp(
                    ts / 1000, timezone.utc).strftime("%Y-%m-%d"),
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


def net_r(trade, cost_rate):
    """Price R minus entry+exit costs, in initial-risk units."""
    risk_dollars = trade["initial_units"] * trade["initial_dist"]
    if risk_dollars <= 0:
        return trade["total_r"]
    entry_cost = trade["initial_units"] * trade["entry"] * cost_rate
    exit_cost = sum(trade["initial_units"] * e["fraction"] * e["price"]
                    * cost_rate for e in trade["exits"])
    return trade["total_r"] - (entry_cost + exit_cost) / risk_dollars


def summarise(r, common, label, cost_bps_side):
    closed = r["closed"]
    cost_rate = cost_bps_side / 1e4
    days = (datetime.strptime(common[-1], "%Y-%m-%d")
            - datetime.strptime(common[0], "%Y-%m-%d")).days or 1
    usable_days = (datetime.strptime(common[-1], "%Y-%m-%d")
                   - datetime.strptime(common[70], "%Y-%m-%d")).days or 1
    out = {"label": label, "bars": len(common), "from": common[0],
           "to": common[-1], "usable_from": common[70],
           "calendar_days": days, "usable_calendar_days": usable_days,
           "cost_bps_per_side": cost_bps_side,
           "total_return": r["total_return"], "equity": r["equity"],
           "max_drawdown": r["max_drawdown"], "halted": r["halted"],
           "trades": r["trades"],
           "trades_per_week_usable": r["trades"] / usable_days * 7,
           "win_rate": r["win_rate"], "avg_r_gross": r["avg_r"],
           "total_r_gross": r["total_r"],
           "avg_net_r": (statistics.mean(net_r(t, cost_rate)
                                         for t in closed)
                         if closed else 0.0),
           "open_trades": r["open_trades"],
           "exit_reasons": dict(Counter(
               e["reason"] for t in closed for e in t["exits"])),
           "avg_hold_calendar_days": (
               statistics.mean(
                   (datetime.strptime(t["exits"][-1]["date"], "%Y-%m-%d")
                    - datetime.strptime(t["opened"], "%Y-%m-%d")).days
                   for t in closed) if closed else 0.0)}
    by_year, by_pair = {}, {}
    for t in closed:
        for bucket, k in ((by_year, t["opened"][:4]),
                          (by_pair, t["symbol"])):
            b = bucket.setdefault(k, {"trades": 0, "wins": 0,
                                      "total_r_gross": 0.0,
                                      "total_net_r": 0.0})
            b["trades"] += 1
            b["wins"] += t["total_r"] > 0
            b["total_r_gross"] += t["total_r"]
            b["total_net_r"] += net_r(t, cost_rate)
    for bucket in (by_year, by_pair):
        for b in bucket.values():
            b["win_rate"] = b["wins"] / b["trades"] if b["trades"] else 0
            b["avg_r_gross"] = (b["total_r_gross"] / b["trades"]
                                if b["trades"] else 0)
            b["avg_net_r"] = (b["total_net_r"] / b["trades"]
                              if b["trades"] else 0)
    out["by_year"], out["by_pair"] = by_year, by_pair
    print(f"{label}: return {out['total_return']:+.2%} "
          f"equity ${out['equity']:,.0f} DD {out['max_drawdown']:.2%} "
          f"halted={out['halted']} trades {out['trades']} "
          f"({out['trades_per_week_usable']:.2f}/wk usable) "
          f"win {out['win_rate']:.1%} avgR {out['avg_r_gross']:+.3f} "
          f"avgNetR {out['avg_net_r']:+.3f} totalR {out['total_r_gross']:+.1f} "
          f"open {out['open_trades']}", flush=True)
    print("  by_year", json.dumps(by_year), flush=True)
    print("  by_pair", json.dumps(by_pair), flush=True)
    print("  exits", json.dumps(out["exit_reasons"]),
          f"avg_hold {out['avg_hold_calendar_days']:.1f}d", flush=True)
    return out


def run(aligned, common, entry_score, cost_bps_side, label):
    bot.ENTRY_SCORE = entry_score
    bot.FEE_BPS, bot.SLIPPAGE_BPS = cost_bps_side, 0.0
    bot.MAX_DRAWDOWN_HALT = 0.15
    r = bot.simulate_rr(aligned, common, "tp3", smc_gate=True,
                        breakeven=True, gate="ict_smc")
    return summarise(r, common, label, cost_bps_side)


def main():
    t0 = time.time()
    raw = {sym: load(pair) for sym, pair in PAIRS.items()}
    for sym, bars in raw.items():
        print(sym, PAIRS[sym], len(bars), "d1 bid bars", flush=True)
    common_ts = sorted(set.intersection(*[set(b) for b in raw.values()]))
    aligned = {s: [raw[s][t] for t in common_ts] for s in PAIRS}
    common = [b["date"] for b in aligned["GC=F"]]
    print("common bars", len(common), common[0], "->", common[-1],
          "| usable from bar70:", common[70], flush=True)

    spreads = {PAIRS[s]: spread_bps(PAIRS[s]) for s in PAIRS}
    print("d1 spreads bps", json.dumps(spreads), flush=True)
    mean_spread = statistics.mean(s["mean_bps"] for s in spreads.values())

    buy_hold = {}
    for sym, pair in PAIRS.items():
        bars = aligned[sym]
        buy_hold[pair] = {
            "full_period": bars[-1]["close"] / bars[0]["close"] - 1,
            "usable_period": bars[-1]["close"] / bars[70]["close"] - 1,
            "close_first": bars[0]["close"],
            "close_usable_start": bars[70]["close"],
            "close_last": bars[-1]["close"]}
    print("buy&hold", json.dumps(buy_hold), flush=True)

    results = {"spreads_bps_d1": spreads,
               "mean_spread_bps": mean_spread,
               "buy_hold": buy_hold,
               "config": {
                   "gate": "ict_smc (SMC>0 and ICT>0)", "tp": "1:3",
                   "trail_steps": bot.TRAIL_STEPS,
                   "exit_score": bot.EXIT_SCORE,
                   "risk_per_trade": bot.RISK_PER_TRADE,
                   "max_asset_weight": bot.MAX_ASSET_WEIGHT,
                   "stop_atr_bounds": [bot.STOP_MIN_ATR, bot.STOP_MAX_ATR],
                   "max_drawdown_halt": 0.15,
                   "bars": "d1 bid, common timestamps across 3 pairs",
                   "warmup_bars": 70, "usable_from": common[70]},
               "runs": {}}
    runs = results["runs"]
    all_assets = dict(bot.ASSETS)

    for entry in (0.35, 0.5):
        tag = f"entry{entry}"
        bot.ASSETS = all_assets
        runs[f"{tag}_combined_5bp"] = run(
            aligned, common, entry, 5.0,
            f"[{tag}] COMBINED 5bp/side")
        runs[f"{tag}_combined_spread"] = run(
            aligned, common, entry, mean_spread / 2,
            f"[{tag}] COMBINED spread {mean_spread/2:.2f}bp/side")
        for sym, pair in PAIRS.items():
            bot.ASSETS = {sym: all_assets[sym]}
            ts = sorted(raw[sym])
            al = {sym: [raw[sym][t] for t in ts]}
            cm = [b["date"] for b in al[sym]]
            runs[f"{tag}_pair_{pair}_5bp"] = run(
                al, cm, entry, 5.0,
                f"[{tag}] {pair.upper()} standalone 5bp/side")
            runs[f"{tag}_pair_{pair}_spread"] = run(
                al, cm, entry, spreads[pair]["mean_bps"] / 2,
                f"[{tag}] {pair.upper()} standalone spread "
                f"{spreads[pair]['mean_bps']/2:.2f}bp/side")
    bot.ASSETS = all_assets

    # diagnostic: zero cost, primary threshold, combined
    runs["entry0.35_combined_zero_cost"] = run(
        aligned, common, 0.35, 0.0, "[entry0.35] COMBINED zero-cost")

    results["runtime_s"] = round(time.time() - t0, 1)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "dukascopy_daily_result.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=1)
    print("wrote", out, "runtime", results["runtime_s"], "s", flush=True)


if __name__ == "__main__":
    main()
