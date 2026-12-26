#!/usr/bin/env python3
"""Cost-isolation variants of the 2y Dukascopy 5m stepped-trail backtest."""
import json, os, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bot
import dukascopy_2y_backtest as bt

raw = {sym: bt.load(pair) for sym, pair in bt.PAIRS.items()}
common_ts = sorted(set.intersection(*[set(b) for b in raw.values()]))
aligned = {s: [raw[s][t] for t in common_ts] for s in bt.PAIRS}
common = [b["date"] for b in aligned["GC=F"]]
spreads = {bt.PAIRS[s]: bt.spread_bps(bt.PAIRS[s]) for s in bt.PAIRS}
mean_spread = statistics.mean(s["mean_bps"] for s in spreads.values())
bot.MAX_DRAWDOWN_HALT = 9.0  # diagnostic: see full 2y
results = {}

bot.FEE_BPS, bot.SLIPPAGE_BPS = 0.0, 0.0
r = bot.simulate_rr(aligned, common, "tp3", smc_gate=True,
                    breakeven=True, gate="ict_smc")
results["combined_zero_cost_no_halt"] = bt.summarise(
    r, common, "COMBINED zero-cost NO-HALT")

bot.FEE_BPS, bot.SLIPPAGE_BPS = mean_spread / 2, 0.0
r = bot.simulate_rr(aligned, common, "tp3", smc_gate=True,
                    breakeven=True, gate="ict_smc")
results["combined_spread_cost_no_halt"] = bt.summarise(
    r, common, f"COMBINED spread {mean_spread/2:.2f}bp/side NO-HALT")

all_assets = dict(bot.ASSETS)
for sym, pair in bt.PAIRS.items():
    bot.ASSETS = {sym: all_assets[sym]}
    bot.FEE_BPS, bot.SLIPPAGE_BPS = spreads[pair]["mean_bps"] / 2, 0.0
    ts = sorted(raw[sym])
    al = {sym: [raw[sym][t] for t in ts]}
    cm = [b["date"] for b in al[sym]]
    r = bot.simulate_rr(al, cm, "tp3", smc_gate=True,
                        breakeven=True, gate="ict_smc")
    results[f"pair_{pair}_spread_no_halt"] = bt.summarise(
        r, cm, f"{pair.upper()} spread {spreads[pair]['mean_bps']/2:.2f}bp/side NO-HALT")
bot.ASSETS = all_assets

out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "dukascopy_2y_variants_result.json")
json.dump(results, open(out, "w"), indent=1)
print("wrote", out)
