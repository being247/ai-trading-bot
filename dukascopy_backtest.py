"""Backtest the live 5m stepped-trail strategy on Dukascopy data."""
import bot
from dukascopy import fetch_dukascopy

DAYS = 180

data = {}
for sym in bot.ASSETS:
    bars = fetch_dukascopy(sym, days=DAYS, minutes=5)
    data[sym] = bars
    print(sym, len(bars), "5m bars",
          bars[0]["date"] if bars else "-", "->",
          bars[-1]["date"] if bars else "-",
          "last", bars[-1]["close"] if bars else "-", flush=True)

common = sorted(set.intersection(
    *[{b["date"] for b in bars} for bars in data.values()]))
aligned = {s: [{b["date"]: b for b in data[s]}[d] for d in common]
           for s in bot.ASSETS}
print("common bars", len(common), common[0], "->", common[-1], flush=True)
r = bot.simulate_rr(aligned, common, "tp3", smc_gate=True,
                    breakeven=True, gate="ict_smc")
print(f"Dukascopy 5m stepped trail 1:3, {DAYS}d: {r['total_return']:+.1%} "
      f"trades {r['trades']} ({r['trades'] / DAYS:.1f}/day) "
      f"win {r['win_rate']:.0%} avg {r['avg_r']:+.2f}R "
      f"DD {r['max_drawdown']:.1%}", flush=True)
