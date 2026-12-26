#!/usr/bin/env python3
"""Prove/kill: 15m entry, confirm 30m+1h, full 2y Dukascopy (Duke).
Each TF score>=0.5, SMC>0, ICT>0; 1:3, stepped trail (+1R->-0.5R,
+2R->+0.5R), early exit entry-TF score<=0, swing stop 0.75-1.5xATR,
1% risk, 50% notional cap, next-bar-open fills, stop-first, 5-bar
cooldown, 15% DD halt, real mean half-spread/side (m5-measured).
Confirm = last closed bar, no lookahead. Window 2024-12-26..2026-12-24,
70-bar warmup per TF. Variants: entry>=0.35 (confirms 0.5), all>=0.35,
confirm 30m only, confirm 1h only, no confirm, 30m entry/1h confirm.
All-pairs + drop-oil each. Logic reused from dukascopy_3m_backtest.py.
"""
import bisect, json, os, sys, time
from datetime import datetime, timezone
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bot
from dukascopy_mtf2_backtest import TFData, spread_bps, PAIRS, TFS, WARMUP

START = int(datetime(2024,12,26,tzinfo=timezone.utc).timestamp()*1000)
END = int(datetime(2026,12,25,tzinfo=timezone.utc).timestamp()*1000)
# name: (entry_tf, [confirm_tfs], entry_score, confirm_score)
CONFIGS = {
 "main_m15_c30h1":      ("m15", ["m30","h1"], 0.5, 0.5),
 "entry035_c30h1":      ("m15", ["m30","h1"], 0.35, 0.5),
 "all035_c30h1":        ("m15", ["m30","h1"], 0.35, 0.35),
 "m15_c30only":         ("m15", ["m30"], 0.5, 0.5),
 "m15_ch1only":         ("m15", ["h1"], 0.5, 0.5),
 "m15_noconfirm":       ("m15", [], 0.5, 0.5),
 "compare_m30_ch1":     ("m30", ["h1"], 0.5, 0.5),
}

def confirm_ok(d, entry_close_ms, thresh):
    dur = TFS[d.tf]*60000
    j = bisect.bisect_right(d.ts, entry_close_ms-dur)-1
    if j < WARMUP: return False
    return d.score[j] >= thresh and d.smc[j] > 0 and d.ict[j] > 0

def run(data, common_ts, pairs, cfg, cost_rate):
    etf, ctfs, escore, cscore = cfg
    common_set = set(common_ts); cash = bot.START_CASH
    peak, max_dd, halted = cash, 0.0, False
    trade = {p: None for p in pairs}; pending = {}
    cooldown = {p: -1 for p in pairs}; closed = []
    close_map = {}
    for p in pairs:
        d = data[p][etf]; dur = TFS[etf]*60000
        close_map[p] = {t+dur-300000: j for j, t in enumerate(d.ts)}
    def equity_at(price):
        return cash + sum(t["units"]*price[p] for p, t in trade.items() if t)
    def close_trade(p, price, reason, ts):
        nonlocal cash; t = trade[p]; rate = cost_rate[p]
        cash += t["units"]*price*(1-rate)
        r = (price-t["entry"])/t["initial_dist"]
        cost_r = rate*t["units"]*(t["entry"]+price)/t["risk_dollars"] if t["risk_dollars"] else 0
        closed.append({"pair": p, "opened_ts": t["opened_ts"], "closed_ts": ts,
          "reason": reason, "r_gross": r, "r_net": r-cost_r,
          "risk_frac": t["risk_frac"], "notional_frac": t["notional_frac"]})
        trade[p] = None
    def intrabar(p, bar, idx, ts):
        t = trade[p]
        if not t: return
        if bar["low"] <= t["stop"]:
            close_trade(p, min(bar["open"], t["stop"]), "stop", ts)
            cooldown[p] = idx + bot.STOP_COOLDOWN; return
        for trg, lock in bot.TRAIL_STEPS:
            if bar["high"] >= t["entry"]+trg*t["initial_dist"]:
                t["stop"] = max(t["stop"], t["entry"]+lock*t["initial_dist"])
        tp = t["entry"] + bot.RR_TARGET*t["initial_dist"]
        if bar["high"] >= tp: close_trade(p, max(bar["open"], tp), "tp", ts)
    for i, ts in enumerate(common_ts):
        m5 = {p: data[p]["m5"].bars[data[p]["m5"].index[ts]] for p in pairs}
        for p in list(pending):
            fill_ts, sig_idx = pending[p]
            if fill_ts != ts: continue
            del pending[p]
            if halted or trade[p]: continue
            d = data[p][etf]
            entry = d.bars[d.index[ts]]["open"]
            equity = equity_at({q: data[q]["m5"].bars[data[q]["m5"].index[ts]]["open"] for q in pairs})
            a = d.atr[sig_idx] or entry*0.02; swing = d.swing[sig_idx]
            dist = entry-swing if swing is not None and swing < entry else 1.25*a
            dist = bot.clip(dist, bot.STOP_MIN_ATR*a, bot.STOP_MAX_ATR*a)
            units = min(0.01*equity/dist, bot.MAX_ASSET_WEIGHT*equity/entry)
            rate = cost_rate[p]; cash -= units*entry*(1+rate)
            trade[p] = {"entry": entry, "stop": entry-dist, "initial_dist": dist,
              "units": units, "risk_dollars": units*dist, "opened_ts": ts,
              "risk_frac": units*dist/equity, "notional_frac": units*entry/equity}
        for p in pairs:
            if trade[p]:
                j = close_map[p].get(ts)
                if j is not None: intrabar(p, data[p][etf].bars[j], j, ts)
        equity = equity_at({p: m5[p]["close"] for p in pairs})
        peak = max(peak, equity); max_dd = max(max_dd, 1-equity/peak)
        if max_dd > bot.MAX_DRAWDOWN_HALT: halted = True
        if i == len(common_ts)-1: break
        for p in pairs:
            d = data[p][etf]; idx = close_map[p].get(ts)
            if idx is None or idx < WARMUP: continue
            close_ms = ts+300000
            next_ts = d.ts[idx+1] if idx+1 < len(d.ts) else None
            if next_ts is not None and next_ts not in common_set: next_ts = None
            score = d.score[idx]
            if trade[p] and (score <= bot.EXIT_SCORE or halted):
                close_trade(p, d.bars[idx]["close"], "halt" if halted else "signal", ts)
            elif (not trade[p] and p not in pending and not halted
                  and next_ts is not None and idx >= cooldown[p]
                  and score >= escore and d.smc[idx] > 0 and d.ict[idx] > 0
                  and all(confirm_ok(data[p][c], close_ms, cscore) for c in ctfs)):
                pending[p] = (next_ts, idx)
    equity = equity_at({p: data[p]["m5"].bars[data[p]["m5"].index[common_ts[-1]]]["close"] for p in pairs})
    return {"equity": equity, "total_return": equity/bot.START_CASH-1,
            "max_drawdown": max_dd, "halted": halted, "closed": closed,
            "open_trades": sum(1 for t in trade.values() if t)}

def agg(tr):
    n = len(tr)
    return {"trades": n, "win_rate": sum(t["r_net"] > 0 for t in tr)/n if n else 0,
      "avg_r_net": sum(t["r_net"] for t in tr)/n if n else 0,
      "total_r_net": sum(t["r_net"] for t in tr),
      "avg_r_gross": sum(t["r_gross"] for t in tr)/n if n else 0,
      "total_r_gross": sum(t["r_gross"] for t in tr),
      "avg_risk_frac": sum(t["risk_frac"] for t in tr)/n if n else 0}

def summarise(r, common_ts, label):
    days = (common_ts[-1]-common_ts[0])/86400000 or 1; cl = r["closed"]
    out = {"label": label, "total_return": r["total_return"], "equity": r["equity"],
      "max_drawdown": r["max_drawdown"], "halted": r["halted"],
      "open_trades": r["open_trades"], "calendar_days": days,
      "trades_per_day": len(cl)/days, **agg(cl)}
    out["by_pair"] = {p: agg([t for t in cl if t["pair"] == p]) for p in PAIRS}
    for key, fmt in (("by_year", "%Y"), ("by_quarter", None), ("by_month", "%Y-%m")):
        groups = {}
        for t in cl:
            dt = datetime.fromtimestamp(t["opened_ts"]/1000, timezone.utc)
            k = dt.strftime(fmt) if fmt else f"{dt.year}Q{(dt.month-1)//3+1}"
            groups.setdefault(k, []).append(t)
        out[key] = {k: agg(v) for k, v in sorted(groups.items())}
    out["exit_reasons"] = {}
    for t in cl: out["exit_reasons"][t["reason"]] = out["exit_reasons"].get(t["reason"], 0)+1
    print(f"{label}: {out['total_return']:+.2%} ${out['equity']:,.0f} DD {out['max_drawdown']:.2%} "
          f"trades {out['trades']} ({out['trades_per_day']:.2f}/d) win {out['win_rate']:.1%} "
          f"avgRnet {out['avg_r_net']:+.3f} gross {out['avg_r_gross']:+.3f} "
          f"totalRnet {out['total_r_net']:+.1f} halted {out['halted']} open {out['open_trades']}", flush=True)
    for k in ("by_pair", "by_year", "by_quarter"):
        print(" ", k, json.dumps({a: {kk: round(vv,3) if isinstance(vv,float) else vv
              for kk, vv in b.items()} for a, b in out[k].items()}), flush=True)
    return out

def main():
    t0 = time.time(); data = {}
    for p in PAIRS:
        data[p] = {tf: TFData(p, tf) for tf in TFS}
        print(p, "scores done", f"{time.time()-t0:.0f}s", flush=True)
    common = sorted(set.intersection(*[set(data[p]["m5"].ts) for p in PAIRS]))
    common = [t for t in common if START <= t < END]
    print("window m5 bars", len(common),
      datetime.fromtimestamp(common[0]/1000, timezone.utc), "->",
      datetime.fromtimestamp(common[-1]/1000, timezone.utc), flush=True)
    spreads = {p: spread_bps(p, "m5") for p in PAIRS}
    print("spreads", json.dumps(spreads), flush=True)
    cost = {p: spreads[p]["mean_bps"]/2/1e4 for p in PAIRS}
    results = {"config": {"window": "2024-12-26 to 2026-12-24, 70-bar warmup/TF",
      "configs": {k: {"entry": v[0], "confirm": v[1], "entry_score": v[2],
                      "confirm_score": v[3]} for k, v in CONFIGS.items()},
      "gate": "SMC>0 ICT>0 each TF", "tp": "1:3", "trail": bot.TRAIL_STEPS,
      "risk_per_slot": 0.01, "notional_cap": bot.MAX_ASSET_WEIGHT,
      "cost": "mean half-spread/side m5"}, "spreads_bps": spreads,
      "window_bars": len(common)}
    for name, cfg in CONFIGS.items():
        results[name] = summarise(run(data, common, PAIRS, cfg, cost), common, name)
        results[name+"_no_oil"] = summarise(
            run(data, common, ["xauusd", "nas100"], cfg, cost), common, name+"_no_oil")
    results["runtime_s"] = round(time.time()-t0, 1)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "dukascopy_15m_entry_2y_result.json")
    json.dump(results, open(out, "w"), indent=1)
    print("wrote", out, results["runtime_s"], "s", flush=True)

if __name__ == "__main__": main()
