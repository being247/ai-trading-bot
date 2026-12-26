#!/usr/bin/env python3
"""3-month HTF/LTF entry-TF comparison, Dukascopy, Duke.
Window 2026-09-26..2026-12-24 (trades only; scores warmed on full 2y).
Configs (entry TF, confirm TFs; each TF score>=0.5, SMC>0, ICT>0):
 A entry m5 confirm m15 | B entry m15 confirm m30+h1 | C entry m30 confirm h1
 D entry m5 confirm m15+m30+h1 | E slots A+B+C simultaneous
 F entry m5 no confirmation (control)
Each slot/pair max 1 open; 1:3, stepped trail, exit score<=0 (entry TF),
swing stop 0.75-1.5ATR, 1% risk, 50% notional cap, next-entry-bar-open
fills, stop-first, 5-bar cooldown, 15% DD halt, real mean half-spread/side.
Confirm = last closed bar, no lookahead. Also drop-oil variant per config.
"""
import bisect, json, os, sys, time
from datetime import datetime, timezone
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bot
from dukascopy_mtf2_backtest import TFData, spread_bps, PAIRS, TFS, WARMUP, ENTRY_SCORE

START = int(datetime(2026,9,26,tzinfo=timezone.utc).timestamp()*1000)
END = int(datetime(2026,12,25,tzinfo=timezone.utc).timestamp()*1000)
SLOTS = {  # slot: (entry_tf, [confirm_tfs])
 "A_m5_c15": ("m5", ["m15"]),
 "B_m15_c30h1": ("m15", ["m30","h1"]),
 "C_m30_ch1": ("m30", ["h1"]),
 "D_m5_c15_30_h1": ("m5", ["m15","m30","h1"]),
 "F_m5_noconfirm": ("m5", []),
}
CONFIGS = {k:[k] for k in SLOTS}
CONFIGS["E_all_slots"] = ["A_m5_c15","B_m15_c30h1","C_m30_ch1"]

def run(data, common_ts, pairs, slots, cost_rate):
    common_set=set(common_ts); cash=bot.START_CASH
    peak,max_dd,halted=cash,0.0,False
    trade={(p,s):None for p in pairs for s in slots}; pending={}
    cooldown={(p,s):-1 for p in pairs for s in slots}; closed=[]
    # close_map[(p,slot)][m5_ts]=entry idx whose bar closes then
    close_map={}
    for p in pairs:
        for s in slots:
            etf=SLOTS[s][0]; d=data[p][etf]; dur=TFS[etf]*60000
            close_map[(p,s)]={t+dur-300000:j for j,t in enumerate(d.ts)}
    def equity_at(price): return cash+sum(t["units"]*price[p] for (p,s),t in trade.items() if t)
    def close_trade(key,price,reason,ts):
        nonlocal cash; p,s=key; t=trade[key]; rate=cost_rate[p]
        cash+=t["units"]*price*(1-rate)
        r=(price-t["entry"])/t["initial_dist"]
        cost_r=rate*t["units"]*(t["entry"]+price)/t["risk_dollars"] if t["risk_dollars"] else 0
        closed.append({"pair":p,"slot":s,"opened_ts":t["opened_ts"],"closed_ts":ts,
          "reason":reason,"r_gross":r,"r_net":r-cost_r,"risk_frac":t["risk_frac"],
          "notional_frac":t["notional_frac"]}); trade[key]=None
    def intrabar(key,bar,idx,ts):
        t=trade[key]
        if not t: return
        if bar["low"]<=t["stop"]:
            close_trade(key,min(bar["open"],t["stop"]),"stop",ts)
            cooldown[key]=idx+bot.STOP_COOLDOWN; return
        for trg,lock in bot.TRAIL_STEPS:
            if bar["high"]>=t["entry"]+trg*t["initial_dist"]:
                t["stop"]=max(t["stop"],t["entry"]+lock*t["initial_dist"])
        tp=t["entry"]+bot.RR_TARGET*t["initial_dist"]
        if bar["high"]>=tp: close_trade(key,max(bar["open"],tp),"tp",ts)
    for i,ts in enumerate(common_ts):
        m5={p:data[p]["m5"].bars[data[p]["m5"].index[ts]] for p in pairs}
        for key in list(pending):
            p,s=key; fill_ts,sig_idx=pending[key]
            if fill_ts!=ts: continue
            del pending[key]
            if halted or trade[key]: continue
            etf=SLOTS[s][0]; d=data[p][etf]
            entry=d.bars[d.index[ts]]["open"]
            equity=equity_at({q:data[q]["m5"].bars[data[q]["m5"].index[ts]]["open"] for q in pairs})
            a=d.atr[sig_idx] or entry*0.02; swing=d.swing[sig_idx]
            dist=entry-swing if swing is not None and swing<entry else 1.25*a
            dist=bot.clip(dist,bot.STOP_MIN_ATR*a,bot.STOP_MAX_ATR*a)
            units=min(0.01*equity/dist, bot.MAX_ASSET_WEIGHT*equity/entry)
            rate=cost_rate[p]; cash-=units*entry*(1+rate)
            trade[key]={"entry":entry,"stop":entry-dist,"initial_dist":dist,"units":units,
              "risk_dollars":units*dist,"opened_ts":ts,
              "risk_frac":units*dist/equity,"notional_frac":units*entry/equity}
        for p in pairs:
            for s in slots:
                if trade[(p,s)]:
                    j=close_map[(p,s)].get(ts)
                    if j is not None: intrabar((p,s),data[p][SLOTS[s][0]].bars[j],j,ts)
        equity=equity_at({p:m5[p]["close"] for p in pairs})
        peak=max(peak,equity); max_dd=max(max_dd,1-equity/peak)
        if max_dd>bot.MAX_DRAWDOWN_HALT: halted=True
        if i==len(common_ts)-1: break
        for p in pairs:
            for s in slots:
                key=(p,s); etf,ctfs=SLOTS[s]; d=data[p][etf]
                idx=close_map[key].get(ts)
                if idx is None or idx<WARMUP: continue
                close_ms=ts+300000
                next_ts=d.ts[idx+1] if idx+1<len(d.ts) else None
                if next_ts is not None and next_ts not in common_set: next_ts=None
                score=d.score[idx]
                if trade[key] and (score<=bot.EXIT_SCORE or halted):
                    close_trade(key,d.bars[idx]["close"],"halt" if halted else "signal",ts)
                elif (not trade[key] and key not in pending and not halted
                      and next_ts is not None and idx>=cooldown[key]
                      and score>=ENTRY_SCORE and d.smc[idx]>0 and d.ict[idx]>0
                      and all(data[p][c].confirm_ok(close_ms) for c in ctfs)):
                    pending[key]=(next_ts,idx)
    equity=equity_at({p:data[p]["m5"].bars[data[p]["m5"].index[common_ts[-1]]]["close"] for p in pairs})
    return {"equity":equity,"total_return":equity/bot.START_CASH-1,
            "max_drawdown":max_dd,"halted":halted,"closed":closed,
            "open_trades":sum(1 for t in trade.values() if t)}

def agg(tr):
    n=len(tr)
    return {"trades":n,"win_rate":sum(t["r_net"]>0 for t in tr)/n if n else 0,
      "avg_r_net":sum(t["r_net"] for t in tr)/n if n else 0,
      "total_r_net":sum(t["r_net"] for t in tr),
      "avg_r_gross":sum(t["r_gross"] for t in tr)/n if n else 0,
      "total_r_gross":sum(t["r_gross"] for t in tr),
      "avg_risk_frac":sum(t["risk_frac"] for t in tr)/n if n else 0}

def summarise(r,common_ts,label,slots):
    days=(common_ts[-1]-common_ts[0])/86400000 or 1; cl=r["closed"]
    out={"label":label,"total_return":r["total_return"],"equity":r["equity"],
      "max_drawdown":r["max_drawdown"],"halted":r["halted"],
      "open_trades":r["open_trades"],"calendar_days":days,
      "trades_per_day":len(cl)/days,**agg(cl)}
    out["by_slot"]={s:agg([t for t in cl if t["slot"]==s]) for s in slots}
    out["by_pair"]={p:agg([t for t in cl if t["pair"]==p]) for p in PAIRS}
    out["by_month"]={}
    for t in cl:
        m=datetime.fromtimestamp(t["opened_ts"]/1000,timezone.utc).strftime("%Y-%m")
        out["by_month"].setdefault(m,[]).append(t)
    out["by_month"]={m:agg(v) for m,v in sorted(out["by_month"].items())}
    out["exit_reasons"]={}
    for t in cl: out["exit_reasons"][t["reason"]]=out["exit_reasons"].get(t["reason"],0)+1
    print(f"{label}: {out['total_return']:+.2%} ${out['equity']:,.0f} DD {out['max_drawdown']:.2%} "
          f"trades {out['trades']} ({out['trades_per_day']:.2f}/d) win {out['win_rate']:.1%} "
          f"avgRnet {out['avg_r_net']:+.3f} gross {out['avg_r_gross']:+.3f} "
          f"totalRnet {out['total_r_net']:+.1f} open {out['open_trades']}",flush=True)
    print("  by_pair",json.dumps({p:{k:round(v,3) if isinstance(v,float) else v for k,v in b.items()} for p,b in out["by_pair"].items()}),flush=True)
    print("  by_month",json.dumps({m:{k:round(v,3) if isinstance(v,float) else v for k,v in b.items()} for m,b in out["by_month"].items()}),flush=True)
    print("  by_slot",json.dumps({s:{k:round(v,3) if isinstance(v,float) else v for k,v in b.items()} for s,b in out["by_slot"].items()}),flush=True)
    return out

def main():
    t0=time.time(); data={}
    for p in PAIRS:
        data[p]={tf:TFData(p,tf) for tf in TFS}
        print(p,"scores done",f"{time.time()-t0:.0f}s",flush=True)
    common=sorted(set.intersection(*[set(data[p]["m5"].ts) for p in PAIRS]))
    common=[t for t in common if START<=t<END]
    print("window m5 bars",len(common),
      datetime.fromtimestamp(common[0]/1000,timezone.utc),"->",
      datetime.fromtimestamp(common[-1]/1000,timezone.utc),flush=True)
    spreads={p:spread_bps(p,"m5") for p in PAIRS}
    print("spreads",json.dumps(spreads),flush=True)
    cost={p:spreads[p]["mean_bps"]/2/1e4 for p in PAIRS}
    results={"config":{"window":"2026-09-26 to 2026-12-24 trades only, scores warmed full 2y",
      "slots":{k:{"entry":v[0],"confirm":v[1]} for k,v in SLOTS.items()},
      "entry_score":ENTRY_SCORE,"gate":"SMC>0 ICT>0 each TF","tp":"1:3",
      "trail":bot.TRAIL_STEPS,"risk_per_slot":0.01,"notional_cap":bot.MAX_ASSET_WEIGHT,
      "cost":"mean half-spread/side m5"},"spreads_bps":spreads,
      "window_bars":len(common)}
    for name,slots in CONFIGS.items():
        results[name]=summarise(run(data,common,PAIRS,slots,cost),common,name,slots)
        results[name+"_no_oil"]=summarise(run(data,common,["xauusd","nas100"],slots,cost),
                                           common,name+"_no_oil",slots)
    results["runtime_s"]=round(time.time()-t0,1)
    out=os.path.join(os.path.dirname(os.path.abspath(__file__)),"dukascopy_3m_result.json")
    json.dump(results,open(out,"w"),indent=1)
    print("wrote",out,results["runtime_s"],"s",flush=True)

if __name__=="__main__": main()
