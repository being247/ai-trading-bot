# AI Trading Bot — Gold / Nasdaq (Paper Mode)

## Current live paper config (Duke, 2026-12-26): two slots, drop oil
Chosen after Dukascopy 2y tests (oil's 7.1bp spread killed every
intraday variant; daily +13.6%/2y, 15m-entry/30m-confirm +7.2%/2y):
- **Pairs: gold (GC=F) + Nasdaq (NQ=F) only.** US oil dropped from
  live paper trading (still in backtest code for comparison).
- **Slot 1 — daily:** entry on daily bars, combined score ≥ 0.35,
  SMC > 0 and ICT > 0.
- **Slot 2 — intraday:** entry on 15m, confirm on 30m; both
  score ≥ 0.5, SMC > 0, ICT > 0.
- Both slots: 1:3 target, stepped trail (+1R → stop −0.5R,
  +2R → stop +0.5R), early exit entry-TF score ≤ 0, swing-low stop
  bounded 0.75–1.5×ATR, 1% risk/slot, 50% notional cap, long/flat,
  15% drawdown halt. Slots hold separate positions per pair
  (state keys `SYM|daily` / `SYM|intraday`), so a pair can have two
  open trades at once.
- `python3 bot.py signal` shows per-pair/per-slot scores;
  `python3 bot.py paper` runs one cycle. Paper only — no MT5/live.

An adaptive ensemble trading bot for three markets:
- **Gold** (GC=F futures)
- **US Oil / WTI crude** (CL=F futures)
- **Nasdaq** (NQ=F futures)

## How it works
Six strategies score each market from -1 to +1 every day:
- **Trend** — EMA 20/50 crossover + price vs the 50-day average
- **Momentum** — 20-day return scaled by volatility
- **Breakout** — position inside the 20-day range
- **SMC** — Smart Money Concepts on daily bars: swing highs/lows define
  market structure; a close through a swing is a break of structure
  (BOS/CHoCH), a wick through a swing that closes back inside is a
  liquidity sweep scored against the sweep, fair value gaps add a
  smaller signal, and price in the lower half of the swing range
  ("discount") biases long while the upper half ("premium") biases flat
- **Volume** — on-balance volume trend + accumulation/distribution
  (where closes sit in each bar's range, volume-weighted), boosted when
  a move happens on above-average volume
- **VWAP** — rolling 20-day volume-weighted average price (daily bars,
  so not an intraday session VWAP). Above a rising VWAP scores long,
  below a falling VWAP scores flat

The bot re-learns each strategy's weight from how well its signals lined
up with actual moves over the last 60 days — that's the adaptive/"AI"
part, and it means a voter that stops working gets down-weighted per
market. It is long/flat only (shorting these trending markets hurt badly
in testing), caps any single market at 50% of equity, uses no leverage,
and halts after a 15% drawdown.

## Trade management: SMC + ICT 15m, >=2 trades/day
Paper trading runs discrete trades, not continuous rebalancing:
- **Entry (5 OR 15m, Duke's choice 2026-12-26):** either timeframe
  shows score ≥ +0.35 with SMC and ICT confirming, 5m entry,
  filled at the
  next bar's open in backtests (latest close in live paper cycles).
  Single gates and other mixes remain in `backtest-rr` for comparison.
- **Stop:** SMC invalidation under the last swing low, bounded to
  0.75–1.5× ATR(14) so the target stays reachable when the swing is far
- **Size:** risk-based — a stop-out loses ~1% of equity
- **Target:** single **1:4** take-profit; stop moves to breakeven at +1.5R
- **Early exit:** score collapses to ≤ 0; 5-bar cooldown after a stop-out
- If stop and target are both touched in one daily bar, the backtest
  assumes the stop hit first (conservative)

## Backtests (after fees + slippage, $10,000 start)
| Period | Old (3 voters) | New (+SMC/volume/VWAP) |
|---|---|---|
| 2y (2025-04–2026-12) | +28.2%, Sharpe 1.51, max DD 6.1% | +23.4%, Sharpe 1.46, max DD 5.6% |
| 5y | +34.0%, Sharpe 0.70, max DD 9.0% | +26.3%, Sharpe 0.63, max DD 8.4% |
| 10y | +27.6%, Sharpe 0.36, max DD 15.2% (halted) | +79.7%, Sharpe 0.76, max DD 13.5% |

Read that honestly: the new voters lag in strong bull runs (confirmation
arrives late) but protected capital much better over the full 10 years.
Buy-and-hold still beat both over every period (Nasdaq +64% in the 2y
window alone) because the bot often sits partly in cash. Its edge, if
any, is lower drawdown and sitting out downtrends — not magic returns.
Past performance does not guarantee future results.

### Entry gates compared (same 1:4 exits, clean test)
| Period | SMC | ICT | VP+VWAP | ALL 3 confirm | Average mix |
|---|---|---|---|---|---|
| 2y | +19.7%, DD 6.6%, win 30% | +11.3%, DD 5.8%, win 33% | +20.3%, DD 8.5%, win 30% | +15.9%, **DD 4.4%, win 41%, +0.72R avg** | +18.2%, DD 8.5%, win 31% |
| 5y | +33.3%, DD 11.3%, win 31% | +17.0%, DD 8.3%, win 35% | +28.2%, DD 8.5%, win 30% | +23.5%, **DD 6.8%, win 38%** | +32.1%, DD 8.5%, win 31% |
| 10y | +108.1%, DD 14.6%, win 32% | +58.7%, DD 9.9%, win 34% | +99.6%, DD 13.5%, win 31% | +73.2%, **DD 9.8%, win 36%, +0.52R avg** | **+110.4%, Sharpe 0.98, DD 10.6%, win 33%** |

Mixing the upside: requiring all three to individually confirm lifts
the win rate to 36-41% (from ~30-33% single-gate), raises average R and
cuts drawdown roughly in half, at the cost of fewer trades and lower
total return. The average-score mix is the best total-return balance
over 10y. At 1.5% risk the all-3 version made +22.0% / +29.6% / +87.6%
with drawdowns back near single-gate levels. All-3 confirmation with a
1:3 target was also tested and was worse than 1:4 in every period
(2y +11.9% win 40%, 5y +14.7% win 35%, 10y +45.5% win 35%): the win
rate barely moves, so giving up the 4th R just leaves money behind.
Breakeven at +1.5R (vs +2R) improved every period: 2y +17.1% vs
+15.9%, 5y +28.4% vs +23.5%, 10y +76.7% vs +73.2%, Sharpe 0.98.

## Commands
```
python3 bot.py backtest   # rerun the 2-year ensemble backtest
python3 bot.py backtest-rr [2y|5y|10y]  # SMC vs ICT vs VP+VWAP 1:4 backtest
python3 bot.py signal     # today's signals, all six voters + weights
python3 bot.py paper      # one SMC+ICT 1:3 paper-trading cycle
python3 bot.py run        # loop hourly (for a VPS, under systemd)
python3 bot.py report     # account summary + dashboard.html
```

## Rules before real money
1. Paper trade for at least 4 weeks.
2. Only consider going live if it beats holding after costs, with
   drawdowns you can actually stomach.
3. Start tiny. Never trade money you can't afford to lose.

## Timeframe tests (A+ setup)
Daily was the only profitable timeframe (+13.0% / 2y, 40% win at 1:3).
Intraday: 5m -15.0%, 15m -14.5%, 30m -5.3%, 1h -11.8% (2y). MTF mixes
also lost: 5/15/30m all-confirm -2.3% (30m entry, 60d), all-TF
(5m-1d) 1 trade in 60d. Duke chose first the 5/15/30m mix, then 5/15m only, then 5 OR 15m confirmation (5m entry,
backtest -14.4%/60d), for live paper trading anyway; daily mode
remains in the code (`TIMEFRAME_MODE`).

## >=2 trades/day strategy (Duke, 2026-12-26)
Grid search over intraday variants: best with >=2 trades/day is 15m
A+ (score >= 0.5, SMC+ICT confirm), 1:1.5 target, BE at +1R, exit
score <= -0.3. 60d backtest: 129 trades (2.1/day), win 36%, avg
+0.05R, max DD 4.6%; -3.7% after 5bp costs, +1.4% after 1bp costs
(edge is real but thin; costs decide profitability). Split-half:
-0.8% / -2.8% at 5bp. Now live in paper mode.

## Stepped trailing stop (Duke's logic, 2026-12-26)
Daily A+ at 1:3 with stepped trail: at +1R stop moves to -0.5R
(0.5R below entry), at +2R stop moves to +0.5R above entry.
Backtest vs BE@1.5R: 2y +13.7% vs +13.0% (win 46% vs 40%),
10y +54.1% vs +51.9% (win 43% vs 35%, DD 11.5% vs 12.1%).
Now live in paper mode.
