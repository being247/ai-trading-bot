"""Dukascopy historical chart data (free datafeed).

Downloads 1-minute bid candles (.bi5, LZMA) per day and aggregates to
the requested timeframe. Instruments:
  Gold   XAUUSD
  Oil    LIGHTCMDUSD (WTI)
  Nasdaq USATECHIDXUSD (NAS100)
Month in the URL is zero-indexed (11 = December).
"""
import concurrent.futures
import lzma
import os
import struct
import time
import urllib.request
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "dukascopy_cache")
INSTRUMENTS = {
    "GC=F": ("XAUUSD", 1000.0),
    "CL=F": ("LIGHTCMDUSD", 1000.0),
    "NQ=F": ("USATECHIDXUSD", 1000.0),
}
BASE = "https://datafeed.dukascopy.com/datafeed"


def _day_file(instrument, day):
    return os.path.join(CACHE, instrument, f"{day:%Y-%m-%d}.bi5")


def _download_day(instrument, day):
    path = _day_file(instrument, day)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    url = (f"{BASE}/{instrument}/{day.year}/{day.month - 1:02d}/{day.day:02d}"
           f"/BID_candles_min_1.bi5")
    data = b""
    for attempt in range(3):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=12) as r:
                data = r.read()
            break
        except Exception:
            time.sleep(2 * (attempt + 1))
    if not data:
        return b""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return data


def fetch_dukascopy(symbol, days=60, minutes=5, end=None):
    """Return OHLCV bars (dicts like bot.fetch) for the last `days` days."""
    instrument, divisor = INSTRUMENTS[symbol]
    end = end or datetime.now(timezone.utc).date()
    day_list = [end - timedelta(days=i) for i in range(days, -1, -1)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        blobs = list(pool.map(lambda d: _download_day(instrument, d), day_list))
    minute_bars = []
    for day, blob in zip(day_list, blobs):
        if not blob:
            continue
        try:
            raw = lzma.decompress(blob)
        except Exception:
            continue
        day_start = int(datetime(day.year, day.month, day.day,
                                 tzinfo=timezone.utc).timestamp())
        for off in range(0, len(raw) - 23, 24):
            t_off, o, c, lo, hi, vol = struct.unpack(">IIIIIf", raw[off:off + 24])
            if o == 0:
                continue
            minute_bars.append({
                "t": day_start + t_off,
                "open": o / divisor, "close": c / divisor,
                "low": lo / divisor, "high": hi / divisor,
                "volume": vol,
            })
    minute_bars.sort(key=lambda b: b["t"])
    # Aggregate to `minutes` bars aligned to UTC epoch.
    span = minutes * 60
    bars = {}
    for b in minute_bars:
        key = b["t"] // span * span
        if key not in bars:
            bars[key] = {"t": key, "open": b["open"], "high": b["high"],
                         "low": b["low"], "close": b["close"],
                         "volume": b["volume"]}
        else:
            agg = bars[key]
            agg["high"] = max(agg["high"], b["high"])
            agg["low"] = min(agg["low"], b["low"])
            agg["close"] = b["close"]
            agg["volume"] += b["volume"]
    out = [bars[k] for k in sorted(bars)]
    for b in out:
        b["date"] = datetime.fromtimestamp(
            b["t"], timezone.utc).strftime("%Y-%m-%d %H:%M")
    return out


if __name__ == "__main__":
    for sym in INSTRUMENTS:
        bars = fetch_dukascopy(sym, days=7, minutes=5)
        if bars:
            print(sym, INSTRUMENTS[sym][0], len(bars), "5m bars",
                  bars[0]["date"], "->", bars[-1]["date"],
                  "last close", bars[-1]["close"])
        else:
            print(sym, "no data")
