"""Phase 8.1：交易日历、新闻 → 交易日对齐、价格。

对齐规则（Phase 9 防 look-ahead 的地基）：一条新闻归入**第一个收盘时间严格晚于发布时间**的交易日。
- 盘前 / 盘中发布 → 当天；收盘后、周末、节假日发布 → 下一个交易日。
- 收盘时间取 NYSE 日历里**每天实际的 market_close**（UTC），所以半天市（感恩节次日、平安夜 13:00 ET 收盘）
  和夏令时切换都自动正确 —— 写死 16:00 ET 会把半天市 13:00–16:00 的新闻错放到当天。
- 正好在收盘那一刻发布的算下一天（收盘价已经定了，它影响不到）。
"""
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

INDEX_ETFS = ("SPY", "QQQ", "DIA")


def sessions(start, end) -> pd.DataFrame:
    """NYSE 交易日：index = 交易日（naive 日期），列 market_open / market_close（UTC）。含两端。"""
    s = mcal.get_calendar("NYSE").schedule(start_date=pd.Timestamp(start).strftime("%Y-%m-%d"),
                                           end_date=pd.Timestamp(end).strftime("%Y-%m-%d"))
    s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
    s.index.name = "trade_date"
    return s[["market_open", "market_close"]]


def align_to_trading_day(ts_utc: pd.Series, sched: pd.DataFrame | None = None) -> pd.Series:
    """每条新闻 → 它能影响的第一个交易日（naive 日期）。sched 不给就按 ts 的范围自己取。

    sched 必须覆盖到最晚那条新闻之后的第一个交易日，否则那些行是 NaT（调用方应当报错而不是静默丢弃）。
    """
    ts_utc = pd.to_datetime(ts_utc, utc=True)
    if sched is None:
        sched = sessions(ts_utc.min() - pd.Timedelta(days=1), ts_utc.max() + pd.Timedelta(days=10))
    closes = pd.DatetimeIndex(sched["market_close"]).tz_convert("UTC").as_unit("ns")
    ts = pd.DatetimeIndex(ts_utc).as_unit("ns")
    pos = closes.searchsorted(ts, side="right")          # 第一个 close > ts
    ok = pos < len(closes)
    out = np.full(len(ts), np.datetime64("NaT"), dtype="datetime64[ns]")
    out[ok] = sched.index.values[pos[ok]]
    return pd.Series(out, index=ts_utc.index, name="trade_date")


def download_prices(tickers, start, end=None) -> pd.DataFrame:
    """复权 Open / Close，长表：date, symbol, open, close。yfinance 是非官方接口 —— 失败由调用方兜住。"""
    import yfinance as yf
    raw = yf.download(list(tickers), start=pd.Timestamp(start).strftime("%Y-%m-%d"),
                      end=None if end is None else pd.Timestamp(end).strftime("%Y-%m-%d"),
                      auto_adjust=True, progress=False, group_by="column", threads=True)
    if raw is None or raw.empty:
        raise RuntimeError("yfinance returned no data")
    out = (raw[["Open", "Close"]].stack(level=1, future_stack=True)
           .rename(columns={"Open": "open", "Close": "close"})
           .rename_axis(["date", "symbol"]).reset_index().dropna(subset=["close"]))
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    missing = sorted(set(tickers) - set(out["symbol"]))
    if missing:
        raise RuntimeError(f"yfinance returned nothing for {missing}")
    return out.sort_values(["symbol", "date"]).reset_index(drop=True)
