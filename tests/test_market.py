import pandas as pd

from finsent.market import align_to_trading_day, sessions


def _align(*utc):
    ts = pd.Series(pd.to_datetime(list(utc), utc=True))
    return align_to_trading_day(ts).dt.strftime("%Y-%m-%d").tolist()


def test_regular_day_winter():
    # 2026-12-02 周三，EST：收盘 16:00 ET = 21:00 UTC
    assert _align("2026-12-02 13:00",      # 08:00 ET 盘前 → 当天
                  "2026-12-02 20:59",      # 15:59 ET → 当天
                  "2026-12-02 21:00",      # 正好收盘 → 下一天
                  "2026-12-02 23:30") == ["2026-12-02", "2026-12-02", "2026-12-03", "2026-12-03"]


def test_dst_summer():
    # 2026-07-15 周三，EDT：收盘 16:00 ET = 20:00 UTC —— 写死 21:00 UTC 会错
    assert _align("2026-07-15 19:59", "2026-07-15 20:30") == ["2026-07-15", "2026-07-16"]


def test_weekend_and_holiday():
    # 周六 → 周一；感恩节 2026-11-26（周四休市）→ 周五 11-27
    assert _align("2026-10-24 22:00", "2026-11-26 15:00") == ["2026-10-26", "2026-11-27"]


def test_half_day():
    # 2026-11-27 半天市 13:00 ET = 18:00 UTC 收盘；17:00 UTC → 当天，19:00 UTC → 下周一
    assert _align("2026-11-27 17:00", "2026-11-27 19:00") == ["2026-11-27", "2026-11-30"]
    # 平安夜半天市，圣诞休市 → 12-28 周一
    assert _align("2026-12-24 18:30") == ["2026-12-28"]


def test_sessions_index_is_naive_dates():
    s = sessions("2026-11-23", "2026-11-30")
    assert s.index.tz is None
    assert [d.strftime("%m-%d") for d in s.index] == ["11-23", "11-24", "11-25", "11-27", "11-30"]
