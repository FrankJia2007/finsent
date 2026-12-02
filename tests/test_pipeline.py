import pandas as pd

from finsent import pipeline


class FakeScorer:
    def __init__(self):
        self.seen = []

    def __call__(self, heads):
        self.seen += list(heads)
        n = len(heads)
        return pd.DataFrame({"label": ["positive"] * n, "pred": [2] * n,
                             "p_neg": [0.1] * n, "p_neu": [0.2] * n, "p_pos": [0.7] * n})


def _raw():
    return pd.DataFrame({
        "id": [1, 1, 2, 3],
        "published_utc": pd.to_datetime(["2026-12-01 15:00", "2026-12-01 15:00",
                                         "2026-12-01 22:00", "2026-12-02 01:00"], utc=True),
        "symbol": ["AAPL", "MSFT", "AAPL", "NVDA"],
        "headline": ["Apple and Microsoft sign deal", "Apple and Microsoft sign deal",
                     "Dow futures slip", "Nvidia shares jump 5%"],
        "source": ["Yahoo"] * 4, "url": ["u1", "u1", "u2", "u3"],
    })


def test_ingest_is_idempotent_and_scores_only_on_topic(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "NEWS_DIR", tmp_path / "news")
    fake = FakeScorer()
    s1 = pipeline.ingest(_raw(), "live", pd.Timestamp("2026-12-02 22:00", tz="UTC"), {"scorer": fake})
    # 4 行；off-topic 的 "Dow futures slip" 不打分；同一标题挂两个 symbol 只算一次分
    assert (s1["n_new"], s1["n_new_on_topic"], s1["n_scored"]) == (4, 3, 2)
    assert sorted(fake.seen) == ["Apple and Microsoft sign deal", "Nvidia shares jump 5%"]

    s2 = pipeline.ingest(_raw(), "live", pd.Timestamp("2026-12-03 22:00", tz="UTC"), {"scorer": fake})
    assert (s2["n_new"], s2["n_scored"]) == (0, 0)

    store = pipeline.load_store()
    assert len(store) == 4
    assert store["fetched_utc"].eq(pd.Timestamp("2026-12-02 22:00", tz="UTC")).all()   # 第一次抓到的时间
    r = store.set_index(["id", "symbol"])
    assert pd.isna(r.loc[(2, "AAPL"), "score"])                                         # off-topic
    assert abs(r.loc[(1, "MSFT"), "score"] - 0.6) < 1e-9
    assert bool(r.loc[(3, "NVDA"), "market_move"])
    # 12-01 22:00 UTC 是收盘后 → 12-02；12-02 01:00 UTC 也 → 12-02
    assert r["trade_date"].dt.strftime("%Y-%m-%d").tolist() == ["2026-12-01", "2026-12-01", "2026-12-02", "2026-12-02"]
    # 两个 UTC 发布日 → 两个分区文件
    assert sorted(p.name for p in (tmp_path / "news").iterdir()) == ["2026-12-01.parquet", "2026-12-02.parquet"]


def test_aggregates_dedupe_headlines(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "NEWS_DIR", tmp_path / "news")
    pipeline.ingest(_raw(), "live", pd.Timestamp("2026-12-02 22:00", tz="UTC"), {"scorer": FakeScorer()})
    agg = pipeline.build_aggregates(pipeline.load_store(), pd.Timestamp("2026-12-02 22:00", tz="UTC"))
    d = agg["daily"].set_index(agg["daily"]["trade_date"].dt.strftime("%Y-%m-%d"))
    assert d.loc["2026-12-01", "n_news"] == 1          # 同一标题挂在 AAPL、MSFT 下，大盘只算一次
    assert d.loc["2026-12-02", "n_ex_mm"] != d.loc["2026-12-02", "n_ex_mm"]   # 唯一一条是 market_move → NaN
    assert len(agg["tick"]) == 3                        # 个股层面各算各的


def test_volume_alerts_compare_same_weekday():
    days = pd.date_range("2026-11-02", "2026-12-06", freq="D")          # 5 整周，周一开始
    n = [300 if d.day_of_week >= 5 else 1200 for d in days]               # 周末天然少
    n[-10] = 400                                                         # 11-27 周五 → 断流
    vol = pd.DataFrame({"pub_date": days, "source": "Yahoo", "n": n})
    as_of = pd.Timestamp("2026-12-07 22:00", tz="UTC")
    assert pipeline.volume_alerts(vol, as_of, recent_days=14) == ["2026-11-27"]   # 周末不误报
