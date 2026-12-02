"""Phase 8.2：每日流水线 —— 抓 watchlist 新闻 → 打 flag → 给 on-topic 新行打分 → 对齐交易日 → 存储 → 聚合 → 价格。

用法：
  python -m finsent.pipeline run [--lookback 3]     # 每日任务（GitHub Actions）：抓最近 N+1 个 UTC 日
  python -m finsent.pipeline backfill               # 一次性：导入两个冻结 pool（Jul–Oct 25）+ 补抓 10-26 → 昨天
  python -m finsent.pipeline aggregate              # 只重算聚合表 + 价格，不抓不打分

设计（CLAUDE.md §6 Phase 8，2026-12-02 与用户确定）：
- **幂等**：key = (id, symbol)，已存在的行不会重复写入、不会重新打分。每天重抓最近几天是为了补上 Finnhub 晚到的条目。
- **只给 on-topic 打分**（`mentions_symbol()`，和 Phase 6/7 同一个定义）；off-topic 行也存，但 score 为空，只用来监控数据量。
  不用 `market_news()`：没有历史可回填、没有 symbol、gold / silver 都没验证过这类标题。
- 存储按**发布日（UTC）分区**：data/live/news/YYYY-MM-DD.parquet。每天的 commit 只改最近几个 ~100 KB 的文件，
  而不是把一个越来越大的文件整份写进 git 历史。
- flag：`market_move`（Phase 9 主指标去掉它：价格回声）、`in_gold`（gold 抽样的 300 条，看板逐条视图隐藏，盲评门槛）、
  `in_silver_train`（学生训练时见过 → 分数是 in-sample 的，Phase 9 要做只用 10 月之后的稳健性检验）。
- `fetched_utc` = 第一次抓到的时间（只有 live 行有；pool / 回填为空）：Phase 9 可以做「当时实际可得」的检验。
- `model` = HF repo@revision，钉死版本；换模型时这一列能暴露分数断层。
"""
import argparse
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd

from finsent import news
from finsent.data import GOLD_DIR, LIVE_DIR, SILVER_DIR
from finsent.gold import POOL as GOLD_POOL
from finsent.market import INDEX_ETFS, download_prices, sessions, align_to_trading_day
from finsent.news import WATCHLIST, fetch_watchlist, is_market_move, mentions_symbol
from finsent.silver import POOL as SILVER_POOL, norm_key

NEWS_DIR = LIVE_DIR / "news"
DAILY_MARKET = LIVE_DIR / "daily_market.parquet"
TICKER_DAILY = LIVE_DIR / "ticker_daily.parquet"
SOURCE_VOLUME = LIVE_DIR / "source_volume.parquet"
PRICES = LIVE_DIR / "prices.parquet"
RUNS_LOG = LIVE_DIR / "runs.csv"

MODEL_REPO = "Frankjia2007/finsent-modernbert"
MODEL_REVISION = "7a111772e3cdc36c42150910bf7dcd8257171718"     # HF commit，2026-12-02 上传的 silver+pb s1
MODEL_TAG = f"{MODEL_REPO}@{MODEL_REVISION[:7]}"
LOOKBACK_DAYS = 3
BACKFILL_START = "2026-10-26"          # 两个 pool 覆盖 07-01 → 10-25（UTC），从这里接着抓
Z_WINDOW = 30                          # sentiment_z：相对前 30 个交易日（不含当天）
LOW_VOLUME_RATIO = 0.5                 # 某天总条数 < 前 28 天中位数的一半 → 告警（8 月 Yahoo 断流那种）

STORE_COLS = ["id", "published_utc", "symbol", "headline", "source", "url", "origin", "fetched_utc",
              "on_topic", "market_move", "in_gold", "in_silver_train", "trade_date",
              "label", "p_neg", "p_neu", "p_pos", "score", "model"]


# ---------- flags ----------

_REF = {}


def _ref_keys():
    """gold 抽样的 300 条（含未标注的 201–300，保留以后加标的选项）和 silver train 的标题，用 silver.norm_key 匹配。"""
    if not _REF:
        g = pd.read_csv(GOLD_DIR / "to_label.csv", encoding="utf-8-sig")
        _REF["gold"] = set(g["headline"].astype(str).map(norm_key))
        _REF["silver_train"] = set(pd.read_parquet(SILVER_DIR / "train.parquet")["sentence"].astype(str).map(norm_key))
    return _REF["gold"], _REF["silver_train"]


def annotate(raw: pd.DataFrame, origin: str, fetched_utc=None) -> pd.DataFrame:
    df = raw[news.COLUMNS].drop_duplicates(["id", "symbol"]).reset_index(drop=True)
    df["published_utc"] = pd.to_datetime(df["published_utc"], utc=True).dt.as_unit("us")
    df["origin"] = origin
    df["fetched_utc"] = pd.Series(pd.Timestamp(fetched_utc) if fetched_utc is not None else pd.NaT,
                                  index=df.index, dtype="datetime64[us, UTC]")
    gold, silver = _ref_keys()
    k = df["headline"].astype(str).map(norm_key)
    df["on_topic"] = [mentions_symbol(h, s) for h, s in zip(df["headline"], df["symbol"])]
    df["market_move"] = df["headline"].map(is_market_move)
    df["in_gold"] = k.isin(gold)
    df["in_silver_train"] = k.isin(silver)
    df["trade_date"] = align_to_trading_day(df["published_utc"]).astype("datetime64[us]")
    if df["trade_date"].isna().any():
        raise RuntimeError("some headlines could not be aligned to a trading day")
    return df


# ---------- store ----------

def _day_path(d) -> "Path":
    return NEWS_DIR / f"{pd.Timestamp(d):%Y-%m-%d}.parquet"


def load_store() -> pd.DataFrame:
    files = sorted(NEWS_DIR.glob("*.parquet"))
    if not files:
        return pd.DataFrame(columns=STORE_COLS)
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def _score(df: pd.DataFrame, scorer_box: dict) -> pd.DataFrame:
    """给 on-topic 行打分；同一标题只算一次（学生看不到 symbol，所以同标题同分）。"""
    for c in ["label", "model"]:
        df[c] = pd.Series(pd.NA, index=df.index, dtype="string")
    for c in ["p_neg", "p_neu", "p_pos", "score"]:
        df[c] = np.nan
    heads = df.loc[df["on_topic"], "headline"].astype(str).unique().tolist()
    if not heads:
        return df, 0, float("nan")
    if "scorer" not in scorer_box:
        from finsent.predict import load_scorer
        scorer_box["scorer"] = load_scorer(MODEL_REPO, revision=MODEL_REVISION)
    score = scorer_box["scorer"]
    t, parts = time.perf_counter(), []
    for i in range(0, len(heads), 5000):
        parts.append(score(heads[i:i + 5000]))
        if len(heads) > 5000:
            print(f"  scored {min(i + 5000, len(heads))}/{len(heads)}")
    ms = (time.perf_counter() - t) / len(heads) * 1000
    s = pd.concat(parts, ignore_index=True)
    s.index = heads
    m = df["on_topic"]
    h = df.loc[m, "headline"].astype(str)
    df.loc[m, "label"] = h.map(s["label"]).values
    for c in ["p_neg", "p_neu", "p_pos"]:
        df.loc[m, c] = h.map(s[c]).values
    df.loc[m, "score"] = df.loc[m, "p_pos"] - df.loc[m, "p_neg"]
    df.loc[m, "model"] = MODEL_TAG
    return df, len(heads), ms


def ingest(raw: pd.DataFrame, origin: str, fetched_utc=None, scorer_box: dict | None = None) -> dict:
    """把一批原始新闻并入存储（幂等）。返回统计。"""
    scorer_box = {} if scorer_box is None else scorer_box
    df = annotate(raw, origin, fetched_utc)
    df["_day"] = df["published_utc"].dt.strftime("%Y-%m-%d")
    existing = {}
    for d in df["_day"].unique():
        p = _day_path(d)
        if p.exists():
            existing[d] = pd.read_parquet(p)
    seen = set()
    for old in existing.values():
        seen.update(zip(old["id"], old["symbol"]))
    new = df[[(i, s) not in seen for i, s in zip(df["id"], df["symbol"])]].copy()
    new, n_scored, ms = _score(new, scorer_box)
    NEWS_DIR.mkdir(parents=True, exist_ok=True)
    for d, part in new.groupby("_day"):
        out = pd.concat([existing.get(d), part[STORE_COLS]], ignore_index=True) if d in existing else part[STORE_COLS]
        out.sort_values(["published_utc", "symbol", "id"]).reset_index(drop=True).to_parquet(_day_path(d), index=False)
    stats = {"n_fetched": len(df), "n_new": len(new), "n_new_on_topic": int(new["on_topic"].sum()),
             "n_scored": n_scored, "ms_per_headline": round(ms, 2) if n_scored else np.nan}
    print(f"[{origin}] {stats}")
    return stats


# ---------- aggregates ----------

def build_aggregates(store: pd.DataFrame, as_of: pd.Timestamp) -> dict:
    on = store[store["on_topic"] & store["score"].notna()].copy()
    on["k"] = on["headline"].astype(str).map(norm_key)
    sched = sessions(store["trade_date"].min() - pd.Timedelta(days=10), store["trade_date"].max() + pd.Timedelta(days=1))

    # 个股：同一 symbol 同一交易日内，同一标题只算一次
    t = on.drop_duplicates(["trade_date", "symbol", "k"])
    tick = t.groupby(["trade_date", "symbol"]).agg(sentiment=("score", "mean"), n_news=("score", "size"))
    tx = t[~t["market_move"]].groupby(["trade_date", "symbol"]).agg(
        sentiment_ex_mm=("score", "mean"), n_ex_mm=("score", "size"))
    tick = tick.join(tx).reset_index()

    # 大盘：同一交易日内同一标题只算一次（挂在多个 symbol 下的同一篇文章不重复计）
    m = on.drop_duplicates(["trade_date", "k"])
    daily = m.groupby("trade_date").agg(
        sentiment=("score", "mean"), n_news=("score", "size"),
        pos_share=("label", lambda s: (s == "positive").mean()),
        neg_share=("label", lambda s: (s == "negative").mean()),
        silver_train_share=("in_silver_train", "mean"))
    mx = m[~m["market_move"]].groupby("trade_date")["score"].agg(["mean", "size"])
    daily["sentiment_ex_mm"], daily["n_ex_mm"] = mx["mean"], mx["size"]
    daily["sentiment_ew"] = tick.groupby("trade_date")["sentiment"].mean()   # 各股等权（NVDA 一家约占 10% 标题）
    prev = daily["sentiment"].shift(1).rolling(Z_WINDOW, min_periods=10)
    daily["sentiment_z"] = (daily["sentiment"] - prev.mean()) / prev.std()
    # partial：交易日窗口（上一收盘 → 本收盘）没被数据完整覆盖 —— 还没收盘，或窗口起点早于数据起点
    close = sched["market_close"].reindex(daily.index)
    prev_close = sched["market_close"].shift(1).reindex(daily.index)
    daily["partial"] = (close > as_of).values | (prev_close < store["published_utc"].min()).values
    daily = daily.reset_index()

    vol = (store.assign(pub_date=store["published_utc"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize())
           .groupby(["pub_date", "source"]).size().rename("n").reset_index())
    return {"daily": daily, "tick": tick, "vol": vol}


def volume_alerts(vol: pd.DataFrame, as_of: pd.Timestamp, recent_days: int = 7) -> list[str]:
    """完整的 UTC 日里，总条数 < 过去 4 周**同一个星期几**中位数一半的日子（只报最近 7 天，免得旧告警每天重复）。

    和同一个星期几比：周末只有工作日的 ~1/4（2026-11 实测 ~340 vs ~1,250 行/天），
    拿前 28 天的整体中位数当基准会让每个周末都误报（回填时 11-28/29 就是这样）。
    NYSE 全天休市的工作日（感恩节 11-26：696 行，约同星期几的一半）是预期内的低量，不报。
    """
    tot = vol.groupby("pub_date")["n"].sum()
    tot = tot[tot.index < as_of.tz_convert("UTC").tz_localize(None).normalize()]
    base = pd.concat([tot.shift(freq=f"{7 * w}D") for w in range(1, 5)], axis=1).reindex(tot.index)
    base = base.median(axis=1).where(base.notna().sum(axis=1) >= 2)
    low = tot[tot < LOW_VOLUME_RATIO * base].index
    if len(low):
        open_days = sessions(low.min(), low.max()).index
        low = low[(low.day_of_week >= 5) | low.isin(open_days)]      # 去掉工作日里的休市日
    return [f"{d:%Y-%m-%d}" for d in low if d > tot.index.max() - pd.Timedelta(days=recent_days)]


def update_prices(store: pd.DataFrame, as_of: pd.Timestamp) -> bool:
    """整份重下（分红会改写复权历史），只保留已经收盘的交易日。失败就保留旧文件，不拖垮新闻那一步。"""
    try:
        start = store["trade_date"].min() - pd.Timedelta(days=10)
        px = download_prices(list(INDEX_ETFS) + list(WATCHLIST), start)
        sched = sessions(start, as_of + pd.Timedelta(days=1))
        closed = sched.index[sched["market_close"] <= as_of]
        px = px[px["date"].isin(closed)]
        px.to_parquet(PRICES, index=False)
        return True
    except Exception as e:  # noqa: BLE001 —— yfinance 的失败形式很多，这里只需要不中断
        print(f"[warn] price download failed, keeping previous {PRICES.name}: {e!r}")
        return False


def finish(mode: str, stats: list[dict], fetch_range: tuple, prices: bool = True):
    as_of = pd.Timestamp.now(tz="UTC")
    store = load_store()
    agg = build_aggregates(store, as_of)
    agg["daily"].to_parquet(DAILY_MARKET, index=False)
    agg["tick"].to_parquet(TICKER_DAILY, index=False)
    agg["vol"].to_parquet(SOURCE_VOLUME, index=False)
    prices_ok = update_prices(store, as_of) if prices else None
    alerts = volume_alerts(agg["vol"], as_of)
    if alerts:
        print(f"[warn] low news volume on {alerts} — check per-source counts (Finnhub feed outage?)")
    ms = [s["ms_per_headline"] for s in stats if s.get("n_scored")]
    row = {"run_utc": as_of.strftime("%Y-%m-%d %H:%M:%S"), "mode": mode,
           "fetch_start": fetch_range[0], "fetch_end": fetch_range[1],
           **{k: sum(s[k] for s in stats) for k in ["n_fetched", "n_new", "n_new_on_topic", "n_scored"]},
           "ms_per_headline": round(float(np.mean(ms)), 2) if ms else np.nan,
           "model": MODEL_TAG, "truncated": ";".join(news.TRUNCATED), "low_volume_days": ";".join(alerts),
           "prices_ok": prices_ok, "store_rows": len(store), "last_trade_date": f"{agg['daily']['trade_date'].max():%Y-%m-%d}"}
    log = pd.read_csv(RUNS_LOG) if RUNS_LOG.exists() else pd.DataFrame()
    pd.concat([log, pd.DataFrame([row])], ignore_index=True).to_csv(RUNS_LOG, index=False)
    print({k: row[k] for k in ["n_new", "n_scored", "ms_per_headline", "store_rows", "last_trade_date", "prices_ok"]})


# ---------- entry points ----------

def run(lookback: int = LOOKBACK_DAYS):
    now = pd.Timestamp.now(tz="UTC")
    start, end = (now - pd.Timedelta(days=lookback)).strftime("%Y-%m-%d"), now.strftime("%Y-%m-%d")
    raw = fetch_watchlist(start, end)
    stats = [ingest(raw, "live", fetched_utc=now)]
    finish("run", stats, (start, end))


def backfill(start: str = BACKFILL_START, end: str | None = None, chunk_days: int = 7):
    """两个 pool 原样导入（不重抓），再按周补抓 start → end（默认昨天）。中断后重跑：已存在的行跳过，不重复打分。"""
    box, stats = {}, []
    for path, origin in [(SILVER_POOL, "pool_silver"), (GOLD_POOL, "pool_gold")]:
        stats.append(ingest(pd.read_parquet(path), origin, scorer_box=box))
    end = end or (date.today() - timedelta(days=1)).isoformat()
    d = date.fromisoformat(start)
    while d <= date.fromisoformat(end):
        e = min(d + timedelta(days=chunk_days - 1), date.fromisoformat(end))
        print(f"\nbackfill fetch {d} → {e}")
        stats.append(ingest(fetch_watchlist(d.isoformat(), e.isoformat()), "backfill", scorer_box=box))
        d = e + timedelta(days=1)
    finish("backfill", stats, ("2026-07-01", end))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--lookback", type=int, default=LOOKBACK_DAYS, help="also refetch this many earlier UTC days")
    b = sub.add_parser("backfill")
    b.add_argument("--start", default=BACKFILL_START)
    b.add_argument("--end", default=None, help="inclusive, default yesterday")
    sub.add_parser("aggregate")
    a = p.parse_args()
    if a.cmd == "run":
        run(a.lookback)
    elif a.cmd == "backfill":
        backfill(a.start, a.end)
    else:
        finish("aggregate", [], ("", ""))


if __name__ == "__main__":
    main()
