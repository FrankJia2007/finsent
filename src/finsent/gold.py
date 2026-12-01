"""Phase 6.3b：构建 gold set —— 抓取候选池 → 分层抽样 → 校验标注。

用法：
  python -m finsent.gold fetch     # watchlist × 2026-10-01..10-25 → data/gold/pool_2026-10.parquet（约 14 分钟）
  python -m finsent.gold sample    # 分层抽样 300 条 → to_label.csv（给你标）+ sample_meta.parquet（抽样权重）
  python -m finsent.gold check     # 标注中 / 标完后：校验取值、看进度和分布（不涉及任何模型预测）

抽样设计（labeling_guide.md §7）：
- 去重：同一标题挂在多个 symbol 下只留一行，优先留标题里明确提到的那个 symbol（视角最清楚）
- 分层：mentions_symbol=True 抽 200（on-topic，主结论 + 选 teacher），False 抽 100（off-topic，Phase 8 设计用）
- 每层内每个 symbol 有上限，防止 NVDA 这类高产 symbol 占满 gold set
- 每行记录抽样权重 = 该 (层, symbol) 格子的池中数量 / 抽中数量 → 6.4 可以算「按真实分布加权」的分数
"""
import argparse
import math

import numpy as np
import pandas as pd

from finsent.data import GOLD_DIR, GOLD_N
from finsent.news import WATCHLIST, fetch_watchlist, is_market_move, mentions_symbol

START, END = "2026-10-01", "2026-10-25"      # silver 池用 7–9 月，两段时间不重叠
POOL = GOLD_DIR / "pool_2026-10.parquet"
TO_LABEL = GOLD_DIR / "to_label.csv"
LABELED = GOLD_DIR / "labeled.csv"
META = GOLD_DIR / "sample_meta.parquet"
N_ON, N_OFF, SEED = 200, 100, 42
# gold set = 抽样结果里 gold_id ≤ N_GOLD 的行（2026-12-01 决定从 300 减到 200，标注工作量）。
# to_label.csv 在抽样时已随机打乱，所以前 200 行本身就是一个随机子集；按 id 截断而不是按内容挑，
# 也不重新抽样 → 不会有「看过标题再决定要哪些」的选择偏差。gold_id 201–300 不标、不用。
N_GOLD = GOLD_N        # 定义在 data.py（Colab 上的打分代码也要用）
CAP_FACTOR = 2           # 每个 symbol 在一层内最多抽 2 × 平均份额
LABELS = ["negative", "neutral", "positive"]
ALIASES = {"neg": "negative", "neu": "neutral", "pos": "positive"}


def fetch(force: bool):
    if POOL.exists() and not force:
        raise SystemExit(f"{POOL.name} exists — the pool is frozen once sampled. Use --force to refetch.")
    df = fetch_watchlist(START, END, WATCHLIST)
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(POOL, index=False)
    print(f"Saved {POOL}: {len(df)} rows, {df['headline'].nunique()} unique headlines")


def dedupe(pool: pd.DataFrame, rng) -> pd.DataFrame:
    df = pool.copy()
    df["mentions_symbol"] = [mentions_symbol(h, s) for h, s in zip(df["headline"], df["symbol"])]
    df["key"] = df["headline"].str.lower().str.split().str.join(" ")
    df["_r"] = rng.random(len(df))
    # 先按「是否提到」降序、再随机：同一标题优先保留提到的那个 symbol，平局随机
    df = df.sort_values(["mentions_symbol", "_r"], ascending=[False, True])
    return df.drop_duplicates("key").drop(columns=["key", "_r"]).reset_index(drop=True)


def stratum_sample(df: pd.DataFrame, n: int, rng) -> pd.DataFrame:
    cap = math.ceil(CAP_FACTOR * n / df["symbol"].nunique())
    capped = (df.sample(frac=1, random_state=rng.integers(1 << 31))
                .groupby("symbol", group_keys=False).head(cap))
    if len(capped) < n:
        raise SystemExit(f"only {len(capped)} rows under cap {cap}, need {n}")
    out = capped.sample(n, random_state=rng.integers(1 << 31))
    # 抽样权重：池中格子大小 / 抽中数量（Horvitz–Thompson），用来还原真实分布
    pop = df["symbol"].value_counts()
    got = out["symbol"].value_counts()
    out = out.assign(weight=out["symbol"].map(pop / got), cap=cap)
    return out


def sample(force: bool):
    if TO_LABEL.exists() and not force:
        raise SystemExit(f"{TO_LABEL.name} exists. Use --force to resample (only before labeling starts!).")
    pool = pd.read_parquet(POOL)
    rng = np.random.default_rng(SEED)
    df = dedupe(pool, rng)
    on, off = df[df["mentions_symbol"]], df[~df["mentions_symbol"]]
    print(f"pool {len(pool)} rows → {len(df)} unique headlines; mentions symbol: {len(on)} "
          f"({len(on) / len(df):.0%}), not: {len(off)}")

    s = pd.concat([stratum_sample(on, N_ON, rng).assign(stratum="on_topic"),
                   stratum_sample(off, N_OFF, rng).assign(stratum="off_topic")])
    s = s.sample(frac=1, random_state=SEED).reset_index(drop=True)    # 打乱：两层、各 symbol 混在一起标
    s.insert(0, "gold_id", range(1, len(s) + 1))

    print(f"caps per symbol: on_topic {s.loc[s.stratum == 'on_topic', 'cap'].iloc[0]}, "
          f"off_topic {s.loc[s.stratum == 'off_topic', 'cap'].iloc[0]}")
    print("per symbol:", s["symbol"].value_counts().to_dict())
    print("weighted on_topic share (should match pool):",
          f"{s.loc[s.stratum == 'on_topic', 'weight'].sum() / s['weight'].sum():.0%}")
    print("sources:", s["source"].value_counts().head(6).to_dict())

    lab = s[["gold_id", "headline", "symbol", "source", "published_utc"]].assign(label="", note="", conf="")
    lab["published_utc"] = lab["published_utc"].dt.strftime("%Y-%m-%d %H:%M")
    lab.to_csv(TO_LABEL, index=False, encoding="utf-8-sig")
    s[["gold_id", "id", "symbol", "headline", "url", "published_utc", "mentions_symbol",
       "stratum", "weight"]].to_parquet(META, index=False)
    print(f"\nWrote {TO_LABEL} ({len(s)} rows to label) and {META}")


def gold_meta() -> pd.DataFrame:
    """gold_id ≤ N_GOLD 的抽样元数据，权重按子集重算。

    原权重 = 格子池中数量 / 300 条里抽中数量，所以 池中数量 = 原权重 × 抽中数量。子集里每格重新除以
    子集抽中数量；子集里没有出现的 (层, symbol) 格子，其池中数量平摊到同层其余格子（每层权重和 = 该层池中数量）。
    """
    meta = pd.read_parquet(META)
    cell = ["stratum", "symbol"]
    pop = meta.groupby(cell)["weight"].first() * meta.groupby(cell).size()
    sub = meta[meta["gold_id"] <= N_GOLD].copy()
    sub["weight"] = [pop[(s, y)] / n for s, y, n in
                     zip(sub["stratum"], sub["symbol"], sub.groupby(cell)["gold_id"].transform("size"))]
    stratum_pop = pop.groupby(level="stratum").sum()
    sub["weight"] *= sub["stratum"].map(stratum_pop / sub.groupby("stratum")["weight"].sum())
    return sub.reset_index(drop=True)


def read_labels(path=None, require_complete=True) -> pd.DataFrame:
    path = path or (LABELED if LABELED.exists() else TO_LABEL)
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    df = df[df["gold_id"].astype(int) <= N_GOLD].reset_index(drop=True)
    df["label"] = df["label"].str.strip().str.lower().replace(ALIASES)
    df["conf"] = df["conf"].str.strip().str.lower().replace({"h": "high", "l": "low"})   # strip() 也去掉 \xa0
    df["note"] = df["note"].str.strip()
    done = df["label"] != ""
    bad_label = df[done & ~df["label"].isin(LABELS)]
    bad_conf = df[done & ~df["conf"].isin(["high", "low"])]
    problems = []
    if len(bad_label):
        problems.append(f"label not in {LABELS}: gold_id {bad_label['gold_id'].tolist()[:20]}")
    if len(bad_conf):
        problems.append(f"conf must be high/low (or h/l) on labeled rows: gold_id {bad_conf['gold_id'].tolist()[:20]}")
    if require_complete and not done.all():
        problems.append(f"{(~done).sum()} rows unlabeled")
    if problems:
        raise SystemExit(f"{path.name}:\n  " + "\n  ".join(problems))
    # market_move = 规则（news.is_market_move）∪ 标注时手写在 note 里的 market_move（2026-12-01 决定）
    df["market_move"] = df["headline"].map(is_market_move) | df["note"].str.contains("market_move")
    return df


def check():
    path = LABELED if LABELED.exists() else TO_LABEL
    df = read_labels(path, require_complete=False)
    done = df[df["label"] != ""]
    meta = gold_meta()[["gold_id", "stratum"]].astype({"gold_id": str})
    done = done.merge(meta, on="gold_id")
    print(f"{path.name}: {len(done)}/{len(df)} labeled, no format problems")
    # 标完之前不显示标签分布：看到「neutral 已经很多了」会影响后面的判断
    if len(done) == len(df):
        print(pd.crosstab(done["stratum"], done["label"], margins=True).to_string())
        manual = done["note"].str.contains("market_move")
        print(f"conf=low: {(done['conf'] == 'low').sum()}   market_move: {done['market_move'].sum()} "
              f"(rule {done['headline'].map(is_market_move).sum()}, manual note {manual.sum()}, "
              f"both {(manual & done['headline'].map(is_market_move)).sum()})")
        print(pd.crosstab(done["stratum"], done["market_move"].map({True: "market_move", False: "other"}),
                          margins=True).to_string())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["fetch", "sample", "check"])
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    {"fetch": lambda: fetch(args.force), "sample": lambda: sample(args.force), "check": check}[args.cmd]()


if __name__ == "__main__":
    main()
