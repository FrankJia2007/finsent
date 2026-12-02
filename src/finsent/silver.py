"""Phase 7.1：silver 候选池 —— 抓取 7–9 月标题 → 去重 → 只留 on-topic → 排除与 gold 重叠的标题。

用法：
  python -m finsent.silver fetch    # watchlist × 2026-07-01..09-30，约 50 分钟；按 symbol 分段存盘，断了重跑会接着抓
  python -m finsent.silver build    # pool → data/silver/candidates.parquet（7.2 交给老师打标签的输入）
  python -m finsent.silver split    # 老师标签 → data/silver/train / val / test.parquet（7.4，分层随机 90/5/5）

设计（CLAUDE.md §6 Phase 7 决定，2026-12-01）：
- **时间上与 gold 不重叠**：gold 池是 2026-10-01..25，silver 用 07-01..09-30。只按「标题完全相同」去掉 gold
  挡不住同一事件换个媒体、换种写法的近重复；按时间切开从根上避免，同时是「过去训练、未来测试」的真实评估。
- 保险：再按规范化标题，排除出现在**整个** 10 月 gold 池里的任何标题（不只是抽中的 300 条）——转载可能跨期。
- **只用 on-topic**（`news.mentions_symbol()`，与 gold / Phase 8 同一定义）：gold 的 off-topic 标签是针对被 tag
  的 symbol 打的，而模型看不到 symbol；拿 off-topic 训练等于教学生一个定义错了的任务。
- 去重复用 `gold.dedupe()`：同一标题挂多个 symbol 时优先留标题里提到的那个。
- market_move 行保留（它们是部署分布的一部分）；只记一列 flag，Phase 9 再按需过滤。
"""
import argparse
import re
import time
import unicodedata

import numpy as np
import pandas as pd

from finsent.data import SILVER_DIR
from finsent.gold import POOL as GOLD_POOL, dedupe
from finsent.news import CALL_INTERVAL, WATCHLIST, _days, company_news, is_market_move

START, END = "2026-07-01", "2026-09-30"
PARTS_DIR = SILVER_DIR / "pool_parts"                 # 每个 symbol 一个文件，抓完合并（gitignored）
POOL = SILVER_DIR / "pool_2026-07-09.parquet"
CANDIDATES = SILVER_DIR / "candidates.parquet"
SEED = 7
TEACHER = SILVER_DIR / "teacher_haiku-5-5_zeroshot-low_s0.parquet"    # 7.2 的输出（Haiku 5.5 zero-shot, effort low）
SPLIT_SEED, VAL_FRAC, TEST_FRAC = 0, 0.05, 0.05


def norm_key(h: str) -> str:
    """比 gold.dedupe 的 key 更宽：NFKC、弯引号、标点都抹平 —— 只用来判断「和 gold 是不是同一条」。"""
    h = unicodedata.normalize("NFKC", h).lower().replace("’", "'").replace("‘", "'")
    return " ".join(re.sub(r"[^a-z0-9$%']+", " ", h).split())


def fetch(force: bool):
    if POOL.exists() and not force:
        raise SystemExit(f"{POOL.name} exists — frozen. Use --force to refetch.")
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    n_days = len(list(_days(START, END)))
    todo = [s for s in WATCHLIST if force or not (PARTS_DIR / f"{s}.parquet").exists()]
    print(f"{len(WATCHLIST) - len(todo)} symbols already fetched; {len(todo)} to go, "
          f"{len(todo) * n_days} requests, ~{len(todo) * n_days * CALL_INTERVAL / 60:.0f} min", flush=True)
    for k, sym in enumerate(todo, 1):
        t = time.perf_counter()
        df = company_news(sym, START, END)
        df.to_parquet(PARTS_DIR / f"{sym}.parquet", index=False)
        print(f"[{k}/{len(todo)}] {sym}: {len(df)} headlines ({time.perf_counter() - t:.0f}s)", flush=True)
        time.sleep(CALL_INTERVAL)

    pool = pd.concat([pd.read_parquet(PARTS_DIR / f"{s}.parquet") for s in WATCHLIST], ignore_index=True)
    pool.to_parquet(POOL, index=False)
    days = pool["published_utc"].dt.date
    print(f"\nSaved {POOL}: {len(pool)} rows, {pool['headline'].nunique()} unique headlines, "
          f"{days.min()} → {days.max()}")
    print("per symbol:", pool["symbol"].value_counts().to_dict())
    print("sources:", pool["source"].value_counts().head(8).to_dict())


def build(force: bool):
    if CANDIDATES.exists() and not force:
        raise SystemExit(f"{CANDIDATES.name} exists — labeling may have started. Use --force to rebuild.")
    pool = pd.read_parquet(POOL)
    rng = np.random.default_rng(SEED)
    df = dedupe(pool, rng)
    print(f"pool {len(pool)} rows → {len(df)} unique headlines")

    # 时间窗口自检：pool 里不该有 gold 时间段的行
    assert df["published_utc"].max() < pd.Timestamp("2026-10-01", tz="UTC"), "silver pool overlaps gold period"

    on = df[df["mentions_symbol"]].copy()
    print(f"on-topic: {len(on)} ({len(on) / len(df):.0%}); off-topic dropped: {len(df) - len(on)}")

    gold_keys = set(pd.read_parquet(GOLD_POOL)["headline"].map(norm_key))
    hit = on["headline"].map(norm_key).isin(gold_keys)
    print(f"dropped {int(hit.sum())} headlines that also appear (normalized) in the October gold pool")
    if hit.any():
        print("  e.g.", on.loc[hit, "headline"].head(5).tolist())
    on = on[~hit]

    on["market_move"] = on["headline"].map(is_market_move)
    out = (on.sort_values("published_utc")
             [["id", "symbol", "headline", "source", "url", "published_utc", "market_move"]]
             .reset_index(drop=True))
    out.insert(0, "silver_id", range(1, len(out) + 1))
    out.to_parquet(CANDIDATES, index=False)

    print(f"\nWrote {CANDIDATES}: {len(out)} on-topic headlines")
    print("per symbol:", out["symbol"].value_counts().to_dict())
    print("per month:", out["published_utc"].dt.strftime("%Y-%m").value_counts().sort_index().to_dict())
    print(f"market_move: {out['market_move'].mean():.1%}")
    print("sources:", out["source"].value_counts().head(6).to_dict())


def split(force: bool):
    """7.4：分层随机切分。val 用来选 checkpoint；test 只用来量学生对老师的忠实度（fidelity）——
    对真相的准确度只在 gold 上量。标签 = 老师的预测，失败行（label=-1）在这里剔除并计数。
    已知局限：同一模板的标题（"X (XOM) Gains As Market Dips…"）会同时出现在 train 和 test，
    所以 silver test 上的一致率偏乐观；这正是 gold（时间上分开、人工标注）存在的意义。"""
    from sklearn.model_selection import train_test_split
    paths = {k: SILVER_DIR / f"{k}.parquet" for k in ("train", "val", "test")}
    if any(p.exists() for p in paths.values()) and not force:
        raise SystemExit("silver split exists — frozen (models may have been trained on it). Use --force.")
    t = pd.read_parquet(TEACHER)
    bad = t["label"] < 0
    print(f"{len(t)} teacher labels, {int(bad.sum())} failures dropped")
    t = t[~bad]
    rest, test = train_test_split(t, test_size=TEST_FRAC, stratify=t["label"], random_state=SPLIT_SEED)
    train, val = train_test_split(rest, test_size=VAL_FRAC / (1 - TEST_FRAC), stratify=rest["label"],
                                  random_state=SPLIT_SEED)
    cols = ["silver_id", "sentence", "label", "confidence", "symbol", "published_utc", "market_move"]
    for k, df in [("train", train), ("val", val), ("test", test)]:
        df = df.sort_values("silver_id")[cols].reset_index(drop=True)
        df.to_parquet(paths[k], index=False)
        dist = df["label"].value_counts(normalize=True).sort_index().round(3).tolist()
        print(f"{k:5s} {len(df):6,} rows  neg/neu/pos {dist}  → {paths[k].name}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["fetch", "build", "split"])
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    {"fetch": fetch, "build": build, "split": split}[a.cmd](a.force)


if __name__ == "__main__":
    main()
