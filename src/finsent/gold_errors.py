"""Phase 6.4 错误分析：gold=neutral 的 on-topic 标题，模型为什么给它们打了情绪？

用法：
  python -m finsent.gold_errors make     # → data/gold/error_coding.csv（93 条，打乱，**不含任何模型预测**）
  python -m finsent.gold_errors score    # 你编码完之后：按类别 / guide_clear 交叉模型「打出情绪」的比例

设计（data/gold/error_codebook.md）：
- 对**全部** on-topic gold-neutral 标题编码，而不是只编码模型错的那些 → 每个类别都有「模型对了」的对照，
  能算出类别内的错误率，而不只是错误里各类别的占比。
- 编码时看不到模型预测（盲编码）：避免「模型说 positive，那这条大概是交易类」的锚定。
- 只给标题分类、判断指南是否明确，**不改标签**：labeled.csv 冻结在 3274c66。
和 gold_eval.py 一样读取 gold 标签（只做分析，不打分）；打分代码仍然只读 data.load_gold_headlines()。
"""
import argparse
import math

import numpy as np
import pandas as pd

from finsent.data import GOLD_DIR, GOLD_PREDS_DIR, LABEL2ID

CODING = GOLD_DIR / "error_coding.csv"
SEED = 7
CATEGORIES = ["deal", "product", "strategy", "results", "analyst", "opinion", "legal", "people", "market", "other"]
# 5 个在 gold 上都没见过数据的模型（FinBERT-ft 在 gold 上也是干净的）；多 seed 模型取多数票
MODELS = {"DeBERTa": "deberta-v3-base_50agree", "ModernBERT": "ModernBERT-base_50agree",
          "FinBERT-ft": "finbert_50agree", "Haiku": "haiku-5-5_zeroshot-low", "Opus": "opus-5-5_zeroshot-low"}


def _gold():
    from finsent.gold_eval import load_gold        # 延迟导入：make 不需要模型预测
    return load_gold()


def make(force: bool):
    if CODING.exists() and not force:
        d = pd.read_csv(CODING, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        if (d["category"] != "").any():
            raise SystemExit(f"{CODING.name} already has codes — refusing to overwrite (use --force).")
    g = _gold()
    sub = g[(g["stratum"] == "on_topic") & (g["y"] == LABEL2ID["neutral"])]
    sub = sub.sample(frac=1, random_state=SEED)                  # 打乱，和标注时的顺序不同
    out = sub[["gold_id", "symbol", "headline"]].assign(category="", guide_clear="", note="")
    out.to_csv(CODING, index=False, encoding="utf-8-sig")
    print(f"Wrote {CODING}: {len(out)} on-topic gold-neutral headlines (no model predictions inside)")


def _vote(run: str) -> np.ndarray:
    files = sorted(GOLD_PREDS_DIR.glob(f"{run}_s*.parquet"))
    P = np.stack([pd.read_parquet(f)["pred"].to_numpy() for f in files])
    return np.array([np.bincount(col, minlength=3).argmax() for col in P.T])   # 多数票；3 seed 时不会平局到奇怪的地方


def _wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    c = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    m = (p + z * z / (2 * n)) / (1 + z * z / n)
    return (m - c, m + c)


def score():
    c = pd.read_csv(CODING, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    c["category"] = c["category"].str.strip().str.lower()
    c["guide_clear"] = c["guide_clear"].str.strip().str.lower().replace({"yes": "y", "no": "n"})
    todo = c["category"] == ""
    if todo.any():
        raise SystemExit(f"{todo.sum()}/{len(c)} rows still uncoded")
    bad = c[~c["guide_clear"].isin(["y", "n"])]
    if len(bad):
        raise SystemExit(f"guide_clear must be y/n: gold_id {bad['gold_id'].tolist()[:20]}")
    new = sorted(set(c["category"]) - set(CATEGORIES))
    if new:
        print(f"[info] categories not in the codebook (kept as-is — add them to error_codebook.md): {new}")

    g = _gold()
    c["gold_id"] = c["gold_id"].astype(int)
    d = c.merge(g[["gold_id", "y", "conf"]], on="gold_id", validate="1:1")
    assert (d["y"] == LABEL2ID["neutral"]).all()
    idx = d["gold_id"].to_numpy() - 1                      # gold preds 按 gold_id 1..200 排序
    for name, run in MODELS.items():
        d[name] = _vote(run)[idx]
    M = list(MODELS)
    d["n_sent"] = (d[M] != 1).sum(axis=1)                  # 5 个模型里有几个打了情绪
    d["majority_sent"] = d["n_sent"] >= 3
    d["dir"] = np.where((d[M] == 2).sum(axis=1) >= (d[M] == 0).sum(axis=1), "pos", "neg")

    def block(by):
        rows = []
        for key, part in d.groupby(by):
            k, n = int(part["majority_sent"].sum()), len(part)
            lo, hi = _wilson(k, n)
            s = part[part["majority_sent"]]
            rows.append({by: key, "n": n, "≥3/5 sentiment": f"{k} ({k / n:.0%}) [{lo:.0%},{hi:.0%}]",
                         "mean #models": round(part["n_sent"].mean(), 2),
                         **{m: f"{(part[m] != 1).mean():.0%}" for m in M},
                         "dir pos/neg": f"{(s['dir'] == 'pos').sum()}/{(s['dir'] == 'neg').sum()}"})
        return pd.DataFrame(rows).sort_values("n", ascending=False).to_string(index=False)

    print(f"{len(d)} on-topic gold-neutral headlines; ≥3/5 models put sentiment on "
          f"{d['majority_sent'].sum()} ({d['majority_sent'].mean():.0%})\n")
    print("By category\n" + block("category") + "\n")
    print("By guide_clear (y = the labeling guide clearly gives neutral)\n" + block("guide_clear") + "\n")
    print("By annotator conf\n" + block("conf") + "\n")
    print("category × guide_clear (count)")
    print(pd.crosstab(d["category"], d["guide_clear"], margins=True).to_string())
    out = GOLD_DIR.parent.parent / "outputs" / "gold_error_coding_scored.csv"
    d.to_csv(out, index=False)
    print(f"\nSaved {out} (per-headline codes + model votes)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["make", "score"])
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    make(a.force) if a.cmd == "make" else score()


if __name__ == "__main__":
    main()
