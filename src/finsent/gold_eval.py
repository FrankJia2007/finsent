"""Phase 6.4：所有模型在 2026 gold set 上的成绩单 —— 整个项目里唯一读取 gold 标签的地方。

用法：
  python -m finsent.gold_eval                      # 打印表格 + 写 outputs/results_gold.csv
  python -m finsent.gold_eval --reference opus-5-5_zeroshot-low

切片（labeling_guide.md §7）：
- on-topic（134，主结论：领域漂移、选 teacher）及其两个敏感性版本：去掉 market_move、只留 conf=high
- off-topic（66，Phase 8 设计：模型会不会给「与该股票无关」的标题打出情绪）
- weighted（全部 200 条按抽样权重还原到候选池分布 ≈ 流水线真实输入）
- PhraseBank test=50agree：同一个模型的分数（encoder 用本次重训的 preds_rerun，若有）→ drop = PB − on-topic
多 seed 的模型：各 seed 分数取平均（bootstrap / paired bootstrap 同 Phase 5 的处理）。
"""
import argparse
import re

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, recall_score

from finsent.data import GOLD_PREDS_DIR, ID2LABEL, LABEL2ID, OUTPUTS_DIR
from finsent.evaluate import bootstrap_ci, macro_f1, paired_bootstrap
from finsent.gold import gold_meta, read_labels

NAME_RE = re.compile(r"^(?P<model>[^_]+)_(?P<train>.+)_s(?P<seed>\d+)$")
FAMILY = {"majority": "baseline", "tfidf-lr": "baseline", "ModernBERT-base": "encoder",
          "deberta-v3-base": "encoder", "finbert": "encoder (saw PhraseBank)",
          "haiku-5-5": "llm", "opus-5-5": "llm"}
ORDER = ["baseline", "encoder", "encoder (saw PhraseBank)", "llm", "student (Phase 7)"]


def load_gold() -> pd.DataFrame:
    lab = read_labels().astype({"gold_id": int})
    meta = gold_meta()[["gold_id", "stratum", "weight"]]
    g = lab.merge(meta, on="gold_id", validate="1:1").sort_values("gold_id").reset_index(drop=True)
    g["y"] = g["label"].map(LABEL2ID)
    assert g["gold_id"].tolist() == list(range(1, len(g) + 1))
    return g


def load_runs(gold: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f in sorted(GOLD_PREDS_DIR.glob("*.parquet")):
        m = NAME_RE.match(f.stem)
        d = pd.read_parquet(f)
        assert d["gold_id"].tolist() == gold["gold_id"].tolist(), f"row order differs: {f.name}"
        # PhraseBank test 分数：encoder 优先用本次重训的 test 预测（同一个模型），否则用原 preds
        pb = next((p for p in [OUTPUTS_DIR / "preds_rerun" / f.name, OUTPUTS_DIR / "preds" / f.name] if p.exists()), None)
        pb_score = None
        if pb is not None:
            t = pd.read_parquet(pb)
            pb_score = macro_f1(t["label"], t["pred"])
        rows.append({"run": f.stem, "model": m["model"], "train": m["train"], "seed": int(m["seed"]),
                     "pred": d["pred"].to_numpy(), "pb": pb_score})
    return pd.DataFrame(rows)


def slices(g: pd.DataFrame) -> dict:
    on = g["stratum"] == "on_topic"
    return {"on_topic": on, "on_no_mm": on & ~g["market_move"], "on_conf_high": on & (g["conf"] == "high"),
            "off_topic": ~on, "all": pd.Series(True, index=g.index)}


def table(g, runs, reference, n_boot):
    y, w, S = g["y"].to_numpy(), g["weight"].to_numpy(), slices(g)
    configs = runs.groupby(["model", "train"], sort=False)
    ref = runs[(runs["model"] + "_" + runs["train"]) == reference]
    ref_preds = list(ref["pred"]) if len(ref) else None
    out = []
    for (model, train), r in configs:
        P = list(r["pred"])
        fam = "student (Phase 7)" if "silver" in train else FAMILY.get(model, "other")   # 蒸馏学生单列
        row = {"family": fam, "model": model, "train": train, "n_seeds": len(P)}
        for name, m in S.items():
            m = m.to_numpy()
            row[name] = np.mean([macro_f1(y[m], p[m]) for p in P])
        on = S["on_topic"].to_numpy()
        row["on_lo"], row["on_hi"] = bootstrap_ci(y[on], [p[on] for p in P], n_boot=n_boot)
        row["weighted"] = np.mean([macro_f1(y, p, sample_weight=w) for p in P])
        row["w_lo"], row["w_hi"] = bootstrap_ci(y, P, n_boot=n_boot, weights=w)
        rec = np.mean([recall_score(y[on], p[on], labels=[0, 1, 2], average=None, zero_division=0) for p in P], axis=0)
        row["rec_neg"], row["rec_neu"], row["rec_pos"] = rec
        row["pred_pos_share_on"] = np.mean([(p[on] == 2).mean() for p in P])
        off_neu = (~on) & (y == 1)        # off-topic 且 gold=neutral：模型给它打了情绪的比例
        row["off_false_sentiment"] = np.mean([(p[off_neu] != 1).mean() for p in P])
        row["pb_50agree"] = r["pb"].mean() if r["pb"].notna().all() else np.nan
        row["drop"] = row["pb_50agree"] - row["on_topic"]
        if ref_preds is not None and f"{model}_{train}" != reference:
            d = paired_bootstrap(y[on], [p[on] for p in P], [p[on] for p in ref_preds], n_boot=n_boot)
            row["d_on"], row["d_on_lo"], row["d_on_hi"] = d["delta"], d["lo"], d["hi"]
        out.append(row)
    t = pd.DataFrame(out)
    t["family"] = pd.Categorical(t["family"], ORDER, ordered=True)
    return t.sort_values(["family", "on_topic"], ascending=[True, False]).reset_index(drop=True)


def show(t, g, reference):
    f3 = lambda v: "" if pd.isna(v) else f"{v:.3f}"

    def delta(r):
        if pd.isna(r.get("d_on")):
            return "ref" if f"{r['model']}_{r['train']}" == reference else ""
        sig = "*" if r["d_on_lo"] > 0 or r["d_on_hi"] < 0 else " "
        return f"{r['d_on']:+.3f}{sig}"

    S = slices(g)
    n = {k: int(v.sum()) for k, v in S.items()}
    dup = t["model"].duplicated(keep=False)          # 同一模型多种训练方式（finbert 50agree / zeroshot）→ 带上 train
    view = pd.DataFrame({
        "model": t["model"].where(~dup, t["model"] + " (" + t["train"] + ")"), "n": t["n_seeds"],
        f"on-topic ({n['on_topic']}) [CI]": [f"{r.on_topic:.3f} [{r.on_lo:.3f},{r.on_hi:.3f}]" for r in t.itertuples()],
        f"−mm ({n['on_no_mm']})": t["on_no_mm"].map(f3),
        f"conf=hi ({n['on_conf_high']})": t["on_conf_high"].map(f3),
        f"off ({n['off_topic']})": t["off_topic"].map(f3),
        "weighted [CI]": [f"{r.weighted:.3f} [{r.w_lo:.3f},{r.w_hi:.3f}]" for r in t.itertuples()],
        "PB 50agree": t["pb_50agree"].map(f3), "drop": t["drop"].map(f3),
        "Δon vs ref": [delta(r) for _, r in t.iterrows()],
    })
    for fam, part in view.groupby(t["family"], observed=True):
        print(f"\n── {fam} " + "─" * 70)
        print(part.to_string(index=False))
    print(f"\n−mm = on-topic without market_move rows; conf=hi = on-topic, annotator conf=high; "
          f"drop = PhraseBank test=50agree − on-topic; Δ = paired bootstrap on on-topic vs {reference} (* = CI excludes 0)")

    print("\nOn-topic behaviour (gold: "
          + " / ".join(f"{ID2LABEL[k]} {v}" for k, v in g.loc[S['on_topic'], 'y'].value_counts().sort_index().items())
          + f"; gold positive share {(g.loc[S['on_topic'], 'y'] == 2).mean():.0%})")
    beh = pd.DataFrame({"model": view["model"], "rec neg/neu/pos": [f"{a:.2f}/{b:.2f}/{c:.2f}" for a, b, c in
                                                                  zip(t.rec_neg, t.rec_neu, t.rec_pos)],
                        "pred positive share": t["pred_pos_share_on"].map("{:.0%}".format),
                        "off-topic: neutral→sentiment": t["off_false_sentiment"].map("{:.0%}".format)})
    print(beh.to_string(index=False))


def confusion(g, runs, names):
    on = (g["stratum"] == "on_topic").to_numpy()
    y = g["y"].to_numpy()
    for name in names:
        r = runs[runs["model"] + "_" + runs["train"] == name]
        if r.empty:
            continue
        cm = sum(confusion_matrix(y[on], p[on], labels=[0, 1, 2]) for p in r["pred"]) / len(r)
        idx = [f"gold {ID2LABEL[i]}" for i in range(3)]
        print(f"\n{name} — on-topic confusion (rows = gold{', mean over seeds' if len(r) > 1 else ''})")
        print(pd.DataFrame(cm, index=idx, columns=[f"pred {ID2LABEL[i]}" for i in range(3)]).round(1).to_string())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", default="deberta-v3-base_50agree",
                   help="<model>_<train> for Δ; falls back to opus-5-5_zeroshot-low if missing")
    p.add_argument("--n_boot", type=int, default=1000)
    args = p.parse_args()
    g = load_gold()
    runs = load_runs(g)
    names = set(runs["model"] + "_" + runs["train"])
    reference = args.reference if args.reference in names else "opus-5-5_zeroshot-low"
    if reference != args.reference:
        print(f"[info] {args.reference} not scored yet → Δ vs {reference}")
    print(f"gold set: {len(g)} headlines; runs: {', '.join(runs['run'])}")
    t = table(g, runs, reference, args.n_boot)
    show(t, g, reference)
    confusion(g, runs, ["opus-5-5_zeroshot-low", "haiku-5-5_zeroshot-low", "deberta-v3-base_50agree"])
    path = OUTPUTS_DIR / "results_gold.csv"
    t.to_csv(path, index=False)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
