"""Phase 7.6：蒸馏成绩单 —— 学生 vs 老师 vs 基线，在 gold（准确度）、silver test（忠实度）、PhraseBank（遗忘）
上的成绩，加上 CPU 延迟和成本。

用法：
  python -m finsent.distill_eval latency   # 测 CPU 延迟（encoder 架构）+ 老师 API 延迟 → outputs/results_latency.csv
  python -m finsent.distill_eval           # 成绩单 → outputs/results_distill.csv（只读 gold 汇总，不打印逐条预测）

设计（CLAUDE.md §6 "Phase 7 — design"）：
- 部署学生 = silver-val 平均 macro-F1 更高的配置（预注册），**不按 gold 选**；这里只读取它的结果。
- Δ = paired bootstrap，on-topic（134），多 seed 模型逐 seed 平均（同 Phase 5/6）。
- 延迟只取决于架构和输入长度，不取决于权重 → 用 HF 上的预训练架构测（不需要从 Drive 下载学生权重）。
  测的是本机 CPU（Apple M5），GitHub Actions 的 x86 runner 会更慢，Phase 8 再实测。
- 成本：老师按 llm_cache 里实际 token 数 × 价格；encoder 在 CPU 上本地跑 ≈ 0。
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from finsent.data import OUTPUTS_DIR, load_gold_headlines
from finsent.evaluate import bootstrap_ci, macro_f1, paired_bootstrap
from finsent.gold_eval import load_gold, load_runs

TEACHER = "haiku-5-5_zeroshot-low"
PB_STUDENT_BASE = "ModernBERT-base_50agree"            # 同架构、只用 PhraseBank 训练 = 「没有 silver」的对照
STUDENTS = ["ModernBERT-base_silver+pb", "ModernBERT-base_silver"]
ROWS = [  # (run config, 显示名)
    ("ModernBERT-base_silver+pb", "student: ModernBERT silver+pb (deployed)"),
    ("ModernBERT-base_silver", "student: ModernBERT silver"),
    (TEACHER, "teacher: Haiku 5.5 zero-shot"),
    ("opus-5-5_zeroshot-low", "Opus 5.5 zero-shot"),
    (PB_STUDENT_BASE, "ModernBERT PhraseBank-only"),
    ("deberta-v3-base_50agree", "DeBERTa PhraseBank-only"),
    ("finbert_zeroshot", "FinBERT off-the-shelf"),
]
ARCH = {"ModernBERT-base": "answerdotai/ModernBERT-base", "deberta-v3-base": "microsoft/deberta-v3-base",
        "finbert": "ProsusAI/finbert"}
LATENCY = OUTPUTS_DIR / "results_latency.csv"


# ---------------------------------------------------------------- latency
def encoder_latency(hf_name: str, sentences: list, batch_size: int) -> float:
    """ms / headline on CPU，含 tokenize；先 warm-up 一轮再计时。"""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        hf_name, num_labels=3, dtype=torch.float32, ignore_mismatched_sizes=True).to("cpu").eval()

    def run(sents):
        with torch.inference_mode():
            for i in range(0, len(sents), batch_size):
                enc = tok(sents[i:i + batch_size], padding=True, truncation=True, max_length=64, return_tensors="pt")
                model(**enc)

    run(sentences[:64])                      # warm-up（首次调用有一次性开销）
    t = time.perf_counter()
    run(sentences)
    return (time.perf_counter() - t) / len(sentences) * 1000


def teacher_latency(sentences: list, n: int) -> tuple[float, float]:
    """顺序调用 n 次 API（replicate=99 绕过缓存）→ 中位数秒/条、这些调用的成本。"""
    from finsent.llm_classify import PRICES, classify
    times, tin, tout = [], 0, 0
    for s in sentences[:n]:
        t = time.perf_counter()
        r = classify(s, "claude-haiku-5-5", few_shot=False, effort="low", replicate=99)
        times.append(time.perf_counter() - t)
        tin, tout = tin + r["input_tokens"], tout + r["output_tokens"]
    pin, pout = PRICES["claude-haiku-5-5"]
    return float(np.median(times)), tin / 1e6 * pin + tout / 1e6 * pout


def latency(teacher_calls: int):
    sents = load_gold_headlines()["headline"].tolist() * 4          # 800 条，和 plan 一致
    print(f"torch {torch.__version__}, CPU threads {torch.get_num_threads()}, {len(sents)} headlines")
    rows = []
    for short, hf in ARCH.items():
        for bs in (1, 32):
            ms = encoder_latency(hf, sents if bs > 1 else sents[:200], bs)
            print(f"  {short:16s} batch {bs:2d}: {ms:6.1f} ms / headline", flush=True)
            rows.append({"model": short, "batch_size": bs, "ms_per_headline": ms})
    if teacher_calls:
        med, cost = teacher_latency(load_gold_headlines()["headline"].tolist(), teacher_calls)
        print(f"  haiku-5-5 API, sequential: median {med * 1000:.0f} ms / headline ({teacher_calls} calls, ${cost:.4f})")
        rows.append({"model": "haiku-5-5", "batch_size": 1, "ms_per_headline": med * 1000})
    pd.DataFrame(rows).to_csv(LATENCY, index=False)
    print(f"Saved {LATENCY}")


# ---------------------------------------------------------------- cost
def llm_cost_per_10k(model: str) -> float:
    """按 llm_cache 里 gold 标题（replicate 0）的实际 token 数算每 1 万条的成本。"""
    from finsent.llm_classify import CACHE, PRICES
    gold = set(load_gold_headlines()["headline"])
    tin = tout = n = 0
    for line in CACHE.read_text().splitlines():
        d = json.loads(line)
        if d["model"] == model and d["sentence"] in gold and d["replicate"] == 0 and not d["few_shot"]:
            tin, tout, n = tin + d["input_tokens"], tout + d["output_tokens"], n + 1
    pin, pout = PRICES[model]
    return (tin / 1e6 * pin + tout / 1e6 * pout) / n * 1e4


# ---------------------------------------------------------------- report
def report(n_boot: int):
    g = load_gold()
    runs = load_runs(g)
    runs["cfg"] = runs["model"] + "_" + runs["train"]
    on = (g["stratum"] == "on_topic").to_numpy()
    y = g["y"].to_numpy()[on]
    P = {c: [p[on] for p in r["pred"]] for c, r in runs.groupby("cfg")}
    pb = runs.groupby("cfg")["pb"].mean()
    teacher = P[TEACHER][0]
    lat = pd.read_csv(LATENCY) if LATENCY.exists() else None
    costs = {"haiku-5-5": llm_cost_per_10k("claude-haiku-5-5"), "opus-5-5": llm_cost_per_10k("claude-opus-5-5")}

    def fidelity_silver(cfg):
        fs = sorted((OUTPUTS_DIR / "preds_silver").glob(f"{cfg}_s*.parquet"))
        return np.mean([(lambda d: (d["pred"] == d["label"]).mean())(pd.read_parquet(f)) for f in fs]) if fs else np.nan

    def delta(cfg, ref):
        if cfg == ref:
            return "ref"
        d = paired_bootstrap(y, P[cfg], P[ref], n_boot=n_boot)
        sig = "*" if d["lo"] > 0 or d["hi"] < 0 else " "
        return f"{d['delta']:+.3f} [{d['lo']:+.3f},{d['hi']:+.3f}]{sig}"

    def latency_of(cfg, bs):
        if lat is None:
            return np.nan
        arch = cfg.split("_")[0]
        hit = lat[(lat["model"] == arch) & (lat["batch_size"] == bs)]
        return float(hit["ms_per_headline"].iloc[0]) if len(hit) else np.nan

    rows = []
    for cfg, label in ROWS:
        if cfg not in P:
            print(f"[skip] {cfg}: no gold preds")
            continue
        Ps = P[cfg]
        lo, hi = bootstrap_ci(y, Ps, n_boot=n_boot)
        arch = cfg.split("_")[0]
        rows.append({
            "model": label, "seeds": len(Ps),
            "gold on-topic [CI]": f"{np.mean([macro_f1(y, p) for p in Ps]):.3f} [{lo:.3f},{hi:.3f}]",
            "Δ vs teacher": delta(cfg, TEACHER),
            "Δ vs ModernBERT-PB": delta(cfg, PB_STUDENT_BASE),
            "agree w/ teacher: gold": f"{np.mean([(p == teacher).mean() for p in Ps]):.0%}",
            "agree w/ teacher: silver test": "" if np.isnan(f := fidelity_silver(cfg)) else f"{f:.1%}",
            "neutral recall": f"{np.mean([((p == 1) & (y == 1)).sum() / (y == 1).sum() for p in Ps]):.2f}",
            "pred pos share": f"{np.mean([(p == 2).mean() for p in Ps]):.0%}",
            "PB 50agree": "" if pd.isna(pb.get(cfg)) else f"{pb[cfg]:.3f}",
            "ms / headline": "" if np.isnan(latency_of(cfg, 1)) else
                             (f"API {latency_of(cfg, 1):.0f} (sequential)" if arch in costs else
                              f"CPU {latency_of(cfg, 1):.1f} (bs 1) / {latency_of(cfg, 32):.1f} (bs 32)"),
            "$ per 10k": f"{costs[arch]:.2f}" if arch in costs else "≈0 (local CPU)",
        })
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(f"\nGold on-topic n = {on.sum()} (gold: neutral {(y == 1).mean():.0%}, positive {(y == 2).mean():.0%}); "
          f"Δ = paired bootstrap, * = CI excludes 0; multi-seed = mean over 3 seeds")
    print(t.set_index("model").T.to_string())
    if lat is not None and "haiku-5-5" in set(lat["model"]):
        ms = float(lat.loc[lat["model"] == "haiku-5-5", "ms_per_headline"].iloc[0])
        print(f"\nteacher API latency (sequential, median): {ms:.0f} ms / headline")
    t.to_csv(OUTPUTS_DIR / "results_distill.csv", index=False)
    print(f"Saved {OUTPUTS_DIR / 'results_distill.csv'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", nargs="?", default="report", choices=["report", "latency"])
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--teacher_calls", type=int, default=20,
                   help="latency: sequential fresh Haiku calls to time (≈ $0.0015 per 20); 0 = skip")
    a = p.parse_args()
    if a.cmd == "latency":
        latency(a.teacher_calls)
    else:
        report(a.n_boot)


if __name__ == "__main__":
    main()
