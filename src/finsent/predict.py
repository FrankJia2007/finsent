"""Phase 7.7：用部署的学生模型给标题打分 —— Phase 8 每日流水线直接 import 这个模块。

用法：
  python -m finsent.predict "Apple beats estimates" "Tesla recalls 2 million cars"
  python -m finsent.predict --file in.parquet --column headline --out scored.parquet
  python -m finsent.predict --check        # 复现检查：本地 CPU 重打 gold 标题，对比 Colab 的 preds_gold（不读标签）

Python：
  from finsent.predict import load_scorer
  score = load_scorer()                    # 默认 = 部署学生（CLAUDE.md §6 Phase 7.5，按 silver val 预注册选出）
  df = score(["headline 1", "headline 2"]) # → label / pred / p_neg / p_neu / p_pos

约定：
- 只该给 **on-topic** 标题打分（`news.mentions_symbol()`）：学生没见过 symbol，off-topic 标题上它会给别家公司的新闻打情绪（§6）。
  过滤由调用方做 —— 这里不知道 symbol。
- 标签顺序通过 model.config.id2label 映射到项目的 LABEL2ID，不假设一致（§5，FinBERT 的教训）。
- model 参数可以是本地目录，也可以是 Hugging Face Hub 的 repo id（Phase 8 在 GitHub Actions 上没有本地权重）。
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from finsent.data import GOLD_PREDS_DIR, ID2LABEL, LABEL2ID, MODELS_DIR, load_gold_headlines

DEPLOYED_RUN = "ModernBERT-base_silver+pb_s1"
DEFAULT_MODEL = MODELS_DIR / DEPLOYED_RUN
MAX_LENGTH = 64            # 和训练一致（§6：标题均 12.6 词）


class Scorer:
    def __init__(self, model=DEFAULT_MODEL, device: str = "cpu", batch_size: int = 32, revision: str | None = None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        model = str(model)
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model, revision=revision, dtype=torch.float32).to(device).eval()
        self.device, self.batch_size = device, batch_size
        # 模型的第 i 个输出 → 项目的类别 id；三个类必须一个不少
        id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        if sorted(id2label.values()) != sorted(LABEL2ID):
            raise ValueError(f"model labels {id2label} are not {sorted(LABEL2ID)}")
        self.order = [LABEL2ID[id2label[i]] for i in range(len(id2label))]

    def probs(self, headlines: list[str]) -> np.ndarray:
        """(n, 3) 概率，列顺序 = 项目的 negative / neutral / positive。"""
        out = []
        with torch.inference_mode():
            for i in range(0, len(headlines), self.batch_size):
                enc = self.tok(list(headlines[i:i + self.batch_size]), padding=True, truncation=True,
                               max_length=MAX_LENGTH, return_tensors="pt").to(self.device)
                out.append(torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu().numpy())
        p = np.concatenate(out) if out else np.zeros((0, 3), dtype=np.float32)
        res = np.zeros_like(p)
        res[:, self.order] = p              # 重排到项目的标签顺序
        return res

    def __call__(self, headlines) -> pd.DataFrame:
        headlines = [str(h) for h in headlines]
        p = self.probs(headlines)
        pred = p.argmax(1)
        return pd.DataFrame({"label": [ID2LABEL[i] for i in pred], "pred": pred,
                             "p_neg": p[:, 0], "p_neu": p[:, 1], "p_pos": p[:, 2]})


def load_scorer(model=DEFAULT_MODEL, device: str = "cpu", batch_size: int = 32,
                revision: str | None = None) -> Scorer:
    """revision：HF Hub 的 commit hash —— Phase 8 钉死版本，模型仓库更新也不会悄悄改变线上分数。"""
    return Scorer(model, device, batch_size, revision)


def check(model):
    """本地 CPU fp32 与 Colab GPU 上同一权重的 gold 预测应当一致（GPU 混合精度只会带来极小的概率差）。"""
    ref_path = GOLD_PREDS_DIR / f"{DEPLOYED_RUN}.parquet"
    ref = pd.read_parquet(ref_path)
    heads = load_gold_headlines()
    assert ref["gold_id"].tolist() == heads["gold_id"].tolist()
    score = load_scorer(model)
    score(heads["headline"].head(16).tolist())                     # warm-up
    t = time.perf_counter()
    out = score(heads["headline"].tolist())
    ms = (time.perf_counter() - t) / len(heads) * 1000
    P_ref = ref[["p_neg", "p_neu", "p_pos"]].to_numpy()
    diff = out["pred"].to_numpy() != ref["pred"].to_numpy()
    dp = np.abs(out[["p_neg", "p_neu", "p_pos"]].to_numpy() - P_ref).max()
    top2 = np.sort(P_ref, 1)
    margin = top2[:, 2] - top2[:, 1]                  # Colab 上第一、二名的概率差
    print(f"{len(heads)} gold headlines: same prediction as Colab on {1 - diff.mean():.1%} "
          f"(differing rows' Colab top-2 margin: {[round(float(m), 3) for m in margin[diff]]}); max |Δprob| {dp:.4f}; "
          f"{ms:.1f} ms / headline (CPU, batch {score.batch_size}, incl. tokenization)")
    # Colab T4 用 fp16 推理、本地 fp32 → 只允许在近乎打平（margin < 0.1）的标题上翻转；概率差也应很小
    if (margin[diff] >= 0.1).any() or dp > 0.1:
        raise SystemExit("predictions differ from Colab beyond fp16 noise — wrong weights or label mapping?")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("headlines", nargs="*")
    p.add_argument("--model", default=str(DEFAULT_MODEL), help="local dir or Hugging Face Hub repo id")
    p.add_argument("--file", help="parquet/csv with headlines")
    p.add_argument("--column", default="headline")
    p.add_argument("--out", help="write input + scores to this parquet")
    p.add_argument("--check", action="store_true", help="reproduce Colab gold predictions locally (no labels read)")
    a = p.parse_args()
    if a.check:
        return check(a.model)
    if a.file:
        df = pd.read_parquet(a.file) if a.file.endswith(".parquet") else pd.read_csv(a.file)
    elif a.headlines:
        df = pd.DataFrame({a.column: a.headlines})
    else:
        p.error("give headlines, --file, or --check")
    scored = pd.concat([df.reset_index(drop=True), load_scorer(a.model)(df[a.column])], axis=1)
    if a.out:
        scored.to_parquet(a.out, index=False)
        print(f"Saved {a.out} ({len(scored)} rows)")
    else:
        print(scored[[a.column, "label", "p_neg", "p_neu", "p_pos"]].round(3).to_string(max_colwidth=80))


if __name__ == "__main__":
    main()
