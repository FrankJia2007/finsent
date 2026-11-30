"""Phase 6.3a：开标 2026 标题之前，先用 PhraseBank 考自己一次（labeling_guide.md §5）。

用法：
  python -m finsent.calibration make     # 写 data/gold/calibration_blind.csv（待填）+ calibration_truth.parquet（答案）
  python -m finsent.calibration score    # 填完 my_label 后：Cohen's κ（带 bootstrap CI）、分类报告、分歧句

盲标：标完之前不要打开 calibration_truth.parquet，也不要看 outputs/preds/ 里的任何预测。
"""
import argparse
import re
import subprocess
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix

from finsent.data import GOLD_DIR, ID2LABEL, PROCESSED_DIR, PROJECT_ROOT

BLIND = GOLD_DIR / "calibration_blind.csv"
TRUTH = GOLD_DIR / "calibration_truth.parquet"
N, SEED = 80, 11            # 与 companion note 6.3.4 一致
GATE = 0.8
LABELS = ["negative", "neutral", "positive"]
ALIASES = {"neg": "negative", "neu": "neutral", "pos": "positive"}


def _squash(s: str) -> str:
    """只留字母数字：PhraseBank 是分词后的文本（"Cohen & Steers , Inc ."），规范里引用的是正常排版。"""
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _seen_quotes() -> list[str]:
    """标注规范里引用过的例句 —— 你已经看过它们的标签，它们（及近似重复句）不能再拿来考自己。"""
    text = (GOLD_DIR / "labeling_guide.md").read_text()
    try:  # v1 草稿已删除，但当时也读过里面的例句
        text += subprocess.run(["git", "show", "5ef2fc7:data/gold/GUIDELINES.md"], cwd=PROJECT_ROOT,
                               capture_output=True, text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("[warn] could not read GUIDELINES.md v1 from git; only labeling_guide.md is excluded")
    return [_squash(q) for q in re.findall(r'"([^"\n]{30,})"', text)]


def _near_seen(sentence: str, quotes: list[str], threshold: float = 0.8) -> bool:
    # PhraseBank 有近似重复句（如 "5 534 626 shares" vs "5 534 530 shares"），所以用相似度而不是相等
    s = _squash(sentence)
    return any(SequenceMatcher(None, s, q).ratio() >= threshold for q in quotes)


def make(force: bool):
    if BLIND.exists() and not force:
        filled = pd.read_csv(BLIND, encoding="utf-8-sig")["my_label"].notna().sum()
        raise SystemExit(f"{BLIND.name} already exists ({filled} labels filled). Use --force to overwrite.")
    test = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    pool = test[test["all_agree"]]
    quotes = _seen_quotes()
    shown = pool["sentence"].map(lambda s: _near_seen(s, quotes))
    print(f"AllAgree test pool: {len(pool)}; excluded {shown.sum()} sentence(s) quoted (or near-duplicated) "
          f"in the guides: {[s[:50] for s in pool.loc[shown, 'sentence']]}")
    cal = pool[~shown].sample(N, random_state=SEED).reset_index(drop=True)
    cal.insert(0, "id", range(1, N + 1))

    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    # utf-8-sig：Excel / Numbers 打开时不会把 ä、€ 之类的字符读乱
    cal[["id", "sentence"]].assign(my_label="").to_csv(BLIND, index=False, encoding="utf-8-sig")
    cal[["id", "sentence", "label"]].to_parquet(TRUTH, index=False)
    print(f"Wrote {BLIND} ({N} rows to label) and {TRUTH} (answers — do not open until done)")


def _read_mine() -> pd.DataFrame:
    mine = pd.read_csv(BLIND, encoding="utf-8-sig")
    lab = mine["my_label"].astype("string").str.strip().str.lower()
    mine["my_label"] = lab.replace(ALIASES)
    bad = mine[~mine["my_label"].isin(LABELS)]
    if len(bad):
        raise SystemExit(f"{len(bad)} row(s) empty or not one of {LABELS} (or neg/neu/pos): ids "
                         f"{bad['id'].tolist()[:20]}")
    return mine


def kappa_ci(a, b, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    ks = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        ks.append(cohen_kappa_score(a[i], b[i], labels=LABELS))
    return np.nanpercentile(ks, [2.5, 97.5])


def score():
    mine, truth = _read_mine(), pd.read_parquet(TRUTH)
    m = mine.merge(truth, on="id", suffixes=("", "_truth"), validate="1:1")
    if len(m) != len(truth):
        raise SystemExit(f"ids don't line up: {len(m)} matched of {len(truth)}")
    changed = (m["sentence"].str.strip() != m["sentence_truth"].str.strip()).sum()
    if changed:
        print(f"[warn] {changed} sentence(s) differ from the original text (edited by the spreadsheet app?)")
    m["official"] = m["label"].map(ID2LABEL)

    k = cohen_kappa_score(m["official"], m["my_label"], labels=LABELS)
    lo, hi = kappa_ci(m["official"], m["my_label"])
    verdict = ("≥ 0.8 → aligned, go label the 2026 headlines" if k >= GATE else
               "0.6–0.8 → systematic bias: find where it concentrates, update the guide, run another round"
               if k >= 0.6 else "< 0.6 → do not label yet; reread R1–R3 and the misses")
    print(f"n = {len(m)}   accuracy = {(m['official'] == m['my_label']).mean():.3f}")
    print(f"Cohen's κ = {k:.3f}  [95% bootstrap CI {lo:.3f}, {hi:.3f}]   {verdict}\n")
    print(classification_report(m["official"], m["my_label"], labels=LABELS, digits=3, zero_division=0))
    cm = pd.DataFrame(confusion_matrix(m["official"], m["my_label"], labels=LABELS),
                      index=[f"official {l}" for l in LABELS], columns=[f"mine {l}" for l in LABELS])
    print(cm.to_string(), "\n")

    miss = m[m["official"] != m["my_label"]]
    print(f"disagreements ({len(miss)}):")
    for r in miss.itertuples():
        print(f"  #{r.id:>2}  official={r.official:<8}  mine={r.my_label:<8}  {r.sentence}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["make", "score"])
    p.add_argument("--force", action="store_true", help="overwrite an existing blind file (make)")
    args = p.parse_args()
    make(args.force) if args.cmd == "make" else score()


if __name__ == "__main__":
    main()
