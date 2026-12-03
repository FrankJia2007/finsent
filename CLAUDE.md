# FinSent — Project Context for Claude

> Reading this file should remove any need to explore the repo to figure out its state.
> If you change the structure or establish a new result, update this file in the same pass.

## 1. What this is

**Financial news sentiment analysis**, taken from benchmark all the way to a live dashboard. It is both a learning project (redoing and upgrading a 2024 "NLP for Finance" course assignment) and a portfolio piece. The goal is **not to maximize a score** — it is to be able to explain, for every step, why it was done that way, what the result means, and where the limits are.

Four layers, each building on the previous:

| Layer | Question | Approach |
|---|---|---|
| **Research** | On a clean benchmark, how far apart are the model families? | Compare majority / TF-IDF+LR / 3×encoder / LLM on Financial PhraseBank, one metric + bootstrap CI |
| **Generalization** | Does it still hold in the real world? | Hand-labeled gold set of 2026 headlines to measure domain shift; then distill the LLM into a small model |
| **Engineering** | Can it run unattended every day? | GitHub Actions → fetch headlines → score with small model → Parquet → Streamlit dashboard |
| **Finance** | Does sentiment have predictive power? | Lead-lag correlation, Granger causality, Rank IC, simple long-short backtest |

Primary metric: **macro-F1**, not accuracy. See §6 — neutral is 59.4% of the data, so accuracy flatters useless models.

## 2. Current status

- [x] **Phase 0** Environment + GitHub repo
- [x] **Phase 1** Leakage-free split + EDA
- [x] **Phase 2** `evaluate.py` + majority/TF-IDF baselines (findings in §6)
- [x] **Phase 3** Fine-tune encoders — 27-run Colab grid + FinBERT zero-shot, analyzed in §6
- [x] **Phase 4** LLM zero/few-shot — Haiku 5.5 (zero/few-shot, effort low/medium) + Opus 5.5 zero-shot, flip-rate tests, analyzed in §6
- [x] **Phase 5** benchmark aggregation + error analysis — `collection.py` final table, `error_analysis.py` (errors vs annotator agreement, hard core), findings in §6
- [x] **Phase 6** gold set / domain shift — 6.0 labeling guide v2, 6.1 Finnhub key, 6.2 `news.py` done; 6.3a κ self-test **passed** (κ = 0.906, §6); 6.3b stratified sample via `gold.py` (§6); gold set = `gold_id` 1–200 labeled and frozen (`3274c66`); **6.4 scored** (all models, §6): every model drops 0.23–0.32, ranking collapses. Still open, running alongside Phase 7: blind error coding (`gold_errors.py`, codebook committed `22c444b` before coding; user codes 93 headlines), intra-annotator κ ~2026-12-08
- [x] **Phase 7** distillation — 23,064 Haiku silver labels ($1.62) → ModernBERT student (silver+pb): **gold 0.618 ≈ teacher 0.610 at 16 ms/headline on CPU** (§6); `predict.py` reproduces the Colab predictions locally; public on HF Hub as [`Frankjia2007/finsent-modernbert`](https://huggingface.co/Frankjia2007/finsent-modernbert)
- [ ] **Phase 8** daily pipeline + dashboard ← **in progress**: 8.1 `market.py` + 8.2 `pipeline.py` (tests pass), 8.3 backfill done (131k rows, 108 trading days, 2026-07-01 → 12-02, §6); 8.4 Actions workflow live (first manual run 2026-12-02 succeeded, §6); 8.5 Streamlit app written (`app/`), deploying to Streamlit Community Cloud
- [ ] Phase 9 signal analysis · Phase 10 README/résumé

## 3. Layout

```
finsent/
├── CLAUDE.md                 # this file
├── pyproject.toml            # managed by uv; uv_build backend
├── .env                      # ANTHROPIC_API_KEY / FINNHUB_API_KEY (gitignored)
├── data/
│   ├── raw/                  # PhraseBank zip + extracted txt (gitignored, re-downloadable)
│   ├── processed/            # train/val/test.parquet — committed on purpose, see §5
│   ├── gold/                 # Phase 6: labeling_guide.md (v2.1); calibration_blind.csv + calibration_truth.parquet (κ self-test, done); pool_2026-10.parquet (frozen Finnhub pull) → to_label.csv (untouched sample) + sample_meta.parquet (stratum, weight) → labeled.csv (user); error_codebook.md + error_coding.csv (6.4 error analysis, user codes)
│   ├── silver/               # Phase 7: pool_2026-07-09.parquet (frozen Finnhub pull; pool_parts/ = per-symbol fetch checkpoints, gitignored) → candidates.parquet (on-topic, deduped, gold-excluded) → teacher_haiku-5-5_zeroshot-low_s0.parquet (7.2) → train/val/test.parquet (7.4, frozen)
│   └── live/                 # Phase 8 (committed; Actions appends daily): news/YYYY-MM-DD.parquet (one file per UTC publish date, all fetched rows + flags + scores) → daily_market / ticker_daily / source_volume / prices.parquet; runs.csv = one line per run
├── notebooks/
│   ├── 01_eda.ipynb          # Phase 1 EDA
│   ├── 02_colab_grid.ipynb   # Phase 3 grid on Colab: clone → install → Drive-linked outputs → run_grid → sanity check → zip
│   ├── 03_colab_gold.ipynb   # Phase 6.4: retrain ModernBERT/DeBERTa/FinBERT × s1–3 on 50agree with --gold → preds_gold/ + preds_rerun/ (never overwrites preds/)
│   └── 04_colab_silver.ipynb # Phase 7.5: ModernBERT × {silver, silver+pb} × s1–3 → preds_silver/ + preds_gold/ + preds_rerun/ + logs_p7/; seed-1 weights → Drive models_p7/
├── src/finsent/
│   ├── data.py               # path constants + download/parse/split PhraseBank
│   ├── evaluate.py           # macro_f1 / bootstrap_ci / paired_bootstrap / summarize — shared by every model
│   ├── baselines.py          # Phase 2: DummyClassifier + TF-IDF/LR (also writes preds, for paired bootstrap)
│   ├── train_encoder.py      # Phase 3: HF Trainer fine-tuning (one run)
│   ├── run_grid.py           # Phase 3: runs the model × seed × train-set grid, resumable
│   ├── zero_shot.py          # Phase 3: inference with an already-trained classifier (FinBERT contamination check)
│   ├── llm_classify.py       # Phase 4: Claude classification (structured outputs, prompt-versioned cache, runner, flip test)
│   ├── collection.py         # Phase 5: every preds file → one benchmark table (CI + paired Δ vs reference) → outputs/results_benchmark.csv
│   ├── error_analysis.py     # Phase 5: error rate vs annotator agreement level, hard core → outputs/error_hard_core.csv
│   ├── news.py               # Phase 6+: Finnhub company/market news, one request per symbol-day (see §7); mentions_symbol() + is_market_move() shared by P6/7/8/9
│   ├── calibration.py        # Phase 6.3a: blind 80-sentence AllAgree self-test → Cohen's κ vs official labels
│   ├── gold.py               # Phase 6.3b: fetch pool → stratified sample → check labels (read_labels() for 6.4)
│   ├── gold_eval.py          # Phase 6.4: gold report card — on-topic / −market_move / conf=high / off-topic / weighted, drop vs PhraseBank, paired Δ → outputs/results_gold.csv
│   ├── gold_errors.py        # Phase 6.4: blind error coding of on-topic gold-neutral headlines (make → user codes → score); codebook in data/gold/error_codebook.md
│   ├── predict.py            # Phase 7.7: load_scorer() → headlines → label + probs (deployed student; local dir or HF Hub id); --check reproduces Colab gold preds
│   ├── distill_eval.py       # Phase 7.6: student vs teacher vs baselines — gold Δ, fidelity, PB forgetting, CPU/API latency, cost → outputs/results_distill.csv, results_latency.csv
│   ├── market.py             # Phase 8.1: NYSE sessions, news → trade_date (first close strictly after publish time), yfinance Open/Close
│   ├── pipeline.py           # Phase 8.2: run (daily) / backfill / aggregate — fetch → flags → score on-topic → day partitions → aggregates → prices → runs.csv
│   └── silver.py             # Phase 7.1/7.4: fetch Jul–Sep pool (resumable per symbol) → build on-topic candidates, excluding anything in the October gold pool → split teacher labels 90/5/5
├── app/                      # Phase 8.5: streamlit_app.py (reads data/live only, no finsent import) + requirements.txt (no torch; Streamlit Cloud reads it first)
├── tests/                    # pytest: test_market.py (alignment edge cases), test_pipeline.py (idempotency, dedupe, volume alerts)
├── .github/workflows/daily.yml  # Phase 8.4: daily 22:00 UTC → pipeline run → commit data/live
├── outputs/                  # results_*.csv, preds/, runs/ (gitignored)
└── models/                   # saved weights (gitignored)
```


## 4. Environment and commands

Python 3.11 + uv. **The installed stack is one major version ahead of what the tutorial assumes**: `transformers 5.23`, `torch 2.15`, `numpy 2.4`, `pandas 3.1`, `datasets 5.2`. Verified that `eval_strategy` and `processing_class` still exist in transformers v5.

This machine is a Mac (M5, **16 GB unified memory**) — **MPS available, no CUDA**. A full ModernBERT-base run (50agree, 4 epochs, fp32) took ~5 min on MPS, but DeBERTa-v3-base in fp32 **thrashed memory** (swap 8.8/9.2 GB, steps went from 1.15 it/s to 13–34 s/it, ETA 2–3 h) and was stopped. → Local is fine for smoke tests and single ModernBERT/FinBERT runs; **the grid goes to Colab**, all models on one platform so precision (fp32 on MPS vs mixed precision on CUDA) is not a confound between models.

```bash
uv run python -m finsent.data              # rebuild splits (deterministic, seed=42)
uv run python -m finsent.baselines         # runnable from any directory
uv run python -m finsent.train_encoder --model answerdotai/ModernBERT-base --seed 1
uv run python -m finsent.llm_classify --limit 5                          # LLM smoke test: prints preds + cost estimate, writes nothing
uv run python -m finsent.llm_classify --model claude-opus-5-5           # full test set → outputs/preds/opus-5-5_zeroshot-low_s0.parquet
uv run python -m finsent.llm_classify --model claude-haiku-5-5 --flip_test 100   # sampling-noise check
uv run python -m finsent.collection         # final benchmark table, ~1.5 min (1000 bootstrap resamples per CI/Δ; --n_boot 200 for a quick look)
uv run python -m finsent.error_analysis     # errors by annotator agreement level + the sentences every clean model gets wrong
uv run python -m finsent.news --symbols AAPL --start 2026-10-01 --end 2026-10-03   # Finnhub smoke test (needs FINNHUB_API_KEY)
uv run python -m finsent.calibration make   # blind self-test file (refuses to overwrite a started file without --force)
uv run python -m finsent.calibration score  # after the user fills my_label: κ + bootstrap CI, per-class report, disagreements
uv run python -m finsent.gold fetch         # watchlist × 2026-10-01..25 → data/gold/pool_2026-10.parquet (~14 min; refuses to overwrite)
uv run python -m finsent.gold sample        # stratified 200 on-topic + 100 off-topic → to_label.csv + sample_meta.parquet
uv run python -m finsent.zero_shot --split gold            # FinBERT zero-shot on gold → outputs/preds_gold/
uv run python -m finsent.llm_classify --gold [--model claude-opus-5-5]   # same Phase 4 prompt/cache; Opus ≈ $0.56 per 200
uv run python -m finsent.baselines          # also writes gold preds for majority / tfidf-lr (50agree)
uv run python -m finsent.gold_eval          # gold report card (reference DeBERTa, falls back to Opus)
uv run python -m finsent.gold_errors make   # 93 on-topic gold-neutral headlines, blind (no preds) → data/gold/error_coding.csv; refuses to overwrite once coding started
uv run python -m finsent.gold_errors score  # after coding: model-sentiment rate by category / guide_clear / conf
uv run python -m finsent.silver fetch       # watchlist × 2026-07-01..09-30 → data/silver/pool_2026-07-09.parquet (~50 min; rerun resumes from pool_parts/)
uv run python -m finsent.silver build       # pool → data/silver/candidates.parquet (on-topic, deduped, no headline from the gold pool)
uv run python -m finsent.llm_classify --silver [--limit 100]   # teacher labels (Haiku zero-shot, Phase 4 prompt); --limit = random-sample smoke + cost extrapolation
uv run python -m finsent.silver split       # teacher labels → data/silver/train/val/test.parquet (refuses to overwrite)
uv run python -m finsent.distill_eval latency   # CPU ms/headline for each encoder architecture + 20 timed Haiku calls (≈ $0.0014)
uv run python -m finsent.distill_eval           # Phase 7 report card (aggregate only)
uv run python -m finsent.predict "headline" ...  # score headlines with the deployed student (models/ModernBERT-base_silver+pb_s1); --file/--column/--out for batches
uv run python -m finsent.predict --check        # local CPU vs Colab gold predictions (no labels read)
uv run streamlit run app/streamlit_app.py    # dashboard on localhost:8501
uv run pytest -q                              # market alignment + pipeline idempotency tests
uv run python -m finsent.pipeline run       # daily job (Actions): refetch last 3 UTC days, ingest new rows, rebuild aggregates + prices
uv run python -m finsent.pipeline backfill  # one-off (done): ingest both frozen pools + fetch 10-26 → yesterday (~25 min)
uv run python -m finsent.pipeline aggregate # rebuild aggregates + prices from the store only
uv run python -m finsent.gold check         # validate labeled.csv (gold_id ≤ 200; accepts neg/neu/pos, h/l); progress only until complete, then label × stratum + market_move tables
```

**Claude API**: needs `ANTHROPIC_API_KEY` in `.env` — a Claude Pro subscription does **not** include API credit (separate prepaid billing in the Console). Every LLM result is cached in `outputs/llm_cache.jsonl` keyed by prompt version + model + few_shot + effort + replicate + sentence, so reruns are free and resumable. Phase 4 total spend ≈ $2.5 (Haiku runs ~$0.05 each, Opus run $2.05, flip tests $0.29).

Colab workflow lives in `notebooks/02_colab_grid.ipynb` (open from GitHub; the repo is public — `03_colab_gold.ipynb` also accepts an optional `GITHUB_TOKEN` Colab secret in case it is made private). `outputs/preds` and `outputs/logs` are symlinked to `MyDrive/finsent_outputs/` so a disconnect loses nothing — rerun all cells and `run_grid` resumes. On Colab, **do not let pip reinstall torch** — the `torch>=2.15` requirement will clobber Colab's CUDA build:

```python
!pip install -e . --no-deps -q
!pip install -q "transformers>=5.0" datasets accelerate
# fallback if the editable install misbehaves:
# sys.path.insert(0, "/content/finsent/src")
```

## 5. Code conventions

- **All paths go through the constants in `data.py`** — never hardcode a relative path. `PROJECT_ROOT = Path(__file__).resolve().parents[2]`, from which `RAW_DIR / PROCESSED_DIR / GOLD_DIR / SILVER_DIR / LIVE_DIR / OUTPUTS_DIR / MODELS_DIR` are derived.
  - Verified 2026-11-18 by running `baselines.py` from `/tmp`: all 8 scores identical to a run from the project root, and artifacts still landed inside the project.
  - `data/processed/*.parquet` is committed deliberately, so Colab and local are guaranteed to use the same split rather than relying on `train_test_split` being reproducible across library versions.
- **One label order everywhere**: `{0: negative, 1: neutral, 2: positive}` (`LABEL2ID` / `ID2LABEL` in `data.py`). Any external model must be mapped through its own `model.config.id2label` — never assume it agrees.
- **One ruler for every model**: all evaluation goes through `evaluate.summarize()`, which carries a bootstrap 95% CI. Do not write a separate metric function for a particular model; the benchmark stops being comparable.
- Split strategy: a single stratified 70/15/15 split over the **widest subset, 50agree** (3,386 / 726 / 726), with a boolean `all_agree` column per row. This keeps train and test disjoint no matter which subset is trained on — the subsets are nested (AllAgree ⊂ 75 ⊂ 66 ⊂ 50), so splitting per subset would leak.
- Every model reports on **two test sets**: `test=allagree` (347 sentences, clean) and `test=50agree` (726 sentences, full, includes ambiguous cases). For mechanism questions, also split test=50agree into its two **disjoint** halves: clean (347, `all_agree`) and ambiguous (379, `~all_agree`) — test=50agree contains the clean half, so comparing it with test=allagree dilutes effects.
- **Comparing two models = `evaluate.paired_bootstrap()`**, not eyeballing whether two independent CIs overlap. Same resampled sentences for both sides; pass a list of per-seed prediction arrays to average over seeds. All files in `outputs/preds/` share the test-set row order (assert it before pairing).
- Explore in `notebooks/`; once logic is settled, move it into `src/finsent/` as functions.
- In argparse `help=` strings, a literal `%` must be escaped as `%%`, or `--help` raises `ValueError` (already hit once via "100%").

## 6. Established results and decisions — do not recompute

**Data**: PhraseBank 50agree, ~4,840 sentences after dedup. Class balance negative 12.5% / neutral 59.4% / positive 28.1%. Sentence length mean 23 words, p99 50 words → `max_length=64` is sufficient; attention is O(n²), so 128 quadruples the cost to catch under 1% of the tail.

**Phase 2 benchmark (macro-F1)**:

| Model | Train set | test=allagree | test=50agree |
|---|---|---|---|
| majority | either | 0.260 | 0.248 (accuracy 0.594) |
| tfidf_lr | allagree (1,569) | **0.881** [.836, .919] | 0.680 [.635, .720] |
| tfidf_lr | 50agree (3,386) | 0.861 [.817, .907] | **0.750** [.712, .785] |

**Three findings**:

1. **Train on 50agree by default.** It is clearly better on the full test set (CIs barely overlap) and not meaningfully worse on the clean one (CIs overlap heavily). The size confound (50agree carries 2.16× the data) was **resolved in Phase 3** by an equal-size control — both effects are real and separate; see "Equal-size control" below.
2. **Errors are about whether a signal exists, not about its direction.** Of the best model's 155 errors, positive↔neutral accounts for 66% and negative↔positive only 13%. This mirrors the disagreement pattern among the human annotators → a real share of the remaining error is task-intrinsic ambiguity, not model capacity. **For Phase 3, watch positive/negative recall (currently 0.696 / 0.692), not overall accuracy.**
3. **No shortcut learning.** Not a single company name appears among the top-weighted TF-IDF features; `min_df=2` filtered them out, since most occur once. The strongest neutral features are `is / approximately / includes / no / be / other` — purely descriptive words, **and all of them are in the NLTK English stopword list**. That is the empirical case for deliberately not removing stopwords.

**Phase 3 benchmark** (Colab grid, lr 2e-5, 4 epochs, bs 32, max_len 64; mean ± std over seeds {1, 2, 3}; per-run bootstrap CI half-width on test=50agree ≈ ±0.028):

| Model | Train set | test=allagree | test=50agree | neg / pos recall (50agree) |
|---|---|---|---|---|
| tfidf_lr (Phase 2) | 50agree | 0.861 | 0.750 | 0.692 / 0.696 |
| ModernBERT-base | 50agree | 0.954 ± .007 | 0.849 ± .008 | 0.875 / 0.758 |
| DeBERTa-v3-base | 50agree | 0.952 ± .011 | 0.866 ± .001 | 0.930 / 0.806 |
| FinBERT ⚠️ contaminated | 50agree | 0.966 ± .010 | 0.884 ± .007 | 0.901 / 0.861 |
| FinBERT **zero-shot** (no training on our data) | — | 0.947 | 0.881 | 0.956 / 0.907 |

(A local MPS fp32 ModernBERT s42 run gave 0.949 / 0.839 — consistent; kept as a reference, not in the means.)

- **All three encoders clear acceptance** (+0.10–0.13 over TF-IDF; CIs disjoint).
- **test=allagree is saturated** (0.95–0.97 for every encoder) — the clean test cannot rank encoders; test=50agree, specifically its ambiguous half, is where they separate.
- **Seed noise (std 0.001–0.008) ≪ test-sampling noise (±0.028)**: uncertainty comes from having 726 test sentences, not from seeds.
- **Clean-model ranking** (paired bootstrap, 3-seed means): DeBERTa − ModernBERT = +0.018 [−0.001, +0.037] on test=50agree — **borderline**. Split: clean −0.002 (tie), ambiguous **+0.033 [+0.004, +0.064]**. DeBERTa's edge is entirely on ambiguous sentences.
- **FinBERT contamination, quantified**: fine-tuned − zero-shot = **+0.003 [−0.017, +0.022]** on test=50agree — our training adds nothing (only +0.019 on the clean half). On the ambiguous half, zero-shot FinBERT (0.827) is the **best model of all** (FinBERT-ft 0.816, DeBERTa 0.794, ModernBERT 0.761): with no exposure to our labels, it best matches PhraseBank's labeling convention exactly where convention matters most. Other signs: epoch-1 val macro-F1 0.85–0.89 (ModernBERT 0.69–0.78), and halving the data costs it only 0.011. → **FinBERT is excluded from the body-quality ranking** and reported separately. Not yet separable: seen-PhraseBank vs financial-domain pretraining — the Phase 6 gold set (sentences it cannot have seen) is the clean test.
- **Finding 2 strengthens**: errors per run 155 (TF-IDF) → 104 / 88 / 77 (ModernBERT / DeBERTa / FinBERT); positive↔neutral 71–79% of errors, negative↔positive only 4–7%. Positive remains the hardest class for every model.

**Equal-size control for Finding 1** (train=allagree vs train=50agree-n1569, both 1,569 rows and 200 steps; best epoch ≈ 4 in both, so checkpoint selection on different val sets did not matter). Macro-F1 on the two disjoint halves of the test set:

| Model | Train set | clean (347) | ambiguous (379) |
|---|---|---|---|
| ModernBERT | allagree | **0.919** | 0.610 |
| | 50agree-n1569 | 0.896 | **0.680** |
| DeBERTa | allagree | 0.949 | 0.639 |
| | 50agree-n1569 (s1 only, see §8) | 0.950 | **0.760** |
| FinBERT | allagree | **0.963** | 0.747 |
| | 50agree-n1569 | 0.951 | **0.806** |

- Paired bootstrap, n1569 − allagree on the **ambiguous** half: +0.070 / +0.120 / +0.059 — **significant for all three**. On the **clean** half: −0.024 / +0.001 / −0.012 — **significant for none** (ModernBERT closest: [−0.047, +0.003]).
- → **At equal size, seeing ambiguous examples brings a large gain on ambiguous sentences at little or no cost on clean ones.** The effect is asymmetric, not a symmetric "match the test distribution." The small clean-side dip has a simpler explanation: n1569 holds only ~730 clean rows vs 1,569.
- **Data size is a separate, larger effect**: n1569 → full 50agree adds +0.070 on test=50agree for ModernBERT (+0.011 for FinBERT, which already knows the task). Caveat: more data also means more steps (200 → 424), and n1569 ModernBERT was still improving at epoch 4, so part of this "size" effect is under-training.
- Open caveat: ambiguous labels are annotator majority votes, so the gain may be learning *annotator convention* rather than financial semantics. Phase 6 (new headlines, new annotator) tests whether it transfers.

**Phase 4 benchmark — LLMs, no training data** (Claude via `llm_classify.py`, structured outputs, effort `low` unless noted, single run each; failures would count as errors — there were 0):

| Model | test=allagree | test=50agree | clean (347) | ambiguous (379) | neg / neu / pos recall | cost / 726 |
|---|---|---|---|---|---|---|
| **Opus 5.5 zero-shot** | 0.953 | **0.865** [.840, .890] | 0.953 | **0.791** | 0.934 / 0.856 / **0.848** | $2.05 |
| Haiku 5.5 zero-shot | 0.963 | 0.844 [.813, .872] | 0.963 | 0.739 | 0.923 / 0.916 / 0.676 | $0.052 |
| Haiku 5.5 few-shot | 0.963 | 0.840 | 0.963 | 0.733 | 0.934 / 0.912 / 0.667 | $0.064 |
| Haiku 5.5 zero-shot, effort medium | 0.959 | 0.835 | — | — | 0.890 / 0.910 / 0.681 | $0.055 |
| *ref: DeBERTa-ft (3 seeds)* | 0.952 | 0.866 | 0.952 | 0.794 | 0.930 / 0.902 / 0.806 | — |

Paired bootstrap (A − B):

| Comparison | test=50agree | clean | ambiguous |
|---|---|---|---|
| Opus − DeBERTa | −0.001 [−0.028, +0.026] | +0.001 | −0.003 |
| Opus − Haiku | +0.022 [−0.005, +0.049] | −0.010 | **+0.051 [+0.005, +0.097]** |
| Haiku-zs − DeBERTa | −0.023 [−0.052, +0.006] | +0.011 | **−0.055 [−0.099, −0.007]** |
| Haiku-fs − Haiku-zs | −0.004 [−0.023, +0.015] | −0.000 | −0.006 |
| Haiku medium − low | −0.009 [−0.025, +0.006] | −0.004 | −0.013 |

- **Opus zero-shot ties fine-tuned DeBERTa on every slice** (all |Δ| ≤ 0.003): a general LLM with zero training data matches the best clean fine-tuned encoder.
- **Haiku's gap is model size, not "LLMs can't learn the convention"**: Haiku trails DeBERTa only on the ambiguous half (−0.055, sig.); Opus closes that gap entirely. On the clean half Haiku is the top scorer of all (0.963, n.s.).
- **Mechanism — a threshold bias, not a comprehension gap.** On the ambiguous half, Haiku predicts positive for **21%** of sentences (true 33%; errors pos→neu 64 vs neu→pos 19); Opus predicts **35%** (errors 31 vs 39, balanced). Neither model ever confuses negative with positive. 98 of Haiku's 109 errors are on the ambiguous half. Opus and Haiku disagree on 98 sentences, 84% ambiguous.
- **Neither few-shot nor more thinking moves Haiku's threshold**: few-shot −0.004, effort medium −0.009 (both n.s.); positive share on ambiguous stays 21–22%. The 3 few-shot examples are clear-cut cases, while all of Haiku's errors are borderline ones. Output is ~19–28 tokens/sentence, i.e. almost no thinking even at medium. A prompt that states the convention (e.g. "reported growth in sales/profit counts as positive") might fix it — **if tried, tune on val, never on test**.
- **Sampling noise is negligible** (temperature can no longer be set): `--flip_test 100` flipped **2/100 (Haiku), 1/100 (Opus)**, all on ambiguous sentences with low confidence (flipped mean conf 0.75 / 0.50 vs 0.83 stable). Far below the ±0.03 CI → no self-consistency voting needed for benchmarking.
- **Verbalized confidence is informative**: ECE 0.055 (Opus) / 0.042 (Haiku). Opus accuracy rises monotonically with confidence (0.55 → 0.79 → 0.90 → 0.98 → 1.00 across bins <.7 / .7–.8 / .8–.9 / .9–.95 / ≥.95); Haiku is non-monotonic at the low end (0.72 at <.7 but 0.67 at .7–.8). Both are ~99% accurate at confidence ≥ 0.9 → usable as a silver-label filter or sample weight in Phase 7. The pre-run worry that few-shot examples fixed at 0.9 would collapse confidence did not happen (21% exactly 0.9 vs 16% zero-shot).
- **Pre-registered rule and what happened**: before running, the rule was "Haiku few-shot ≈ DeBERTa (n.s.) → skip Opus; clearly lower → run Opus zero-shot". Result: −0.026 [−0.054, **+0.000**] — exactly on the boundary (and significant on the ambiguous half). Opus was run anyway because the rule's purpose (separate "small model" from "LLMs as a family") was unresolved; this added a result, it did not change any Haiku number.
- **Caveat — contamination applies to LLMs too**: PhraseBank has been public since 2014; Opus matching the annotator convention on ambiguous sentences may partly be memorization, which larger models do more of. Not testable on PhraseBank — Phase 6 again.
- **Phase 7 teacher: deferred to Phase 6.** Opus = best quality (≈$56 per 20k headlines), Haiku = 40× cheaper (≈$1.4) but would pass its positive-undercall bias to the student. "Best" depends on which labeling convention is wanted, and the Phase 6 gold set defines that — run both LLMs on the gold set (Opus < $1 per 300 headlines) and choose then.

**Phase 5 — final table** (`collection.py`; every number above reproduces from `outputs/preds/`; Δ = paired bootstrap vs DeBERTa-50agree, * = significant):

| Family | Model | Training data | test=50agree [95% CI] | clean | ambiguous | Δ vs DeBERTa |
|---|---|---|---|---|---|---|
| baseline | majority | — | 0.248 | 0.260 | 0.237 | −0.618* |
| baseline | TF-IDF + LR | 3,386 | 0.750 [.712, .785] | 0.861 | 0.648 | −0.116* |
| encoder | ModernBERT-base | 3,386 | 0.849 [.823, .872] | 0.954 | 0.761 | −0.018 |
| encoder | **DeBERTa-v3-base** | 3,386 | **0.866** [.842, .891] | 0.952 | 0.794 | ref |
| LLM | Haiku 5.5 zero-shot | none | 0.844 [.813, .872] | 0.963 | 0.739 | −0.023 |
| LLM | **Opus 5.5 zero-shot** | none | **0.865** [.840, .890] | 0.953 | 0.791 | −0.001 |
| ⚠️ contaminated | FinBERT fine-tuned / zero-shot | saw PhraseBank | 0.884 / 0.881 | 0.966 / 0.947 | 0.816 / 0.827 | +0.018 / +0.015 |

**Headline result: among clean models, fine-tuned DeBERTa and zero-shot Opus tie for first; FinBERT's lead is contamination.**

**Phase 5 — where the errors are** (`error_analysis.py`). Annotator agreement per test sentence comes from the highest nested PhraseBank subset containing it: 100% (347), 75–99% (171), 66–74% (112), 50–65% (96); labels agree across subsets (0 conflicts).

| Error rate | 100% | 75–99% | 66–74% | 50–65% |
|---|---|---|---|---|
| TF-IDF | 10.4% | 25.1% | 35.7% | 37.5% |
| ModernBERT | 3.1% | 15.0% | 31.8% | 33.7% |
| DeBERTa | 3.1% | 12.1% | 25.6% | 29.5% |
| Haiku | 3.2% | 13.5% | 33.0% | 39.6% |
| Opus | 4.3% | 11.1% | 28.6% | 34.4% |
| FinBERT-zs ⚠️ | 3.5% | 15.2% | 17.9% | 24.0% |
| *one more human annotator vs the majority (≈ 1 − agreement, rough)* | *0%* | *~1–25%* | *~26–34%* | *~35–50%* |

1. **Errors track human disagreement, monotonically, for every model.** On ambiguous strata the clean models err about as often as one more human annotator would disagree with the majority (rough reference: bins are ranges, 5–8 annotators per sentence). → The residual error there is mostly irreducible under this label set; the only stratum with clear headroom is 100% agreement, where good models are at ~3%.
2. **Clean-sentence errors are idiosyncratic, ambiguous-sentence errors are shared.** On 100%-agreement sentences no sentence is missed by ≥3 of the 5 clean models (TF-IDF, ModernBERT, DeBERTa, Haiku, Opus; multi-seed models by majority vote). On the rest, the more ambiguous the sentence, the more models miss it together.
3. **Hard core: 16 sentences (2.2%) wrong for all 5 clean models** — 0 at 100% agreement, 2 at 75%, 7 at 66%, 7 at 50%. In 94% of them all five give the **same** wrong label (models agree with each other, not with the majority). 12/16 are gold positive → predicted neutral — the Haiku threshold mechanism, shared here by every model.
4. **Manual categories of the 16** (judgment, reviewed with the user): (a) **favorable language without numbers** — 8 (growth project, continued investment, product efficiency, "well-located" apartment); PhraseBank's majority read these as positive, models as no clear price impact; a convention question. (b) **procedural disclosures with a positive label** — 4 (AGM approval, securities lending agreement, board incentive plan, ten-year cooperation); the published instruction (R1–R3 in `data/gold/labeling_guide.md`) supports neutral, so these are **likely label noise**; Opus called them neutral at confidence 0.88–0.92. (c) **perspective / missing context** — 4 (layoffs with no stated reason, a divestment the company calls strategic, a contract that helps Ericsson inside Elisa's network, a scam using Google's name).
5. **Strongest contamination evidence so far**: on the hard core the clean models score 0% by construction, while FinBERT zero-shot gets **62%** (10/16) right — including **3 of the 4** category-(b) labels that the text does not support. FinBERT-zs also has the lowest error of any model at 50–65% agreement (24.0%), below the rough one-more-annotator reference. Recovering labels the text cannot justify points to memorization.
6. **Consequence for Phase 6 → `data/gold/labeling_guide.md` (v2).** Gold labels follow Malo et al.'s published instruction (R1–R3) plus the companion-note plan's 8 rules, the key one being the AllAgree-calibrated boundary **direction = a change against a base period, not the presence of a number** (AllAgree sentences with "%": positive 95 / neutral 60 / negative 58, verified). Alignment with PhraseBank is **measured, not imitated**: a blind 80-sentence AllAgree self-test gives a Cohen's κ against the official labels (gate ≥ 0.8). *History:* a first draft (`GUIDELINES.md` v1, rules A1–A6 + worked examples, incl. a user decision on "A3 option (a)") went beyond the plan and was dropped on 2026-11-22. Its one useful by-product, kept for reference only: in PhraseBank **train**, procedural disclosures are 82% neutral (17/17 at 100% agreement), contracts/orders 91% positive (23/24), layoffs 78% negative even without a stated reason — so a rule "layoffs with no reason → neutral" would have contradicted PhraseBank's practice; the κ self-test is the instrument that catches such gaps.

**Phase 6.3a — annotator calibration** (`calibration.py`, 2026-11-30; blind, 80 AllAgree test sentences, `random_state=11`): **Cohen's κ = 0.906 [95% bootstrap CI 0.806, 0.978]**, accuracy 0.950, macro-F1 0.939 → gate ≥ 0.8 passed. Per class recall: negative 1.000 / neutral 0.980 / positive 0.842. The 4 disagreements:

| # | Official | User | Sentence (short) | Reading |
|---|---|---|---|---|
| 3 | positive | neutral | restructuring → "more efficient organization… stable profitability" (company quote) | favorable language without numbers — Phase 5 hard-core category (a) |
| 15 | positive | neutral | Citigroup's GTS "awarded a new mandate" by Pohjola Bank | contract / mandate won = new business (PhraseBank train: contracts 91% positive) |
| 31 | neutral | positive | profit €0.8m on one divestment, loss €0.4m on another | mixed one-off items — not covered by the guide |
| 8 | positive | negative | "Diluted EPS rose to EUR 1.05 from EUR 0.64" | a slip (rule 3 gives positive directly); kept as labeled, not corrected |

- 3 of 4 misses are on the **positive ↔ neutral** axis, and 2 of those are **pos → neu** — the same direction as Haiku's threshold bias and the Phase 5 hard core. The user's tendency on 2026 headlines will lean neutral in the same place models do.
- Every clean model (DeBERTa, Opus, Haiku) gets #3, #8, #15 right; on #31 the LLMs say neutral (correct) and the encoders say negative. A new human annotator's error on AllAgree (5.0%) is about the same as the good models' (3.1–4.3%, Phase 5 table).
- README / interview line: "Blind self-test against the official PhraseBank labels on 80 held-out AllAgree sentences: κ = 0.91 [0.81, 0.98], so the gold set uses the same label definition; the Phase 6 score drop is domain shift, not a change of standard." With n = 80 the CI is wide — always quote it.

**Phase 6.3b — gold sampling design: stratified, not filtered** (decided with the user 2026-11-30). A 6-symbol × 3-day Finnhub probe: only **31%** of tagged headlines mention the symbol (NVDA 24%, JPM 57%); 19% are tagged to >1 symbol; NVDA alone produced 63% of volume; even on-topic headlines are often opinion pieces ("Is Pfizer a good investment?"). Trade-off: sampling everything measures the deployed distribution but ~70% would be near-certain neutral (wide per-class CIs) and **models never see the symbol**, so off-topic errors would mix a task-definition mismatch into the domain-shift result; hard-filtering gives a cleaner comparison but adds a filter definition and stops measuring what Phase 8 sees. Chosen: deterministic `news.mentions_symbol()` flag → **200 on-topic + 100 off-topic**, per-symbol cap 2× fair share per stratum, headline dedupe preferring the named symbol, sampling weights stored. **6.4 reports on-topic (primary: domain shift, teacher choice), off-topic (Phase 8 design: filter, or feed the symbol), and the weighted total (deployment estimate)** — each also with/without `market_move` and for `conf=high`. Phase 7 silver and Phase 8 must use the same `mentions_symbol()` definition.
- **Executed 2026-11-30**: pool 22,347 rows → 14,576 unique headlines (NVDA 4,144 rows, HD 150). No truncation: busiest symbol-day NVDA 10-07 = 224 items spanning 00:06–23:59 UTC. After dedupe **54% on-topic** (higher than the probe's 31% because dedupe prefers the named symbol and widely shared roundups collapse to one row). Caps 14 / 7; sample has 5–15 rows per symbol; weighted on-topic share 54% = pool. Sources: Yahoo 237, Benzinga 41, SeekingAlpha 11, CNBC 6, ChartMill 5.
- **Reduced to 200 on 2026-12-01** (labeling effort; 180 already labeled): gold set = `gold_id` 1–200 of the shuffled, committed sample — a random subset by construction, no resampling or content-based choice. 134 on-topic / 66 off-topic, all 30 symbols on-topic (28 off-topic), ≥3 rows per symbol. `gold.gold_meta()` recomputes weights for the subset (cells missing from the subset spread over their stratum); weighted on-topic share stays 53.9%. CIs are ~1.2× wider than with 300; off-topic (66) is a rough read only.
- **Labeled 2026-12-01 — label distribution**: on-topic 14 neg / 93 neu / 27 pos (134); off-topic 7 / 52 / 7 (66); total 10.5% / 72.5% / 17.0% vs PhraseBank 12.5% / 59.4% / 28.1% — 2026 headlines are more neutral (opinion/clickbait-heavy). Only 14 on-topic negatives → negative-class F1 will be noisy; always quote CIs and per-class recall. `conf=low` 32 rows (12 neutral, 10 pos, 10 neg — rule 8 not followed literally, no notes; kept as written, `conf=high` subset excludes them).
- **`market_move` = `news.is_market_move()` ∪ manual note** (user chose the deterministic rule over hand-flagging, 2026-12-01; only 1 row had been hand-flagged). 19 rows: 18 rule + 1 manual ("Walmart Stock Moves Higher" — the rule misses "moves higher"), 14 on-topic / 5 off-topic. Coarse on purpose (any security or the market; also catches moves with a stated cause); frozen before scoring any model, never tune it on results. Phase 8/9 reuse the same function to drop return-echo headlines.
- Flag audit (all 100 off-topic + 40 on-topic rows read): no false positives seen; one clear miss ("Musk: People Are 'Buying FSD With a Car Attached'" under TSLA — product/CEO, no company name). Several off-topic rows refer to the company only implicitly ("Three Soda Giants Pay Dividends" under PEP, a Buffett-1988 story under KO) — correctly off-topic under R1 (explicit information only).

**Phase 6.4 — scoring design.** Every scorer reads only `data.load_gold_headlines()` (headlines, no labels); only the analysis modules `gold_eval.py` / `gold_errors.py` read `labeled.csv`. Gold preds go to `outputs/preds_gold/<run>.parquet` (`data.save_gold_preds`). Encoders are retrained on Colab with `train_encoder --gold` (same Phase 3 config, 50agree, seeds 1–3, incl. FinBERT-ft — on gold it is finally uncontaminated); their test preds go to `outputs/preds_rerun/`, **never `outputs/preds/`**, so Phase 3–5 numbers stay fixed, and the "drop" uses the same retrained model's PhraseBank score. No `--save_model` (Phase 6 needs predictions only; the plan's `predict.py` is deferred to the Phase 7 student). `evaluate.bootstrap_ci` / `macro_f1` gained an optional `weights` / `sample_weight` for the weighted score.

**Phase 6.4 — results (2026-12-01, all models; `gold_eval.py`).** Encoder reruns on Colab reproduce Phase 3 exactly (all 9 runs: identical test predictions, same_pred = 1.000), so "drop" compares the same model on both sets. Macro-F1, multi-seed models = mean of 3 seeds; Δ = paired bootstrap on on-topic vs DeBERTa:

| Model | on-topic (134) [95% CI] | −market_move (120) | conf=high (113) | off-topic (66) | weighted (200) | PB 50agree | drop | Δ on-topic |
|---|---|---|---|---|---|---|---|---|
| majority | 0.273 | 0.282 | 0.284 | 0.294 | 0.283 | 0.248 | — | −0.307* |
| TF-IDF + LR | 0.441 [.352, .532] | 0.464 | 0.493 | 0.410 | 0.383 | 0.750 | −0.31 | −0.138* |
| ModernBERT-base | 0.575 [.489, .653] | 0.561 | 0.574 | 0.522 | 0.502 | 0.849 | −0.27 | −0.005 |
| **DeBERTa-v3-base** | 0.580 [.490, .656] | 0.569 | 0.571 | 0.445 | 0.521 | 0.866 | −0.29 | ref |
| FinBERT fine-tuned | 0.576 [.471, .670] | 0.554 | 0.565 | 0.572 | 0.553 | 0.884 | −0.31 | −0.003 |
| FinBERT zero-shot | 0.529 [.437, .623] | 0.513 | 0.526 | 0.495 | 0.510 | 0.881 | −0.35 | −0.051 |
| **Haiku 5.5 zero-shot** | **0.610** [.512, .696] | 0.587 | 0.607 | 0.527 | 0.546 | 0.844 | −0.23 | +0.030 |
| Opus 5.5 zero-shot | 0.545 [.452, .630] | 0.525 | 0.526 | 0.503 | 0.502 | 0.865 | −0.32 | −0.035 |

- **Every clean model drops 0.23–0.32**, and the drop does not come from price-move headlines or the annotator's uncertain rows (−market_move / conf=high move scores ≤ 0.04), **nor from the class mix**: reweighting on-topic gold (10/69/20%) to PhraseBank's 12.5/59.4/28.1% raises macro-F1 by only 0.00–0.05 (DeBERTa 0.580 → 0.626, Haiku 0.610 → 0.649, Opus 0.545 → 0.597).
- **Benchmark ranking ≠ deployment ranking**: PhraseBank gaps between models (≤ 0.02) are an order of magnitude smaller than the shift (~0.3), and the order does not carry over (Opus ≥ Haiku there, Haiku ≥ Opus here, n.s. both ways).
- **Statistical power for Phase 7**: paired Δ CIs on 134 on-topic headlines are ±0.07–0.09 → a student must beat DeBERTa by ≳ 0.08 to show it on this gold set. If that matters, label `gold_id` 201–300 (already a random, frozen subset; label before scoring any Phase 7 model).
- **The ranking collapses**: all five non-baseline clean models sit within 0.545–0.610, no pair separable (Haiku − Opus +0.065 [−0.003, +0.131]; Haiku − DeBERTa +0.030 [−0.049, +0.107]). CIs are ±0.09 with 134 headlines — the gold set can separate baselines from models, not models from each other.
- **FinBERT's PhraseBank lead disappears on unseen headlines**: FinBERT-ft − DeBERTa = −0.003 [−0.097, +0.085]. Closes the Phase 3 open question as far as n = 134 allows: no detectable benefit from financial-domain pretraining once PhraseBank memorization cannot help. Fine-tuning on our 50agree still helps FinBERT on gold (ft − zs +0.047 [+0.011, +0.087]).
- **Off-topic**: models put sentiment on 15–42% of gold-neutral off-topic headlines (DeBERTa 41%, Opus 42%, Haiku 27%) → Phase 8 must either filter with `mentions_symbol()` or score only on-topic rows; aggregating raw company-news sentiment per symbol would mix in other companies' news.
- **Verbalized confidence is much weaker on gold than on PhraseBank**: accuracy at conf ≥ 0.9 is 0.90 (Haiku, n = 29) / 0.78 (Opus, n = 32) vs ~0.99 on PhraseBank, and only ~15% of headlines reach it → a conf ≥ 0.9 silver filter in Phase 7 would discard ~85% of labels and still not be clean; at most use confidence as a sample weight.
- **Phase 7 teacher: Haiku 5.5 zero-shot** (confirmed by the user 2026-12-01). Its point estimate is ≥ Opus on every slice (on-topic, −mm, conf=high, off-topic, weighted), its predicted-positive share (32%) is closer to gold (20%) than Opus's (42%), and it is 40× cheaper. The edge over Opus is not significant, so the cost argument decides; the choice is tied to this annotator's convention (see the open question below).
- **The error direction reverses vs PhraseBank — for every family.** There, models under-called positive (Haiku pos→neu). Here they **over-call sentiment on headlines the annotator labeled neutral**: neutral recall Opus 0.44 / DeBERTa 0.52 / Haiku 0.61 / ModernBERT 0.63 / FinBERT-zs 0.63; DeBERTa, trained on PhraseBank's own labels, predicts positive for 37% — so this is not an LLM quirk; Opus predicts positive for 42% of on-topic headlines vs 20% gold. Negatives and positives themselves are mostly recognized (Opus pos recall 0.89). The ranking flips too: on PhraseBank Opus > Haiku; here Haiku's conservatism matches the gold convention better.
- **Not an opinion/clickbait effect** (mechanical genre split by "?" / buy-could-should-style words): gold-neutral → predicted sentiment is as high or higher on plain news statements (Opus 60%, Haiku 44%) as on opinion/question headlines (50% / 31%).
- **Open interpretive question — domain shift vs annotator threshold.** The κ self-test showed the annotator leans neutral exactly here (missed "awarded a new mandate" → positive), and PhraseBank's own practice labels contracts/deals positive (91%). 2026 headlines contain far more number-free deal/product/strategy news than PhraseBank AllAgree, where the self-test could not probe that boundary. So part of the "drop" may be a stricter neutral threshold, not model failure. To separate: (1) error analysis — the user categorizes the gold-neutral → predicted-sentiment headlines (categorize, never relabel; no LLM review of labels); (2) intra-annotator κ in a week; (3) ideally a second annotator on ~100 headlines. Until then, report the drop as "domain shift + possible convention gap", not pure domain shift.

**Phase 7 — design (agreed with the user 2026-12-01; deviations from the companion note are marked ≠).**

- **Gate (blindness)**: until the 93-headline error coding and the ~12-08 intra-annotator relabel are done, Phase 7 output on gold is looked at **in aggregate only** — no per-headline student predictions, which would unblind the coding and the relabel.
- **7.1 Silver pool** (`silver.py`): watchlist × **2026-07-01..09-30** (Finnhub free tier serves July, probed). ≠ **Time-disjoint from gold** (Oct 1–25) instead of the note's exact-headline removal: exact matching misses the same story reworded by another outlet; a date split removes it by construction and makes the test forward-in-time. Extra guard: drop any candidate whose normalized headline appears anywhere in the October gold pool. ≠ **On-topic only** (`mentions_symbol()`): gold off-topic labels are relative to the tagged symbol, which the model never sees → training on off-topic would teach a mis-defined task; Phase 8 filters with the same flag. Dedupe via `gold.dedupe()`. `market_move` rows kept (flag column only).
  - **Executed 2026-12-01**: 2,760 requests, ~60 min. Pool 69,161 rows → 43,515 unique → **23,064 on-topic candidates** (53%, same share as the gold pool's 54%) after dropping **125** whose normalized headline also occurs in the October gold pool — all recurring templates ("XOM Gains As Market Dips: What You Should Know", "Will Pfizer Beat Estimates Again…", "X vs. Y: Which Is a Better Buy in 2026?"), confirming the guard is needed. Per month 9,887 / 4,553 / 8,624; NVDA 2,261 … PG 148; market_move 7.9%; headlines mean 12.6 words (p75 14) → `max_length=64` still ample. NVDA hit the per-request cap on 2 days (07-28, 09-03; early-day items lost) — not refetched, silver is training data with no sampling weights.
  - **Finnhub Yahoo-feed gap, mid/late August**: Yahoo items per week fell 5,000 → 2,136 → 719 → 217 (weeks of 08-10 / 17 / 24), then recovered to 3,381; Benzinga / SeekingAlpha / ChartMill stayed flat. Seen in all 30 separate symbol fetches over an hour → provider-side, not a transient error. Accepted (Yahoo is still 73% of candidates vs 79% of gold). **Phase 8 must monitor per-source daily volume** — a silent feed outage would look like a sentiment/volume change.
- **7.2 Teacher labels**: Haiku 5.5, ≠ **zero-shot** (few-shot did not help, Phase 4), effort low, **Phase 4 prompt unchanged** — same `PROMPT_VERSION`, so the silver teacher is exactly the one scored in 6.4. No guide-aware prompt: tuning a prompt would need a dev set separate from gold, otherwise it is tuning on the test set. Smoke 100 → check cost (≈ $0.052 / 726 measured → ~$2 per 27k) → full run with the existing real-time runner + cache (Batch API not used: it would save < $2). Parse failures dropped and counted; `conf` kept.
  - **Executed 2026-12-01** (`llm_classify --silver`): 23,064 labeled, **0 failures, $1.62**, ~70 min at 8 workers. Silver label mix **neg 20.2 / neu 45.4 / pos 34.4%** — vs Haiku's own predictions on gold on-topic 18.7 / 49.3 / 32.1% (same distribution as seen by the teacher → the Jul–Sep pool and the October gold set match) and vs gold truth 10.4 / 69.4 / 20.1% → **silver inherits the teacher's sentiment over-call** (known, accepted when choosing the teacher). Stable by month (neutral 42 / 47 / 48% Jul/Aug/Sep — the August Yahoo gap left no mark) and by source except small ones (ChartMill 62% positive, n = 104). Confidence median 0.70, only 9% ≥ 0.9; mean conf neg 0.75 / neu 0.68 / pos 0.77.
- **7.3 Silver QA** ≠ the note's "check 200 silver labels yourself": checking labels while seeing the LLM's label anchors the checker and inflates accuracy. Haiku's score on gold *is* the blind, random-sample audit of silver quality from the same kind of headlines → that is the README number. Saves 200 labels.
  - **Result (2026-12-01, gold on-topic n = 134, aggregate)**: silver-label **accuracy 0.657 [95% CI 0.575, 0.731]** (weighted to the pool's symbol mix 0.673), macro-F1 0.610. Far below the companion note's illustrative "88%". The noise is **one-directional**: 36 of 46 errors are gold-neutral → teacher-sentiment (14 → neg, 22 → pos); direction flips neg↔pos 1. Precision by teacher label: **neutral 0.86, positive 0.49, negative 0.40**; recall neg 0.71 / neu 0.61 / pos 0.78. So a teacher "neutral" is reliable, while roughly half of its positive/negative labels are neutral by the gold convention. README line: "LLM silver labels agree with the hand-labeled gold set 66% of the time [58%, 73%]; errors are almost all over-calling sentiment on neutral headlines, never the wrong direction." Caveat: part of this may be the annotator-threshold question (§6 open question) — the error coding decides how much.
- **7.4 Split**: stratified random silver train / val / test (~90/5/5), parquet committed (as for PhraseBank). Silver test measures **fidelity** (student vs teacher, large n, precise); gold measures **accuracy** vs truth.
  - **Executed 2026-12-01** (`silver split`, seed 0): train **20,756** / val **1,154** / test **1,154**, label mix identical in all three (0.20 / 0.45 / 0.34). Caveat: templated headlines ("X Gains As Market Dips…") land in both train and test, so silver-test agreement is optimistic — gold is the honest test.
- **7.5 Student** (Colab), pre-registered grid: **ModernBERT-base × {PB-only, silver-only, PB+silver} × seeds 1–3** (PB-only = existing 6.4 runs). Checkpoint selection on **silver val**, never gold. ModernBERT over DeBERTa for CPU inference speed (Phase 8). Same Phase 3 config (lr 2e-5, 4 epochs, bs 32, max_len 64). `--save_model` for seed 1 of both silver configs; **deployment model (Phase 8) = the config with the higher mean silver-val macro-F1** (pre-registered; never chosen on gold). Runs via `notebooks/04_colab_silver.ipynb`; `train_encoder` gained `--add_pb_train` (appends PhraseBank 50agree train, tag `silver+pb`) and `--silver_test` (→ `outputs/preds_silver/`), and any run not trained on PhraseBank alone now writes its PhraseBank test preds to `preds_rerun/`, never `preds/` (keeps `collection.py`'s Phase 5 table fixed). Local MPS smoke test (200 rows, 1 epoch) passed end to end; its outputs were deleted. Conf-weighted training only as a pre-declared ablation; no picking the best variant on gold. §8 Phase 3 item 8 (small-data rerun) is closed: silver is ~10× PhraseBank, the plateau regime does not apply.
- **7.6 Evaluation** (extend `gold_eval.py`): gold on-topic F1 [CI], Δ vs teacher, Δ vs DeBERTa-PB, agreement with teacher (silver test + gold), PhraseBank test=50agree (forgetting), CPU ms/headline, cost per 10k.
- **Pre-registered expectations / power**: silver-only student ≈ teacher; ≈ +0.03 over PB-only, which **the gold set cannot detect** (±0.08–0.09; user chose to accept this rather than label `gold_id` 201–300). So the Phase 7 claim is "teacher-level quality at ~0 cost and ms latency", backed by fidelity on silver test + CIs on gold — not "the student is better".
- **7.5 executed 2026-12-02** (Colab T4, 23–31 min/run; zip also carried the 18 Phase 6.4 files, verified byte-identical before merging): all 6 runs predict 3 classes; val curves flat from epoch 2–4 (not under-trained). Mean silver-val macro-F1: **silver+pb 0.8276** vs silver 0.8227 → by the pre-registered rule the **deployed student = `ModernBERT-base_silver+pb_s1`** (weights on Drive `finsent_outputs/models_p7/`).

**Phase 7.6 — results (2026-12-02; `distill_eval.py`, aggregate only per the blindness gate).** Gold on-topic n = 134; multi-seed = mean of 3; Δ = paired bootstrap:

| Model | gold on-topic [95% CI] | Δ vs teacher | Δ vs ModernBERT-PB | agree w/ teacher (gold / silver test) | neutral recall | pred pos share | PB 50agree | ms / headline | $ / 10k |
|---|---|---|---|---|---|---|---|---|---|
| **student silver+pb (deployed)** | **0.618** [.524, .697] | +0.008 [−.063, +.086] | +0.043 [−.019, +.111] | 78% / 81.6% | 0.61 | 31% | **0.861** | CPU 15.8 (bs 1) / 7.4 (bs 32) | ≈0 |
| student silver | 0.620 [.523, .699] | +0.010 [−.065, +.086] | +0.045 [−.027, +.114] | 79% / 80.0% | 0.63 | 30% | 0.769 | same | ≈0 |
| teacher Haiku 5.5 zero-shot | 0.610 [.512, .696] | ref | +0.035 | — | 0.61 | 32% | 0.844 | API 1,253 (sequential) | $0.70 |
| Opus 5.5 zero-shot | 0.545 | −0.065 | −0.030 | 78% / — | 0.44 | 42% | 0.865 | — | $27.95 |
| ModernBERT PhraseBank-only | 0.575 | −0.035 | ref | 65% / — | 0.63 | 28% | 0.849 | CPU 15.8 / 7.4 | ≈0 |
| DeBERTa PhraseBank-only | 0.580 | −0.030 | +0.005 | 73% / — | 0.52 | 37% | 0.866 | CPU 25.4 / 7.9 | ≈0 |
| FinBERT off-the-shelf | 0.529 | −0.081 | −0.046 | 67% / — | 0.63 | 24% | 0.881 ⚠️ | CPU 12.2 / 5.0 | ≈0 |

- **Pre-registered expectation met: student ≈ teacher** (+0.008, CI ±0.075) at ~80–170× lower latency (15.8 / 7.4 ms on the M5 CPU vs 1.25 s per API call) and no per-headline cost ($0.70 per 10k for Haiku, $28 for Opus). Latency is architecture-only (measured with the pretrained HF architecture; weights do not change it); GitHub Actions x86 runners will be slower — re-measure in Phase 8.
- **Silver vs PhraseBank-only: +0.043, not significant** — exactly the "≈ +0.03, undetectable on 134 headlines" pre-registered; do not claim the student beats PB-trained encoders.
- **The student inherits the teacher's behaviour, not just its score**: positive share 31% vs teacher 32% (gold 20%), neutral recall 0.61 = teacher's. Distillation copies the convention, including the over-call.
- **Fidelity ≈ 80%, and the disagreements are where the teacher is unsure** (silver test, deployed config, 3 seeds): agreement 67% at teacher conf < 0.65 → 82% (.65–.75) → 93% (.75–.85) → 99% (≥ .85). Student max-prob 0.92 when agreeing vs 0.77 when not. On gold, the student agrees with Haiku (78%) as often as Opus does (78%) → the residual disagreement is boundary noise in the teacher, not a failure to learn it. Student max-prob vs gold accuracy is only weakly informative (≤ .7: 0.39, > .97: 0.77, non-monotonic in between, small bins) — don't use it as a filter in Phase 8 without more evidence.
- **Adding PhraseBank costs nothing on gold and prevents forgetting**: on PhraseBank test=50agree, silver-only − PB-only = **−0.079 [−0.109, −0.049]** (significant forgetting / convention drift), silver+pb − PB-only = +0.012 [−0.008, +0.032] (none). On gold the two silver configs tie (0.618 vs 0.620). The pre-registered rule (silver val) picked silver+pb independently of this.
- Off-topic (gold_eval): silver 0.644 / silver+pb 0.577; weighted 0.610 / 0.558 — both rough reads (n = 66), Phase 8 filters off-topic anyway.
- **Companion-note checkpoint table, answered**: FinBERT off-the-shelf 0.529 / 67% agreement / 12 ms / ≈0; LLM teacher 0.610 / 100% / 1.25 s / $0.70 per 10k; ModernBERT student 0.618 / 78% (gold), 82% (silver test) / 16 ms / ≈0.
- **7.7** `predict.py`: `load_scorer(model)` → callable on a list of headlines → `label / pred / p_neg / p_neu / p_pos`; `model` = local dir (default `models/ModernBERT-base_silver+pb_s1`, downloaded from Drive) or an HF Hub repo id (Phase 8 on GitHub Actions). Label order mapped through `config.id2label` (saved config is negative/neutral/positive = ours). Scores headlines only — the caller must filter on-topic with `mentions_symbol()`.
  - **Executed 2026-12-02**: `--check` re-scores the 200 gold headlines on the local CPU (fp32) — same prediction as Colab on **99.0%**; the 2 flips had Colab top-2 margins 0.022 / 0.043 (median margin 0.85) and max |Δprob| = 0.031 → fp16-inference noise on the T4, not a weight or mapping problem. Check now fails only on a flip with margin ≥ 0.1 or |Δprob| > 0.1. Real-weight latency 7.5–8.7 ms/headline at batch 32 (matches the architecture-only measurement).
  - **README / interview line**: "Distilled Claude Haiku into ModernBERT-base on 23k LLM-labeled 2026 headlines ($1.62 of API calls): on a hand-labeled, time-disjoint gold set the student scores macro-F1 0.62 vs the teacher's 0.61 (Δ +0.01, 95% CI ±0.08), at 16 ms per headline on a laptop CPU instead of 1.3 s per API call — and it inherits the teacher's labeling convention, including its tendency to over-call sentiment (silver labels agree with gold 66%)." 

**Phase 8 — design (agreed with the user 2026-12-02).**

- **Scope**: only the 30-symbol watchlist, only `mentions_symbol()` on-topic rows are scored (off-topic rows stored unscored, for volume monitoring). `market_news()` dropped: no history to backfill, no symbol, never validated on gold/silver. Model = HF `Frankjia2007/finsent-modernbert` **pinned to revision `7a11177`** (`model` column = repo@rev). `score = p_pos − p_neg`; the student over-calls sentiment, so the *level* is biased — Phase 9 should use changes / z / cross-section.
- **Alignment** (`market.align_to_trading_day`): trade_date = first NYSE session whose **actual** `market_close` (UTC, from `pandas_market_calendars`) is strictly after the publish time — half-days (11-27, 12-24 close 13:00 ET), DST, weekends, holidays handled by construction; a hard-coded 16:00 ET would leak half-day 13:00–16:00 news into the closed session. Prices: adjusted Open + Close, full re-download each run (dividends rewrite history), only sessions already closed (an intraday 12-02 pull returned a wrong open).
- **Store**: key `(id, symbol)` (unique in both pools, also by url); a headline tagged to several symbols is one row per symbol (on-topic is relative to the symbol) but scored once. Partitioned by UTC publish date → each daily commit touches ~4 × 100 KB files. Daily run refetches the last 3 days (late Finnhub items); later arrivals are lost. Flags: `market_move`; `in_gold` (all 300 sampled gold headlines incl. unlabeled 201–300 — **hidden from per-headline dashboard views until the blindness gate lifts**); `in_silver_train` (student saw it → in-sample score); `origin` (pool_silver / pool_gold / backfill / live); `fetched_utc` (live rows only → Phase 9 "as-available" check).
- **Aggregates** (rebuilt from the full store each run): `daily_market` dedupes a headline within a trade_date; `sentiment` (all on-topic), **`sentiment_ex_mm`** (without price-echo headlines — Phase 9 primary, dashboard default), `sentiment_ew` (equal-weight across symbols; NVDA ≈ 10% of headlines), pos/neg share, `silver_train_share`, `sentiment_z` (vs the *previous* 30 trading days), `partial` (session not closed, or window starts before the data). `ticker_daily` per symbol (+ `_ex_mm`). `source_volume` per UTC day × source.
- **Volume alert**: a complete UTC day < 0.5 × median of the same weekday over the previous 4 weeks, NYSE weekday holidays exempt (weekends run ~340 vs ~1,250 rows/day — a plain 28-day median flagged every weekend). On the full history it flags exactly 08-11 → 08-30, the known Yahoo gap.
- **Schedule**: one run per day, every day, 22:00 UTC (after the close all year); GitHub Actions on CPU torch (Linux-only `[tool.uv.sources]` → pytorch-cpu index). Dashboard: Streamlit Community Cloud, `app/requirements.txt` without torch.
- **8.3 backfill executed 2026-12-02**: 131,338 rows (silver pool 69,161 + gold pool 22,347 + fetched 10-26 → 12-01 39,830), 50,388 on-topic, 44,739 unique headlines scored at 8.2 ms each (M5 CPU), 108 trading days 07-01 → 12-02 (07-01 and 12-02 partial). On-topic `in_silver_train` share: Jul–Sep 0.88–0.90, Oct–Dec 0.002–0.007 (recurring templates) → a clean in-sample break at 10-01; Phase 9 must report an Oct-onward robustness check. All 300 gold headlines matched (488 rows). Volume grows: 987 (Jul) → 1,035 (Nov) → 1,261 (Dec) rows/day; Aug 456 with Yahoo at 57% (gap). market_move 6–10% of on-topic per month. On-topic positive share drifts 35% (Jul) → 26% (Nov) — not interpreted yet.
- **8.4 first Actions run (manual, 2026-12-02 15:31 UTC) succeeded**: refetched 11-29 → 12-02, 3,342 rows, 445 new (all published 12-02 — no late arrivals for the earlier days), 177 headlines scored, bot commit pushed. **Runner latency 58.6 ms/headline** (ubuntu-latest CPU, batch 32, incl. the first batch) vs 8.2 on the M5 → ~7× slower, still < 1 min for a full day (~450 unique on-topic headlines). No `(url, symbol)` duplicates in the store → Finnhub ids are stable across fetches.
- **8.5 dashboard** (decided with the user 2026-12-02): default measure `sentiment_ex_mm` (sidebar switch). Main chart = two stacked panels on a shared trading-day x-axis (no dual y-axis): bars = **deviation from the previous-30-trading-day mean** (raw daily mean is > 0 on 94% of days because of the over-call; deviation > 0 on 43%), raw value + z in the hover; ETF close below; Jul–Sep shaded as in-sample. Ticker heatmap last 20 days (blue–gray–red, 0 = gray). Drill-down top/bottom headlines with links, **`in_gold` rows hidden while `HIDE_GOLD = True`** (flip after the error coding + relabel). Data-health panel: per-source volume, last run, truncation / low-volume warnings. Pos/neg share KPI is always over all on-topic headlines (labeled as such). Daily headline counts are not shown (KPI tile, main-chart hover and drill-down caption removed at the user's request 2026-12-03); per-cell counts stay in the heatmap hover and raw volume in the data-health panel. The frozen `is_market_move()` rule misses e.g. "Why Is NVIDIA Stock Falling Wednesday?" — noted, not changed.

## 7. Known pitfalls

- **FinBERT (`ProsusAI/finbert`) has two independent problems**:
  1. Its label order is `{0: positive, 1: negative, 2: neutral}` — the reverse of this project's. Because it is already a 3-class model, `ignore_mismatched_sizes=True` **does nothing**: the trained head loads as-is and then gets relabeled under our ordering, a **silent, systematic mismatch with no warning**. `build_model()` in `train_encoder.py` detects this and resets the head explicitly.
  2. It was **fine-tuned on PhraseBank** (the authors' own split), so our test set is likely contaminated and its score is inflated. Resetting the head does not fix contamination in the body. **Confirmed** by `zero_shot.py`: zero-shot FinBERT scores 0.881 on test=50agree, the same as fine-tuned FinBERT (§6). ModernBERT and DeBERTa-v3 have not seen PhraseBank and serve as clean controls.
- **Fine-tuning instability on small data (majority-class plateau).** With 1,569 rows × 4 epochs = 200 steps, DeBERTa-v3 often spends epoch 1 predicting all-neutral (val macro-F1 exactly 0.248 = the all-neutral score). In 2/3 allagree seeds it escaped by epoch 3; in 2/3 50agree-n1569 seeds it did not (s3 never predicted negative; test=50agree 0.497 / 0.586). No NaN, loss decreasing — an optimization problem, not a bug (cf. Mosbach et al. 2021, *On the Stability of Fine-tuning BERT*). Tell-tale: val macro-F1 ≈ 0.25 at epoch 1 or `n_pred_classes < 3`. Expect the same in Phase 7 distillation (small data); remedy is more steps, applied to every model in a comparison, never by re-rolling seeds for the failed runs only.
- Stopword trap: never pass `stop_words="english"`. The list contains `not / no / up / down / above / below`; drop them and `profit down` becomes `profit`, inverting the label.
- Renamed transformers arguments: `evaluation_strategy` → `eval_strategy`, `tokenizer=` → `processing_class=`.
- In `train_encoder.py`, `use_bf16` / `use_fp16` are both gated on `torch.cuda.is_available()` → both False on Mac, so training runs in full fp32. Works, just slow.
- DeBERTa-v3's tokenizer needs `sentencepiece` (installed).
- **transformers v5 loads weights in the checkpoint's stored dtype** (`dtype="auto"` is the default). `microsoft/deberta-v3-base` is stored in **fp16**, so it loaded as a pure-fp16 model and AdamW updated fp16 weights with no master copy or loss scaling: first logged loss 1217, then NaN, val loss NaN every epoch, every prediction = class 0 (argmax of NaN), macro-F1 0.07. ModernBERT and FinBERT are stored in fp32 and were unaffected. Fixed by `dtype=torch.float32` in `build_model()`. Caught via the all-one-column confusion matrix from `summarize()` and the NaN val curve from `save_state()`. **Before `run_grid.py` re-runs anything, delete broken `outputs/preds/<run>.parquet` files** — it skips any run whose preds already exist.
- **Claude API changes vs the tutorial** (all fixed in `llm_classify.py`): (1) `temperature` returns a 400 with SDK 2.x (new API version) — sampling can't be controlled, so measure it with `--flip_test`; (2) current models think by default, so `content[0]` may be a thinking block — find the `text` block, check `stop_reason`, and keep `max_tokens` well above the answer length; (3) use structured outputs (`output_config.format` JSON schema with an `enum` label) rather than regex-parsing JSON; (4) never fall back to a default class on failure — neutral is the majority class, so failures would hide as plausible errors; failures are `pred=-1` and score as wrong; (5) the cache key must include the prompt (`PROMPT_VERSION` hash), or editing the prompt silently returns stale answers; (6) `claude-haiku-4-5` from the tutorial is the previous generation and 10× the price of `claude-haiku-5-5`.
- **Server-side `fallbacks` deliberately left off** for Opus 5.5 benchmark runs: a refused request would be answered by a different model but scored under Opus's name. Refusals show up as parse failures instead (0 so far). Reconsider for the Phase 8 production pipeline.
- **Finnhub `company-news` silently truncates to the ~250 most recent items per request**: AAPL 2026-10-01→10-25 returned only 246 items, all from 10-19 onward. `news.py` therefore requests one day at a time (~35–40 AAPL headlines/day) and warns if a day hits the cap. The plan's original one-request-per-symbol `fetch_watchlist` would have sampled the gold set from the last week only. A full watchlist × 25 days = 750 requests ≈ 14 min at the free tier's 60/min. The token goes in the `X-Finnhub-Token` header, not the query string, so it never appears in `HTTPError` messages / CI logs.
- Company-news results include many headlines barely about the symbol (ETF roundups, "Dow futures fall…", personal-finance pieces) — handled by stratification (§6). `mentions_symbol()`: 1–2-letter tickers (V, MA, KO, BA, HD, PG) only count as "(V)" / "$V" / ":V"; names never match when followed by a hyphen ("Meta-analysis"), which also misses "Apple-backed"; "Chase" and "Musk" deliberately excluded. NVDA runs ~200 headlines/day, close to the per-request cap — watch for `[warn]` lines in fetch output.
- **NVDA hits Finnhub's per-request cap most weekdays from November** (14 of the Nov 09 → Dec 01 weekdays, vs 2 days in Jul–Sep): the lost items are the first ~2–3 UTC hours of the day (= previous evening's post-close news, ~5–10% of NVDA's day). Not recoverable — `from`/`to` are dates. Listed per run in `runs.csv` `truncated`; the user decided not to keep a separate table.
- Remote is `git@github.com:FrankJia2007/finsent.git` (the username's capitalization changed; the old lowercase URL still works but warns on every push).

## 8. To-do

**Phase 3** (done)

1. ~~Fix relative paths~~ done and verified
2. ~~Raise the `transformers` floor to `>=5.0`~~ done
3. ~~Run ModernBERT once locally~~ done: completes in ~5 min on MPS, passes acceptance (§6). `train_encoder.py` now also prints `summarize()` on both test sets and calls `trainer.save_state()`, so `outputs/runs/<run>/trainer_state.json` keeps the full per-epoch val curve (checkpoint rotation otherwise deletes it)
4. ~~Run the grid on Colab~~ done: `python -m finsent.run_grid --with_control`, 27 runs, results in §6. Preds in `outputs/preds/`, val curves in `outputs/logs/<run>.trainer_state.json`
5. ~~Add `--subsample N` and run the equal-size control~~ done (§6)
6. ~~FinBERT zero-shot~~ done: `python -m finsent.zero_shot` → `outputs/preds/finbert_zeroshot_s0.parquet` (§6)
7. ~~Acceptance~~ passed by all three encoders (§6): the best model should clearly beat TF-IDF's **0.750** on `test=50agree`. **If it comes in lower, it is a bug in the training code 99% of the time** — label mapping, learning rate, or padding — not a limitation of BERT
8. ~~Degenerate DeBERTa small-data runs~~ **decided: report as-is (option b)**. `deberta-v3-base_50agree-n1569_s2/s3` hit the majority-class plateau (§7); that cell rests on s1 alone and is flagged in §6. Rationale: the equal-size conclusion already holds with 3 seeds each for ModernBERT and FinBERT (significant), and DeBERTa s1 agrees in direction with the largest effect — a rerun would complete the table, not change the conclusion. ~~Revisit before Phase 7~~ closed 2026-12-01: silver training data is ~10× PhraseBank, so the small-data plateau does not apply to distillation

**Phase 4** (done): `llm_classify.py` fixed (§7) and extended with a runner and `--flip_test`; Haiku zero/few-shot, Haiku effort medium, Opus zero-shot, flip tests on both — results in §6.

**Next**
1. ~~Phase 5~~ done: `collection.py` (final table) and `error_analysis.py` (errors vs agreement, hard core, manual categories) — findings in §6
2. ~~**Phase 7**~~ done (7.1–7.7, §6), incl. HF Hub upload (2026-12-02): public repo `Frankjia2007/finsent-modernbert` = `models/ModernBERT-base_silver+pb_s1` minus `training_args.bin` (a pickle, not needed for inference), with a model card (`README.md`, kept in the local model dir too). Verified from a fresh cache: `predict --check --model Frankjia2007/finsent-modernbert` → identical to the local run; `transformers.pipeline` returns the label names. License **CC BY-NC-SA 3.0** (inherited conservatively from Financial PhraseBank; ModernBERT itself is Apache-2.0). The card quotes **seed-1** numbers (gold on-topic 0.634 [0.535, 0.718], PB 50agree 0.858, silver agreement 81.9%) next to the 3-seed mean 0.618 — seed 1 was fixed as the saved seed before any results, not picked on gold. Phase 10 may extend the card. In parallel (user): 93-headline error coding; ~12-08 intra-annotator relabel — gold results stay aggregate-only until both are done
3. **Phase 8** ← in progress (8.1–8.3 done, 8.4 workflow written, 8.5 app next), following `FinSent Phase 8-10 流水线与收尾.md`. Carry-overs already decided: score only `mentions_symbol()` on-topic rows; drop/flag `is_market_move()` for Phase 9; monitor per-source daily volume (Finnhub's August Yahoo gap, §6); re-measure latency on the Actions runner
4. ~~**Phase 6**~~ (done except the two user tasks above), following the companion note `FinSent Phase 6-7 领域漂移与蒸馏.md` (sections 6.1–6.4): ~~6.0 labeling guide~~ → ~~6.1 Finnhub key~~ → ~~6.2 `news.py`~~ (plan's code + per-day requests, header token, `.env` via `PROJECT_ROOT`) → ~~**6.3a** κ self-test~~ passed, κ = 0.906 (§6; 1 near-duplicate of a guide example excluded from the sample) → **6.3b** `gold fetch` + `gold sample` (stratified, §6) → ~~user labels `labeled.csv`~~ (200/200, `gold_id` 1–200) → commit and freeze → **6.4** `predict.py` scorer, every model on the gold set; report full / `conf=high` / with and without `market_move`; pick the Phase 7 teacher → one week later: relabel 50 for intra-annotator κ. **Gap the plan does not cover:** the Phase 3 grid did not use `--save_model` and `run_grid` deleted the checkpoints, so ModernBERT and DeBERTa (50agree) must be retrained on Colab with `--save_model` before 6.4; TF-IDF is refit (deterministic); LLMs and FinBERT zero-shot need no training. Phase 7 notes in the plan predate Phase 4 results: use zero-shot (few-shot did not help) and Haiku 5.5 prices (10× below Haiku 4.5).
5. Optional: a convention-explicit prompt for Haiku, tuned on **val** only, to see if its positive-undercall bias is fixable cheaply (not for the Phase 7 teacher — see §6)

## 9. Companion notes

Detailed tutorial and concept explanations live in an Obsidian vault, outside this repo:

- `NLP_for_Finance_学习笔记.md` — 2,341-line main note; Part A concepts, Part B the Phase 0–10 build steps and code
- `Finsent - 补充笔记.md` — deeper analysis and interpretation of the Phase 2 results

Path: `~/Library/Mobile Documents/iCloud~md~obsidian/Documents/Others/`

These notes are written in Chinese. This file is kept in English to match the repo's commits and README.
