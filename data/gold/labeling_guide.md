# FinSent Gold Set — Labeling Guide

**Version 2.1** · frozen before labeling starts. If a rule must change during labeling, bump the version,
log the change in Section 8, and record the version used on every labeled row (`note` column is not the
place — keep the version in this file's history and in the commit message).

## 1. What the gold set is for

The gold set answers one question: **do models built on Financial PhraseBank still work on 2026 U.S.
stock-news headlines?** It is a **measuring instrument, used only for evaluation** — never for training,
never for prompt tuning.

- **Why a human labels it.** An LLM is one of the models under test. Using its output as the answer key
  would give it a near-perfect score and turn the question into "which model looks most like that LLM".
  Hand labeling is the only way to build a ruler that is independent of every model being measured.
- **Gold vs. silver.** Gold (~300 headlines, this file, Phase 6) measures. Silver (10–20k headlines
  labeled by the LLM teacher, Phase 7) trains. They must **never overlap**: the gold headlines are
  removed from the silver pool before it is labeled.
- **Gold also picks the Phase 7 teacher**: every model — TF-IDF, the three encoders, the LLMs — is scored
  on the same gold set, and the one that wins on real headlines earns the teacher role.

## 2. The standard is a published rule, not a feeling

The labeling standard is **not** "I think this is good news", and it is **not** "imitate PhraseBank's
style". It is the published annotation instruction of Malo et al. (2014), quoted verbatim from
`data/raw/FinancialPhraseBank-v1.0/README.txt`:

> The objective of the phrase level annotation task was to classify each example sentence into a
> positive, negative or neutral category by **considering only the information explicitly available in
> the given sentence**. Since the study is focused only on financial and economic domains, the annotators
> were asked to consider the sentences **from the view point of an investor only**; i.e. whether the news
> may have positive, negative or neutral **influence on the stock price**. As a result, sentences which
> have a sentiment that is **not relevant from an economic or financial perspective are considered
> neutral**.

Malo, P., Sinha, A., Takala, P., Korhonen, P. & Wallenius, J. (2014). "Good debt or bad debt: Detecting
semantic orientations in economic texts." *Journal of the Association for Information Science and
Technology*.

Three operational rules follow:

| | Rule | In practice |
|---|---|---|
| **R1** | Use only information **explicitly** given in the headline | Do not open the article, look up the company, or use what you know about the later price move |
| **R2** | Judge from an **investor's** view the influence on the **stock price** | Not "does it sound upbeat". "Net loss narrowed to EUR 2m from EUR 5m" uses negative words and is good for the stock → **positive** |
| **R3** | Sentiment with **no** economic or financial relevance → **neutral** | The easiest to miss. Awards, an upbeat CEO remark, a CSR campaign — with no price-relevant content → **neutral** |

You are **executing a rule someone else wrote**, not inventing a standard. That is what makes the gold
set credible, and Section 5 turns it into a number.

## 3. Calibration: where the boundary is

Rules are abstract; real examples fix the boundary. In PhraseBank's AllAgree subset (2,264 sentences on
which every annotator agreed), the sentences containing "%" split **positive 95 / neutral 60 / negative
58** — so "has a number" does not decide the label.

Neutral despite numbers (state descriptions):
- "Cohen & Steers, Inc.: 5 534 530 shares representing 4.985 % of the share capital"
- "About 36 % came from Aspo Chemicals, 39 % from Aspo Shipping, 25 % from Aspo Systems"
- "60 % of the group's products are made in Poland and the Baltic countries"

Directional (change against a base period):
- "net profit rose 11.4 % on the year to 82.2 million euros" → positive
- "occupancy rate rose to 91.2 % from 88.8 % in 2006" → positive
- "net sales decreased by 9.4 % in 2008 from EUR 1,047 mn" → negative

> **The boundary is "is there a change in a direction, relative to a base period" — not "is there a
> number".** Ownership stakes, market shares, business mix, capacity breakdowns = state descriptions →
> neutral. rose / fell / up from / decreased to + a base period = change → directional.

This is the positive ↔ neutral axis where most model errors fall (Phase 2 finding 2; Phase 5 error
analysis). Models struggle there because the task is hardest there.

## 4. Labeling rules (v2)

**Main question:** using only what the headline explicitly says, from the view of an investor holding
**the headline's `symbol`**, is this news good, bad, or of no clear influence for that stock's price?

*The headline may not mention the symbol at all* — Finnhub tags market wraps, sector roundups and news
about other companies to a symbol. Label them from that symbol's view like any other headline: if no effect
on the symbol is stated, rule 6 gives **neutral**.

1. **Headline only.** Do not open the article, look up the company, or use later price moves. *(R1)*
2. **Price influence, not tone.** *(R2)*
3. **Direction comes from a change against a base period, not from the presence of a number.** Stakes,
   market shares, business mix, capacity breakdowns = state descriptions → neutral. *(Section 3)*
4. **Sentiment unrelated to economics or finance → neutral.** *(R3)*
5. **Analyst ratings**: upgrade → positive, downgrade → negative.
6. **Macro / rates / the broad market**: if the headline does not explicitly state an effect on the
   symbol → neutral. *(R1)*
7. **Pure price moves** ("Stock X rises 3%"): label by the stated direction, **and write `market_move`
   in the `note` column**.
8. **Unsure → neutral**, write the reason in `note`, and set `conf` to `low`.

**Why pure price moves are flagged (rule 7).** R2 asks how the news influences the stock price, but
"Stock X rises 3%" *is* the stock price — it is circular and carries no forward information. Strictly it
falls outside PhraseBank's domain (company business news, not market quotes). **Every gold-set score is
reported twice: with and without `market_move` rows.** If the two numbers differ a lot, the conclusion is
sensitive to this boundary decision, and that is itself something to disclose.

## 5. Before labeling 2026 headlines: test yourself on PhraseBank

This turns "am I labeling correctly?" from a worry into a **reportable number** — the core evidence
against "a single annotator brought in personal bias".

1. Label **80 AllAgree sentences** from the PhraseBank test split, **blind** (labels hidden):
   `data/gold/calibration_blind.csv` (fill `my_label`); the answers are stored separately in
   `data/gold/calibration_truth.parquet` — do not open it until you finish.
2. Compute Cohen's κ between your labels and the official ones, and look at the per-class report to see
   where any disagreement concentrates.

| Your κ | Meaning | Next step |
|---|---|---|
| ≥ 0.8 | Aligned with the original standard | Go label the 2026 headlines |
| 0.6–0.8 | Mostly aligned, with a systematic bias | Find where it concentrates (almost certainly positive/neutral), update this guide, run another round |
| < 0.6 | Your reading differs from theirs | Do not label yet; reread R1–R3 and the misses |

Start with **AllAgree**: all annotators agreed on those sentences, so failing to align there is a
reading problem, not task ambiguity. Once aligned, optionally try a round of non-AllAgree sentences to
feel the real gray zone.

**This κ goes into the README and the interview answer**: "My κ against the official labels on held-out
PhraseBank is 0.8x, so the gold set uses the same label definition — the score drop in Phase 6 is domain
shift, not a change in the standard."

## 6. Discipline

- **Blind and frozen.** Never look at any model's prediction while labeling. When done, save, commit, and
  do not edit again. Changing a label after seeing model output biases the gold set toward that model.
- **Never use an LLM to review gold labels** and adopt its view where you disagree — that makes a model
  under test the referee and systematically inflates the LLM's Phase 6 score.
- **Report by confidence.** Every gold-set score is given for the full set and for the `conf=high`
  subset. If models are clearly better where you were confident, the remaining error is mostly task
  ambiguity — the same pattern Phase 5 found against PhraseBank's annotator agreement.
- **A second annotator, if at all possible**, labels 100 of the headlines for an inter-annotator κ — far
  more convincing than self-consistency. If not possible, state plainly that the gold set is
  single-annotator.
- **Self-consistency (intra-annotator κ).** About one week later, relabel 50 headlines without looking at
  the first pass and compute κ between the two passes. **This κ is the noise ceiling, not a footnote**:
  if your κ with yourself is 0.75, no model can reliably exceed that level on this gold set — beating it
  only means fitting your random variation. **Always report it next to gold-set scores.**

## 7. Files

| File | Content |
|---|---|
| `data/gold/calibration_blind.csv` | `id`, `sentence`, `my_label` — Section 5 self-test (`python -m finsent.calibration make`) |
| `data/gold/calibration_truth.parquet` | official labels for the self-test (open only after labeling; `python -m finsent.calibration score`) |

The self-test sample is 80 AllAgree **test** sentences (`random_state=11`), drawn after removing any sentence
quoted in this guide or in the v1 draft, or a near-duplicate of one (similarity ≥ 0.8) — their labels have
already been seen. One was removed: a near-duplicate of the Cohen & Steers example in Section 3.
| `data/gold/to_label.csv` | sampled headlines with empty `label`, `note`, `conf` |
| `data/gold/labeled.csv` | the finished gold set, frozen after commit |

`to_label.csv` / `labeled.csv` columns: `gold_id`, `headline`, `symbol`, `source`, `published_utc`, `label`
(`negative` / `neutral` / `positive`), `note` (reason for hard cases; `market_move` for rule 7), `conf`
(`high` / `low`, or `h` / `l` — fill on every row). Labels may be written `neg` / `neu` / `pos`. Workflow: copy `to_label.csv` to `labeled.csv` once and label
`labeled.csv`; `to_label.csv` stays as the untouched sample. `python -m finsent.gold check` validates the
file and shows progress only — the label distribution appears once every row is done.

**Sampling** (`python -m finsent.gold fetch` then `sample`):
- Pool: Finnhub company news for the 30-symbol watchlist, **2026-10-01 to 2026-10-25**, one request per
  symbol-day (`pool_2026-10.parquet`, frozen). The Phase 7 silver pool comes from July–September, so the two
  periods do not overlap.
- Dedupe: a headline tagged to several symbols is kept once, preferring a symbol the headline names.
- **Stratified, not filtered.** Finnhub tags many headlines to a symbol they never mention (market wraps,
  roundups, other companies — ~70% in a 6-symbol probe). A deterministic rule
  (`news.mentions_symbol`: ticker or company name in the headline) splits the pool into **on-topic**
  (200 sampled) and **off-topic** (100 sampled); within each stratum a symbol contributes at most
  2× its fair share, so high-volume symbols (NVDA) do not dominate. `random_state=42`.
- `sample_meta.parquet` keeps each row's stratum and sampling weight (pool count / sampled count in its
  stratum × symbol cell).
- **The gold set is `gold_id` 1–200** (reduced from 300 on 2026-12-01 for labeling effort, after 180 rows
  were labeled). The file was shuffled at sampling time, so the first 200 ids are a random subset of the
  frozen sample — truncating by id, not choosing by content and not resampling. Result: 134 on-topic /
  66 off-topic, all 30 symbols on-topic; weights are recomputed for the subset (`gold.gold_meta()`).
  Rows 201–300 stay unlabeled and unused.
- Reporting (Phase 6.4): **on-topic** is the primary score (domain shift, teacher choice); **off-topic**
  shows how models behave on headlines not about the symbol (Phase 8 design: filter, or give the model the
  symbol); the **weighted** score estimates performance on the pipeline's real input. Each also with and
  without `market_move` rows and for `conf=high`.

**The model never sees the symbol.** Every model scores the headline text alone, while the gold label is
from the symbol's view. On off-topic rows this mismatch is part of what is measured — which is why they
are a separate stratum and never mixed silently into the primary score.

## 8. Version log

- **v2.1, post-labeling notes** (2026-12-01, all 200 rows labeled, before any model was scored) —
  (1) Rule 7's `market_move` flag was applied by hand to only 1 row, so the flag used in reporting is
  **deterministic**: `news.is_market_move()` (price-move wording: shares/stock + rise/fall verbs, verb + %,
  52-week high/low — any security or the market) **∪** the manual note. 18 rule hits + 1 manual
  ("Walmart Stock Moves Higher", which the rule misses) = 19 rows (14 on-topic, 5 off-topic). The rule is
  coarse on purpose (it also catches moves with a stated cause and other companies' moves) and is frozen:
  never tuned on model results. (2) Rule 8 was not followed literally: of 32 `conf=low` rows, 20 keep a
  direction (10 positive, 10 negative) instead of neutral, and none has a `note`. Labels kept as written;
  the `conf=high` subset excludes all 32. (3) `published_utc` in `labeled.csv` was restored from
  `to_label.csv` after a spreadsheet app rewrote it as `10/7/26 17:04`; no other column touched.
- **v2.1, sample-size note** (2026-12-01, 180 rows labeled) — gold set reduced to `gold_id` 1–200 (Section 7).
  No rule changed; labels already written are untouched.

- **v2.1** (2026-11-30, before any 2026 headline was labeled) — Section 7: stratified sampling
  (on-topic 200 / off-topic 100, per-symbol cap, sampling weights) instead of a plain random 300, after a
  Finnhub probe showed ~70% of tagged headlines do not mention the symbol and one symbol (NVDA) produced
  63% of the volume; `gold_id` and the `labeled.csv` workflow. Section 4: note on headlines that do not
  mention the symbol (a clarification of rules 1 and 6, no rule changed). Self-test result (Section 5):
  κ = 0.906 [0.806, 0.978] on 80 sentences.
- **v2.0** (2026-11-22) — this file. Follows the plan in the companion note (Phase 6, sections 6.3.2–6.3.6).
  Replaces an earlier draft (`GUIDELINES.md`, v1.0) that added rules A1–A6 and worked examples beyond
  the plan; dropped in favor of the published rule plus κ calibration.
