# Gold error analysis — codebook and pre-registered reading

Written 2026-12-01, **before any coding**. Commit this file before filling `error_coding.csv`, so the
interpretation rules below cannot drift toward whatever the coding shows.

## Question

On the 134 on-topic gold headlines, every model family puts sentiment on headlines labeled neutral
(neutral recall 0.44–0.63; DeBERTa, trained on PhraseBank labels, predicts positive for 37% vs gold 20%).
Two explanations, not mutually exclusive:

- **H1 convention gap** — the annotator's neutral threshold is stricter than PhraseBank's on kinds of news
  PhraseBank rarely covers (number-free deals, products, strategy). The κ self-test hinted at this
  (missed "awarded a new mandate" → positive; PhraseBank train labels contracts/orders 91% positive).
- **H2 domain shift** — 2026 headlines are genuinely different (clickbait, opinion, US mega-caps, Yahoo
  wording) and models misread them, even where the guide gives a clear neutral.

## What you code

`data/gold/error_coding.csv` — all **93** on-topic headlines you labeled neutral, reshuffled, **with no model
predictions** (blind; the models' calls are joined only by `score`). Coding everything, not just the
errors, gives each category its own error rate.

**Do not change any label.** `labeled.csv` stays frozen. You are describing the headlines, not re-judging them.

| Column | Values | Meaning |
|---|---|---|
| `category` | one code below | What kind of news the headline is. Pick the **main** one. |
| `guide_clear` | `y` / `n` | `y` = `labeling_guide.md` clearly gives neutral (you could cite a rule). `n` = the guide doesn't settle it; neutral was your judgment on a boundary. Answer from the guide, not from whether you still agree with your label. |
| `note` | free text | Optional. Especially for `other`, or if a new category would be better. |

### Categories

| Code | Covers | PhraseBank practice (where known) |
|---|---|---|
| `deal` | contract, order, partnership, mandate, acquisition, investment, licensing | contracts/orders 91% positive (train, Phase 5) |
| `product` | product / feature / AI launch, expansion, new market, capacity | — |
| `strategy` | strategy, restructuring, plans, targets, management outlook without a base-period comparison | favorable language without numbers → often positive (Phase 5 hard core (a)) |
| `results` | earnings, sales, guidance, financial figures, earnings-date notices | change vs base period decides (guide rule 3) |
| `analyst` | rating, price target, up/downgrade, fund buying/selling a stake | — (rare in PhraseBank) |
| `opinion` | question, "should you buy", listicle, comparison, prediction, explainer | — (absent from PhraseBank) |
| `legal` | lawsuit, regulator, investigation, tariff/government action | — |
| `people` | executives, hiring, CEO remarks, celebrity/personal | layoffs 78% negative (train) |
| `market` | price move, market recap, valuation statistic, index/ETF context | guide rule 7 |
| `other` | none of the above — say what in `note` | |

If a recurring kind of headline doesn't fit, use a new lowercase code (e.g. `dividend`); `score` keeps it and
lists it. Add it to this table afterwards.

## Output (`python -m finsent.gold_errors score`)

For each category, `guide_clear` value and annotator `conf`: n, how many headlines got sentiment from
≥ 3 of the 5 clean models (DeBERTa, ModernBERT, FinBERT-ft, Haiku, Opus; multi-seed = majority vote) with a
Wilson 95% CI, per-model rates, and the direction (pos/neg).

## Pre-registered reading

1. **`guide_clear = n` vs `y`** is the main contrast.
   - Model-sentiment rate much higher on `n` rows, and `n` rows are a large share of the errors → mostly
     **H1**: the drop is partly a threshold question the guide left open. Report it as "domain shift +
     convention gap", and fix the guide (a v3 rule) **for future labeling only** — never relabel the frozen set.
   - Rate similar on `y` and `n` → mostly **H2**: models over-call even where the guide is clear. That part
     of the drop is real model failure on 2026 headlines.
2. **Categories**: high rates concentrated in `deal` / `product` / `strategy` (where PhraseBank leans
   positive) support H1; high rates in `opinion` / `market` / `people` (no PhraseBank analogue, guide-clear
   neutral) support H2.
3. With 93 headlines and ~10 categories, cells are small (CI ±15–25 pp). Read only categories with n ≥ 8;
   merge the rest into `other` in the write-up. Differences inside overlapping CIs are "no evidence either way".
4. This analysis does not change the gold scores, the teacher choice, or any label. It changes how the
   drop is described and, if H1, the guide for Phase 7+ labeling.

## Afterwards

- ~2026-12-08: intra-annotator κ — relabel ~50 gold headlines blind (separate template, not this one).
- Optional: a second annotator on ~100 headlines is the only direct test of H1.
