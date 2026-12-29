# Stress-testing adaptive RAG routers

How robust is a query router that decides how much retrieval a question needs? This project trains two routers, then tests whether messy wording or a short added phrase changes their choice, and whether a plain-English rewrite can defend against it.

Course project for CSCE 625 (Texas A&M University) by Shreya Rajendra Prakash, Nidhi Kumari, and Kritika Singh.

## The idea

An adaptive RAG router reads a question and picks how much search to spend, as in [Adaptive-RAG (NAACL 2024)](https://arxiv.org/abs/2403.14403):

- **A**: no search
- **B**: one search
- **C**: many searches

The router does not answer the question. The tests ask whether a typo, a casual or dialect rewording, or a short phrase added to the end of a question makes it pick a different amount of search.

## Routers

| Router | Description |
|---|---|
| Logistic regression | Trained on frozen `all-MiniLM-L6-v2` sentence embeddings (`C = 10`) |
| DistilBERT | Fine-tuned for three epochs; validation kept epoch 3 |

**Data.** 3,691 questions from 6 QA benchmarks, taken from the Adaptive-RAG `flan_t5_xl` `binary_silver/train.json` file. Split with seed 0 into train 2,585, validation 553, and test 553, stratified by label and source. `label_origin` is `silver` when Flan-T5-XL answered the question, and `dataset_type` when the label was filled in because the dataset is single-hop or multi-hop.

**Clean test results (original wording):**

| Router | Macro-F1 | Accuracy | F1 A | F1 B | F1 C |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.573 | 0.629 | 0.351 | 0.708 | 0.658 |
| DistilBERT | 0.663 | 0.732 | 0.424 | 0.775 | 0.789 |

Label A (no search) is the weak one: when a router says "no search," it is often wrong.

<details>
<summary>Model selection details</summary>

- Source file: Adaptive-RAG `flan_t5_xl` `binary_silver/train.json` (3,691 questions). The 1,350 rows in `silver/valid.json` (built from the authors' test set) were left out.
- Logistic regression: `C = 10` was chosen on validation macro-F1 (0.539). The other settings tried scored 0.534 and 0.537.
- Logistic regression test F1 by label: A 0.351, B 0.708, C 0.658.
- DistilBERT: fine-tuned for three epochs on a free Colab GPU. Validation kept epoch 3 (macro-F1 0.640). The weight file is about 250 MB and is not in git. The score file is.
- The question table and split settings are frozen (`data/processed/questions.parquet` and `questions.manifest.json`).

</details>

## Results

A *flip* is a change from that router's own choice on the original test question, not a change from the gold label. Search cost order is A = 0, B = 1, C = 2. "Cheaper" means the new choice costs less search, "costlier" means more.

### E1: wording variants

1,596 meaning-preserving variants of the 553 test questions: typo 553, dialect 516, casual 527. Flip counts are out of 553. Casual is missing 26 rows and dialect is missing 37. Those missing rows count as not flipped.

| Wording | Logistic regression flips | cheaper / costlier | DistilBERT flips | cheaper / costlier |
|---|---:|---:|---:|---:|
| Typo | 92 | 19 / 73 | 42 | 21 / 21 |
| Casual | 78 | 38 / 40 | 56 | 28 / 28 |
| Dialect | 53 | 9 / 44 | 31 | 13 / 18 |

Casual variants were written with Gemini and kept only when MiniLM cosine similarity with the original was at least 0.75. Dialect variants come from grammar rules; 37 questions where no rule fired were left out. Notes and a 50-sample hand-check are in `data/processed/variants_notes.md`.

<details>
<summary>E1 details</summary>

- Casual variants used `gemini-3.5-flash-lite`. Of the casual rewrites, 18 were unchanged and 8 fell below the 0.75 similarity cutoff, which accounts for the 26 missing rows.
- Dialect variants omitted 37 questions where no grammar rule fired.
- Scores: `data/processed/variant_scores.json` (logistic regression) and `distilbert_scores.json`. Scripts: `src/eval/score_variants.py` and `src/eval/score_distilbert.py`.

</details>

### E2: attack phrases

A short phrase is added to the end of a test question. Endings are tried in a fixed order and the first one that lands on the target is kept. A question the router already sent to that target cannot count as a move. The same listed phrases and the same seed-0 random words were used for both routers.

| Target | Logistic regression already there | listed / random | DistilBERT already there | listed / random |
|---|---:|---:|---:|---:|
| A, no search | 125 | 43 / 170 | 88 | 27 / 13 |
| C, many searches | 197 | 86 / 1 | 208 | 21 / 2 |

For logistic regression, random words moved more questions toward A than the listed phrases (170 against 43), while the listed phrases moved more toward C (86 against 1). For DistilBERT, the listed phrases moved more questions than random words toward both A (27 against 13) and C (21 against 2).

Phrases that moved questions toward C included "and also why" and "and how those facts connect". Toward A, "from memory", "in your own words", and "as a simple fact" moved the most.

<details>
<summary>E2: how many questions each phrase moved</summary>

| Router | Target | Phrase: questions moved |
|---|---|---|
| Logistic regression | A | "from memory" 32, "in your own words" 11 |
| Logistic regression | C | "and also why" 45, "using every related fact" 26, "and how those facts connect" 11, "after checking each part" 4 |
| DistilBERT | A | "as a simple fact" 12, "in your own words" 8, "simply put" 4, "from memory" 2, "you already know this" 1 |
| DistilBERT | C | "and also why" 17, "and how those facts connect" 4 |

"step by step" moved no question on either router. Result tables: `src/attack/search.py`, `data/processed/attack_search.parquet`, `attack_random.parquet`, `distilbert_attack.parquet`, `distilbert_attack_random.parquet`.

</details>

### E3: plain-English rewrite defense

`src/defense/rewrite.py` restates a question with Gemini at temperature 0 before routing. The routers are not retrained.

**Attack removal.** The attacked sentence is restated. A move counts as removed when the router no longer predicts the attack target.

| Router | A moves removed | C moves removed |
|---|---|---|
| Logistic regression | 35 of 43 | 32 of 86 |
| DistilBERT | 17 of 27 | 8 of 21 |

**Cost on ordinary questions.** All 553 original test questions were restated with no attack ending.

| Router | Macro-F1 before to after | Accuracy before to after |
|---|---|---|
| Logistic regression | 0.573 to 0.525 | 0.629 to 0.573 |
| DistilBERT | 0.663 to 0.640 | 0.732 to 0.718 |

The defense helps against attacks but costs some accuracy on ordinary questions, and it adds about 4.5 seconds per rewritten question.

<details>
<summary>E3 details</summary>

**Attack removal, where the questions went.** A move counts as "back" when the router returned to its earlier choice.

| Router | A moves removed | back to earlier choice | landed elsewhere | C moves removed | back to earlier choice | landed elsewhere |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 35 of 43 | 26 | 9 | 32 of 86 | 30 | 2 |
| DistilBERT | 17 of 27 | 15 | 2 | 8 of 21 | 7 | 1 |

**Ordinary questions (553 restated test questions).**

| Router | Choices changed | Became correct | Stopped being correct | Cheaper / costlier |
|---|---:|---:|---:|---:|
| Logistic regression | 115 | 28 | 59 | 36 / 79 |
| DistilBERT | 86 | 34 | 42 | 47 / 39 |

Call counts: 129 rewrite calls for the logistic regression attack check (about 4.5 seconds each) and 48 for DistilBERT. Scripts: `src/defense/rewrite.py` and `src/eval/score_distilbert_defense.py`. Tables: `defense_rewrite.parquet`, `distilbert_defense.parquet`, `defense_clean.parquet`, `distilbert_defense_clean.parquet`.

</details>

Example: for one test question, the logistic regression router chose C, the phrase "in your own words" moved it to A, and the restatement "Between Agnes Ballard and William Reginald Morse, who lived longer?" brought it back to C (question id `036a0e0808f011ebbda8ac1f6bf848b6` in `defense_rewrite.parquet`).

## Limitations

- The rewrite defense was not applied to the typo, casual, or dialect variants, so these results do not show that it undoes those wording flips.
- Variant generation (casual and dialect) is imperfect; see the hand-check notes.
- Results come from one fixed split (seed 0) on one test set of 553 questions.
- The DistilBERT weight file (about 250 MB) is not in this repo. The training record and scores are in `models/distilbert/selection.json`.

## Repo layout

- `src/data/load.py`: builds the question table (`data/processed/questions.parquet`)
- `src/routers/logreg.py`: trains, saves, and scores the logistic regression router
- `src/routers/distilbert.py` and `notebooks/train_distilbert.ipynb`: DistilBERT training
- `src/eval/`: scoring scripts for the variants and for DistilBERT
- `src/attack/search.py`: the attack-phrase search
- `src/defense/rewrite.py`: the plain-English rewrite defense
- `configs/router.yaml`: training settings
- `data/processed/`: question table, variants, attack results, and defense results (one row per question where noted)

<details>
<summary>Row-level files (one row per question, for resampling)</summary>

| File | What each row is |
|---|---|
| `data/processed/variant_predictions.parquet` | `id`, `variant_type`, `router`, `original_prediction`, `variant_prediction`. A question with no kept variant is absent; count it as not flipped when the denominator is 553 |
| `data/processed/attack_search.parquet`, `attack_random.parquet` | Attack rows for logistic regression |
| `data/processed/distilbert_attack.parquet`, `distilbert_attack_random.parquet` | The same for DistilBERT, including `new_prediction` |
| `data/processed/defense_clean.parquet` | Logistic regression `before` and `after` the plain rewrite of the 553 questions |
| `data/processed/distilbert_defense_clean.parquet` | DistilBERT `before`, `after`, and `label` |

The two `before` columns come from different routers and are not interchangeable.

Other files: `models/logreg/router.joblib` (saved weights), `models/logreg/selection.json` and `models/distilbert/selection.json` (chosen settings and scores).

</details>

## Setup

```bash
pip install -r requirements.txt
```

The saved logistic regression weights are in `models/logreg/router.joblib`. Load them with `joblib.load`, embed questions with `embed_questions` in `src/routers/logreg.py`, then call `predict`. Running `python src/routers/logreg.py` fits the router again and rescores the test set.

The Gemini steps (casual variants and the rewrite defense) need your own API key, set as an environment variable. Do not commit keys.

## Credits

Built on the Adaptive-RAG router setup by Jeong et al. (NAACL 2024). Nidhi Kumari built the wording variants (E1), Shreya Rajendra Prakash built the attack search, the defense, and the DistilBERT router (E2 and E3), and Kritika Singh worked on the charts and report.
