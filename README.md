# Locality Sensitive Hashing–eBLEU
## Approximate Semantic n-gram Matching Pipeline

A machine-translation evaluation metric that gives BLEU credit for **synonyms and paraphrases**
("car" ≈ "automobile") by matching n-grams through word embeddings, and uses **locality sensitive
hashing (LSH)** so that it only compares n-grams that are likely to be similar instead of every pair.

## Project Information

| | |
|---|---|
| Group | 49 |
| Members | Disha Lakhanpal (1024150295), Diksha Julka (1024150294) |
| Language | Python 3 |
| Dev set / test set | WMT19 / WMT20 human Direct Assessment scores |

## Objective

BLEU counts only **exact** word matches between a machine translation (MT) and a human reference, so a
correct translation that uses different words gets a low score. This project:

1. builds a **soft BLEU** in which an MT n-gram also matches a reference n-gram whose embedding has
   cosine similarity ≥ δ;
2. speeds up the matching with **random-hyperplane LSH**, so only n-grams that fall into the same hash
   bucket are compared;
3. checks whether the new metric agrees with **human judgements** better than BLEU and chrF, and how much
   computation LSH saves.

Example: for MT *"the automobile stood outside the home"* against the reference *"the car was parked
outside the house"*, sentence BLEU is 15.2 while soft matching (δ = 0.5) gives 55.6. *car/automobile*
(cos 0.70) and *house/home* (cos 0.65) now count as matches, and *parked/stood* (cos −0.01) still does not.

## Dataset

Source: [`RicardoRei/wmt-da-human-evaluation`](https://huggingface.co/datasets/RicardoRei/wmt-da-human-evaluation)
on Hugging Face. Each row holds a source sentence, a machine translation, a human reference and a human
**Direct Assessment** score (a z-score; higher means a better translation).

| Setting | Value |
|---|---|
| Language pairs | de-en, en-cs, en-de, en-ru, en-zh, ru-en, zh-en |
| Samples per pair | 560 (random, seed 42) |
| Dev set | WMT19: 3,920 segments, used for all tuning |
| Test set | WMT20: 3,920 segments, scored **once** with frozen settings |

`src/data_loader.py` builds `data/processed/wmt19_dev.csv` and `data/processed/wmt20_test.csv`.

## Methodology

1. **Tokenize.** Moses-style 13a tokenization; Chinese is segmented with `jieba`.
2. **Embed words.** fastText `cc.<lang>.300` vectors for en, cs, de, ru and zh. Matching is always between
   MT and reference in the *same* language, so monolingual vectors are enough. Each word is weighted with
   SIF, `α = a / (a + P(w))` with `a = 1e-3`, so frequent words count less.
3. **Embed n-grams.** An n-gram vector is the normalized, SIF-weighted sum of its word vectors
   (n = 1…4).
4. **Soft matching.** Each MT n-gram is greedily paired one-to-one with its most similar unused reference
   n-gram if cosine ≥ δ. Matches replace BLEU's clipped counts; the brevity penalty and smoothing are
   the same as sacreBLEU's sentence BLEU. At **δ = 1 the metric equals BLEU exactly** (checked to 1e-13).
5. **LSH.** Every n-gram vector is hashed with L tables of k random hyperplanes (one bit per hyperplane).
   Only MT/reference n-grams that share a bucket in at least one table are compared, so dissimilar pairs
   are skipped. The chance that two vectors with angle θ are compared is `1 − (1 − (1 − θ/π)^k)^L`.
6. **Tune on WMT19 only.**
   - δ is chosen by best average Pearson correlation (swept 0.5–1.0), giving **δ = 0.6**.
   - (k, L) is the setting with the fewest similarity computations that stays within 0.005 of exact
     soft matching on both Pearson and Kendall, giving **k = 10, L = 32**.
7. **Evaluate on WMT20.** Pearson ρ and Kendall τ against human scores per language pair, averaged over
   the 7 pairs. 95% intervals come from a paired bootstrap (1,000 resamples), and LSH is repeated with 5
   hyperplane seeds.

## Implementation

```
data/
  processed/          wmt19_dev.csv, wmt20_test.csv
  embeddings/         fastText vectors per language (gitignored, downloaded locally)
src/
  data_loader.py      builds the dev/test CSVs from Hugging Face
  baselines.py        sentence BLEU and chrF (sacreBLEU)
  embeddings.py       tokenization, fastText download, SIF weights
  soft_bleu.py        soft n-gram BLEU: exact all-pairs and LSH versions
  evaluation.py       Pearson / Kendall per language pair + average
  sanity_checks.py    δ = 1 equals BLEU, both code paths agree, collision rate follows theory
  tune.py             δ sweep and (k, L) grid on WMT19
  evaluate_test.py    one final run on WMT20, bootstrap, seeds, timing
  scaling.py          cost vs reference length (concatenated documents)
  make_plots.py       figures in plots/
  make_results_pdf.py results PDFs in results/
plots/                fig1–fig6
results/              all CSV/JSON outputs and the results PDFs
report_notes/         progress notes and implementation decisions
```

### How to run (Windows PowerShell, from the project root)

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

.venv\Scripts\python src\data_loader.py               # dev and test CSVs
foreach ($l in "en","cs","de","ru","zh") { .venv\Scripts\python src\embeddings.py $l }   # ~255 MB each

.venv\Scripts\python src\baselines.py --split dev     # BLEU and chrF
.venv\Scripts\python src\baselines.py --split test
.venv\Scripts\python src\sanity_checks.py             # correctness checks
.venv\Scripts\python src\tune.py                      # picks δ, k, L on WMT19
.venv\Scripts\python src\evaluate_test.py             # final WMT20 evaluation
.venv\Scripts\python src\scaling.py                   # cost vs document length

$env:PYTHONPATH = "src"
.venv\Scripts\python src\make_plots.py
.venv\Scripts\python src\make_results_pdf.py
```

All randomness is seeded (data sampling 42, hyperplanes 42, bootstrap 0), so reruns give the same numbers.

## Results

### Correlation with human scores on WMT20 (test, average of 7 pairs)

| Metric | Pearson ρ | 95% interval | Kendall τ | Similarity computations |
|---|---|---|---|---|
| Sentence BLEU | 0.274 | 0.244 – 0.301 | 0.167 | — |
| chrF | **0.329** | 0.299 – 0.357 | **0.191** | — |
| Soft matching, no LSH (δ = 0.6) | 0.305 | 0.275 – 0.334 | 0.177 | 22,855,900 (100%) |
| **LSH-eBLEU** (δ = 0.6, k = 10, L = 32) | 0.305 | 0.275 – 0.334 | 0.177 | 4,234,378 (18.5%) |

- **LSH-eBLEU beats BLEU**, by +0.031 ρ (95% interval +0.011 to +0.051), and wins on 6 of 7 pairs. The
  exception is en-zh (0.139 vs 0.259).
- **LSH loses no accuracy.** The difference from exact soft matching is −0.0002 (interval −0.003 to
  +0.002). Five hyperplane seeds give ρ = 0.304 ± 0.001.
- **chrF is still better on average**, by 0.024 (interval −0.042 to −0.007). LSH-eBLEU is ahead of chrF
  on en-cs and en-ru.

![Per-pair Pearson correlation on WMT20](plots/fig4_test_per_pair.png)

### Efficiency

LSH needs only **18.5%** of the similarity computations. However, hashing costs k·L = 320 projections per
n-gram, and normal sentences are short (about 20–35 words), so in total it does 14× more dot products than
brute force on single sentences. The scaling experiment shows that **LSH does less total work once the
reference is longer than about 624 words**, and needs only 0.21× the work at 5,590 words.

![Dot products vs reference length](plots/fig6_scaling.png)

The other figures are in `plots/`: fig1 δ sweep, fig2 (k, L) trade-off, fig3 measured vs theoretical
collision rate, fig5 bootstrap intervals. Full results are in `results/LSH-eBLEU_results.pdf`, and a
2-page summary is in `results/LSH-eBLEU_results_summary.pdf`.

## References

1. K. Papineni, S. Roukos, T. Ward, W.-J. Zhu. *BLEU: a Method for Automatic Evaluation of Machine
   Translation.* ACL 2002.
2. M. Popović. *chrF: character n-gram F-score for automatic MT evaluation.* WMT 2015.
3. M. Post. *A Call for Clarity in Reporting BLEU Scores* (sacreBLEU). WMT 2018.
4. M. S. Charikar. *Similarity Estimation Techniques from Rounding Algorithms.* STOC 2002.
5. P. Indyk, R. Motwani. *Approximate Nearest Neighbors: Towards Removing the Curse of Dimensionality.*
   STOC 1998.
6. E. Grave, P. Bojanowski, P. Gupta, A. Joulin, T. Mikolov. *Learning Word Vectors for 157 Languages.*
   LREC 2018.
7. S. Arora, Y. Liang, T. Ma. *A Simple but Tough-to-Beat Baseline for Sentence Embeddings.* ICLR 2017.
8. Q. Ma, J. Wei, O. Bojar, Y. Graham. *Results of the WMT19 Metrics Shared Task.* WMT 2019.
9. N. Mathur, J. Wei, M. Freitag, Q. Ma, O. Bojar. *Results of the WMT20 Metrics Shared Task.* WMT 2020.
