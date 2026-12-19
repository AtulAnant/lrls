# Transfer: ranking MUSE substitutes on a new PC

Goal on the new PC:
1. Rank all the substitutes in one-to-many MUSE maps.
2. Try different score thresholds.

This file plus one code file is all you need to carry. Section 11 and the appendices record every result so far. Everything else downloads or rebuilds. Every rebuild step below was checked on the old PC on 2026-12-20: the downloads are byte-identical to the files used there, and the candidate files rebuild identically.

## 1. What to carry

| File | Size | Why it can't be rebuilt |
|---|---|---|
| `transfer.md` (this file) | small | The instructions |
| `continual_learning_lrls/translation_choice.py` | 28,081 bytes | Code written for this project. SHA-256 `628214e9bd9d591362ab45524e53e448e4b29399b9c3c0ae19b1304c1ca1af92` |

Optional: `continual_learning_lrls/part1/raw/kev/` (40 MB) holds Kev's probability for every candidate on every eval and train sentence, which is already a full ranking. Rebuilding it takes a separate 7 GB Kev setup and several hours of GPU time. Carry it only if you want Kev's rankings.

**Not written yet:** `translation_choice.py` saves only the top choice for each word, not a score for every candidate. Ranking and thresholds need a new step that saves all scores.

## 2. Folder layout

The script finds `data/` and `dicts/` relative to itself, so keep this layout. The top folder can be anywhere.

```
continual-learning-lrls/
  transfer.md
  continual_learning_lrls/
    translation_choice.py
    part1/            created by the script
  data/mtop/mtop/     step 4
  dicts/              step 5
  hf_cache/           created by the script, models download here
```

## 3. Software

- An NVIDIA GPU with a recent driver. It's needed for the `labse`, `mlm` and `learned` scorers; `first`, `random`, `noidentity`, `freq` and `oracle` run on CPU.
- Python 3.13 (the old PC used 3.13.5).

In PowerShell, from the top folder:

```
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install transformers==4.57.6 tokenizers==0.22.2 huggingface-hub==0.34.1 safetensors==0.5.3 sentencepiece==0.2.1 protobuf==7.36.1 numpy==2.5.1 spacy==3.8.16
.venv\Scripts\python -m pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

These are the versions used on the old PC. Set `PYTHONUTF8=1` before running anything (`$env:PYTHONUTF8 = "1"` in PowerShell).

## 4. MTOP data

```
Invoke-WebRequest https://dl.fbaipublicfiles.com/mtop/mtop.zip -OutFile mtop.zip
(Get-FileHash mtop.zip).Hash
Expand-Archive mtop.zip -DestinationPath data\mtop
```

The hash must be `0C086500AED2ED48D3DF383C91664B152E4A46E2ADEF6A635FA16D508EBAEC0B`. The zip contains a `mtop/` folder, so the files end up in `data\mtop\mtop\<lang>\{train,eval,test}.txt`. You can delete `mtop.zip` afterwards.

## 5. MUSE dictionaries

The public files are named `en-fr.txt`; the script expects `en_fr.tsv`. Content is unchanged.

```
New-Item -ItemType Directory -Force dicts
foreach ($l in "fr","es","de") { Invoke-WebRequest "https://dl.fbaipublicfiles.com/arrival/dictionaries/en-$l.txt" -OutFile "dicts\en_$l.tsv" }
Get-FileHash dicts\en_*.tsv
```

| File | Lines | SHA-256 |
|---|---|---|
| `en_fr.tsv` | 113,286 | `044952e1ab346efbc843a1204bcf5dd774e48c78254173ee36c16e36f0021d6d` |
| `en_es.tsv` | 112,580 | `aeea7d10f03e32e5cf2959eb0602055143176cffeed1949eb7c6e59dc0f34b1d` |
| `en_de.tsv` | 101,931 | `ff9942eafd0ce4bc78183386da34b7765ef6b85065e5c892e35767afd3599b54` |

## 6. Rebuild the candidate lists

```
cd continual_learning_lrls
..\.venv\Scripts\python translation_choice.py candidates
```

This takes about 35 seconds and writes `part1/cands/`. It should print exactly:

| Pair | Split | Ambiguous items | With a parallel sentence | With a gold word |
|---|---|---|---|---|
| en-fr | train | 52,945 | 38,618 | 26,596 |
| en-es | train | 59,269 | 41,183 | 26,227 |
| en-de | train | 64,703 | 54,642 | 34,870 |
| en-fr | eval | 7,596 | 5,149 | 3,628 |
| en-es | eval | 8,437 | 5,811 | 3,752 |
| en-de | eval | 9,186 | 7,240 | 4,673 |

An item is one English word in one sentence with at least two MUSE translations. The gold word is the candidate that appears in the human translation of the same sentence.

## 7. Check the setup

```
..\.venv\Scripts\python translation_choice.py score --selector first --split eval
..\.venv\Scripts\python translation_choice.py score --selector freq --split eval
..\.venv\Scripts\python translation_choice.py evaluate
```

`evaluate` writes `part1/e1_results_eval.md`. Accuracy should match the old PC:

| Selector | en-fr | en-es | en-de |
|---|---|---|---|
| first | 35.6 | 39.4 | 33.9 |
| freq | 72.2 | 78.7 | 77.9 |

## 8. Models

They download into `hf_cache/` the first time a scorer needs them.

| Scorer | Model | Download |
|---|---|---|
| `mlm`, `learned` | `xlm-roberta-base` | 1.1 GB |
| `labse` | `sentence-transformers/LaBSE` | 1.8 GB |
| `llm` | `Qwen/Qwen2.5-3B-Instruct` | 5.8 GB |

## 9. Reference results from the old PC

Accuracy on eval items that have a gold word: how often the chosen candidate is the one in the human translation, in %.

| Selector | en-fr | en-es | en-de | Mean |
|---|---|---|---|---|
| oracle (human choice) | 100.0 | 100.0 | 100.0 | 100.0 |
| learned | 76.9 | 81.4 | 79.2 | 79.2 |
| freq | 72.2 | 78.7 | 77.9 | 76.2 |
| llm (Qwen 2.5 3B) | 59.0 | not run | not run | n/a |
| kev (Kev-0.8B) | 54.9 | 62.5 | 54.2 | 57.2 |
| labse | 51.9 | 63.6 | 45.8 | 53.8 |
| mlm | 43.2 | 50.7 | 44.4 | 46.1 |
| noidentity | 32.0 | 46.3 | 35.6 | 38.0 |
| random | 38.4 | 41.1 | 30.7 | 36.7 |
| first (released code) | 35.6 | 39.4 | 33.9 | 36.3 |

- `first`: the first MUSE entry, as the released code does.
- `noidentity`: the first entry that isn't the English word itself.
- `freq`: the candidate that is most frequent in that language's MTOP training sentences.
- `learned`: a small scorer trained on the gold words of the training split.

`learned` and `freq` may look better than they are, because gold words tend to be frequent words. Kev scores come from a local Kev server, which this file doesn't cover.

## 10. What was left behind on purpose

The training script, the raw files of every training run, the Part 2 analysis code, the Kev setup, and every Python environment. None of them are needed for ranking or thresholds. The results are summarised below, but the raw run files exist only on the old PC, so don't delete it until you've decided whether you need them.

## 11. All results so far

Setup for every training result: MTOP intent classification, XLM-R base with frozen weights, MAD-X language adapters plus a shared replay adapter `ccl` and classification head, 10 epochs per language, 10,000 training sentences per language, replay every 10th batch. Everything is **seed 6, one run per setting**; the paper reports the mean of 3 seeds.

- **Average accuracy (AA):** accuracy on each language's test set after the last language is trained, averaged over the languages. The paper's main metric.
- **Forgetting:** for each earlier language, its accuracy at the end of its own phase minus its final accuracy, averaged. Lower is better.
- **Released labels:** the released code numbers the intents separately for each language. **Shared labels:** one numbering for all languages (`--global_labels`, added for Part 2).

### 11.1 Reproduction of the paper (Table 2, MTOP), released labels

3 of the 5 MTOP rows; the other 2 need Bengali and Korean MTOP data, which isn't public.

| Sequence | | No replay | Random | NOUN | VERB | ADJ | ADV | PROPN | INTJ |
|---|---|---|---|---|---|---|---|---|---|
| EN->FR->ES | Ours | 71.22 | 89.46 | 89.26 | 89.12 | 89.44 | 89.23 | 88.43 | 89.00 |
| | Paper | 84.57 | 89.55 | 89.62 | 89.52 | 89.69 | 89.40 | 89.55 | 89.65 |
| EN->ES->FR | Ours | 75.47 | 90.36 | 89.84 | 91.14 | 90.81 | 89.43 | 90.29 | 89.07 |
| | Paper | 75.33 | 89.87 | 90.05 | 90.06 | 90.03 | 90.07 | 90.03 | 90.01 |
| EN->DE->FR | Ours | 60.94 | 90.79 | 91.09 | 90.88 | 90.99 | 91.12 | 91.01 | 91.10 |
| | Paper | 86.70 | 90.52 | 90.40 | 90.59 | 90.60 | 90.59 | 90.60 | 90.63 |

- Every replay column is within 1.2 points of the paper.
- No replay differs by up to 26 points. Section 11.3 explains why: label numbering.
- With one seed, the order of the POS columns isn't reliable.

### 11.2 Part 1: choosing the right translation

**The problem.** Of the English MTOP words found in the MUSE dictionary, 67% (French), 72% (Spanish) and 80% (German) have several translations. The released code always takes the first entry. That entry matches the human translation only 36%, 37% and 32% of the time, and in 18-20% of cases it is the English word itself, so nothing gets switched.

**E1: match with the human translation.** Section 9 covers all words with a gold word. This table covers only words whose human translation differs from the English word (3,208 / 3,391 / 4,230 eval items):

| Selector | en-fr | en-es | en-de | Mean |
|---|---|---|---|---|
| learned | 75.2 | 81.1 | 78.9 | 78.4 |
| freq | 71.1 | 79.4 | 78.3 | 76.3 |
| llm (Qwen 2.5 3B) | 66.0 | not run | not run | n/a |
| kev (Kev-0.8B) | 61.3 | 67.0 | 59.8 | 62.7 |
| labse | 57.9 | 68.2 | 50.5 | 58.9 |
| mlm | 48.1 | 54.0 | 48.9 | 50.3 |
| noidentity | 35.3 | 49.1 | 39.2 | 41.2 |
| random | 36.6 | 39.8 | 30.2 | 35.6 |
| first | 33.0 | 37.5 | 33.6 | 34.7 |

When Kev was also offered "keep the English word", it chose that for 51-55% of words, so the final setup offers real translations only. Kev's errors are mostly grammatical forms, such as `vouloir` for `veux`.

**E2/E3: full replay pool.** Each arm minus first entry in the same setting, over 6 runs (3 sequences x random and ADJ switching), in points of AA:

| Setting | Translation | Mean | Range |
|---|---|---|---|
| Paper's replay pool | Oracle (human choice) | -0.05 | -0.87 to +0.32 |
| Released replay pool | Oracle | +0.03 | -0.12 to +0.22 |
| Paper's replay pool | Skip English-identical entries | -0.11 | -0.24 to +0.01 |
| Paper's minus released pool, first entry | n/a | +0.09 | -0.26 to +0.47 |
| Noise: identical setup, only shuffling order differs | n/a | -0.16 | -0.50 to +0.08 |

**E5: replay pool cut to 10%.** AA per run:

| Sequence | Switching | First entry | Oracle | Kev | learned |
|---|---|---|---|---|---|
| EN->DE->FR | random | 90.66 | 90.87 | 90.64 | 90.72 |
| EN->DE->FR | ADJ | 90.85 | 90.36 | 90.02 | 90.63 |
| EN->FR->ES | random | 88.80 | 88.60 | 88.67 | 88.60 |
| EN->FR->ES | ADJ | 88.40 | 87.89 | 88.39 | 88.34 |
| EN->ES->FR | random | 90.37 | 89.94 | 90.49 | 90.13 |
| EN->ES->FR | ADJ | 90.24 | 90.19 | 89.58 | 89.54 |
| **Mean AA** | | **89.89** | **89.64** | **89.63** | **89.66** |
| Minus first entry | | n/a | -0.25 | -0.25 | -0.23 |
| Mean forgetting | | 4.12 | 4.34 | 4.35 | 4.43 |

**Conclusion.** Better word choice doesn't improve accuracy or forgetting here, even with human translations (oracle). No arm came near the planned 1-point threshold, so the confirmation seeds (E6) weren't run. Cutting the replay pool from 100% to 10% cost first entry only 0.34 points (90.23 to 89.89). Not tested: TypeSafe's Jev (Kev is a separate model), other seeds, less training data, harder languages.

### 11.3 Part 2: where forgetting happens

**Shared labels remove most forgetting.** Final accuracy per language, AA and forgetting:

| Run | Labels | en | 2nd | 3rd | AA | Forgetting |
|---|---|---|---|---|---|---|
| EN->DE->FR, no replay | Released | 57.84 | 34.54 | 90.44 | 60.94 | 47.61 |
| | Shared | 92.20 | 93.55 | 92.59 | 92.78 | 0.93 |
| EN->DE->FR, random replay | Released | 91.27 | 90.96 | 90.12 | 90.79 | 2.59 |
| | Shared | 92.14 | 93.52 | 92.09 | 92.58 | 0.89 |
| EN->FR->ES, no replay | Released | 48.61 | 71.16 | 93.88 | 71.22 | 32.03 |
| | Shared | 93.09 | 91.62 | 94.51 | 93.08 | 0.14 |
| EN->FR->ES, random replay | Released | 90.55 | 83.22 | 94.61 | 89.46 | 4.30 |
| | Shared | 93.02 | 91.47 | 94.45 | 92.98 | 0.23 |
| EN->ES->FR, no replay | Released | 49.93 | 84.71 | 91.78 | 75.47 | 26.51 |
| | Shared | 93.00 | 93.02 | 92.81 | 92.94 | 1.10 |
| EN->ES->FR, random replay | Released | 90.55 | 89.30 | 91.25 | 90.36 | 3.90 |
| | Shared | 93.05 | 93.72 | 92.44 | 93.07 | 0.64 |

- Why: all 6 MTOP languages share 113 intents. English, German and Hindi get the same numbering; French, Spanish and Thai have fewer intents, so their numbering agrees with English on only 3 intents. The shared head is retrained on conflicting numbers.
- With shared labels, replay changes AA by -0.06 points on average, so it adds nothing here.

**The hypothesis (forgetting is in the first few layers) isn't supported.** Saved weights from before and after later languages were swapped part by part:

| Part of the model | Share of the loss recovered by restoring it (released labels, no replay) | AA cost of putting its final weights back (shared labels) |
|---|---|---|
| Classification head | 92% | n/a |
| All `ccl` layers | 63% | 0.86 points |
| `ccl` layers 0-3 | 7% | 0.09 points |
| `ccl` layers 4-7 | 18% | 0.39 points |
| `ccl` layers 8-11 | 48% | 0.28 points |

- The recovery shares overlap, so they don't add up to 100%.
- English test-set noise is about 0.4 points, so the shared-label costs are all small. They don't show layers 0-3 causing forgetting, and they can't rank the other two blocks.
- Checks: every reloaded model reproduced its logged accuracy to within 0.3 points (12 models, 24 language checks), and no English test sentence appears in the German, French or Spanish training data.

**Decision.** Stage B (training adapters only in some layers, 36 runs, ~15 h) is on hold, because too little forgetting is left to locate.

### 11.4 Caveats

- One seed everywhere. The shared-label result in particular should be repeated before it is presented.
- The released-label runs didn't fix Python's hash seed, so they aren't exactly paired with later runs. Later runs set `PYTHONHASHSEED=0`, which makes reruns identical on the same machine.
- The paper's own no-replay number for EN->FR->ES (84.57) matches neither our released (71.22) nor our shared-label (93.08) result, so what labels the paper's runs used is unknown.
- A different GPU may give slightly different numbers. Compare new runs only with runs from the same PC.

### 11.5 Open items

1. Add the ranking and threshold step to `translation_choice.py` (the task for the new PC).
2. Repeat the shared-label baselines on 2 more seeds: 12 runs, about 6 hours. This needs the training code, which isn't in the transfer.
3. Raise the label-numbering finding with the supervisor once those seeds are done.
4. Part 3 (multilingual code-switching) hasn't started.
5. Before using TypeSafe's Jev in a paper, check its terms for publication limits.

The appendices copy the full result tables from the old PC as they were saved.

## Appendix A. Part 1, every training run (copy of `continual_learning_lrls/part1/results.md`)

"vs released baseline" compares with the frozen released-label run of the same sequence and switching rule. "Pool size" 1 is the full replay pool, 0.1 is 10%.

| Sequence | CS rule | Replay pool | Pool size | Translation | Seed | Avg accuracy | vs released baseline | Forgetting | Words switched | Replay batches code-switched |
|---|---|---|---|---|---|---|---|---|---|---|
| en_de_fr | random | released | 1 | first (baseline) | 6 | 90.79 | | 2.59 | | 25% |
| en_de_fr | random | paper | 0.1 | kev | 6 | 90.64 | -0.15 | 2.89 | 27.9% | 100% |
| en_de_fr | random | paper | 0.1 | learned | 6 | 90.72 | -0.07 | 3.05 | 25.9% | 100% |
| en_de_fr | random | paper | 0.1 | first | 6 | 90.66 | -0.12 | 3.11 | 25.3% | 100% |
| en_de_fr | random | paper | 0.1 | oracle | 6 | 90.87 | +0.08 | 2.72 | 25.5% | 100% |
| en_de_fr | random | paper | 1 | noidentity | 6 | 90.93 | +0.14 | 2.53 | 28.1% | 100% |
| en_de_fr | random | paper | 1 | first | 6 | 90.92 | +0.13 | 2.82 | 25.5% | 100% |
| en_de_fr | random | paper | 1 | oracle | 6 | 91.00 | +0.21 | 2.42 | 25.6% | 100% |
| en_de_fr | random | released | 1 | first | 6 | 90.87 | +0.08 | 2.65 | 25.6% | 25% |
| en_de_fr | random | released | 1 | oracle | 6 | 90.92 | +0.14 | 2.63 | 25.9% | 25% |
| en_de_fr | ADJ | released | 1 | first (baseline) | 6 | 90.99 | | 2.56 | | 25% |
| en_de_fr | ADJ | paper | 0.1 | kev | 6 | 90.02 | -0.97 | 3.59 | 41.1% | 100% |
| en_de_fr | ADJ | paper | 0.1 | learned | 6 | 90.63 | -0.36 | 3.16 | 38.3% | 100% |
| en_de_fr | ADJ | paper | 0.1 | first | 6 | 90.85 | -0.14 | 2.76 | 37.4% | 100% |
| en_de_fr | ADJ | paper | 0.1 | oracle | 6 | 90.36 | -0.63 | 3.37 | 37.8% | 100% |
| en_de_fr | ADJ | paper | 1 | noidentity | 6 | 91.11 | +0.13 | 2.67 | 41.3% | 100% |
| en_de_fr | ADJ | paper | 1 | first | 6 | 91.13 | +0.14 | 2.38 | 37.6% | 100% |
| en_de_fr | ADJ | paper | 1 | oracle | 6 | 91.02 | +0.03 | 2.61 | 37.8% | 100% |
| en_de_fr | ADJ | released | 1 | first | 6 | 90.99 | +0.00 | 2.56 | 37.6% | 25% |
| en_de_fr | ADJ | released | 1 | oracle | 6 | 91.01 | +0.03 | 2.72 | 37.9% | 25% |
| en_fr_es | random | released | 1 | first (baseline) | 6 | 89.46 | | 4.30 | | 25% |
| en_fr_es | random | paper | 0.1 | kev | 6 | 88.67 | -0.79 | 5.74 | 27.4% | 100% |
| en_fr_es | random | paper | 0.1 | learned | 6 | 88.60 | -0.86 | 5.85 | 25.8% | 100% |
| en_fr_es | random | paper | 0.1 | first | 6 | 88.80 | -0.66 | 5.53 | 25.2% | 100% |
| en_fr_es | random | paper | 0.1 | oracle | 6 | 88.60 | -0.86 | 5.66 | 25.5% | 100% |
| en_fr_es | random | paper | 1 | noidentity | 6 | 88.67 | -0.79 | 5.51 | 27.3% | 100% |
| en_fr_es | random | paper | 1 | first | 6 | 88.86 | -0.60 | 5.11 | 25.3% | 100% |
| en_fr_es | random | paper | 1 | oracle | 6 | 89.18 | -0.28 | 4.68 | 25.4% | 100% |
| en_fr_es | random | released | 1 | first | 6 | 89.02 | -0.44 | 4.71 | 25.2% | 25% |
| en_fr_es | random | released | 1 | oracle | 6 | 88.92 | -0.54 | 4.97 | 25.1% | 25% |
| en_fr_es | ADJ | released | 1 | first (baseline) | 6 | 89.44 | | 4.60 | | 25% |
| en_fr_es | ADJ | paper | 0.1 | kev | 6 | 88.39 | -1.05 | 5.74 | 40.6% | 100% |
| en_fr_es | ADJ | paper | 0.1 | learned | 6 | 88.34 | -1.09 | 6.15 | 38.2% | 100% |
| en_fr_es | ADJ | paper | 0.1 | first | 6 | 88.40 | -1.04 | 5.99 | 37.3% | 100% |
| en_fr_es | ADJ | paper | 0.1 | oracle | 6 | 87.89 | -1.55 | 6.30 | 37.8% | 100% |
| en_fr_es | ADJ | paper | 1 | noidentity | 6 | 89.02 | -0.42 | 4.82 | 40.6% | 100% |
| en_fr_es | ADJ | paper | 1 | first | 6 | 89.06 | -0.38 | 4.87 | 37.6% | 100% |
| en_fr_es | ADJ | paper | 1 | oracle | 6 | 89.30 | -0.14 | 4.53 | 37.8% | 100% |
| en_fr_es | ADJ | released | 1 | first | 6 | 89.31 | -0.12 | 4.51 | 37.9% | 25% |
| en_fr_es | ADJ | released | 1 | oracle | 6 | 89.20 | -0.24 | 4.39 | 37.6% | 25% |
| en_es_fr | random | released | 1 | first (baseline) | 6 | 90.36 | | 3.90 | | 25% |
| en_es_fr | random | paper | 0.1 | kev | 6 | 90.49 | +0.13 | 3.41 | 28.5% | 100% |
| en_es_fr | random | paper | 0.1 | learned | 6 | 90.13 | -0.24 | 3.79 | 26.6% | 100% |
| en_es_fr | random | paper | 0.1 | first | 6 | 90.37 | +0.01 | 3.52 | 25.3% | 100% |
| en_es_fr | random | paper | 0.1 | oracle | 6 | 89.94 | -0.42 | 4.34 | 26.1% | 100% |
| en_es_fr | random | paper | 1 | noidentity | 6 | 90.42 | +0.06 | 3.60 | 28.7% | 100% |
| en_es_fr | random | paper | 1 | first | 6 | 90.66 | +0.29 | 3.35 | 25.6% | 100% |
| en_es_fr | random | paper | 1 | oracle | 6 | 90.69 | +0.33 | 3.41 | 26.2% | 100% |
| en_es_fr | random | released | 1 | first | 6 | 90.36 | +0.00 | 3.90 | 25.8% | 25% |
| en_es_fr | random | released | 1 | oracle | 6 | 90.58 | +0.22 | 3.22 | 26.5% | 25% |
| en_es_fr | ADJ | released | 1 | first (baseline) | 6 | 90.81 | | 3.10 | | 25% |
| en_es_fr | ADJ | paper | 0.1 | kev | 6 | 89.58 | -1.23 | 4.74 | 41.8% | 100% |
| en_es_fr | ADJ | paper | 0.1 | learned | 6 | 89.54 | -1.27 | 4.58 | 39.0% | 100% |
| en_es_fr | ADJ | paper | 0.1 | first | 6 | 90.24 | -0.57 | 3.84 | 37.0% | 100% |
| en_es_fr | ADJ | paper | 0.1 | oracle | 6 | 90.19 | -0.62 | 3.68 | 38.2% | 100% |
| en_es_fr | ADJ | paper | 1 | noidentity | 6 | 90.57 | -0.24 | 3.24 | 42.0% | 100% |
| en_es_fr | ADJ | paper | 1 | first | 6 | 90.78 | -0.03 | 2.96 | 37.4% | 100% |
| en_es_fr | ADJ | paper | 1 | oracle | 6 | 89.90 | -0.91 | 4.62 | 38.3% | 100% |
| en_es_fr | ADJ | released | 1 | first | 6 | 90.31 | -0.50 | 3.76 | 37.4% | 25% |
| en_es_fr | ADJ | released | 1 | oracle | 6 | 90.41 | -0.40 | 3.62 | 38.5% | 25% |

Each arm minus first entry in the same setting (same sequence, CS rule, pool, pool size, seed):

| Setting | Translation | Paired runs | Mean difference | Range |
|---|---|---|---|---|
| pool paper, replay 0.1 | kev | 6 | -0.25 | -0.83 to +0.12 |
| pool paper, replay 0.1 | learned | 6 | -0.23 | -0.70 to +0.05 |
| pool paper, replay 0.1 | oracle | 6 | -0.25 | -0.50 to +0.20 |
| pool paper, replay 1 | noidentity | 6 | -0.11 | -0.24 to +0.01 |
| pool paper, replay 1 | oracle | 6 | -0.05 | -0.87 to +0.32 |
| pool released, replay 1 | oracle | 6 | +0.03 | -0.12 to +0.22 |
| paper pool minus released pool, both first entry | first | 6 | +0.09 | -0.26 to +0.47 |
| noise floor: same config, only the subsample order differs (rerun minus frozen baseline) | first | 6 | -0.16 | -0.50 to +0.08 |

## Appendix B. Part 2, Stage A (copy of `continual_learning_lrls/part2/stage_a_results.md`)

Runs with `global` in the name use shared labels; the others use released labels. "After own phase" is accuracy right after that language was trained; "Final" is after the last language.

Recovery is (arm minus final) / (state after own phase minus final), in %. Lost is that denominator, in points.

| Run | Language | After own phase | Final | Lost | Head only | ccl all | ccl 0-3 | ccl 4-7 | ccl 8-11 | Same, old head: 0-3 | 4-7 | 8-11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en_de_fr_global_noreplay_s6 | en | 94.05 | 92.50 | 1.55 | -25% | 125% | 1% | 100% | 62% | -15% | 62% | 21% |
| en_de_fr_global_noreplay_s6 | de | 93.94 | 93.63 | 0.31 | - | - | - | - | - | - | - | - |
| en_de_fr_global_random_s6 | en | 94.05 | 92.43 | 1.62 | -42% | 114% | -14% | 87% | 62% | -42% | 63% | 20% |
| en_de_fr_global_random_s6 | de | 93.77 | 93.60 | 0.17 | - | - | - | - | - | - | - | - |
| en_de_fr_noreplay_s6 | en | 94.05 | 58.03 | 36.02 | 94% | 73% | 5% | 18% | 55% | 93% | 98% | 97% |
| en_de_fr_noreplay_s6 | de | 93.94 | 34.57 | 59.37 | 98% | 65% | 2% | 6% | 57% | 98% | 98% | 100% |
| en_de_fr_random_s6 | en | 94.05 | 91.56 | 2.49 | 58% | 40% | 14% | 17% | 36% | 70% | 79% | 67% |
| en_de_fr_random_s6 | de | 93.74 | 91.04 | 2.70 | 89% | 4% | 4% | -3% | 1% | 93% | 91% | 94% |
| en_es_fr_global_noreplay_s6 | en | 94.16 | 93.30 | 0.87 | - | - | - | - | - | - | - | - |
| en_es_fr_global_noreplay_s6 | es | 94.66 | 93.33 | 1.33 | 25% | 98% | 33% | 50% | 78% | 42% | 55% | 82% |
| en_es_fr_global_random_s6 | en | 94.16 | 93.34 | 0.82 | - | - | - | - | - | - | - | - |
| en_es_fr_global_random_s6 | es | 94.50 | 94.03 | 0.47 | - | - | - | - | - | - | - | - |
| en_es_fr_noreplay_s6 | en | 93.64 | 50.09 | 43.55 | 90% | 74% | 7% | 23% | 46% | 95% | 100% | 97% |
| en_es_fr_noreplay_s6 | es | 94.63 | 84.99 | 9.64 | 87% | 66% | 19% | 27% | 43% | 89% | 97% | 91% |
| en_es_fr_random_s6 | en | 94.16 | 90.83 | 3.33 | 56% | 4% | 6% | 36% | 1% | 61% | 74% | 75% |
| en_es_fr_random_s6 | es | 94.10 | 89.59 | 4.50 | 97% | 36% | 19% | 27% | 27% | 99% | 96% | 101% |
| en_fr_es_global_noreplay_s6 | en | 94.16 | 93.39 | 0.78 | - | - | - | - | - | - | - | - |
| en_fr_es_global_noreplay_s6 | fr | 91.32 | 91.83 | -0.50 | - | - | - | - | - | - | - | - |
| en_fr_es_global_random_s6 | en | 94.16 | 93.32 | 0.84 | - | - | - | - | - | - | - | - |
| en_fr_es_global_random_s6 | fr | 91.29 | 91.67 | -0.38 | - | - | - | - | - | - | - | - |
| en_fr_es_noreplay_s6 | en | 94.44 | 48.77 | 45.67 | 91% | 49% | 3% | 13% | 40% | 93% | 97% | 97% |
| en_fr_es_noreplay_s6 | fr | 89.88 | 71.31 | 18.57 | 93% | 50% | 5% | 23% | 46% | 94% | 99% | 97% |
| en_fr_es_random_s6 | en | 93.64 | 90.83 | 2.80 | 65% | 34% | -7% | 50% | 8% | 69% | 94% | 93% |
| en_fr_es_random_s6 | fr | 89.23 | 83.40 | 5.83 | 79% | -20% | -9% | -3% | 4% | 83% | 91% | 96% |

Damage: accuracy lost when one block of final ccl goes into the state after own phase, head kept old.

| Run | Language | Own phase, old head | Whole ccl damaged | ccl 0-3 | ccl 4-7 | ccl 8-11 |
|---|---|---|---|---|---|---|
| en_de_fr_global_noreplay_s6 | en | 94.05 | 1.94 | 0.09 | 1.30 | 0.73 |
| en_de_fr_global_noreplay_s6 | de | 93.94 | 0.23 | 0.11 | 0.70 | 0.20 |
| en_de_fr_global_random_s6 | en | 94.05 | 2.30 | 0.05 | 1.07 | 0.84 |
| en_de_fr_global_random_s6 | de | 93.77 | 0.03 | 0.11 | -0.20 | -0.06 |
| en_de_fr_noreplay_s6 | en | 94.05 | 2.17 | 0.21 | 1.55 | 0.78 |
| en_de_fr_noreplay_s6 | de | 93.94 | 1.13 | 0.20 | 0.28 | 0.70 |
| en_de_fr_random_s6 | en | 94.05 | 1.05 | 0.36 | 0.52 | 0.43 |
| en_de_fr_random_s6 | de | 93.74 | 0.31 | 0.03 | 0.11 | 0.11 |
| en_es_fr_global_noreplay_s6 | en | 94.16 | 1.21 | 0.16 | 0.46 | 0.25 |
| en_es_fr_global_noreplay_s6 | es | 94.66 | 1.00 | 0.00 | 0.20 | 0.47 |
| en_es_fr_global_random_s6 | en | 94.16 | 1.12 | 0.32 | 0.68 | 0.27 |
| en_es_fr_global_random_s6 | es | 94.50 | 0.43 | 0.00 | -0.17 | 0.23 |
| en_es_fr_noreplay_s6 | en | 93.64 | 4.47 | -0.05 | 0.27 | -0.14 |
| en_es_fr_noreplay_s6 | es | 94.63 | 1.27 | 0.10 | 0.50 | 0.37 |
| en_es_fr_random_s6 | en | 94.16 | 1.46 | 0.23 | 0.68 | 0.62 |
| en_es_fr_random_s6 | es | 94.10 | 0.13 | 0.03 | 0.07 | 0.23 |
| en_fr_es_global_noreplay_s6 | en | 94.16 | 0.87 | 0.21 | 0.52 | 0.11 |
| en_fr_es_global_noreplay_s6 | fr | 91.32 | 0.00 | -0.16 | -0.28 | 0.31 |
| en_fr_es_global_random_s6 | en | 94.16 | 1.41 | 0.27 | 0.52 | 0.25 |
| en_fr_es_global_random_s6 | fr | 91.29 | -0.19 | -0.06 | -0.16 | -0.25 |
| en_fr_es_noreplay_s6 | en | 94.44 | 3.97 | 0.18 | 1.66 | 1.39 |
| en_fr_es_noreplay_s6 | fr | 89.88 | 1.38 | -0.22 | 0.38 | 0.31 |
| en_fr_es_random_s6 | en | 93.64 | 0.98 | -0.25 | 0.23 | -0.11 |
| en_fr_es_random_s6 | fr | 89.23 | 1.22 | 0.22 | -0.09 | 0.34 |

Weight drift per block between phases: mean over the block's layers of ||change|| / ||weights||.

| Run | Phases | ccl 0-3 | ccl 4-7 | ccl 8-11 | Head |
|---|---|---|---|---|---|
| en_de_fr_global_noreplay_s6 | en to de | 0.127 | 0.140 | 0.181 | 0.201 |
| en_de_fr_global_noreplay_s6 | de to fr | 0.186 | 0.182 | 0.196 | 0.176 |
| en_de_fr_global_random_s6 | en to de | 0.149 | 0.174 | 0.236 | 0.211 |
| en_de_fr_global_random_s6 | de to fr | 0.173 | 0.162 | 0.161 | 0.164 |
| en_de_fr_noreplay_s6 | en to de | 0.127 | 0.140 | 0.181 | 0.201 |
| en_de_fr_noreplay_s6 | de to fr | 0.194 | 0.211 | 0.233 | 0.344 |
| en_de_fr_random_s6 | en to de | 0.148 | 0.178 | 0.220 | 0.211 |
| en_de_fr_random_s6 | de to fr | 0.176 | 0.185 | 0.188 | 0.298 |
| en_es_fr_global_noreplay_s6 | en to es | 0.128 | 0.140 | 0.174 | 0.210 |
| en_es_fr_global_noreplay_s6 | es to fr | 0.185 | 0.192 | 0.203 | 0.184 |
| en_es_fr_global_random_s6 | en to es | 0.145 | 0.181 | 0.238 | 0.221 |
| en_es_fr_global_random_s6 | es to fr | 0.171 | 0.165 | 0.168 | 0.171 |
| en_es_fr_noreplay_s6 | en to es | 0.141 | 0.156 | 0.195 | 0.318 |
| en_es_fr_noreplay_s6 | es to fr | 0.198 | 0.214 | 0.238 | 0.312 |
| en_es_fr_random_s6 | en to es | 0.156 | 0.187 | 0.261 | 0.302 |
| en_es_fr_random_s6 | es to fr | 0.179 | 0.185 | 0.180 | 0.274 |
| en_fr_es_global_noreplay_s6 | en to fr | 0.194 | 0.222 | 0.281 | 0.245 |
| en_fr_es_global_noreplay_s6 | fr to es | 0.110 | 0.114 | 0.114 | 0.156 |
| en_fr_es_global_random_s6 | en to fr | 0.205 | 0.229 | 0.298 | 0.245 |
| en_fr_es_global_random_s6 | fr to es | 0.113 | 0.112 | 0.112 | 0.149 |
| en_fr_es_noreplay_s6 | en to fr | 0.206 | 0.243 | 0.309 | 0.384 |
| en_fr_es_noreplay_s6 | fr to es | 0.124 | 0.124 | 0.130 | 0.252 |
| en_fr_es_random_s6 | en to fr | 0.213 | 0.244 | 0.316 | 0.348 |
| en_fr_es_random_s6 | fr to es | 0.121 | 0.120 | 0.122 | 0.224 |

Representation similarity (linear CKA), state after own phase against final, by layer.

| Run | Language | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en_de_fr_global_noreplay_s6 | en | 1.000 | 0.998 | 0.997 | 0.995 | 0.994 | 0.992 | 0.983 | 0.980 | 0.974 | 0.973 | 0.966 | 0.880 |
| en_de_fr_global_noreplay_s6 | de | 1.000 | 0.999 | 0.991 | 0.995 | 0.990 | 0.987 | 0.981 | 0.975 | 0.948 | 0.961 | 0.974 | 0.965 |
| en_de_fr_global_random_s6 | en | 1.000 | 0.997 | 0.996 | 0.992 | 0.991 | 0.988 | 0.980 | 0.975 | 0.969 | 0.971 | 0.966 | 0.886 |
| en_de_fr_global_random_s6 | de | 1.000 | 0.999 | 0.999 | 0.997 | 0.997 | 0.997 | 0.995 | 0.993 | 0.992 | 0.990 | 0.990 | 0.984 |
| en_de_fr_noreplay_s6 | en | 1.000 | 0.999 | 0.997 | 0.996 | 0.993 | 0.989 | 0.977 | 0.972 | 0.968 | 0.972 | 0.965 | 0.873 |
| en_de_fr_noreplay_s6 | de | 1.000 | 0.999 | 0.995 | 0.996 | 0.992 | 0.988 | 0.981 | 0.976 | 0.969 | 0.968 | 0.973 | 0.957 |
| en_de_fr_random_s6 | en | 1.000 | 0.996 | 0.995 | 0.992 | 0.993 | 0.990 | 0.983 | 0.976 | 0.969 | 0.962 | 0.962 | 0.916 |
| en_de_fr_random_s6 | de | 1.000 | 0.999 | 0.999 | 0.998 | 0.997 | 0.996 | 0.993 | 0.992 | 0.990 | 0.987 | 0.987 | 0.970 |
| en_es_fr_global_noreplay_s6 | en | 1.000 | 0.999 | 0.996 | 0.995 | 0.993 | 0.990 | 0.977 | 0.977 | 0.976 | 0.973 | 0.968 | 0.920 |
| en_es_fr_global_noreplay_s6 | es | 1.000 | 0.999 | 0.997 | 0.997 | 0.997 | 0.994 | 0.990 | 0.987 | 0.982 | 0.980 | 0.978 | 0.944 |
| en_es_fr_global_random_s6 | en | 1.000 | 0.997 | 0.990 | 0.986 | 0.954 | 0.942 | 0.905 | 0.896 | 0.915 | 0.945 | 0.948 | 0.922 |
| en_es_fr_global_random_s6 | es | 1.000 | 0.999 | 0.999 | 0.997 | 0.998 | 0.996 | 0.995 | 0.993 | 0.992 | 0.988 | 0.987 | 0.978 |
| en_es_fr_noreplay_s6 | en | 1.000 | 0.999 | 0.996 | 0.996 | 0.994 | 0.990 | 0.980 | 0.970 | 0.951 | 0.953 | 0.942 | 0.902 |
| en_es_fr_noreplay_s6 | es | 1.000 | 0.999 | 0.998 | 0.997 | 0.996 | 0.994 | 0.988 | 0.981 | 0.981 | 0.976 | 0.964 | 0.947 |
| en_es_fr_random_s6 | en | 1.000 | 0.997 | 0.993 | 0.987 | 0.956 | 0.938 | 0.900 | 0.893 | 0.918 | 0.950 | 0.954 | 0.915 |
| en_es_fr_random_s6 | es | 1.000 | 1.000 | 0.999 | 0.998 | 0.997 | 0.996 | 0.993 | 0.992 | 0.990 | 0.989 | 0.988 | 0.982 |
| en_fr_es_global_noreplay_s6 | en | 1.000 | 0.999 | 0.995 | 0.990 | 0.965 | 0.952 | 0.916 | 0.906 | 0.923 | 0.945 | 0.948 | 0.924 |
| en_fr_es_global_noreplay_s6 | fr | 1.000 | 1.000 | 0.999 | 0.999 | 0.999 | 0.998 | 0.997 | 0.996 | 0.995 | 0.991 | 0.990 | 0.977 |
| en_fr_es_global_random_s6 | en | 1.000 | 0.998 | 0.993 | 0.985 | 0.957 | 0.944 | 0.908 | 0.899 | 0.925 | 0.948 | 0.951 | 0.927 |
| en_fr_es_global_random_s6 | fr | 1.000 | 0.999 | 0.999 | 0.998 | 0.997 | 0.997 | 0.995 | 0.993 | 0.992 | 0.990 | 0.991 | 0.970 |
| en_fr_es_noreplay_s6 | en | 1.000 | 0.999 | 0.997 | 0.996 | 0.996 | 0.992 | 0.982 | 0.972 | 0.951 | 0.954 | 0.943 | 0.914 |
| en_fr_es_noreplay_s6 | fr | 1.000 | 0.999 | 0.998 | 0.998 | 0.991 | 0.985 | 0.976 | 0.971 | 0.975 | 0.973 | 0.977 | 0.951 |
| en_fr_es_random_s6 | en | 1.000 | 0.997 | 0.994 | 0.989 | 0.992 | 0.988 | 0.979 | 0.973 | 0.961 | 0.961 | 0.950 | 0.921 |
| en_fr_es_random_s6 | fr | 1.000 | 0.998 | 0.998 | 0.998 | 0.996 | 0.992 | 0.987 | 0.983 | 0.972 | 0.978 | 0.985 | 0.970 |
