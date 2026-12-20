Read transfer.md in this folder first; it is the full context. The goal is two experiments on the MUSE one-to-many dictionaries:
1. Rank all the substitutes (dictionary candidates) for each ambiguous English word.
2. Play with a threshold on those rankings.

Do it end to end, in this order:

1. Setup. Follow transfer.md steps 3 to 7: environment, MTOP download, MUSE download, rebuild the candidates, check the setup. Check every SHA-256 hash and the candidate counts it lists. Then run the `first` and `freq` check and confirm the accuracies match section 7. If anything differs, stop and tell me before going further.

2. GPU check. Run `python -c "import torch; print(torch.cuda.is_available())"`. If there is no CUDA GPU, install the CPU build of PyTorch and make the scorers in translation_choice.py fall back to CPU: replace every `.cuda()` with a device chosen once, and use float32 on CPU. Without a GPU, use `freq` first. Run `learned`, `labse` and `mlm` on CPU only after timing a small sample and telling me how long the full run would take.

3. Ranking. Add a `rank` command to translation_choice.py that saves a score for every candidate, not only the top one. Write `part1/ranks/<selector>/en_<lang>_<split>.json`: for each item, the candidates in ranked order, each with a probability that sums to 1 over that item's candidates (a softmax for model scores, normalised counts for `freq`). Support `freq` and `learned` first, then `labse` and `mlm`. If `part1/raw/kev/` exists, also build Kev's ranking from its saved probabilities. Don't change what the existing `score`, `evaluate` and `table` commands output, so the old numbers in transfer.md still reproduce; check that the top-ranked candidate equals what `score` picks for the same selector.

4. Threshold. Add a `threshold` command. For each selector and language, sweep a threshold on the top candidate's probability (0.0 to 0.95 in steps of 0.05), and also on the gap between the top two candidates. Below the threshold, keep the English word instead of switching. For each threshold, report on the eval split:
   - coverage: share of items switched
   - accuracy on switched items: top candidate equals the human (gold) word
   - accuracy over all gold items, counting kept-English items as wrong
   Choose any threshold on the train split and report it on eval, so eval isn't used for tuning (`learned` train choices are already cross-fitted). Save tables in `part1/threshold_results.md`, plus a plot of accuracy against coverage per selector.

5. Report. Summarise which selector and threshold give the best trade-off, with the numbers, and add the results as a new subsection of section 11 in transfer.md.

Rules:
- Keep everything inside this project folder.
- Before any step that would take more than about 30 minutes, tell me the estimate and wait for my go-ahead.
- Report failures with the actual error output; don't work around a failed check silently.
- Results are one setting each; say so when comparing small differences.
