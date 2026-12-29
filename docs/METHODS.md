# Methods

What the engine computes, why, and where the idea comes from.

## Keeping the score honest

- **Sealed test rows.** 20% (25% below 400 rows) is set aside after removing duplicates and before anything is learned. A test overwrites those rows with extreme values and checks that nothing learned changes.
- **Preprocessing inside folds.** Imputation, scaling and encoding are refitted in every training fold. They are cached per fold for speed, and a test confirms that this equals refitting the whole pipeline.
- **One final look.** The test rows are scored once per run. The app lists your runs and warns that picking the best of many makes its score too flattering.
- **Intervals.** 400 bootstrap resamples of the test rows give the 95% interval. The verdict is "No usable signal found" when it reaches the score of guessing.

Models are compared on ROC AUC (one class against the rest for several classes) or R². With rare outcomes the threshold is tuned on out-of-fold predictions. Classes are not reweighted, because that distorts the probabilities.

## Finding leaks

Each column alone is given to a shallow decision tree under 3-fold cross-validation. Above 0.995 (AUC or R²) it is blocked as a likely copy of the answer. If one column is far ahead of the rest, the agent asks whether it is known in advance. In the bank data this flags `duration`, the length of the call, which the dataset's authors also advise against using.

## Search

1. **Race.** Successive halving (Jamieson and Talwalkar, 2016): all families start on 500 rows, and the better half moves on to more.
2. **Tune.** The two leaders are tuned with the tree-structured Parzen estimator in Optuna (Akiba et al., 2019). Settings that trail after two folds are dropped.
3. **Blend.** Greedy ensemble selection on out-of-fold predictions (Caruana et al., 2004). A blend is kept only if it gains more than 0.002 and wins in most folds.

New features must beat both parent columns, and then lift the whole model by more than the standard error of the paired fold differences.

## Explanations

All of them work on the original columns, not on encoded ones.

- **Shapley values** by antithetic permutation sampling (Štrumbelj and Kononenko, 2014). Contributions add up to the prediction exactly. A test compares them with exact values from the `shap` library.
- **Permutation importance** (Breiman, 2001) on test rows, with its spread over repeats.
- **Counterfactuals** by greedy search for the cheapest change of up to three columns that crosses the threshold. These are not guaranteed to be minimal.

## Trust

- **Conformal prediction.** Prediction sets and ranges are calibrated on out-of-fold errors (cross-conformal, Vovk, 2015). This variant has no exact finite-sample guarantee, so the app also reports the coverage reached on test rows.
- **Drift.** Population stability index for each column, plus a Kolmogorov–Smirnov test for numbers.
- **Fairness.** Selection, hit and false-alarm rates per group. The 0.8 ratio is a US employment-screening guideline. The app uses it as a prompt to look closer, not as proof.

## Column association

One 0 to 1 scale for all pairs: |Pearson r| for two numbers, the adjusted correlation ratio for a number and a category, and bias-corrected Cramér's V (Bergsma, 2013) for two categories.
