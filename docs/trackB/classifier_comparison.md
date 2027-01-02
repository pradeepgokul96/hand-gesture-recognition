# Which classifier for the hand crops? (story B-6)

**RBF SVC wins.** It has the best macro-F1 in cross-validation (0.9245) and beats each of the other
five models on all four folds. It is also the slowest to predict, at about 6.6 ms per crop.

## What was compared

Six classical classifiers, with everything except the classifier kept the same:

- **Features:** HOG with 8x8 cells, 1,764 numbers per crop (the choice from story B-3). No model used PCA.
- **Scaling:** `StandardScaler` in front of every model, fitted only on the training part of each fold.
- **Training crops:** the same random 10,000 as the baseline (seed 42).
- **Folds:** the saved person folds. No person is ever in both training and validation.
- **Score:** macro-F1, the average of the F1 scores of the 15 gestures.

There are two steps:

1. **Choose.** Folds 1 to 4 split the 10,000 crops into four groups of people. Each group is held out once
   while the model trains on the other three. The mean of the four scores decides the winner.
2. **Confirm.** Each model is trained on all 10,000 crops and scored on fold 0 (16,500 crops of other
   people). This score did not decide anything.

## Results

| Model | CV macro-F1, mean ± std | Fold-0 macro-F1 | Fit, s | Predict, ms per crop |
| --- | --- | --- | --- | --- |
| **RBF SVC** | **0.9245 ± 0.0093** | **0.9311** | 30.9 | 6.580 |
| HistGradientBoosting | 0.9046 ± 0.0047 | 0.9137 | 238.3 | 0.444 |
| Logistic regression | 0.8924 ± 0.0117 | 0.8980 | 1.2 | 0.003 |
| LinearSVC | 0.8833 ± 0.0128 | 0.8904 | 62.8 | 0.007 |
| Random forest | 0.8568 ± 0.0170 | 0.8650 | 64.0 | 0.109 |
| kNN | 0.8446 ± 0.0076 | 0.8515 | 0.1 | 0.220 |

The ± is the standard deviation over the four folds. Times are from the fold-0 step: fitting 10,000 crops,
then predicting 16,500 in one batch. HOG extraction is not included, because it is the same for all.

## Why the RBF SVC wins

- **Against the linear models:** LinearSVC and logistic regression separate gestures with flat boundaries.
  The RBF kernel allows curved ones. The same gesture looks different when the hand tilts or the person
  changes, so curved boundaries are a likely reason for its lead.
- **Against the trees:** a tree looks at one HOG value at a time. A gesture is a pattern over many values,
  each a weak clue alone. Boosting does better than the forest, probably because each new tree corrects
  the errors of the earlier ones.
- **Against kNN:** with 1,764 values, distances are blurred by many values that do not matter for the
  gesture. kNN gives them all equal weight.

These reasons fit the scores, but this experiment does not prove them.

**Is the lead real?** The closest rival, HistGradientBoosting, is behind by 0.012 to 0.026 on every fold.
That is well above the 0.003 we treat as noise, and the order is the same on fold 0.

**What it costs.** The RBF SVC compares each new crop with its stored support vectors, so it is slow to
predict. Logistic regression is about 2,000 times faster, for 0.032 less macro-F1. If prediction
time ever matters more than score, it is the one to look at.

## Settings

Fixed by hand, with no search. Anything not listed is the scikit-learn default.

| Model | Settings |
| --- | --- |
| RBF SVC | C=1, gamma=scale (same as the baseline) |
| LinearSVC | C=0.01, dual=False, max_iter=5000 |
| Logistic regression | C=1, max_iter=1000 |
| Random forest | 300 trees |
| HistGradientBoosting | 100 rounds, early stopping off (it would hold out random crops, not people) |
| kNN | 5 neighbours |

**One setting changed after the run began.** LinearSVC was first tried with C=1, and one fit had not finished
after 8 minutes. It was changed to C=0.01 for speed, not by comparing scores. All the fits in the table
converged.

**Did the settings hold the simple models back?** Two extra runs on the same folds checked this. They were
not candidates:

| Extra run | CV macro-F1, mean ± std | Fold-0 macro-F1 |
| --- | --- | --- |
| Logistic regression, C=0.01 | 0.9070 ± 0.0133 | 0.9155 |
| kNN, 15 neighbours | 0.8502 ± 0.0091 | 0.8579 |

Logistic regression gains 0.015 and draws level with HistGradientBoosting (0.002 apart, too close to call).
The winner does not change.

## Limits

- **Second place is open.** The models were not tuned, and logistic regression moved a lot with one change.
  Tuning is story B-7.
- **Only 10,000 training crops were used.** The order could change with more data.
- **Times are approximate.** Every model used one thread, but the laptop was shared with other jobs. At most
  two of the comparison's own runs were active at once, and part of the RBF SVC and HistGradientBoosting
  runs had no second one beside them. Large gaps are safe to read; small ones are not.
- **The RBF SVC was run twice.** The second run was for timing; its scores were identical. Its fold-0 score
  also matches the one logged in B-3.

## Run it again

```bash
python trackB/compare_classifiers.py --cache cache --out cache/b6_results.csv
```

This needs the cached crops from `trackB/dataset.py` and takes roughly 40 minutes. To repeat the extra runs,
add `--models "Logistic regression C=0.01" "kNN k=15"`.
