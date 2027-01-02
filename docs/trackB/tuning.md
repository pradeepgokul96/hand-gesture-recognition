# Tuning the RBF SVC (story B-7)

**Tuning helps, and the tuned model is also faster.** Mean macro-F1 in person-grouped cross-validation goes
from 0.9263 to **0.9374**. On fold 0, which played no part in the choice, it goes from 0.9311 to **0.9428**.
Prediction drops from about 7.0 to 0.4 ms of CPU time per crop.

| Setting | Untuned (B-2, B-6) | Tuned |
| --- | --- | --- |
| PCA | none (1,764 values) | 150 values (74% of the variance) |
| C | 1 | 10 |
| gamma | scale, which is 1/1764 here | 2/1764 = 0.00113 |

Later stories should import `TUNED_PARAMS` or `tuned_model()` from `trackB/tune.py`.

## How the search works

- **Data:** HOG 8x8 values of the same 10,000 training crops as B-2 (seed 42). They come from 4,363 people,
  none of them in fold 0.
- **Model:** a Pipeline of `StandardScaler`, PCA and the RBF SVC. `GridSearchCV` refits all three on the
  training part of every fold.
- **Folds:** `StratifiedGroupKFold` with 5 folds and groups = `user_id`, made by `grouped_folds` in
  `common/split.py` (seed 42). Each fold trains on 8,000 crops and tests on the other 2,000.
- **Score:** `f1_macro`, the average of the F1 scores of the 15 gestures.

**Why group by person?** One person can have several photos, often with the same hand, sleeve and room. If
some are used for training and others for testing, the model can score well by recognising the person, not
the gesture. The search could then favour settings that memorise people, such as a large gamma. Grouping
puts all photos of a person on one side, so every held-out crop shows somebody new.

**Why are the scaler and PCA inside the Pipeline?** Both learn from data: the scaler learns means, and PCA
learns directions. Fitted once on all 10,000 crops, they would have seen the held-out people.

**How do these folds differ from B-6?** B-6 used the saved folds 1 to 4, which gives four scores from models
trained on about 7,500 crops. Here the 10,000 crops are split again into five groups. Scores from the two
sets of folds should not be compared, so the untuned settings were scored again on the new folds:
0.9263 ± 0.0083 here, 0.9245 ± 0.0093 in B-6.

## The grids

**Why fixed gamma values?** `gamma="scale"` is 1 / (number of values × their variance). Without PCA that is
1/1764. After PCA it grows, because PCA drops some of the variance. The same word would mean a
different kernel width at each PCA size, so gamma is given as multiples of 1/1764. The chosen 2/1764 is about
1.5 times what "scale" would give after this PCA.

| Search | PCA size | C | gamma × 1764 | Settings |
| --- | --- | --- | --- | --- |
| Coarse | 100, 200, 400, none | 1, 10, 100 | 0.25, 1, 4 | 36 |
| Finer | 100, 150, 200, 300 | 3, 10, 30 | 1, 1.5, 2, 3 | 48 |
| Finer, no PCA | none | 10 | 1.5, 2 | 2 |

The coarse search was best at C=10 and 200 PCA values with gamma × 1764 = 1. With 100 values, 4 was better
than 1. The best gamma therefore lay between the coarse points, which is why there was a finer search.

## Results

The ± is the standard deviation over the five folds.

| PCA | C | gamma × 1764 | CV macro-F1, mean ± std | Comment |
| --- | --- | --- | --- | --- |
| **150** | **10** | **2** | **0.9374 ± 0.0079** | **chosen** |
| 150 | 30 | 2 | 0.9372 ± 0.0079 | |
| 200 | 30 | 1.5 | 0.9371 ± 0.0061 | |
| 200 | 10 | 1.5 | 0.9371 ± 0.0064 | |
| 200 | 10 | 2 | 0.9368 ± 0.0074 | C=30 gives the same |
| 100 | 3 | 3 | 0.9354 ± 0.0065 | best with 100 values |
| 300 | 10 | 1.5 | 0.9347 ± 0.0052 | best with 300 values |
| none | 10 | 1 | 0.9319 ± 0.0048 | best without PCA |
| 400 | 10 | 1 | 0.9317 ± 0.0050 | best with 400 values |
| none | 1 | scale | 0.9263 ± 0.0083 | untuned |

**Is the gain real?** The mean gain is 0.0111, and the tuned model is ahead on all five folds (by 0.003 to
0.015). The best of many settings always looks a little too good on the folds that chose it. Fold 0 checks
this: 16,500 crops of other people, scored once with the chosen settings. The gain there is 0.0117.

**What matters most?**

- **C from 1 to 10** gives about half of the gain (0.9319 without PCA). Above 10, almost nothing changes.
- **PCA with a larger gamma** gives the other half. A likely reason is that the dropped directions hold
  mostly noise, so distances between crops become more meaningful.
- **Too large a gamma hurts badly** when many values are kept: 0.82 without PCA at gamma × 1764 = 4. Each
  training crop then influences only its closest neighbours, which is overfitting.

**The exact numbers are not special.** The first nine settings of the finer search are within 0.002 of each
other, which is below the 0.003 we treat as noise. The safe statement is "150 to 200 PCA values, C of 3 or
more, gamma a bit above 1/1764".

## Speed

CPU time with one thread, for 10,000 training crops and 16,500 predictions. HOG is not included.

| Model | Fit, s | Predict, ms per crop | Support vectors |
| --- | --- | --- | --- |
| Untuned | 16.0 | 7.02 | 6,897 |
| Tuned | 2.0 | 0.40 | 6,540 |

The number of support vectors hardly changes. The speed comes from comparing 150 values per support vector,
not 1,764. There is no trade-off to make: the best setting is also among the fastest.

## Runner-up: logistic regression

| C | 0.001 | **0.003** | 0.01 | 0.03 | 0.1 |
| --- | --- | --- | --- | --- | --- |
| CV macro-F1 | 0.9049 | **0.9092** | 0.9069 | 0.9021 | 0.8977 |

C=0.003 is only 0.002 above the C=0.01 tried in B-6, so there is nothing more to gain from C. The tuned SVC
leads by 0.028. Logistic regression was not scored on fold 0 again.

## Cost of the search (for story B-8)

| Search | Fits | CPU seconds | Clock seconds, 4 processes |
| --- | --- | --- | --- |
| SVC coarse | 180 | 3,314 | 882 |
| SVC finer | 250 | 1,305 | 357 |
| **SVC total** | **430** | **4,619 (1.28 CPU-hours)** | **1,239** |
| Logistic regression | 25 | 46 | 13 |
| Untuned settings on the new folds (not a search) | 5 | 201 | 72 |

CPU seconds include all worker processes. Most of the coarse cost came from the settings without PCA.

## Limits

- **Only 10,000 training crops were used.** With more data the best C and gamma could move.
- **The finer grid was chosen after seeing the coarse results.** That is normal, but it adds to the optimism
  of the cross-validation score. Fold 0 is the fairer number.
- **CPU times are approximate.** The laptop was shared with other jobs, and four busy processes slow each
  other down.

## Run it again

```bash
python trackB/tune.py --cache cache --grid untuned coarse logreg --out cache/b7
python trackB/tune.py --cache cache --grid fine --out cache/b7
python trackB/tune.py --cache cache --confirm
```

Set `OMP_NUM_THREADS=1` first. Together they take about 25 minutes with 4 processes.
