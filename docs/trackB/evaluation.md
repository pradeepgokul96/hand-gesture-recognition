# Track B evaluation and error analysis (story B-10)

The final model is right on **97.0%** of crops of people it has never seen, with **macro-F1 0.970**.
One pair of gestures, `one` and `two_up`, still causes a fifth of all its errors.

## What was evaluated

| | |
| --- | --- |
| Model | HOG with 8x8 cells, `StandardScaler`, PCA to 150 values, RBF SVC (C=10, gamma=2/1764), the B-7 settings |
| Training | all 66,000 crops of folds 1 to 4, plus a mirrored copy of each: 132,000 |
| Evaluation | all 16,500 crops of fold 0: 3,413 people, none of them in training, 1,100 crops per gesture, never mirrored |
| Accuracy | 0.9701 (494 errors) |
| Macro-F1 | 0.9701, 95% range 0.966 to 0.973 |
| Saved file | `trackB/models/classifier.joblib`, 29.0 MB, 38,060 support vectors |

The range comes from a bootstrap that resamples **people**, not crops. Photos of one person are alike, so
resampling single crops would make the range look narrower than it is. Accuracy and macro-F1 agree
because every gesture has the same number of crops.

The saved file is exactly the model measured here. It was not trained again on all 82,500 crops, because
nobody would be left to measure that model on.

## Before and after

"Before" is the untuned SVC (C=1, gamma=scale, no PCA) trained on 10,000 crops, which this page described earlier.

| | Before | Final |
| --- | --- | --- |
| Macro-F1 | 0.9311 | **0.9701** |
| Errors in 16,500 crops | 1,136 | **494** |
| `one` / `two_up` errors | 262 | 97 |
| Lowest F1 (`one`) | 0.816 | 0.922 |
| Time per crop, one at a time | 10.0 ms | 2.9 ms |

The gain is +0.039 (95% range +0.035 to +0.043). The final model fixes 735 of the old errors and makes 93 new
ones. The times were measured on different occasions, the first on a busier laptop. Most of the
speed-up is real, though: each support vector now has 150 values instead of 1,764.

**The last step was the flip test.** The rule was written in the code before the test: keep the mirrored copies
only if fold-0 macro-F1 rises by more than 0.003 and the lower end of the 95% range is above 0.

| Training crops | Macro-F1 | Fit, CPU s | Predict, CPU ms per crop (no HOG) | Support vectors | File |
| --- | --- | --- | --- | --- | --- |
| 66,000 real | 0.9650 | 34 | 1.5 | 23,787 | 18.7 MB |
| 66,000 real + 66,000 mirrored | **0.9701** | 195 | 2.4 | 38,060 | 29.0 MB |

The gain is +0.0050 (95% range +0.0035 to +0.0071), so the flips stay. They cost about 0.9 ms per crop.

## Which gestures are hard

![F1 per gesture](evaluation_f1.png)

| Gesture | Precision | Recall | F1 |
| --- | --- | --- | --- |
| three_gun | 0.996 | 0.995 | 0.996 |
| dislike | 0.994 | 0.990 | 0.992 |
| grip | 0.993 | 0.988 | 0.990 |
| call | 0.989 | 0.989 | 0.989 |
| point | 0.983 | 0.981 | 0.982 |
| thumb_index | 0.972 | 0.991 | 0.982 |
| fist | 0.979 | 0.981 | 0.980 |
| grabbing | 0.975 | 0.975 | 0.975 |
| four | 0.968 | 0.979 | 0.973 |
| stop | 0.972 | 0.973 | 0.972 |
| palm | 0.976 | 0.968 | 0.972 |
| peace | 0.953 | 0.943 | 0.948 |
| rock | 0.953 | 0.934 | 0.943 |
| two_up | 0.935 | 0.935 | 0.935 |
| one | 0.914 | 0.929 | 0.922 |

Eleven gestures are at 0.97 or above. The other four, `one`, `two_up`, `rock` and `peace`, pull the average
down. They are the same four as before, and all show one or two raised fingers.

## Which gestures get confused

![Confusion matrix](evaluation_confusion.png)

The five worst pairs make up 46% of all errors. Each pair has 2,200 crops.

| Pair | Errors | Share of all errors | Direction |
| --- | --- | --- | --- |
| one / two_up | 97 | 19.6% | 41 `one` called `two_up`, 56 the other way |
| peace / two_up | 35 | 7.1% | 22 `peace` called `two_up`, 13 the other way |
| one / rock | 33 | 6.7% | 18 `one` called `rock`, 15 the other way |
| palm / stop | 32 | 6.5% | 18 `palm` called `stop`, 14 the other way |
| one / peace | 31 | 6.3% | 14 `one` called `peace`, 17 the other way |

The explanations below come from looking at the misclassified crops (Claude Code did this, not a team member). They fit what the pictures show, but no
experiment here proves them.

- **one / two_up.** In `two_up` the two fingers touch, so they look like one thick finger. The outline is
  almost the same as in `one`. What differs is a thin line between the fingers and the width of the finger,
  and both are small compared with an 8-pixel HOG cell.
- **peace / two_up.** The same two fingers, apart or together. Many of the `peace` errors on the sheet have
  the fingers only slightly apart.
- **one / rock.** In several of the `rock` crops the hand is blurred or the little finger is faint. In many of
  the `one` crops the finger leans outwards, as the outer fingers do in `rock`.
- **palm / stop.** The difference is whether the fingers are spread, and many of these hands are half-spread.
- **rock / thumb_index** was third before and is now sixth: 25 errors instead of 63, and 23 of them are `rock`
  called `thumb_index`. All 11 of these on the two random sheets have the thumb sticking out. A raised index
  finger with the thumb out is exactly what `thumb_index` looks like.

**The pairs the story asked about:**

| Pair | Errors in 2,200 crops | Rank among 105 pairs |
| --- | --- | --- |
| peace / two_up | 35 (1.6%) | 2 |
| palm / stop | 32 (1.5%) | 4 |
| palm / four | 10 (0.5%) | 15 |
| stop / four | 5 (0.2%) | 22 |
| one / point | 0 | 95 (tied with every other pair without errors) |

- **one / point is not a problem**, although the names suggest it. In `one` the finger points up and the crop
  is tall. In `point` it points at the camera, so the crop shows a compact hand.
- **palm / stop / four** are all open hands. `four` differs from `palm` only by the folded thumb, but the
  model rarely mixes those two up.

## When does it fail?

Each table splits the 16,500 crops by something we can measure. **Expected** is the error rate the group would
have if only its mix of gestures mattered. Some gestures are harder than others, so a group with many `one`
crops looks bad for that reason alone. Compare the error rate with Expected, not with the other rows.
The 95% ranges resample people. Expected is a fixed reference and has no range of its own.

**Size of the hand box** (share of the photo area, five equal groups)

| Box | Crops | Errors | Error rate (95% range) | Expected |
| --- | --- | --- | --- | --- |
| up to 1.3% | 3,300 | 134 | 4.1% (3.1 to 5.0) | 3.5% |
| 1.3 to 2.1% | 3,300 | 64 | 1.9% (1.4 to 2.5) | 3.2% |
| 2.1 to 3.0% | 3,300 | 74 | 2.2% (1.8 to 2.8) | 3.0% |
| 3.0 to 4.6% | 3,300 | 95 | 2.9% (2.2 to 3.6) | 2.8% |
| over 4.6% | 3,300 | 127 | 3.8% (3.2 to 4.6) | 2.5% |

The surprise is still the **largest** hands: they fail more than their gestures explain. The smallest hands also
have a high error rate, but their mix of gestures could account for it.

**Brightness** (mean grey level 0 to 255, black padding left out, five equal groups)

| Brightness | Crops | Errors | Error rate (95% range) | Expected |
| --- | --- | --- | --- | --- |
| up to 105 | 3,300 | 73 | 2.2% (1.7 to 2.8) | 2.6% |
| 105 to 127 | 3,300 | 127 | 3.8% (3.2 to 4.6) | 2.9% |
| 127 to 145 | 3,300 | 116 | 3.5% (2.8 to 4.3) | 3.0% |
| 145 to 164 | 3,300 | 103 | 3.1% (2.4 to 3.8) | 3.2% |
| over 164 | 3,300 | 75 | 2.3% (1.8 to 2.8) | 3.3% |

Dark crops are **not** harder, and there is no steady trend. This fits how HOG works: it normalises
each block, so overall brightness mostly cancels out.

**Black padding** (share of the crop)

| Padding | Crops | Errors | Error rate (95% range) | Expected |
| --- | --- | --- | --- | --- |
| up to 5% | 2,716 | 43 | 1.6% (1.1 to 2.0) | 1.9% |
| 5 to 15% | 4,064 | 57 | 1.4% (1.1 to 1.8) | 1.7% |
| 15 to 25% | 3,411 | 94 | 2.8% (2.2 to 3.3) | 2.1% |
| 25 to 35% | 2,100 | 73 | 3.5% (2.7 to 4.4) | 3.2% |
| 35 to 50% | 3,683 | 206 | 5.6% (4.6 to 6.6) | 5.5% |
| over 50% | 526 | 21 | 4.0% (2.3 to 6.2) | 6.5% |

The error rate mostly climbs with padding, but Expected climbs with it. **Padding is not shown to be the cause.**
Tall, narrow gestures such as `one`, `two_up` and `peace` get the most padding, and they are the hard ones.

**Hand at the edge of the photo.** The crop recipe adds a 10% margin around the box. In 207 crops the photo
ended before that margin did.

| At the edge | Crops | Errors | Error rate (95% range) | Expected |
| --- | --- | --- | --- | --- |
| no | 16,293 | 475 | 2.9% (2.6 to 3.3) | 3.0% |
| yes | 207 | 19 | 9.2% (5.5 to 13.6) | 3.1% |

This is the clearest effect, but it rests on only 19 errors, and 17 of them are also in the largest-box group.
The check was added while studying the earlier model on the same people, so it needs confirming on others.

## A few people or many?

**Many.** The 494 errors come from 349 of the 3,413 people. The last column shows what would happen if the
same errors fell on crops by chance, with each gesture keeping its own error rate.

| | Seen | By chance |
| --- | --- | --- |
| People with at least one error | 349 | 341 |
| Share of errors from the worst 1% of people (34) | 28.3% | 28.8% |
| People needed to cover half of the errors | 102 | 94 |
| Most errors by one person | 13 | 9 |

The errors are about as spread out as chance would make them. The top 1% have a large share mainly because they
have many photos. The worst person is the same as before, now with 13 errors in 105 photos instead of 27.

People with few photos are harder for the model:

| Photos of the person in fold 0 | People | Crops | Error rate (95% range) | Expected |
| --- | --- | --- | --- | --- |
| 1 | 1,967 | 1,967 | 4.3% (3.4 to 5.2) | 3.0% |
| 2 to 5 | 929 | 2,549 | 4.6% (3.8 to 5.5) | 3.4% |
| 6 to 20 | 335 | 3,505 | 2.6% (2.1 to 3.2) | 3.0% |
| 21 to 50 | 128 | 4,282 | 2.0% (1.5 to 2.5) | 2.5% |
| over 50 | 54 | 4,197 | 2.7% (1.9 to 3.8) | 3.3% |

All of these people are new to the model, so it has not memorised anyone. The reason is not known. It
matters for the headline number: if the test set has more people with few photos than fold 0, expect a
lower score.

## Are some labels wrong?

Probably a few, but not enough to explain the errors. Claude Code looked at two sets of misclassified crops
(no team member has checked them yet):

| Set | Looked at | Label probably wrong | Borderline |
| --- | --- | --- | --- |
| Random errors | 96 | 1 | 3 |
| Most confident errors | 48 | 1 | 1 |

- The two clear ones are a `point` whose finger points up like `one`, and a `one` with the thumb fully out
  like `thumb_index`.
- The borderline ones are three `palm` or `stop` crops with half-spread fingers and one `one` with the thumb
  partly out.
- One more turned up on the peace / two_up sheet (32 crops): a `two_up` with clearly separated fingers.

This was one judgement on small pictures. It says nothing about wrong labels among crops the model
got right, which were not checked. No label was changed.

## Time per crop

Measured on 2,000 validation crops, from a 64x64 array in memory to a label, HOG included, on one thread.

| Way of running | ms per crop |
| --- | --- |
| One crop at a time | mean 2.9, median 2.8, 95th percentile 3.0 |
| All 2,000 in one batch | 2.7 (HOG 0.3, scaler, PCA and SVC 2.4) |

The SVC takes most of the time, because it compares every crop with its stored support vectors.

`trackB/predict.py` as the organisers run it, from PNG files to the CSV, took 24.6 s for 5,000 crops:
4.9 ms per crop, including about 1.3 s to start.

## Does predict.py give the same labels?

Yes. 5,000 fold-0 crops were saved as PNG files and run through the command line. All 5,000 labels were the
same as in this evaluation.

## What is left to improve

1. **Separate `one` from `two_up`.** Fixing every error in this pair would raise accuracy from 0.970 to 0.976,
   more than any other pair could give. It probably needs a feature that sees the line between two fingers.
2. **Hands at the edge of the photo** fail three times as often as their gestures explain, but they are rare.

## Limits

- Fold 0 was also used to compare features and training sizes, and to decide on the flips. Its score may be
  slightly optimistic.
- C, gamma and the PCA size were chosen with 10,000 crops. They were not searched again for 132,000.
- The groups overlap. Large boxes, photo edges and people with few photos may partly be the same crops, so
  these tables show where errors are, not what causes them.
- Padding is measured from the crop itself. Checked against the photo sizes of 500 crops, it reads about
  2 points too low, which does not change the picture.

## Gallery and privacy

The crops are photos of real people, some with faces, and this repository is public. **No crop is committed.**
The script writes the sheets to `sheets/` in its output folder, which git ignores, and refuses to run if
git could commit that folder:

- `errors_random_1.png`, `errors_random_2.png`: 96 random errors, the fair picture of what goes wrong
- `errors_confident.png`: the 48 errors the model was most sure about
- `pair_1.png` to `pair_4.png`: up to 32 errors from each of the four worst pairs
- `correct_examples.png`: four correct crops of every gesture, to compare with

## Run it again

Train the model (about 4 minutes), then evaluate it (under a minute):

```bash
python trackB/train_final.py --cache cache --flips --model trackB/models/classifier.joblib
python trackB/evaluate.py --model trackB/models/classifier.joblib --features hog8 \
    --name "final model" --charts docs/trackB --out outputs/trackB_evaluation_final
```

`--features` must name the blocks the model was trained on, joined with `+`. The script writes all the tables to
`report.md` in the output folder and replaces the old charts and sheets; the text on this page has to be
updated by hand. To rebuild the "before" model, add `--fit-b6` and give `--model` a path outside
`trackB/models/`.

The model must not be trained on fold-0 people before this evaluation. The script cannot detect that from a
saved model, and the scores would be too high.
