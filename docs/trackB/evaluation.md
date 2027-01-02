# Track B evaluation and error analysis (story B-10)

**These are the results of the current model, not the final one.** Tuning (B-7) and training on more data
(B-8) are still to come. The same command will evaluate the final model.

The current model is right on **93.1%** of crops of people it has never seen, with **macro-F1 0.931**.
One pair of gestures, `one` and `two_up`, causes almost a quarter of all its errors.

## What was evaluated

| | |
| --- | --- |
| Model | HOG with 8x8 cells, `StandardScaler`, RBF SVC (C=1, gamma=scale), the B-6 winner |
| Training | 10,000 random crops (seed 42) from the training people |
| Evaluation | all 16,500 crops of fold 0: 3,413 people, none of them in training, 1,100 crops per gesture |
| Accuracy | 0.9312 (1,136 errors) |
| Macro-F1 | 0.9311, 95% range 0.925 to 0.937 |

The range comes from a bootstrap that resamples **people**, not crops. Photos of one person are alike, so
resampling single crops would make the range look narrower than it is. Accuracy and macro-F1 almost agree
because every gesture has the same number of crops.

## Which gestures are hard

![F1 per gesture](evaluation_f1.png)

| Gesture | Precision | Recall | F1 |
| --- | --- | --- | --- |
| three_gun | 0.990 | 0.989 | 0.990 |
| grip | 0.975 | 0.975 | 0.975 |
| dislike | 0.970 | 0.975 | 0.973 |
| call | 0.962 | 0.976 | 0.969 |
| point | 0.953 | 0.957 | 0.955 |
| fist | 0.962 | 0.947 | 0.955 |
| thumb_index | 0.927 | 0.969 | 0.948 |
| palm | 0.941 | 0.951 | 0.946 |
| grabbing | 0.947 | 0.943 | 0.945 |
| four | 0.943 | 0.945 | 0.944 |
| stop | 0.946 | 0.938 | 0.942 |
| rock | 0.933 | 0.854 | 0.892 |
| peace | 0.892 | 0.885 | 0.889 |
| two_up | 0.807 | 0.853 | 0.829 |
| one | 0.825 | 0.808 | 0.816 |

Eleven gestures are at 0.94 or above. The other four, `one`, `two_up`, `peace` and `rock`, pull the average
down. All four show one or two raised fingers.

## Which gestures get confused

![Confusion matrix](evaluation_confusion.png)

The five worst pairs make up 46% of all errors. Each pair has 2,200 crops.

| Pair | Errors | Share of all errors | Direction |
| --- | --- | --- | --- |
| one / two_up | 262 | 23.1% | 146 `one` called `two_up`, 116 the other way |
| peace / two_up | 89 | 7.8% | 53 `peace` called `two_up`, 36 the other way |
| rock / thumb_index | 63 | 5.5% | 60 `rock` called `thumb_index`, 3 the other way |
| one / peace | 59 | 5.2% | 31 `one` called `peace`, 28 the other way |
| one / rock | 53 | 4.7% | 32 `rock` called `one`, 21 the other way |

The explanations below come from looking at the misclassified crops. They fit what the pictures show, but no
experiment here proves them.

- **one / two_up.** In `two_up` the two fingers touch, so they look like one thick finger. The outline is
  almost the same as in `one`. What differs is a thin line between the fingers and the width of the finger,
  and both are small compared with an 8-pixel HOG cell.
- **peace / two_up.** The same two fingers, apart or together. Most of the `peace` errors on the sheet have
  the fingers only slightly apart.
- **rock / thumb_index.** Almost one-way. On the sheet of 32 errors, 30 are labelled `rock`, and in 28 of
  those the thumb sticks out. A raised index finger with the thumb out is exactly what `thumb_index` looks
  like. `rock` is made in two ways, with the thumb in or out, and the model handles the second one badly.
- **one / peace.** Many of these crops are blurred, or a finger has nearly the same colour as the
  background. HOG sees only edges, so a faint finger disappears.

**The pairs the story asked about:**

| Pair | Errors in 2,200 crops | Rank among 105 pairs |
| --- | --- | --- |
| peace / two_up | 89 (4.0%) | 2 |
| palm / stop | 43 (2.0%) | 6 |
| palm / four | 27 (1.2%) | 11 |
| stop / four | 11 (0.5%) | 24 |
| one / point | 3 (0.1%) | 53 |

- **one / point is not a problem**, although the names suggest it. In `one` the finger points up and the crop
  is tall. In `point` it points at the camera, so the crop shows a compact hand.
- **palm / stop / four** are all open hands. `palm` and `stop` differ in whether the fingers are spread, and
  some people spread them only a little. `four` differs from `palm` only by the folded thumb.

## When does it fail?

Each table splits the 16,500 crops by something we can measure. **Expected** is the error rate the group would
have if only its mix of gestures mattered. Some gestures are harder than others, so a group with many `one`
crops looks bad for that reason alone. Compare the error rate with Expected, not with the other rows.
The 95% ranges resample people. Expected is a fixed reference and has no range of its own.

**Size of the hand box** (share of the photo area, five equal groups)

| Box | Crops | Errors | Error rate (95% range) | Expected |
| --- | --- | --- | --- | --- |
| up to 1.3% | 3,300 | 279 | 8.5% (6.9 to 10.3) | 8.3% |
| 1.3 to 2.1% | 3,300 | 188 | 5.7% (4.8 to 6.6) | 7.3% |
| 2.1 to 3.0% | 3,300 | 188 | 5.7% (4.8 to 6.6) | 6.8% |
| 3.0 to 4.6% | 3,300 | 205 | 6.2% (5.3 to 7.2) | 6.4% |
| over 4.6% | 3,300 | 276 | 8.4% (7.3 to 9.4) | 5.6% |

The surprise is the **largest** hands: they fail more than their gestures explain. Small hands also have a high
error rate, but their mix of gestures accounts for it.

**Brightness** (mean grey level 0 to 255, black padding left out, five equal groups)

| Brightness | Crops | Errors | Error rate (95% range) | Expected |
| --- | --- | --- | --- | --- |
| up to 105 | 3,300 | 162 | 4.9% (4.1 to 5.8) | 6.1% |
| 105 to 127 | 3,300 | 265 | 8.0% (7.0 to 9.2) | 6.6% |
| 127 to 145 | 3,300 | 238 | 7.2% (6.2 to 8.3) | 7.0% |
| 145 to 164 | 3,300 | 254 | 7.7% (6.7 to 8.8) | 7.3% |
| over 164 | 3,300 | 217 | 6.6% (5.6 to 7.5) | 7.5% |

Dark crops are **not** harder, and there is no steady trend. This fits how HOG works: it normalises
each block, so overall brightness mostly cancels out.

**Black padding** (share of the crop)

| Padding | Crops | Errors | Error rate (95% range) | Expected |
| --- | --- | --- | --- | --- |
| up to 5% | 2,716 | 100 | 3.7% (2.9 to 4.4) | 4.2% |
| 5 to 15% | 4,064 | 151 | 3.7% (3.1 to 4.4) | 3.9% |
| 15 to 25% | 3,411 | 203 | 6.0% (5.1 to 6.8) | 4.7% |
| 25 to 35% | 2,100 | 141 | 6.7% (5.5 to 8.1) | 7.3% |
| 35 to 50% | 3,683 | 467 | 12.7% (11.2 to 14.3) | 12.8% |
| over 50% | 526 | 74 | 14.1% (9.5 to 19.4) | 14.8% |

The error rate climbs from 4% to 14%, but Expected climbs with it. **Padding is not shown to be the cause.**
Tall, narrow gestures such as `one`, `two_up` and `peace` get the most padding, and they are the hard ones.

**Hand at the edge of the photo.** The crop recipe adds a 10% margin around the box. In 207 crops the photo
ended before that margin did.

| At the edge | Crops | Errors | Error rate (95% range) | Expected |
| --- | --- | --- | --- | --- |
| no | 16,293 | 1,100 | 6.8% (6.2 to 7.4) | 6.9% |
| yes | 207 | 36 | 17.4% (12.3 to 22.8) | 7.0% |

This is the clearest effect, but it is a small group with only 36 errors. I added this check after seeing that
large boxes fail more, so it needs confirming on other people.

## A few people or many?

**Many.** The 1,136 errors come from 679 of the 3,413 people. The last column shows what would happen if the
same errors fell on crops by chance, with each gesture keeping its own error rate.

| | Seen | By chance |
| --- | --- | --- |
| People with at least one error | 679 | 630 |
| Share of errors from the worst 1% of people (34) | 24.1% | 25.7% |
| People needed to cover half of the errors | 147 | 124 |
| Most errors by one person | 27 | 17 |

The errors are about as spread out as chance would make them. The top 1% have a large share mainly because they
have many photos. One person stands out: 27 errors in 105 photos, 16 of them `one` called `two_up`.

People with few photos are harder for the model:

| Photos of the person in fold 0 | People | Crops | Error rate (95% range) | Expected |
| --- | --- | --- | --- | --- |
| 1 | 1,967 | 1,967 | 9.3% (8.1 to 10.5) | 6.8% |
| 2 to 5 | 929 | 2,549 | 9.7% (8.4 to 11.0) | 7.6% |
| 6 to 20 | 335 | 3,505 | 6.8% (5.8 to 7.8) | 6.9% |
| 21 to 50 | 128 | 4,282 | 5.0% (4.1 to 6.0) | 5.7% |
| over 50 | 54 | 4,197 | 6.1% (4.6 to 7.9) | 7.7% |

All of these people are new to the model, so it has not memorised anyone. I do not know the reason. It
matters for the headline number: if the test set has more people with few photos than fold 0, expect a
lower score.

## Are some labels wrong?

Probably a few, but not enough to explain the errors. I looked at two sets of misclassified crops:

| Set | Looked at | Label probably wrong | Borderline |
| --- | --- | --- | --- |
| Random errors | 96 | 1 | 0 |
| Most confident errors | 48 | 1 | 4 |

- The two clear ones are a `point` whose finger points up like `one`, and a `one` with the thumb fully out
  like `thumb_index`.
- The borderline ones are three `palm` or `stop` crops with half-spread fingers and one `one` with the thumb
  partly out.
- One more turned up on the peace / two_up sheet (32 crops): a `two_up` with clearly separated fingers.

This was one person's judgement on small pictures. It says nothing about wrong labels among crops the model
got right, which were not checked. No label was changed.

## Time per crop

Measured on 2,000 validation crops, from a 64x64 array in memory to a label, HOG included, on one thread.

| Way of running | ms per crop |
| --- | --- |
| One crop at a time | mean 10.0, median 9.4, 95th percentile 14.3 |
| All 2,000 in one batch | 9.3 (HOG 0.4, scaler and SVC 8.9) |

The SVC takes about 95% of the batch time, because it compares every crop with its stored support vectors.
Batching barely helps. Other jobs were running on the laptop, and an earlier run gave 9.4 and 8.8 ms, so read
these as "about 10 ms". Reading image files is not included.

## What this suggests for the next stories

1. **Separate `one` from `two_up`.** Fixing every error in this pair would raise accuracy from 0.931 to 0.947,
   more than any other pair could give.
2. **Check `rock` with the thumb out** after training on more data (B-8). More examples of it may help.
3. **Watch the prediction time in B-8.** More training crops normally mean more support vectors, so a slower
   and larger model.

## Limits

- Fold 0 was also used to compare features in earlier stories, so its score may be slightly optimistic.
- The groups overlap. Large boxes, photo edges and people with few photos may partly be the same crops, so
  these tables show where errors are, not what causes them.
- Padding is measured from the crop itself. Checked against the photo sizes of 500 crops, it reads about
  2 points too low, which does not change the picture.

## Gallery and privacy

The crops are photos of real people, some with faces, and this repository is public. **No crop is committed.**
The script writes the sheets to `outputs/trackB_evaluation/sheets/`, which git ignores, and refuses to run if
git could commit that folder:

- `errors_random_1.png`, `errors_random_2.png`: 96 random errors, the fair picture of what goes wrong
- `errors_confident.png`: the 48 errors the model was most sure about
- `pair_1.png` to `pair_4.png`: up to 32 errors from each of the four worst pairs
- `correct_examples.png`: four correct crops of every gesture, to compare with

## Run it again

For any saved model (about 2 to 3 minutes for this one):

```bash
python trackB/evaluate.py --model trackB/models/classifier.joblib --features hog8 \
    --name "final model" --charts docs/trackB
```

`--features` must name the blocks the model was trained on, joined with `+`. The script writes all the tables to
`outputs/trackB_evaluation/report.md` and replaces the old charts and sheets; the text on this page has to be
updated by hand. To rebuild the current model first, add `--fit-b6` and give `--model` a path outside
`trackB/models/`.

The final model must not be trained on fold-0 people before this evaluation. The script cannot detect that from a
saved model, and the scores would be too high.
