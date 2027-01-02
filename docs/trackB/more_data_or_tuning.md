# More data or more tuning? (story B-8)

**More data pays off more, and using both is best.** Going from 10,000 to 66,000 training crops raises fold-0
macro-F1 by 0.0262. Tuning at 10,000 crops raises it by 0.0117 and costs about eight times as much CPU time.
Both together give **0.9650**, up from 0.9311.

![Learning curves](learning_curve.png)

## What was compared

- **Model:** StandardScaler and RBF SVC on HOG 8x8 values. "Untuned" is C=1, gamma=scale, no PCA (B-2, B-6).
  "Tuned" is PCA 150, C=10, gamma=2/1764 (B-7).
- **Training crops:** 10,000, 20,000, 40,000 and 66,000. Each set contains the smaller ones.
- **66,000, not 80,000:** the story asks for 80,000 crops. Holding out the people of fold 0 leaves 66,000, and
  training on validation people would make the score meaningless.
- **Score:** macro-F1 on the 16,500 crops of fold 0, whose people are in no training set.
- **Training score:** macro-F1 on 5,000 crops that every model was trained on.

## Results

| Settings | Training crops | Fold-0 macro-F1 | Training macro-F1 | Gap | Predict, ms per crop |
| --- | --- | --- | --- | --- | --- |
| Untuned (baseline) | 10,000 | 0.9311 | 0.9810 | 0.050 | 7.5 |
| Untuned | 20,000 | 0.9434 | 0.9817 | 0.038 | 9.9 |
| Untuned | 40,000 | 0.9528 | 0.9808 | 0.028 | 15.6 |
| Untuned | 66,000 | 0.9573 | 0.9832 | 0.026 | 24.8 |
| Tuned | 10,000 | 0.9428 | 1.0000 | 0.057 | 0.6 |
| Tuned | 20,000 | 0.9520 | 1.0000 | 0.048 | 0.7 |
| Tuned | 40,000 | 0.9602 | 1.0000 | 0.040 | 1.2 |
| **Tuned** | **66,000** | **0.9650** | 0.9998 | 0.035 | 1.6 |

The scores for 10,000 (both), 20,000 and 40,000 untuned crops equal the ones logged earlier by B-3, B-7 and B-9.

**How sure are the gains?** The ranges below come from redrawing the validation people 300 times.

| Change | Gain | 95% range |
| --- | --- | --- |
| Tuning at 10,000 crops | +0.0117 | 0.0090 to 0.0146 |
| 10,000 to 20,000 crops, untuned | +0.0123 | 0.0101 to 0.0142 |
| 10,000 to 66,000 crops, untuned | +0.0262 | 0.0232 to 0.0297 |
| Both, at 40,000 crops | +0.0291 | 0.0254 to 0.0332 |
| Both, at 66,000 crops | +0.0339 | 0.0299 to 0.0381 |
| Tuning at 66,000 crops | +0.0077 | 0.0055 to 0.0100 |

Doubling the data to 20,000 crops is worth the same as tuning: the difference is 0.0005, range -0.0018 to 0.0031.

## Gain per CPU-hour

The extra cost over the baseline is the time to prepare the added crops (2.2 ms each: read the photo, cut,
HOG), the change in fitting time, and for tuned models the whole B-7 search (4,619 CPU seconds).

| Change from the baseline | Gain | Extra CPU-hours | Gain per CPU-hour |
| --- | --- | --- | --- |
| 20,000 crops | +0.0123 | 0.021 | 0.60 |
| 40,000 crops | +0.0217 | 0.073 | 0.30 |
| 66,000 crops | +0.0262 | 0.152 | 0.17 |
| Tuning at 10,000 | +0.0117 | 1.276 | 0.009 |
| Both at 40,000 | +0.0291 | 1.306 | 0.022 |
| Both at 66,000 | +0.0339 | 1.353 | 0.025 |

- **More data wins on cost**, by about 19 times at 66,000 crops. The crops were already labelled. If people had to
  label new ones, that cost would matter far more than CPU time.
- **Each step of data gives less per hour.** These are averages, so 0.60 does not mean that one hour would add 0.60.
- **The search is paid once; prediction time is paid for every crop.** At 66,000 crops the tuned model predicts
  about 15 times faster, mainly because PCA leaves 150 values instead of 1,764.

## Conclusion in terms of bias and variance

**Our main problem is variance.** Every model scores far better on crops it has seen than on new people.

- **More data lowers variance.** For the untuned model the training score stays near 0.98 while the fold-0 score
  climbs, so the gap falls from 0.050 to 0.026. With more people in training, the model depends less on the
  hands it happened to see.
- **Tuning mainly lowers bias.** With C=10 the model fits its training crops almost perfectly (0.98 to 1.00), and the
  gap does not shrink. New people still gain, so the extra flexibility captures real differences between
  gestures. PCA probably helps to keep variance in check by dropping small, noisy directions.
- **That is why the two add up.** They work on different parts of the error. They overlap a little: 0.0262 and
  0.0117 would add up to 0.0379, and together they give 0.0339.
- **What next?** The tuned curve still rises at 66,000 crops (+0.0048 from 40,000), so more people would probably
  still help. More flexibility would not, because the training score is already 1.00.

## Limits

- **The settings were tuned on 10,000 crops.** With more data the best C and gamma could be different.
- **A training score near 1.00 is normal for an RBF SVC with a large C.** The gap shows the direction of the
  change, not an exact amount of variance.
- **One training sample per size.** The ranges cover the choice of validation people, not of training crops.
- **Fold 0 has been used in several stories**, so small differences on it should not be trusted.
- **CPU times are approximate, and probably too high.** Four models were trained at the same time. In story B-10
  the same tuned fit on 66,000 crops took 34 CPU seconds, not 158. The B-7 search also shared the laptop. The
  conclusion does not depend on this: if the search had needed only a fifth of its CPU time, tuning would gain
  about 0.05 per CPU-hour, still well below the 0.17 of 66,000 crops.

## Run it again

```bash
python trackB/data_vs_tuning.py --photos data/photos/train --cache cache --chart docs/trackB/learning_curve.png
```

Set `OMP_NUM_THREADS=1` first. It takes about 20 minutes with 4 processes.
