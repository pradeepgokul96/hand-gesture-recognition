# Hand Gesture Detection and Recognition (HaGRID v2)

Classical computer vision and machine learning (no deep learning, no pretrained models) for two tasks:

- **Track A, hand detection:** full photo → one bounding box per hand (metric: mean IoU)
- **Track B, gesture classification:** hand crop → one of 15 gestures (metric: macro-F1)
- **Optional pipeline:** full photo → gesture (+10 extra credit)

## Repository layout

```
common/        shared code every track must use
  data.py      annotation loading, 15 class names
  split.py     person-independent train/validation split and grouped CV folds
  metrics.py   IoU, mean IoU, IoU share at a threshold, macro-F1
  crops.py     make_crop(): the one crop function for training and prediction
trackA/        detector: features, training, predict.py, models/
trackB/        classifier: features, training, predict.py, models/
pipeline/      optional end-to-end predict.py
tests/         pytest suite run on every pull request
scripts/       check_rules.py (course-rule check), setup_github.py (one-time GitHub setup)
planning/      user_stories.yml (backlog) and team.yml (roles → GitHub usernames)
experiments/   log.csv, one row per experiment
```

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest
```

Put the dataset in `data/` (git-ignored). Read [CONTRIBUTING.md](CONTRIBUTING.md) before taking your first story.

## Reproducing predictions (for the evaluators)

```bash
pip install -r requirements.txt
python trackA/predict.py --input <full images folder> --output trackA_submission.csv
python trackB/predict.py --input <hand crops folder>  --output trackB_submission.csv
```

Both scripts load the saved models in `trackA/models/` and `trackB/models/` and do all preprocessing themselves.

## Team

| Role | Member | Responsibility |
| --- | --- | --- |
| A1 | | Detector lead |
| A2 | | Detector improvements and analysis |
| B1 | | Classifier lead |
| B2 | | Experiments and integration |
| M5 | | Infra, evaluation and slides |
