# Saved person-independent split (story F-2)

`person_split.csv` has one row per image: `image_id, user_id, fold`. It is made once with
seed 42 and 5 person-grouped, class-stratified folds; **fold 0 is the validation set**.
Both tracks read this file, so they train and validate on exactly the same people:

```python
from common.data import load_course_csv
from common.split import train_val, saved_folds

df = load_course_csv("data/train.csv")
train, val = train_val(df)  # fold 0 is validation
for train_idx, val_idx in saved_folds(df):  # person-grouped cross-validation
    ...
```

Regenerate only if the annotations change, then commit the new file:

```bash
python scripts/make_split.py --annotations data/train.csv
```
