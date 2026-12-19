Closes #

## What changed

<!-- One or two lines. -->

## Validation evidence

| Metric | Before | After |
| --- | --- | --- |
| <!-- mean IoU or macro-F1 on the person-independent validation split --> | | |
| Time per image (ms) | | |

## Checklist

- [ ] Row added to `experiments/log.csv` (including if the change did not help)
- [ ] Classical CV / ML only: no neural networks, pretrained models or external vision APIs
- [ ] Uses `common/split.py` and `common/metrics.py` (no private split or metric code)
- [ ] `ruff check .`, `ruff format .` and `pytest` pass locally
- [ ] If `predict.py` or a model changed: ran it on sample inputs and the CSV format is unchanged
- [ ] The reviewer from the other track can explain this change (viva readiness)
