"""Shared code for both tracks and the pipeline."""

SEED = 42  # random_state for every split, model and sampler (story F-4).
# check_rules catches wrong literal seeds; reviewers check for a missing random_state.
