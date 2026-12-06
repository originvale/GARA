"""Forest settings for the submitted manuscript and its revision."""
from __future__ import annotations

PAPER_SEED = 20260829
REVISION_PROFILE = "revision"
SUBMITTED_PROFILE = "submitted"
FOREST_PROFILES = {
    REVISION_PROFILE: {"max_features": 0.5, "min_samples_leaf": 5},
    SUBMITTED_PROFILE: {"max_features": 1.0, "min_samples_leaf": 10},
}


def forest_parameters(profile: str, seed: int, n_jobs: int) -> dict:
    if profile not in FOREST_PROFILES:
        raise ValueError(f"unknown forest profile {profile!r}; choose from {', '.join(FOREST_PROFILES)}")
    return {
        "n_estimators": 350,
        "bootstrap": False,
        "random_state": seed,
        "n_jobs": n_jobs,
        **FOREST_PROFILES[profile],
    }
