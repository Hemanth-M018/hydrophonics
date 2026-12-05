"""Model definitions for transparent tabular regression baselines."""

from __future__ import annotations

from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline


def build_regression_models(random_seed: int) -> dict[str, object]:
    """Create unfitted pipelines; fit-time imputation uses training rows only."""
    return {
        "Linear regression": make_pipeline(SimpleImputer(strategy="median"), LinearRegression()),
        "Random forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(
                n_estimators=200,
                random_state=random_seed,
                min_samples_leaf=2,
                n_jobs=1,
            ),
        ),
    }


def build_classification_models(random_seed: int) -> dict[str, object]:
    """Create unfitted classifiers with training-only median imputation."""
    return {
        "Logistic regression": make_pipeline(
            SimpleImputer(strategy="median"),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_seed),
        ),
        "Random forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=200,
                random_state=random_seed,
                min_samples_leaf=2,
                class_weight="balanced",
                n_jobs=1,
            ),
        ),
    }
