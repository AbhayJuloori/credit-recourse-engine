"""Deterministic scoring fixtures for API tests and the latency benchmark."""

from contextlib import asynccontextmanager
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from backend.ml.grey_zone import GreyZonePredictor

APPLICANT = {
    "AMT_INCOME_TOTAL": 100000,
    "AMT_CREDIT": 400000,
    "AMT_ANNUITY": 20000,
    "DAYS_BIRTH": -12000,
    "DAYS_EMPLOYED": -1800,
    "CNT_FAM_MEMBERS": 2,
    "EXT_SOURCE_2": 0.5,
}
FEATURE = "EXT_SOURCE_2"


class FixtureCounterfactuals:
    """Supply fixed candidates so timing is independent of DiCE search."""

    def generate(self, instance, num_cfs, desired_class):
        original = float(instance[FEATURE].iloc[0])
        return [
            {
                "changes": [{"feature": FEATURE, "original": original,
                             "cf": value, "delta": value - original}],
                "cf_row": {FEATURE: value},
            }
            for value in (0.9, 0.6, 0.8, 0.7)
        ]


@asynccontextmanager
async def fixture_lifespan(app):
    training = pd.DataFrame({FEATURE: [0.0, 0.2, 0.8, 1.0]})
    model = LogisticRegression().fit(training, [1, 1, 0, 0])
    calibration = pd.DataFrame({FEATURE: np.linspace(0, 1, 40)})
    conformal = GreyZonePredictor()
    conformal.calibrate(model, calibration, pd.Series([0, 1] * 20))
    app.state.classifier = SimpleNamespace(model=model)
    app.state.grey_zone = conformal
    app.state.cf_generator = FixtureCounterfactuals()
    app.state.feature_names = [FEATURE]
    app.state.feature_stats = {"median": {FEATURE: 0.5}, "std": {FEATURE: 0.2}}
    app.state.label_encoders = {}
    yield
