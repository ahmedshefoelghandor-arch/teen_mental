

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

SOCIAL_MAP = {"low": 1, "medium": 2, "high": 3}


class FeatureEngineer(BaseEstimator, TransformerMixin):
  

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        # حوّل low/medium/high إلى أرقام (يعمل بغض النظر عن نوع العمود:
        # object أو StringDtype الجديد في pandas). القيم الرقمية الجاهزة
        # (لو كانت محوّلة مسبقًا) تُحفظ كما هي عبر fillna.
        mapped = X["social_interaction_level"].map(SOCIAL_MAP)
        X["social_interaction_level"] = mapped.fillna(X["social_interaction_level"])
        X["social_interaction_level"] = pd.to_numeric(
            X["social_interaction_level"], errors="coerce"
        )

        X["social_daily"] = (
            X["social_interaction_level"] * X["daily_social_media_hours"]
        )
        X["screen_time_"] = X["sleep_hours"] - X["screen_time_before_sleep"]

        return X
