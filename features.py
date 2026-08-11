"""Продакшен-инференс: загрузка model.joblib и предсказание отмены брони.

Классы трансформеров и CatBoostEvalMetricIr нужны для unpickle пайплайна.
На проде CatBoostEvalMetricIr — заглушка: evaluate при predict не вызывается.
Категории sales_channel / meal_plan / room_type обрабатываются нативно моделями.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

DEFAULT_ARTIFACT_PATH = "model.joblib"
CAT_FEATURES = ["sales_channel", "meal_plan", "room_type"]


class FixDataTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["adult_count"] = X["adult_count"].mask(
            X["adult_count"] >= 100,
            X["adult_count"] // 100,
        )
        X["meal_plan"] = X["meal_plan"].replace("не выбрант", "не выбран")
        X["previous_cancellations"] = X["previous_cancellations"].where(
            X["returning_customer"], 0
        )
        X["booking_date"] = pd.to_datetime(X["booking_date"])
        for col in CAT_FEATURES:
            X[col] = X[col].astype("category")
        for col in ["returning_customer", "parking_included"]:
            X[col] = X[col].astype("int8")
        return X

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return self.feature_names_in_


class BookingFeaturesTransformer(BaseEstimator, TransformerMixin):
    NEW_FEATURES = [
        "booking_year",
        "booking_date_sin",
        "booking_date_cos",
        "total_nights",
        "client_cancel_rate",
        "total_guests",
    ]

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = X.copy()
        booking_date = pd.to_datetime(X["booking_date"])
        X["booking_year"] = booking_date.dt.year
        day_of_year = booking_date.dt.dayofyear
        X["booking_date_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
        X["booking_date_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
        X["total_nights"] = X["weekday_nights"] + X["weekend_nights"]
        history_total = X["previous_cancellations"] + X["previous_no_shows"]
        X["client_cancel_rate"] = (
            X["previous_cancellations"] / history_total
        ).where(history_total > 0, 0.0)
        X["total_guests"] = X["adult_count"] + X["child_count"]
        for col in CAT_FEATURES:
            if col in X.columns:
                X[col] = X[col].astype("category")
        return X

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = self.feature_names_in_
        return np.concatenate([input_features, self.NEW_FEATURES])


class DropColumns(BaseEstimator, TransformerMixin):
    """Удаляет служебные колонки, сохраняя dtype (в т.ч. category)."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        return X.drop(columns=list(self.columns or []), errors="ignore")

    def get_feature_names_out(self, input_features=None):
        cols = (
            self.feature_names_in_
            if input_features is None
            else np.asarray(input_features)
        )
        drop = set(self.columns or [])
        return np.asarray([c for c in cols if c not in drop], dtype=object)


class CatBoostEvalMetricIr:
    """Заглушка для unpickle. На проде evaluate не вызывается."""

    def get_final_error(self, error, weight):
        return error

    def is_max_optimal(self):
        return True

    def evaluate(self, approxes, target, weight):
        return 0.0, 0

    def __deepcopy__(self, memo):
        return self


def load_artifact(path: str = DEFAULT_ARTIFACT_PATH) -> dict:
    """Загрузить полный артефакт (model, threshold, metadata, ...)."""
    return joblib.load(path)


def load_model(path: str = DEFAULT_ARTIFACT_PATH):
    """Загрузить готовый к инференсу estimator."""
    return load_artifact(path)["model"]


def predict_cancellation(model, X: pd.DataFrame) -> pd.DataFrame:
    """Прод-инференс: сырые признаки брони → вероятность и класс отмены.

    ``X`` — DataFrame в схеме hotel_bookings **без** целевой колонки
    ``booking_status``. Препроцессинг и порог уже внутри ``model``.
    """
    proba = model.predict_proba(X)[:, 1]
    pred = model.predict(X)
    return pd.DataFrame(
        {
            "cancel_proba": proba,
            "cancel_pred": pred.astype(int),
        },
        index=X.index,
    )
