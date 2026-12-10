"""Final forecasting pipeline with persistence and training-free inference (lab 3)."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from .boosting import LightGBMGlobalModel
from .data import (
    StoreDataset,
    build_store_dataset,
    impute_closed_days,
    load_raw,
    trim_leading_zeros,
)
from .forecaster import Forecasts
from .models import SarimaModel, future_index
from .modern_forecaster import ModernSalesForecaster

logger = logging.getLogger(__name__)

METADATA_FILE = "metadata.json"
LGBM_FILE = "lightgbm.txt"
SARIMA_FILE = "sarima.json"


class FinalSalesForecaster(ModernSalesForecaster):
    """Production-ready forecaster combining the two best models: LightGBM + SARIMA.

    Supports full lifecycle: preprocessing, training, evaluation, saving/loading
    pre-trained model artifacts, and training-free inference on arbitrary
    datasets matching the course CSV schema.
    """

    def __init__(
        self,
        store_id: str = "STORE_2",
        data_dir: str | Path = "data",
        model_dir: str | Path | None = None,
        horizons: Mapping[str, int] | None = None,
        test_size: int | None = None,
        season_length: int = 7,
        trim_leading_zeros: bool = True,
        impute_closed_days: bool = True,
        train_window: int | None = None,
        sarima_kwargs: Mapping[str, Any] | None = None,
        lgbm_params: Mapping[str, Any] | None = None,
        lgbm_num_boost_round: int = 800,
        lgbm_early_stopping_rounds: int = 50,
        lgbm_val_size: int = 90,
        random_state: int = 42,
    ) -> None:
        self.sarima_kwargs = dict(sarima_kwargs or {})
        super().__init__(
            store_id=store_id,
            data_dir=data_dir,
            baseline_models={"sarima": lambda: SarimaModel(**self.sarima_kwargs)},
            horizons=horizons,
            test_size=test_size,
            season_length=season_length,
            trim_leading_zeros=trim_leading_zeros,
            impute_closed_days=impute_closed_days,
            train_window=train_window,
            lgbm_params=lgbm_params,
            lgbm_num_boost_round=lgbm_num_boost_round,
            lgbm_early_stopping_rounds=lgbm_early_stopping_rounds,
            lgbm_val_size=lgbm_val_size,
            random_state=random_state,
        )
        self._sarima_item_means: dict[str, float] = {}
        if model_dir is not None:
            self.load_models(model_dir)

    def fit(self, train_end: pd.Timestamp | None = None) -> "FinalSalesForecaster":
        """Fit LightGBM and SARIMA on the training split."""
        super().fit(train_end)
        self._sarima_item_means = {
            item: float(self.train_[item].mean()) for item in self.train_.columns
        }
        return self

    def _require_models(self) -> tuple[LightGBMGlobalModel, dict[str, SarimaModel]]:
        if (
            self.lgbm_ is None
            or not self.lgbm_.is_fitted
            or not self.fitted_models_
            or "sarima" not in self.fitted_models_
        ):
            raise RuntimeError("call fit() or load_models() first")
        return self.lgbm_, self.fitted_models_["sarima"]

    def save(self, path: str | Path) -> Path:
        """Persist trained LightGBM and SARIMA models and config to ``path``."""
        lgbm, sarima_models = self._require_models()
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)

        lgbm_state = lgbm.to_state()
        model_str = lgbm_state.pop("model_str")
        (target / LGBM_FILE).write_text(model_str, encoding="utf-8")

        sarima_payload = {
            "models": {
                item: model.to_state() for item, model in sarima_models.items()
            },
            "item_means": dict(self._sarima_item_means),
        }
        (target / SARIMA_FILE).write_text(
            json.dumps(sarima_payload, indent=2), encoding="utf-8"
        )

        metadata = {
            "store_id": self.store_id,
            "horizons": dict(self.horizons),
            "test_size": self.test_size,
            "season_length": self.season_length,
            "trim_leading_zeros": self.trim_leading_zeros,
            "impute_closed_days": self.impute_closed_days,
            "train_window": self.train_window,
            "lgbm_meta": lgbm_state,
        }
        (target / METADATA_FILE).write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        logger.info("saved models to %s", target)
        return target

    def load_models(self, path: str | Path) -> "FinalSalesForecaster":
        """Load pre-trained LightGBM and SARIMA models from ``path``."""
        source = Path(path)
        for filename in (METADATA_FILE, LGBM_FILE, SARIMA_FILE):
            if not (source / filename).is_file():
                raise FileNotFoundError(f"missing artifact {source / filename}")

        metadata = json.loads((source / METADATA_FILE).read_text(encoding="utf-8"))
        model_str = (source / LGBM_FILE).read_text(encoding="utf-8")
        sarima_payload = json.loads((source / SARIMA_FILE).read_text(encoding="utf-8"))

        self.store_id = str(metadata["store_id"])
        self.horizons = {k: int(v) for k, v in metadata["horizons"].items()}
        self.test_size = int(metadata["test_size"])
        self.season_length = int(metadata["season_length"])
        self.trim_leading_zeros = bool(metadata["trim_leading_zeros"])
        self.impute_closed_days = bool(metadata["impute_closed_days"])
        self.train_window = metadata["train_window"]

        lgbm_state = {**metadata["lgbm_meta"], "model_str": model_str}
        self.lgbm_ = LightGBMGlobalModel.from_state(lgbm_state)
        self.fitted_models_ = {
            "sarima": {
                item: SarimaModel.from_state(state)
                for item, state in sarima_payload["models"].items()
            }
        }
        self._sarima_item_means = {
            item: float(val)
            for item, val in sarima_payload.get("item_means", {}).items()
        }
        logger.info("loaded models from %s (%s)", source, self.store_id)
        return self

    @classmethod
    def load(
        cls, path: str | Path, data_dir: str | Path = "data"
    ) -> "FinalSalesForecaster":
        """Create an instance with pre-trained models loaded from ``path``."""
        return cls(data_dir=data_dir, model_dir=path)

    def _prepare_history_matrix(
        self, sales: pd.DataFrame, is_closed: pd.Series
    ) -> pd.DataFrame:
        prepared = sales.astype(float).copy()
        if self.impute_closed_days:
            for item in prepared.columns:
                prepared[item] = impute_closed_days(prepared[item], is_closed)
        if self.train_window is not None:
            prepared = prepared.iloc[-self.train_window:]
        prepared.index.freq = "D"
        return prepared

    def _prepare_sarima_series(
        self, series: pd.Series, is_closed: pd.Series
    ) -> pd.Series:
        result = series.astype(float)
        if self.impute_closed_days:
            result = impute_closed_days(result, is_closed)
        if self.trim_leading_zeros:
            result = trim_leading_zeros(result)
        if self.train_window is not None:
            result = result.iloc[-self.train_window:]
        result = result.copy()
        result.index.freq = "D"
        return result

    def _select_sarima_model(
        self, item: str, y: pd.Series, sarima_models: Mapping[str, SarimaModel]
    ) -> SarimaModel:
        if item in sarima_models:
            return sarima_models[item]
        candidates = [
            (name, model)
            for name, model in sarima_models.items()
            if model._params is not None
        ]
        if not candidates:
            return next(iter(sarima_models.values()))
        target_mean = float(y.mean())
        best_name, best_model = min(
            candidates,
            key=lambda pair: abs(
                self._sarima_item_means.get(pair[0], 0.0) - target_mean
            ),
        )
        logger.info("using fallback SARIMA params from %s for %s", best_name, item)
        return best_model

    def _build_future_frames(
        self,
        dataset: StoreDataset,
        history_end: pd.Timestamp,
        horizon: int,
        exog_columns: list[str],
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        history_index = dataset.sales.loc[:history_end].index
        index = future_index(history_index, horizon)

        future_exog = dataset.exog.reindex(index)
        for col in exog_columns:
            if col not in future_exog.columns:
                future_exog[col] = 0.0
        future_exog = future_exog[exog_columns]
        missing_exog = future_exog.isna().any(axis=1)
        if missing_exog.any():
            future_exog.loc[missing_exog] = 0.0
            if "is_closed" in future_exog.columns:
                christmas = index.strftime("%m-%d") == "12-25"
                future_exog.loc[missing_exog & christmas, "is_closed"] = 1.0

        future_prices = dataset.prices.reindex(index)
        if future_prices.isna().any().any():
            last_prices = dataset.prices.loc[:history_end].ffill().iloc[-1]
            future_prices = future_prices.ffill().fillna(last_prices)

        return future_exog.astype(float), future_prices.astype(float)

    def _postprocess_with_exog(
        self, forecast: pd.DataFrame, future_exog: pd.DataFrame
    ) -> pd.DataFrame:
        forecast = forecast.clip(lower=0.0)
        if self.impute_closed_days and "is_closed" in future_exog.columns:
            closed = future_exog["is_closed"].reindex(forecast.index)
            forecast.loc[closed.fillna(0).astype(bool)] = 0.0
        return forecast

    def _predict_from_dataset(
        self, dataset: StoreDataset, history_end: pd.Timestamp, horizon: int
    ) -> Forecasts:
        lgbm, sarima_models = self._require_models()
        history_sales = dataset.sales.loc[:history_end]
        is_closed = dataset.exog["is_closed"]
        prepared = self._prepare_history_matrix(history_sales, is_closed)
        future_exog, future_prices = self._build_future_frames(
            dataset, history_end, horizon, lgbm.exog_columns_
        )

        lgbm_forecast = lgbm.predict(
            horizon, future_exog, future_prices, history=prepared
        )
        lgbm_forecast = self._postprocess_with_exog(lgbm_forecast, future_exog)

        sarima_cols = {}
        for item in history_sales.columns:
            y = self._prepare_sarima_series(history_sales[item], is_closed)
            model = self._select_sarima_model(item, y, sarima_models)
            sarima_cols[item] = model.predict_from_history(y, horizon)
        sarima_forecast = pd.DataFrame(sarima_cols, index=future_exog.index)
        sarima_forecast.index.freq = "D"
        sarima_forecast = self._postprocess_with_exog(sarima_forecast, future_exog)

        return {"lightgbm": lgbm_forecast, "sarima": sarima_forecast}

    def infer(self, train_end: pd.Timestamp | None = None) -> "FinalSalesForecaster":
        """Run loaded models on ``self.dataset`` without retraining."""
        self._require_models()
        dataset = self._require_dataset()
        self.train_, self.test_ = self.split(train_end)
        self.forecasts_ = self._predict_from_dataset(
            dataset, self.train_.index[-1], self.test_size
        )
        return self

    @staticmethod
    def _load_external_dataset(
        data_dir: str | Path, store_id: str
    ) -> tuple[StoreDataset, pd.Timestamp]:
        raw = load_raw(data_dir)
        dataset = build_store_dataset(raw, store_id)
        store_sales = raw.sales.loc[raw.sales["store_id"] == store_id]
        date_of_id = raw.calendar.set_index("date_id")["date"]
        last_sales_date = pd.Timestamp(date_of_id.loc[store_sales["date_id"].max()])
        return dataset, last_sales_date

    def _resolve_horizon(self, horizon: int | str) -> int:
        days = self.horizons[horizon] if isinstance(horizon, str) else int(horizon)
        if days < 1:
            raise ValueError("horizon must be >= 1")
        return days

    def _resolve_history_end(
        self,
        dataset: StoreDataset,
        last_sales_date: pd.Timestamp,
        cutoff: pd.Timestamp | str | None,
    ) -> pd.Timestamp:
        observed = dataset.sales.loc[:last_sales_date]
        if cutoff is None:
            return last_sales_date
        if cutoff == "holdout":
            if len(observed) <= self.test_size:
                raise ValueError("dataset is too short for holdout split")
            return observed.index[-self.test_size - 1]
        ts = pd.Timestamp(cutoff)
        if ts not in observed.index:
            raise ValueError(f"cutoff {ts.date()} is not in observed sales dates")
        return ts

    def predict_dataset(
        self,
        data_dir: str | Path,
        horizon: int | str = "quarter",
        store_id: str | None = None,
        cutoff: pd.Timestamp | str | None = None,
    ) -> Forecasts:
        """Forecast on an arbitrary dataset directory without retraining."""
        self._require_models()
        days = self._resolve_horizon(horizon)
        target_store = store_id or self.store_id
        dataset, last_sales_date = self._load_external_dataset(data_dir, target_store)
        history_end = self._resolve_history_end(dataset, last_sales_date, cutoff)
        return self._predict_from_dataset(dataset, history_end, days)

    def evaluate_dataset(
        self,
        data_dir: str | Path,
        store_id: str | None = None,
        cutoff: pd.Timestamp | str | None = "holdout",
    ) -> tuple[pd.DataFrame, pd.DataFrame, Forecasts]:
        """Evaluate pre-trained models on an arbitrary dataset without retraining."""
        self._require_models()
        target_store = store_id or self.store_id
        dataset, last_sales_date = self._load_external_dataset(data_dir, target_store)
        observed = dataset.sales.loc[:last_sales_date]
        history_end = self._resolve_history_end(
            dataset, last_sales_date, cutoff or "holdout"
        )
        pos = int(observed.index.get_indexer([history_end])[0]) + 1
        if pos + self.test_size > len(observed):
            raise ValueError(
                "not enough actual observations after cutoff for evaluation"
            )
        train = observed.iloc[:pos]
        test = observed.iloc[pos:pos + self.test_size]
        forecasts = self._predict_from_dataset(dataset, history_end, self.test_size)
        per_item, total = self._evaluate_split(train, test, forecasts)
        return per_item, total, forecasts
