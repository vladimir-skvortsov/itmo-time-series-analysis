import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

from conftest import ITEMS, OTHER_STORE, STORE  # noqa: E402
from sales_forecast import FinalSalesForecaster  # noqa: E402
from sales_forecast.boosting import LightGBMGlobalModel  # noqa: E402
from sales_forecast.metrics import METRIC_NAMES  # noqa: E402
from sales_forecast.models import SarimaModel, future_index  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "predict", Path(__file__).resolve().parent.parent / "predict.py"
)
predict_cli = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(predict_cli)

SHORT_HORIZONS = {"week": 7, "month": 30}
FAST_SARIMA = {"order": (1, 0, 0), "seasonal_order": (0, 1, 0)}


def make_final(data_dir, **kwargs) -> FinalSalesForecaster:
    defaults = dict(
        horizons=SHORT_HORIZONS,
        sarima_kwargs=FAST_SARIMA,
        lgbm_num_boost_round=40,
        lgbm_early_stopping_rounds=10,
        lgbm_val_size=40,
    )
    defaults.update(kwargs)
    forecaster = FinalSalesForecaster(STORE, data_dir=data_dir, **defaults)
    forecaster.load_data()
    return forecaster


@pytest.fixture(scope="module")
def fitted(data_dir) -> FinalSalesForecaster:
    return make_final(data_dir).fit()


def test_model_names_are_lightgbm_and_sarima(fitted):
    assert fitted.model_names == ["lightgbm", "sarima"]
    assert set(fitted.forecasts_) == {"lightgbm", "sarima"}


def test_sarima_state_roundtrip_and_history_inference(weekly_series):
    model = SarimaModel(order=(1, 0, 1), seasonal_order=(0, 1, 0)).fit(weekly_series)
    expected = model.predict(14)

    restored = SarimaModel.from_state(json.loads(json.dumps(model.to_state())))
    assert restored.is_fitted
    actual = restored.predict_from_history(weekly_series, 14)
    pd.testing.assert_series_equal(actual, expected, atol=1e-10)

    with pytest.raises(RuntimeError, match="predict_from_history"):
        restored.predict(7)

    shifted = weekly_series.copy()
    shifted.index = pd.date_range("2022-01-01", periods=len(shifted), freq="D")
    shifted_pred = restored.predict_from_history(shifted, 7)
    assert shifted_pred.index.equals(future_index(shifted.index, 7))
    assert shifted_pred.notna().all()


def test_sarima_state_constant_series(weekly_series):
    constant = pd.Series(0.0, index=weekly_series.index)
    model = SarimaModel(**FAST_SARIMA).fit(constant)
    restored = SarimaModel.from_state(model.to_state())
    assert (restored.predict_from_history(constant, 7) == 0.0).all()
    pred_nonconst = restored.predict_from_history(weekly_series, 7)
    assert (pred_nonconst == weekly_series.iloc[-1]).all()


def test_lightgbm_state_roundtrip_and_external_history(data_dir):
    forecaster = make_final(data_dir).fit()
    lgbm = forecaster.lgbm_
    state = json.loads(json.dumps(lgbm.to_state()))
    restored = LightGBMGlobalModel.from_state(state)

    test_idx = forecaster.test_.index
    future_exog = forecaster.dataset.exog.reindex(test_idx)
    future_prices = forecaster.dataset.prices.reindex(test_idx)
    expected = lgbm.predict(len(test_idx), future_exog, future_prices)
    actual = restored.predict(
        len(test_idx), future_exog, future_prices, history=lgbm.history_
    )
    pd.testing.assert_frame_equal(actual, expected, atol=1e-6)

    with pytest.raises(RuntimeError, match="history"):
        restored.predict(len(test_idx), future_exog, future_prices)


def test_save_load_preserves_forecasts_and_metrics(fitted, data_dir, tmp_path):
    model_dir = fitted.save(tmp_path / "artifacts")
    assert (model_dir / "metadata.json").is_file()
    assert (model_dir / "lightgbm.txt").is_file()
    assert (model_dir / "sarima.json").is_file()

    loaded = FinalSalesForecaster.load(model_dir, data_dir=data_dir)
    loaded.load_data()
    loaded.infer()

    for name in ("lightgbm", "sarima"):
        pd.testing.assert_frame_equal(
            loaded.forecasts_[name], fitted.forecasts_[name], atol=1e-6
        )
    pd.testing.assert_frame_equal(
        loaded.evaluate_total(), fitted.evaluate_total(), atol=1e-6
    )
    assert isinstance(loaded.plot_forecast("S1_A", "week"), Axes)
    matplotlib.pyplot.close("all")


def test_constructor_auto_loads_models(fitted, data_dir, tmp_path):
    model_dir = fitted.save(tmp_path / "auto_models")
    auto = FinalSalesForecaster(model_dir=model_dir)
    per_item, total, forecasts = auto.evaluate_dataset(data_dir)
    assert set(total["model"]) == {"lightgbm", "sarima"}
    assert set(total["horizon"]) == set(SHORT_HORIZONS)
    assert set(METRIC_NAMES) <= set(total.columns)
    assert len(per_item) == len(ITEMS) * len(SHORT_HORIZONS) * 2
    for name in ("lightgbm", "sarima"):
        pd.testing.assert_frame_equal(
            forecasts[name], fitted.forecasts_[name], atol=1e-6
        )


def test_predict_dataset_beyond_calendar_end(fitted, data_dir, tmp_path):
    model_dir = fitted.save(tmp_path / "future_models")
    loaded = FinalSalesForecaster.load(model_dir)
    forecasts = loaded.predict_dataset(data_dir, horizon="month")
    last_date = fitted.dataset.sales.index[-1]
    expected_index = future_index(pd.DatetimeIndex([last_date], freq="D"), 30)
    for name in ("lightgbm", "sarima"):
        frame = forecasts[name]
        assert frame.shape == (30, len(ITEMS))
        assert frame.index.equals(expected_index)
        assert (frame >= 0).all().all()
        assert frame.notna().all().all()


def test_predict_dataset_with_future_calendar_only(fitted, raw_data, tmp_path):
    model_dir = fitted.save(tmp_path / "split_models")
    ext_dir = tmp_path / "future_cal_data"
    ext_dir.mkdir()
    cutoff_id = int(raw_data.calendar["date_id"].max()) - 30
    raw_data.sales.loc[raw_data.sales["date_id"] <= cutoff_id].to_csv(
        ext_dir / "shop_sales.csv", index=False
    )
    raw_data.calendar.to_csv(ext_dir / "shop_sales_dates.csv", index=False)
    raw_data.prices.to_csv(ext_dir / "shop_sales_prices.csv", index=False)

    loaded = FinalSalesForecaster.load(model_dir)
    forecasts = loaded.predict_dataset(ext_dir, horizon="month")
    for name in ("lightgbm", "sarima"):
        pd.testing.assert_frame_equal(
            forecasts[name], fitted.forecasts_[name], atol=1e-6
        )


def test_predict_dataset_unseen_store_without_retraining(fitted, data_dir, tmp_path):
    model_dir = fitted.save(tmp_path / "other_store_models")
    loaded = FinalSalesForecaster.load(model_dir)
    _, total, forecasts = loaded.evaluate_dataset(data_dir, store_id=OTHER_STORE)
    assert set(total["model"]) == {"lightgbm", "sarima"}
    for name in ("lightgbm", "sarima"):
        assert list(forecasts[name].columns) == ["S2_X"]
        assert (forecasts[name] >= 0).all().all()


def test_missing_artifact_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        FinalSalesForecaster.load(tmp_path)


def test_save_before_fit_raises(tmp_path):
    with pytest.raises(RuntimeError):
        FinalSalesForecaster(STORE).save(tmp_path / "empty")


def test_cli_future_and_evaluate(fitted, data_dir, tmp_path, capsys):
    model_dir = fitted.save(tmp_path / "cli_models")
    out_future = tmp_path / "out_future"
    rc = predict_cli.main(
        [
            "--data-dir",
            str(data_dir),
            "--model-dir",
            str(model_dir),
            "--horizon",
            "all",
            "--mode",
            "future",
            "--output-dir",
            str(out_future),
        ]
    )
    assert rc == 0
    week_csv = pd.read_csv(out_future / "forecast_week.csv")
    month_csv = pd.read_csv(out_future / "forecast_month.csv")
    assert set(week_csv.columns) == {"date", "item_id", "lightgbm", "sarima"}
    assert len(week_csv) == 7 * len(ITEMS)
    assert len(month_csv) == 30 * len(ITEMS)

    out_eval = tmp_path / "out_eval"
    rc_eval = predict_cli.main(
        [
            "--data-dir",
            str(data_dir),
            "--model-dir",
            str(model_dir),
            "--horizon",
            "week",
            "--mode",
            "evaluate",
            "--output-dir",
            str(out_eval),
        ]
    )
    assert rc_eval == 0
    captured = capsys.readouterr().out
    assert "WAPE:" in captured
    assert "MASE:" in captured
    assert (out_eval / "forecast_week.csv").is_file()


def test_predict_dataset_forces_dec25_zero_beyond_calendar(fitted, raw_data, tmp_path):
    model_dir = fitted.save(tmp_path / "xmas_models")
    ext_dir = tmp_path / "pre_xmas_data"
    ext_dir.mkdir()
    dec20 = pd.Timestamp("2019-12-20")
    cal = raw_data.calendar.loc[raw_data.calendar["date"] <= dec20]
    max_id = int(cal["date_id"].max())
    raw_data.sales.loc[raw_data.sales["date_id"] <= max_id].to_csv(
        ext_dir / "shop_sales.csv", index=False
    )
    cal.to_csv(ext_dir / "shop_sales_dates.csv", index=False)
    raw_data.prices.to_csv(ext_dir / "shop_sales_prices.csv", index=False)

    loaded = FinalSalesForecaster.load(model_dir)
    forecasts = loaded.predict_dataset(ext_dir, horizon="week")
    xmas = pd.Timestamp("2019-12-25")
    for name in ("lightgbm", "sarima"):
        assert xmas in forecasts[name].index
        assert (forecasts[name].loc[xmas] == 0.0).all()


def test_invalid_cutoff_raises(fitted, data_dir, tmp_path):
    model_dir = fitted.save(tmp_path / "cutoff_models")
    loaded = FinalSalesForecaster.load(model_dir)
    with pytest.raises(ValueError, match="cutoff"):
        loaded.predict_dataset(data_dir, horizon="week", cutoff="2099-01-01")
