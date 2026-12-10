"""Training-free CLI inference for pre-trained retail sales models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sales_forecast import FinalSalesForecaster  # noqa: E402


def _forecasts_to_long(forecasts: dict[str, pd.DataFrame], days: int) -> pd.DataFrame:
    frames = []
    for model_name, frame in forecasts.items():
        sliced = frame.iloc[:days]
        long = (
            sliced.stack()
            .rename(model_name)
            .rename_axis(["date", "item_id"])
            .to_frame()
        )
        frames.append(long)
    merged = pd.concat(frames, axis=1).reset_index()
    merged["date"] = merged["date"].dt.strftime("%Y-%m-%d")
    return merged


def _save_horizons(
    forecasts: dict[str, pd.DataFrame],
    horizons: dict[str, int],
    requested: str,
    output_dir: Path,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = list(horizons) if requested == "all" else [requested]
    saved = []
    for label in labels:
        days = horizons[label]
        table = _forecasts_to_long(forecasts, days)
        out_path = output_dir / f"forecast_{label}.csv"
        table.to_csv(out_path, index=False)
        saved.append(out_path)
    return saved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run training-free sales inference using saved models."
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Directory with shop_sales.csv, shop_sales_dates.csv, "
        "shop_sales_prices.csv",
    )
    parser.add_argument(
        "--model-dir",
        default="models/store_2",
        help="Directory containing saved pre-trained models",
    )
    parser.add_argument(
        "--store-id",
        default=None,
        help="Target store ID (defaults to store_id stored in model metadata)",
    )
    parser.add_argument(
        "--horizon",
        choices=("week", "month", "quarter", "all"),
        default="all",
        help="Forecast horizon to export",
    )
    parser.add_argument(
        "--mode",
        choices=("future", "evaluate"),
        default="future",
        help="'future' forecasts beyond observed sales; "
        "'evaluate' scores on holdout without retraining",
    )
    parser.add_argument(
        "--cutoff",
        default=None,
        help="Optional history cutoff date YYYY-MM-DD",
    )
    parser.add_argument(
        "--output-dir",
        default="predictions",
        help="Directory where forecast CSV files are written",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    forecaster = FinalSalesForecaster(model_dir=args.model_dir)
    output_dir = Path(args.output_dir)

    if args.mode == "evaluate":
        _, total, forecasts = forecaster.evaluate_dataset(
            args.data_dir,
            store_id=args.store_id,
            cutoff=args.cutoff or "holdout",
        )
        saved = _save_horizons(
            forecasts, forecaster.horizons, args.horizon, output_dir
        )
        for metric in ("wape", "mase", "mae", "rmse"):
            pivot = total.pivot(index="model", columns="horizon", values=metric)[
                list(forecaster.horizons)
            ]
            print(f"\n{metric.upper()}:")
            print(pivot.round(4).to_string())
    else:
        max_horizon = (
            max(forecaster.horizons.values())
            if args.horizon == "all"
            else forecaster.horizons[args.horizon]
        )
        forecasts = forecaster.predict_dataset(
            args.data_dir,
            horizon=max_horizon,
            store_id=args.store_id,
            cutoff=args.cutoff,
        )
        saved = _save_horizons(
            forecasts, forecaster.horizons, args.horizon, output_dir
        )

    first_frame = next(iter(forecasts.values()))
    print(
        f"\nStore: {args.store_id or forecaster.store_id} | "
        f"Forecast range: {first_frame.index[0].date()} .. "
        f"{first_frame.index[-1].date()} ({len(first_frame)} days)"
    )
    for path in saved:
        print(f"Saved: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
