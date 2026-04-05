"""Offline backtester for the current notebook submission pipeline."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ai_guild_app_26.notebook_pipeline import (
    TARGET_COLUMN,
    build_or_load_features,
    find_input_path,
    fit_prediction_bundle,
    load_training_summary,
    merge_targets_and_features,
)


@dataclass(frozen=True)
class FoldSpec:
    name: str
    train_start: str
    train_end: str
    valid_start: str
    valid_end: str


DEFAULT_FOLDS = [
    FoldSpec(
        name="jan_forward",
        train_start="2026-01-01",
        train_end="2026-01-10",
        valid_start="2026-01-11",
        valid_end="2026-01-20",
    ),
    FoldSpec(
        name="feb_forward",
        train_start="2026-02-01",
        train_end="2026-02-10",
        valid_start="2026-02-11",
        valid_end="2026-02-20",
    ),
    FoldSpec(
        name="march_holdout",
        train_start="2026-01-01",
        train_end="2026-02-20",
        valid_start="2026-03-01",
        valid_end="2026-03-11",
    ),
]
SCORED_PREDICTION_KEYS = [
    "global_mean",
    "vehicle_shift_mean",
    "lgb",
    "cat",
    "xgb",
    "ensemble",
    "ext_lgb",
    "hybrid_static",
    "stacked",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backtest the current notebook pipeline on forward-in-time folds."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Competition dataset directory. Defaults to local data/raw or /kaggle/input.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/backtests/notebook_improved_v3"),
        help="Directory for metrics, out-of-fold predictions, and cached features.",
    )
    parser.add_argument(
        "--feature-cache",
        type=Path,
        default=None,
        help="Optional parquet cache for aggregated features.",
    )
    parser.add_argument(
        "--refresh-features",
        action="store_true",
        help="Recompute aggregated telemetry features even if a cache exists.",
    )
    parser.add_argument(
        "--fold",
        action="append",
        choices=[fold.name for fold in DEFAULT_FOLDS],
        help="Limit execution to one or more named folds.",
    )
    return parser.parse_args()


def select_folds(fold_names: list[str] | None) -> list[FoldSpec]:
    if not fold_names:
        return DEFAULT_FOLDS
    selected = {name for name in fold_names}
    return [fold for fold in DEFAULT_FOLDS if fold.name in selected]


def fold_date_mask(series: pd.Series, start: str, end: str) -> pd.Series:
    start_date = pd.Timestamp(start).date()
    end_date = pd.Timestamp(end).date()
    return (series >= start_date) & (series <= end_date)


def rmse(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true_arr - y_pred_arr) ** 2)))


def run_backtest(
    labeled: pd.DataFrame,
    folds: list[FoldSpec],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []

    for fold in folds:
        train_mask = fold_date_mask(labeled["date"], fold.train_start, fold.train_end)
        valid_mask = fold_date_mask(labeled["date"], fold.valid_start, fold.valid_end)

        train_fold_all = labeled.loc[train_mask].copy()
        valid_fold_all = labeled.loc[valid_mask].copy()
        train_fold = train_fold_all.loc[train_fold_all["has_features"]].copy()
        valid_fold = valid_fold_all.loc[valid_fold_all["has_features"]].copy()

        if train_fold.empty:
            raise ValueError(f"Fold {fold.name} has no train rows after feature matching.")
        if valid_fold.empty:
            raise ValueError(f"Fold {fold.name} has no validation rows after feature matching.")

        predictions, _, _ = fit_prediction_bundle(train_fold, valid_fold)

        fold_predictions = valid_fold[
            ["vehicle", "date", "shift", TARGET_COLUMN, "has_features"]
        ].copy()
        fold_predictions["fold"] = fold.name
        for model_name in SCORED_PREDICTION_KEYS:
            if model_name not in predictions:
                continue
            values = predictions[model_name]
            fold_predictions[f"pred_{model_name}"] = values
            metrics_rows.append(
                {
                    "fold": fold.name,
                    "model": model_name,
                    "rmse": rmse(valid_fold[TARGET_COLUMN], values),
                    "train_rows": int(len(train_fold)),
                    "valid_rows_total": int(len(valid_fold_all)),
                    "valid_rows_scored": int(len(valid_fold)),
                    "valid_rows_missing_features": int((~valid_fold_all["has_features"]).sum()),
                    "train_rows_missing_features": int((~train_fold_all["has_features"]).sum()),
                }
            )

        prediction_frames.append(fold_predictions)

    predictions_df = pd.concat(prediction_frames, ignore_index=True)
    metrics_df = pd.DataFrame(metrics_rows)

    overall_rows: list[dict[str, object]] = []
    for pred_col in [col for col in predictions_df.columns if col.startswith("pred_")]:
        model_name = pred_col.removeprefix("pred_")
        overall_rows.append(
            {
                "fold": "overall",
                "model": model_name,
                "rmse": rmse(predictions_df[TARGET_COLUMN], predictions_df[pred_col]),
                "train_rows": np.nan,
                "valid_rows_total": int(len(predictions_df)),
                "valid_rows_scored": int(len(predictions_df)),
                "valid_rows_missing_features": int(
                    metrics_df["valid_rows_missing_features"].sum()
                ),
                "train_rows_missing_features": int(
                    metrics_df["train_rows_missing_features"].sum()
                ),
            }
        )

    metrics_df = pd.concat([metrics_df, pd.DataFrame(overall_rows)], ignore_index=True)
    return metrics_df, predictions_df


def main() -> None:
    args = parse_args()
    input_path = find_input_path(args.input_dir)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    feature_cache = args.feature_cache
    if feature_cache is None:
        feature_cache = output_dir / "aggregated_notebook_features.parquet"

    folds = select_folds(args.fold)
    print(f"Using input data from: {input_path.resolve()}")
    print(f"Selected folds: {', '.join(fold.name for fold in folds)}")

    targets = load_training_summary(input_path)
    features = build_or_load_features(input_path, feature_cache, args.refresh_features)
    labeled = merge_targets_and_features(targets, features)

    missing_rows = int((~labeled["has_features"]).sum())
    print(
        "Labeled rows: "
        f"{len(labeled)} total, {len(labeled) - missing_rows} with features, {missing_rows} missing."
    )

    metrics_df, predictions_df = run_backtest(labeled, folds)

    metrics_path = output_dir / "metrics.csv"
    predictions_path = output_dir / "oof_predictions.csv"
    metrics_df.to_csv(metrics_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)

    print("\nBacktest RMSE summary")
    print(metrics_df.to_string(index=False))
    print(f"\nSaved metrics to: {metrics_path.resolve()}")
    print(f"Saved OOF predictions to: {predictions_path.resolve()}")


if __name__ == "__main__":
    main()
