"""Shared feature and model pipeline for the competition notebook and backtester."""

from __future__ import annotations

from pathlib import Path
import warnings

import dask.dataframe as dd
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor

warnings.simplefilter(action="ignore", category=FutureWarning)

DATASET_NAME = "mindshift-analytics-haul-mark-challenge"
TARGET_COLUMN = "acons"
PREDICTION_CLIP_MAX = 1000.0
SHIFT_ORDER = {"C": 0, "A": 1, "B": 2}
TARGET_CLIP_MAX = {
    TARGET_COLUMN: PREDICTION_CLIP_MAX,
    "runhrs": 12.0,
    "lph_model": 200.0,
}
# OOF-tuned static blend after the richer telemetry feature upgrade.
BLEND_WEIGHTS = {"lgb": 0.50, "cat": 0.35, "xgb": 0.15}
FALLBACK_PRIOR_WEIGHTS = {
    "vehicle_shift_prior": 0.70,
    "vehicle_prior": 0.20,
    "mine_shift_prior": 0.10,
}

TELEMETRY_COLUMNS = [
    "vehicle",
    "ts",
    "speed",
    "ignition",
    "total_trip",
    "operator_id",
    "shift_dpr",
    "dense_fog",
    "rain_loss",
    "altitude",
    "disthav",
    "cumdist",
    "mine_anon",
    "analog_input_1",
    "latitude",
    "longitude",
    "angle",
]

NUMERIC_FEATURE_COLUMNS = [
    "vehicle_shift_prior",
    "vehicle_prior",
    "operator_prior",
    "mine_shift_prior",
    "vehicle_shift_count",
    "vehicle_count",
    "operator_count",
    "mine_shift_count",
    "fuel_per_trip_prior",
    "trip_speed_ratio_prior",
    "is_idling_mean",
    "is_idling_sum",
    "is_moving_mean",
    "is_moving_sum",
    "is_ignition_on_mean",
    "is_ignition_on_sum",
    "is_fast_mean",
    "speed_mean",
    "speed_std",
    "speed_max",
    "total_trip",
    "record_count",
    "span_hours",
    "avg_gap_minutes",
    "distance_km",
    "cumdist_delta",
    "distance_per_record",
    "effective_speed_from_distance",
    "trip_density",
    "move_idle_ratio",
    "altitude_mean",
    "altitude_std",
    "altitude_range",
    "dump_event_sum",
    "dump_event_rate",
    "analog_input_max",
    "analog_input_mean",
    "lat_mean",
    "lat_std",
    "lat_range",
    "lon_mean",
    "lon_std",
    "lon_range",
    "angle_mean",
    "angle_std",
    "dense_fog",
    "rain_loss",
    "day_of_week",
    "tankcap",
    "dump_switch_flag",
    "refuel_litres",
    "refuel_count",
    "refuel_bowser_count",
    "refuel_mode_count",
    "refuel_litres_per_tx",
    "refuel_tank_ratio",
    "prev_refuel_litres",
    "prev_refuel_count",
    "rolling_refuel_litres_3",
    "rolling_refuel_count_3",
    "cumulative_refuel_litres",
    "cumulative_refuel_count",
    "shifts_since_refuel",
    # Interaction features
    "active_driving_proxy",
    "climb_work",
    "dump_rate_per_hour",
    "motion_quality",
    "ignition_distance_ratio",
    # LPH prior from mine fuel model
    "vehicle_shift_lph_prior",
    "vehicle_lph_prior",
    # Lagged acons
    "acons_lag1",
    "acons_roll3",
    # Extended rolling lags
    "acons_roll5",
    "acons_roll10",
    "acons_roll21",
    "acons_ewm10",
    "prior_shift_count",
    # Runhrs-derived features
    "runhrs_pred",
    "acons_estimate",
    # Fuel efficiency priors
    "veh_fuel_eff",
    "op_fuel_eff",
    "acons_dist_estimate",
    "acons_dist_op_estimate",
    # Temporal
    "week_of_year",
    "is_weekend",
]
CORE_NUMERIC_FEATURE_COLUMNS = [
    "vehicle_shift_prior",
    "vehicle_prior",
    "operator_prior",
    "mine_shift_prior",
    "vehicle_shift_count",
    "vehicle_count",
    "operator_count",
    "mine_shift_count",
    "fuel_per_trip_prior",
    "trip_speed_ratio_prior",
    "is_idling_mean",
    "is_idling_sum",
    "is_moving_mean",
    "is_moving_sum",
    "is_ignition_on_mean",
    "is_ignition_on_sum",
    "is_fast_mean",
    "speed_mean",
    "speed_std",
    "speed_max",
    "total_trip",
    "record_count",
    "span_hours",
    "avg_gap_minutes",
    "distance_km",
    "cumdist_delta",
    "distance_per_record",
    "effective_speed_from_distance",
    "trip_density",
    "move_idle_ratio",
    "altitude_mean",
    "altitude_std",
    "altitude_range",
    "dump_event_sum",
    "dump_event_rate",
    "analog_input_max",
    "analog_input_mean",
    "dense_fog",
    "rain_loss",
    "day_of_week",
    # Interaction features
    "active_driving_proxy",
    "climb_work",
    "dump_rate_per_hour",
    "motion_quality",
    "ignition_distance_ratio",
    # LPH prior from mine fuel model
    "vehicle_shift_lph_prior",
    "vehicle_lph_prior",
    # Lagged acons
    "acons_lag1",
    "acons_roll3",
    # Extended rolling lags
    "acons_roll5",
    "acons_roll10",
    "acons_roll21",
    "acons_ewm10",
    "prior_shift_count",
    # Runhrs-derived features
    "runhrs_pred",
    "acons_estimate",
    # Fuel efficiency priors
    "veh_fuel_eff",
    "op_fuel_eff",
    "acons_dist_estimate",
    "acons_dist_op_estimate",
    # Temporal
    "week_of_year",
    "is_weekend",
]

CATEGORICAL_FEATURE_COLUMNS = ["operator_id", "mine_anon", "shift", "fleet_type"]
CORE_CATEGORICAL_FEATURE_COLUMNS = ["operator_id", "mine_anon", "shift"]

MODEL_FEATURES = NUMERIC_FEATURE_COLUMNS + CATEGORICAL_FEATURE_COLUMNS
CORE_MODEL_FEATURES = CORE_NUMERIC_FEATURE_COLUMNS + CORE_CATEGORICAL_FEATURE_COLUMNS
META_NUMERIC_FEATURES = [
    "pred_lgb",
    "pred_cat",
    "pred_xgb",
    "pred_ensemble",
    "pred_vehicle_shift_mean",
    "pred_ext_lgb",
    "pred_hybrid_static",
    "vehicle_shift_prior",
    "vehicle_prior",
    "operator_prior",
    "mine_shift_prior",
    "record_count",
    "span_hours",
    "distance_km",
    "cumdist_delta",
    "speed_mean",
    "speed_max",
    "total_trip",
    "move_idle_ratio",
    "dump_event_sum",
    "is_moving_mean",
    "altitude_range",
    "refuel_litres",
    "refuel_count",
        "tankcap",
        "shifts_since_refuel",
    "runhrs_pred",
    "acons_estimate",
]
META_CATEGORICAL_FEATURES = ["shift", "mine_anon"]
META_FEATURES = META_NUMERIC_FEATURES + META_CATEGORICAL_FEATURES


def candidate_input_dirs(explicit_input_dir: Path | None) -> list[Path]:
    candidates: list[Path] = []
    if explicit_input_dir is not None:
        candidates.append(explicit_input_dir)
    candidates.extend(
        [
            Path.cwd() / "data" / "raw" / DATASET_NAME,
            Path("/kaggle/input") / DATASET_NAME,
            Path("/kaggle/input"),
        ]
    )
    return candidates


def find_input_path(explicit_input_dir: Path | None) -> Path:
    for path in candidate_input_dirs(explicit_input_dir):
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Dataset not found. Expected {DATASET_NAME} under data/raw or /kaggle/input."
    )


def target_clip_max(target_col: str) -> float:
    return TARGET_CLIP_MAX.get(target_col, PREDICTION_CLIP_MAX)


def load_training_summary(input_path: Path) -> pd.DataFrame:
    smry_files = sorted(input_path.rglob("smry_*_train_ordered.csv"))
    if not smry_files:
        raise FileNotFoundError("No training summary CSV files were found.")

    summary = pd.concat([pd.read_csv(path) for path in smry_files], ignore_index=True)
    summary["date"] = pd.to_datetime(summary["date"]).dt.date
    summary[TARGET_COLUMN] = pd.to_numeric(summary[TARGET_COLUMN], errors="coerce")
    summary["runhrs"] = pd.to_numeric(summary["runhrs"], errors="coerce").fillna(0.0)
    summary["lph"] = (
        pd.to_numeric(summary["lph"], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(0, target_clip_max("lph_model"))
    )
    summary["arefill"] = pd.to_numeric(summary["arefill"], errors="coerce").fillna(0.0)
    clean_summary = summary[
        (summary[TARGET_COLUMN] >= 0) & (summary[TARGET_COLUMN] < PREDICTION_CLIP_MAX)
    ].copy()
    return clean_summary


def load_targets(input_path: Path) -> pd.DataFrame:
    clean_summary = load_training_summary(input_path)
    return clean_summary[["vehicle", "date", "shift", TARGET_COLUMN]]


def load_fleet_features(input_path: Path) -> pd.DataFrame:
    fleet_files = sorted(input_path.rglob("fleet.csv"))
    if not fleet_files:
        return pd.DataFrame(columns=["vehicle", "tankcap", "dump_switch_flag", "fleet_type"])

    fleet = pd.read_csv(fleet_files[0]).rename(columns={"fleet": "fleet_type"})
    fleet["tankcap"] = fleet["tankcap"].fillna(fleet["tankcap"].median())
    fleet["dump_switch_flag"] = fleet["dump_switch"].fillna(0).astype(float)
    fleet["fleet_type"] = fleet["fleet_type"].fillna("Unknown").astype(str)
    return fleet[["vehicle", "tankcap", "dump_switch_flag", "fleet_type"]]


def load_refuel_shift_features(input_path: Path) -> pd.DataFrame:
    refuel_files = sorted(input_path.rglob("rfid_refuels_*.parquet"))
    if not refuel_files:
        return pd.DataFrame(
            columns=[
                "vehicle",
                "date",
                "shift",
                "refuel_litres",
                "refuel_count",
                "refuel_bowser_count",
                "refuel_mode_count",
            ]
        )

    refuels = pd.concat([pd.read_parquet(path) for path in refuel_files], ignore_index=True)
    refuels["date"] = pd.to_datetime(refuels["date_dpr"]).dt.date
    refuels["shift"] = refuels["shift_dpr"].fillna("Unknown").astype(str)
    refuels["litres"] = refuels["litres"].fillna(0.0)
    aggregated = (
        refuels.groupby(["vehicle", "date", "shift"], observed=False)
        .agg(
            refuel_litres=("litres", "sum"),
            refuel_count=("litres", "size"),
            refuel_bowser_count=("bowser_anon", "nunique"),
            refuel_mode_count=("tx_mode", "nunique"),
        )
        .reset_index()
    )
    return aggregated


def build_or_load_features(input_path: Path, cache_path: Path | None, refresh: bool) -> pd.DataFrame:
    if cache_path is not None and cache_path.exists() and not refresh:
        cached = pd.read_parquet(cache_path)
        required_columns = {
            "vehicle",
            "date",
            "shift",
            "tankcap",
            "refuel_litres",
            "lat_mean",
            "fleet_type",
        }
        if required_columns.issubset(cached.columns):
            print(f"Loading cached features from: {cache_path.resolve()}")
            return cached
        print(f"Refreshing outdated feature cache: {cache_path.resolve()}")

    all_parquet_files = sorted(input_path.rglob("telemetry_*.parquet"))
    if not all_parquet_files:
        raise FileNotFoundError("No telemetry parquet files were found.")

    print(f"Aggregating notebook features from {len(all_parquet_files)} telemetry partitions.")
    ddf = dd.read_parquet([str(path) for path in all_parquet_files], columns=TELEMETRY_COLUMNS)

    ddf["ts"] = dd.to_datetime(ddf["ts"])
    ddf["date"] = (ddf["ts"] + pd.Timedelta(hours=2)).dt.date
    ddf["day_of_week"] = ddf["ts"].dt.dayofweek
    ddf["is_idling"] = (ddf["speed"] <= 5) & (ddf["ignition"] == 1)
    ddf["is_moving"] = (ddf["speed"] > 5) & (ddf["ignition"] == 1)
    ddf["is_ignition_on"] = ddf["ignition"] == 1
    ddf["is_fast"] = (ddf["speed"] > 15) & (ddf["ignition"] == 1)
    ddf["dump_event"] = ddf["analog_input_1"] > 2.5

    aggs = {
        "ts": ["count", "min", "max"],
        "is_idling": ["mean", "sum"],
        "is_moving": ["mean", "sum"],
        "is_ignition_on": ["mean", "sum"],
        "is_fast": "mean",
        "speed": ["mean", "std", "max"],
        "total_trip": "max",
        "operator_id": "first",
        "dense_fog": "max",
        "rain_loss": "max",
        "day_of_week": "first",
        "altitude": ["mean", "std", "min", "max"],
        "disthav": "sum",
        "cumdist": ["min", "max"],
        "mine_anon": "first",
        "dump_event": ["sum", "max"],
        "analog_input_1": ["max", "mean"],
        "latitude": ["mean", "std", "min", "max"],
        "longitude": ["mean", "std", "min", "max"],
        "angle": ["mean", "std"],
    }

    feats = ddf.groupby(["vehicle", "date", "shift_dpr"], observed=False).agg(aggs).compute()
    feats.columns = [
        "_".join(col).strip("_") if isinstance(col, tuple) else col for col in feats.columns
    ]
    feats = feats.reset_index().rename(
        columns={
            "shift_dpr": "shift",
            "ts_count": "record_count",
            "ts_min": "ts_min",
            "ts_max": "ts_max",
            "operator_id_first": "operator_id",
            "total_trip_max": "total_trip",
            "dense_fog_max": "dense_fog",
            "rain_loss_max": "rain_loss",
            "day_of_week_first": "day_of_week",
            "mine_anon_first": "mine_anon",
            "disthav_sum": "disthav_sum",
            "cumdist_min": "cumdist_min",
            "cumdist_max": "cumdist_max",
            "dump_event_sum": "dump_event_sum",
            "dump_event_max": "dump_event_max",
            "analog_input_1_max": "analog_input_max",
            "analog_input_1_mean": "analog_input_mean",
            "altitude_min": "altitude_min",
            "altitude_max": "altitude_max",
            "latitude_mean": "lat_mean",
            "latitude_std": "lat_std",
            "latitude_min": "lat_min",
            "latitude_max": "lat_max",
            "longitude_mean": "lon_mean",
            "longitude_std": "lon_std",
            "longitude_min": "lon_min",
            "longitude_max": "lon_max",
            "angle_mean": "angle_mean",
            "angle_std": "angle_std",
        }
    )

    feats["operator_id"] = feats["operator_id"].fillna("Unknown").astype(str)
    feats["mine_anon"] = feats["mine_anon"].fillna("Unknown").astype(str)

    span_seconds = (
        pd.to_datetime(feats["ts_max"]) - pd.to_datetime(feats["ts_min"])
    ).dt.total_seconds()
    feats["span_hours"] = span_seconds.fillna(0).clip(lower=0) / 3600.0
    feats["avg_gap_minutes"] = np.where(
        feats["record_count"] > 1,
        feats["span_hours"] * 60.0 / (feats["record_count"] - 1),
        0.0,
    )
    feats["distance_km"] = feats["disthav_sum"].fillna(0) / 1000.0
    feats["cumdist_delta"] = feats["cumdist_max"].fillna(0) - feats["cumdist_min"].fillna(0)
    feats["distance_per_record"] = feats["distance_km"] / (feats["record_count"] + 1)
    feats["effective_speed_from_distance"] = feats["distance_km"] / (feats["span_hours"] + 0.1)
    feats["trip_density"] = feats["total_trip"].fillna(0) / (feats["distance_km"] + 1.0)
    feats["move_idle_ratio"] = feats["is_moving_sum"].fillna(0) / (
        feats["is_idling_sum"].fillna(0) + 1.0
    )
    feats["altitude_range"] = feats["altitude_max"].fillna(0) - feats["altitude_min"].fillna(0)
    feats["dump_event_rate"] = feats["dump_event_sum"].fillna(0) / (feats["record_count"] + 1.0)
    feats["lat_range"] = feats["lat_max"].fillna(0) - feats["lat_min"].fillna(0)
    feats["lon_range"] = feats["lon_max"].fillna(0) - feats["lon_min"].fillna(0)

    # Interaction features: domain-informed products that tree models benefit from explicitly
    feats["active_driving_proxy"] = feats["span_hours"] * feats["speed_mean"].fillna(0)
    feats["climb_work"] = feats["distance_km"] * feats["altitude_range"]
    feats["dump_rate_per_hour"] = feats["dump_event_sum"].fillna(0) / (feats["span_hours"] + 0.1)
    feats["motion_quality"] = feats["is_moving_mean"].fillna(0) * feats["speed_mean"].fillna(0)
    # Ignition-on ratio: fraction of records where engine was running
    feats["ignition_distance_ratio"] = feats["is_ignition_on_mean"].fillna(0) * feats["distance_km"]

    feats = feats.drop(
        columns=[
            "ts_min",
            "ts_max",
            "disthav_sum",
            "cumdist_min",
            "cumdist_max",
            "lat_min",
            "lat_max",
            "lon_min",
            "lon_max",
        ]
    )
    feats = feats.replace([np.inf, -np.inf], np.nan)

    fleet = load_fleet_features(input_path)
    if not fleet.empty:
        feats = feats.merge(fleet, on="vehicle", how="left")

    refuels = load_refuel_shift_features(input_path)
    if not refuels.empty:
        feats = feats.merge(refuels, on=["vehicle", "date", "shift"], how="left")
    else:
        for column in [
            "refuel_litres",
            "refuel_count",
            "refuel_bowser_count",
            "refuel_mode_count",
        ]:
            feats[column] = 0.0

    feats["shift_order"] = feats["shift"].map(SHIFT_ORDER).fillna(99).astype(int)
    feats = feats.sort_values(["vehicle", "date", "shift_order"]).reset_index(drop=True)
    feats["tankcap"] = feats["tankcap"].fillna(feats["tankcap"].median())
    feats["dump_switch_flag"] = feats["dump_switch_flag"].fillna(0.0)
    feats["fleet_type"] = feats["fleet_type"].fillna("Unknown").astype(str)
    for column in [
        "refuel_litres",
        "refuel_count",
        "refuel_bowser_count",
        "refuel_mode_count",
    ]:
        feats[column] = feats[column].fillna(0.0)
    feats["refuel_litres_per_tx"] = feats["refuel_litres"] / feats["refuel_count"].clip(lower=1)
    feats["refuel_tank_ratio"] = feats["refuel_litres"] / feats["tankcap"].clip(lower=1)
    grouped_vehicle = feats.groupby("vehicle", observed=False)
    feats["prev_refuel_litres"] = grouped_vehicle["refuel_litres"].transform(
        lambda s: s.where(s > 0).ffill().shift().fillna(0.0)
    )
    feats["prev_refuel_count"] = grouped_vehicle["refuel_count"].transform(
        lambda s: s.where(s > 0).ffill().shift().fillna(0.0)
    )
    feats["rolling_refuel_litres_3"] = grouped_vehicle["refuel_litres"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).sum().fillna(0.0)
    )
    feats["rolling_refuel_count_3"] = grouped_vehicle["refuel_count"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).sum().fillna(0.0)
    )
    feats["cumulative_refuel_litres"] = grouped_vehicle["refuel_litres"].cumsum()
    feats["cumulative_refuel_count"] = grouped_vehicle["refuel_count"].cumsum()
    feats["vehicle_shift_index"] = grouped_vehicle.cumcount()
    feats["last_refuel_index"] = feats["vehicle_shift_index"].where(feats["refuel_count"] > 0)
    feats["last_refuel_index"] = feats.groupby("vehicle", observed=False)["last_refuel_index"].ffill()
    feats["shifts_since_refuel"] = (
        feats["vehicle_shift_index"] - feats["last_refuel_index"]
    ).fillna(999.0)
    feats = feats.drop(columns=["shift_order", "vehicle_shift_index", "last_refuel_index"])

    numeric_fill_zero = {
        column: 0.0
        for column in [
            "record_count",
            "is_idling_mean",
            "is_idling_sum",
            "is_moving_mean",
            "is_moving_sum",
            "is_ignition_on_mean",
            "is_ignition_on_sum",
            "is_fast_mean",
            "speed_mean",
            "speed_std",
            "speed_max",
            "total_trip",
            "dense_fog",
            "rain_loss",
            "day_of_week",
            "altitude_mean",
            "altitude_std",
            "altitude_range",
            "distance_km",
            "cumdist_delta",
            "distance_per_record",
            "effective_speed_from_distance",
            "trip_density",
            "move_idle_ratio",
            "dump_event_sum",
            "dump_event_rate",
            "analog_input_max",
            "analog_input_mean",
            "span_hours",
            "avg_gap_minutes",
            "lat_mean",
            "lat_std",
            "lat_range",
            "lon_mean",
            "lon_std",
            "lon_range",
            "angle_mean",
            "angle_std",
            "tankcap",
            "dump_switch_flag",
            "refuel_litres",
            "refuel_count",
            "refuel_bowser_count",
            "refuel_mode_count",
            "refuel_litres_per_tx",
            "refuel_tank_ratio",
            "prev_refuel_litres",
            "prev_refuel_count",
            "rolling_refuel_litres_3",
            "rolling_refuel_count_3",
            "cumulative_refuel_litres",
            "cumulative_refuel_count",
            "shifts_since_refuel",
        "active_driving_proxy",
        "climb_work",
        "dump_rate_per_hour",
        "motion_quality",
        "ignition_distance_ratio",
        "runhrs_pred",
        "acons_estimate",
        "veh_fuel_eff",
        "op_fuel_eff",
        "acons_dist_estimate",
        "acons_dist_op_estimate",
        "week_of_year",
        "is_weekend",
        ]
    }
    feats = feats.fillna(numeric_fill_zero)
    feats["fleet_type"] = feats["fleet_type"].fillna("Unknown").astype(str)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        feats.to_parquet(cache_path, index=False)
        print(f"Saved feature cache to: {cache_path.resolve()}")

    return feats


def merge_targets_and_features(targets: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    merged = targets.merge(
        features,
        on=["vehicle", "date", "shift"],
        how="left",
        indicator=True,
    )
    merged["has_features"] = merged["_merge"].eq("both")
    return merged.drop(columns="_merge")


def load_submission_id_map(input_path: Path) -> pd.DataFrame:
    id_map_files = sorted(input_path.rglob("id_mapping_new.csv"))
    if not id_map_files:
        raise FileNotFoundError("id_mapping_new.csv was not found in the dataset.")

    id_map = pd.read_csv(id_map_files[0])
    id_map["date"] = pd.to_datetime(id_map["date"]).dt.date
    return id_map


def _build_smoothed_prior(
    train_df: pd.DataFrame,
    group_cols: list[str],
    prior_name: str,
    count_name: str,
    global_mean: float,
    target_col: str,
    smoothing: float = 5.0,
) -> pd.DataFrame:
    grouped = (
        train_df.groupby(group_cols, observed=False)[target_col]
        .agg(["mean", "size"])
        .reset_index()
    )
    grouped[prior_name] = (
        grouped["mean"] * grouped["size"] + global_mean * smoothing
    ) / (grouped["size"] + smoothing)
    grouped = grouped.rename(columns={"size": count_name})
    return grouped[group_cols + [prior_name, count_name]]


def prepare_model_frames(
    train_df: pd.DataFrame,
    score_df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    numeric_feature_columns: list[str] | None = None,
    categorical_feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    numeric_feature_columns = numeric_feature_columns or NUMERIC_FEATURE_COLUMNS
    categorical_feature_columns = categorical_feature_columns or CATEGORICAL_FEATURE_COLUMNS
    train_prepared = train_df.copy()
    score_prepared = score_df.copy()
    global_mean = float(train_prepared[target_col].mean())

    prior_specs = [
        (["vehicle", "shift"], "vehicle_shift_prior", "vehicle_shift_count"),
        (["vehicle"], "vehicle_prior", "vehicle_count"),
        (["operator_id"], "operator_prior", "operator_count"),
        (["mine_anon", "shift"], "mine_shift_prior", "mine_shift_count"),
    ]

    for group_cols, prior_name, count_name in prior_specs:
        prior_table = _build_smoothed_prior(
            train_prepared,
            group_cols=group_cols,
            prior_name=prior_name,
            count_name=count_name,
            global_mean=global_mean,
            target_col=target_col,
        )
        train_prepared = train_prepared.merge(prior_table, on=group_cols, how="left")
        score_prepared = score_prepared.merge(prior_table, on=group_cols, how="left")

    prepared_frames = [train_prepared, score_prepared]
    for idx, frame in enumerate(prepared_frames):
        frame = frame.replace([np.inf, -np.inf], np.nan)
        for column in categorical_feature_columns:
            frame[column] = frame[column].fillna("Unknown").astype(str)
        for column in numeric_feature_columns:
            if column not in frame:
                frame[column] = 0.0

        for prior_name in [
            "vehicle_shift_prior",
            "vehicle_prior",
            "operator_prior",
            "mine_shift_prior",
        ]:
            frame[prior_name] = frame[prior_name].fillna(global_mean)

        for count_name in [
            "vehicle_shift_count",
            "vehicle_count",
            "operator_count",
            "mine_shift_count",
        ]:
            frame[count_name] = frame[count_name].fillna(0)

        frame["fuel_per_trip_prior"] = frame["vehicle_shift_prior"] / (frame["total_trip"] + 1.0)
        frame["trip_speed_ratio_prior"] = frame["total_trip"] / (frame["speed_mean"] + 0.1)
        # Fill rolling lag NaNs with vehicle_shift_prior (better than 0 for cold-start rows)
        for lag_col in ("acons_lag1", "acons_roll3", "acons_roll5", "acons_roll10", "acons_roll21", "acons_ewm10"):
            if lag_col in frame.columns:
                frame[lag_col] = frame[lag_col].fillna(frame["vehicle_shift_prior"])
        frame[numeric_feature_columns] = frame[numeric_feature_columns].fillna(0)
        prepared_frames[idx] = frame

    train_prepared, score_prepared = prepared_frames
    return train_prepared, score_prepared, global_mean


def fit_model_stack(
    train_prepared: pd.DataFrame,
    score_prepared: pd.DataFrame,
    global_mean: float,
    target_col: str = TARGET_COLUMN,
    feature_columns: list[str] | None = None,
    categorical_feature_columns: list[str] | None = None,
) -> dict[str, np.ndarray]:
    categorical_feature_columns = categorical_feature_columns or CATEGORICAL_FEATURE_COLUMNS
    feature_columns = feature_columns or MODEL_FEATURES
    predictions: dict[str, np.ndarray] = {
        "global_mean": np.full(len(score_prepared), global_mean, dtype=float),
        "vehicle_shift_mean": score_prepared["vehicle_shift_prior"].to_numpy(dtype=float),
    }

    X_train = train_prepared[feature_columns].copy()
    X_score = score_prepared[feature_columns].copy()
    y_train = np.log1p(train_prepared[target_col].to_numpy(dtype=float))

    category_levels: dict[str, pd.Index] = {}
    for column in categorical_feature_columns:
        levels = pd.Index(
            pd.concat(
                [X_train[column].astype(str), X_score[column].astype(str)],
                ignore_index=True,
            ).unique()
        )
        category_levels[column] = levels
        X_train[column] = pd.Categorical(X_train[column].astype(str), categories=levels)
        X_score[column] = pd.Categorical(X_score[column].astype(str), categories=levels)

    X_train_cat = X_train.copy()
    X_score_cat = X_score.copy()
    for column in categorical_feature_columns:
        X_train_cat[column] = X_train_cat[column].astype(str)
        X_score_cat[column] = X_score_cat[column].astype(str)

    lgb_model = lgb.LGBMRegressor(
        n_estimators=2000,
        learning_rate=0.015,
        max_depth=8,
        num_leaves=95,
        min_child_samples=15,
        subsample=0.80,
        colsample_bytree=0.80,
        reg_lambda=20,
        reg_alpha=5,
        random_state=42,
        verbose=-1,
    )
    lgb_model.fit(X_train, y_train)

    cat_model = CatBoostRegressor(
        iterations=2000,
        learning_rate=0.015,
        depth=8,
        l2_leaf_reg=15,
        bagging_temperature=0.8,
        random_strength=0.5,
        loss_function="RMSE",
        random_seed=42,
        verbose=0,
    )
    cat_model.fit(X_train_cat, y_train, cat_features=categorical_feature_columns)

    xgb_model = xgb.XGBRegressor(
        n_estimators=1800,
        learning_rate=0.015,
        max_depth=8,
        min_child_weight=10,
        subsample=0.80,
        colsample_bytree=0.80,
        reg_lambda=20,
        reg_alpha=5,
        random_state=42,
        enable_categorical=True,
        tree_method="hist",
    )
    xgb_model.fit(X_train, y_train)

    clip_max = target_clip_max(target_col)
    predictions["lgb"] = np.expm1(lgb_model.predict(X_score)).clip(0, clip_max)
    predictions["cat"] = np.expm1(cat_model.predict(X_score_cat)).clip(0, clip_max)
    predictions["xgb"] = np.expm1(xgb_model.predict(X_score)).clip(0, clip_max)
    predictions["ensemble"] = (
        BLEND_WEIGHTS["lgb"] * predictions["lgb"]
        + BLEND_WEIGHTS["cat"] * predictions["cat"]
        + BLEND_WEIGHTS["xgb"] * predictions["xgb"]
    )

    return predictions


def _build_inner_forward_splits(train_df: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    unique_dates = np.array(sorted(pd.Series(train_df["date"]).dropna().unique()))
    if len(unique_dates) < 6:
        return []

    parts = [part for part in np.array_split(unique_dates, min(3, len(unique_dates))) if len(part) > 0]
    if len(parts) < 2:
        return []

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for idx in range(1, len(parts)):
        train_dates = np.concatenate(parts[:idx])
        valid_dates = parts[idx]
        train_mask = train_df["date"].isin(train_dates).to_numpy()
        valid_mask = train_df["date"].isin(valid_dates).to_numpy()
        if train_mask.sum() == 0 or valid_mask.sum() == 0:
            continue
        splits.append((train_mask, valid_mask))
    return splits


def _build_meta_feature_frame(
    prepared_df: pd.DataFrame,
    predictions: dict[str, np.ndarray],
) -> pd.DataFrame:
    meta = prepared_df[
        [
            "vehicle_shift_prior",
            "vehicle_prior",
            "operator_prior",
            "mine_shift_prior",
            "record_count",
            "span_hours",
            "distance_km",
            "cumdist_delta",
            "speed_mean",
            "speed_max",
            "total_trip",
            "move_idle_ratio",
            "dump_event_sum",
            "is_moving_mean",
            "altitude_range",
            "refuel_litres",
            "refuel_count",
            "tankcap",
            "shifts_since_refuel",
            "runhrs_pred",
            "acons_estimate",
            "shift",
            "mine_anon",
        ]
    ].copy()
    meta["pred_lgb"] = predictions["lgb"]
    meta["pred_cat"] = predictions["cat"]
    meta["pred_xgb"] = predictions["xgb"]
    meta["pred_ensemble"] = predictions["ensemble"]
    meta["pred_vehicle_shift_mean"] = predictions["vehicle_shift_mean"]
    meta["pred_ext_lgb"] = predictions["ext_lgb"]
    meta["pred_hybrid_static"] = predictions["hybrid_static"]
    return meta[META_FEATURES]


def _fit_meta_blender(train_df: pd.DataFrame) -> CatBoostRegressor | None:
    splits = _build_inner_forward_splits(train_df)
    if not splits:
        return None

    meta_parts: list[pd.DataFrame] = []
    for train_mask, valid_mask in splits:
        inner_train = train_df.loc[train_mask].copy()
        inner_valid = train_df.loc[valid_mask].copy()
        inner_predictions, inner_valid_prepared, _ = fit_base_prediction_bundle(
            inner_train,
            inner_valid,
        )
        meta_valid = _build_meta_feature_frame(inner_valid_prepared, inner_predictions)
        meta_valid[TARGET_COLUMN] = inner_valid[TARGET_COLUMN].to_numpy(dtype=float)
        meta_parts.append(meta_valid)

    if not meta_parts:
        return None

    meta_train = pd.concat(meta_parts, ignore_index=True)
    meta_model = CatBoostRegressor(
        iterations=500,
        learning_rate=0.03,
        depth=4,
        l2_leaf_reg=20,
        loss_function="RMSE",
        random_seed=42,
        verbose=0,
    )
    meta_model.fit(
        meta_train[META_FEATURES],
        meta_train[TARGET_COLUMN],
        cat_features=META_CATEGORICAL_FEATURES,
    )
    return meta_model


_RUNHRS_FEATURE_COLS = [
    "distance_km",
    "effective_speed_from_distance",
    "is_ignition_on_mean",
    "is_moving_mean",
    "is_ignition_on_sum",
    "active_driving_proxy",
    "speed_mean",
    "is_fast_mean",
    "motion_quality",
    "is_moving_sum",
    "is_idling_sum",
    "record_count",
    "total_trip",
    "speed_std",
    "speed_max",
    "lat_range",
    "lat_std",
    "cumdist_delta",
    "ignition_distance_ratio",
    "trip_density",
    "distance_per_record",
]


def _attach_runhrs_prediction(
    train_df: pd.DataFrame, score_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train a runhrs predictor using OOF to avoid leakage, attach runhrs_pred + acons_estimate.

    runhrs (engine running hours) has 0.945 correlation with acons but is not available
    for test/score rows. Train rows get OOF predictions (5-fold) to prevent the main model
    from memorising runhrs->acons directly. Score rows get predictions from the full model.
    acons_estimate = runhrs_pred * vehicle_shift_lph_prior is a physics-based signal.
    """
    train_df = train_df.copy()
    score_df = score_df.copy()

    if "runhrs" not in train_df.columns:
        for col in ("runhrs_pred", "acons_estimate"):
            train_df[col] = 0.0
            score_df[col] = 0.0
        return train_df, score_df

    available_cols = [c for c in _RUNHRS_FEATURE_COLS if c in train_df.columns]
    X_train = train_df[available_cols].fillna(0)
    X_score = score_df[available_cols].fillna(0) if len(score_df) > 0 else pd.DataFrame(columns=available_cols)
    y_runhrs = train_df["runhrs"].fillna(0).values

    def _runhrs_model() -> lgb.LGBMRegressor:
        return lgb.LGBMRegressor(
            n_estimators=600,
            learning_rate=0.05,
            max_depth=7,
            num_leaves=63,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            verbose=-1,
        )

    # OOF predictions for train rows (5-fold) to prevent leakage
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    runhrs_oof = np.zeros(len(X_train))
    for tr_idx, va_idx in kf.split(X_train):
        m = _runhrs_model()
        m.fit(X_train.iloc[tr_idx], y_runhrs[tr_idx])
        runhrs_oof[va_idx] = np.clip(m.predict(X_train.iloc[va_idx]), 0, 8.0)
    train_df["runhrs_pred"] = runhrs_oof

    # Full model trained on all train data → predicts score rows
    full_model = _runhrs_model()
    full_model.fit(X_train, y_runhrs)
    score_df["runhrs_pred"] = np.clip(full_model.predict(X_score), 0, 8.0) if len(score_df) > 0 else np.zeros(0)

    # Physics-based acons estimate: runhrs_pred * lph_prior
    if "vehicle_shift_lph_prior" in train_df.columns:
        train_df["acons_estimate"] = train_df["runhrs_pred"] * train_df["vehicle_shift_lph_prior"]
        score_df["acons_estimate"] = score_df["runhrs_pred"] * score_df["vehicle_shift_lph_prior"]
    else:
        train_df["acons_estimate"] = 0.0
        score_df["acons_estimate"] = 0.0

    return train_df, score_df


def _attach_extended_acons_lags(
    train_df: pd.DataFrame, score_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach longer rolling lag features: roll5, roll10, roll21, ewm10, prior_shift_count.

    These are computed from the full known acons history (all training rows), so validation
    and score rows use all data available before their date — not just within the training
    window. This is correct and leak-free because shift(1) ensures strictly prior values.
    For rows with no history the fallback is the vehicle_shift_prior (set later).
    """
    train_df = train_df.copy()
    score_df = score_df.copy()

    if TARGET_COLUMN not in train_df.columns:
        for col in ("acons_roll5", "acons_roll10", "acons_roll21", "acons_ewm10", "prior_shift_count"):
            train_df[col] = 0.0
            score_df[col] = 0.0
        return train_df, score_df

    train_df["_is_train"] = True
    score_df["_is_train"] = False

    combined = pd.concat(
        [
            train_df[["vehicle", "date", "shift", TARGET_COLUMN, "_is_train"]],
            score_df[["vehicle", "date", "shift", "_is_train"]].assign(**{TARGET_COLUMN: np.nan}),
        ],
        ignore_index=True,
    )
    combined["date"] = pd.to_datetime(combined["date"])
    combined["_shift_order"] = combined["shift"].map(SHIFT_ORDER).fillna(99).astype(int)
    combined = combined.sort_values(["vehicle", "date", "_shift_order"]).reset_index(drop=True)

    # Only use known training acons for lags
    combined["_acons_known"] = np.where(combined["_is_train"], combined[TARGET_COLUMN], np.nan)

    grp = combined.groupby("vehicle", observed=False)["_acons_known"]
    combined["acons_roll5"] = grp.transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    combined["acons_roll10"] = grp.transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    combined["acons_roll21"] = grp.transform(lambda s: s.shift(1).rolling(21, min_periods=1).mean())
    combined["acons_ewm10"] = grp.transform(lambda s: s.shift(1).ewm(span=10, min_periods=1).mean())
    combined["prior_shift_count"] = combined.groupby("vehicle", observed=False).cumcount()

    combined["date"] = combined["date"].dt.date
    lag_cols = ["vehicle", "date", "shift", "acons_roll5", "acons_roll10", "acons_roll21", "acons_ewm10", "prior_shift_count"]
    lag_table = combined[lag_cols]

    for df_ref in (train_df, score_df):
        df_ref["date"] = pd.to_datetime(df_ref["date"]).dt.date

    train_df = train_df.merge(lag_table, on=["vehicle", "date", "shift"], how="left")
    score_df = score_df.merge(lag_table, on=["vehicle", "date", "shift"], how="left")

    train_df = train_df.drop(columns=["_is_train"])
    score_df = score_df.drop(columns=["_is_train"])
    return train_df, score_df


def _attach_fuel_efficiency_priors(
    train_df: pd.DataFrame, score_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build fuel-efficiency priors: acons/distance_km ratio per vehicle and operator."""
    train_df = train_df.copy()
    score_df = score_df.copy()

    if TARGET_COLUMN not in train_df.columns or "distance_km" not in train_df.columns:
        for col in ("veh_fuel_eff", "op_fuel_eff", "acons_dist_estimate", "acons_dist_op_estimate"):
            train_df[col] = 0.0
            score_df[col] = 0.0
        return train_df, score_df

    train_df["_fuel_eff_raw"] = train_df[TARGET_COLUMN] / (train_df["distance_km"] + 0.1)
    global_eff = float(train_df["_fuel_eff_raw"].clip(0, 200).mean())

    for group_cols, prior_name in [
        (["vehicle"], "veh_fuel_eff"),
        (["operator_id"], "op_fuel_eff"),
    ]:
        smoothing = 5.0
        grouped = (
            train_df.groupby(group_cols, observed=False)["_fuel_eff_raw"]
            .agg(["mean", "size"])
            .reset_index()
        )
        grouped[prior_name] = (
            grouped["mean"].clip(0, 200) * grouped["size"] + global_eff * smoothing
        ) / (grouped["size"] + smoothing)
        for df_ref in (train_df, score_df):
            if prior_name in df_ref.columns:
                df_ref.drop(columns=[prior_name], inplace=True)
            merged = df_ref.merge(grouped[group_cols + [prior_name]], on=group_cols, how="left")
            df_ref[prior_name] = merged[prior_name].fillna(global_eff).values

    train_df = train_df.drop(columns=["_fuel_eff_raw"])

    for df_ref in (train_df, score_df):
        df_ref["acons_dist_estimate"] = df_ref["distance_km"] * df_ref["veh_fuel_eff"]
        df_ref["acons_dist_op_estimate"] = df_ref["distance_km"] * df_ref["op_fuel_eff"]

    return train_df, score_df


def _attach_temporal_features(
    train_df: pd.DataFrame, score_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add week-of-year and is_weekend features."""
    train_df = train_df.copy()
    score_df = score_df.copy()
    for df_ref in (train_df, score_df):
        dates = pd.to_datetime(df_ref["date"])
        df_ref["week_of_year"] = dates.dt.isocalendar().week.astype(float).values
        df_ref["is_weekend"] = dates.dt.dayofweek.isin([5, 6]).astype(float).values
    return train_df, score_df


def _attach_acons_lag_features(
    train_df: pd.DataFrame, score_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach strictly-lagged acons features from training history to both frames.

    acons_lag1  — previous shift's acons for this vehicle (filled with vehicle mean)
    acons_roll3 — rolling 3-shift mean of prior acons for this vehicle
    """
    train_df = train_df.copy()
    score_df = score_df.copy()
    if TARGET_COLUMN not in train_df.columns:
        for col in ("acons_lag1", "acons_roll3"):
            train_df[col] = 0.0
            score_df[col] = 0.0
        return train_df, score_df

    # Build a combined frame to compute lags properly
    train_df["_is_train"] = True
    score_df["_is_train"] = False

    combined = pd.concat(
        [
            train_df[["vehicle", "date", "shift", TARGET_COLUMN, "_is_train"]],
            score_df[["vehicle", "date", "shift", "_is_train"]].assign(**{TARGET_COLUMN: np.nan}),
        ],
        ignore_index=True,
    )
    combined["date"] = pd.to_datetime(combined["date"])
    combined["_shift_order"] = combined["shift"].map(SHIFT_ORDER).fillna(99).astype(int)
    combined = combined.sort_values(["vehicle", "date", "_shift_order"]).reset_index(drop=True)

    # For lags, only use known training values (mask score rows as NaN)
    combined["_acons_known"] = np.where(combined["_is_train"], combined[TARGET_COLUMN], np.nan)

    grp = combined.groupby("vehicle", observed=False)["_acons_known"]
    combined["acons_lag1"] = grp.transform(lambda s: s.shift(1))
    combined["acons_roll3"] = grp.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())

    # Fill NaN with vehicle mean from training
    vehicle_mean = train_df.groupby("vehicle")[TARGET_COLUMN].mean().rename("_vmean")
    combined = combined.merge(vehicle_mean, on="vehicle", how="left")
    global_mean_val = float(train_df[TARGET_COLUMN].mean())
    combined["_vmean"] = combined["_vmean"].fillna(global_mean_val)
    combined["acons_lag1"] = combined["acons_lag1"].fillna(combined["_vmean"])
    combined["acons_roll3"] = combined["acons_roll3"].fillna(combined["_vmean"])

    lag_cols = ["vehicle", "date", "shift", "acons_lag1", "acons_roll3"]
    combined["date"] = combined["date"].dt.date
    lag_table = combined[lag_cols]

    for df_ref in (train_df, score_df):
        df_ref["date"] = pd.to_datetime(df_ref["date"]).dt.date

    train_df = train_df.merge(lag_table, on=["vehicle", "date", "shift"], how="left")
    score_df = score_df.merge(lag_table, on=["vehicle", "date", "shift"], how="left")
    for col in ("acons_lag1", "acons_roll3"):
        train_df[col] = train_df[col].fillna(global_mean_val)
        score_df[col] = score_df[col].fillna(global_mean_val)

    train_df = train_df.drop(columns=["_is_train"])
    score_df = score_df.drop(columns=["_is_train"])
    return train_df, score_df


def _attach_lph_priors(train_df: pd.DataFrame, score_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build smoothed LPH priors from training summary and attach to both frames."""
    train_df = train_df.copy()
    score_df = score_df.copy()
    if "lph" not in train_df.columns:
        for col in ("vehicle_shift_lph_prior", "vehicle_lph_prior"):
            train_df[col] = 0.0
            score_df[col] = 0.0
        return train_df, score_df

    lph_global_mean = float(train_df["lph"].mean())
    for group_cols, prior_name, count_name in [
        (["vehicle", "shift"], "vehicle_shift_lph_prior", "_lph_vs_count"),
        (["vehicle"], "vehicle_lph_prior", "_lph_v_count"),
    ]:
        prior_table = _build_smoothed_prior(
            train_df,
            group_cols=group_cols,
            prior_name=prior_name,
            count_name=count_name,
            global_mean=lph_global_mean,
            target_col="lph",
        )
        train_df = train_df.merge(prior_table[group_cols + [prior_name]], on=group_cols, how="left")
        score_df = score_df.merge(prior_table[group_cols + [prior_name]], on=group_cols, how="left")
        train_df[prior_name] = train_df[prior_name].fillna(lph_global_mean)
        score_df[prior_name] = score_df[prior_name].fillna(lph_global_mean)

    return train_df, score_df


def fit_base_prediction_bundle(
    train_df: pd.DataFrame,
    score_df: pd.DataFrame,
) -> tuple[dict[str, np.ndarray], pd.DataFrame, float]:
    train_df, score_df = _attach_acons_lag_features(train_df, score_df)
    train_df, score_df = _attach_extended_acons_lags(train_df, score_df)
    train_df, score_df = _attach_lph_priors(train_df, score_df)
    train_df, score_df = _attach_runhrs_prediction(train_df, score_df)
    train_df, score_df = _attach_fuel_efficiency_priors(train_df, score_df)
    train_df, score_df = _attach_temporal_features(train_df, score_df)
    core_train_prepared, core_score_prepared, global_mean = prepare_model_frames(
        train_df,
        score_df,
        target_col=TARGET_COLUMN,
        numeric_feature_columns=CORE_NUMERIC_FEATURE_COLUMNS,
        categorical_feature_columns=CORE_CATEGORICAL_FEATURE_COLUMNS,
    )
    predictions = fit_model_stack(
        core_train_prepared,
        core_score_prepared,
        global_mean,
        target_col=TARGET_COLUMN,
        feature_columns=CORE_MODEL_FEATURES,
        categorical_feature_columns=CORE_CATEGORICAL_FEATURE_COLUMNS,
    )

    ext_train_prepared, ext_score_prepared, _ = prepare_model_frames(
        train_df,
        score_df,
        target_col=TARGET_COLUMN,
        numeric_feature_columns=NUMERIC_FEATURE_COLUMNS,
        categorical_feature_columns=CATEGORICAL_FEATURE_COLUMNS,
    )
    ext_predictions = fit_model_stack(
        ext_train_prepared,
        ext_score_prepared,
        global_mean,
        target_col=TARGET_COLUMN,
        feature_columns=MODEL_FEATURES,
        categorical_feature_columns=CATEGORICAL_FEATURE_COLUMNS,
    )
    predictions["ext_lgb"] = ext_predictions["lgb"]
    predictions["hybrid_static"] = np.clip(
        0.65 * predictions["ensemble"] + 0.35 * predictions["ext_lgb"],
        0,
        PREDICTION_CLIP_MAX,
    )

    return predictions, ext_score_prepared, global_mean


def fit_prediction_bundle(
    train_df: pd.DataFrame,
    score_df: pd.DataFrame,
) -> tuple[dict[str, np.ndarray], pd.DataFrame, float]:
    predictions, score_prepared, global_mean = fit_base_prediction_bundle(train_df, score_df)

    # Try meta-blender stacking; fall back to hybrid_static if not enough data
    meta_model = _fit_meta_blender(train_df)
    if meta_model is not None:
        meta_score = _build_meta_feature_frame(score_prepared, predictions)
        meta_pred = meta_model.predict(meta_score)
        predictions["stacked"] = np.clip(meta_pred, 0, PREDICTION_CLIP_MAX)
    else:
        predictions["stacked"] = predictions["hybrid_static"].copy()
    return predictions, score_prepared, global_mean


def fallback_prediction(score_prepared: pd.DataFrame, global_mean: float) -> np.ndarray:
    fallback = np.zeros(len(score_prepared), dtype=float)
    for column, weight in FALLBACK_PRIOR_WEIGHTS.items():
        fallback += weight * score_prepared[column].to_numpy(dtype=float)
    fallback = np.where(np.isfinite(fallback), fallback, global_mean)
    return np.clip(fallback, 0, PREDICTION_CLIP_MAX)


def generate_submission(
    input_path: Path,
    output_path: Path,
    feature_cache: Path | None = None,
    refresh_features: bool = False,
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    targets = load_training_summary(input_path)
    features = build_or_load_features(input_path, feature_cache, refresh_features)
    labeled = merge_targets_and_features(targets, features)
    train_df = labeled.loc[labeled["has_features"]].copy()

    id_map = load_submission_id_map(input_path)
    score_df = id_map.merge(features, on=["vehicle", "date", "shift"], how="left", indicator=True)
    score_df["has_features"] = score_df["_merge"].eq("both")
    score_df = score_df.drop(columns="_merge")

    predictions, score_prepared, global_mean = fit_prediction_bundle(train_df, score_df)
    fallback = fallback_prediction(score_prepared, global_mean)

    final_predictions = predictions["stacked"].copy()
    final_predictions = np.where(score_prepared["has_features"], final_predictions, fallback)
    final_predictions = np.where(np.isfinite(final_predictions), final_predictions, fallback)
    final_predictions = np.clip(final_predictions, 0, PREDICTION_CLIP_MAX)

    submission = score_prepared[["id"]].copy()
    submission["Predicted"] = final_predictions

    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)

    diagnostics: dict[str, int | float] = {
        "train_rows_total": int(len(labeled)),
        "train_rows_scored": int(len(train_df)),
        "train_rows_missing_features": int((~labeled["has_features"]).sum()),
        "submission_rows_total": int(len(score_df)),
        "submission_rows_missing_features": int((~score_prepared["has_features"]).sum()),
        "global_mean": float(global_mean),
    }
    return submission, diagnostics
