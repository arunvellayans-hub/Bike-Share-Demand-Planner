"""LightGBM 24-hour-ahead bike-share demand forecasting model and tuning pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Iterable, Sequence

import joblib
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd

from src.data.load_data import load_config
from src.evaluation.metrics import compute_forecast_metrics, save_metrics_json
from src.features.feature_pipeline import (
    FORBIDDEN_PREDICTOR_COLUMNS,
    generate_features_for_origin,
    get_predictor_columns,
    validate_feature_leakage,
)

DEFAULT_TUNING_CONFIGS: tuple[dict[str, Any], ...] = (
    {
        "name": "Config A",
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "max_depth": -1,
        "min_child_samples": 20,
    },
    {
        "name": "Config B",
        "n_estimators": 400,
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": -1,
        "min_child_samples": 30,
    },
    {
        "name": "Config C",
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": -1,
        "min_child_samples": 30,
    },
)


class LightGBMForecaster:
    """Reproducible LightGBM regression forecaster for 24h midnight-origin horizons.

    Missing historical demand features (``NaN``) are preserved natively by LightGBM.
    Predictor columns are strictly validated to exclude ``cnt``, ``casual``,
    ``registered``, and weather fields.
    """

    def __init__(
        self,
        n_estimators: int = 300,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        max_depth: int = -1,
        min_child_samples: int = 30,
        objective: str = "regression",
        random_state: int = 42,
        n_jobs: int = 1,
        verbose: int = -1,
        feature_columns: Sequence[str] | None = None,
        model_name: str = "lightgbm",
        config_label: str | None = None,
    ) -> None:
        selected_features = (
            list(feature_columns)
            if feature_columns is not None
            else get_predictor_columns()
        )
        forbidden = [c for c in selected_features if c in FORBIDDEN_PREDICTOR_COLUMNS]
        if forbidden:
            raise ValueError(
                f"Forbidden leakage columns cannot be used as predictors: {forbidden}"
            )
        if not selected_features:
            raise ValueError("feature_columns cannot be empty.")

        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.num_leaves = int(num_leaves)
        self.max_depth = int(max_depth)
        self.min_child_samples = int(min_child_samples)
        self.objective = objective
        self.random_state = int(random_state)
        self.n_jobs = int(n_jobs)
        self.verbose = int(verbose)
        self.feature_columns = selected_features
        self.model_name = model_name
        self.config_label = config_label

        self.model_: LGBMRegressor | None = None
        self.feature_names_in_: list[str] = list(selected_features)
        self.train_sample_count_: int = 0
        self.excluded_missing_label_count_: int = 0
        self.fit_runtime_seconds_: float | None = None

    def _build_estimator(self) -> LGBMRegressor:
        return LGBMRegressor(
            objective=self.objective,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            max_depth=self.max_depth,
            min_child_samples=self.min_child_samples,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbose=self.verbose,
        )

    def fit(
        self,
        train_features_df: pd.DataFrame,
        target_col: str = "cnt",
    ) -> LightGBMForecaster:
        """Fit LightGBM on pre-built origin-safe features, excluding missing labels."""
        missing_cols = [
            col
            for col in self.feature_columns + [target_col]
            if col not in train_features_df.columns
        ]
        if missing_cols:
            raise ValueError(
                f"Training DataFrame missing required columns: {missing_cols}"
            )

        y_raw = pd.to_numeric(
            train_features_df[target_col], errors="coerce"
        ).to_numpy(dtype="float64")
        valid_mask = np.isfinite(y_raw)
        if not valid_mask.any():
            raise ValueError("No valid non-missing target labels available for fitting.")

        X_train = train_features_df.loc[valid_mask, self.feature_columns].copy()
        y_train = y_raw[valid_mask]

        start = time.perf_counter()
        estimator = self._build_estimator()
        estimator.fit(X_train, y_train)
        self.fit_runtime_seconds_ = time.perf_counter() - start

        self.model_ = estimator
        self.feature_names_in_ = list(self.feature_columns)
        self.train_sample_count_ = int(valid_mask.sum())
        self.excluded_missing_label_count_ = int((~valid_mask).sum())
        return self

    def predict_from_features(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Generate predictions from pre-built origin-safe feature rows without reading labels."""
        if self.model_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")

        required = ["forecast_origin", "target_timestamp"] + self.feature_names_in_
        missing = [c for c in required if c not in features_df.columns]
        if missing:
            raise ValueError(
                f"Feature DataFrame missing required columns: {missing}"
            )

        X = features_df[self.feature_names_in_].copy()
        preds = np.asarray(self.model_.predict(X), dtype="float64")
        prediction_available = np.isfinite(preds)

        return pd.DataFrame(
            {
                "forecast_origin": pd.to_datetime(features_df["forecast_origin"]).to_numpy(),
                "target_timestamp": pd.to_datetime(features_df["target_timestamp"]).to_numpy(),
                "prediction": preds,
                "model_name": self.model_name,
                "prediction_available": prediction_available.astype(bool),
            }
        )

    def predict(
        self,
        history_df: pd.DataFrame,
        forecast_origin: pd.Timestamp | str,
        calendar_reference: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Generate 24-hour predictions for ``forecast_origin`` using only prior history."""
        if self.model_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")

        origin_features = generate_features_for_origin(
            history_df=history_df,
            forecast_origin=forecast_origin,
            calendar_reference=calendar_reference,
        )
        return self.predict_from_features(origin_features)

    def predict_contributions(self, features_df: pd.DataFrame) -> np.ndarray:
        """Return native LightGBM TreeSHAP feature contributions (N x (F + 1))."""
        if self.model_ is None:
            raise RuntimeError("Model must be fitted before calling predict_contributions().")
        X = features_df[self.feature_names_in_].copy()
        return np.asarray(self.model_.predict(X, pred_contrib=True), dtype="float64")

    def get_model_config(self) -> dict[str, Any]:
        """Export model hyperparameters, feature order, and training metadata."""
        return {
            "model_name": self.model_name,
            "config_label": self.config_label,
            "objective": self.objective,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_child_samples": self.min_child_samples,
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
            "feature_columns": list(self.feature_names_in_),
            "feature_count": len(self.feature_names_in_),
            "is_fitted": self.model_ is not None,
            "train_sample_count": self.train_sample_count_,
            "excluded_missing_label_count": self.excluded_missing_label_count_,
            "fit_runtime_seconds": (
                round(self.fit_runtime_seconds_, 6)
                if self.fit_runtime_seconds_ is not None
                else None
            ),
            "supports_native_pred_contrib": True,
        }

    def save(
        self,
        model_path: str | Path,
        config_path: str | Path | None = None,
    ) -> tuple[Path, Path | None]:
        """Persist fitted LightGBM model with portable joblib payload and optional JSON config."""
        if self.model_ is None:
            raise RuntimeError("Cannot save an unfitted LightGBMForecaster.")

        m_path = Path(model_path)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 1,
            "init_params": {
                "n_estimators": self.n_estimators,
                "learning_rate": self.learning_rate,
                "num_leaves": self.num_leaves,
                "max_depth": self.max_depth,
                "min_child_samples": self.min_child_samples,
                "objective": self.objective,
                "random_state": self.random_state,
                "n_jobs": self.n_jobs,
                "verbose": self.verbose,
                "feature_columns": list(self.feature_columns),
                "model_name": self.model_name,
                "config_label": self.config_label,
            },
            "model": self.model_,
            "feature_names_in": list(self.feature_names_in_),
            "train_sample_count": self.train_sample_count_,
            "excluded_missing_label_count": self.excluded_missing_label_count_,
            "fit_runtime_seconds": self.fit_runtime_seconds_,
        }
        joblib.dump(payload, m_path)

        c_path: Path | None = None
        if config_path is not None:
            c_path = Path(config_path)
            c_path.parent.mkdir(parents=True, exist_ok=True)
            c_path.write_text(
                json.dumps(self.get_model_config(), indent=2) + "\n",
                encoding="utf-8",
            )
        return m_path, c_path

    @classmethod
    def load(cls, model_path: str | Path) -> LightGBMForecaster:
        """Load a persisted ``LightGBMForecaster`` from disk."""
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"LightGBM model file not found: {path}")
        loaded = joblib.load(path)
        if isinstance(loaded, dict) and "model" in loaded and "init_params" in loaded:
            instance = cls(**loaded["init_params"])
            instance.model_ = loaded["model"]
            instance.feature_names_in_ = list(loaded["feature_names_in"])
            instance.train_sample_count_ = int(loaded.get("train_sample_count", 0))
            instance.excluded_missing_label_count_ = int(
                loaded.get("excluded_missing_label_count", 0)
            )
            instance.fit_runtime_seconds_ = loaded.get("fit_runtime_seconds")
            return instance
        if isinstance(loaded, cls):
            return loaded
        raise TypeError(f"Expected LightGBMForecaster or payload dict, loaded {type(loaded).__name__}")


def attach_actuals_for_evaluation(
    predictions_df: pd.DataFrame,
    actuals_df: pd.DataFrame,
    timestamp_col: str = "target_timestamp",
    actual_col: str = "cnt",
) -> pd.DataFrame:
    """Attach observed actuals after prediction generation, keeping missing actuals as NaN."""
    if timestamp_col not in actuals_df.columns or actual_col not in actuals_df.columns:
        raise ValueError(
            f"actuals_df must contain '{timestamp_col}' and '{actual_col}'."
        )

    lookup = actuals_df[[timestamp_col, actual_col]].copy()
    lookup[timestamp_col] = pd.to_datetime(lookup[timestamp_col], errors="raise")
    lookup = lookup.rename(
        columns={timestamp_col: "target_timestamp", actual_col: "actual"}
    )
    lookup["actual"] = pd.to_numeric(lookup["actual"], errors="coerce").astype("float64")

    merged = predictions_df.merge(
        lookup, on="target_timestamp", how="left", validate="one_to_one"
    )
    ordered = [
        "forecast_origin",
        "target_timestamp",
        "actual",
        "prediction",
        "model_name",
        "prediction_available",
    ]
    return merged[ordered]


def verify_split_leakage_safety(
    train_features: pd.DataFrame,
    val_features: pd.DataFrame,
    test_features: pd.DataFrame | None = None,
    raw_train_df: pd.DataFrame | None = None,
    raw_val_df: pd.DataFrame | None = None,
    raw_test_df: pd.DataFrame | None = None,
) -> None:
    """Verify chronological separation and run origin-level leakage checks before training."""
    predictor_cols = get_predictor_columns()
    for split_name, frame in (
        ("train_features", train_features),
        ("validation_features", val_features),
    ):
        missing = [c for c in predictor_cols if c not in frame.columns]
        if missing:
            raise ValueError(f"{split_name} missing predictor columns: {missing}")

    if pd.to_datetime(train_features["forecast_origin"]).max() >= pd.to_datetime(
        val_features["forecast_origin"]
    ).min():
        raise ValueError("Training forecast origins overlap validation forecast origins.")

    if pd.to_datetime(train_features["target_timestamp"]).max() >= pd.to_datetime(
        val_features["forecast_origin"]
    ).min():
        raise ValueError("Training target timestamps overlap validation period.")

    if test_features is not None:
        if pd.to_datetime(val_features["forecast_origin"]).max() >= pd.to_datetime(
            test_features["forecast_origin"]
        ).min():
            raise ValueError("Validation forecast origins overlap test forecast origins.")

    if raw_train_df is not None:
        validate_feature_leakage(
            features_df=train_features,
            history_df=raw_train_df,
            predictor_cols=predictor_cols,
        )
    if raw_train_df is not None and raw_val_df is not None:
        train_val = pd.concat([raw_train_df, raw_val_df], ignore_index=True)
        validate_feature_leakage(
            features_df=val_features,
            history_df=train_val,
            predictor_cols=predictor_cols,
        )
        if test_features is not None and raw_test_df is not None:
            full_raw = pd.concat([train_val, raw_test_df], ignore_index=True)
            validate_feature_leakage(
                features_df=test_features,
                history_df=full_raw,
                predictor_cols=predictor_cols,
            )


def tune_lightgbm_on_validation(
    train_features_df: pd.DataFrame,
    val_features_df: pd.DataFrame,
    tuning_configs: Sequence[dict[str, Any]] = DEFAULT_TUNING_CONFIGS,
    random_state: int = 42,
    n_jobs: int = 1,
    target_col: str = "cnt",
) -> tuple[
    pd.DataFrame,
    dict[str, Any],
    LightGBMForecaster,
    pd.DataFrame,
    dict[str, Any],
]:
    """Tune LightGBM configurations strictly on validation data using MAE.

    Test data is never accepted or inspected during configuration selection.
    """
    if not tuning_configs:
        raise ValueError("tuning_configs cannot be empty.")

    tuning_rows: list[dict[str, Any]] = []
    candidates: list[
        tuple[dict[str, Any], LightGBMForecaster, pd.DataFrame, dict[str, Any]]
    ] = []

    val_labels = val_features_df[["target_timestamp", target_col]].copy()

    for idx, cfg in enumerate(tuning_configs):
        label = str(cfg.get("name", f"Config {idx + 1}"))
        model = LightGBMForecaster(
            n_estimators=int(cfg["n_estimators"]),
            learning_rate=float(cfg["learning_rate"]),
            num_leaves=int(cfg["num_leaves"]),
            max_depth=int(cfg.get("max_depth", -1)),
            min_child_samples=int(cfg["min_child_samples"]),
            random_state=random_state,
            n_jobs=n_jobs,
            config_label=label,
        )
        model.fit(train_features_df, target_col=target_col)

        pred_start = time.perf_counter()
        val_preds_only = model.predict_from_features(val_features_df)
        predict_runtime = time.perf_counter() - pred_start
        total_runtime = (model.fit_runtime_seconds_ or 0.0) + predict_runtime

        val_eval_df = attach_actuals_for_evaluation(
            predictions_df=val_preds_only,
            actuals_df=val_labels,
            timestamp_col="target_timestamp",
            actual_col=target_col,
        )
        metrics = compute_forecast_metrics(
            forecast_df=val_eval_df,
            runtime_seconds=total_runtime,
        )

        tuning_rows.append(
            {
                "config_name": label,
                "n_estimators": model.n_estimators,
                "learning_rate": model.learning_rate,
                "num_leaves": model.num_leaves,
                "max_depth": model.max_depth,
                "min_child_samples": model.min_child_samples,
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "peak_hour_mae": metrics["peak_hour_mae"],
                "peak_hour_evaluable_count": metrics["peak_hour_evaluable_count"],
                "prediction_coverage": metrics["prediction_coverage"],
                "evaluation_coverage": metrics["evaluation_coverage"],
                "runtime_seconds": metrics["runtime_seconds"],
                "selected": False,
            }
        )
        candidates.append((dict(cfg), model, val_eval_df, metrics))

    # Select lowest validation MAE (tie-break on RMSE)
    best_idx = min(
        range(len(candidates)),
        key=lambda i: (
            candidates[i][3]["mae"] if candidates[i][3]["mae"] is not None else float("inf"),
            candidates[i][3]["rmse"] if candidates[i][3]["rmse"] is not None else float("inf"),
            i,
        ),
    )

    tuning_df = pd.DataFrame(tuning_rows)
    tuning_df.loc[best_idx, "selected"] = True

    best_cfg, best_model, best_val_forecasts, best_val_metrics = candidates[best_idx]
    best_val_metrics = dict(best_val_metrics)
    best_val_metrics["split"] = "validation"
    best_val_metrics["model_config"] = best_model.get_model_config()

    return tuning_df, best_cfg, best_model, best_val_forecasts, best_val_metrics


def build_model_comparison_table(
    model_results: Iterable[tuple[str, pd.DataFrame, dict[str, Any]]],
) -> pd.DataFrame:
    """Build a model comparison table after verifying identical evaluation timestamps."""
    items = list(model_results)
    if not items:
        raise ValueError("model_results cannot be empty.")

    ref_name, ref_df, _ = items[0]
    ref_origins = pd.to_datetime(ref_df["forecast_origin"]).reset_index(drop=True)
    ref_targets = pd.to_datetime(ref_df["target_timestamp"]).reset_index(drop=True)
    ref_actuals = pd.to_numeric(ref_df["actual"], errors="coerce").reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    for name, df, metrics in items:
        cur_origins = pd.to_datetime(df["forecast_origin"]).reset_index(drop=True)
        cur_targets = pd.to_datetime(df["target_timestamp"]).reset_index(drop=True)
        cur_actuals = pd.to_numeric(df["actual"], errors="coerce").reset_index(drop=True)

        if not ref_origins.equals(cur_origins) or not ref_targets.equals(cur_targets):
            raise ValueError(
                f"Forecast timestamps for '{name}' do not match baseline '{ref_name}'."
            )
        if not ref_actuals.equals(cur_actuals):
            raise ValueError(
                f"Actual target series for '{name}' differs from '{ref_name}'."
            )

        rows.append(
            {
                "model": name,
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "peak_hour_mae": metrics["peak_hour_mae"],
                "peak_hour_evaluable_count": metrics["peak_hour_evaluable_count"],
                "prediction_coverage": metrics["prediction_coverage"],
                "evaluation_coverage": metrics["evaluation_coverage"],
                "runtime_seconds": metrics["runtime_seconds"],
                "evaluable_count": metrics["evaluable_count"],
                "total_forecast_count": metrics["total_forecast_count"],
            }
        )

    return pd.DataFrame(rows)


def run_lightgbm_pipeline(
    config_path: str | Path = "configs/config.yaml",
) -> dict[str, Any]:
    """Run leakage check, validation tuning, model persistence, and baseline comparison."""
    config = load_config(config_path)
    paths_cfg = config.get("paths", {})
    data_cfg = config.get("data", {})
    feat_cfg = config.get("features", {})
    lgb_cfg = config.get("models", {}).get("lightgbm", {})

    processed_dir = Path(paths_cfg.get("processed_dir", "data/processed"))
    forecasts_dir = Path(paths_cfg.get("forecasts_dir", "artifacts/forecasts"))
    metrics_dir = Path(paths_cfg.get("metrics_dir", "artifacts/metrics"))
    models_dir = Path(paths_cfg.get("models_dir", "artifacts/models"))
    target_col = data_cfg.get("target_col", "cnt")

    raw_train = pd.read_parquet(processed_dir / "train.parquet")
    raw_val = pd.read_parquet(processed_dir / "validation.parquet")
    raw_test = pd.read_parquet(processed_dir / "test.parquet")

    train_features = pd.read_parquet(
        feat_cfg.get("train_features_path", processed_dir / "train_features.parquet")
    )
    val_features = pd.read_parquet(
        feat_cfg.get("validation_features_path", processed_dir / "validation_features.parquet")
    )
    test_features = pd.read_parquet(
        feat_cfg.get("test_features_path", processed_dir / "test_features.parquet")
    )

    # Stop immediately if any leakage check fails
    verify_split_leakage_safety(
        train_features=train_features,
        val_features=val_features,
        test_features=test_features,
        raw_train_df=raw_train,
        raw_val_df=raw_val,
        raw_test_df=raw_test,
    )

    tuning_configs = lgb_cfg.get("tuning_configs", list(DEFAULT_TUNING_CONFIGS))
    random_state = int(lgb_cfg.get("random_state", 42))
    n_jobs = int(lgb_cfg.get("n_jobs", 1))

    # Validation-only tuning (test_features is never passed here)
    tuning_df, selected_cfg, best_model, val_forecasts, val_metrics = (
        tune_lightgbm_on_validation(
            train_features_df=train_features,
            val_features_df=val_features,
            tuning_configs=tuning_configs,
            random_state=random_state,
            n_jobs=n_jobs,
            target_col=target_col,
        )
    )

    # Final holdout test evaluation using the validation-selected model without refitting on test
    pred_start = time.perf_counter()
    test_preds_only = best_model.predict_from_features(test_features)
    test_predict_runtime = time.perf_counter() - pred_start
    test_forecasts = attach_actuals_for_evaluation(
        predictions_df=test_preds_only,
        actuals_df=test_features[["target_timestamp", target_col]],
        timestamp_col="target_timestamp",
        actual_col=target_col,
    )
    test_metrics = compute_forecast_metrics(
        forecast_df=test_forecasts,
        runtime_seconds=test_predict_runtime,
    )
    test_metrics["split"] = "test"
    test_metrics["model_config"] = best_model.get_model_config()

    # Load Seasonal Naive baseline artifacts for comparison on identical timestamps
    sn_val_forecasts = pd.read_parquet(forecasts_dir / "seasonal_naive_validation.parquet")
    sn_test_forecasts = pd.read_parquet(forecasts_dir / "seasonal_naive_test.parquet")
    sn_val_metrics = json.loads(
        (metrics_dir / "seasonal_naive_validation.json").read_text(encoding="utf-8")
    )
    sn_test_metrics = json.loads(
        (metrics_dir / "seasonal_naive_test.json").read_text(encoding="utf-8")
    )

    comparison_val = build_model_comparison_table(
        [
            ("seasonal_naive", sn_val_forecasts, sn_val_metrics),
            ("lightgbm", val_forecasts, val_metrics),
        ]
    )
    comparison_test = build_model_comparison_table(
        [
            ("seasonal_naive", sn_test_forecasts, sn_test_metrics),
            ("lightgbm", test_forecasts, test_metrics),
        ]
    )

    # Save all required artifacts
    forecasts_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    val_forecast_path = forecasts_dir / "lightgbm_validation.parquet"
    test_forecast_path = forecasts_dir / "lightgbm_test.parquet"
    val_metrics_path = metrics_dir / "lightgbm_validation.json"
    test_metrics_path = metrics_dir / "lightgbm_test.json"
    tuning_csv_path = metrics_dir / "lightgbm_tuning.csv"
    comp_val_csv_path = metrics_dir / "model_comparison_validation.csv"
    comp_test_csv_path = metrics_dir / "model_comparison_test.csv"
    model_path = models_dir / "lightgbm_model.joblib"
    model_config_path = models_dir / "lightgbm_config.json"

    val_forecasts.to_parquet(val_forecast_path, index=False)
    test_forecasts.to_parquet(test_forecast_path, index=False)
    save_metrics_json(val_metrics, val_metrics_path)
    save_metrics_json(test_metrics, test_metrics_path)
    tuning_df.to_csv(tuning_csv_path, index=False)
    comparison_val.to_csv(comp_val_csv_path, index=False)
    comparison_test.to_csv(comp_test_csv_path, index=False)
    best_model.save(model_path=model_path, config_path=model_config_path)

    return {
        "train_sample_count": best_model.train_sample_count_,
        "excluded_missing_label_count": best_model.excluded_missing_label_count_,
        "feature_count": len(best_model.feature_names_in_),
        "feature_columns": best_model.feature_names_in_,
        "selected_config": selected_cfg,
        "tuning_results": tuning_df,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "comparison_validation": comparison_val,
        "comparison_test": comparison_test,
        "paths": {
            "validation_forecasts": str(val_forecast_path),
            "test_forecasts": str(test_forecast_path),
            "validation_metrics": str(val_metrics_path),
            "test_metrics": str(test_metrics_path),
            "tuning_csv": str(tuning_csv_path),
            "comparison_validation": str(comp_val_csv_path),
            "comparison_test": str(comp_test_csv_path),
            "model": str(model_path),
            "model_config": str(model_config_path),
        },
    }


if __name__ == "__main__":
    output = run_lightgbm_pipeline()
    print("Training samples:", output["train_sample_count"])
    print("Feature count:", output["feature_count"])
    print("\nTuning Results (Validation):")
    print(output["tuning_results"].to_string(index=False))
    print("\nValidation Comparison:")
    print(output["comparison_validation"].to_string(index=False))
    print("\nFinal Holdout Test Comparison:")
    print(output["comparison_test"].to_string(index=False))
