"""Read-only artifact loader and on-demand Holt-Winters explanation fallback."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.data.load_data import load_config
from src.explainability.explanation_engine import ExplanationEngine
from src.explainability.model_adapters import HoltWintersExplanationAdapter
from src.utils.display import apply_non_negative_display_layer

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "lightgbm": "LightGBM (Selected)",
    "holt_winters": "Holt-Winters",
    "seasonal_naive": "Seasonal Naive",
}

MODEL_ORDER: list[str] = ["lightgbm", "holt_winters", "seasonal_naive"]


@dataclass(frozen=True)
class AppMetadata:
    selected_model: str
    available_dates: list[str]
    validation_dates: list[str]
    test_dates: list[str]
    default_date: str


def _resolve_root(root: Path | None = None) -> Path:
    return root if root is not None else PROJECT_ROOT


@st.cache_data(show_spinner=False)
def load_app_metadata(root_str: str | None = None) -> AppMetadata:
    """Load frozen selection metadata and available validation/test dates."""
    root = _resolve_root(Path(root_str) if root_str else None)
    selection_path = root / "artifacts" / "metrics" / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    selected_model = str(selection.get("selected_model", "lightgbm"))

    val_df = pd.read_parquet(root / "artifacts" / "forecasts" / "lightgbm_validation.parquet")
    test_df = pd.read_parquet(root / "artifacts" / "forecasts" / "lightgbm_test.parquet")

    val_dates = sorted(pd.to_datetime(val_df["forecast_origin"]).dt.strftime("%Y-%m-%d").unique().tolist())
    test_dates = sorted(pd.to_datetime(test_df["forecast_origin"]).dt.strftime("%Y-%m-%d").unique().tolist())
    all_dates = val_dates + test_dates
    default_date = "2012-12-12" if "2012-12-12" in all_dates else all_dates[-1]

    return AppMetadata(
        selected_model=selected_model,
        available_dates=all_dates,
        validation_dates=val_dates,
        test_dates=test_dates,
        default_date=default_date,
    )


def get_split_for_date(date_str: str, meta: AppMetadata) -> str:
    if date_str in meta.validation_dates:
        return "validation"
    if date_str in meta.test_dates:
        return "test"
    raise ValueError(f"Date {date_str} is outside validation and test splits.")


@st.cache_data(show_spinner=False)
def load_forecast_day(model_name: str, date_str: str, root_str: str | None = None) -> pd.DataFrame:
    """Load 24-hour forecast + actuals for one model and origin date without modifying artifacts."""
    root = _resolve_root(Path(root_str) if root_str else None)
    meta = load_app_metadata(str(root))
    split = get_split_for_date(date_str, meta)
    parquet_path = root / "artifacts" / "forecasts" / f"{model_name}_{split}.parquet"
    df = pd.read_parquet(parquet_path)

    df["origin_date"] = pd.to_datetime(df["forecast_origin"]).dt.strftime("%Y-%m-%d")
    day_df = df.loc[df["origin_date"] == date_str].copy()
    day_df["target_timestamp"] = pd.to_datetime(day_df["target_timestamp"])
    day_df = day_df.sort_values("target_timestamp").reset_index(drop=True)
    day_df["hour"] = day_df["target_timestamp"].dt.hour

    display_df = apply_non_negative_display_layer(day_df)
    display_df["actual_available"] = display_df["actual"].notna()
    return display_df


@st.cache_resource(show_spinner=False)
def _get_hw_on_demand_resources(root_str: str) -> tuple[ExplanationEngine, HoltWintersExplanationAdapter]:
    """Initialize read-only ExplanationEngine and HoltWintersExplanationAdapter once."""
    root = Path(root_str)
    config = load_config(root / "configs" / "config.yaml")
    paths_cfg = config.get("paths", {})
    data_cfg = config.get("data", {})
    hw_cfg = config.get("models", {}).get("holt_winters", {})

    processed_dir = root / paths_cfg.get("processed_dir", "data/processed")
    metrics_dir = root / paths_cfg.get("metrics_dir", "artifacts/metrics")

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "validation.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    engine = ExplanationEngine(
        history_df=full_df,
        timestamp_col=data_cfg.get("timestamp_col", "timestamp"),
        target_col=data_cfg.get("target_col", "cnt"),
    )

    hw_val_metrics = json.loads((metrics_dir / "holt_winters_validation.json").read_text(encoding="utf-8"))
    hw_info = hw_val_metrics["model_info"]
    learned_dict = hw_info["learned_parameters"]
    hw_params = [learned_dict["smoothing_level"]]
    if hw_info["trend"] == "add":
        hw_params.append(learned_dict["smoothing_trend"])
    hw_params.append(learned_dict["smoothing_seasonal"])
    if hw_info.get("damped_trend"):
        hw_params.append(learned_dict["damping_trend"])

    hw_adapter = HoltWintersExplanationAdapter(
        trend=(hw_info["trend"] == "add"),
        damped_trend=bool(hw_info.get("damped_trend", False)),
        seasonal_periods=int(hw_info.get("seasonal_periods", 168)),
        history_window_days=hw_cfg.get("history_window_days", 42),
        learned_params=hw_params,
        config_label=str(hw_info.get("config_label", "Config A")),
    )
    return engine, hw_adapter


@st.cache_data(show_spinner=False)
def load_explanation_day(model_name: str, date_str: str, root_str: str | None = None) -> dict[str, Any]:
    """Load pre-generated explanation JSON, or compute Holt-Winters explanation in memory."""
    root = _resolve_root(Path(root_str) if root_str else None)
    json_path = root / "artifacts" / "explanations" / model_name / f"{date_str}.json"
    if json_path.exists():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        payload["_artifact_source"] = "precomputed"
        return payload

    if model_name == "holt_winters":
        engine, hw_adapter = _get_hw_on_demand_resources(str(root))
        payload = engine.explain_forecast_day(
            model_name="holt_winters",
            adapter=hw_adapter,
            forecast_origin=pd.Timestamp(date_str),
        )
        payload["_artifact_source"] = "on_demand"
        return payload

    raise FileNotFoundError(f"Missing explanation artifact for {model_name} on {date_str}: {json_path}")


def build_hourly_view(forecast_df: pd.DataFrame, explanation: dict[str, Any]) -> pd.DataFrame:
    """Combine hourly forecast predictions, actuals, and comparable-day mean into one DataFrame."""
    comp_mean_map: dict[int, float] = {}
    raw_map = explanation.get("comparable_day_stats", {}).get("hourly_reference_mean", {}) or {}
    for k, v in raw_map.items():
        comp_mean_map[int(k)] = float(v)

    df = forecast_df.copy()
    df["hour_label"] = df["hour"].map(lambda h: f"{int(h):02d}:00")
    df["comparable_mean"] = df["hour"].map(lambda h: comp_mean_map.get(int(h), float("nan")))
    return df


@st.cache_data(show_spinner=False)
def load_selection_report(root_str: str | None = None) -> dict[str, Any]:
    """Load frozen selection.json artifact."""
    root = _resolve_root(Path(root_str) if root_str else None)
    return json.loads((root / "artifacts" / "metrics" / "selection.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_model_holdout_summary(model_name: str, root_str: str | None = None) -> dict[str, Any]:
    """Load frozen aggregate holdout test metrics for one model."""
    root = _resolve_root(Path(root_str) if root_str else None)
    metrics_path = root / "artifacts" / "metrics" / f"{model_name}_test.json"
    return json.loads(metrics_path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_split_comparison(split: str, root_str: str | None = None) -> pd.DataFrame:
    """Load frozen validation or test comparison CSV."""
    root = _resolve_root(Path(root_str) if root_str else None)
    filename = "final_validation_comparison.csv" if split == "validation" else "final_test_comparison.csv"
    df = pd.read_csv(root / "artifacts" / "metrics" / filename)
    order_map = {m: idx for idx, m in enumerate(MODEL_ORDER)}
    df["_order"] = df["model"].map(lambda m: order_map.get(m, 99))
    return df.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_split_daily_errors(split: str, root_str: str | None = None) -> pd.DataFrame:
    """Compute per-day MAE over evaluable hours from frozen forecast Parquets."""
    root = _resolve_root(Path(root_str) if root_str else None)
    rows: list[dict[str, Any]] = []
    for model_name in MODEL_ORDER:
        df = pd.read_parquet(root / "artifacts" / "forecasts" / f"{model_name}_{split}.parquet")
        df["origin_date"] = pd.to_datetime(df["forecast_origin"]).dt.strftime("%Y-%m-%d")
        for origin_date, grp in df.groupby("origin_date", sort=True):
            valid = grp.loc[grp["prediction"].notna() & grp["actual"].notna()]
            mae = float((valid["prediction"] - valid["actual"]).abs().mean()) if not valid.empty else float("nan")
            rows.append(
                {
                    "origin_date": origin_date,
                    "model": model_name,
                    "model_label": MODEL_DISPLAY_NAMES.get(model_name, model_name),
                    "daily_mae": mae,
                    "evaluable_hours": int(len(valid)),
                }
            )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def load_tuning_tables(root_str: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load frozen validation-only tuning CSVs for LightGBM and Holt-Winters."""
    root = _resolve_root(Path(root_str) if root_str else None)
    lgb_tuning = pd.read_csv(root / "artifacts" / "metrics" / "lightgbm_tuning.csv")
    hw_tuning = pd.read_csv(root / "artifacts" / "metrics" / "holt_winters_tuning.csv")
    return lgb_tuning, hw_tuning


@st.cache_data(show_spinner=False)
def load_trust_artifacts(root_str: str | None = None) -> dict[str, Any]:
    """Load frozen acceptance, Task 9 audit, config, and packaging hash registry."""
    import re

    root = _resolve_root(Path(root_str) if root_str else None)
    acceptance = json.loads(
        (root / "artifacts" / "metrics" / "tasks_1_9_final_acceptance_report.json").read_text(encoding="utf-8")
    )
    task9_audit = json.loads(
        (root / "artifacts" / "metrics" / "task9_independent_explanation_audit.json").read_text(encoding="utf-8")
    )
    config = load_config(root / "configs" / "config.yaml")

    pkg_text = (root / "docs" / "PACKAGING_VERIFICATION.md").read_text(encoding="utf-8")
    hash_pairs = re.findall(r"(artifacts/[^\s|`]+)\D+([0-9a-f]{64})", pkg_text)
    frozen_registry = [{"Artifact": p, "SHA-256": h} for p, h in hash_pairs]

    return {
        "acceptance": acceptance,
        "task9_audit": task9_audit,
        "config": config,
        "frozen_registry": frozen_registry,
    }
