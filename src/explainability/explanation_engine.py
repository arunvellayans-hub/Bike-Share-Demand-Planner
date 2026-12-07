"""Unified offline explainability engine and JSON artifact generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from src.data.load_data import load_config
from src.explainability.comparable_days import compute_comparable_day_stats
from src.explainability.model_adapters import (
    HoltWintersExplanationAdapter,
    LightGBMExplanationAdapter,
    SeasonalNaiveExplanationAdapter,
)
from src.explainability.reliability import assess_forecast_reliability
from src.explainability.templates import render_daily_explanation, render_peak_explanation
from src.features.calendar_features import extract_calendar_reference, generate_calendar_features
from src.models.lightgbm_model import LightGBMForecaster
from src.models.seasonal_naive import SeasonalNaiveForecaster
from src.utils.display import apply_non_negative_display_layer

EXPLANATION_VERSION = "1.0.0"


class ExplanationEngine:
    """Model-faithful explanation engine for LightGBM, Seasonal Naive, and Holt-Winters."""

    def __init__(
        self,
        history_df: pd.DataFrame,
        calendar_reference: pd.DataFrame | None = None,
        timestamp_col: str = "timestamp",
        target_col: str = "cnt",
    ) -> None:
        self.history_df = history_df.copy()
        self.timestamp_col = timestamp_col
        self.target_col = target_col
        self.calendar_reference = (
            calendar_reference
            if calendar_reference is not None
            else extract_calendar_reference(self.history_df, timestamp_col=timestamp_col)
        )

    def _get_target_calendar_profile(self, forecast_origin: pd.Timestamp) -> dict[str, int]:
        cal_row = generate_calendar_features(
            [forecast_origin], calendar_reference=self.calendar_reference
        ).iloc[0]
        return {
            "is_holiday": int(cal_row["is_holiday"]),
            "is_weekend": int(cal_row["is_weekend"]),
            "is_workingday": int(cal_row["is_workingday"]),
            "season": int(cal_row["season"]),
        }

    def explain_forecast_day(
        self,
        model_name: str,
        adapter: Any,
        forecast_origin: pd.Timestamp | str,
    ) -> dict[str, Any]:
        """Generate a complete, validated JSON-ready explanation for one midnight origin."""
        origin_ts = pd.Timestamp(forecast_origin)
        if origin_ts.hour != 0 or origin_ts.minute != 0 or origin_ts.second != 0:
            raise ValueError(f"forecast_origin must be midnight (00:00:00), got {origin_ts}")

        # Strictly slice historical observations prior to forecast_origin
        ts_series = pd.to_datetime(self.history_df[self.timestamp_col], errors="raise")
        strict_history = self.history_df.loc[ts_series < origin_ts].copy()

        target_profile = self._get_target_calendar_profile(origin_ts)
        comparable_stats = compute_comparable_day_stats(
            history_df=strict_history,
            forecast_origin=origin_ts,
            target_calendar_profile=target_profile,
            timestamp_col=self.timestamp_col,
            target_col=self.target_col,
        )

        adapter_out = adapter.explain_origin(
            history_df=strict_history,
            forecast_origin=origin_ts,
            calendar_reference=self.calendar_reference,
        )
        raw_preds_df: pd.DataFrame = adapter_out["predictions_df"]
        display_preds_df = apply_non_negative_display_layer(raw_preds_df)
        feature_frame: pd.DataFrame | None = adapter_out.get("feature_frame")

        reliability = assess_forecast_reliability(
            model_name=model_name,
            forecast_origin=origin_ts,
            target_calendar_profile=target_profile,
            comparable_stats=comparable_stats,
            predictions_df=raw_preds_df,
            history_df=strict_history,
            feature_frame=feature_frame,
            model_fit_succeeded=bool(adapter_out.get("fit_succeeded", True)),
            model_failure_reason=adapter_out.get("failure_reason"),
            timestamp_col=self.timestamp_col,
            target_col=self.target_col,
        )

        # Select top 3 predicted peaks strictly from display predictions (never actuals!)
        avail_preds = display_preds_df.loc[
            display_preds_df["prediction_available"].astype(bool)
        ].copy()
        avail_preds["hour"] = pd.to_datetime(avail_preds["target_timestamp"]).dt.hour
        top3 = avail_preds.sort_values(
            ["display_prediction", "hour"], ascending=[False, True], kind="mergesort"
        ).head(3)

        hourly_factors = adapter_out.get("hourly_factors", {})
        peaks_rendered: list[dict[str, Any]] = []
        for rank_idx, (_, peak_row) in enumerate(top3.iterrows(), start=1):
            hr = int(peak_row["hour"])
            disp_val = float(peak_row["display_prediction"])
            raw_val = float(peak_row["raw_prediction"])
            ts_str = pd.Timestamp(peak_row["target_timestamp"]).strftime("%Y-%m-%d %H:%M:%S")
            comp_hr_mean = comparable_stats.hourly_reference_mean.get(hr)
            hr_payload = hourly_factors.get(hr, {})
            peaks_rendered.append(
                render_peak_explanation(
                    model_identifier=adapter_out["model_identifier"],
                    rank=rank_idx,
                    hour=hr,
                    target_timestamp=ts_str,
                    predicted_value=disp_val,
                    comparable_hour_mean=comp_hr_mean,
                    hour_payload=hr_payload,
                    reliability=reliability,
                    raw_predicted_value=raw_val,
                )
            )

        avail_mask = display_preds_df["prediction_available"].astype(bool)
        available_hours = [
            int(h)
            for h in pd.to_datetime(
                display_preds_df.loc[avail_mask, "target_timestamp"]
            ).dt.hour.tolist()
        ]
        display_daily_total = (
            round(float(display_preds_df.loc[avail_mask, "display_prediction"].sum()), 2)
            if avail_mask.any()
            else None
        )
        raw_daily_total = adapter_out.get("daily_predicted_total")
        clipped_hours_count = int(display_preds_df["was_clipped"].sum())

        daily_rendered = render_daily_explanation(
            model_identifier=adapter_out["model_identifier"],
            forecast_date=origin_ts.strftime("%Y-%m-%d"),
            predicted_daily_total=display_daily_total,
            comparable_stats=comparable_stats,
            daily_factors=adapter_out.get("daily_factors", []),
            reliability=reliability,
            adapter_payload=adapter_out,
            peaks=peaks_rendered,
            raw_predicted_daily_total=raw_daily_total,
            clipped_hours_count=clipped_hours_count,
            available_hours=available_hours,
        )

        # Build traceable fact sources without exposing actual future rentals
        fact_sources = sorted(
            {
                factor["source_reference"]
                for factor in adapter_out.get("daily_factors", [])
                if "source_reference" in factor
            }
        )
        predicted_values_records = [
            {
                "target_timestamp": pd.Timestamp(row["target_timestamp"]).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "hour": int(pd.Timestamp(row["target_timestamp"]).hour),
                "prediction": (
                    round(float(row["raw_prediction"]), 4)
                    if bool(row["prediction_available"])
                    else None
                ),
                "raw_prediction": (
                    round(float(row["raw_prediction"]), 4)
                    if bool(row["prediction_available"])
                    else None
                ),
                "display_prediction": (
                    round(float(row["display_prediction"]), 4)
                    if bool(row["prediction_available"])
                    else None
                ),
                "was_clipped": bool(row["was_clipped"]),
                "display_status": str(row["display_status"]),
                "prediction_available": bool(row["prediction_available"]),
            }
            for _, row in display_preds_df.iterrows()
        ]

        return {
            "explanation_version": EXPLANATION_VERSION,
            "forecast_origin": origin_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "forecast_date": origin_ts.strftime("%Y-%m-%d"),
            "model_identifier": adapter_out["model_identifier"],
            "model_version": adapter_out["model_version"],
            "calendar_profile": target_profile,
            "predicted_values": predicted_values_records,
            "daily_explanation": daily_rendered,
            "top_three_peaks": peaks_rendered,
            "comparable_day_stats": comparable_stats.to_dict(),
            "reliability": reliability.to_dict(),
            "fact_sources": fact_sources,
            "reconciliation": adapter_out.get("reconciliation", {}),
            "model_limitations": adapter_out.get("model_limitations", []),
        }


def save_explanation_artifact(
    explanation: Mapping[str, Any],
    output_dir: str | Path = "artifacts/explanations",
) -> Path:
    """Save explanation JSON under ``{output_dir}/{model_identifier}/{forecast_date}.json``."""
    model_id = str(explanation["model_identifier"])
    forecast_date = str(explanation["forecast_date"])
    target_path = Path(output_dir) / model_id / f"{forecast_date}.json"
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(explanation, indent=2) + "\n", encoding="utf-8")
    return target_path


def run_explainability_pipeline(
    config_path: str | Path = "configs/config.yaml",
    demo_dates: Sequence[str] = (
        "2012-11-06",  # Unusual day: 7 days post-Sandy outage (13 missing SN hours)
        "2012-11-14",  # Normal validation weekday
        "2012-11-22",  # Unusual day: Thanksgiving holiday
        "2012-12-12",  # Normal holdout weekday
        "2012-12-25",  # Unusual day: Christmas holiday + missing actual hour
    ),
) -> dict[str, Any]:
    """Generate offline explanation JSON artifacts for all validation & test origins.

    Generates full 56-day coverage for ``lightgbm`` (selected champion) and
    ``seasonal_naive``, plus representative normal/unusual/holiday artifacts for
    ``holt_winters`` (keeping CPU execution fast while preserving all forecast
    and selection artifacts untouched).
    """
    config = load_config(config_path)
    paths_cfg = config.get("paths", {})
    data_cfg = config.get("data", {})
    hw_cfg = config.get("models", {}).get("holt_winters", {})

    processed_dir = Path(paths_cfg.get("processed_dir", "data/processed"))
    models_dir = Path(paths_cfg.get("models_dir", "artifacts/models"))
    metrics_dir = Path(paths_cfg.get("metrics_dir", "artifacts/metrics"))
    explanations_dir = Path(paths_cfg.get("explanations_dir", "artifacts/explanations"))

    timestamp_col = data_cfg.get("timestamp_col", "timestamp")
    target_col = data_cfg.get("target_col", "cnt")

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "validation.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    engine = ExplanationEngine(
        history_df=full_df,
        timestamp_col=timestamp_col,
        target_col=target_col,
    )

    lgb_model = LightGBMForecaster.load(models_dir / "lightgbm_model.joblib")
    lgb_adapter = LightGBMExplanationAdapter(lgb_model)

    sn_model = SeasonalNaiveForecaster(
        season_length_hours=int(
            config.get("models", {}).get("seasonal_naive", {}).get("season_length_hours", 168)
        )
    )
    sn_adapter = SeasonalNaiveExplanationAdapter(sn_model)

    hw_val_metrics = json.loads(
        (metrics_dir / "holt_winters_validation.json").read_text(encoding="utf-8")
    )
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

    all_origins = pd.date_range("2012-11-06", "2012-12-31", freq="D")
    saved_counts: dict[str, int] = {"lightgbm": 0, "seasonal_naive": 0, "holt_winters": 0}

    for origin_ts in all_origins:
        for model_key, adapter in (("lightgbm", lgb_adapter), ("seasonal_naive", sn_adapter)):
            exp = engine.explain_forecast_day(
                model_name=model_key,
                adapter=adapter,
                forecast_origin=origin_ts,
            )
            save_explanation_artifact(exp, output_dir=explanations_dir)
            saved_counts[model_key] += 1

    for date_str in demo_dates:
        exp_hw = engine.explain_forecast_day(
            model_name="holt_winters",
            adapter=hw_adapter,
            forecast_origin=pd.Timestamp(date_str),
        )
        save_explanation_artifact(exp_hw, output_dir=explanations_dir)
        saved_counts["holt_winters"] += 1

    return {
        "explanations_dir": str(explanations_dir),
        "saved_counts": saved_counts,
        "demo_dates": list(demo_dates),
    }


if __name__ == "__main__":
    summary = run_explainability_pipeline()
    print("Explainability pipeline complete:", summary)
