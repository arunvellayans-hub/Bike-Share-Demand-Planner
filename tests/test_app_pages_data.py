"""Tests for Model Performance and Trust & Methodology data loaders."""

from __future__ import annotations

from app.data_loader import (
    load_selection_report,
    load_split_comparison,
    load_split_daily_errors,
    load_trust_artifacts,
    load_tuning_tables,
)


def test_model_performance_loaders() -> None:
    sel = load_selection_report()
    assert sel["selected_model"] == "lightgbm"
    assert sel["frozen_before_test_reporting"] is True

    val_df = load_split_comparison("validation")
    test_df = load_split_comparison("test")
    assert list(val_df["model"]) == ["lightgbm", "holt_winters", "seasonal_naive"]
    assert list(test_df["model"]) == ["lightgbm", "holt_winters", "seasonal_naive"]
    assert bool(val_df.loc[val_df["model"] == "lightgbm", "selected"].iloc[0]) is True

    daily_err = load_split_daily_errors("validation")
    assert len(daily_err) == 28 * 3
    # 2012-11-06 Seasonal Naive has only 11/24 evaluable hours
    sn_nov6 = daily_err.loc[(daily_err["origin_date"] == "2012-11-06") & (daily_err["model"] == "seasonal_naive")]
    assert int(sn_nov6["evaluable_hours"].iloc[0]) == 11

    lgb_tune, hw_tune = load_tuning_tables()
    assert len(lgb_tune) >= 3
    assert len(hw_tune) >= 1


def test_trust_methodology_loaders() -> None:
    trust = load_trust_artifacts()
    assert trust["acceptance"]["overall_status"] == "PASS"
    assert trust["task9_audit"]["lightgbm_native_contribution_audit"]["max_reconciliation_error_all_56"] < 1e-6
    assert len(trust["frozen_registry"]) == 15


def test_app_views_import_cleanly() -> None:
    import app.streamlit_app  # noqa: F401
    import app.views.daily_planning  # noqa: F401
    import app.views.model_performance  # noqa: F401
    import app.views.trust_methodology  # noqa: F401
