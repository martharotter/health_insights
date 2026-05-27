"""Tests for utils.py pure functions."""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import pytest

import utils


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def df() -> pd.DataFrame:
    """Valid filtered dataframe with 10 rows covering all BMI and disorder categories."""
    return pd.DataFrame({
        "Sleep Duration":          [7.0, 6.5, 8.0, 5.5, 7.5, 6.0, 8.5, 7.0, 6.0, 7.5],
        "Quality of Sleep":        [8,   6,   9,   4,   8,   5,   9,   7,   5,   8  ],
        "Physical Activity Level": [80,  40,  90,  20,  70,  30,  85,  60,  25,  75 ],
        "Stress Level":            [3,   7,   2,   9,   4,   8,   2,   5,   8,   3  ],
        "BMI Category":            [
            "Normal", "Overweight", "Normal", "Obese", "Normal",
            "Overweight", "Normal", "Normal Weight", "Obese", "Normal",
        ],
        "Heart Rate":   [65, 75, 62, 82, 68, 78, 60, 70, 80, 66],
        "Daily Steps":  [10000, 5000, 12000, 3000, 9000, 4000, 11000, 7000, 2500, 9500],
        "Sleep Disorder": [
            "None", "Insomnia", "None", "Sleep Apnea", "None",
            "Insomnia", "None", "None", "Sleep Apnea", "None",
        ],
    })


# ── load_and_filter ───────────────────────────────────────────────────────────

class TestLoadAndFilter:
    def test_returns_required_columns_only(self, df: pd.DataFrame) -> None:
        extra = df.copy()
        extra["Gender"] = "Male"
        extra["Age"] = 30
        result = utils.load_and_filter(extra)
        assert list(result.columns) == utils.REQUIRED_COLUMNS

    def test_returns_copy(self, df: pd.DataFrame) -> None:
        result = utils.load_and_filter(df)
        result["Sleep Duration"] = 0
        assert df["Sleep Duration"].iloc[0] != 0

    def test_valid_df_passes(self, df: pd.DataFrame) -> None:
        result = utils.load_and_filter(df)
        assert len(result) == len(df)

    def test_missing_single_column_raises(self, df: pd.DataFrame) -> None:
        incomplete = df.drop(columns=["Stress Level"])
        with pytest.raises(ValueError, match="Stress Level"):
            utils.load_and_filter(incomplete)

    def test_missing_multiple_columns_raises(self, df: pd.DataFrame) -> None:
        incomplete = df.drop(columns=["Stress Level", "Heart Rate"])
        with pytest.raises(ValueError, match="Stress Level"):
            utils.load_and_filter(incomplete)

    def test_empty_df_with_correct_columns_passes(self, df: pd.DataFrame) -> None:
        empty = df.iloc[0:0]
        result = utils.load_and_filter(empty)
        assert result.empty
        assert list(result.columns) == utils.REQUIRED_COLUMNS


# ── compute_summary_stats ─────────────────────────────────────────────────────

class TestComputeSummaryStats:
    def test_avg_sleep_correct(self, df: pd.DataFrame) -> None:
        result = utils.compute_summary_stats(df)
        expected = round(float(df["Sleep Duration"].mean()), 1)
        assert result["avg_sleep"] == expected

    def test_avg_stress_correct(self, df: pd.DataFrame) -> None:
        result = utils.compute_summary_stats(df)
        expected = round(float(df["Stress Level"].mean()), 1)
        assert result["avg_stress"] == expected

    def test_avg_steps_is_int(self, df: pd.DataFrame) -> None:
        result = utils.compute_summary_stats(df)
        assert isinstance(result["avg_steps"], int)

    def test_avg_steps_correct(self, df: pd.DataFrame) -> None:
        result = utils.compute_summary_stats(df)
        assert result["avg_steps"] == int(df["Daily Steps"].mean())

    def test_pct_disorder_excludes_none(self, df: pd.DataFrame) -> None:
        # 4 rows have a real disorder (Insomnia x2, Sleep Apnea x2)
        result = utils.compute_summary_stats(df)
        assert result["pct_disorder"] == 40.0

    def test_pct_disorder_case_insensitive(self, df: pd.DataFrame) -> None:
        df_lower = df.copy()
        df_lower["Sleep Disorder"] = df_lower["Sleep Disorder"].str.lower()
        result = utils.compute_summary_stats(df_lower)
        assert result["pct_disorder"] == 40.0

    def test_all_none_disorders_gives_zero_pct(self, df: pd.DataFrame) -> None:
        healthy = df.copy()
        healthy["Sleep Disorder"] = "None"
        result = utils.compute_summary_stats(healthy)
        assert result["pct_disorder"] == 0.0

    def test_all_disorders_gives_100_pct(self, df: pd.DataFrame) -> None:
        all_sick = df.copy()
        all_sick["Sleep Disorder"] = "Insomnia"
        result = utils.compute_summary_stats(all_sick)
        assert result["pct_disorder"] == 100.0


# ── compute_insights ──────────────────────────────────────────────────────────

class TestComputeInsights:
    def test_pearson_r_in_valid_range(self, df: pd.DataFrame) -> None:
        result = utils.compute_insights(df)
        assert -1.0 <= result["pearson_r"] <= 1.0

    def test_pearson_r_negative_for_stress_sleep(self, df: pd.DataFrame) -> None:
        # Higher stress → lower sleep quality, so r should be negative
        result = utils.compute_insights(df)
        assert result["pearson_r"] < 0

    def test_pearson_r_perfect_negative_correlation(self) -> None:
        n = 20
        perfect = pd.DataFrame({
            "Sleep Duration":          [7.0] * n,
            "Quality of Sleep":        list(range(n, 0, -1)),
            "Physical Activity Level": list(range(1, n + 1)),
            "Stress Level":            list(range(1, n + 1)),
            "BMI Category":            ["Normal"] * n,
            "Heart Rate":              [70] * n,
            "Daily Steps":             [7000] * n,
            "Sleep Disorder":          ["None"] * n,
        })
        result = utils.compute_insights(perfect)
        assert result["pearson_r"] == -1.0

    def test_sleep_quartiles_are_positive(self, df: pd.DataFrame) -> None:
        result = utils.compute_insights(df)
        assert result["top_q_sleep"] > 0
        assert result["bottom_q_sleep"] > 0

    def test_pct_intervention_in_valid_range(self, df: pd.DataFrame) -> None:
        result = utils.compute_insights(df)
        assert 0.0 <= result["pct_intervention"] <= 100.0

    def test_all_keys_present(self, df: pd.DataFrame) -> None:
        result = utils.compute_insights(df)
        assert set(result.keys()) == {
            "pearson_r", "top_q_sleep", "bottom_q_sleep", "pct_intervention"
        }


# ── build_dataset_summary ─────────────────────────────────────────────────────

class TestBuildDatasetSummary:
    def test_returns_valid_json(self, df: pd.DataFrame) -> None:
        stats = utils.compute_summary_stats(df)
        insights = utils.compute_insights(df)
        result = utils.build_dataset_summary(df, stats, insights)
        parsed = json.loads(result)  # raises if invalid
        assert isinstance(parsed, dict)

    def test_shape_correct(self, df: pd.DataFrame) -> None:
        stats = utils.compute_summary_stats(df)
        insights = utils.compute_insights(df)
        parsed = json.loads(utils.build_dataset_summary(df, stats, insights))
        assert parsed["shape"]["rows"] == len(df)
        assert parsed["shape"]["columns"] == len(df.columns)

    def test_expected_top_level_keys(self, df: pd.DataFrame) -> None:
        stats = utils.compute_summary_stats(df)
        insights = utils.compute_insights(df)
        parsed = json.loads(utils.build_dataset_summary(df, stats, insights))
        assert {"shape", "numeric_means", "bmi_distribution",
                "sleep_disorder_distribution", "summary_metrics", "insights"} \
               <= parsed.keys()


# ── Chart builders (smoke tests) ──────────────────────────────────────────────

class TestChartBuilders:
    def test_scatter_returns_figure(self, df: pd.DataFrame) -> None:
        fig = utils.build_scatter_chart(df)
        assert isinstance(fig, go.Figure)

    def test_bar_returns_figure(self, df: pd.DataFrame) -> None:
        fig = utils.build_bar_chart(df)
        assert isinstance(fig, go.Figure)

    def test_heatmap_returns_figure(self, df: pd.DataFrame) -> None:
        fig = utils.build_heatmap(df)
        assert isinstance(fig, go.Figure)

    def test_scatter_has_correct_title(self, df: pd.DataFrame) -> None:
        fig = utils.build_scatter_chart(df)
        assert "Stress" in fig.layout.title.text

    def test_bar_has_correct_title(self, df: pd.DataFrame) -> None:
        fig = utils.build_bar_chart(df)
        assert "BMI" in fig.layout.title.text

    def test_heatmap_has_correct_title(self, df: pd.DataFrame) -> None:
        fig = utils.build_heatmap(df)
        assert "Correlation" in fig.layout.title.text
