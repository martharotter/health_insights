"""Pure utility functions for the Personal Health Insight Engine.

No Streamlit calls, no side effects — safe to import anywhere.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats

# ── Required columns ──────────────────────────────────────────────────────────
REQUIRED_COLUMNS: list[str] = [
    "Sleep Duration",
    "Quality of Sleep",
    "Physical Activity Level",
    "Stress Level",
    "BMI Category",
    "Heart Rate",
    "Daily Steps",
    "Sleep Disorder",
]

NUMERIC_COLUMNS: list[str] = [
    "Sleep Duration",
    "Quality of Sleep",
    "Physical Activity Level",
    "Stress Level",
    "Heart Rate",
    "Daily Steps",
]

DISORDER_NONE_VALUE: str = "None"

# ── Wellness colour palette ───────────────────────────────────────────────────
COLOR_PRIMARY = "#5a9e6f"
COLOR_LIGHT = "#8bc4a0"
COLOR_MUTED = "#a8d5b8"
COLOR_ACCENT = "#d4956a"
COLOR_WARM_BG = "#f7f3ee"
COLOR_TEXT = "#3d3530"
COLOR_GRID = "#e8e2da"

BMI_COLOR_MAP: dict[str, str] = {
    "Normal": COLOR_PRIMARY,
    "Normal Weight": COLOR_PRIMARY,
    "Overweight": COLOR_ACCENT,
    "Obese": "#c46a5a",
}

# Quartile thresholds (as fractions)
BOTTOM_QUARTILE = 0.25
TOP_QUARTILE = 0.75
BOTTOM_THIRD = 0.33
TOP_THIRD = 0.67


# ── Data loading & validation ─────────────────────────────────────────────────

def load_and_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns exist and return a filtered copy.

    Args:
        df: Raw uploaded dataframe.

    Returns:
        Dataframe containing only REQUIRED_COLUMNS, in that order.

    Raises:
        ValueError: If one or more required columns are absent.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    return df[REQUIRED_COLUMNS].copy()


# ── Summary statistics ────────────────────────────────────────────────────────

def compute_summary_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Compute the four headline metric values shown in st.metric cards.

    Args:
        df: Filtered dataframe with REQUIRED_COLUMNS present.

    Returns:
        Dict with keys: avg_sleep, avg_stress, avg_steps, pct_disorder.
    """
    has_disorder = (
        df["Sleep Disorder"].str.strip().str.lower()
        != DISORDER_NONE_VALUE.lower()
    )
    return {
        "avg_sleep": round(float(df["Sleep Duration"].mean()), 1),
        "avg_stress": round(float(df["Stress Level"].mean()), 1),
        "avg_steps": int(df["Daily Steps"].mean()),
        "pct_disorder": round(float(has_disorder.mean() * 100), 1),
    }


# ── Insight computations ──────────────────────────────────────────────────────

def compute_insights(df: pd.DataFrame) -> dict[str, Any]:
    """Derive the three evidence-backed insight values from the data.

    Args:
        df: Filtered dataframe with REQUIRED_COLUMNS present.

    Returns:
        Dict with keys: pearson_r, top_q_sleep, bottom_q_sleep, pct_intervention.
    """
    # Insight 1 — Pearson r: Stress Level vs Quality of Sleep
    r, _ = stats.pearsonr(df["Stress Level"], df["Quality of Sleep"])

    # Insight 2 — Mean sleep for top vs bottom activity quartile
    q_low = df["Physical Activity Level"].quantile(BOTTOM_QUARTILE)
    q_high = df["Physical Activity Level"].quantile(TOP_QUARTILE)
    top_q_sleep = float(
        df.loc[df["Physical Activity Level"] >= q_high, "Sleep Duration"].mean()
    )
    bottom_q_sleep = float(
        df.loc[df["Physical Activity Level"] <= q_low, "Sleep Duration"].mean()
    )

    # Insight 3 — % in bottom-third steps AND top-third stress
    steps_cutoff = df["Daily Steps"].quantile(BOTTOM_THIRD)
    stress_cutoff = df["Stress Level"].quantile(TOP_THIRD)
    in_intervention = (
        (df["Daily Steps"] <= steps_cutoff) & (df["Stress Level"] >= stress_cutoff)
    )
    pct_intervention = round(float(in_intervention.mean() * 100), 1)

    return {
        "pearson_r": round(float(r), 2),
        "top_q_sleep": round(top_q_sleep, 1),
        "bottom_q_sleep": round(bottom_q_sleep, 1),
        "pct_intervention": pct_intervention,
    }


def build_dataset_summary(
    df: pd.DataFrame,
    summary_stats: dict[str, Any],
    insights: dict[str, Any],
) -> str:
    """Serialize a compact dataset summary to JSON for the AI prompt context.

    Args:
        df: Filtered dataframe.
        summary_stats: Output of compute_summary_stats.
        insights: Output of compute_insights.

    Returns:
        JSON string suitable for embedding in an LLM prompt.
    """
    numeric_means = df[NUMERIC_COLUMNS].mean().round(2).to_dict()
    payload = {
        "shape": {"rows": len(df), "columns": len(df.columns)},
        "numeric_means": numeric_means,
        "bmi_distribution": df["BMI Category"].value_counts().to_dict(),
        "sleep_disorder_distribution": df["Sleep Disorder"].value_counts().to_dict(),
        "summary_metrics": summary_stats,
        "insights": insights,
    }
    return json.dumps(payload, indent=2)


# ── Chart builders ────────────────────────────────────────────────────────────

def build_scatter_chart(df: pd.DataFrame) -> go.Figure:
    """Scatter: Stress Level vs Quality of Sleep, coloured by BMI, with OLS trendline.

    Args:
        df: Filtered dataframe.

    Returns:
        Plotly Figure.
    """
    fig = px.scatter(
        df,
        x="Stress Level",
        y="Quality of Sleep",
        color="BMI Category",
        trendline="ols",
        title="Does Stress Affect Sleep Quality?",
        color_discrete_map=BMI_COLOR_MAP,
        labels={
            "Stress Level": "Stress Level (1–10)",
            "Quality of Sleep": "Quality of Sleep (1–10)",
        },
        opacity=0.72,
    )
    _apply_chart_style(fig)
    return fig


def build_bar_chart(df: pd.DataFrame) -> go.Figure:
    """Bar: Average Sleep Duration by BMI Category, sorted descending.

    Args:
        df: Filtered dataframe.

    Returns:
        Plotly Figure.
    """
    grouped = (
        df.groupby("BMI Category")["Sleep Duration"]
        .mean()
        .reset_index()
        .sort_values("Sleep Duration", ascending=False)
        .rename(columns={"Sleep Duration": "Avg Sleep Duration"})
    )
    fig = px.bar(
        grouped,
        x="BMI Category",
        y="Avg Sleep Duration",
        color="BMI Category",
        color_discrete_map=BMI_COLOR_MAP,
        title="Sleep Duration Across BMI Categories",
        labels={
            "Avg Sleep Duration": "Avg Sleep Duration (hrs)",
            "BMI Category": "BMI Category",
        },
        text_auto=".2f",
    )
    fig.update_traces(textposition="outside", marker_line_width=0)
    fig.update_layout(showlegend=False)
    _apply_chart_style(fig)
    return fig


def build_heatmap(df: pd.DataFrame) -> go.Figure:
    """Heatmap: Pearson correlation matrix for all numeric columns.

    Args:
        df: Filtered dataframe.

    Returns:
        Plotly Figure.
    """
    corr = df[NUMERIC_COLUMNS].corr().round(2)
    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdYlGn",
        zmin=-1,
        zmax=1,
        title="Feature Correlation Heatmap",
        aspect="auto",
    )
    fig.update_layout(
        coloraxis_colorbar=dict(title="r", tickvals=[-1, -0.5, 0, 0.5, 1]),
    )
    _apply_chart_style(fig)
    return fig


# ── Internal helpers ──────────────────────────────────────────────────────────

def _apply_chart_style(fig: go.Figure) -> None:
    """Apply the wellness aesthetic to a Plotly figure in place.

    Args:
        fig: Figure to mutate.
    """
    fig.update_layout(
        paper_bgcolor=COLOR_WARM_BG,
        plot_bgcolor="#ffffff",
        font=dict(family="Inter, Helvetica Neue, sans-serif", color=COLOR_TEXT, size=13),
        title_font=dict(size=16, color=COLOR_TEXT, family="Inter, sans-serif"),
        legend=dict(bgcolor=COLOR_WARM_BG, borderwidth=0),
        margin=dict(t=55, b=40, l=45, r=40),
    )
    fig.update_xaxes(showgrid=True, gridcolor=COLOR_GRID, tickfont=dict(size=12))
    fig.update_yaxes(showgrid=True, gridcolor=COLOR_GRID, tickfont=dict(size=12))
