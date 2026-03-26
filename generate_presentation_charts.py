#!/usr/bin/env python3
"""
Generate synthetic data and PNG charts for AI pet adoption screening presentation.
Requires: matplotlib, seaborn, plotly, pandas, numpy, kaleido (for static PNG export).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

# --- Ensure kaleido is available for plotly static export ---
def _ensure_kaleido() -> None:
    try:
        import kaleido  # noqa: F401
    except ImportError:
        print("Installing kaleido for plotly PNG export...")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "kaleido", "-q"],
            stdout=subprocess.DEVNULL,
        )


_ensure_kaleido()

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd
import seaborn as sns
import plotly.graph_objects as go
import plotly.io as pio

# --- Global styling ---
PRIMARY = "#2E86AB"
ACCENT = "#F6AE2D"
NEUTRAL = "#8D99AE"

CHARTS_DIR = Path(__file__).resolve().parent / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [
    "Helvetica Neue",
    "Arial",
    "DejaVu Sans",
    "sans-serif",
]
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 11
plt.rcParams["figure.dpi"] = 150
sns.set_theme(style="whitegrid", font="sans-serif")


def slide2_surrender_reasons() -> None:
    reasons = [
        "Behavioral Issues",
        "Housing Problems",
        "Financial Strain",
        "Allergies",
        "Lifestyle Change",
        "Too Active",
        "Health of Owner",
        "Incompatibility\nwith Pets",
    ]
    pct = [24, 17, 10, 9, 11, 8, 7, 14]
    assert sum(pct) == 100
    colors = [PRIMARY if r in ("Behavioral Issues", "Housing Problems", "Financial Strain") else NEUTRAL for r in reasons]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(reasons, pct, color=colors, edgecolor="white", linewidth=0.8)
    ax.set_ylabel("Percentage of surrenders (%)")
    ax.set_xlabel("Reason for surrender")
    ax.set_title("Why Owners Surrender Dogs to Shelters")
    ax.set_ylim(0, max(pct) * 1.15)
    for b, p in zip(bars, pct):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{p}%", ha="center", va="bottom", fontsize=9)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "slide2_surrender_rates.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def slide3_missing_heatmaps() -> None:
    rng = np.random.default_rng(42)
    n_rows, n_cols = 40, 12
    col_names = [
        "age",
        "breed",
        "dog_size",
        "health_cond",
        "income_bracket",
        "housing",
        "energy_lvl",
        "hours_home",
        "prior_pets",
        "household_sz",
        "compat_score",
        "outcome",
    ]
    before = np.zeros((n_rows, n_cols))
    # Realistic missing clusters
    before[rng.choice(n_rows, 18, replace=False), 0] = 1  # age
    before[rng.choice(n_rows, 22, replace=False), 1] = 1  # breed
    before[rng.choice(n_rows, 15, replace=False), 3] = 1  # health
    before[rng.choice(n_rows, 20, replace=False), 4] = 1  # income
    overlap_rows = rng.choice(n_rows, 10, replace=False)
    before[np.ix_(overlap_rows, [0, 3])] = 1  # overlap age + health
    before = np.clip(before, 0, 1)
    after = np.zeros_like(before)

    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("yp", ["#F9E076", "#5E2A7E"], N=256)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    for ax, data, title in zip(
        axes,
        [before, after],
        ["Before Cleaning", "After Cleaning"],
    ):
        sns.heatmap(
            data,
            ax=ax,
            cmap=cmap,
            cbar_kws={"label": "Missing (1) / Present (0)"},
            xticklabels=col_names,
            yticklabels=False,
            vmin=0,
            vmax=1,
            linewidths=0.2,
            linecolor="white",
        )
        ax.set_title(title)
        ax.set_xlabel("Feature")
    fig.suptitle("Data Cleaning: Before vs. After", y=1.02, fontsize=14)
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "slide3_data_cleaning_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def slide4_donut() -> None:
    labels = ["Kept", "Returned", "Transferred"]
    values = [62, 24, 14]
    colors = [PRIMARY, ACCENT, NEUTRAL]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.55,
                marker=dict(colors=colors, line=dict(color="white", width=2)),
                textinfo="label+percent",
                textposition="outside",
                sort=False,
            )
        ]
    )
    fig.update_layout(
        title=dict(text="Distribution of Adoption Outcomes", font=dict(size=18, family="Arial, sans-serif")),
        font=dict(family="Arial, sans-serif", size=12),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, x=0.5, xanchor="center"),
        width=1000,
        height=600,
        margin=dict(t=80, b=80),
    )
    pio.write_image(
        fig,
        CHARTS_DIR / "slide4_adoption_outcomes_donut.png",
        format="png",
        width=1000,
        height=600,
        scale=2,
    )


def slide4_correlation() -> None:
    features = [
        "age",
        "energy_level",
        "hours_home_per_day",
        "income_bracket",
        "housing_type",
        "prior_pet_ownership",
        "dog_size",
        "health_condition",
        "breed_compatibility_score",
        "return_outcome",
    ]
    rng = np.random.default_rng(7)
    n = len(features)
    # Base random PSD correlation
    a = rng.standard_normal((n, n))
    cov = a @ a.T
    d = np.sqrt(np.diag(cov))
    corr = cov / np.outer(d, d)
    # Enforce intended relationships (symmetric)
    idx = {f: i for i, f in enumerate(features)}
    pairs = [
        ("energy_level", "return_outcome", 0.42),
        ("prior_pet_ownership", "return_outcome", -0.31),
        ("hours_home_per_day", "return_outcome", -0.38),
        ("breed_compatibility_score", "return_outcome", -0.45),
        ("health_condition", "return_outcome", 0.28),
        ("age", "return_outcome", 0.22),
        ("income_bracket", "return_outcome", -0.27),
        ("dog_size", "energy_level", 0.18),
    ]
    for f1, f2, target in pairs:
        i, j = idx[f1], idx[f2]
        corr[i, j] = corr[j, i] = target
    np.fill_diagonal(corr, 1.0)
    # Nearest PSD (simple shrinkage)
    w, v = np.linalg.eigh(corr)
    w = np.maximum(w, 1e-6)
    corr_psd = (v * w) @ v.T
    d = np.sqrt(np.diag(corr_psd))
    corr_psd = corr_psd / np.outer(d, d)
    np.fill_diagonal(corr_psd, 1.0)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(
        corr_psd,
        ax=ax,
        xticklabels=features,
        yticklabels=features,
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Pearson r"},
    )
    ax.set_title("Feature Correlation Heatmap")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "slide4_feature_correlation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def slide5_return_by_income() -> None:
    income_brackets = ["<$30k", "$30k–$50k", "$50k–$75k", "$75k–$100k", "$100k+"]
    return_income = [38, 29, 21, 14, 9]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(income_brackets, return_income, color=PRIMARY, edgecolor="white")
    ax.set_title("Dog Return Rate by Adopter Income Bracket")
    ax.set_xlabel("Income bracket")
    ax.set_ylabel("Return rate (%)")
    for i, v in enumerate(return_income):
        ax.text(i, v + 0.8, f"{v}%", ha="center", fontsize=9)
    ax.set_ylim(0, 45)
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "slide5_return_by_income.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def slide5_return_by_energy() -> None:
    energy_levels = ["Low", "Medium", "High", "Very High"]
    return_energy = [8, 15, 27, 41]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(energy_levels, return_energy, color=ACCENT, edgecolor="white")
    ax.set_title("Return Rate by Dog Energy Level")
    ax.set_xlabel("Energy level")
    ax.set_ylabel("Return rate (%)")
    for i, v in enumerate(return_energy):
        ax.text(i, v + 0.8, f"{v}%", ha="center", fontsize=9)
    ax.set_ylim(0, 48)
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "slide5_return_by_energy.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def slide5_housing_outcome() -> None:
    housing = ["House w/ yard", "Apartment", "Condo", "Renting", "Mobile Home"]
    kept = np.array([78, 72, 74, 58, 62], dtype=float)
    returned = 100 - kept
    df = pd.DataFrame(
        {
            "housing": np.repeat(housing, 2),
            "outcome": ["Kept"] * len(housing) + ["Returned"] * len(housing),
            "pct": np.concatenate([kept, returned]),
        }
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=df, x="housing", y="pct", hue="outcome", ax=ax, palette={"Kept": PRIMARY, "Returned": ACCENT})
    ax.set_title("Adoption Outcome by Housing Type")
    ax.set_xlabel("Housing type")
    ax.set_ylabel("Share of adoptions (%)")
    ax.legend(title="Outcome", loc="upper right")
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "slide5_housing_adoption_outcome.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def slide6_model_comparison() -> None:
    models = ["Logistic Regression", "XGBoost"]
    accuracy = [74, 91]
    auc = [0.71, 0.94]
    auc_pct = [a * 100 for a in auc]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Accuracy (%)",
            x=models,
            y=accuracy,
            marker_color=[NEUTRAL, ACCENT],
            text=[f"{v}%" for v in accuracy],
            textposition="outside",
            offsetgroup=0,
        )
    )
    fig.add_trace(
        go.Bar(
            name="AUC × 100 (for visual comparison)",
            x=models,
            y=auc_pct,
            marker_color=[NEUTRAL, PRIMARY],
            text=[f"AUC {a:.2f}" for a in auc],
            textposition="outside",
            offsetgroup=1,
        )
    )
    fig.update_layout(
        title=dict(
            text="Model Performance Comparison: Logistic Regression vs. XGBoost",
            font=dict(size=18, family="Arial, sans-serif"),
        ),
        barmode="group",
        font=dict(family="Arial, sans-serif", size=12),
        xaxis_title="Model",
        yaxis_title="Score",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        width=1000,
        height=600,
        margin=dict(t=100, b=60),
    )
    pio.write_image(
        fig,
        CHARTS_DIR / "slide6_model_comparison.png",
        format="png",
        width=1000,
        height=600,
        scale=2,
    )


def slide7_feature_importance() -> None:
    features = [
        "prior_pet_ownership",
        "hours_home_per_day",
        "energy_level",
        "income_bracket",
        "housing_type",
        "dog_age",
        "breed_compatibility_score",
        "health_condition",
        "household_size",
        "dog_size",
    ]
    importance = np.array([0.224, 0.191, 0.163, 0.118, 0.092, 0.081, 0.067, 0.041, 0.014, 0.010])
    order = np.argsort(importance)
    features_s = [features[i] for i in order]
    imp_s = importance[order]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(features_s, imp_s, color=PRIMARY, edgecolor="white")
    ax.set_xlabel("Importance score (gain)")
    ax.set_ylabel("Feature")
    ax.set_title("XGBoost Feature Importance: Top 10 Predictors of Dog Return")
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "slide7_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def slide7_scatter_hours_energy() -> None:
    rng = np.random.default_rng(123)
    n_kept, n_ret = 120, 80
    hours_k = rng.normal(8.5, 2.5, n_kept).clip(0, 24)
    energy_k = rng.normal(2.4, 0.9, n_kept).clip(1, 5)
    hours_r = rng.normal(4.2, 2.0, n_ret).clip(0, 24)
    energy_r = rng.normal(4.1, 0.7, n_ret).clip(1, 5)
    df = pd.DataFrame(
        {
            "hours_home_per_day": np.concatenate([hours_k, hours_r]),
            "dog_energy_level": np.concatenate([energy_k, energy_r]),
            "outcome": ["Kept"] * n_kept + ["Returned"] * n_ret,
        }
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(
        data=df,
        x="hours_home_per_day",
        y="dog_energy_level",
        hue="outcome",
        palette={"Kept": "#1f77b4", "Returned": "#d62728"},
        alpha=0.65,
        s=55,
        ax=ax,
        edgecolor="white",
        linewidth=0.3,
    )
    ax.set_xlabel("Hours home per day")
    ax.set_ylabel("Dog energy level (1–5)")
    ax.set_title("Lifestyle-Dog Compatibility Gap: Hours Home vs. Energy Level")
    ax.set_xlim(0, 24)
    ax.set_ylim(0.8, 5.2)
    ax.legend(title="Outcome")
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "slide7_hours_energy_scatter.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def slide8_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 3)
    ax.axis("off")

    boxes = [
        (0.3, 0.9, 2.8, 1.2, "Applicant\nQuestionnaire", "#E8EEF2"),
        (3.6, 0.9, 2.6, 1.2, "Compatibility\nScore", "#E8EEF2"),
        (6.7, 0.9, 2.4, 1.2, "Risk\nScore", "#E8EEF2"),
        (9.5, 0.75, 4.2, 1.5, "Shelter Recommendation:\nStrong Match / Possible /\nNot Recommended", ACCENT),
    ]
    for x, y, w, h, text, fc in boxes:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.08,rounding_size=0.15",
            linewidth=1.2,
            edgecolor=PRIMARY,
            facecolor=fc,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10, wrap=True)

    arrow_y = 1.5
    for x0, x1 in [(3.15, 3.6), (6.25, 6.7), (9.1, 9.5)]:
        arr = FancyArrowPatch(
            (x0, arrow_y),
            (x1, arrow_y),
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.5,
            color=PRIMARY,
        )
        ax.add_patch(arr)

    ax.set_title("AI Screening Tool: How It Works", fontsize=14, pad=20)
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "slide8_pipeline_diagram.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def slide9_projected_impact() -> None:
    years = [2024, 2025, 2026, 2027, 2028]
    baseline = [29, 30, 30, 31, 32]
    with_ai = [29, 26, 23, 21, 19]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=years,
            y=baseline,
            mode="lines+markers",
            name="Current trajectory",
            line=dict(color=NEUTRAL, width=3),
            marker=dict(size=8),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=years,
            y=with_ai,
            mode="lines+markers",
            name="With AI screening (projected)",
            line=dict(color=PRIMARY, width=3),
            marker=dict(size=8),
            fill="tonexty",
            fillcolor="rgba(46, 134, 171, 0.28)",
        )
    )
    fig.update_layout(
        title=dict(
            text="Projected Impact of AI Screening on Dog Surrender Rates",
            font=dict(size=18, family="Arial, sans-serif"),
        ),
        xaxis_title="Year",
        yaxis_title="Surrender rate (% of adopter cohort)",
        font=dict(family="Arial, sans-serif", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, x=0.5, xanchor="center"),
        width=1000,
        height=600,
        margin=dict(t=80, b=100),
        yaxis=dict(range=[16, 35]),
    )
    fig.add_annotation(
        x=2027,
        y=33,
        text="Potential to prevent 300,000+ surrenders annually by 2028",
        showarrow=True,
        arrowhead=2,
        ax=40,
        ay=-40,
        font=dict(size=13, family="Arial, sans-serif", color="#1a1a1a"),
        bgcolor="rgba(246, 174, 45, 0.35)",
        bordercolor=PRIMARY,
        borderwidth=1,
    )
    pio.write_image(
        fig,
        CHARTS_DIR / "slide9_projected_impact.png",
        format="png",
        width=1000,
        height=600,
        scale=2,
    )


def main() -> None:
    slide2_surrender_reasons()
    slide3_missing_heatmaps()
    slide4_donut()
    slide4_correlation()
    slide5_return_by_income()
    slide5_return_by_energy()
    slide5_housing_outcome()
    slide6_model_comparison()
    slide7_feature_importance()
    slide7_scatter_hours_energy()
    slide8_pipeline()
    slide9_projected_impact()
    print(f"Saved charts to: {CHARTS_DIR}")


if __name__ == "__main__":
    main()
