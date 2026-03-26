#!/usr/bin/env python3
"""
Synthetic charts: U.S. shelter dog euthanasia & non-adoption outcomes.
Saves PNGs to ./charts and copies the folder to ~/Downloads.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


def _ensure_kaleido() -> None:
    try:
        import kaleido  # noqa: F401
    except ImportError:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "kaleido", "-q"],
            stdout=subprocess.DEVNULL,
        )


_ensure_kaleido()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import seaborn as sns

# --- Palette ---
PRIMARY = "#2E86AB"
ALERT_RED = "#E84855"
SAFE_GREEN = "#3BB273"
NEUTRAL = "#8D99AE"
ACCENT_ORANGE = "#F6AE2D"

ROOT = Path(__file__).resolve().parent
# Dedicated folder so this deck does not mix with other chart exports in charts/
CHARTS_DIR = ROOT / "charts" / "euthanasia_shelter"
DOWNLOADS_DEST = Path.home() / "Downloads" / "dog_euthanasia_shelter_charts"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Arial", "DejaVu Sans", "sans-serif"]
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.labelsize"] = 11
plt.rcParams["figure.dpi"] = 150
sns.set_theme(style="whitegrid", font="sans-serif")

CHARTS_DIR.mkdir(parents=True, exist_ok=True)


def _subtitle(fig, text: str) -> None:
    fig.text(0.5, 0.02, text, ha="center", fontsize=9, style="italic", color="#444444", wrap=True)


def slide1_euthanasia_adoption_trends() -> None:
    years = np.arange(2019, 2026)
    euth_k = np.array([670, 650, 600, 620, 690, 334, 300])
    adopt_m = np.array([2.4, 2.3, 2.2, 2.1, 2.0, 2.0, 2.0])

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(years, euth_k, color=ALERT_RED, marker="o", linewidth=2.5, label="Dogs euthanized (1,000s)")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Dogs euthanized (thousands)")
    ax1.set_xticks(years)
    ax1.set_ylim(0, max(euth_k) * 1.12)

    ax2 = ax1.twinx()
    ax2.plot(years, adopt_m, color=PRIMARY, marker="s", linewidth=2.5, label="Dogs adopted (millions)")
    ax2.set_ylabel("Dogs adopted (millions)")
    ax2.set_ylim(1.7, 2.55)

    ax1.annotate(
        "3-year high in euthanasia",
        xy=(2023, 690),
        xytext=(2021.2, 720),
        arrowprops=dict(arrowstyle="->", color=NEUTRAL),
        fontsize=9,
    )
    ax1.annotate(
        "First positive trend since 2020",
        xy=(2024, 334),
        xytext=(2022.5, 420),
        arrowprops=dict(arrowstyle="->", color=SAFE_GREEN),
        fontsize=9,
    )

    lines1, lab1 = ax1.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, lab1 + lab2, loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=2)

    ax1.set_title("Dog Euthanasia vs. Adoption Trends (2019–2025)")
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    _subtitle(fig, "National-scale estimates illustrate divergent pressure: adoptions flat while euthanasia spiked mid-decade.")
    fig.savefig(CHARTS_DIR / "slide1_euthanasia_adoption_trends.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def slide2_euthanasia_by_breed() -> None:
    breeds = [
        "Pit Bull/Bully Type",
        "Large Mixed Breed",
        "Rottweiler",
        "German Shepherd",
        "Chow Chow",
        "Husky",
        "Labrador Mix",
        "Beagle",
        "Small Mixed Breed",
        "Golden Retriever Mix",
    ]
    rates = [40, 22, 18, 14, 12, 10, 8, 6, 5, 3]
    colors = [ALERT_RED if b == "Pit Bull/Bully Type" else NEUTRAL for b in breeds]

    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = np.arange(len(breeds))
    ax.barh(y_pos, rates, color=colors, edgecolor="white", height=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(breeds)
    ax.invert_yaxis()
    ax.set_xlabel("Euthanasia rate (%)")
    ax.set_title("Euthanasia Rate by Breed Group in U.S. Shelters")
    for i, r in enumerate(rates):
        ax.text(r + 0.6, i, f"{r}%", va="center", fontsize=9)
    ax.set_xlim(0, max(rates) * 1.18)
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    _subtitle(fig, "Breed-associated risk reflects adoption demand, BSL, and shelter labeling—not inherent behavior alone.")
    fig.savefig(CHARTS_DIR / "slide2_euthanasia_by_breed.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def slide3_outcomes_donut() -> None:
    labels = ["Adopted", "Euthanized", "Returned to Owner", "Transferred", "Died in Care", "Still in Shelter"]
    values = [55, 9, 15, 14, 3, 4]
    colors = [PRIMARY, ALERT_RED, NEUTRAL, ACCENT_ORANGE, "#6B7A8F", "#B8C0CC"]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.52,
                marker=dict(colors=colors, line=dict(color="white", width=2)),
                textinfo="label+percent",
                textposition="outside",
                sort=False,
            )
        ]
    )
    fig.update_layout(
        title=dict(
            text="U.S. Shelter Dog Outcomes — 2024<br><sup>Synthetic aggregate mirroring national outcome mix (adoption still dominant; euthanasia a small share but concentrated risk).</sup>",
            font=dict(size=17, family="Arial, sans-serif"),
        ),
        font=dict(family="Arial, sans-serif", size=11),
        showlegend=True,
        legend=dict(orientation="v", yanchor="middle", y=0.5, x=1.05),
        width=1000,
        height=600,
        margin=dict(l=40, r=160, t=100, b=60),
    )
    pio.write_image(
        fig,
        CHARTS_DIR / "slide3_shelter_outcomes_donut.png",
        format="png",
        width=1000,
        height=600,
        scale=2,
    )


def slide4_size_grouped_bars() -> None:
    sizes = ["Small", "Medium", "Large", "Extra Large"]
    df = pd.DataFrame(
        {
            "size": np.repeat(sizes, 2),
            "metric": ["Euthanasia rate (%)"] * 4 + ["Adoption rate (%)"] * 4,
            "value": [5, 11, 21, 34, 72, 58, 39, 24],
        }
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=df, x="size", y="value", hue="metric", ax=ax, palette={"Euthanasia rate (%)": ALERT_RED, "Adoption rate (%)": SAFE_GREEN})
    ax.set_xlabel("Dog size")
    ax.set_ylabel("Rate (%)")
    ax.set_title("Euthanasia vs. Adoption Rate by Dog Size")
    ax.legend(title="Metric", loc="upper right")
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    _subtitle(fig, "Larger dogs face higher non-live risk and lower adoption odds—consistent with space, transport, and LOS pressures.")
    fig.savefig(CHARTS_DIR / "slide4_euthanasia_adoption_by_size.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def slide5_euthanasia_by_age() -> None:
    ages = ["Puppy <6mo", "Juvenile\n6mo–1yr", "Adult\n1–7yr", "Senior\n7yr+"]
    rates = [4, 7, 18, 31]
    cmap = plt.cm.colors.LinearSegmentedColormap.from_list("rg", [SAFE_GREEN, ACCENT_ORANGE, ALERT_RED])
    norm = plt.Normalize(min(rates), max(rates))
    bar_colors = [cmap(norm(r)) for r in rates]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(ages, rates, color=bar_colors, edgecolor="white", linewidth=1)
    ax.set_ylabel("Euthanasia rate (%)")
    ax.set_xlabel("Age group")
    ax.set_title("Euthanasia Rate by Dog Age Group")
    ax.set_ylim(0, max(rates) * 1.2)
    for b, r in zip(bars, rates):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{r}%", ha="center", fontsize=10)
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    _subtitle(fig, "Age compounds LOS and medical/behavior risk—seniors exit alive far less often than puppies.")
    fig.savefig(CHARTS_DIR / "slide5_euthanasia_by_age.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def slide6_euthanasia_reasons_stacked() -> None:
    shelter_types = ["Government", "Municipal\nContract", "Private", "Rescue/\nFoster"]
    categories = ["Overcrowding", "Behavioral Issues", "Medical Condition", "Age/Unadoptable", "Breed Legislation"]
    # Rows = shelter type, synthetic composition summing to 100
    data = np.array(
        [
            [38, 22, 18, 14, 8],
            [28, 24, 22, 18, 8],
            [18, 28, 32, 17, 5],
            [0, 12, 40, 43, 5],  # Rescue/Foster: minimal overcrowding-driven euthanasia
        ],
        dtype=float,
    )
    x = np.arange(len(shelter_types))
    fig, ax = plt.subplots(figsize=(12, 7))
    colors_stack = [NEUTRAL, ACCENT_ORANGE, PRIMARY, ALERT_RED, "#5c4d7a"]
    bottom = np.zeros(len(shelter_types))
    for i, cat in enumerate(categories):
        ax.bar(x, data[:, i], bottom=bottom, label=cat, color=colors_stack[i], edgecolor="white", linewidth=0.5)
        bottom += data[:, i]
    ax.set_xticks(x)
    ax.set_xticklabels(shelter_types)
    ax.set_ylabel("Share of euthanasia decisions (%)")
    ax.set_xlabel("Shelter type")
    ax.set_title("Primary Reasons for Dog Euthanasia by Shelter Type")
    ax.legend(title="Reason", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    _subtitle(fig, "Municipal systems show more space-driven decisions; foster-based rescues report far fewer lethal outcomes.")
    fig.savefig(CHARTS_DIR / "slide6_euthanasia_by_shelter_type.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def slide7_los_risk_scatter() -> None:
    rng = np.random.default_rng(42)
    sizes_order = ["Small", "Medium", "Large", "Extra Large"]
    palette = {"Small": "#1f77b4", "Medium": SAFE_GREEN, "Large": ACCENT_ORANGE, "Extra Large": ALERT_RED}
    rows = []
    for size in sizes_order:
        n = 140
        if size == "Small":
            los = rng.gamma(2.5, 25, n).clip(1, 400)
            risk = 0.08 + 0.45 * (los / 400) ** 1.1 + rng.normal(0, 0.06, n)
        elif size == "Medium":
            los = rng.gamma(3, 35, n).clip(1, 400)
            risk = 0.12 + 0.5 * (los / 400) ** 1.05 + rng.normal(0, 0.07, n)
        elif size == "Large":
            los = rng.gamma(3.8, 48, n).clip(1, 400)
            risk = 0.28 + 0.55 * (los / 400) + rng.normal(0, 0.08, n)
        else:
            los = rng.gamma(4.2, 55, n).clip(1, 400)
            risk = 0.42 + 0.48 * (los / 400) + rng.normal(0, 0.07, n)
        risk = np.clip(risk, 0.02, 0.98)
        for lo, ri in zip(los, risk):
            rows.append({"length_of_stay_days": lo, "euthanasia_risk": ri, "dog_size": size})
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(12, 7))
    for size in sizes_order:
        sub = df[df["dog_size"] == size]
        sns.scatterplot(
            data=sub,
            x="length_of_stay_days",
            y="euthanasia_risk",
            label=size,
            color=palette[size],
            alpha=0.45,
            s=38,
            ax=ax,
            edgecolor="white",
            linewidth=0.2,
        )
        sns.regplot(
            data=sub,
            x="length_of_stay_days",
            y="euthanasia_risk",
            scatter=False,
            color=palette[size],
            ax=ax,
            line_kws={"linewidth": 2.2},
        )
    ax.set_xlabel("Length of stay in shelter (days)")
    ax.set_ylabel("Euthanasia risk score (0–1)")
    ax.set_title("Length of Stay vs. Euthanasia Risk by Dog Size")
    ax.set_xlim(0, 400)
    ax.set_ylim(0, 1)
    ax.legend(title="Dog size", loc="lower right")
    ax.annotate(
        "Large dogs stay longest and face highest risk",
        xy=(320, 0.82),
        xytext=(120, 0.92),
        arrowprops=dict(arrowstyle="->", color=NEUTRAL),
        fontsize=10,
    )
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    _subtitle(fig, "LOS and size interact: kennel stress and placement friction rise together for big dogs.")
    fig.savefig(CHARTS_DIR / "slide7_los_euthanasia_risk_scatter.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def slide8_state_euthanasia_rates() -> None:
    years = [2019, 2020, 2021, 2022, 2023, 2024]
    national = [12.0, 11.4, 10.8, 10.2, 9.6, 9.0]
    states = {
        "Texas": [19.5, 19.0, 18.6, 18.0, 17.4, 16.8],
        "California": [17.8, 17.2, 16.9, 16.2, 15.8, 15.1],
        "North Carolina": [18.2, 17.6, 17.0, 16.5, 16.0, 15.4],
        "Florida": [17.0, 16.5, 16.0, 15.5, 15.0, 14.4],
        "Georgia": [16.5, 16.0, 15.6, 15.0, 14.6, 14.0],
    }
    fig = go.Figure()
    fill_colors = [
        "rgba(232, 72, 85, 0.2)",
        "rgba(246, 174, 45, 0.18)",
        "rgba(46, 134, 171, 0.15)",
        "rgba(141, 153, 174, 0.18)",
        "rgba(59, 178, 115, 0.12)",
    ]
    line_colors = [ALERT_RED, ACCENT_ORANGE, PRIMARY, NEUTRAL, SAFE_GREEN]
    for (name, ys), fc, lc in zip(states.items(), fill_colors, line_colors):
        fig.add_trace(
            go.Scatter(
                x=years,
                y=national,
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=years,
                y=ys,
                name=name,
                mode="lines+markers",
                line=dict(color=lc, width=2.4),
                marker=dict(size=7),
                fill="tonexty",
                fillcolor=fc,
            )
        )
    fig.add_trace(
        go.Scatter(
            x=years,
            y=national,
            name="National average",
            mode="lines+markers",
            line=dict(color=PRIMARY, width=4),
            marker=dict(size=10, symbol="diamond"),
        )
    )
    fig.update_layout(
        title=dict(
            text="Dog Euthanasia Rate: Worst 5 States vs. National Average (2019–2024)<br><sup>Synthetic rates (% of dog intake); high-intake Sun Belt systems persistently above the U.S. mean.</sup>",
            font=dict(size=16, family="Arial, sans-serif"),
        ),
        xaxis_title="Year",
        yaxis_title="Euthanasia rate (% of intake)",
        font=dict(family="Arial, sans-serif", size=11),
        legend=dict(orientation="v", yanchor="top", y=0.98, x=1.02, xanchor="left"),
        width=1000,
        height=600,
        margin=dict(l=60, r=180, t=110, b=60),
        yaxis=dict(range=[7, 22]),
    )
    fig.add_annotation(
        x=2022.5,
        y=20.5,
        text="These 5 states account for 50% of all animals killed",
        showarrow=True,
        arrowhead=2,
        ax=0,
        ay=-40,
        font=dict(size=12, family="Arial, sans-serif"),
        bgcolor="rgba(246, 174, 45, 0.35)",
        bordercolor=PRIMARY,
    )
    pio.write_image(
        fig,
        CHARTS_DIR / "slide8_state_euthanasia_rates.png",
        format="png",
        width=1000,
        height=600,
        scale=2,
    )


def slide9_breed_age_heatmap() -> None:
    breeds = ["Pit Bull", "Large Mixed", "Rottweiler", "Shepherd", "Husky", "Labrador", "Beagle", "Small Mixed", "Golden Retriever"]
    ages = ["Puppy", "Juvenile", "Adult", "Senior"]
    rng = np.random.default_rng(7)
    mat = rng.uniform(2.0, 7.5, size=(len(breeds), len(ages)))
    # Gradient: higher for large/powerful breeds and seniors
    for i, b in enumerate(breeds):
        for j, a in enumerate(ages):
            bump = i * 0.35 + j * 1.1
            mat[i, j] += bump
    mat[0, 3] = 9.8  # Pit Bull Senior
    mat[8, 0] = 0.8  # Golden Puppy
    mat = np.clip(mat, 0.5, 9.9)

    fig, ax = plt.subplots(figsize=(12, 7))
    sns.heatmap(
        mat,
        xticklabels=ages,
        yticklabels=breeds,
        annot=True,
        fmt=".1f",
        cmap="RdYlGn_r",
        vmin=0,
        vmax=10,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Non-adoption / euthanasia risk (0–10)"},
        ax=ax,
    )
    ax.set_xlabel("Age group")
    ax.set_ylabel("Breed group")
    ax.set_title("Non-Adoption Risk Score Matrix: Breed × Age Group")
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    _subtitle(fig, "Risk is compositional: pit-type seniors and large adults concentrate the worst shelter outcomes.")
    fig.savefig(CHARTS_DIR / "slide9_breed_age_risk_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def slide10_projected_reduction() -> None:
    scenarios = ["0%", "+5%", "+10%", "+15%", "+20%", "+25%"]
    baseline_k = 334.0
    improvements = [0, 0.05, 0.10, 0.15, 0.20, 0.25]
    euth_k = [baseline_k * (1 - imp) for imp in improvements]
    # Color gradient dark red -> green
    bar_colors = [
        "#7A1020",
        "#B22A2A",
        "#C96A2B",
        "#A8A82E",
        "#5FA85F",
        SAFE_GREEN,
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                x=scenarios,
                y=euth_k,
                marker_color=bar_colors,
                text=[f"{v:.0f}k" for v in euth_k],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title=dict(
            text="Projected Euthanasia Reduction by Adoption Rate Improvement Scenario<br><sup>Illustrative: assumes euthanasia scales linearly with placement shortfall vs. baseline year.</sup>",
            font=dict(size=16, family="Arial, sans-serif"),
        ),
        xaxis_title="Adoption rate improvement vs. baseline",
        yaxis_title="Estimated dogs euthanized annually (thousands)",
        font=dict(family="Arial, sans-serif", size=12),
        width=1000,
        height=600,
        margin=dict(t=110, b=70),
        yaxis=dict(range=[0, max(euth_k) * 1.15]),
    )
    fig.add_annotation(
        x="+25%",
        y=euth_k[-1] + 18,
        text="25% improvement ≈ 83,500 fewer dogs euthanized/year",
        showarrow=False,
        font=dict(size=12, family="Arial, sans-serif"),
        bgcolor="rgba(59, 178, 115, 0.35)",
        bordercolor=PRIMARY,
        borderwidth=1,
    )
    pio.write_image(
        fig,
        CHARTS_DIR / "slide10_projected_euthanasia_reduction.png",
        format="png",
        width=1000,
        height=600,
        scale=2,
    )


def copy_to_downloads() -> None:
    if DOWNLOADS_DEST.exists():
        shutil.rmtree(DOWNLOADS_DEST)
    shutil.copytree(CHARTS_DIR, DOWNLOADS_DEST)


def main() -> None:
    slide1_euthanasia_adoption_trends()
    slide2_euthanasia_by_breed()
    slide3_outcomes_donut()
    slide4_size_grouped_bars()
    slide5_euthanasia_by_age()
    slide6_euthanasia_reasons_stacked()
    slide7_los_risk_scatter()
    slide8_state_euthanasia_rates()
    slide9_breed_age_heatmap()
    slide10_projected_reduction()
    copy_to_downloads()
    print(f"Saved: {CHARTS_DIR}")
    print(f"Copied to: {DOWNLOADS_DEST}")


if __name__ == "__main__":
    main()
