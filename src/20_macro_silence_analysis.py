#!/usr/bin/env python3
"""
Macro-Segmentation "Silence Window" Analysis for SpaceX.

Evaluates the impact of the SEC quiet/silence window by segmenting SpaceX
coverage into three macro-phases based on `final_date`:
  - Pre-Filing:     Before 2026-05-20 (Rumor & Hype)
  - Strict Silence: 2026-05-20 to 2026-06-12 (Public S-1 Filing to Target Listing)
  - Post-Listing:   After 2026-06-12

Merges refined sourcing, phases, and FinBERT/LM data.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REFINED_CSV  = PROJECT_ROOT / "data" / "validation_sourcing_refined_spacex.csv"
PHASES_CSV   = PROJECT_ROOT / "data" / "articles_with_phases.csv"
FINBERT_CSV  = PROJECT_ROOT / "data" / "finbert_lm_results.csv"
OUT_PLOT     = PROJECT_ROOT / "data" / "plot_macro_silence_window.png"

DPI = 300

FILING_DATE = pd.Timestamp("2026-05-20")
LISTING_DATE = pd.Timestamp("2026-06-12")

MACRO_PHASES = ["Pre-Filing", "Strict Silence", "Post-Listing"]

COMPANY_SOURCES = [
    "Company Spokesperson",
    "Company Executive",
    "Company Document",
]

SOURCE_COLORS = {
    "Company Spokesperson": "#1B4965",
    "Company Executive": "#2A9D8F",
    "Company Document": "#E76F51",
}

PHASE_BAR_COLORS = ["#5C7AEA", "#E07B39", "#2A9D8F"]

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    plt.style.use("seaborn-whitegrid")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def safe_parse_json_list(val) -> list:
    """Parse JSON string arrays into Python lists safely."""
    if not isinstance(val, str) or not val.strip():
        return []
    try:
        parsed = json.loads(val)
        return parsed if isinstance(parsed, list) else []
    except (json.JSONDecodeError, ValueError):
        return []


def assign_macro_phase(dt: pd.Timestamp) -> str | None:
    """Assign an article timestamp to a SpaceX macro-phase."""
    if pd.isna(dt):
        return None
    if dt < FILING_DATE:
        return "Pre-Filing"
    if dt <= LISTING_DATE:
        return "Strict Silence"
    return "Post-Listing"


# ---------------------------------------------------------------------------
# Data Loading & Metrics
# ---------------------------------------------------------------------------

def load_and_prepare_data() -> pd.DataFrame:
    """Load refined SpaceX sources, phases, and FinBERT/LM, then merge."""
    if not REFINED_CSV.exists():
        raise FileNotFoundError(f"Missing refined SpaceX sources file: {REFINED_CSV}")
    if not PHASES_CSV.exists():
        raise FileNotFoundError(f"Missing canonical phases dataset: {PHASES_CSV}")
    if not FINBERT_CSV.exists():
        raise FileNotFoundError(f"Missing FinBERT/LM dataset: {FINBERT_CSV}")

    sources_df = pd.read_csv(REFINED_CSV, low_memory=False)
    phases_df = pd.read_csv(PHASES_CSV, low_memory=False)
    finbert_df = pd.read_csv(FINBERT_CSV, low_memory=False)

    # Merge sources with phases
    merged = pd.merge(
        sources_df[["url", "specific_sources"]],
        phases_df,
        on="url",
        how="inner",
    )
    
    # Merge with FinBERT/LM results
    merged = pd.merge(
        merged,
        finbert_df[["url", "finbert_signed_score", "lm_polarity"]],
        on="url",
        how="left",
    )

    # Filter for SpaceX articles only
    spacex_df = merged[merged["is_spacex"].fillna(False).astype(bool)].copy()

    # Parse final_date and assign macro-phases
    spacex_df["parsed_date"] = pd.to_datetime(spacex_df["final_date"], errors="coerce")
    spacex_df["macro_phase"] = spacex_df["parsed_date"].apply(assign_macro_phase)
    spacex_df = spacex_df[spacex_df["macro_phase"].notna()].copy()

    # Parse JSON list columns
    spacex_df["specific_sources_list"] = spacex_df["specific_sources"].apply(safe_parse_json_list)
    spacex_df["risks_list"] = spacex_df["risks"].apply(safe_parse_json_list)
    spacex_df["benefits_list"] = spacex_df["benefits"].apply(safe_parse_json_list)

    # Sentiment numeric mappings
    sent_map = {"Negative": -1.0, "Neutral": 0.0, "Positive": 1.0}
    spacex_df["gemini_score"] = spacex_df["financial_sentiment"].map(sent_map)
    spacex_df["vader_score"] = pd.to_numeric(spacex_df["vader_compound"], errors="coerce")
    spacex_df["finbert_score"] = pd.to_numeric(spacex_df["finbert_signed_score"], errors="coerce")
    spacex_df["lm_score"] = pd.to_numeric(spacex_df["lm_polarity"], errors="coerce")

    # Risk/Benefit ratio
    spacex_df["risk_benefit_ratio"] = (
        spacex_df["risks_list"].apply(len) / (spacex_df["benefits_list"].apply(len) + 1)
    )

    print(f"Loaded {len(spacex_df):,} SpaceX articles with valid macro-phases.")
    return spacex_df

def compute_macro_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute sourcing, sentiment, and risk/benefit metrics per macro-phase."""
    rows = []
    for phase in MACRO_PHASES:
        sub = df[df["macro_phase"] == phase]
        n = len(sub)
        row: dict[str, object] = {"macro_phase": phase, "N": n}

        for src in COMPANY_SOURCES:
            if n > 0:
                cnt = sum(src in s_list for s_list in sub["specific_sources_list"])
                row[src] = (cnt / n) * 100.0
            else:
                row[src] = 0.0

        row["vader_mean"] = sub["vader_score"].dropna().mean()
        row["gemini_mean"] = sub["gemini_score"].dropna().mean()
        row["finbert_mean"] = sub["finbert_score"].dropna().mean()
        row["lm_mean"] = sub["lm_score"].dropna().mean()
        row["rb_ratio_mean"] = sub["risk_benefit_ratio"].mean()

        rows.append(row)

    return pd.DataFrame(rows)


def print_metrics_table(metrics_df: pd.DataFrame) -> None:
    """Print formatted summary of macro-phase metrics."""
    print("\n" + "=" * 112)
    print("SPACEX MACRO SILENCE WINDOW ANALYSIS")
    print("=" * 112)
    header = (
        f"{'Macro-Phase':<15} | {'N':>6} | {'Spokes%':>8} | {'Exec%':>8} | {'Doc%':>8} | "
        f"{'VADER':>8} | {'Gemini':>8} | {'FinBERT':>8} | {'LM Pol':>8} | {'Risk/Ben':>9}"
    )
    print(header)
    print("-" * 112)
    for _, r in metrics_df.iterrows():
        print(
            f"{r['macro_phase']:<15} | {int(r['N']):>6,} | "
            f"{r['Company Spokesperson']:>7.1f}% | {r['Company Executive']:>7.1f}% | "
            f"{r['Company Document']:>7.1f}% | "
            f"{r['vader_mean']:>+8.3f} | {r['gemini_mean']:>+8.3f} | "
            f"{r['finbert_mean']:>+8.3f} | {r['lm_mean']:>+8.3f} | "
            f"{r['rb_ratio_mean']:>9.3f}"
        )
    print("=" * 112 + "\n")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_macro_silence_window(metrics_df: pd.DataFrame) -> None:
    """Generate 3-panel visualization of the SpaceX Silence Window."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=DPI)

    x = np.arange(len(metrics_df))
    x_labels = [
        f"{r['macro_phase']}\n(N={int(r['N']):,})"
        for _, r in metrics_df.iterrows()
    ]

    # -----------------------------------------------------------------------
    # Panel 1: Sourcing (Grouped Bar Chart of 3 Key Company Sources)
    # -----------------------------------------------------------------------
    ax1 = axes[0]
    bar_width = 0.25
    offsets = [-bar_width, 0.0, bar_width]

    for idx, src in enumerate(COMPANY_SOURCES):
        vals = metrics_df[src].tolist()
        bars = ax1.bar(
            x + offsets[idx],
            vals,
            width=bar_width,
            label=src.replace("Company ", ""),
            color=SOURCE_COLORS[src],
            edgecolor="white",
            linewidth=0.8,
        )
        for bar, val in zip(bars, vals):
            ax1.annotate(
                f"{val:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="semibold",
                color="#1B2631",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=9.5)
    ax1.set_ylabel("Articles Citing Source (%)", fontsize=10)
    ax1.set_title("Company Sourcing Breakdown", fontsize=11, fontweight="bold", pad=10)
    ax1.set_ylim(0, 88)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax1.xaxis.grid(False)
    ax1.legend(title="Company Source", loc="upper right", fontsize=8.0, title_fontsize=8.2, frameon=True)

    # -----------------------------------------------------------------------
    # Panel 2: Sentiment (Line Chart: VADER vs Gemini, FinBERT, LM)
    # -----------------------------------------------------------------------
    ax2 = axes[1]
    ax2.axhline(0.0, color="#7F8C8D", linestyle=":", linewidth=1.0, alpha=0.7)

    ax2.plot(
        x, metrics_df["vader_mean"].tolist(),
        marker="^", color="#2980B9", linestyle="--", linewidth=2.0, markersize=7,
        label="VADER (General)"
    )
    ax2.plot(
        x, metrics_df["gemini_mean"].tolist(),
        marker="s", color="#27AE60", linestyle="-", linewidth=2.2, markersize=7,
        label="Gemini (Financial)"
    )
    ax2.plot(
        x, metrics_df["finbert_mean"].tolist(),
        marker="o", color="#E74C3C", linestyle="-", linewidth=2.2, markersize=7,
        label="FinBERT (Financial)"
    )
    ax2.plot(
        x, metrics_df["lm_mean"].tolist(),
        marker="D", color="#8E44AD", linestyle="-", linewidth=2.2, markersize=7,
        label="LM (Financial)"
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=9.5)
    ax2.set_ylabel("Mean Sentiment Score (-1.0 to +1.0)", fontsize=10)
    ax2.set_title("Sentiment Dynamics (General vs Financial)", fontsize=11, fontweight="bold", pad=10)
    ax2.set_ylim(-0.35, 1.05)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax2.xaxis.grid(False)
    ax2.legend(loc="center right", fontsize=8.0, frameon=True)

    # -----------------------------------------------------------------------
    # Panel 3: Risk / Benefit Framing Ratio (Bar Chart)
    # -----------------------------------------------------------------------
    ax3 = axes[2]
    rb_vals = metrics_df["rb_ratio_mean"].tolist()
    ax3.axhline(1.0, color="#95A5A6", linestyle="--", linewidth=1.2, alpha=0.85, label="Parity (1.0)")

    bars3 = ax3.bar(
        x, rb_vals, width=0.5, color=PHASE_BAR_COLORS,
        edgecolor="white", linewidth=1.0, zorder=3
    )
    for bar, val in zip(bars3, rb_vals):
        ax3.annotate(
            f"{val:.3f}x",
            xy=(bar.get_x() + bar.get_width() / 2.0, val),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="semibold",
            color="#1B2631",
        )

    ax3.set_xticks(x)
    ax3.set_xticklabels(x_labels, fontsize=9.5)
    ax3.set_ylabel("Risk / (Benefit + 1) Ratio", fontsize=10)
    ax3.set_title("Risk / Benefit Framing Ratio", fontsize=11, fontweight="bold", pad=10)
    ax3.set_ylim(0, max(max(rb_vals) * 1.25, 1.25))
    ax3.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax3.xaxis.grid(False)
    ax3.legend(loc="upper right", fontsize=8.5, frameon=True)

    plt.suptitle(
        "SpaceX Macro Silence Window Analysis: Pre-Filing vs. Strict Silence vs. Post-Listing",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
        color="#1A252F",
    )

    plt.tight_layout(rect=[0, 0, 1, 0.94])

    OUT_PLOT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PLOT, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] Macro Silence Window Plot: {OUT_PLOT}")


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    df = load_and_prepare_data()
    metrics_df = compute_macro_metrics(df)
    print_metrics_table(metrics_df)
    plot_macro_silence_window(metrics_df)


if __name__ == "__main__":
    main()