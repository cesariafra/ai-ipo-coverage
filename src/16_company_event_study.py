#!/usr/bin/env python3
"""
Company-Specific Event Study Analysis (Canonical UROP Phases).

Fixes single-company exclusive assignment bias by filtering each company
independently using its boolean flag (is_openai, is_anthropic, is_spacex) from
data/articles_with_phases.csv, so multi-company articles contribute to every
company they mention.

Groups each company's subset by its canonical company-specific phase:
  - baseline
  - rumor
  - confidential_filing
  - public_s1
  - roadshow
  - post_listing

Metrics evaluated per phase and company:
  1. Sample size N
  2. Company citation % (percentage of articles quoting or citing Company sources)
  3. Mean Gemini financial sentiment score (Negative=-1.0, Neutral=0.0, Positive=+1.0)
  4. Mean general VADER compound score (-1.0 to +1.0)
  5. Mean FinBERT signed sentiment score (-1.0 to +1.0)
  6. Mean Loughran-McDonald (LM) polarity score (-1.0 to +1.0)
  7. Mean Risk/Benefit ratio (len(risks) / (len(benefits) + 1))

Outputs high-resolution (300 DPI) per-company plots:
  - data/plot_event_study_openai.png
  - data/plot_event_study_anthropic.png
  - data/plot_event_study_spacex.png (Unified 3-panel plot: Refined Sourcing, Multi-Model Sentiment, Risk/Benefit)

Usage:
    python src/16_company_event_study.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

# Set writable cache dir for matplotlib in sandbox/restricted environments
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_CSV    = PROJECT_ROOT / "data" / "articles_with_phases.csv"
FINBERT_LM_CSV = PROJECT_ROOT / "data" / "finbert_lm_results.csv"

OUT_OPENAI    = PROJECT_ROOT / "data" / "plot_event_study_openai.png"
OUT_ANTHROPIC = PROJECT_ROOT / "data" / "plot_event_study_anthropic.png"
OUT_SPACEX    = PROJECT_ROOT / "data" / "plot_event_study_spacex.png"

# Refined sourcing paths for SpaceX
SPACEX_REFINED_CSV   = PROJECT_ROOT / "data" / "validation_sourcing_refined_spacex.csv"
FALLBACK_REFINED_CSV = PROJECT_ROOT / "data" / "validation_sourcing_refined.csv"

DPI = 300

# Canonical chronological phase order
CANONICAL_PHASES = [
    "baseline",
    "rumor",
    "confidential_filing",
    "public_s1",
    "roadshow",
    "post_listing",
]

PHASE_LABELS = {
    "baseline": "Baseline",
    "rumor": "Rumor",
    "confidential_filing": "Confidential\nFiling",
    "public_s1": "Public S-1",
    "roadshow": "Roadshow",
    "post_listing": "Post-Listing",
}

COMPANY_CONFIGS = [
    {
        "name": "OpenAI",
        "flag_col": "is_openai",
        "phase_col": "phase_openai",
        "color": "#00B894",
        "out_plot": OUT_OPENAI,
        "subtitle": "Confidential S-1 Filing: June 08, 2026",
    },
    {
        "name": "Anthropic",
        "flag_col": "is_anthropic",
        "phase_col": "phase_anthropic",
        "color": "#6C5CE7",
        "out_plot": OUT_ANTHROPIC,
        "subtitle": "Confidential S-1: June 01, 2026 | Public S-1: Oct 26, 2026",
    },
    {
        "name": "SpaceX",
        "flag_col": "is_spacex",
        "phase_col": "phase_spacex",
        "color": "#E07B39",
        "out_plot": OUT_SPACEX,
        "subtitle": "Public S-1: May 20, 2026 | Target Listing: June 12, 2026",
    },
]

# 7 Refined source categories & styling
REFINED_CATEGORIES = [
    "Company Spokesperson",
    "Company Executive",
    "Company Document",
    "Third Party",
    "Analyst",
    "Journalist",
    "Anonymous",
]

REFINED_CATEGORY_COLORS = {
    "Company Spokesperson": "#1B4965",  # Deep Navy
    "Company Executive": "#2A9D8F",     # Teal
    "Company Document": "#E76F51",      # Coral / Terracotta
    "Third Party": "#F4A261",           # Warm Amber
    "Analyst": "#8338EC",               # Purple / Violet
    "Journalist": "#3A86FF",            # Bright Blue
    "Anonymous": "#6C757D",             # Muted Gray
}

SPACEX_PHASES = ["rumor", "public_s1", "roadshow", "post_listing"]
SPACEX_PHASE_DISPLAY = {
    "rumor": "Rumor",
    "public_s1": "Public S-1",
    "roadshow": "Roadshow",
    "post_listing": "Post-Listing",
}

# ---------------------------------------------------------------------------
# Styling setup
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


def load_dataset() -> pd.DataFrame:
    """Load canonical dataset and preprocess metrics, merging FinBERT/LM results."""
    print("=" * 80)
    print("LOADING CANONICAL PHASE DATASET")
    print("=" * 80)
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Missing required dataset: {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV, low_memory=False)
    print(f"Loaded {len(df):,} total rows from: {INPUT_CSV.name}")

    # Merge FinBERT & Loughran-McDonald sentiment results (left join on url)
    if FINBERT_LM_CSV.exists():
        finbert_df = pd.read_csv(FINBERT_LM_CSV, low_memory=False)
        # Drop overlapping columns from df to prevent duplicate suffixing (_x, _y)
        overlap_cols = [c for c in finbert_df.columns if c != "url" and c in df.columns]
        if overlap_cols:
            df = df.drop(columns=overlap_cols)
        df = pd.merge(df, finbert_df, on="url", how="left")
        print(f"Merged {len(finbert_df):,} rows from FinBERT/LM results: {FINBERT_LM_CSV.name}")
    else:
        print(f"Warning: FinBERT/LM results file not found at {FINBERT_LM_CSV}")

    # Parse NLP lists
    df["sources_list"] = df["sources"].apply(safe_parse_json_list)
    df["risks_list"] = df["risks"].apply(safe_parse_json_list)
    df["benefits_list"] = df["benefits"].apply(safe_parse_json_list)

    # Metric 1: Company source citation
    df["has_company"] = df["sources_list"].apply(lambda s: "Company" in s)

    # Metric 2: Financial sentiment score mapping (Gemini)
    sent_map = {"Negative": -1.0, "Neutral": 0.0, "Positive": 1.0}
    df["financial_score"] = df["financial_sentiment"].map(sent_map)

    # Metric 3: General VADER compound score
    df["vader_score"] = pd.to_numeric(df["vader_compound"], errors="coerce")

    # Metric 4: FinBERT signed score and LM polarity
    if "finbert_signed_score" in df.columns:
        df["finbert_score"] = pd.to_numeric(df["finbert_signed_score"], errors="coerce")
    else:
        df["finbert_score"] = np.nan

    if "lm_polarity" in df.columns:
        df["lm_score"] = pd.to_numeric(df["lm_polarity"], errors="coerce")
    else:
        df["lm_score"] = np.nan

    # Metric 5: Risk / Benefit framing ratio
    df["risk_benefit_ratio"] = df["risks_list"].apply(len) / (df["benefits_list"].apply(len) + 1)

    return df


# ---------------------------------------------------------------------------
# Metrics Aggregation
# ---------------------------------------------------------------------------

def compute_company_metrics(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Calculate metrics for each company across its canonical phases."""
    results = {}

    for cfg in COMPANY_CONFIGS:
        comp_name = cfg["name"]
        flag_col = cfg["flag_col"]
        phase_col = cfg["phase_col"]

        # Filter independently using boolean flag and valid phase assignment
        comp_df = df[df[flag_col] & df[phase_col].notna()].copy()
                # Se stiamo calcolando SpaceX, filtra solo gli articoli che hanno il labelling raffinato
        
        if comp_name == "SpaceX":
            import pandas as pd
            from pathlib import Path
            refined_path = Path(__file__).resolve().parent.parent / "data" / "validation_sourcing_refined_spacex.csv"
            if refined_path.exists():
                refined_urls = set(pd.read_csv(refined_path)["url"])
                comp_df = comp_df[comp_df["url"].isin(refined_urls)].copy()
        
        phase_rows = []
        for phase in CANONICAL_PHASES:
            sub = comp_df[comp_df[phase_col] == phase]
            n = len(sub)
            if n == 0:
                continue

            c_pct = sub["has_company"].mean() * 100.0
            fin_sent_avg = sub["financial_score"].dropna().mean()
            vader_avg = sub["vader_score"].dropna().mean()
            finbert_avg = sub["finbert_score"].dropna().mean() if "finbert_score" in sub.columns else np.nan
            lm_avg = sub["lm_score"].dropna().mean() if "lm_score" in sub.columns else np.nan
            rb_ratio_avg = sub["risk_benefit_ratio"].mean()

            phase_rows.append({
                "phase": phase,
                "display_label": PHASE_LABELS.get(phase, phase.title()),
                "N": n,
                "company_citation_pct": c_pct,
                "financial_sentiment_score": fin_sent_avg,
                "vader_compound_score": vader_avg,
                "finbert_score": finbert_avg,
                "lm_score": lm_avg,
                "risk_benefit_ratio": rb_ratio_avg,
            })

        results[comp_name] = pd.DataFrame(phase_rows)

    return results


def print_summary_table(results: dict[str, pd.DataFrame]) -> None:
    """Print clean raw metrics table per company and phase."""
    print("\n" + "=" * 115)
    print("CANONICAL EVENT STUDY: RAW METRICS PER COMPANY & PHASE")
    print("=" * 115)

    for cfg in COMPANY_CONFIGS:
        comp_name = cfg["name"]
        print(f"\n--- {comp_name.upper()} ({cfg['subtitle']}) ---")
        header = (
            f"{'Phase':<22} | {'N':>6} | {'Company Cit%':>12} | "
            f"{'Gemini':>9} | {'VADER':>9} | {'FinBERT':>9} | {'LM Pol':>9} | {'Risk/Ben Ratio':>14}"
        )
        print(header)
        print("-" * 112)

        summary_df = results[comp_name]
        for _, r in summary_df.iterrows():
            finbert_str = f"{r['finbert_score']:>+9.3f}" if pd.notna(r.get("finbert_score")) else f"{'N/A':>9}"
            lm_str = f"{r['lm_score']:>+9.3f}" if pd.notna(r.get("lm_score")) else f"{'N/A':>9}"
            print(
                f"{r['phase']:<22} | {int(r['N']):>6,} | {r['company_citation_pct']:>11.1f}% | "
                f"{r['financial_sentiment_score']:>+9.3f} | {r['vader_compound_score']:>+9.3f} | "
                f"{finbert_str} | {lm_str} | "
                f"{r['risk_benefit_ratio']:>14.3f}"
            )

    print("\n" + "=" * 115 + "\n")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_company_event_study(cfg: dict, summary_df: pd.DataFrame) -> None:
    """
    Generate publication-ready 3-panel event study plot.
    For SpaceX, generates a unified 3-panel plot:
      - Panel 1: Refined Sourcing (Grouped Bar Chart across 7 categories)
      - Panel 2: Multi-Model Sentiment (VADER, Gemini, FinBERT, LM)
      - Panel 3: Risk / Benefit Framing Ratio
    """
    comp_name = cfg["name"]
    color = cfg["color"]
    out_plot = cfg["out_plot"]

    # -----------------------------------------------------------------------
    # SPECIALIZED UNIFIED 3-PANEL PLOT FOR SPACEX
    # -----------------------------------------------------------------------
    if comp_name == "SpaceX":
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=DPI)

        # Ensure consistent phase ordering across SpaceX
        spacex_phases = [p for p in SPACEX_PHASES if p in summary_df["phase"].values]
        summary_spacex = summary_df.set_index("phase").reindex(spacex_phases).reset_index()

        x = np.arange(len(summary_spacex))
        phase_labels = [SPACEX_PHASE_DISPLAY.get(p, p.title()) for p in summary_spacex["phase"]]

        # -------------------------------------------------------------------
        # Panel 1 (Left): Refined Sourcing (Grouped Bar Chart)
        # -------------------------------------------------------------------
        ax1 = axes[0]
        refined_path = SPACEX_REFINED_CSV if SPACEX_REFINED_CSV.exists() else FALLBACK_REFINED_CSV
        if not refined_path.exists():
            raise FileNotFoundError(f"Missing refined sources dataset for SpaceX: {refined_path}")

        sources_df = pd.read_csv(refined_path, low_memory=False)
        phases_df = pd.read_csv(INPUT_CSV, low_memory=False)
        merged_sources = pd.merge(
            sources_df[["url", "specific_sources"]],
            phases_df[["url", "phase_spacex"]],
            on="url",
            how="inner",
        )
        merged_sources = merged_sources[merged_sources["phase_spacex"].notna()].copy()
        merged_sources["parsed_sources"] = merged_sources["specific_sources"].apply(safe_parse_json_list)

        num_cats = len(REFINED_CATEGORIES)
        bar_width = 0.11
        offsets = np.linspace(-(num_cats - 1) / 2 * bar_width, (num_cats - 1) / 2 * bar_width, num_cats)

        for cat_idx, cat in enumerate(REFINED_CATEGORIES):
            cat_pcts = []
            for p in summary_spacex["phase"]:
                sub = merged_sources[merged_sources["phase_spacex"] == p]
                n_sub = len(sub)
                if n_sub > 0:
                    cnt = sum(cat in s_list for s_list in sub["parsed_sources"])
                    cat_pcts.append((cnt / n_sub) * 100.0)
                else:
                    cat_pcts.append(0.0)

            ax1.bar(
                x + offsets[cat_idx],
                cat_pcts,
                width=bar_width,
                label=cat,
                color=REFINED_CATEGORY_COLORS[cat],
                edgecolor="white",
                linewidth=0.7,
            )

        ax1.set_xticks(x)
        ax1.set_xticklabels(phase_labels, fontsize=9.5)
        ax1.set_ylabel("Articles Citing Source (%)", fontsize=10)
        ax1.set_title("Refined Sourcing (7 Categories)", fontsize=11, fontweight="bold", pad=10)
        ax1.set_ylim(0, 105)
        ax1.yaxis.grid(True, linestyle="--", alpha=0.6)
        ax1.xaxis.grid(False)
        ax1.legend(loc="upper right", fontsize=7.2, frameon=True, ncol=2)

        # -------------------------------------------------------------------
        # Panel 2 (Middle): Multi-Model Sentiment Dynamics (Line Chart)
        # -------------------------------------------------------------------
        ax2 = axes[1]
        ax2.axhline(0.0, color="#7F8C8D", linestyle=":", linewidth=1.0, alpha=0.7)

        y_vader = summary_spacex["vader_compound_score"].tolist()
        y_gemini = summary_spacex["financial_sentiment_score"].tolist()
        y_finbert = summary_spacex["finbert_score"].tolist()
        y_lm = summary_spacex["lm_score"].tolist()

        ax2.plot(x, y_vader, marker="^", color="#2980B9", linestyle="--", linewidth=2.0, markersize=7, label="VADER (General)")
        ax2.plot(x, y_gemini, marker="s", color="#27AE60", linestyle="-", linewidth=2.2, markersize=7, label="Gemini (Financial)")
        ax2.plot(x, y_finbert, marker="o", color="#E74C3C", linestyle="-", linewidth=2.2, markersize=7, label="FinBERT (Financial)")
        ax2.plot(x, y_lm, marker="D", color="#8E44AD", linestyle="-", linewidth=2.2, markersize=7, label="LM (Financial)")

        ax2.set_xticks(x)
        ax2.set_xticklabels(phase_labels, fontsize=9.5)
        ax2.set_ylabel("Sentiment Score (-1.0 to +1.0)", fontsize=10)
        ax2.set_title("Sentiment Dynamics (Multi-Model)", fontsize=11, fontweight="bold", pad=10)
        ax2.set_ylim(-0.4, 1.05)
        ax2.yaxis.grid(True, linestyle="--", alpha=0.6)
        ax2.xaxis.grid(False)
        ax2.legend(loc="upper left", fontsize=8.0, frameon=True)

        # -------------------------------------------------------------------
        # Panel 3 (Right): Risk / Benefit Framing Ratio (Line Chart)
        # -------------------------------------------------------------------
        ax3 = axes[2]
        y_rb = summary_spacex["risk_benefit_ratio"].tolist()
        ax3.axhline(1.0, color="#95A5A6", linestyle="--", linewidth=1.0, alpha=0.8, label="Parity (1.0)")
        ax3.plot(x, y_rb, marker="D", color="#C0392B", linewidth=2.5, markersize=7.5, zorder=4, label="Risk / Benefit Ratio")

        for xi, yi in zip(x, y_rb):
            ax3.annotate(
                f"{yi:.3f}x",
                xy=(xi, yi),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=9.5,
                fontweight="semibold",
                color="#78281F",
            )

        ax3.set_xticks(x)
        ax3.set_xticklabels(phase_labels, fontsize=9.5)
        ax3.set_ylabel("Risk / (Benefit + 1) Ratio", fontsize=10)
        ax3.set_title("Risk / Benefit Framing Ratio", fontsize=11, fontweight="bold", pad=10)
        ax3.set_ylim(0.4, max(max(y_rb) * 1.25, 1.4))
        ax3.yaxis.grid(True, linestyle="--", alpha=0.6)
        ax3.xaxis.grid(False)
        ax3.legend(loc="lower left", fontsize=8.0, frameon=True)

        plt.suptitle(
            "SpaceX Event Study: Coverage Dynamics Across IPO Phases",
            fontsize=13.5,
            fontweight="bold",
            y=0.98,
            color="#1A252F",
        )

        plt.tight_layout(rect=[0, 0, 1, 0.94])

        out_plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_plot, dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        print(f"  [Saved] SpaceX Event Study Plot: {out_plot}")
        return

    # -----------------------------------------------------------------------
    # DEFAULT 3-PANEL PLOT FOR OTHER COMPANIES (OPENAI, ANTHROPIC)
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=DPI)

    x = np.arange(len(summary_df))
    x_labels = [
        f"{row['display_label']}\n(N={int(row['N']):,})"
        for _, row in summary_df.iterrows()
    ]

    # Panel 1: Sourcing (Company Citation Rate %)
    ax1 = axes[0]
    y1 = summary_df["company_citation_pct"].tolist()
    ax1.plot(x, y1, marker="o", color=color, linewidth=2.5, markersize=8, zorder=4)
    ax1.set_title("Company Sourcing (%)", fontsize=11, fontweight="bold", pad=10)
    ax1.set_ylabel("Articles Citing Company (%)", fontsize=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=9.5)
    ax1.set_ylim(0, 105)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax1.xaxis.grid(False)

    for xi, yi in zip(x, y1):
        ax1.annotate(
            f"{yi:.1f}%",
            xy=(xi, yi),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
            fontweight="semibold",
            color="#1B2631",
        )

    # Panel 2: Sentiment Comparison (Financial Sentiment vs General VADER)
    ax2 = axes[1]
    y2_fin = summary_df["financial_sentiment_score"].tolist()
    y2_vad = summary_df["vader_compound_score"].tolist()

    ax2.axhline(0.0, color="#7F8C8D", linestyle="--", linewidth=1.0, alpha=0.7)

    ax2.plot(
        x, y2_fin,
        marker="s", color="#27AE60", linewidth=2.5, markersize=8, zorder=4,
        label="Gemini Financial (-1 to +1)"
    )
    ax2.plot(
        x, y2_vad,
        marker="^", color="#2980B9", linewidth=2.2, markersize=8, linestyle="-.", zorder=4,
        label="VADER General (-1 to +1)"
    )

    if "finbert_score" in summary_df.columns and summary_df["finbert_score"].notna().any():
        ax2.plot(
            x, summary_df["finbert_score"].tolist(),
            marker="o", color="#E74C3C", linewidth=2.0, markersize=7, zorder=4,
            label="FinBERT (-1 to +1)"
        )
    if "lm_score" in summary_df.columns and summary_df["lm_score"].notna().any():
        ax2.plot(
            x, summary_df["lm_score"].tolist(),
            marker="D", color="#8E44AD", linewidth=2.0, markersize=7, zorder=4,
            label="LM Polarity (-1 to +1)"
        )

    ax2.set_title("Sentiment: Financial vs General", fontsize=11, fontweight="bold", pad=10)
    ax2.set_ylabel("Sentiment Score (-1.0 to +1.0)", fontsize=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=9.5)
    ax2.set_ylim(-0.35, 1.1)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax2.xaxis.grid(False)
    ax2.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#BDC3C7", fontsize=8.0, loc="lower left")

    # Panel 3: Risk / Benefit Framing Ratio
    ax3 = axes[2]
    y3 = summary_df["risk_benefit_ratio"].tolist()
    ax3.axhline(1.0, color="#95A5A6", linestyle="--", linewidth=1.0, alpha=0.8, label="Parity (1.0)")
    ax3.plot(x, y3, marker="D", color="#C0392B", linewidth=2.5, markersize=7.5, zorder=4)
    ax3.set_title("Risk / Benefit Framing Ratio", fontsize=11, fontweight="bold", pad=10)
    ax3.set_ylabel("Risk / (Benefit + 1) Ratio", fontsize=10)
    ax3.set_xticks(x)
    ax3.set_xticklabels(x_labels, fontsize=9.5)
    ax3.set_ylim(0.4, max(max(y3) * 1.25, 1.4))
    ax3.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax3.xaxis.grid(False)

    for xi, yi in zip(x, y3):
        ax3.annotate(
            f"{yi:.3f}x",
            xy=(xi, yi),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
            fontweight="semibold",
            color="#78281F",
        )

    plt.suptitle(
        f"{comp_name} Event Study: Coverage Dynamics Across Canonical IPO Phases",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
        color="#1A252F",
    )

    plt.tight_layout(rect=[0, 0, 1, 0.94])

    out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_plot, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved] {comp_name} Event Study Plot: {out_plot}")


# ---------------------------------------------------------------------------
# Main CLI entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 80)
    print("PER-COMPANY EVENT STUDY (MULTI-COMPANY INDEPENDENT FILTERING)")
    print("=" * 80)

    df = load_dataset()
    results = compute_company_metrics(df)

    print_summary_table(results)

    print("Regenerating per-company event study plots...")
    for cfg in COMPANY_CONFIGS:
        plot_company_event_study(cfg, results[cfg["name"]])

    print("\nEvent study completed successfully. All plots regenerated in data/ directory.")
    print("=" * 80)


if __name__ == "__main__":
    main()
