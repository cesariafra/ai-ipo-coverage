#!/usr/bin/env python3
"""
Company-Specific Event Study Analysis (Canonical UROP Phases).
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
INPUT_CSV    = PROJECT_ROOT / "data" / "articles_with_phases.csv"
FINBERT_LM_CSV = PROJECT_ROOT / "data" / "finbert_lm_results.csv"

OUT_OPENAI    = PROJECT_ROOT / "data" / "plot_event_study_openai.png"
OUT_ANTHROPIC = PROJECT_ROOT / "data" / "plot_event_study_anthropic.png"
OUT_SPACEX    = PROJECT_ROOT / "data" / "plot_event_study_spacex.png"

DPI = 300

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
        "out_plot": OUT_OPENAI,
        "subtitle": "Confidential S-1 Filing: June 08, 2026",
    },
    {
        "name": "Anthropic",
        "flag_col": "is_anthropic",
        "phase_col": "phase_anthropic",
        "out_plot": OUT_ANTHROPIC,
        "subtitle": "Confidential S-1: June 01, 2026 | Public S-1: Oct 26, 2026",
    },
    {
        "name": "SpaceX",
        "flag_col": "is_spacex",
        "phase_col": "phase_spacex",
        "out_plot": OUT_SPACEX,
        "subtitle": "Public S-1: May 20, 2026 | Target Listing: June 12, 2026",
    },
]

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
    "Company Spokesperson": "#1B4965",
    "Company Executive": "#2A9D8F",
    "Company Document": "#E76F51",
    "Third Party": "#F4A261",
    "Analyst": "#8338EC",
    "Journalist": "#3A86FF",
    "Anonymous": "#6C757D",
}

try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    plt.style.use("seaborn-whitegrid")

def safe_parse_json_list(val) -> list:
    if not isinstance(val, str) or not val.strip():
        return []
    try:
        parsed = json.loads(val)
        return parsed if isinstance(parsed, list) else []
    except (json.JSONDecodeError, ValueError):
        return []

def load_dataset() -> pd.DataFrame:
    print("=" * 80)
    print("LOADING CANONICAL PHASE DATASET")
    print("=" * 80)
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Missing required dataset: {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV, low_memory=False)
    print(f"Loaded {len(df):,} total rows from: {INPUT_CSV.name}")

    if FINBERT_LM_CSV.exists():
        finbert_df = pd.read_csv(FINBERT_LM_CSV, low_memory=False)
        overlap_cols = [c for c in finbert_df.columns if c != "url" and c in df.columns]
        if overlap_cols:
            df = df.drop(columns=overlap_cols)
        df = pd.merge(df, finbert_df, on="url", how="left")
        print(f"Merged {len(finbert_df):,} rows from FinBERT/LM results: {FINBERT_LM_CSV.name}")
    else:
        print(f"Warning: FinBERT/LM results file not found at {FINBERT_LM_CSV}")

    df["sources_list"] = df["sources"].apply(safe_parse_json_list)
    df["risks_list"] = df["risks"].apply(safe_parse_json_list)
    df["benefits_list"] = df["benefits"].apply(safe_parse_json_list)

    sent_map = {"Negative": -1.0, "Neutral": 0.0, "Positive": 1.0}
    df["financial_score"] = df["financial_sentiment"].map(sent_map)
    df["vader_score"] = pd.to_numeric(df["vader_compound"], errors="coerce")
    
    if "finbert_signed_score" in df.columns:
        df["finbert_score"] = pd.to_numeric(df["finbert_signed_score"], errors="coerce")
    else:
        df["finbert_score"] = np.nan

    if "lm_polarity" in df.columns:
        df["lm_score"] = pd.to_numeric(df["lm_polarity"], errors="coerce")
    else:
        df["lm_score"] = np.nan

    df["risk_benefit_ratio"] = df["risks_list"].apply(len) / (df["benefits_list"].apply(len) + 1)

    return df

def compute_company_metrics(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    results = {}

    for cfg in COMPANY_CONFIGS:
        comp_name = cfg["name"]
        flag_col = cfg["flag_col"]
        phase_col = cfg["phase_col"]

        comp_df = df[df[flag_col] & df[phase_col].notna()].copy()
        
        # Carica i dati raffinati a 7 categorie per l'azienda corrente
        refined_filename = f"validation_sourcing_refined_{comp_name.lower()}.csv"
        refined_path = PROJECT_ROOT / "data" / refined_filename
        
        refined_sources_map = {}
        if refined_path.exists():
            refined_df = pd.read_csv(refined_path, low_memory=False)
            for _, row in refined_df.iterrows():
                refined_sources_map[row["url"]] = safe_parse_json_list(row["specific_sources"])
            print(f"[{comp_name}] Loaded refined sources from {refined_filename}")
        else:
            print(f"[{comp_name}] Warning: {refined_filename} not found. Refined sources will be empty.")

        phase_rows = []
        for phase in CANONICAL_PHASES:
            sub = comp_df[comp_df[phase_col] == phase]
            n = len(sub)
            if n == 0:
                continue

            fin_sent_avg = sub["financial_score"].dropna().mean()
            vader_avg = sub["vader_score"].dropna().mean()
            finbert_avg = sub["finbert_score"].dropna().mean() if "finbert_score" in sub.columns else np.nan
            lm_avg = sub["lm_score"].dropna().mean() if "lm_score" in sub.columns else np.nan
            rb_ratio_avg = sub["risk_benefit_ratio"].mean()

            # Calcola le percentuali per le 7 categorie
            source_pcts = {cat: 0.0 for cat in REFINED_CATEGORIES}
            if refined_sources_map:
                sub_refined = sub[sub["url"].isin(refined_sources_map.keys())]
                n_refined = len(sub_refined)
                if n_refined > 0:
                    for cat in REFINED_CATEGORIES:
                        cnt = sum(cat in refined_sources_map[u] for u in sub_refined["url"])
                        source_pcts[cat] = (cnt / n_refined) * 100.0

            row_dict = {
                "phase": phase,
                "display_label": PHASE_LABELS.get(phase, phase.title()),
                "N": n,
                "financial_sentiment_score": fin_sent_avg,
                "vader_compound_score": vader_avg,
                "finbert_score": finbert_avg,
                "lm_score": lm_avg,
                "risk_benefit_ratio": rb_ratio_avg,
            }
            row_dict.update(source_pcts)
            phase_rows.append(row_dict)

        results[comp_name] = pd.DataFrame(phase_rows)

    return results

def print_summary_table(results: dict[str, pd.DataFrame]) -> None:
    print("\n" + "=" * 115)
    print("CANONICAL EVENT STUDY: RAW METRICS PER COMPANY & PHASE")
    print("=" * 115)

    for cfg in COMPANY_CONFIGS:
        comp_name = cfg["name"]
        print(f"\n--- {comp_name.upper()} ({cfg['subtitle']}) ---")
        header = (
            f"{'Phase':<22} | {'N':>6} | {'Spokes':>7} | {'Exec':>7} | {'Doc':>7} | "
            f"{'Gemini':>8} | {'VADER':>8} | {'FinBERT':>8} | {'LM':>8} | {'Risk/Ben':>9}"
        )
        print(header)
        print("-" * 112)

        summary_df = results[comp_name]
        for _, r in summary_df.iterrows():
            finbert_str = f"{r['finbert_score']:>+8.3f}" if pd.notna(r.get("finbert_score")) else f"{'N/A':>8}"
            lm_str = f"{r['lm_score']:>+8.3f}" if pd.notna(r.get("lm_score")) else f"{'N/A':>8}"
            print(
                f"{r['phase']:<22} | {int(r['N']):>6,} | "
                f"{r['Company Spokesperson']:>6.1f}% | {r['Company Executive']:>6.1f}% | {r['Company Document']:>6.1f}% | "
                f"{r['financial_sentiment_score']:>+8.3f} | {r['vader_compound_score']:>+8.3f} | "
                f"{finbert_str} | {lm_str} | "
                f"{r['risk_benefit_ratio']:>9.3f}"
            )

    print("\n" + "=" * 115 + "\n")

def plot_company_event_study(cfg: dict, summary_df: pd.DataFrame) -> None:
    comp_name = cfg["name"]
    out_plot = cfg["out_plot"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=DPI)

    x = np.arange(len(summary_df))
    x_labels = [
        f"{row['display_label']}\n(N={int(row['N']):,})"
        for _, row in summary_df.iterrows()
    ]

    # Panel 1: Refined Sourcing (Grouped Bar Chart)
    ax1 = axes[0]
    num_cats = len(REFINED_CATEGORIES)
    bar_width = 0.11
    offsets = np.linspace(-(num_cats - 1) / 2 * bar_width, (num_cats - 1) / 2 * bar_width, num_cats)

    for cat_idx, cat in enumerate(REFINED_CATEGORIES):
        vals = summary_df[cat].tolist()
        ax1.bar(
            x + offsets[cat_idx],
            vals,
            width=bar_width,
            label=cat,
            color=REFINED_CATEGORY_COLORS[cat],
            edgecolor="white",
            linewidth=0.7,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=9.5)
    ax1.set_ylabel("Articles Citing Source (%)", fontsize=10)
    ax1.set_title("Refined Sourcing (7 Categories)", fontsize=11, fontweight="bold", pad=10)
    ax1.set_ylim(0, 105)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax1.xaxis.grid(False)
    ax1.legend(loc="upper right", fontsize=7.2, frameon=True, ncol=2)

    # Panel 2: Multi-Model Sentiment Dynamics (Line Chart)
    ax2 = axes[1]
    ax2.axhline(0.0, color="#7F8C8D", linestyle=":", linewidth=1.0, alpha=0.7)

    y_vader = summary_df["vader_compound_score"].tolist()
    y_gemini = summary_df["financial_sentiment_score"].tolist()
    y_finbert = summary_df["finbert_score"].tolist()
    y_lm = summary_df["lm_score"].tolist()

    ax2.plot(x, y_vader, marker="^", color="#2980B9", linestyle="--", linewidth=2.0, markersize=7, label="VADER (General)")
    ax2.plot(x, y_gemini, marker="s", color="#27AE60", linestyle="-", linewidth=2.2, markersize=7, label="Gemini (Financial)")
    ax2.plot(x, y_finbert, marker="o", color="#E74C3C", linestyle="-", linewidth=2.2, markersize=7, label="FinBERT (Financial)")
    ax2.plot(x, y_lm, marker="D", color="#8E44AD", linestyle="-", linewidth=2.2, markersize=7, label="LM (Financial)")

    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=9.5)
    ax2.set_ylabel("Sentiment Score (-1.0 to +1.0)", fontsize=10)
    ax2.set_title("Sentiment Dynamics (Multi-Model)", fontsize=11, fontweight="bold", pad=10)
    ax2.set_ylim(-0.4, 1.05)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax2.xaxis.grid(False)
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True)

    # Panel 3: Risk / Benefit Framing Ratio (Line Chart)
    ax3 = axes[2]
    y_rb = summary_df["risk_benefit_ratio"].tolist()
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
    ax3.set_xticklabels(x_labels, fontsize=9.5)
    ax3.set_ylabel("Risk / (Benefit + 1) Ratio", fontsize=10)
    ax3.set_title("Risk / Benefit Framing Ratio", fontsize=11, fontweight="bold", pad=10)
    ax3.set_ylim(0.4, max(max(y_rb) * 1.25, 1.4))
    ax3.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax3.xaxis.grid(False)
    ax3.legend(loc="lower left", fontsize=8.0, frameon=True)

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