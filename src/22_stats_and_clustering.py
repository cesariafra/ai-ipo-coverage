#!/usr/bin/env python3
"""
Statistical Hypothesis Testing (t-tests) & Unsupervised Risk/Benefit Clustering.

1. Loads `data/articles_with_phases.csv` and merges with `data/finbert_lm_results.csv`.
2. Runs independent two-sample t-tests (`scipy.stats.ttest_ind`) comparing the
   `rumor` phase vs. `confidential_filing` phase for OpenAI and Anthropic across:
   - VADER sentiment
   - FinBERT sentiment
   - Gemini financial sentiment
   - Risk/Benefit ratio
3. Extracts and flattens all phrases from `risks` and `benefits`, vectorizes them
   with `TfidfVectorizer`, clusters each into 5 macro-themes with `KMeans`, and
   prints the top 5 most common phrases per cluster for manual theme labeling.

Usage:
    python src/22_stats_and_clustering.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd
from scipy.stats import ttest_ind
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PHASES_CSV = PROJECT_ROOT / "data" / "articles_with_phases.csv"
FINBERT_LM_CSV = PROJECT_ROOT / "data" / "finbert_lm_results.csv"

COMPANIES = [
    ("OpenAI", "is_openai", "phase_openai"),
    ("Anthropic", "is_anthropic", "phase_anthropic"),
]

METRICS = [
    ("VADER Sentiment", "vader_score"),
    ("FinBERT Sentiment", "finbert_score"),
    ("Gemini Financial", "financial_score"),
    ("Risk/Benefit Ratio", "risk_benefit_ratio"),
]

N_CLUSTERS = 5
TOP_PHRASES_PER_CLUSTER = 5
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def safe_parse_json_list(val) -> list[str]:
    """Parse JSON string arrays into lists of cleaned non-empty strings."""
    if not isinstance(val, str) or not val.strip():
        return []
    try:
        parsed = json.loads(val)
        if not isinstance(parsed, list):
            return []
        return [str(item).strip() for item in parsed if str(item).strip()]
    except (json.JSONDecodeError, ValueError):
        return []


def load_and_merge_data() -> pd.DataFrame:
    """Load canonical phases dataset and merge with FinBERT/LM results."""
    if not PHASES_CSV.exists():
        raise FileNotFoundError(f"Missing required dataset: {PHASES_CSV}")

    df = pd.read_csv(PHASES_CSV, low_memory=False)

    if FINBERT_LM_CSV.exists():
        finbert_df = pd.read_csv(FINBERT_LM_CSV, low_memory=False)
        overlap_cols = [c for c in finbert_df.columns if c != "url" and c in df.columns]
        if overlap_cols:
            df = df.drop(columns=overlap_cols)
        df = pd.merge(df, finbert_df, on="url", how="left")
    else:
        print(f"Warning: {FINBERT_LM_CSV} not found; using columns in {PHASES_CSV.name} if present.")

    # Parse JSON list columns
    df["risks_list"] = df["risks"].apply(safe_parse_json_list)
    df["benefits_list"] = df["benefits"].apply(safe_parse_json_list)

    # Numeric sentiment and framing metrics
    sent_map = {"Negative": -1.0, "Neutral": 0.0, "Positive": 1.0}
    df["financial_score"] = df["financial_sentiment"].map(sent_map)
    df["vader_score"] = pd.to_numeric(df["vader_compound"], errors="coerce")
    df["finbert_score"] = pd.to_numeric(df.get("finbert_signed_score"), errors="coerce")
    df["risk_benefit_ratio"] = (
        df["risks_list"].apply(len) / (df["benefits_list"].apply(len) + 1)
    )

    print(f"Loaded {len(df):,} articles from {PHASES_CSV.name} (merged with {FINBERT_LM_CSV.name}).")
    return df


# ---------------------------------------------------------------------------
# Statistical Tests (t-tests)
# ---------------------------------------------------------------------------

def run_phase_ttests(df: pd.DataFrame) -> None:
    """Compare rumor vs. confidential_filing for OpenAI and Anthropic using Welch's t-test."""
    print("\n" + "=" * 96)
    print("STATISTICAL TESTS: RUMOR vs. CONFIDENTIAL FILING (Welch's t-test)")
    print("=" * 96)
    header = (
        f"{'Company':<11} | {'Metric':<20} | {'Rumor Mean':>10} | "
        f"{'Filing Mean':>11} | {'p-value':>11} | {'Significant? (p < 0.05)':<23}"
    )
    print(header)
    print("-" * 96)

    for comp_name, flag_col, phase_col in COMPANIES:
        comp_df = df[df[flag_col].fillna(False).astype(bool)].copy()
        rumor_df = comp_df[comp_df[phase_col] == "rumor"]
        filing_df = comp_df[comp_df[phase_col] == "confidential_filing"]

        for metric_label, col in METRICS:
            rumor_vals = rumor_df[col].dropna()
            filing_vals = filing_df[col].dropna()

            rumor_mean = rumor_vals.mean()
            filing_mean = filing_vals.mean()

            _, p_val = ttest_ind(rumor_vals, filing_vals, equal_var=False)
            is_sig = "YES" if p_val < 0.05 else "NO"
            p_str = f"{p_val:.2e}" if p_val < 0.0001 else f"{p_val:.4f}"

            print(
                f"{comp_name:<11} | {metric_label:<20} | {rumor_mean:>+10.4f} | "
                f"{filing_mean:>+11.4f} | {p_str:>11} | {is_sig:<23}"
            )
        print("-" * 96)


# ---------------------------------------------------------------------------
# Unsupervised Clustering (TF-IDF + KMeans)
# ---------------------------------------------------------------------------

def cluster_phrases(
    phrases: list[str],
    title: str,
    n_clusters: int = N_CLUSTERS,
    top_n: int = TOP_PHRASES_PER_CLUSTER,
) -> None:
    """Vectorize flattened phrases with TF-IDF, cluster with KMeans, and print top phrases."""
    print("\n" + "=" * 96)
    print(f"UNSUPERVISED CLUSTERING: {title.upper()} (Total phrases: {len(phrases):,})")
    print("=" * 96)

    if len(phrases) < n_clusters:
        print(f"Not enough phrases ({len(phrases)}) to form {n_clusters} clusters.")
        return

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000,
    )
    tfidf_matrix = vectorizer.fit_transform(phrases)

    kmeans = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=10)
    labels = kmeans.fit_predict(tfidf_matrix)

    # Group original phrases by cluster and count frequencies
    cluster_phrases_map: dict[int, list[str]] = {i: [] for i in range(n_clusters)}
    for phrase, label in zip(phrases, labels):
        cluster_phrases_map[int(label)].append(phrase)

    for cluster_id in range(n_clusters):
        c_phrases = cluster_phrases_map[cluster_id]
        counts = Counter(c_phrases)
        top_items = counts.most_common(top_n)
        print(f"\nCluster {cluster_id} (Total mentions: {len(c_phrases):,}, Unique: {len(counts):,}):")
        for rank, (phrase, freq) in enumerate(top_items, start=1):
            print(f"  {rank}. {phrase} ({freq:,})")


def run_risk_benefit_clustering(df: pd.DataFrame) -> None:
    """Flatten risks and benefits columns and cluster each into 5 macro-themes."""
    all_risks = [phrase for sublist in df["risks_list"] for phrase in sublist]
    all_benefits = [phrase for sublist in df["benefits_list"] for phrase in sublist]

    cluster_phrases(all_risks, title="Risks")
    cluster_phrases(all_benefits, title="Benefits")


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    df = load_and_merge_data()
    run_phase_ttests(df)
    run_risk_benefit_clustering(df)
    print("\n" + "=" * 96)
    print("Statistical tests and clustering completed successfully.")
    print("=" * 96)


if __name__ == "__main__":
    main()
