#!/usr/bin/env python3
"""
Recover Paywalled/Blocked Articles via Wayback Machine (Internet Archive).

1. Loads `data/scraped_articles_full.csv`.
2. Filters for rows where `category` is 'PAYWALL/BLOCKED' or 'ERROR'.
3. Queries the Wayback Machine API to find a snapshot of the URL.
4. If a snapshot is found, downloads the HTML and extracts text via `trafilatura`.
5. Updates the dataframe in-place (category='SUCCESS', text_length, article_text).
6. Saves the dataframe back to CSV incrementally every 50 articles.

Usage:
    python3 src/23_recover_paywalled.py --limit 50
    caffeinate -i python3 src/23_recover_paywalled.py
"""
import argparse
import time
from pathlib import Path
import pandas as pd
import requests
import trafilatura

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_CSV = PROJECT_ROOT / "data" / "scraped_articles_full.csv"

def main():
    parser = argparse.ArgumentParser(description="Recover paywalled articles via Wayback Machine.")
    parser.add_argument("--limit", type=int, default=None, help="Max articles to process (default: all).")
    args = parser.parse_args()

    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"File not found: {INPUT_CSV}")

    print("=" * 70)
    print("WAYBACK MACHINE PAYWALL RECOVERY")
    print("=" * 70)

    # Load dataset
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    print(f"Total articles loaded: {len(df):,}")

    # Filter for failed/paywalled articles
    targets = df[df["category"].isin(["PAYWALL/BLOCKED", "ERROR"])].copy()
    print(f"Articles to recover (PAYWALL/BLOCKED or ERROR): {len(targets):,}\n")

    if args.limit:
        targets = targets.head(args.limit)
        print(f"Limiting to first {args.limit} articles for this test run.\n")

    success_count = 0
    processed_count = 0
    start_time = time.time()

    for idx, row in targets.iterrows():
        url = str(row["url"]).strip()
        if not url.startswith("http"):
            continue

        print(f"[{processed_count + 1}/{len(targets)}] Testing: {url[:70]}...")
        
        try:
            # 1. Query Wayback Machine API
            api_url = f"http://archive.org/wayback/available?url={url}"
            response = requests.get(api_url, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            snapshot = data.get("archived_snapshots", {}).get("closest", {})
            snapshot_url = snapshot.get("url")
            
            if snapshot_url:
                # 2. Download snapshot
                snap_response = requests.get(snapshot_url, timeout=20)
                snap_response.raise_for_status()
                
                # 3. Extract text
                text = trafilatura.extract(snap_response.text)
                
                if text and len(text) > 300:
                    # 4. Update DataFrame
                    df.at[idx, "category"] = "SUCCESS"
                    df.at[idx, "text_length"] = len(text)
                    df.at[idx, "article_text"] = text
                    success_count += 1
                    print(f"  ✅ RECOVERED ({len(text):,} chars)")
                else:
                    print(f"  ❌ FAILED (Snapshot found but text too short/empty)")
            else:
                print(f"  ❌ FAILED (No snapshot available)")
                
        except Exception as e:
            print(f"  ❌ ERROR: {e}")

        processed_count += 1

        # Save incrementally every 50 articles
        if processed_count % 50 == 0:
            df.to_csv(INPUT_CSV, index=False)
            print(f"\n  ↳ [SAVED] Progress flushed to {INPUT_CSV.name}\n")

        # Rate limiting (be polite to Internet Archive)
        time.sleep(1.5)

    # Final save
    df.to_csv(INPUT_CSV, index=False)

    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print("RECOVERY SUMMARY")
    print("=" * 70)
    print(f"Total processed : {processed_count:,}")
    print(f"Successfully recovered : {success_count:,}")
    print(f"Success rate : {(success_count/max(processed_count, 1))*100:.1f}%")
    print(f"Duration : {elapsed / 60:.1f} minutes")
    print(f"Updated dataset saved to : {INPUT_CSV}")
    print("=" * 70)

if __name__ == "__main__":
    main()