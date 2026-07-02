#!/usr/bin/env python3
"""
Scraper script for fetching reviews of Indonesian E-Wallet apps from Google Play Store.
"""

import argparse
import json
import os
from datetime import datetime
from time import sleep
import pandas as pd
from tqdm import tqdm
from google_play_scraper import Sort, reviews

DEFAULT_APPS = {
    "dana": "id.dana",
    "gopay": "com.gojek.gopay",
    "shopeepay": "com.shopeepay.id"
}

def scrape_reviews(package_name, lang="id", country="id", start_date=None, end_date=None, batch_size=200, max_pages=500, sleep_sec=0.5):
    """
    Scrapes reviews for a specific app package within a date range [start_date, end_date).
    Filters reviews on the fly and stops early if review date is older than start_date.
    """
    print(f"Scraping reviews for package: {package_name} (lang={lang}, country={country})")
    
    # Convert dates
    if isinstance(start_date, str):
        start_date = datetime.strptime(start_date, "%Y-%m-%d").date()
    elif isinstance(start_date, datetime):
        start_date = start_date.date()
        
    if isinstance(end_date, str):
        end_date = datetime.strptime(end_date, "%Y-%m-%d").date()
    elif isinstance(end_date, datetime):
        end_date = end_date.date()

    token = None
    page = 0
    kept_reviews = []
    
    pbar = tqdm(total=max_pages, desc=f"{package_name}")
    while page < max_pages:
        page += 1
        try:
            batch, token = reviews(
                package_name,
                lang=lang,
                country=country,
                sort=Sort.NEWEST,
                count=batch_size,
                continuation_token=token
            )
        except Exception as e:
            print(f"\nError fetching page {page} for {package_name}: {e}")
            break

        if not batch:
            break

        stop_here = False
        for r in batch:
            at = r.get("at")
            if at is None:
                continue

            at_date = at.date()

            # Date filtering
            if start_date and at_date < start_date:
                stop_here = True
                continue
            
            if end_date and at_date >= end_date:
                continue # Skip newer than end_date

            if (not start_date or at_date >= start_date) and (not end_date or at_date < end_date):
                kept_reviews.append({
                    "package": package_name,
                    "lang": lang,
                    "country": country,
                    "reviewId": r.get("reviewId"),
                    "userName": r.get("userName"),
                    "score": r.get("score"),
                    "at": at.isoformat(),
                    "content": r.get("content"),
                    "replyContent": r.get("replyContent"),
                    "repliedAt": r.get("repliedAt").isoformat() if r.get("repliedAt") else None,
                    "thumbsUpCount": r.get("thumbsUpCount"),
                    "reviewCreatedVersion": r.get("reviewCreatedVersion")
                })

        pbar.update(1)
        if stop_here or not token:
            break

        sleep(sleep_sec)
        
    pbar.close()
    return kept_reviews

def main():
    parser = argparse.ArgumentParser(description="Google Play reviews scraper for portfolio project")
    parser.add_argument("--apps", nargs="+", help="App packages to scrape (e.g. id.dana com.gojek.gopay)")
    parser.add_argument("--start", default="2025-05-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2025-06-01", help="End date (YYYY-MM-DD)")
    parser.add_argument("--lang", default="id", help="Language code")
    parser.add_argument("--country", default="id", help="Country code")
    parser.add_argument("--out", default="data/dataset_ewallet.csv", help="Output path for merged dataset")
    parser.add_argument("--batch-size", type=int, default=200, help="Batch size per request")
    parser.add_argument("--max-pages", type=int, default=500, help="Max pages per app")
    parser.add_argument("--sleep", type=float, default=0.5, help="Sleep between requests")
    
    args = parser.parse_args()
    
    apps_to_scrape = args.apps if args.apps else list(DEFAULT_APPS.values())
    
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    
    all_data = []
    for app in apps_to_scrape:
        reviews_list = scrape_reviews(
            package_name=app,
            lang=args.lang,
            country=args.country,
            start_date=args.start,
            end_date=args.end,
            batch_size=args.batch_size,
            max_pages=args.max_pages,
            sleep_sec=args.sleep
        )
        print(f"Scraped {len(reviews_list):,} reviews for {app}")
        all_data.extend(reviews_list)
        
    if not all_data:
        print("No reviews scraped.")
        return
        
    df = pd.DataFrame(all_data).drop_duplicates(subset=["reviewId", "lang", "country"])
    df.sort_values("at", ascending=False, inplace=True)
    
    # Save output
    df.to_csv(args.out, index=False)
    print(f"✅ Saved total {len(df):,} unique reviews to {args.out}")

if __name__ == "__main__":
    main()
