#!/usr/bin/env python3
"""
Text preprocessing and cleaning pipeline for Indonesian e-wallet reviews.
Normalizes slang, removes noise, and stems Indonesian words using Sastrawi.
"""

import os
import re
import argparse
import unicodedata
import pandas as pd
from tqdm import tqdm
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# Setup directories
DATA_DIR = "data"
ALAY_DICT_URL = "https://raw.githubusercontent.com/nasalsabila/kamus-alay/refs/heads/master/colloquial-indonesian-lexicon.csv"
ALAY_DICT_PATH = os.path.join(DATA_DIR, "colloquial-indonesian-lexicon.csv")

# Pre-compiled regex patterns for speed
_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_PATTERN = re.compile(r"@\w+")
_HASHTAG_PATTERN = re.compile(r"#\w+")
_NON_WS_PATTERN = re.compile(r"[^\w\s]", flags=re.UNICODE)  # non-alphanumeric except whitespace
_REPEAT_PATTERN = re.compile(r"(.)\1{2,}")  # repeated chars (3+ times) -> 2 times
_MULTI_WS_PATTERN = re.compile(r"\s+")

# Global variables for cached resources
_alay_dict = None
_stemmer = None

def get_alay_dict():
    """Load slang dictionary from local cache, or download it if missing."""
    global _alay_dict
    if _alay_dict is not None:
        return _alay_dict
        
    if not os.path.exists(ALAY_DICT_PATH):
        print(f"Slang dictionary not found at {ALAY_DICT_PATH}. Downloading...")
        try:
            os.makedirs(DATA_DIR, exist_ok=True)
            df_alay = pd.read_csv(ALAY_DICT_URL)
            df_alay.to_csv(ALAY_DICT_PATH, index=False)
            print(f"Downloaded and saved slang dictionary to {ALAY_DICT_PATH}")
        except Exception as e:
            print(f"Warning: Failed to download slang dictionary: {e}. Slang normalization will be skipped.")
            _alay_dict = {}
            return _alay_dict
            
    try:
        df_alay = pd.read_csv(ALAY_DICT_PATH)
        _alay_dict = dict(zip(df_alay['slang'], df_alay['formal']))
    except Exception as e:
        print(f"Error loading slang dictionary: {e}")
        _alay_dict = {}
        
    return _alay_dict

def get_stemmer():
    """Lazy initialize and cache Sastrawi stemmer."""
    global _stemmer
    if _stemmer is None:
        factory = StemmerFactory()
        _stemmer = factory.create_stemmer()
    return _stemmer

def clean_text(text: str, normalize_slang: bool = True, stem: bool = True) -> str:
    """
    Standard cleaning pipeline for Indonesian text.
    1. Lowercase and normalize unicode.
    2. Remove URLs, mentions, and hashtags.
    3. Collapse characters repeated 3+ times to 2 times (e.g. 'baguuuus' -> 'baguus').
    4. Remove punctuation.
    5. Replace slang words with formal Indonesian words (optional).
    6. Stem words using Sastrawi (optional).
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # Normalize unicode & lowercase
    s = unicodedata.normalize("NFKC", text).lower()

    # Remove URLs, mentions, hashtags
    s = _URL_PATTERN.sub(" ", s)
    s = _MENTION_PATTERN.sub(" ", s)
    s = _HASHTAG_PATTERN.sub(" ", s)

    # Collapse repeated chars (e.g., baguuuus -> baguus)
    s = _REPEAT_PATTERN.sub(r"\1\1", s)

    # Remove punctuation/symbols, keep alphanumeric and whitespace
    s = _NON_WS_PATTERN.sub(" ", s)

    # Collapse whitespace
    s = _MULTI_WS_PATTERN.sub(" ", s).strip()

    # Tokenize
    tokens = s.split()

    # Normalize slang
    if normalize_slang:
        alay_map = get_alay_dict()
        if alay_map:
            tokens = [alay_map.get(w, w) for w in tokens]

    # Stemming
    if stem:
        stemmer = get_stemmer()
        tokens = [stemmer.stem(w) for w in tokens]

    return " ".join(tokens)

def main():
    parser = argparse.ArgumentParser(description="Clean and preprocess text reviews")
    parser.add_argument("--in-csv", default="data/dataset_ewallet.csv", help="Input CSV path")
    parser.add_argument("--out-csv", default="data/preprocessed_ewallet.csv", help="Output CSV path")
    parser.add_argument("--text-col", default="content", help="Column name containing reviews")
    parser.add_argument("--score-col", default="score", help="Column name containing ratings")
    parser.add_argument("--no-slang", action="store_true", help="Disable slang normalization")
    parser.add_argument("--no-stem", action="store_true", help="Disable stemming")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.in_csv):
        print(f"Error: Input file {args.in_csv} does not exist.")
        return
        
    print(f"Loading data from {args.in_csv}...")
    df = pd.read_csv(args.in_csv)
    
    # Check text column
    if args.text_col not in df.columns:
        print(f"Error: Text column '{args.text_col}' not found in dataset. Columns: {df.columns.tolist()}")
        return

    print("Cleaning text (this can take several minutes due to stemming)...")
    tqdm.pandas(desc="Preprocessing reviews")
    df["clean_text"] = df[args.text_col].progress_apply(
        lambda x: clean_text(x, normalize_slang=not args.no_slang, stem=not args.no_stem)
    )
    
    # Map score (1-5) to label_id (0: Neg, 1: Neu, 2: Pos) if score_col exists
    if args.score_col in df.columns:
        label_map = {1: 0, 2: 0, 3: 1, 4: 2, 5: 2}
        df["label_id"] = df[args.score_col].map(label_map)
        print("Mapped 'score' column to 'label_id' (0: Neg, 1: Neu, 2: Pos)")
        
    df.to_csv(args.out_csv, index=False, encoding="utf-8")
    print(f"✅ Preprocessing complete! Saved to {args.out_csv}")

if __name__ == "__main__":
    main()
