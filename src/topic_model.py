#!/usr/bin/env python3
"""
Topic modeling pipeline using BERTopic for e-wallet reviews.
Supports subset analysis by e-wallet package and sentiment class.
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic

# Predefined Indonesian stopwords and custom e-wallet noise words
INDONESIAN_STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "dengan", "atau", "untuk", "pada", "itu", "ini",
    "karena", "jadi", "sudah", "belum", "bisa", "nggak", "tidak", "enggak", "ga", "gak",
    "saja", "aja", "nya", "ku", "mu", "kami", "kita", "kamu", "saya", "aku", "dia", "mereka",
    "dengan", "ia", "bahwa", "oleh", "juga", "untuk", "adalah", "sebagai", "untuk", "telah"
}

EXTRA_STOPWORDS = [
    "ok", "oke", "okay", "jos", "mantap", "mantapp", "mantappp", "aplikasi", "aplikasinya",
    "bagus", "baguss", "bagusss", "sangat", "banget", "sekali", "very", "good", "nice",
    "okeh", "okehh", "mantep", "mantabb", "bantu", "bintang", "kasih", "kasihh", "beri",
    "gopay", "gojek", "shopee", "shopeepay", "dana", "e-wallet", "ewallet", "app", "apps",
    "com", "id", "shope", "danaa", "gopayy"
]

ALL_STOPWORDS = list(INDONESIAN_STOPWORDS.union(set(EXTRA_STOPWORDS)))

LABEL_NAMES = {0: "negatif", 1: "netral", 2: "positif"}

def make_adaptive_vectorizer(n_docs, stopwords=ALL_STOPWORDS, ngram=(1, 2)):
    """
    Creates a CountVectorizer with parameters adapted to the dataset size.
    Prevents ValueError: max_df corresponds to fewer documents than min_df.
    """
    if n_docs < 100:
        min_df = 1
        max_df = 1.0
    elif n_docs < 500:
        min_df = 2
        max_df = 0.98
    elif n_docs < 2000:
        min_df = 5
        max_df = 0.95
    else:
        min_df = 10
        max_df = 0.90
        
    # Validation check to ensure consistency
    max_allowed_min_df = max(1, int(np.floor(max_df * n_docs)))
    if min_df > max_allowed_min_df:
        min_df = max_allowed_min_df
        
    return CountVectorizer(
        stop_words=stopwords,
        ngram_range=ngram,
        min_df=min_df,
        max_df=max_df
    )

def run_bertopic_pipeline(
    df,
    package,
    label_id,
    text_col="clean_text",
    min_topic_size=15,
    top_n_words=10,
    out_dir="output/topics",
    embedding_model="paraphrase-multilingual-mpnet-base-v2"
):
    """
    Extract topics from a specific subset (package & sentiment) of the dataset.
    """
    label_str = LABEL_NAMES.get(label_id, str(label_id))
    print(f"\n--- Running BERTopic for {package} | Sentiment: {label_str} ---")
    
    # Filter subset
    sub = df[(df["package"] == package) & (df["label_id"] == label_id)].copy()
    sub[text_col] = sub[text_col].fillna("").astype(str)
    
    # Drop empty and short texts
    sub = sub[sub[text_col].str.strip() != ""]
    sub = sub[sub[text_col].str.split().str.len() >= 3]
    sub = sub.drop_duplicates(subset=[text_col])
    
    n_docs = len(sub)
    print(f"Number of documents in subset: {n_docs}")
    
    if n_docs < 30:
        print(f"⚠️ Skipping BERTopic: Document count ({n_docs}) is too small to build stable topics.")
        return None, None
        
    # Scale min_topic_size if needed
    if n_docs < 2 * min_topic_size:
        min_topic_size = max(5, n_docs // 6)
        print(f"Adjusting min_topic_size to {min_topic_size} due to small dataset size.")

    # Create adaptive vectorizer
    vectorizer = make_adaptive_vectorizer(n_docs)
    
    # Initialize embedding model
    print(f"Initializing embedding model: {embedding_model}...")
    embedder = SentenceTransformer(embedding_model)
    
    # Run BERTopic
    topic_model = BERTopic(
        embedding_model=embedder,
        vectorizer_model=vectorizer,
        language="indonesian",
        nr_topics="auto",
        min_topic_size=min_topic_size,
        top_n_words=top_n_words,
        calculate_probabilities=False,
        verbose=True
    )
    
    docs = sub[text_col].tolist()
    print("Fitting BERTopic model...")
    topics, _ = topic_model.fit_transform(docs)
    
    info = topic_model.get_topic_info()
    
    # Save outputs
    pkg_stem = package.replace(".", "_")
    subset_dir = os.path.join(out_dir, f"{pkg_stem}_{label_str}")
    os.makedirs(subset_dir, exist_ok=True)
    
    info.to_csv(os.path.join(subset_dir, "topic_info.csv"), index=False)
    topic_model.save(os.path.join(subset_dir, "bertopic_model"), serialization="safetensors", 
                     save_ctfidf=True, save_embedding_model=False)
    
    print(f"Saved topic info and model to {subset_dir}")
    
    # Generate and save bar chart visualization
    try:
        fig = topic_model.visualize_barchart(top_n_topics=8, n_words=5)
        # Check if we can write HTML
        fig.write_html(os.path.join(subset_dir, "topic_barchart.html"))
        print(f"Saved interactive topic bar chart to {subset_dir}/topic_barchart.html")
    except Exception as e:
        print(f"Could not save plotly barchart: {e}")
        
    # Generate and save a Static Seaborn Plot for PDF/Reports
    try:
        generate_static_barplot(info, package, label_str, subset_dir)
    except Exception as e:
        print(f"Could not generate static seaborn plot: {e}")
        
    # Generate Word Cloud
    try:
        generate_wordcloud(docs, subset_dir)
    except Exception as e:
        print(f"Could not generate Word Cloud: {e}")
        
    return topic_model, info

def generate_static_barplot(info_df, package, label_name, out_dir, top_n=5):
    """Generate a clean static horizontal barplot of topics count."""
    df_plot = info_df[info_df["Topic"] != -1].copy()
    if df_plot.empty:
        return
        
    df_plot = df_plot.sort_values("Count", ascending=False).head(top_n)
    
    plt.figure(figsize=(9, 4.5))
    colors = sns.color_palette("viridis", len(df_plot))
    sns.barplot(data=df_plot, x="Count", y="Name", palette=colors)
    plt.title(f"Top {top_n} {label_name.capitalize()} Topics for {package}")
    plt.xlabel("Number of Reviews")
    plt.ylabel("Topic (ID & Words)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "topic_distribution.png"), dpi=300)
    plt.close()

def generate_wordcloud(docs, out_dir):
    """Generate and save wordcloud visualization of the text docs."""
    from wordcloud import WordCloud
    
    all_text = " ".join(docs)
    if not all_text.strip():
        return
        
    wordcloud = WordCloud(
        background_color="white",
        width=800,
        height=400,
        stopwords=set(ALL_STOPWORDS),
        max_words=100
    ).generate(all_text)
    
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "wordcloud.png"), dpi=300)
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="BERTopic modeling for Indonesian e-wallet reviews")
    parser.add_argument("--data", default="data/preprocessed_ewallet.csv", help="Input CSV data path")
    parser.add_argument("--apps", nargs="+", help="App packages to model (e.g. id.dana com.gojek.gopay)")
    parser.add_argument("--sentiments", nargs="+", type=int, default=[0, 2], help="Sentiments to model (0=Neg, 2=Pos)")
    parser.add_argument("--out-dir", default="output/topics", help="Topic modeling output folder")
    parser.add_argument("--min-size", type=int, default=15, help="Minimum topic size")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.data):
        print(f"Error: Input data {args.data} not found.")
        return
        
    df = pd.read_csv(args.data)
    
    # Check required columns
    required = ["package", "label_id", "clean_text"]
    for col in required:
        if col not in df.columns:
            print(f"Error: Column '{col}' is missing from {args.data}. Make sure to preprocess your dataset first.")
            return

    apps_list = args.apps if args.apps else df["package"].unique()
    
    for app in apps_list:
        for sent in args.sentiments:
            run_bertopic_pipeline(
                df=df,
                package=app,
                label_id=sent,
                min_topic_size=args.min_size,
                out_dir=args.out_dir
            )
            
    print(f"\n✅ All topic models and visualizations saved in: {args.out_dir}")

if __name__ == "__main__":
    main()
