#!/usr/bin/env python3
"""
Main orchestration pipeline for the NLP E-Wallet Sentiment & Topic Modeling project.
Ties together scraping, preprocessing, sentiment modeling, and topic modeling.
"""

import os
import json
import argparse
import pandas as pd

from src.scraper import scrape_reviews, DEFAULT_APPS
from src.preprocessing import clean_text
from src.sentiment_model import train_sentiment, predict_sentiment_batch, save_evaluation_plots
from src.topic_model import run_bertopic_pipeline

def load_config(config_path="config.json"):
    """Load configuration from JSON file."""
    if not os.path.exists(config_path):
        print(f"Warning: Configuration file {config_path} not found. Using defaults.")
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)

def run_pipeline(
    run_scrape=False,
    run_preprocess=True,
    run_train=False,
    run_predict=True,
    run_topics=True,
    subset_frac=1.0,
    config_path="config.json"
):
    # Load configuration
    config = load_config(config_path)
    
    # Configure variables with fallbacks
    data_path = config.get("data_path", "data/dataset_ewallet.csv")
    preprocessed_path = "data/preprocessed_ewallet.csv"
    output_dir = config.get("output_dir", "output")
    model_dir = os.path.join(output_dir, "indobert_finetuned")
    predictions_path = os.path.join(output_dir, "predictions.csv")
    
    text_col = config.get("text_col", "content")
    score_col = config.get("score_col", "score")
    model_name = config.get("model_name", "indobenchmark/indobert-base-p2")
    max_length = config.get("max_length", 128)
    test_size = config.get("test_size", 0.2)
    random_state = config.get("random_state", 42)
    batch_size = config.get("batch_size", 16)
    epochs = config.get("epochs", 3)
    learning_rate = config.get("learning_rate", 2e-5)
    
    print("=" * 60)
    print("STARTING E-WALLET NLP ANALYSIS PIPELINE")
    print("=" * 60)

    # 1. SCRAPING STAGE
    if run_scrape or not os.path.exists(data_path):
        print("\n--- STAGE 1: Scraping Google Play reviews ---")
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        all_data = []
        # Scrape DANA, GoPay, and ShopeePay for May 2025 by default
        for app_name, app_id in DEFAULT_APPS.items():
            print(f"Scraping {app_name} reviews...")
            reviews_list = scrape_reviews(
                package_name=app_id,
                start_date="2025-05-01",
                end_date="2025-06-01",
                max_pages=200 # faster default for scraper demo
            )
            all_data.extend(reviews_list)
            
        if all_data:
            df_scraped = pd.DataFrame(all_data).drop_duplicates(subset=["reviewId", "lang", "country"])
            df_scraped.sort_values("at", ascending=False, inplace=True)
            df_scraped.to_csv(data_path, index=False)
            print(f"✅ Scraping completed! Saved {len(df_scraped):,} reviews to {data_path}")
        else:
            print("❌ Scraping failed or returned no reviews.")
    else:
        print(f"\n--- STAGE 1: Scraping skipped. Using existing data at {data_path} ---")

    # 2. PREPROCESSING STAGE
    if run_preprocess or not os.path.exists(preprocessed_path):
        print("\n--- STAGE 2: Preprocessing and Text Normalization ---")
        if not os.path.exists(data_path):
            print(f"❌ Error: Cannot run preprocessing. Base dataset {data_path} is missing.")
            return
            
        df = pd.read_csv(data_path)
        print(f"Processing {len(df):,} reviews...")
        
        # Clean text
        print("Cleaning text, normalizing slang words, and stemming (Sastrawi)...")
        from tqdm import tqdm
        tqdm.pandas(desc="Cleaning text")
        df["clean_text"] = df[text_col].progress_apply(lambda x: clean_text(x, normalize_slang=True, stem=True))
        
        # Label mapping
        label_map = {1: 0, 2: 0, 3: 1, 4: 2, 5: 2}
        df["label_id"] = df[score_col].map(label_map)
        
        # Drop rows where clean_text ended up empty
        df = df[df["clean_text"].fillna("").str.strip() != ""]
        
        # Save output
        df.to_csv(preprocessed_path, index=False, encoding="utf-8")
        print(f"✅ Preprocessing completed! Saved to {preprocessed_path}")
    else:
        print(f"\n--- STAGE 2: Preprocessing skipped. Using existing preprocessed data at {preprocessed_path} ---")

    # 3. SENTIMENT MODEL STAGE (Fine-tuning IndoBERT)
    if run_train:
        print("\n--- STAGE 3A: Training/Fine-tuning IndoBERT Sentiment Classifier ---")
        df_prep = pd.read_csv(preprocessed_path)
        train_sentiment(
            df=df_prep,
            text_col="clean_text",
            label_col="label_id",
            model_name=model_name,
            output_dir=model_dir,
            test_size=test_size,
            random_state=random_state,
            batch_size=batch_size,
            epochs=epochs,
            learning_rate=learning_rate,
            subset_frac=subset_frac
        )
    else:
        print("\n--- STAGE 3A: IndoBERT model training skipped ---")

    # 4. SENTIMENT PREDICTION/EVALUATION STAGE
    if run_predict:
        print("\n--- STAGE 3B: Sentiment Classification Inference & Evaluation ---")
        if not os.path.exists(model_dir):
            print(f"⚠️ Warning: Fine-tuned model directory '{model_dir}' not found.")
            print("To make predictions, please run the pipeline with `--train` first.")
        else:
            df_prep = pd.read_csv(preprocessed_path)
            print(f"Predicting sentiment labels on preprocessed dataset ({len(df_prep):,} rows)...")
            
            labels, probs = predict_sentiment_batch(
                texts=df_prep["clean_text"],
                model_dir=model_dir,
                batch_size=128,
                max_length=max_length
            )
            
            df_prep["pred_label"] = labels
            df_prep["prob_neg"] = probs[:, 0]
            df_prep["prob_neu"] = probs[:, 1]
            df_prep["prob_pos"] = probs[:, 2]
            
            os.makedirs(output_dir, exist_ok=True)
            df_prep.to_csv(predictions_path, index=False, encoding="utf-8")
            print(f"✅ Prediction completed! Saved predictions to {predictions_path}")
            
            # Print evaluation report if ground truth label is present
            if "label_id" in df_prep.columns:
                id2label = {0: "negatif", 1: "netral", 2: "positif"}
                label2id = {v: k for k, v in id2label.items()}
                y_true = df_prep["label_id"].dropna().astype(int)
                y_pred = df_prep.loc[y_true.index, "pred_label"].map(label2id).astype(int)
                
                save_evaluation_plots(y_true, y_pred, id2label, output_dir=output_dir)
    else:
        print("\n--- STAGE 3B: Inference and evaluation skipped ---")

    # 5. TOPIC MODELING STAGE (BERTopic)
    if run_topics:
        print("\n--- STAGE 4: BERTopic Clustering ---")
        # Load dataset containing labels (either predictions or original labels)
        df_for_topics = None
        if os.path.exists(predictions_path):
            df_for_topics = pd.read_csv(predictions_path)
            # Map predictions label back to ID
            label2id = {"negatif": 0, "netral": 1, "positif": 2}
            df_for_topics["label_id"] = df_for_topics["pred_label"].map(label2id)
            print(f"Using predicted sentiment labels from {predictions_path} for topic modeling.")
        elif os.path.exists(preprocessed_path):
            df_for_topics = pd.read_csv(preprocessed_path)
            print(f"Using original score labels from {preprocessed_path} for topic modeling.")
            
        if df_for_topics is None:
            print("❌ Error: No dataset available for topic modeling. Run preprocessing first.")
            return

        apps = df_for_topics["package"].unique()
        sentiments = [0, 2] # Negatif and Positif
        
        topics_out_dir = os.path.join(output_dir, "topics")
        for app in apps:
            for sent in sentiments:
                try:
                    run_bertopic_pipeline(
                        df=df_for_topics,
                        package=app,
                        label_id=sent,
                        min_topic_size=15,
                        out_dir=topics_out_dir
                    )
                except Exception as e:
                    print(f"Error executing BERTopic for {app} sentiment {sent}: {e}")
                    
        print(f"✅ Topic modeling completed! Results saved to {topics_out_dir}/")

    print("\n" + "=" * 60)
    print("E-WALLET NLP PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="End-to-end e-wallet reviews pipeline")
    parser.add_argument("--scrape", action="store_true", help="Scrape reviews from play store")
    parser.add_argument("--preprocess", action="store_true", help="Run text preprocessing and normalization")
    parser.add_argument("--train", action="store_true", help="Train/fine-tune IndoBERT classifier")
    parser.add_argument("--predict", action="store_true", help="Inference with fine-tuned model")
    parser.add_argument("--topics", action="store_true", help="Run BERTopic topic modeling")
    parser.add_argument("--all", action="store_true", help="Run all stages of pipeline")
    parser.add_argument("--subset", type=float, default=1.0, help="Fraction of dataset to use for training (0.0 - 1.0)")
    parser.add_argument("--config", default="config.json", help="Configuration file path")
    
    args = parser.parse_args()
    
    # If no stage is explicitly selected, run all or defaults
    if args.all:
        run_scrape = True
        run_preprocess = True
        run_train = True
        run_predict = True
        run_topics = True
    else:
        # Run specific flags or standard pipeline stages
        run_scrape = args.scrape
        run_preprocess = args.preprocess
        run_train = args.train
        run_predict = args.predict
        run_topics = args.topics
        
        # If no flags are passed, run everything except training (since training is slow on CPU)
        if not (args.scrape or args.preprocess or args.train or args.predict or args.topics):
            print("No stages specified. Running preprocessing, predictions and topics using saved models...")
            run_preprocess = True
            run_predict = True
            run_topics = True
            
    run_pipeline(
        run_scrape=run_scrape,
        run_preprocess=run_preprocess,
        run_train=run_train,
        run_predict=run_predict,
        run_topics=run_topics,
        subset_frac=args.subset,
        config_path=args.config
    )
