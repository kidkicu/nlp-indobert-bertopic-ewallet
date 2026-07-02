#!/usr/bin/env python3
"""
IndoBERT sentiment analysis training, evaluation, and batch inference.
Provides a PyTorch/HuggingFace pipeline for fine-tuning indobenchmark/indobert-base-p2.
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    TrainingArguments, 
    Trainer, 
    DataCollatorWithPadding
)

# Disable Weights & Biases logging by default
os.environ["WANDB_DISABLED"] = "true"

class TextClsDataset(torch.utils.data.Dataset):
    """Custom Dataset for PyTorch sequence classification."""
    def __init__(self, encodings, labels=None):
        self.encodings = encodings
        self.labels = labels.values.astype(int) if labels is not None else None

    def __len__(self):
        if self.labels is not None:
            return len(self.labels)
        return len(next(iter(self.encodings.values())))

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(int(self.labels[idx]))
        return item

def compute_metrics(pred):
    """Metric computation for HuggingFace Trainer evaluation."""
    logits, labels = pred
    preds = logits.argmax(-1)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    return {"macro_f1": f1, "precision": p, "recall": r}

def train_sentiment(
    df,
    text_col="clean_text",
    label_col="label_id",
    model_name="indobenchmark/indobert-base-p2",
    output_dir="output/indobert_finetuned",
    test_size=0.2,
    random_state=42,
    batch_size=16,
    epochs=3,
    learning_rate=2e-5,
    subset_frac=1.0
):
    """Fine-tune IndoBERT on reviews data."""
    # Filter out missing values
    df_clean = df.dropna(subset=[text_col, label_col]).copy()
    df_clean[label_col] = df_clean[label_col].astype(int)
    
    if subset_frac < 1.0:
        df_clean = df_clean.sample(frac=subset_frac, random_state=random_state)
        print(f"Sampling dataset to {len(df_clean):,} reviews for faster training.")

    print(f"Splitting data ({len(df_clean):,} rows) with test_size={test_size}...")
    X_train, X_val, y_train, y_val = train_test_split(
        df_clean[text_col].astype(str),
        df_clean[label_col],
        test_size=test_size,
        random_state=random_state,
        stratify=df_clean[label_col]
    )

    print(f"Loading tokenizer: {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    print("Tokenizing datasets...")
    train_encodings = tokenizer(X_train.tolist(), truncation=True, padding=False, max_length=128)
    val_encodings = tokenizer(X_val.tolist(), truncation=True, padding=False, max_length=128)

    train_ds = TextClsDataset(train_encodings, y_train)
    val_ds = TextClsDataset(val_encodings, y_val)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    num_labels = int(df_clean[label_col].nunique())
    print(f"Loading model: {model_name} with {num_labels} labels...")
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
    
    # Configure label mappings
    id2label = {0: "negatif", 1: "netral", 2: "positif"}
    label2id = {v: k for k, v in id2label.items()}
    model.config.id2label = id2label
    model.config.label2id = label2id

    training_args = TrainingArguments(
        output_dir=os.path.join(output_dir, "checkpoint"),
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=50,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print("Starting training...")
    trainer.train()

    print(f"Saving fine-tuned model and tokenizer to {output_dir}...")
    os.makedirs(output_dir, exist_ok=True)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    # Run evaluation
    print("Evaluating on validation split...")
    preds = trainer.predict(val_ds)
    y_pred = preds.predictions.argmax(axis=1)
    
    # Calculate metrics
    report = classification_report(y_val, y_pred, output_dict=True, zero_division=0, target_names=["negatif", "netral", "positif"])
    with open(os.path.join(output_dir, "evaluation.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        
    print("Training and evaluation completed successfully.")
    return model, tokenizer

def predict_sentiment_batch(texts, model_dir="output/indobert_finetuned", batch_size=128, max_length=128):
    """
    Perform batch inference on a list of texts using the saved fine-tuned model.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running sentiment inference on {device} (batch_size={batch_size})...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    
    id2label = getattr(model.config, "id2label", {0: "negatif", 1: "netral", 2: "positif"})
    
    # Convert series to list
    if isinstance(texts, pd.Series):
        texts = texts.fillna("").astype(str).tolist()
    else:
        texts = [str(t) for t in texts]

    all_probs = []
    
    # Process in batches
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        enc = tokenizer(batch, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        
        with torch.no_grad():
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            
        all_probs.append(probs)
        
    probs = np.vstack(all_probs)
    preds = probs.argmax(axis=1)
    labels = [id2label[int(i)] for i in preds]
    
    return labels, probs

def save_evaluation_plots(y_true, y_pred, id2label, output_dir="output"):
    """Generate and save confusion matrix plot."""
    os.makedirs(output_dir, exist_ok=True)
    
    labels_sorted = sorted(id2label.keys())
    names = [id2label[i] for i in labels_sorted]
    
    cm = confusion_matrix(y_true, y_pred, labels=labels_sorted)
    cm_df = pd.DataFrame(cm, index=names, columns=names)
    
    # Add totals
    cm_df_totals = cm_df.copy()
    cm_df_totals.loc["Total"] = cm_df_totals.sum(axis=0)
    cm_df_totals["Total"] = cm_df_totals.sum(axis=1)
    
    # Plot confusion matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_df_totals, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title("Confusion Matrix (with Totals)")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=300)
    plt.close()
    
    # Text report
    report_str = classification_report(y_true, y_pred, target_names=names, digits=3)
    with open(os.path.join(output_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report_str)
        
    print(f"Saved evaluation metrics to {output_dir}/")

def main():
    parser = argparse.ArgumentParser(description="IndoBERT Sentiment Analysis pipeline")
    parser.add_argument("--action", choices=["train", "predict"], default="train", help="Action to run")
    parser.add_argument("--data", default="data/preprocessed_ewallet.csv", help="Dataset path")
    parser.add_argument("--model-dir", default="output/indobert_finetuned", help="Model save/load directory")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--learning-rate", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--subset", type=float, default=1.0, help="Fraction of data to use (1.0 for all)")
    parser.add_argument("--out-csv", default="output/predictions.csv", help="Output path for predictions")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.data):
        print(f"Error: Data file {args.data} not found.")
        return
        
    df = pd.read_csv(args.data)
    
    if args.action == "train":
        if "label_id" not in df.columns:
            print("Error: label_id column not found. Run preprocessing.py first.")
            return
            
        train_sentiment(
            df=df,
            text_col="clean_text",
            label_col="label_id",
            output_dir=args.model_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            subset_frac=args.subset
        )
    elif args.action == "predict":
        if not os.path.exists(args.model_dir):
            print(f"Error: Model directory {args.model_dir} does not exist. Train a model first.")
            return
            
        text_col = "clean_text" if "clean_text" in df.columns else "content"
        labels, probs = predict_sentiment_batch(df[text_col], model_dir=args.model_dir, batch_size=128)
        
        df["pred_label"] = labels
        df["prob_neg"] = probs[:, 0]
        df["prob_neu"] = probs[:, 1]
        df["prob_pos"] = probs[:, 2]
        
        os.makedirs(os.path.dirname(args.out_csv) if os.path.dirname(args.out_csv) else ".", exist_ok=True)
        df.to_csv(args.out_csv, index=False)
        print(f"✅ Saved predictions to {args.out_csv}")
        
        # If true label is present, output metrics
        if "label_id" in df.columns:
            id2label = {0: "negatif", 1: "netral", 2: "positif"}
            label2id = {v: k for k, v in id2label.items()}
            y_true = df["label_id"].dropna().astype(int)
            y_pred = df.loc[y_true.index, "pred_label"].map(label2id).astype(int)
            
            save_evaluation_plots(y_true, y_pred, id2label, output_dir=os.path.dirname(args.out_csv))

if __name__ == "__main__":
    main()
