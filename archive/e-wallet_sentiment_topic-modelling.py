# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "ipython==8.39.0",
#     "marimo>=0.23.5",
#     "numpy==2.2.6",
#     "pandas==2.3.3",
#     "sastrawi==1.0.1",
#     "scikit-learn==1.7.2",
#     "torch==2.11.0",
#     "tqdm==4.67.3",
#     "transformers==5.8.0",
#     "wordcloud",
# ]
# ///

import marimo

__generated_with = "0.23.5"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import subprocess

    return (subprocess,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # NLP: Sentiment Analysis with IndoBERT and Topic Modelling with BERTopic
    Pipeline: IndoBERT Sentiment Analysis + BERTopic Topic Modeling
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Outline
    1. Setup & Config
    2. Load Data
    3. Quick EDA (distributions & nulls)
    4. Preprocessing (Alay normalization, cleaning, stemming)
    5. Sentiment: Train/Val split
    6. Sentiment: Tokenization & Datasets
    7. Sentiment: Training (Trainer)
    8. Sentiment: Evaluation (report + confusion matrix)
    9. Topic Modeling with BERTopic (optionally subset by sentiment)
    10. Save Artifacts
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1) Setup & Config
    """)
    return


@app.cell
def _():
    # @title
    # If needed (Colab):
    # '%pip install transformers datasets accelerate scikit-learn bertopic sentence-transformers pyarrow sastrawi' command supported automatically in marimo

    from pathlib import Path
    import pandas as pd
    import numpy as np
    import json, os


    return Path, json, np, os, pd


@app.cell
def _(Path, json):
    with open("config.json") as f:
        config = json.load(f)

    # Unpack all configuration parameters
    DATA_PATH = Path(config["data_path"])
    OUT_DIR = Path(config["output_dir"])
    OUT_DIR.mkdir(exist_ok=True)

    TEXT_COL = config.get("text_col", "content")
    SCORE_COL = config.get("score_col", "score")
    MODEL_NAME = config.get("model_name", "indobenchmark/indobert-base-p2")
    MAX_LENGTH = config.get("max_length", 128)
    TEST_SIZE = config.get("test_size", 0.2)
    RANDOM_STATE = config.get("random_state", 42)
    BATCH_SIZE = config.get("batch_size", 16)
    EPOCHS = config.get("epochs", 3)
    LEARNING_RATE = config.get("learning_rate", 2e-5)

    # Label mapping (if using score)
    LABEL_FROM_SCORE = True
    LABEL_MAP = {1:0, 2:0, 3:1, 4:2, 5:2}
    return (
        BATCH_SIZE,
        DATA_PATH,
        EPOCHS,
        LEARNING_RATE,
        MAX_LENGTH,
        MODEL_NAME,
        OUT_DIR,
        RANDOM_STATE,
        TEST_SIZE,
        TEXT_COL,
    )


@app.cell
def _():
    # !pip install --no-cache-dir "bertopic==0.16.2" "sentence-transformers==2.6.1" umap-learn hdbscan -q
    return


app._unparsable_cell(
    r"""
    pip install --upgrade transformers
    """,
    name="_"
)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2) Load Data
    """)
    return


@app.cell
def _(DATA_PATH, Path, pd):
    def load_data(path: str) -> pd.DataFrame:
        p = Path(path)
        if p.suffix == ".parquet":
            try:
                return pd.read_parquet(p)
            except Exception as e:
                raise RuntimeError("Install pyarrow or fastparquet to read parquet. Original: %s" % e)
        return pd.read_csv(p)

    df = load_data(DATA_PATH)
    print(df.shape)
    df.tail(5)
    return (df,)


@app.cell
def _():
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3) Quick EDA
    """)
    return


@app.cell
def _(df, pd):
    from IPython.display import display

    # Basic info
    display(pd.DataFrame({"column": df.columns, "nulls": df.isna().sum(), "dtype": df.dtypes.astype(str)}))

    # Distributions (package & score if present)
    if "package" in df.columns:
        display(df["package"].value_counts().head(20))

    if "score" in df.columns:
        display(df["score"].value_counts().sort_index())
    return (display,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4) Preprocessing (cleaning & label mapping)
    """)
    return


@app.cell
def _(pd):
    import re
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    from tqdm import tqdm
    kamus_alay_url = 'https://raw.githubusercontent.com/nasalsabila/kamus-alay/refs/heads/master/colloquial-indonesian-lexicon.csv'
    kamus_alay = pd.read_csv(kamus_alay_url)
    alay_dict = dict(zip(kamus_alay['slang'], kamus_alay['formal']))
    return StemmerFactory, alay_dict, re


@app.cell
def _(StemmerFactory):
    factory = StemmerFactory()
    stemmer = factory.create_stemmer()
    return (stemmer,)


@app.cell
def _(alay_dict, re, stemmer):
    import unicodedata
    _url = re.compile('https?://\\S+|www\\.\\S+', re.IGNORECASE)
    _mention = re.compile('@\\w+')
    _hashtag = re.compile('#\\w+')
    _nonws = re.compile('[^\\w\\s]', flags=re.UNICODE)
    _multi = re.compile('\\s+')
    _repeat = re.compile('(.)\\1{2,}')  # non-alnum except whitespace

    def basic_clean(s: str) -> str:  # huruf berulang: baguuuus -> bagu
        if not isinstance(s, str) or not s.strip():
            return ''
        s = unicodedata.normalize('NFKC', s).lower()
        s = _url.sub(' ', s)
        s = _mention.sub(' ', s)
        s = _hashtag.sub(' ', s)  # normalize unicode & lowercase
        s = _repeat.sub('\\1\\1', s)
        s = _nonws.sub(' ', s)
        s = _multi.sub(' ', s).strip()  # remove urls, mentions, hashtags (tanda '#' dan '@' hilang sekalian)
        tokens = s.split()
        if 'alay_dict' in globals() and isinstance(alay_dict, dict):
            tokens = [alay_dict.get(w, w) for w in tokens]
        if 'stemmer' in globals() and stemmer is not None:
            tokens = [stemmer.stem(w) for w in tokens]  # collapse repeated chars (>=3) -> 2 (baguuuus -> baguus)
        text = ' '.join(tokens)
        return text  # remove punctuation/symbols, keep letters, numbers, underscore, whitespace  # collapse whitespace  # tokenisasi sederhana  # normalisasi alay -> kata baku (pakai dict)  # stemming (Sastrawi)

    return (basic_clean,)


@app.cell
def _(TEXT_COL, basic_clean, df):
    df['clean_text'] = df[TEXT_COL].map(basic_clean)
    LABEL_FROM_SCORE_1 = True
    SCORE_COL_1 = 'score'
    # contoh: 1–2 -> 0(neg), 3 -> 1(neu), 4–5 -> 2(pos)
    LABEL_MAP_1 = {1: 0, 2: 0, 3: 1, 4: 2, 5: 2}
    if LABEL_FROM_SCORE_1 and SCORE_COL_1 in df.columns:
        df['label_id'] = df[SCORE_COL_1].map(LABEL_MAP_1).astype('Int64')
        LABEL_COL_1 = 'label_id'
    else:
        pass  # Jika sudah punya kolom label sendiri, set LABEL_COL ke sana
    return (LABEL_COL_1,)


@app.cell
def _(OUT_DIR, df):
    # pilih folder tujuan di Drive
    SAVE_PATH = OUT_DIR / "preprocessed_e-wallet.csv"

    # simpan CSV
    df.to_csv(SAVE_PATH, index=False, encoding="utf-8")

    print(f"Saved to {SAVE_PATH}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5) Sentiment: Train/Val split
    """)
    return


@app.cell
def _():
    return


@app.cell
def _(LABEL_COL_1, RANDOM_STATE, TEST_SIZE, TEXT_COL, df, display, pd):
    from sklearn.model_selection import train_test_split
    assert LABEL_COL_1 is not None, 'Please set LABEL_COL (or enable LABEL_FROM_SCORE with SCORE_COL present).'
    (X_train, X_test, y_train, y_test) = train_test_split(df['clean_text'], df[LABEL_COL_1], test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df[LABEL_COL_1])
    train_df = pd.DataFrame({TEXT_COL: X_train, LABEL_COL_1: y_train})
    test_df = pd.DataFrame({TEXT_COL: X_test, LABEL_COL_1: y_test})
    n_total = len(df)
    n_train = len(train_df)
    n_test = len(test_df)
    pct_train = n_train / n_total * 100
    pct_test = n_test / n_total * 100
    summary = pd.DataFrame({'Split': ['Train', 'Test', 'Total'], 'Count': [n_train, n_test, n_total], 'Percent': [f'{pct_train:.1f}%', f'{pct_test:.1f}%', '100%']})
    display(summary)
    print(f'✅ Train set: {n_train:,} rows  ({pct_train:.1f}%)')
    # make DataFrames
    # summary counts
    print(f'✅ Test  set: {n_test:,} rows  ({pct_test:.1f}%)')
    return X_test, X_train, train_test_split, y_test, y_train


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6) Sentiment: Tokenization & Datasets
    """)
    return


@app.cell
def _():
    return


@app.cell
def _(MAX_LENGTH, MODEL_NAME, X_test, X_train, y_test, y_train):
    from transformers import AutoTokenizer, DataCollatorWithPadding
    import torch

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_texts(texts):
        return tokenizer(texts.tolist(), truncation=True, padding=False, max_length=MAX_LENGTH)

    train_enc = tokenize_texts(X_train)
    test_enc  = tokenize_texts(X_test)

    class TextClsDataset(torch.utils.data.Dataset):
        def __init__(self, encodings, labels):
            self.encodings = encodings
            self.labels = labels.values.astype(int)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            item = {k: torch.tensor(v[idx]) for k,v in self.encodings.items()}
            item["labels"] = torch.tensor(int(self.labels[idx]))
            return item

    train_ds = TextClsDataset(train_enc, y_train)
    test_ds  = TextClsDataset(test_enc, y_test)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    len(train_ds), len(test_ds)
    return AutoTokenizer, data_collator, test_ds, tokenizer, torch, train_ds


@app.cell
def _(os):
    os.environ['WANDB_DISABLED'] = 'true'
    return


@app.cell
def _(subprocess):
    #! pip uninstall -y wandb
    subprocess.call(['pip', 'uninstall', '-y', 'wandb'])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7) Sentiment: Training (Trainer)
    """)
    return


@app.cell
def _(
    BATCH_SIZE,
    EPOCHS,
    LABEL_COL_1,
    LEARNING_RATE,
    MODEL_NAME,
    OUT_DIR,
    data_collator,
    df,
    test_ds,
    tokenizer,
    train_ds,
):
    # 7) Sentiment: Training (Trainer)

    from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer
    from sklearn.metrics import precision_recall_fscore_support


    # Get number of unique labels from your label column
    num_labels = df[LABEL_COL_1].nunique()
    print(f"Number of labels: {num_labels}")

    # Load model
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels
    )

    # Metrics function
    def compute_metrics(pred):
        logits, labels = pred
        preds = logits.argmax(-1)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, average="macro", zero_division=0
        )
        return {"macro_f1": f1, "precision": precision, "recall": recall}

    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(OUT_DIR / "sentiment"),   # fixed: OUT_DIR, not dir_OUT_DIR
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        evaluation_strategy="epoch",             # evaluate at end of each epoch
        save_strategy="epoch",                   # save checkpoint each epoch
        logging_dir=str(OUT_DIR / "logs"),
        logging_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,      # fixed: train_ds, not trains_ds
        eval_dataset=test_ds,        # fixed: test_ds
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # Train
    trainer.train()

    # Save final model
    model.save_pretrained(OUT_DIR / "sentiment_final")
    tokenizer.save_pretrained(OUT_DIR / "sentiment_final")
    print(f"Model saved to {OUT_DIR / 'sentiment_final'}")
    return AutoModelForSequenceClassification, model, trainer


@app.cell
def _():
    # from pathlib import Path
    # import json

    # SAVE_DIR = Path("/content/drive/MyDrive/skripsi_sentimen/indobert_finetuned")
    # SAVE_DIR.mkdir(parents=True, exist_ok=True)

    # # 1) save model weights + config (includes id2label/label2id if set)
    # trainer.save_model(str(SAVE_DIR))     # same as model.save_pretrained + config save

    # # 2) save tokenizer
    # tokenizer.save_pretrained(str(SAVE_DIR))

    # # 3) save label maps explicitly to be safe
    # id2label = {0: "negatif", 1: "netral", 2: "positif"}
    # label2id = {v:k for k, v in id2label.items()}
    # # persist to config as well
    # trainer.model.config.id2label = id2label
    # trainer.model.config.label2id = label2id
    # trainer.model.config.save_pretrained(str(SAVE_DIR))

    # # 4) (optional) save metrics from your last eval
    # from sklearn.metrics import classification_report
    # preds = trainer.predict(test_ds)
    # y_pred = preds.predictions.argmax(axis=1)
    # metrics = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    # (SAVE_DIR / "evaluation.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))

    # print("Saved to", SAVE_DIR)
    return


@app.cell
def _(AutoTokenizer, torch):
    from transformers import AutoModelForSequenceClassification
    LOAD_DIR = '/content/drive/MyDrive/skripsi_sentimen/indobert_finetuned'
    tok = AutoTokenizer.from_pretrained(LOAD_DIR)
    mdl = AutoModelForSequenceClassification.from_pretrained(LOAD_DIR)  # or a Google Drive path
    mdl.eval().to('cuda' if torch.cuda.is_available() else 'cpu')

    def predict_texts(texts):
        enc = tok(texts, truncation=True, padding=True, max_length=128, return_tensors='pt')
        enc = {k: v.to(mdl.device) for (k, v) in enc.items()}
        with torch.no_grad():
            logits = mdl(**enc).logits
        probs = logits.softmax(-1).cpu().numpy()
        preds = probs.argmax(axis=1)
        id2label = mdl.config.id2label if hasattr(mdl.config, 'id2label') else {0: 'negatif', 1: 'netral', 2: 'positif'}
        labels = [id2label[int(i)] for i in preds]
        return (labels, probs)
    (labels, probs) = predict_texts(['Aplikasinya sering error saat top up.', 'Promo dan cashbacknya mantap!'])
    list(zip(labels, probs.round(3)))
    return (AutoModelForSequenceClassification,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8) Sentiment: Evaluation (report + confusion matrix)
    """)
    return


@app.cell
def _(test_ds, trainer, y_test):
    from sklearn.metrics import classification_report, confusion_matrix
    preds = trainer.predict(test_ds)
    y_pred = preds.predictions.argmax(axis=1)
    print(classification_report(y_test, y_pred, digits=3))  # after training
    cm = confusion_matrix(y_test, y_pred)
    import matplotlib.pyplot as plt
    (fig, ax) = plt.subplots(figsize=(4, 4))
    ax.imshow(cm)
    # cm
    ax.set_title('Confusion Matrix')
    # Optional: visualize confusion matrix
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    plt.show()
    return classification_report, confusion_matrix, plt


@app.cell
def _(AutoModelForSequenceClassification, AutoTokenizer, torch):
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    LOAD_DIR_1 = '/content/drive/MyDrive/skripsi_sentimen/indobert_finetuned'
    tok_1 = AutoTokenizer.from_pretrained(LOAD_DIR_1)
    mdl_1 = AutoModelForSequenceClassification.from_pretrained(LOAD_DIR_1).to(DEVICE).eval()
    id2label = getattr(mdl_1.config, 'id2label', {0: 'negatif', 1: 'netral', 2: 'positif'})  # << change if different
    label2id = {v: k for (k, v) in id2label.items()}
    # get label maps (fallback if not saved)
    (id2label, label2id)
    return DEVICE, id2label, mdl_1, tok_1


@app.cell
def _(
    LABEL_COL_1,
    RANDOM_STATE,
    TEST_SIZE,
    TEXT_COL,
    df,
    pd,
    train_test_split,
):
    assert LABEL_COL_1 is not None, 'Set LABEL_COL to your label column name'
    (X_train_1, X_test_1, y_train_1, y_test_1) = train_test_split(df['clean_text'], df[LABEL_COL_1], test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df[LABEL_COL_1])
    test_df_1 = pd.DataFrame({TEXT_COL: X_test_1, LABEL_COL_1: y_test_1})
    (len(test_df_1), test_df_1.head(2))
    return test_df_1, y_test_1


@app.cell
def _(DEVICE, TEXT_COL, mdl_1, np, test_df_1, tok_1, torch):
    def predict_texts_batch(texts, batch_size=16, max_length=128):
        all_probs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size].tolist() if hasattr(texts, 'tolist') else texts[i:i + batch_size]
            enc = tok_1(batch, truncation=True, padding=True, max_length=max_length, return_tensors='pt')
            enc = {k: v.to(DEVICE) for (k, v) in enc.items()}
            with torch.no_grad():
                logits = mdl_1(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
        return np.vstack(all_probs)
    probs_1 = predict_texts_batch(test_df_1[TEXT_COL])
    y_pred_1 = probs_1.argmax(axis=1)
    return (y_pred_1,)


@app.cell
def _(
    LABEL_COL_1,
    classification_report,
    confusion_matrix,
    id2label,
    pd,
    plt,
    test_df_1,
    y_pred_1,
):
    import seaborn as sns
    print(classification_report(test_df_1[LABEL_COL_1].values, y_pred_1, digits=3, zero_division=0, target_names=[id2label[i] for i in sorted(id2label)]))
    labels_sorted = sorted(id2label)
    cm_1 = confusion_matrix(test_df_1[LABEL_COL_1].values, y_pred_1, labels=labels_sorted)
    names = [id2label[i] for i in labels_sorted]
    # report
    cm_df = pd.DataFrame(cm_1, index=names, columns=names)
    cm_df.loc['Total'] = cm_df.sum(axis=0)
    cm_df['Total'] = cm_df.sum(axis=1)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_df, annot=True, fmt='d', cmap='Blues', cbar=False)
    # 3x3 cm
    plt.title('Confusion Matrix (with totals)')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    # convert to DataFrame + add totals -> 4x4
    plt.show()
    return labels_sorted, names, sns


@app.cell
def _(
    LABEL_COL_1,
    classification_report,
    confusion_matrix,
    df,
    id2label,
    labels_sorted,
    names,
    pd,
    plt,
    sns,
    test_df_1,
    y_pred_1,
):
    eval_df = test_df_1.copy()
    eval_df['y_pred'] = y_pred_1
    eval_df['package'] = df.loc[test_df_1.index, 'package']  # align by index
    for (pkg, sub) in eval_df.groupby('package'):
        if len(sub) < 30:
            continue  # skip tiny groups
        print(f'\n📦 Package: {pkg} (n={len(sub)})')
        print(classification_report(sub[LABEL_COL_1].values, sub['y_pred'].values, digits=3, zero_division=0, target_names=[id2label[i] for i in sorted(id2label)]))
        cm_p = confusion_matrix(sub[LABEL_COL_1].values, sub['y_pred'].values, labels=labels_sorted)
        cm_p_df = pd.DataFrame(cm_p, index=names, columns=names)
        cm_p_df.loc['Total'] = cm_p_df.sum(axis=0)
        cm_p_df['Total'] = cm_p_df.sum(axis=1)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm_p_df, annot=True, fmt='d', cmap='Purples', cbar=False)
        plt.title(f'Confusion Matrix — {pkg}')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.show()
    return (eval_df,)


@app.cell
def _(
    LABEL_COL_1,
    classification_report,
    confusion_matrix,
    drive,
    eval_df,
    id2label,
    json,
    labels_sorted,
    names,
    os,
    pd,
    test_df_1,
    y_pred_1,
):
    drive.mount('/content/drive', force_remount=True)
    OUT = '/content/drive/MyDrive/skripsi_sentimen/metrics'
    os.makedirs(OUT, exist_ok=True)
    report = classification_report(test_df_1[LABEL_COL_1].values, y_pred_1, output_dict=True, zero_division=0, target_names=[id2label[i] for i in sorted(id2label)])
    with open(f'{OUT}/evaluation_global.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    for (pkg_1, sub_1) in eval_df.groupby('package'):
    # global report JSON
        cm_p_1 = confusion_matrix(sub_1[LABEL_COL_1].values, sub_1['y_pred'].values, labels=labels_sorted)
        pd.DataFrame(cm_p_1, index=names, columns=names).to_csv(f'{OUT}/cm_{pkg_1}.csv')
    # per-package counts (confusion matrices saved as CSV)
    print('✅ saved metrics to Drive.')
    return


@app.cell
def _(confusion_matrix, pd, plt, sns, test_ds, trainer, y_test_1):
    preds_1 = trainer.predict(test_ds)
    y_pred_2 = preds_1.predictions.argmax(axis=1)
    cm_2 = confusion_matrix(y_test_1, y_pred_2, labels=[0, 1, 2])
    cm_df_1 = pd.DataFrame(cm_2, index=['Neg (0)', 'Neu (1)', 'Pos (2)'], columns=['Neg (0)', 'Neu (1)', 'Pos (2)'])
    cm_df_1.loc['Total'] = cm_df_1.sum(axis=0)
    # compute predictions
    cm_df_1['Total'] = cm_df_1.sum(axis=1)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_df_1, annot=True, fmt='d', cmap='Blues', cbar=False)
    # base confusion matrix
    plt.title('Confusion Matrix with Totals')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    # add totals row & column
    plt.show()
    return (y_pred_2,)


@app.cell
def _(
    classification_report,
    confusion_matrix,
    df,
    pd,
    plt,
    sns,
    y_pred_2,
    y_test_1,
):
    eval_df_1 = pd.DataFrame({'y_true': y_test_1, 'y_pred': y_pred_2, 'package': df.loc[y_test_1.index, 'package']})
    for (pkg_2, sub_2) in eval_df_1.groupby('package'):
    # join predictions back with package info
        print(f'\n📦 Package: {pkg_2}')
        print(classification_report(sub_2['y_true'], sub_2['y_pred'], digits=3))
        cm_pkg = confusion_matrix(sub_2['y_true'], sub_2['y_pred'], labels=[0, 1, 2])
        cm_pkg_df = pd.DataFrame(cm_pkg, index=['Neg (0)', 'Neu (1)', 'Pos (2)'], columns=['Neg (0)', 'Neu (1)', 'Pos (2)'])
        cm_pkg_df.loc['Total'] = cm_pkg_df.sum(axis=0)
        cm_pkg_df['Total'] = cm_pkg_df.sum(axis=1)
    # loop per package
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm_pkg_df, annot=True, fmt='d', cmap='Blues', cbar=False)
        plt.title(f'Confusion Matrix ({pkg_2})')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9) Topic Modeling with BERTopic
    """)
    return


@app.cell
def _():
    # '%pip install bertopic sentence-transformers # if needed' command supported automatically in marimo
    return


@app.cell
def _(OUT_DIR):
    from bertopic import BERTopic
    LOAD_DIR_2 = OUT_DIR / 'topic' / 'bertopic_model'
    topic_model_loaded = BERTopic.load(LOAD_DIR_2)  # adjust if needed
    # reload model
    # check if works
    print(topic_model_loaded.get_topic_info().head())
    return (BERTopic,)


@app.cell
def _(np):
    from sklearn.feature_extraction.text import CountVectorizer

    def make_vectorizer(n_docs, extra_stopwords, ngram=(1, 2)):
        """
        Create a CountVectorizer with min_df/max_df chosen to avoid:
          ValueError: max_df corresponds to < documents than min_df
        """
        if n_docs < 500:
            min_df = 1  # base heuristics
        elif n_docs < 2000:
            min_df = 2
        else:
            min_df = 5
        max_df = 0.95 if n_docs >= 200 else 0.98
        max_allowed_min_df = max(1, int(np.floor(max_df * n_docs)))
        if isinstance(min_df, int) and min_df > max_allowed_min_df:
            min_df = max_allowed_min_df  # keep very common terms out, but not too aggressive on small sets
        return CountVectorizer(stop_words=extra_stopwords, ngram_range=ngram, min_df=min_df, max_df=max_df)  # ensures max_df * n_docs >= min_df

    return (CountVectorizer,)


@app.cell
def _():
    # docs = df_neg["clean_text"].astype(str)
    # docs = docs[docs.str.len() > 0]            # drop empty
    # docs = docs[~docs.duplicated()]            # optional: drop duplicates
    # docs = docs.tolist()

    # vec = make_vectorizer(n_docs=len(docs), extra_stopwords=extra_stopwords, ngram=(1,2))

    # from bertopic import BERTopic
    # from sentence_transformers import SentenceTransformer
    # embedder = SentenceTransformer("paraphrase-multilingual-mpnet-base-v2")

    # topic_model = BERTopic(
    #     embedding_model=embedder,
    #     vectorizer_model=vec,
    #     language="indonesian",
    #     nr_topics="auto",
    #     min_topic_size=50,
    #     top_n_words=10,
    #     calculate_probabilities=False,
    #     verbose=True
    # )

    # topics, probs = topic_model.fit_transform(docs)
    # info = topic_model.get_topic_info()
    # display(info.head(10))
    return


@app.cell
def _(topic_model):
    topic_model.visualize_barchart()
    return


@app.cell
def _(df, display):
    # ringkasan jumlah dokumen per label di tiap package
    sent_by_pkg = (
        df.groupby(["package","label_id"])
          .size().unstack(fill_value=0)
          .rename(columns={0:"neg",1:"neu",2:"pos"})
          .sort_values(["neg","neu","pos"], ascending=False)
    )
    display(sent_by_pkg)
    return


@app.cell
def _(BERTopic, CountVectorizer, SentenceTransformer, np):
    # from bertopic import BERTopic
    # from sentence_transformers import SentenceTransformer
    # from sklearn.feature_extraction.text import CountVectorizer
    # import numpy as np, pandas as pd
    # from pathlib import Path
    LABEL_NAMES = {0: 'neg', 1: 'neu', 2: 'pos'}
    # label name helper
    EXTRA_STOPWORDS = ['ok', 'oke', 'okay', 'jos', 'mantap', 'mantapp', 'mantappp', 'aplikasi', 'bagus', 'baguss', 'bagusss', 'sangat', 'banget', 'sekali', 'aplikasinyaverry', 'very', 'good', 'nice', 'okeh', 'okehh', 'mantep', 'mantabb', 'gopay', 'gojek', 'shopee', 'shopeepay', 'dana']
    EMBEDDER = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')
    # stopwords tambahan (silakan tambah brand supaya tidak mendominasi)

    def make_vectorizer_1(n_docs, extra_stopwords=EXTRA_STOPWORDS, ngram=(1, 2)):
        """Vectorizer adaptif agar aman untuk subset kecil."""
        if n_docs < 500:
            min_df = 1  # brand tokens
        elif n_docs < 2000:
            min_df = 2
        else:
            min_df = 5
        max_df = 0.95 if n_docs >= 200 else 0.98
        max_allowed_min_df = max(1, int(np.floor(max_df * n_docs)))
        if min_df > max_allowed_min_df:
            min_df = max_allowed_min_df
        return CountVectorizer(stop_words=extra_stopwords, ngram_range=ngram, min_df=min_df, max_df=max_df)

    def run_bertopic_subset(df, package: str, label_id: int, min_topic_size=50, ngram=(1, 2), min_tokens=3, drop_dupes=True, out_dir='outputs/topic_subsets'):
        """Jalankan BERTopic untuk subset (package, label_id)."""
        sub = df[(df['package'] == package) & (df['label_id'] == label_id)].copy()
        sub['clean_text'] = sub['clean_text'].astype(str)
        sub = sub[sub['clean_text'].str.len() > 0]  # jaga-jaga
        if min_tokens:
            sub = sub[sub['clean_text'].str.split().str.len() >= min_tokens]
        if drop_dupes:
            sub = sub.drop_duplicates(subset=['clean_text'])
        n_docs = len(sub)
        print(f'[{package} | {LABEL_NAMES.get(label_id, label_id)}] docs = {n_docs}')
        if n_docs < max(20, 2 * min_topic_size):
            print('⚠️ dokumen terlalu sedikit untuk topik stabil, menurunkan min_topic_size…')
            min_topic_size = max(10, n_docs // 10)
        vec = make_vectorizer_1(n_docs, ngram=ngram)
        topic_model = BERTopic(embedding_model=EMBEDDER, vectorizer_model=vec, language='indonesian', nr_topics='auto', min_topic_size=min_topic_size, top_n_words=10, calculate_probabilities=False, verbose=True)
        docs = sub['clean_text'].tolist()
        (topics, _) = topic_model.fit_transform(docs)
    #     # simpan ringkasan
    #     outp = Path(out_dir); outp.mkdir(parents=True, exist_ok=True)
    #     stem = package.replace(".", "_")
    #     info.to_csv(outp / f"{stem}_{LABEL_NAMES.get(label_id, label_id)}_topic_info.csv", index=False)
    #     topic_model.save(outp / f"{stem}_{LABEL_NAMES.get(label_id, label_id)}_model")
    #     return topic_model, sub, info
        info = topic_model.get_topic_info()

    return (run_bertopic_subset,)


@app.cell
def _(df, display, run_bertopic_subset):
    pkg_3 = 'id.dana'  # contoh; cek df["package"].unique() untuk nama persisnya
    (tm_neg, df_gopay_neg, info_neg) = run_bertopic_subset(df, pkg_3, 0, min_topic_size=5)
    # NEGATIF (0)
    display(info_neg.head(10))
    (tm_pos, df_gopay_pos, info_pos) = run_bertopic_subset(df, pkg_3, 2, min_topic_size=5)
    # POSITIF (2)
    display(info_pos.head(10))
    return tm_neg, tm_pos


@app.cell
def _(df, display, run_bertopic_subset):
    def topics_for(package, label_id):
        tm, sub, info = run_bertopic_subset(df, package, label_id, min_topic_size=10)
        display(info.head(10))
        display(tm.visualize_barchart(top_n_topics=5))
        return tm, sub, info

    # contoh:
    topics_for("com.shopee.id", 0)  # ShopeePay negatif
    # topics_for("id.dana", 2)        # DANA positif
    return


@app.cell
def _(display, tm_neg):
    display(tm_neg.visualize_barchart(top_n_topics=5))  # plotly interaktif
    return


@app.cell
def _(display, tm_pos):
    display(tm_pos.visualize_barchart(top_n_topics=5))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10) Save Artifacts
    """)
    return


@app.cell
def _():
    # import json
    # from pathlib import Path

    # (OUT_DIR / "topic").mkdir(parents=True, exist_ok=True)

    # # Example: save topic info
    # if 'info' in globals():
    #     info.to_csv(OUT_DIR / "topic" / "topic_info.csv", index=False)
    #     topic_model.save(OUT_DIR / "topic" / "bertopic_model")
    #     print("Saved BERTopic outputs.")

    # # Example: save metrics after evaluation
    # metrics = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    # (OUT_DIR / "sentiment").mkdir(parents=True, exist_ok=True)
    # (OUT_DIR / "sentiment" / "evaluation.json").write_text(json.dumps(metrics, indent=2))
    # print("Saved sentiment evaluation JSON.")
    return


@app.cell
def _():
    DATA_PATH_1 = '/content/drive/MyDrive/skripsi_sentimen/preprocessed_e-wallet.parquet'  # or .csv
    OUT_PATH = '/content/drive/MyDrive/skripsi_sentimen/predictions_preprocessed.csv'
    MODEL_PATH = '/content/drive/MyDrive/skripsi_sentimen/indobert_finetuned'
    return DATA_PATH_1, MODEL_PATH, OUT_PATH


@app.cell
def _(DATA_PATH_1, pd):
    if DATA_PATH_1.endswith('.parquet'):
        df_1 = pd.read_parquet(DATA_PATH_1)
    else:
        df_1 = pd.read_csv(DATA_PATH_1)
    TEXT_COL_1 = 'clean_text'
    LABEL_COL_2 = 'label_id' if 'label_id' in df_1.columns else None
    assert TEXT_COL_1 in df_1.columns, f"'{TEXT_COL_1}' not found in {df_1.columns.tolist()}"
    print(df_1[[TEXT_COL_1, LABEL_COL_2] if LABEL_COL_2 else [TEXT_COL_1]].head(3))
    print('Rows:', len(df_1))
    df_1.tail(50)
    return LABEL_COL_2, TEXT_COL_1, df_1


@app.cell
def _(AutoModelForSequenceClassification, AutoTokenizer, MODEL_PATH, torch):
    DEVICE_1 = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer_1 = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(DEVICE_1).eval()
    id2label_1 = getattr(model.config, 'id2label', {0: 'negatif', 1: 'netral', 2: 'positif'})
    label2id_1 = {v: k for (k, v) in id2label_1.items()}
    id2label_1
    return DEVICE_1, id2label_1, label2id_1, model, tokenizer_1


@app.cell
def _(TEXT_COL_1, df_1, pd):
    def to_string(x):
        if x is None or (isinstance(x, float) and pd.isna(x)):
            return ''
        if isinstance(x, (list, tuple)):
            return ' '.join(map(str, x))
        return str(x)
    texts_series = df_1[TEXT_COL_1].apply(to_string)
    texts_series = texts_series.fillna('').astype(str)  # Series of clean strings
    return texts_series, to_string


@app.cell
def _(DEVICE_1, id2label_1, model, pd, to_string, tokenizer_1, torch):
    def predict_texts_1(texts, batch_size=128, max_length=128):
        if isinstance(texts, pd.Series):  # accept Series/list; sanitize to list[str]
            texts = texts.apply(to_string).fillna('').astype(str).tolist()
        else:
            texts = [to_string(t) for t in texts]
        probs_all = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = tokenizer_1(batch, truncation=True, padding=True, max_length=max_length, return_tensors='pt')
            with torch.no_grad():
                logits = model(**{k: v.to(DEVICE_1) for (k, v) in enc.items()}).logits
            probs_all.append(torch.softmax(logits, dim=-1).cpu().numpy())
        import numpy as np
        probs = np.vstack(probs_all)
        preds = probs.argmax(axis=1)
        labels = [id2label_1[int(i)] for i in preds]
        return (labels, probs)

    return (predict_texts_1,)


@app.cell
def _(df_1, predict_texts_1, texts_series):
    (pred_labels, pred_probs) = predict_texts_1(texts_series)
    df_1.loc[texts_series.index, 'pred_label'] = pred_labels
    df_1.loc[texts_series.index, 'pred_negatif'] = pred_probs[:, 0]
    df_1.loc[texts_series.index, 'pred_netral'] = pred_probs[:, 1]
    df_1.loc[texts_series.index, 'pred_positif'] = pred_probs[:, 2]
    return


@app.cell
def _(OUT_PATH, df_1):
    df_1.to_csv(OUT_PATH, index=False, encoding='utf-8')
    print('✅ Saved predictions to:', OUT_PATH)
    return


@app.cell
def _(
    LABEL_COL_2,
    RANDOM_STATE,
    TEST_SIZE,
    TEXT_COL_1,
    df_1,
    pd,
    train_test_split,
):
    assert LABEL_COL_2 is not None, 'Set LABEL_COL to your label column name'
    (X_train_2, X_test_2, y_train_2, y_test_2) = train_test_split(df_1['clean_text'], df_1[LABEL_COL_2], test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df_1[LABEL_COL_2])
    test_df_2 = pd.DataFrame({TEXT_COL_1: X_test_2, LABEL_COL_2: y_test_2})
    (len(test_df_2), test_df_2.head(2))
    return


@app.cell
def _(
    LABEL_COL_2,
    classification_report,
    confusion_matrix,
    df_1,
    id2label_1,
    label2id_1,
    pd,
    plt,
    sns,
):
    if LABEL_COL_2 is not None:
        y_true = df_1[LABEL_COL_2].values
        y_pred_3 = df_1['pred_label'].map(label2id_1).values
        print(classification_report(y_true, y_pred_3, digits=3, zero_division=0, target_names=[id2label_1[i] for i in sorted(id2label_1)]))
        labels_sorted_1 = sorted(id2label_1)
        names_1 = [id2label_1[i] for i in labels_sorted_1]
        cm_3 = confusion_matrix(y_true, y_pred_3, labels=labels_sorted_1)
        cm_df_2 = pd.DataFrame(cm_3, index=names_1, columns=names_1)
        cm_df_2.loc['Total'] = cm_df_2.sum(axis=0)
        cm_df_2['Total'] = cm_df_2.sum(axis=1)
        sns.heatmap(cm_df_2, annot=True, fmt='d', cmap='Reds', cbar=False)
        plt.title('Confusion Matrix (with totals)')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')  # Confusion matrix heatmap + totals
        plt.show()
    return


@app.cell
def _(LABEL_COL_2, classification_report, df_1, id2label_1, label2id_1):
    if 'package' in df_1.columns and LABEL_COL_2 is not None:
        labels_sorted_2 = sorted(id2label_1)
        names_2 = [id2label_1[i] for i in labels_sorted_2]
        for (pkg_4, sub_3) in df_1.groupby('package'):
            if len(sub_3) < 30:
                continue
            print(f'\n📦 {pkg_4} (n={len(sub_3)})')
            yt = sub_3[LABEL_COL_2].values
            yp = sub_3['pred_label'].map(label2id_1).values
            print(classification_report(yt, yp, digits=3, zero_division=0, target_names=names_2))
    return


@app.cell
def _(df_1, display, pd):
    # percentage of predicted sentiment
    sent_dist = df_1['pred_label'].value_counts(normalize=True).mul(100).round(2)
    sent_count = df_1['pred_label'].value_counts()
    summary_1 = pd.DataFrame({'Count': sent_count, 'Percent': sent_dist}).reset_index().rename(columns={'index': 'Sentiment'})
    print('Overall Sentiment Distribution:')
    display(summary_1)
    return


@app.cell
def _(df_1, display):
    if 'package' in df_1.columns:
        by_pkg = df_1.groupby(['package', 'pred_label']).size().unstack(fill_value=0)
        by_pkg['Total'] = by_pkg.sum(axis=1)
        for c in ['negatif', 'netral', 'positif']:
            if c in by_pkg.columns:
                by_pkg[c + '_pct'] = (by_pkg[c] / by_pkg['Total'] * 100).round(2)
        print('Per-package Sentiment (%)')
        display(by_pkg)
    return


@app.cell
def _(df_1, display):
    import matplotlib.ticker as mtick
    counts = df_1.groupby(['package', 'pred_label']).size().unstack(fill_value=0)
    pivot_df_pct = counts.div(counts.sum(axis=1), axis=0) * 100
    sentiment_order = ['positif', 'netral', 'negatif']
    # Assuming 'df' is your DataFrame after running predictions
    # It should have 'package' and 'pred_label' columns
    pivot_df_pct = pivot_df_pct[sentiment_order]
    # Step 1: Count sentiment occurrences for each package
    print('Data prepared for plotting (%):')
    # Step 2: Calculate the percentage for each sentiment within each package
    # The .div() function divides each value by the row's sum
    # Step 3: Ensure the columns are in the desired stacking order (bottom to top)
    # We map your labels to the ones in the image for clarity
    display(pivot_df_pct)
    return


@app.cell
def _(df_1, plt):
    packages = df_1['package'].unique()
    color_map = {'positif': '#134686', 'netral': '#ED3F27', 'negatif': '#FEB21A'}
    for pkg_5 in packages:
    # Assuming 'df' is your DataFrame with 'package' and 'pred_label' columns
        subset_df = df_1[df_1['package'] == pkg_5]
    # Get a list of unique package names to iterate over
        sentiment_counts = subset_df['pred_label'].value_counts()
        if sentiment_counts.empty:
    # Define a consistent color palette for sentiments
    # Matches the colors from the previous bar chart
            print(f'No data to plot for {pkg_5}')
            continue
        pie_colors = [color_map.get(label, '#cccccc') for label in sentiment_counts.index]
        plt.figure(figsize=(10, 7))
        plt.pie(sentiment_counts, labels=sentiment_counts.index, autopct='%1.2f%%', startangle=140, colors=pie_colors, textprops={'fontsize': 11, 'fontweight': 'bold', 'color': 'white'})
        plt.title(f'{pkg_5}', fontsize=16)
    # Loop through each package and create a pie chart
        plt.legend(title='Sentimen', loc='upper right', bbox_to_anchor=(1.15, 1))
        plt.axis('equal')  # Filter the DataFrame for the current package
        plt.show()  # Count the number of reviews for each sentiment label  # Get the specific colors for the sentiments present in this subset  # --- Create the Plot ---  # Format percentages to two decimal places, like in your image  # Rotate the chart for better label placement  # Ensures the pie chart is a circle
    return


@app.cell
def _(TEXT_COL_1, df_1):
    pkg_6 = 'com.gojek.gopay'  # adjust to your value
    lbl = 0  # 0=negatif, 1=netral, 2=positif
    row = df_1[(df_1['package'] == pkg_6) & (df_1['label_id'] == lbl) & df_1[TEXT_COL_1].str.strip().ne('')].sample(101, random_state=7).iloc[33]
    sentence = row[TEXT_COL_1]
    return (sentence,)


@app.cell
def _(display, pd, sentence, tokenizer_1):
    tokens = tokenizer_1.tokenize(sentence)
    encoded = tokenizer_1(sentence, truncation=True, max_length=128)
    with_special = tokenizer_1.convert_ids_to_tokens(encoded['input_ids'])
    tbl = pd.DataFrame({'Kalimat': [sentence], 'Hasil tokenisasi': [tokens], 'Penambahan token khusus': [with_special], 'Encoding': [encoded['input_ids']], 'Attention mask': [encoded['attention_mask']]})
    display(tbl)  # includes [CLS]/[SEP]
    return


@app.cell
def _():
    model_path = "/content/drive/MyDrive/skripsi_sentimen/topic/bertopic_model"
    return (model_path,)


@app.cell
def _(BERTopic, model_path):
    from sentence_transformers import SentenceTransformer
    print('\nLoading Sentence Transformer model for embeddings...')
    embedding_model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')
    print(f'Loading BERTopic model from {model_path}...')
    try:
        topic_model = BERTopic.load(model_path, embedding_model=embedding_model)
        print('✅ BERTopic model loaded successfully.')
    except Exception as e:
        print(f'❌ Error loading BERTopic model: {e}')
        exit()  # Stop execution if the model can't be loaded
    return SentenceTransformer, topic_model


@app.cell
def _(DATA_PATH_1, pd):
    try:
        df_2 = pd.read_parquet(DATA_PATH_1)
        print(f'✅ Successfully loaded data from {DATA_PATH_1}')
        print(f'Dataset shape: {df_2.shape}')
    except FileNotFoundError:
        print(f'❌ Error: The file was not found at {DATA_PATH_1}')
        print('Please make sure you have run the preprocessing and saved the CSV file.')
        exit()  # Stop execution if the file is not found
    return (df_2,)


@app.cell
def _(TEXT_COL_1, df_2, topic_model):
    # Prepare the text data for transformation (ensure all are strings)
    docs = df_2[TEXT_COL_1].fillna('').astype(str).tolist()
    print(f'\nAssigning topics to {len(docs)} documents...')
    (topics, _) = topic_model.transform(docs)
    # Use transform() to assign topics to the documents
    # Note: This can take some time depending on the dataset size and hardware
    df_2['topic_id'] = topics
    # Add the assigned topic ID to your DataFrame
    print('✅ Topic assignment complete.')
    return


@app.cell
def _(BERTopic, SentenceTransformer, np, torch):
    from hdbscan import HDBSCAN
    import umap, random
    SEED = 42
    np.random.seed(SEED)
    random.seed(SEED)
    try:
        torch.manual_seed(SEED)
    except:
        pass
    EMBEDDER_1 = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')

    def run_topics_fixed(df, package, label_id, min_topic_size=20, top_n_words=5):
        sub = df[(df['package'] == package) & (df['label_id'] == label_id)].copy()
        texts = sub['clean_text'].astype(str).str.strip()
        texts = texts[texts.ne('') & (texts.str.split().str.len() >= 3)].drop_duplicates()
        docs = texts.tolist()
        print(f'[{package} | {label_id}] docs={len(docs)}')
        umap_model = umap.UMAP(n_neighbors=15, min_dist=0.0, metric='cosine', random_state=SEED)
        hdbscan_model = HDBSCAN(min_cluster_size=min_topic_size, min_samples=1, metric='euclidean', prediction_data=True)
        topic_model = BERTopic(embedding_model=EMBEDDER_1, umap_model=umap_model, hdbscan_model=hdbscan_model, language='indonesian', nr_topics='auto', top_n_words=top_n_words, calculate_probabilities=False, verbose=False)
        (topics, _) = topic_model.fit_transform(docs)
        info = topic_model.get_topic_info()  # komponen deterministik
        return (topic_model, info, docs)

    return (run_topics_fixed,)


@app.cell
def _(plt, sns):
    def clean_top(info, top_n=5):
        return info[info['Topic'] != -1].sort_values('Count', ascending=False).head(top_n)

    def plot_top(info, package, label_name, top_n=5):
        dfp = clean_top(info, top_n)
        plt.figure(figsize=(9, 4))
        sns.barplot(data=dfp, x='Count', y='Name', palette='viridis')
        plt.title(f"Top {top_n} '{label_name}' Topik Ulasan {package}")
        plt.xlabel('Jumlah Ulasan')
        plt.ylabel('Topic')
        plt.tight_layout()
        plt.show()

    return clean_top, plot_top


@app.cell
def _(clean_top, df_2, display, plot_top, run_topics_fixed):
    LABEL_NAMES_1 = {0: 'Negatif', 1: 'Netral', 2: 'Positif'}
    pkg_7 = 'com.gojek.gopay'
    lid = 2
    (tm, info, docs_1) = run_topics_fixed(df_2, pkg_7, lid, min_topic_size=20)
    display(clean_top(info, top_n=5))
    # tabel top 5 (konsisten)
    # barchart top 5 (konsisten)
    plot_top(info, pkg_7, LABEL_NAMES_1[lid], top_n=5)
    return


@app.cell
def _(np, plt):
    labels_1 = ['1_bantu_sangat_bagus_mantap', '2_mudah_ribet_dan_simpel', '3_aplikasi_sangat_bagus_yang', '4_fitur_ada_menu_dari', '5_shopeepay_later_mudah_dan_membantu']
    jumlah = [401, 132, 94, 67, 59]
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(jumlah)))
    # Data
    plt.figure(figsize=(9, 4))
    bars = plt.barh(labels_1, jumlah, color=colors)
    plt.title("Top 5 'Positif' Topik Ulasan com.shopeepay.id")
    plt.xlabel('Jumlah Ulasan')
    plt.ylabel('Topic')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    # Generate warna gradasi (mirip gambar)
    # Plot
    # Nilai terbesar di atas
    plt.show()
    return


@app.cell
def _(display, topic_model):
    display(topic_model.visualize_barchart(top_n_topics=10))
    return


@app.cell
def _(df_2, display, pd, plt, sns, topic_model):
    topic_info_df = topic_model.get_topic_info()

    def analyze_and_plot_topics(df, topic_info, package_name, sentiment_label, top_n=10):
        """
    # --- 1. Get Topic Information (same as before) ---
        Analyzes and plots the top N topics for a specific package and sentiment.
        This is the corrected version that avoids the column name conflict.
    # --- 2. Corrected Function for Analysis and Visualization ---
        """
        print(f'--- Analyzing Topics for: {package_name} ({sentiment_label.title()}) ---')
        subset_df = df[(df['package'] == package_name) & (df['pred_label'] == sentiment_label)]
        if subset_df.empty:
            print(f'⚠️ No reviews found for this subset. Skipping.')
            return
        topic_counts = subset_df['topic_id'].value_counts().reset_index()
        topic_counts.columns = ['Topic', 'Subset_Count']
        merged_df = pd.merge(topic_counts, topic_info, on='Topic')  # Filter the DataFrame for the specific package and sentiment
        top_topics = merged_df[merged_df['Topic'] != -1].sort_values('Subset_Count', ascending=False).head(top_n)
        if top_topics.empty:
            print(f'⚠️ No specific topics found in the top {top_n} for this subset (only outliers).')
            return
        plt.figure(figsize=(12, 7))
        sns.barplot(data=top_topics, x='Subset_Count', y='Name', palette='viridis_r')
        plt.title(f"Top {top_n} Topics in '{sentiment_label.title()}' Reviews for {package_name}", fontsize=16)  # Count the occurrences of each topic_id in this subset
        plt.xlabel('Number of Reviews in Subset', fontsize=12)
        plt.ylabel('Topic', fontsize=12)  # *** FIX: Rename to 'Subset_Count' to avoid merge conflict ***
        plt.show()
        return top_topics[['Topic', 'Subset_Count', 'Name', 'Representation']]
    print('Analyzing positive reviews for Dana...')  # Merge with the main topic_info dataframe to get the topic names/keywords
    dana_pos_topics = analyze_and_plot_topics(df_2, topic_info_df, package_name='com.gojek.gopay', sentiment_label='positif')
    if dana_pos_topics is not None:
    # # --- 3. Run the Analysis (this part of the code remains unchanged) ---
    # # Example 1: Analyze NEGATIVE reviews for "id.dana"
    # print("Analyzing negative reviews for Dana...")
    # dana_neg_topics = analyze_and_plot_topics(df, topic_info_df,
    #                                           package_name='com.shopeepay.id',
    #                                           sentiment_label='negatif')
    # if dana_neg_topics is not None:
    #     display(dana_neg_topics)
    # print("\n" + "="*50 + "\n")
    # Example 2: Analyze POSITIVE reviews for "id.dana"
        display(dana_pos_topics)  # Exclude Topic -1 (outliers) and get the top N topics  # Create the bar plot  # *** FIX: Use 'Subset_Count' for the x-axis ***  # Return the data table for inspection  # *** FIX: Use 'Subset_Count' in the returned table ***
    return


@app.cell
def _():
    # packages added via marimo's package management: wordcloud !pip install wordcloud
    return


@app.cell
def _():
    # === STOPWORDS ===
    from wordcloud import STOPWORDS

    # stopword dasar dari library wordcloud (bhs Inggris)
    base_sw = set(STOPWORDS)

    # stopword Indonesia umum (ringkas; tambah sesuai kebutuhanmu)
    indo_sw = {
        "yang","dan","di","ke","dari","dengan","atau","untuk","pada","itu","ini",
        "karena","jadi","sudah","belum","bisa","nggak","tidak","enggak","ga","gak",
        "saja","aja","nya","ku","mu","kami","kita","kamu","saya","aku","dia","mereka"
    }

    # stopword sentimen/umum yang sering tidak representatif
    noisy_sentiment = {
        "mantap","mantapp","mantappp","mantep","mantepp",
        "bagus","baguss","bagusss","oke","ok","okeh","jos","nice","good","keren",
        "banget","sangat","sekali","lumayan"
    }

    # stopword brand/domain supaya tidak mendominasi
    brand_sw = {"gopay","gojek","shopee","shopeepay","dana","ovo","linkaja","blu","jenius","jago","bank"}

    # angka/format, kata terlalu pendek
    misc_sw = {"rt","amp","https","http"}

    CUSTOM_STOPWORDS = base_sw | indo_sw | noisy_sentiment | brand_sw | misc_sw
    print("Total stopwords:", len(CUSTOM_STOPWORDS))
    return (CUSTOM_STOPWORDS,)


@app.cell
def _(CUSTOM_STOPWORDS, df_2, plt):
    from wordcloud import WordCloud

    def wordcloud_for_subset(df, package=None, label_id=None, text_col='clean_text', max_words=150, title=None):
        sub = df.copy()
        if package is not None:
            sub = sub[sub['package'] == package]
        if label_id is not None:
            sub = sub[sub['label_id'] == label_id]
        texts = sub[text_col].dropna().astype(str).str.strip()
        texts = texts[texts.ne('')]
        if texts.empty:
            print('Subset kosong.')  # gabungkan semua teks, drop kosong
            return
        text_blob = ' '.join(texts.tolist())
        wc = WordCloud(width=1200, height=600, background_color='white', stopwords=CUSTOM_STOPWORDS, collocations=False, max_words=max_words).generate(text_blob)
        plt.figure(figsize=(12, 6))
        plt.imshow(wc, interpolation='bilinear')
        plt.axis('off')
        if title:
            plt.title(title)
        plt.show()
    # contoh:
    wordcloud_for_subset(df_2, package='com.shopeepay.id', label_id=0)  # jangan gabung dua kata otomatis
    return


@app.cell
def _(BERTopic, SentenceTransformer, pd):
    EMBEDDER_2 = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')

    def _to_string(x):
        if x is None or (isinstance(x, float) and pd.isna(x)):
            return ''
        if isinstance(x, (list, tuple)):
            return ' '.join(map(str, x))
        return str(x)  # robust coercion to str

    def run_new_topic_model_safe(df, package, label_id, min_topic_size=10, top_n_words=10):
        sub = df[(df['package'] == package) & (df['label_id'] == label_id)].copy()
        texts = sub['clean_text'].apply(_to_string).str.strip()
        before = len(texts)
        texts = texts[texts.ne('')]
        texts = texts[texts.str.split().str.len() >= 3]
        texts = texts.drop_duplicates()
        after = len(texts)
        print(f'[{package} | {label_id}] kept {after}/{before} docs after cleaning')
        if after < max(10, 2 * min_topic_size):  # --- sanitize texts ---
            print('⚠️ Very few docs; lowering min_topic_size.')
            min_topic_size = max(5, after // 10)  # drop empties
        topic_model = BERTopic(embedding_model=EMBEDDER_2, language='indonesian', nr_topics='auto', min_topic_size=min_topic_size, top_n_words=top_n_words, calculate_probabilities=False, verbose=True)
        docs = texts.tolist()
        (topics, _) = topic_model.fit_transform(docs)  # optional: drop very short
        info = topic_model.get_topic_info()
        return (topic_model, info, docs)  # de-duplicate  # <-- guaranteed list[str]

    return (run_new_topic_model_safe,)


@app.cell
def _(df_2, plt, run_new_topic_model_safe, sns):
    LABEL_NAMES_2 = {0: 'Negatif', 1: 'Netral', 2: 'Positif'}

    def plot_top_topics(info, package_name, label_name, top_n=5):
        """Plot Top N topics for given package and sentiment."""
        df_plot = info[info['Topic'] != -1].copy()
        df_plot = df_plot.head(top_n)
        plt.figure(figsize=(10, 5))
        sns.barplot(data=df_plot, x='Count', y='Name', palette='viridis')
        plt.title(f"Top {top_n} '{label_name}' Topik Ulasan {package_name}")  # remove outlier topics (-1)
        plt.xlabel('Number of Reviews in Subset')
        plt.ylabel('Topic')
        plt.tight_layout()
        plt.show()

    def generate_all_barcharts(df, packages, label_ids, top_n=5):
        """Automatically run BERTopic & plot top topics for all package × label pairs."""
        for pkg in packages:
            for lid in label_ids:
                label_name = LABEL_NAMES_2.get(lid, str(lid))
                print(f'\n📦 {pkg} | {label_name}')
                (tm, info, docs) = run_new_topic_model_safe(df, pkg, lid, min_topic_size=10)
                plot_top_topics(info, pkg, label_name, top_n=top_n)
    packages_1 = ['com.shopeepay.id']
    label_ids = [2]
    # Example usage
    generate_all_barcharts(df_2, packages_1, label_ids, top_n=5)  # fit BERTopic model for that subset  # plot top topics  #"com.shopee.id", "id.dana"  # neg, neu, pos
    return LABEL_NAMES_2, plot_top_topics


@app.cell
def _(LABEL_NAMES_2, display, plot_top_topics, run_new_topic_model_safe):
    def show_topics(df, packages, label_ids, top_n=5):
        for pkg in packages:
            for lid in label_ids:
                label_name = LABEL_NAMES_2.get(lid, str(lid))
                (tm, info, docs) = run_new_topic_model_safe(df, pkg, lid, min_topic_size=20)
                info_clean = info[info['Topic'] != -1].sort_values('Count', ascending=False).head(top_n)
                plot_top_topics(info_clean, pkg, label_name, top_n)
                display(info_clean)

    return (show_topics,)


@app.cell
def _(df_2, show_topics):
    packages_2 = ['com.shopeepay.id']  #"com.shopee.id", "id.dana"
    label_ids_1 = [2]  # neg, neu, pos
    show_topics(df_2, packages_2, label_ids_1, top_n=5)
    return


@app.cell
def _(df_2, run_new_topic_model_safe):
    info_pos_1 = run_new_topic_model_safe(df_2, 'com.gojek.gopay', 0, min_topic_size=20)
    return (info_pos_1,)


@app.cell
def _(display, info_pos_1):
    display(info_pos_1[1].iloc[1:6])
    return


@app.cell
def _(display, info_pos_1):
    display(info_pos_1.visualize_barchart(top_n_topics=5))  # plotly interaktif
    return


if __name__ == "__main__":
    app.run()
