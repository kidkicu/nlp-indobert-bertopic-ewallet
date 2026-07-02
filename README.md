# Indonesian E-Wallet Customer Reviews Sentiment & Topic Modeling Pipeline

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![HuggingFace Transformers](https://img.shields.io/badge/%F0%9F%A4%97-Transformers-orange.svg)](https://huggingface.co/docs/transformers/index)
[![BERTopic](https://img.shields.io/badge/Topic-BERTopic-blueviolet.svg)](https://github.com/MaartenGr/BERTopic)
[![NLP-Indonesia](https://img.shields.io/badge/NLP-Indonesia-green.svg)](https://github.com/indobenchmark/saliency)

A portfolio-grade, end-to-end NLP data science project that scrapes, cleans, classifies, and groups customer reviews from Google Play Store for major Indonesian E-Wallet applications: **DANA**, **GoPay**, and **ShopeePay**.

The project implements a state-of-the-art pipeline combining:
1. **IndoBERT** (`indobenchmark/indobert-base-p2`) to perform fine-grained customer sentiment classification.
2. **BERTopic** along with adaptive vectorizers to automatically cluster user feedback into actionable product topics (e.g., payment failures, cashback promos, user interface issues).

---

## 📐 Pipeline Architecture & Workflow

The workflow is visualised in the diagram below:

```mermaid
graph TD
    A[Google Play Store] -->|google-play-scraper| B[Raw Review CSV]
    B -->|Colloquial Normalization| C[Clean Text]
    C -->|Sastrawi Indonesian Stemming| D[Fully Preprocessed Text]
    D -->|Stratified Split| E[Train/Val Splits]
    E -->|Fine-tune IndoBERT Base| F[IndoBERT Classifier]
    D -->|Batch Inference| F
    F -->|Predicted Sentiments| G[Labeled Dataset]
    G -->|Segment by App & Sentiment| H[Subsets e.g., DANA Negative]
    H -->|SentenceTransformer Embeddings| I[UMAP Dimensionality Reduction]
    I -->|HDBSCAN Clustering| J[BERTopic Model]
    J -->|C-TF-IDF Topic Words| K[Actionable Product Insights]
    K -->|Visualizations| L[Plotly/Static Bar Charts & Word Clouds]
```

---

## 📁 Repository Structure

```
nlp-indobert-bertopic-ewallet/
│
├── config.json                 # Pipeline settings (Hyperparameters, Columns, Models)
├── requirements.txt            # System dependencies
├── README.md                   # Project landing page & documentation
│
├── data/
│   ├── dataset_ewallet.csv     # Raw merged reviews from DANA, GoPay, ShopeePay
│   ├── preprocessed_ewallet.csv# Cleaned, normalized, and stemmed reviews
│   └── colloquial-indonesian-lexicon.csv # Cached slang/colloquial dictionary
│
├── src/                        # Modular pipeline components
│   ├── __init__.py
│   ├── scraper.py              # Google Play review fetcher with date limits
│   ├── preprocessing.py        # Indonesian text cleaning & Sastrawi stemming
│   ├── sentiment_model.py      # IndoBERT training, evaluation & inference wrapper
│   ├── topic_model.py          # BERTopic modeling & wordcloud/plot generators
│   └── pipeline.py             # Pipeline orchestrator CLI
│
├── notebooks/                  # High-quality Jupyter Notebooks for walkthroughs
│   ├── 01_scraping_app_reviews.ipynb
│   ├── 02_sentiment_analysis_indobert.ipynb
│   └── 03_topic_modeling_bertopic.ipynb
│
├── output/                     # Generated charts, metrics, and models
│   ├── confusion_matrix.png
│   ├── classification_report.txt
│   ├── indobert_finetuned/      # Fine-tuned model directory (saved weights)
│   └── topics/                 # Discovered topics by subset (Dana, Gopay, ShopeePay)
│
└── archive/                    # Archive of initial Google Colab notebooks
```

---

## 🛠️ Codebase Highlights

- **[`src/scraper.py`](file:///home/kidkicu/data-projects/nlp-indobert-bertopic-ewallet/src/scraper.py)**: Polite page-by-page crawler for Google Play Store. Implements polite request delays (`sleep`), robust paging with continuation tokens, and an early-stop condition when reviews are older than the specified start date.
- **[`src/preprocessing.py`](file:///home/kidkicu/data-projects/nlp-indobert-bertopic-ewallet/src/preprocessing.py)**: Cleans Indonesian colloquial text. Downloads and caches the slang-to-formal Indonesian lexicon dictionary from GitHub, collapses letters repeated 3+ times (e.g. `baguuuus` -> `baguus`), normalizes slang words, and applies stemming using Sastrawi.
- **[`src/sentiment_model.py`](file:///home/kidkicu/data-projects/nlp-indobert-bertopic-ewallet/src/sentiment_model.py)**: Prepares tokenized datasets and fine-tunes **IndoBERT Base** model with a custom PyTorch validation loop. Includes code to output full classification reports and beautiful confusion matrices.
- **[`src/topic_model.py`](file:///home/kidkicu/data-projects/nlp-indobert-bertopic-ewallet/src/topic_model.py)**: Generates sub-topic models on sentiment slices. Employs a custom `make_adaptive_vectorizer` to prevent `CountVectorizer` size errors on smaller review subsets, and produces static charts, Plotly interactive HTML files, and Word Clouds.
- **[`src/pipeline.py`](file:///home/kidkicu/data-projects/nlp-indobert-bertopic-ewallet/src/pipeline.py)**: Main CLI script coordinating the execution of the entire pipeline using configuration parameters specified in `config.json`.

---

## 🚀 Getting Started

### 1. Installation

Clone this repository to your local workspace, create a virtual environment, and install the dependencies:

```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Settings
You can modify execution settings inside **[`config.json`](file:///home/kidkicu/data-projects/nlp-indobert-bertopic-ewallet/config.json)**:
```json
{
  "data_path": "data/dataset_ewallet.csv",
  "output_dir": "output",
  "text_col": "content",
  "score_col": "score",
  "model_name": "indobenchmark/indobert-base-p2",
  "max_length": 128,
  "test_size": 0.2,
  "random_state": 42,
  "batch_size": 16,
  "epochs": 3,
  "learning_rate": 2e-5
}
```

### 3. Orchestrate Pipeline Execution

The pipeline is fully executable via the CLI in **[`src/pipeline.py`](file:///home/kidkicu/data-projects/nlp-indobert-bertopic-ewallet/src/pipeline.py)**:

* **Run only Preprocessing and Inference (Topic Model & Predictions)**:
  ```bash
  python3 src/pipeline.py --preprocess --predict --topics
  ```
  *(This will read `data/dataset_ewallet.csv`, apply text normalization, classify sentiment using the pre-trained model in `output/indobert_finetuned`, and run BERTopic on positive/negative reviews).*

* **Run IndoBERT Training (Fine-tuning)**:
  ```bash
  python3 src/pipeline.py --preprocess --train --predict --topics
  ```
  *(Warning: Training IndoBERT takes several hours without a CUDA-compatible GPU).*

* **Scrape fresh data (e.g. DANA, GoPay, ShopeePay Reviews)**:
  ```bash
  python3 src/pipeline.py --scrape
  ```

---

## 📈 Key Insights & Business Applications

1. **Feature Delights (Positive Topics)**:
   - *DANA*: Users frequently praise the ease of transfer to bank accounts and the simplicity of cash-outs.
   - *GoPay*: Users love the cashback promotions, seamless integration with the Gojek app, and simple UI.
2. **Operational Friction (Negative Topics)**:
   - *DANA*: Topics show complaints about pending transactions, DIANA customer assistant unresponsive status, and account freezes.
   - *GoPay*: Focuses on issues during top-ups, application lag, and system updates.
3. **Application**: Product managers can use these specific topic listings to prioritize bug fixes and feature backlogs, while marketing teams can measure campaign sentiment directly from user comments.
