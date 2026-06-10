# Modular Production-Ready NLP Capstone Project

An end-to-end, industry-grade sentiment classification platform containing modular pipelines for dataset management, feature extraction, baseline classifiers, deep neural networks (LSTM), state-of-the-art transformer (BERT/DistilBERT) models, explainability suites (BERT self-attentions, word coefficients, t-SNE clustering), production model compilers, and an interactive Streamlit dashboard.

---

## Project Structure

```text
capstone_project/
├── app/
│   └── app.py                # Premium Streamlit UI Dashboard
├── data/
│   └── tokenized_dataset/    # Cache folder for preprocessed datasets
├── models/
│   ├── tfidf_vectorizer.joblib
│   ├── lr_model.joblib
│   ├── nb_model.joblib
│   ├── lstm_model.pt         # Saved BiLSTM checkpoint
│   ├── lstm_vocab.json
│   ├── word2vec.model
│   ├── distilbert_model_best/# Finetuned DistilBERT weights folder
│   ├── bert_model_best/      # Finetuned BERT weights folder
│   ├── *.onnx                # Exported ONNX production files
│   └── *.pt                  # Exported TorchScript production files
├── reports/
│   ├── model_comparison.json # Master registry comparing all models
│   ├── confusion_matrix_*.png
│   ├── roc_curve_*.png
│   └── tsne_*.csv            # t-SNE coordinates for interactive app plot
├── src/
│   ├── preprocessing.py      # Cleaning, vectorization, and vocabulary building
│   ├── dataset.py            # Local and remote dataset parsing & PyTorch Datasets
│   ├── train_baseline.py     # Training code for Logistic Regression & Naive Bayes
│   ├── train_lstm.py         # PyTorch BiLSTM + Word2Vec training loop
│   ├── train_bert.py         # HuggingFace Transformer finetuning wrapper
│   ├── evaluate.py           # Testing, metric evaluations, ROC & confusion matrix plots
│   ├── explainability.py     # LR feature importance coefficients, BERT self-attention, t-SNE
│   └── export_models.py      # Exporter to TorchScript (.pt) and ONNX formats
├── README.md                 # Project handbook
└── requirements.txt         # pinned library dependencies
```

---

## Installation and Setup

### 1. Set up Virtual Environment
Create and activate a virtual environment to isolate project packages:
```bash
# Windows
py -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies
Install all required libraries pinned in `requirements.txt`:
```bash
pip install -r requirements.txt
```

---

## Execution Pipelines (CLI Commands)

All scripts run from the project root directory. Device settings default automatically to GPU if CUDA is available, otherwise falling back to CPU.

### 1. Train Baseline Models (TF-IDF + LR & Naive Bayes)
Trains and saves the vectorizer, and one or both classifiers.
```bash
# Train both Logistic Regression and Naive Bayes
py src/train_baseline.py --model both

# Train Logistic Regression with custom parameters and data
py src/train_baseline.py --model lr --lr_c 0.5 --data_path "data/my_custom_dataset.csv"
```

### 2. Train Word2Vec + Bidirectional LSTM
Trains Word2Vec embeddings on the corpus, builds a vocabulary mapping, and trains a PyTorch BiLSTM model.
```bash
# Run LSTM training loop (supports early stopping)
py src/train_lstm.py --epochs 10 --batch_size 64 --embedding_dim 128
```

### 3. Finetune Transformers (BERT / DistilBERT)
Finetunes pre-trained models using the HuggingFace Trainer API.
```bash
# Finetune DistilBERT (Recommended: much faster than base BERT)
py src/train_bert.py --model distilbert --epochs 3 --batch_size 16 --lr 2e-5

# Finetune base BERT
py src/train_bert.py --model bert --epochs 3 --batch_size 8 --lr 1e-5
```

### 4. Evaluate Models
Computes Accuracy, Precision, Recall, and F1-score, saves the Confusion Matrix and ROC curve plots under `reports/`, and registers statistics in the comparative registry (`model_comparison.json`).
```bash
# Evaluate Logistic Regression
py src/evaluate.py --model lr

# Evaluate PyTorch BiLSTM
py src/evaluate.py --model lstm

# Evaluate Finetuned DistilBERT
py src/evaluate.py --model distilbert
```

### 5. Explainability Suite
Generates coefficients values for Logistic Regression, attention representations for Transformers, and projects high-dimensional text embeddings into 2D spaces using t-SNE.
```bash
# Generate Logistic Regression feature weights & run t-SNE coordinate mapping
py src/explainability.py --model lr

# Run t-SNE mapping on DistilBERT final CLS token layer
py src/explainability.py --model distilbert
```

### 6. Export to Production (ONNX & TorchScript)
Compiles PyTorch models (LSTM, BERT, DistilBERT) into TorchScript (`.pt`) and ONNX formats, and validates accuracy consistency.
```bash
# Export all trained PyTorch models
py src/export_models.py --model all
```

---

## Interactive Dashboard (Streamlit App)

Run the dashboard to interactively predict sentiment, upload batch documents, analyze word importance/BERT attention weights, and compare metrics dashboards.

```bash
streamlit run app/app.py
```
If you run it on a server or locally, it will provide a link (typically `http://localhost:8501`) to view the application in your browser.

---

## Deploying to Streamlit Community Cloud

You can showcase this production sentiment dashboard live on the web for free using **Streamlit Community Cloud**:

### Step-by-Step Deployment Guide

1. **Push your Code to GitHub**:
   - Create a new public repository on GitHub.
   - Push your project files (ensure you include the `app/` folder, `src/` folder, `requirements.txt`, and `README.md`).
   - *Note*: You do **not** need to upload the large `models/` directory to Git. The application is configured to automatically download state-of-the-art BERT and DistilBERT sentiment classifiers from the Hugging Face Hub if local files are missing.

2. **Sign Up / Log In to Streamlit Community Cloud**:
   - Go to [Streamlit Community Cloud](https://share.streamlit.io/).
   - Sign in with your GitHub account.

3. **Deploy the App**:
   - Click the **"New app"** button.
   - Choose your repository, branch, and set the **Main file path** to:
     ```text
     app/app.py
     ```
   - Click **"Deploy"**!

Streamlit will provision a container, install all packages from your `requirements.txt`, and launch your dashboard with a live, shareable URL.
