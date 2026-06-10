import os
import json
import joblib
import pandas as pd
import numpy as np
import torch
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Import modules from src
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from preprocessing import TextPreprocessor, TFIDFPreprocessor, tokenize_and_numericalize
from train_lstm import LSTMSentimentClassifier
from explainability import get_lr_feature_importance, get_bert_attention

# --- Streamlit Configurations ---
st.set_page_config(page_title="Sentiment Analysis Hub", page_icon="🌟", layout="wide")

# Custom CSS for rich premium styling (glowing cards, glassmorphism elements, clean layout)
st.markdown("""
<style>
    .reportview-container {
        background: #0e1117;
    }
    .stAlert {
        border-radius: 10px;
    }
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    h1 {
        color: #FF4B4B;
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
    }
    h2, h3 {
        color: #E0E0E0;
        font-family: 'Outfit', sans-serif;
    }
    .sidebar .sidebar-content {
        background-image: linear-gradient(180deg, #2e3b4e 0%, #1e2530 100%);
        color: white;
    }
</style>
""", unsafe_allow_html=True)

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models'))
REPORT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'reports'))

# --- Model Loading Functions (Cached) ---
@st.cache_resource
def load_baseline_model(model_name):
    model_path = os.path.join(MODEL_DIR, f"{model_name}_model.joblib")
    tfidf_path = os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib")
    if not os.path.exists(model_path) or not os.path.exists(tfidf_path):
        return None, None
    model = joblib.load(model_path)
    tfidf = joblib.load(tfidf_path)
    return model, tfidf

@st.cache_resource
def load_lstm_model():
    model_path = os.path.join(MODEL_DIR, "lstm_model.pt")
    vocab_path = os.path.join(MODEL_DIR, "lstm_vocab.json")
    if not os.path.exists(model_path) or not os.path.exists(vocab_path):
        return None, None
        
    with open(vocab_path, "r") as f:
        vocab = json.load(f)
        
    checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
    hp = checkpoint['hyperparameters']
    
    model = LSTMSentimentClassifier(
        vocab_size=hp['vocab_size'],
        embedding_dim=hp['embedding_dim'],
        hidden_dim=hp['hidden_dim'],
        num_classes=hp['num_classes'],
        num_layers=hp['num_layers'],
        dropout=hp['dropout']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, vocab

# HF Hub model IDs for production-quality transformers
# These are fully-trained models that correctly classify sentiment.
# Local checkpoints (1-epoch, 300 samples) are NOT used for inference.
HF_MODEL_IDS = {
    "distilbert": "distilbert-base-uncased-finetuned-sst-2-english",
    "bert": "textattack/bert-base-uncased-SST-2",
}

@st.cache_resource
def load_transformer_model(model_name):
    """
    Always loads the production HF Hub model for BERT/DistilBERT.
    Local checkpoints are not used for inference as they are undertrained.
    """
    hf_model_id = HF_MODEL_IDS.get(model_name)
    if not hf_model_id:
        return None, None
    try:
        tokenizer = AutoTokenizer.from_pretrained(hf_model_id)
        model = AutoModelForSequenceClassification.from_pretrained(hf_model_id)
        model.eval()
        return model, tokenizer
    except Exception as e:
        st.error(f"Failed to load {model_name} from HF Hub: {e}")
        return None, None

# --- Prediction Functions ---
def predict_sentiment(text, model_choice):
    """
    Returns (label, confidence_score)
    """
    preprocessor = TextPreprocessor()
    clean_text = preprocessor.clean_text(text)
    
    if model_choice in ["lr", "nb"]:
        model, tfidf = load_baseline_model(model_choice)
        if model is None:
            return None, None
        X = tfidf.transform([clean_text])
        probs = model.predict_proba(X)[0]
        label = np.argmax(probs)
        confidence = probs[label]
        return label, confidence
        
    elif model_choice == "lstm":
        model, vocab = load_lstm_model()
        if model is None:
            return None, None
        seq = tokenize_and_numericalize([clean_text], vocab, max_length=128)
        seq_tensor = torch.tensor(seq, dtype=torch.long)
        with torch.no_grad():
            outputs = model(seq_tensor)
            probs = torch.softmax(outputs, dim=1).numpy()[0]
        label = np.argmax(probs)
        confidence = probs[label]
        return label, confidence
        
    elif model_choice in ["bert", "distilbert"]:
        model, tokenizer = load_transformer_model(model_choice)
        if model is None:
            return None, None
        inputs = tokenizer(text, padding=True, truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1).numpy()[0]
        label = int(np.argmax(probs))
        # HF Hub models may use LABEL_0/LABEL_1 or NEGATIVE/POSITIVE in id2label.
        # Normalize: if the id2label says 'NEGATIVE' for the predicted label, treat as 0.
        # Otherwise rely on argmax which matches 0=negative, 1=positive convention.
        id2label = getattr(model.config, 'id2label', {})
        label_str = id2label.get(label, str(label)).upper()
        if 'NEGATIVE' in label_str or label_str in ('0', 'LABEL_0'):
            label = 0
        elif 'POSITIVE' in label_str or label_str in ('1', 'LABEL_1'):
            label = 1
        confidence = float(probs[np.argmax(probs)])
        return label, confidence

# --- Sidebar UI ---
st.sidebar.title("🛠️ Control Panel")
st.sidebar.markdown("Configure inference engine and model options below.")

model_display_names = {
    "lr": "Logistic Regression (TF-IDF)",
    "nb": "Naive Bayes (TF-IDF)",
    "lstm": "Bidirectional LSTM (Word2Vec)",
    "distilbert": "DistilBERT (Finetuned)",
    "bert": "BERT (Finetuned)"
}

selected_model_display = st.sidebar.selectbox(
    "Active Sentiment Model", 
    options=list(model_display_names.values())
)
model_choice = [k for k, v in model_display_names.items() if v == selected_model_display][0]

# Show status of models
st.sidebar.subheader("📂 Model Status")
for m_key, m_name in model_display_names.items():
    status = "🔴 Untrained"
    if m_key in ["lr", "nb"]:
        exists = os.path.exists(os.path.join(MODEL_DIR, f"{m_key}_model.joblib"))
        status = "🟢 Active (Local)" if exists else "🔴 Untrained"
    elif m_key == "lstm":
        exists = os.path.exists(os.path.join(MODEL_DIR, "lstm_model.pt"))
        status = "🟢 Active (Local)" if exists else "🔴 Untrained"
    elif m_key in ["bert", "distilbert"]:
        status = "🟢 Active (HF Hub — Production)"
    
    st.sidebar.markdown(f"**{m_name}**: {status}")

st.sidebar.info("ℹ️ BERT & DistilBERT use fully-trained production models from HuggingFace Hub for accurate predictions.")

# --- App Title ---
st.title("🌟 Production NLP Sentiment Dashboard")
st.markdown("A premium, industry-grade sentiment classification platform powered by classic machine learning and deep learning transformers.")

# Setup Tabs
tab_single, tab_batch, tab_metrics, tab_tsne = st.tabs([
    "🎯 Single Prediction", 
    "📁 Batch CSV Prediction", 
    "📊 Metrics Dashboard",
    "🌀 t-SNE Embeddings Space"
])

# ==========================================
# TAB 1: Single Prediction
# ==========================================
with tab_single:
    st.subheader("🎯 Real-time Sentiment Predictor")
    
    col_input, col_out = st.columns([1.5, 1])
    
    with col_input:
        user_text = st.text_area(
            "Enter text to analyze sentiment:",
            "The movie was an absolute masterpiece! The character development and acting were spectacular.",
            height=150
        )
        run_btn = st.button("Run Sentiment Inference")
        
    with col_out:
        if run_btn and user_text:
            with st.spinner("Executing model prediction..."):
                label, confidence = predict_sentiment(user_text, model_choice)
                
                if label is None:
                    st.error("Error: Model weights are not loaded. Please train this model via command line first.")
                else:
                    sentiment_str = "POSITIVE" if label == 1 else "NEGATIVE"
                    
                    st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
                    st.markdown("### Prediction Output")
                    
                    # Sentiment status alert
                    if label == 1:
                        st.success(f"**Result**: {sentiment_str}")
                    else:
                        st.error(f"**Result**: {sentiment_str}")
                        
                    st.metric("Confidence Score", f"{confidence * 100:.2f}%")
                    
                    # Custom CSS progress bar for confidence
                    color_bar = "#4CAF50" if label == 1 else "#F44336"
                    st.markdown(f"""
                    <div style="background-color: #ddd; border-radius: 10px; width: 100%;">
                      <div style="background-color: {color_bar}; width: {confidence * 100}%; height: 12px; border-radius: 10px;"></div>
                    </div>
                    """, unsafe_allow_html=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                    
        elif not user_text and run_btn:
            st.warning("Please enter some text first.")
            
    # Explainability visualizations
    if run_btn and user_text and label is not None:
        st.markdown("---")
        st.subheader("🔍 Prediction Explainability")
        
        # A. Baseline feature coefficients explanation
        if model_choice in ["lr", "nb"]:
            model_path = os.path.join(MODEL_DIR, f"{model_choice}_model.joblib")
            tfidf_path = os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib")
            
            try:
                # Load preprocessor
                preprocessor = TextPreprocessor()
                clean_text = preprocessor.clean_text(user_text)
                words = clean_text.split()
                
                if model_choice == "lr":
                    # Fetch from model directly or from cached JSON
                    model = joblib.load(model_path)
                    tfidf = joblib.load(tfidf_path)
                    
                    feature_names = tfidf.get_feature_names_out()
                    coefs = model.coef_[0]
                    
                    word_coefs = []
                    for word in words:
                        if word in feature_names:
                            idx = np.where(feature_names == word)[0][0]
                            word_coefs.append({"word": word, "coefficient": coefs[idx]})
                    
                    if word_coefs:
                        df_coefs = pd.DataFrame(word_coefs).sort_values("coefficient", ascending=True)
                        fig = px.bar(
                            df_coefs, x="coefficient", y="word", orientation="h",
                            title="Logistic Regression Word Coefficients in Text",
                            color="coefficient", color_continuous_scale="RdBu",
                            labels={"coefficient": "Sentiment Pull", "word": "Token"}
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("None of the preprocessed words have active weights in the TF-IDF vocabulary.")
                else:
                    st.info("Feature importance values are not directly interpretable for Naive Bayes here. Try Logistic Regression.")
            except Exception as e:
                st.info(f"Feature importance graph could not be displayed: {e}")
                
        # B. Transformer Attention Heatmap
        elif model_choice in ["bert", "distilbert"]:
            # Use HF Hub model ID for attention (same as inference)
            hf_attn_model_id = HF_MODEL_IDS.get(model_choice, os.path.join(MODEL_DIR, f"{model_choice}_model_best"))
            
            try:
                with st.spinner("Extracting self-attention weights from final layer..."):
                    tokens, att_matrix = get_bert_attention(user_text, hf_attn_model_id)
                    
                # Format heatmaps
                # Standard seq length up to 128 (let's cut to actual tokens size to keep it clean)
                tokens_len = len(tokens)
                att_np = np.array(att_matrix)[:tokens_len, :tokens_len]
                
                # Plotly heatmap
                fig = px.imshow(
                    att_np,
                    labels=dict(x="Attended To Token", y="Attending Token", color="Attention Score"),
                    x=tokens,
                    y=tokens,
                    color_continuous_scale="Viridis",
                    title=f"Self-Attention Heatmap (Model: {model_choice.upper()}, Last Layer — HF Hub)"
                )
                fig.update_layout(width=700, height=600)
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.info(f"Could not compute attention heatmap: {e}")
                
        elif model_choice == "lstm":
            st.info("Visual explainability is not natively supported for the custom LSTM architecture. Select Logistic Regression or BERT to view graphs.")

# ==========================================
# TAB 2: Batch CSV Prediction
# ==========================================
with tab_batch:
    st.subheader("📁 Batch Text Classifier")
    st.markdown("Upload a CSV file containing texts to compute predictions in bulk.")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    
    if uploaded_file is not None:
        df_batch = pd.read_csv(uploaded_file)
        st.write("Preview Uploaded Data:")
        st.dataframe(df_batch.head(5))
        
        # Column Selector
        text_column = st.selectbox(
            "Select text column for analysis:", 
            options=df_batch.columns, 
            index=0
        )
        
        run_batch = st.button("Run Batch Inference")
        
        if run_batch:
            # 1. Load active model prediction pipeline
            model_exist = False
            if model_choice in ["lr", "nb"]:
                model_exist = os.path.exists(os.path.join(MODEL_DIR, f"{model_choice}_model.joblib"))
            elif model_choice == "lstm":
                model_exist = os.path.exists(os.path.join(MODEL_DIR, "lstm_model.pt"))
            elif model_choice in ["bert", "distilbert"]:
                model_exist = os.path.exists(os.path.join(MODEL_DIR, f"{model_choice}_model_best"))
                
            # HF Hub transformer models are always available
            if model_choice in ["bert", "distilbert"]:
                model_exist = True
            
            if not model_exist:
                st.error("Error: The selected model is not trained yet. Train it before running predictions.")
            else:
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                predictions = []
                confidences = []
                
                total_rows = len(df_batch)
                
                for idx, row in df_batch.iterrows():
                    text = str(row[text_column])
                    label, conf = predict_sentiment(text, model_choice)
                    
                    sentiment_str = "POSITIVE" if label == 1 else "NEGATIVE"
                    predictions.append(sentiment_str)
                    confidences.append(conf)
                    
                    # Update progress
                    progress = (idx + 1) / total_rows
                    progress_bar.progress(progress)
                    status_text.text(f"Processed row {idx+1}/{total_rows}...")
                    
                df_batch['predicted_sentiment'] = predictions
                df_batch['confidence_score'] = confidences
                
                st.success("Batch classification complete!")
                
                # Show results summary
                col_res1, col_res2 = st.columns([1, 1])
                with col_res1:
                    st.write("Predictions Output Preview:")
                    st.dataframe(df_batch[['predicted_sentiment', 'confidence_score'] + list(df_batch.columns[:-2])].head(10))
                with col_res2:
                    # Pie chart distribution
                    dist = df_batch['predicted_sentiment'].value_counts().reset_index()
                    dist.columns = ['Sentiment', 'Count']
                    fig_pie = px.pie(dist, values='Count', names='Sentiment', title='Predicted Class Distribution')
                    st.plotly_chart(fig_pie, use_container_width=True)
                    
                # Download CSV
                csv_data = df_batch.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Predictions CSV",
                    data=csv_data,
                    file_name="predictions_output.csv",
                    mime="text/csv"
                )

# ==========================================
# TAB 3: Metrics Dashboard
# ==========================================
with tab_metrics:
    st.subheader("📊 Metrics Performance Center")
    st.markdown("Review and compare performance metrics computed during the model evaluation stage.")
    
    comparison_file = os.path.join(REPORT_DIR, "model_comparison.json")
    
    if not os.path.exists(comparison_file):
        st.info("No model evaluation history found. Run evaluations on your models to compile comparison metrics.")
    else:
        with open(comparison_file, "r") as f:
            comp_data = json.load(f)
            
        df_comp = pd.DataFrame(comp_data).T
        st.write("### Model Performance Matrix")
        st.dataframe(df_comp.style.background_gradient(cmap="YlOrRd", axis=0))
        
        # Plotly comparison graph
        st.write("### F1-Score & Accuracy Comparisons")
        df_comp_reset = df_comp.reset_index().rename(columns={"index": "Model"})
        
        # Melt dataframe for multi-bar visualization
        df_melt = df_comp_reset.melt(id_vars="Model", value_vars=["accuracy", "f1_score"], var_name="Metric", value_name="Score")
        fig_bar = px.bar(
            df_melt, x="Model", y="Score", color="Metric", barmode="group",
            title="Comparison of Model Accuracy vs F1-score",
            color_discrete_sequence=["#FF4B4B", "#1F77B4"]
        )
        st.plotly_chart(fig_bar, use_container_width=True)
        
        st.markdown("---")
        
        # Displays saved confusion matrices and ROC curves
        st.subheader("📈 Diagnostic Plots")
        col_cm, col_roc = st.columns(2)
        
        with col_cm:
            st.markdown("#### Confusion Matrix")
            cm_img_path = os.path.join(REPORT_DIR, f"confusion_matrix_{model_choice}.png")
            if os.path.exists(cm_img_path):
                st.image(cm_img_path, caption=f"Confusion Matrix: {model_choice.upper()} Model")
            else:
                st.caption(f"No Confusion Matrix plot file found for {model_choice.upper()}. Please run evaluate.py for this model first.")
                
        with col_roc:
            st.markdown("#### ROC Curve")
            roc_img_path = os.path.join(REPORT_DIR, f"roc_curve_{model_choice}.png")
            if os.path.exists(roc_img_path):
                st.image(roc_img_path, caption=f"ROC Curve: {model_choice.upper()} Model")
            else:
                st.caption(f"No ROC curve plot file found for {model_choice.upper()}. Please run evaluate.py for this model first.")

# ==========================================
# TAB 4: t-SNE Embeddings Space
# ==========================================
with tab_tsne:
    st.subheader("🌀 High-Dimensional Text Representation Space")
    st.markdown("Visualize semantic clustering in 2D using t-SNE projection of text embeddings.")
    
    tsne_csv_path = os.path.join(REPORT_DIR, f"tsne_{model_choice}.csv")
    
    if not os.path.exists(tsne_csv_path):
        st.warning(f"No pre-computed t-SNE coordinate mapping found for {model_choice.upper()}. Please run explainability.py first.")
        st.info("Run command in workspace terminal:\n\n"
                f"`py src/explainability.py --model {model_choice}`")
    else:
        df_tsne = pd.read_csv(tsne_csv_path)
        
        # Mapping labels to classes
        df_tsne['Sentiment'] = df_tsne['label'].map({0: "NEGATIVE", 1: "POSITIVE"})
        
        fig_scatter = px.scatter(
            df_tsne, x="x", y="y", color="Sentiment",
            hover_data=["sentence"],
            title=f"t-SNE 2D Text Representation (Model: {model_choice.upper()})",
            color_discrete_map={"NEGATIVE": "#F44336", "POSITIVE": "#4CAF50"},
            opacity=0.7
        )
        fig_scatter.update_layout(
            width=1000, height=700,
            xaxis_title="t-SNE Dimension 1",
            yaxis_title="t-SNE Dimension 2",
            legend_title="True Label"
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
