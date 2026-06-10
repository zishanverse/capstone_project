import os
import argparse
import json
import joblib
import torch
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

from preprocessing import TextPreprocessor, TFIDFPreprocessor, tokenize_and_numericalize
from dataset import load_custom_data
from train_lstm import LSTMSentimentClassifier
from transformers import AutoTokenizer, AutoModelForSequenceClassification

def get_lr_feature_importance(model_path, tfidf_path, top_k=20):
    """
    Extracts the most positive and negative coefficients from Logistic Regression.
    """
    if not os.path.exists(model_path) or not os.path.exists(tfidf_path):
        raise FileNotFoundError("LR Model or TF-IDF Vectorizer not found.")
        
    model = joblib.load(model_path)
    tfidf = joblib.load(tfidf_path)
    
    feature_names = np.array(tfidf.get_feature_names_out())
    coef = model.coef_[0]
    
    # Sort coefficients
    sorted_idx = np.argsort(coef)
    
    top_negative_idx = sorted_idx[:top_k]
    top_positive_idx = sorted_idx[-top_k:][::-1]
    
    importance = {
        "positive": [{"word": str(feature_names[i]), "coefficient": float(coef[i])} for i in top_positive_idx],
        "negative": [{"word": str(feature_names[i]), "coefficient": float(coef[i])} for i in top_negative_idx]
    }
    return importance

def get_bert_attention(text, model_dir, max_length=128):
    """
    Computes averaged attention weights from the final layer of BERT/DistilBERT.
    Returns: (tokens, attention_matrix)
    
    model_dir can be either:
    - A local directory path to a saved model
    - A HuggingFace Hub model ID (e.g. 'distilbert-base-uncased-finetuned-sst-2-english')
    """
    # Check if model_dir is a HF Hub ID (contains '/' or is a known HF model ID)
    # or if it's a local path that doesn't exist
    is_local_path = os.path.exists(model_dir)
    if is_local_path:
        model_id = model_dir
    else:
        # Either a HF Hub ID passed directly, or a missing local path — treat as HF ID
        model_id = model_dir
        
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, output_attentions=True)
    model.eval()
    
    inputs = tokenizer(text, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
    
    with torch.no_grad():
        outputs = model(**inputs)
        
    # outputs.attentions is a tuple of shape (num_layers, batch_size, num_heads, sequence_length, sequence_length)
    attentions = outputs.attentions
    
    # Get final layer attentions (shape: [batch_size, num_heads, sequence_length, sequence_length])
    final_layer_att = attentions[-1][0] # Drop batch dim, shape: [num_heads, seq_len, seq_len]
    
    # Average across heads
    avg_attention = final_layer_att.mean(dim=0).cpu().numpy() # Shape: [seq_len, seq_len]
    
    return tokens, avg_attention.tolist()

def generate_tsne_data(model_type, data_path=None, model_dir="models", report_dir="reports", max_samples=300):
    """
    Generates t-SNE coordinate mappings for test set embeddings and saves it to a CSV file.
    """
    print(f"Generating t-SNE coordinates for {model_type}...")
    data = load_custom_data(data_path=data_path)
    df_test = data['test']
    
    # Limit samples for speed
    df_sub = df_test.head(max_samples).copy()
    y_labels = df_sub['label'].values
    sentences = df_sub['sentence'].values
    
    embeddings = None
    
    if model_type in ["lr", "nb"]:
        vec_path = os.path.join(model_dir, "tfidf_vectorizer.joblib")
        if not os.path.exists(vec_path):
            raise FileNotFoundError("TF-IDF Vectorizer file not found.")
        tfidf = joblib.load(vec_path)
        
        preprocessor = TextPreprocessor()
        clean_sentences = preprocessor.transform(sentences)
        embeddings = tfidf.transform(clean_sentences).toarray()
        
    elif model_type == "lstm":
        vocab_path = os.path.join(model_dir, "lstm_vocab.json")
        model_path = os.path.join(model_dir, "lstm_model.pt")
        
        if not os.path.exists(vocab_path) or not os.path.exists(model_path):
            raise FileNotFoundError("Vocab or LSTM checkpoint not found.")
            
        with open(vocab_path, "r") as f:
            vocab = json.load(f)
            
        checkpoint = torch.load(model_path, map_location=torch.device('cpu'), weights_only=False)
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
        
        # Modify forward pass of LSTM to return representations before linear classifier
        # We'll extract hn features directly
        preprocessor = TextPreprocessor()
        clean_sentences = preprocessor.transform(sentences)
        sequences = tokenize_and_numericalize(clean_sentences, vocab, max_length=128)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        sequences_tensor = torch.tensor(sequences, dtype=torch.long).to(device)
        
        emb_list = []
        with torch.no_grad():
            for i in range(0, len(sequences), 32):
                batch_x = sequences_tensor[i:i+32]
                embedded = model.embedding(batch_x)
                lstm_out, (hn, cn) = model.lstm(embedded)
                # Concatenate top-layer forward and backward hidden states
                feat = torch.cat((hn[-2, :, :], hn[-1, :, :]), dim=1)
                emb_list.append(feat.cpu().numpy())
        embeddings = np.concatenate(emb_list, axis=0)
        
    elif model_type in ["bert", "distilbert"]:
        model_save_dir = os.path.join(model_dir, f"{model_type}_model_best")
        if not os.path.exists(model_save_dir):
            raise FileNotFoundError(f"Model path not found: {model_save_dir}")
            
        tokenizer = AutoTokenizer.from_pretrained(model_save_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_save_dir, output_hidden_states=True)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()
        
        emb_list = []
        batch_size = 16
        for i in range(0, len(sentences), batch_size):
            batch_texts = list(sentences[i:i+batch_size])
            inputs = tokenizer(batch_texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)
                # Extract last hidden state for [CLS] token
                # DistilBERT outputs.hidden_states is a tuple of (layer_outputs)
                # Last layer output: shape (batch_size, sequence_length, hidden_dim)
                last_hidden = outputs.hidden_states[-1]
                cls_embeddings = last_hidden[:, 0, :].cpu().numpy() # Get CLS token embedding
                emb_list.append(cls_embeddings)
        embeddings = np.concatenate(emb_list, axis=0)
        
    if embeddings is None:
        raise ValueError("Could not extract embeddings.")
        
    # Fit t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, max_samples - 1))
    tsne_coords = tsne.fit_transform(embeddings)
    
    # Save coordinates
    df_coords = pd.DataFrame({
        "x": tsne_coords[:, 0],
        "y": tsne_coords[:, 1],
        "label": y_labels,
        "sentence": sentences
    })
    
    os.makedirs(report_dir, exist_ok=True)
    coords_path = os.path.join(report_dir, f"tsne_{model_type}.csv")
    df_coords.to_csv(coords_path, index=False)
    print(f"t-SNE data saved to {coords_path}")
    return coords_path

def parse_args():
    parser = argparse.ArgumentParser(description="Generate explainability data")
    parser.add_argument("--model", type=str, default="lr", choices=["lr", "nb", "lstm", "bert", "distilbert"], help="Model type")
    parser.add_argument("--data_path", type=str, default=None, help="Dataset path")
    parser.add_argument("--model_dir", type=str, default="models", help="Models directory")
    parser.add_argument("--report_dir", type=str, default="reports", help="Reports directory")
    parser.add_argument("--tsne_only", action="store_true", help="Generate t-SNE coordinates only")
    return parser.parse_args()

def main():
    args = parse_args()
    if args.tsne_only or args.model in ["lstm", "bert", "distilbert"]:
        generate_tsne_data(
            args.model, 
            data_path=args.data_path, 
            model_dir=args.model_dir, 
            report_dir=args.report_dir
        )
    elif args.model == "lr":
        model_path = os.path.join(args.model_dir, "lr_model.joblib")
        tfidf_path = os.path.join(args.model_dir, "tfidf_vectorizer.joblib")
        importance = get_lr_feature_importance(model_path, tfidf_path)
        
        # Save feature importance
        imp_path = os.path.join(args.report_dir, "lr_feature_importance.json")
        with open(imp_path, "w") as f:
            json.dump(importance, f, indent=4)
        print(f"Feature importance saved to {imp_path}")
        
        # Also generate t-SNE for lr
        generate_tsne_data(
            args.model, 
            data_path=args.data_path, 
            model_dir=args.model_dir, 
            report_dir=args.report_dir
        )

if __name__ == "__main__":
    main()
