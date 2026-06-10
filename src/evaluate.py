import os
import argparse
import json
import joblib
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_curve, auc
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from preprocessing import TextPreprocessor, TFIDFPreprocessor, tokenize_and_numericalize
from dataset import load_custom_data
from train_lstm import LSTMSentimentClassifier

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Trained NLP Models (LR, NB, LSTM, BERT/DistilBERT)")
    parser.add_argument("--model", type=str, required=True, choices=["lr", "nb", "lstm", "bert", "distilbert"], help="Model type to evaluate")
    parser.add_argument("--data_path", type=str, default=None, help="Path to local data. Defaults to SST-2.")
    parser.add_argument("--model_dir", type=str, default="models", help="Directory where models are saved")
    parser.add_argument("--report_dir", type=str, default="reports", help="Directory to save reports & plots")
    return parser.parse_args()

def plot_confusion_matrix(y_true, y_pred, classes, filepath):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()
    print(f"Confusion Matrix saved to {filepath}")

def plot_roc_curve(y_true, y_probs, filepath):
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()
    print(f"ROC Curve saved to {filepath}")

def update_model_comparison(report_dir, model_name, metrics):
    comparison_file = os.path.join(report_dir, "model_comparison.json")
    data = {}
    if os.path.exists(comparison_file):
        try:
            with open(comparison_file, "r") as f:
                data = json.load(f)
        except Exception:
            data = {}
            
    data[model_name] = metrics
    
    with open(comparison_file, "w") as f:
        json.dump(data, f, indent=4)
    print(f"Updated comparison table in {comparison_file}")

def main():
    args = parse_args()
    os.makedirs(args.report_dir, exist_ok=True)
    
    # 1. Load Data
    print("Loading data...")
    data = load_custom_data(data_path=args.data_path)
    df_test = data['test']
    
    y_test = df_test['label'].values
    unique_labels = sorted(list(set(y_test)))
    num_classes = len(unique_labels)
    classes_str = [str(x) for x in unique_labels]
    
    y_pred = []
    y_probs = [] # Probabilities of the positive class (or all classes)
    
    # 2. Model Specific Prediction
    if args.model in ["lr", "nb"]:
        # Load Vectorizer and Model
        vec_path = os.path.join(args.model_dir, "tfidf_vectorizer.joblib")
        model_path = os.path.join(args.model_dir, f"{args.model}_model.joblib")
        
        if not os.path.exists(vec_path) or not os.path.exists(model_path):
            raise FileNotFoundError(f"Model or Vectorizer file not found in {args.model_dir}. Please train first.")
            
        tfidf = TFIDFPreprocessor.load(vec_path)
        model = joblib.load(model_path)
        
        # Preprocess and vectorize
        preprocessor = TextPreprocessor()
        clean_sentences = preprocessor.transform(df_test['sentence'])
        X_test = tfidf.transform(clean_sentences)
        
        y_pred = model.predict(X_test)
        if hasattr(model, "predict_proba"):
            y_probs = model.predict_proba(X_test)
            # Binary classification probabilities
            if num_classes == 2:
                y_probs = y_probs[:, 1]
                
    elif args.model == "lstm":
        # Load Vocab and PyTorch LSTM model
        vocab_path = os.path.join(args.model_dir, "lstm_vocab.json")
        model_path = os.path.join(args.model_dir, "lstm_model.pt")
        
        if not os.path.exists(vocab_path) or not os.path.exists(model_path):
            raise FileNotFoundError(f"Vocab or LSTM checkpoint file not found. Please train LSTM model first.")
            
        with open(vocab_path, "r") as f:
            vocab = json.load(f)
            
        checkpoint = torch.load(model_path, map_location=torch.device('cpu'), weights_only=False)
        hp = checkpoint['hyperparameters']
        
        # Initialize and load model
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
        
        # Preprocess and numericalize
        preprocessor = TextPreprocessor()
        clean_sentences = preprocessor.transform(df_test['sentence'])
        sequences = tokenize_and_numericalize(clean_sentences, vocab, max_length=128)
        
        # Predict
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        sequences_tensor = torch.tensor(sequences, dtype=torch.long).to(device)
        
        with torch.no_grad():
            outputs = model(sequences_tensor)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            y_pred = np.argmax(probs, axis=1)
            
            if num_classes == 2:
                y_probs = probs[:, 1]
            else:
                y_probs = probs
                
    elif args.model in ["bert", "distilbert"]:
        model_save_dir = os.path.join(args.model_dir, f"{args.model}_model_best")
        if not os.path.exists(model_save_dir):
            raise FileNotFoundError(f"Finetuned model dir not found: {model_save_dir}. Please train BERT model first.")
            
        tokenizer = AutoTokenizer.from_pretrained(model_save_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_save_dir)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()
        
        # Run inference in batches to prevent memory errors
        batch_size = 32
        all_logits = []
        
        sentences = list(df_test['sentence'])
        for i in range(0, len(sentences), batch_size):
            batch_texts = sentences[i:i+batch_size]
            inputs = tokenizer(batch_texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)
                all_logits.append(outputs.logits.cpu().numpy())
                
        logits = np.concatenate(all_logits, axis=0)
        # Apply Softmax to get probabilities
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        
        y_pred = np.argmax(probs, axis=1)
        if num_classes == 2:
            y_probs = probs[:, 1]
        else:
            y_probs = probs
            
    # 3. Compute Metrics
    accuracy = accuracy_score(y_test, y_pred)
    avg_type = 'weighted' if num_classes > 2 else 'binary'
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average=avg_type)
    
    print(f"\nEvaluation Results for {args.model.upper()}:")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    
    # 4. Generate Visualizations
    cm_path = os.path.join(args.report_dir, f"confusion_matrix_{args.model}.png")
    plot_confusion_matrix(y_test, y_pred, classes_str, cm_path)
    
    if num_classes == 2 and len(y_probs) > 0:
        roc_path = os.path.join(args.report_dir, f"roc_curve_{args.model}.png")
        plot_roc_curve(y_test, y_probs, roc_path)
        
    # 5. Save Summary & Comparison
    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1)
    }
    
    # Save model specific metrics file
    metrics_path = os.path.join(args.report_dir, f"metrics_{args.model}.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)
        
    # Update model comparison master registry
    update_model_comparison(args.report_dir, args.model, metrics)
    
if __name__ == "__main__":
    main()
