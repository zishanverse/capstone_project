import os
import argparse
import json
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

from preprocessing import TextPreprocessor, TFIDFPreprocessor
from dataset import load_custom_data

def parse_args():
    parser = argparse.ArgumentParser(description="Train Baseline NLP Models (Logistic Regression / Naive Bayes)")
    parser.add_argument("--model", type=str, default="both", choices=["lr", "nb", "both"], help="Model type to train")
    parser.add_argument("--data_path", type=str, default=None, help="Path to local data (csv/json/zip). Defaults to SST-2.")
    parser.add_argument("--max_features", type=int, default=10000, help="Max features for TF-IDF Vectorizer")
    parser.add_argument("--lr_c", type=float, default=1.0, help="C parameter for Logistic Regression")
    parser.add_argument("--nb_alpha", type=float, default=1.0, help="Alpha parameter for Naive Bayes")
    parser.add_argument("--output_dir", type=str, default="models", help="Directory to save models")
    parser.add_argument("--report_dir", type=str, default="reports", help="Directory to save metric reports")
    return parser.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.report_dir, exist_ok=True)
    
    # 1. Load Data
    print("Loading datasets...")
    data = load_custom_data(data_path=args.data_path)
    df_train = data['train']
    df_val = data['validation']
    df_test = data['test']
    
    # 2. Preprocess Data
    print("Cleaning text data...")
    preprocessor = TextPreprocessor()
    df_train['clean_sentence'] = preprocessor.transform(df_train['sentence'])
    df_val['clean_sentence'] = preprocessor.transform(df_val['sentence'])
    df_test['clean_sentence'] = preprocessor.transform(df_test['sentence'])
    
    # 3. TF-IDF Vectorization
    print(f"Fitting TF-IDF Vectorizer (max_features={args.max_features})...")
    tfidf = TFIDFPreprocessor(max_features=args.max_features)
    X_train = tfidf.fit_transform(df_train['clean_sentence'])
    X_val = tfidf.transform(df_val['clean_sentence'])
    X_test = tfidf.transform(df_test['clean_sentence'])
    
    y_train = df_train['label'].values
    y_val = df_val['label'].values
    y_test = df_test['label'].values
    
    # Save the TF-IDF Vectorizer
    vectorizer_path = os.path.join(args.output_dir, "tfidf_vectorizer.joblib")
    tfidf.save(vectorizer_path)
    
    models_to_train = []
    if args.model == "lr" or args.model == "both":
        models_to_train.append(("lr", LogisticRegression(C=args.lr_c, max_iter=1000, random_state=42)))
    if args.model == "nb" or args.model == "both":
        models_to_train.append(("nb", MultinomialNB(alpha=args.nb_alpha)))
        
    metrics = {}
    
    for model_name, model in models_to_train:
        print(f"\n--- Training {model_name.upper()} Model ---")
        model.fit(X_train, y_train)
        
        # Save model
        model_path = os.path.join(args.output_dir, f"{model_name}_model.joblib")
        joblib.dump(model, model_path)
        print(f"Model saved to {model_path}")
        
        # Evaluate on Validation
        y_val_pred = model.predict(X_val)
        val_acc = accuracy_score(y_val, y_val_pred)
        print(f"Validation Accuracy: {val_acc:.4f}")
        
        # Evaluate on Test
        y_test_pred = model.predict(X_test)
        test_acc = accuracy_score(y_test, y_test_pred)
        print(f"Test Accuracy: {test_acc:.4f}")
        print("Test Classification Report:")
        print(classification_report(y_test, y_test_pred))
        
        metrics[model_name] = {
            "validation_accuracy": float(val_acc),
            "test_accuracy": float(test_acc),
            "hyperparameters": {
                "C": args.lr_c if model_name == "lr" else None,
                "alpha": args.nb_alpha if model_name == "nb" else None
            }
        }
        
    # Write metrics to report
    metrics_path = os.path.join(args.report_dir, "baseline_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"\nTraining complete. Metrics saved to {metrics_path}")

if __name__ == "__main__":
    main()
