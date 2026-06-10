import os
import argparse
import json
import torch
import numpy as np
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    TrainingArguments, 
    Trainer,
    TrainerCallback
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from dataset import load_custom_data, BERTDataset

class LogSavingCallback(TrainerCallback):
    """
    A custom callback to save the trainer log history to reports dir
    """
    def __init__(self, report_dir):
        self.report_dir = report_dir

    def on_train_end(self, args, state, control, **kwargs):
        log_history_path = os.path.join(self.report_dir, "bert_training_log.json")
        with open(log_history_path, "w") as f:
            json.dump(state.log_history, f, indent=4)
        print(f"Trainer log history saved to {log_history_path}")

def parse_args():
    parser = argparse.ArgumentParser(description="Finetune BERT/DistilBERT Sequence Classifier")
    parser.add_argument("--model", type=str, default="distilbert", choices=["bert", "distilbert"], help="Model type to train")
    parser.add_argument("--data_path", type=str, default=None, help="Path to local data. Defaults to SST-2.")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--max_length", type=int, default=128, help="Max sequence length")
    parser.add_argument("--output_dir", type=str, default="models", help="Directory to save models")
    parser.add_argument("--report_dir", type=str, default="reports", help="Directory to save metric reports")
    return parser.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.report_dir, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Choose model name
    MODEL_NAME = "distilbert-base-uncased" if args.model == "distilbert" else "bert-base-uncased"
    model_save_dir = os.path.join(args.output_dir, f"{args.model}_model_best")
    
    # 2. Load dataset
    print("Loading dataset...")
    data = load_custom_data(data_path=args.data_path)
    df_train = data['train']
    df_val = data['validation']
    df_test = data['test']
    
    # Class mappings
    unique_labels = sorted(df_train['label'].unique())
    num_labels = len(unique_labels)
    id2label = {i: str(label) for i, label in enumerate(unique_labels)}
    label2id = {str(label): i for i, label in enumerate(unique_labels)}
    print(f"Classes found ({num_labels}): {unique_labels}")
    
    # 3. Load Tokenizer & Tokenize
    print(f"Loading tokenizer: {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    print("Tokenizing datasets...")
    train_encodings = tokenizer(list(df_train['sentence']), truncation=True, padding="max_length", max_length=args.max_length)
    val_encodings = tokenizer(list(df_val['sentence']), truncation=True, padding="max_length", max_length=args.max_length)
    test_encodings = tokenizer(list(df_test['sentence']), truncation=True, padding="max_length", max_length=args.max_length)
    
    train_dataset = BERTDataset(train_encodings, df_train['label'].values)
    val_dataset = BERTDataset(val_encodings, df_val['label'].values)
    test_dataset = BERTDataset(test_encodings, df_test['label'].values)
    
    # 4. Load Model
    print(f"Loading pretrained model: {MODEL_NAME}...")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, 
        num_labels=num_labels, 
        id2label=id2label, 
        label2id=label2id
    )
    
    # 5. Compute Metrics
    def compute_metrics(p):
        predictions = np.argmax(p.predictions, axis=1)
        accuracy = accuracy_score(p.label_ids, predictions)
        
        avg_type = 'weighted' if num_labels > 2 else 'binary'
        precision, recall, f1, _ = precision_recall_fscore_support(p.label_ids, predictions, average=avg_type)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
        
    # 6. Training Arguments
    training_args = TrainingArguments(
        output_dir=f"./outputs/{args.model}_model_temp",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to="none",
        logging_dir=f"./logs/{args.model}_logs",
        logging_steps=50,
        disable_tqdm=False
    )
    
    # 7. Trainer setup
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[LogSavingCallback(args.report_dir)]
    )
    
    # 8. Train & Save
    print("Finetuning model...")
    trainer.train()
    
    print(f"Saving best model and tokenizer to {model_save_dir}...")
    trainer.save_model(model_save_dir)
    tokenizer.save_pretrained(model_save_dir)
    
    # 9. Evaluate on Test set
    print("Evaluating model on test set...")
    test_results = trainer.evaluate(test_dataset)
    print(f"Test Set Evaluation Results: {test_results}")
    
    metrics_path = os.path.join(args.report_dir, f"{args.model}_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(test_results, f, indent=4)
        
    print(f"BERT training complete. Test metrics saved to {metrics_path}")

if __name__ == "__main__":
    main()
