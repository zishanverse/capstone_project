import os
import argparse
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
try:
    from gensim.models import Word2Vec
    HAS_GENSIM = True
except ImportError:
    HAS_GENSIM = False
    print("Warning: gensim package is not installed. Will train custom PyTorch embeddings from scratch without pretraining Word2Vec.")

from preprocessing import TextPreprocessor, build_vocab, tokenize_and_numericalize
from dataset import load_custom_data, LSTMDataset

# Bidirectional LSTM Classifier
class LSTMSentimentClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes, num_layers=2, dropout=0.5, embedding_weights=None):
        super(LSTMSentimentClassifier, self).__init__()
        
        if embedding_weights is not None:
            self.embedding = nn.Embedding.from_pretrained(torch.FloatTensor(embedding_weights), freeze=False)
        else:
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
            
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x shape: [batch_size, seq_length]
        embedded = self.embedding(x)  # [batch_size, seq_length, embedding_dim]
        embedded = self.dropout(embedded)
        
        # lstm_out shape: [batch_size, seq_length, hidden_dim * 2]
        # hn shape: [num_layers * 2, batch_size, hidden_dim]
        lstm_out, (hn, cn) = self.lstm(embedded)
        
        # Concatenate final forward and backward hidden states from the top layer
        # hn[-2, :, :] is last layer forward, hn[-1, :, :] is last layer backward
        feat = torch.cat((hn[-2, :, :], hn[-1, :, :]), dim=1) # [batch_size, hidden_dim * 2]
        
        logits = self.fc(self.dropout(feat))  # [batch_size, num_classes]
        return logits

def parse_args():
    parser = argparse.ArgumentParser(description="Train PyTorch BiLSTM NLP Model")
    parser.add_argument("--data_path", type=str, default=None, help="Path to local data. Defaults to SST-2.")
    parser.add_argument("--embedding_dim", type=int, default=128, help="Embedding dimension for Word2Vec")
    parser.add_argument("--hidden_dim", type=int, default=128, help="Hidden states dimension for LSTM")
    parser.add_argument("--num_layers", type=int, default=2, help="Number of LSTM layers")
    parser.add_argument("--dropout", type=float, default=0.5, help="Dropout probability")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--max_length", type=int, default=128, help="Max sequence length")
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience")
    parser.add_argument("--output_dir", type=str, default="models", help="Directory to save models")
    parser.add_argument("--report_dir", type=str, default="reports", help="Directory to save metric reports")
    return parser.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.report_dir, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Load Data
    print("Loading dataset...")
    data = load_custom_data(data_path=args.data_path)
    df_train = data['train']
    df_val = data['validation']
    df_test = data['test']
    
    # Check num_classes
    unique_labels = sorted(df_train['label'].unique())
    num_classes = len(unique_labels)
    print(f"Number of classes: {num_classes}")
    
    # 2. Preprocess Texts
    print("Cleaning texts...")
    preprocessor = TextPreprocessor()
    train_cleaned = preprocessor.transform(df_train['sentence'])
    val_cleaned = preprocessor.transform(df_val['sentence'])
    test_cleaned = preprocessor.transform(df_test['sentence'])
    
    # 3. Build Vocabulary
    print("Building vocabulary...")
    vocab = build_vocab(train_cleaned, max_vocab_size=15000, min_freq=1)
    vocab_size = len(vocab)
    print(f"Vocabulary size: {vocab_size}")
    
    # Save vocabulary
    vocab_path = os.path.join(args.output_dir, "lstm_vocab.json")
    with open(vocab_path, "w") as f:
        json.dump(vocab, f, indent=4)
        
    # 4. Train Word2Vec (Optional)
    embedding_matrix = None
    if HAS_GENSIM:
        print(f"Training Word2Vec embeddings (dim={args.embedding_dim})...")
        try:
            tokenized_train_corpus = [text.split() for text in train_cleaned]
            w2v_model = Word2Vec(
                sentences=tokenized_train_corpus,
                vector_size=args.embedding_dim,
                window=5,
                min_count=1,
                workers=4,
                epochs=10
            )
            w2v_path = os.path.join(args.output_dir, "word2vec.model")
            w2v_model.save(w2v_path)
            print(f"Word2Vec embeddings saved to {w2v_path}")
            
            # Create Embedding Weight Matrix from Word2Vec
            embedding_matrix = np.random.uniform(-0.25, 0.25, (vocab_size, args.embedding_dim))
            # Fill padding token index 0 with zeros
            embedding_matrix[0] = np.zeros(args.embedding_dim)
            
            words_in_w2v = 0
            for word, idx in vocab.items():
                if word in w2v_model.wv:
                    embedding_matrix[idx] = w2v_model.wv[word]
                    words_in_w2v += 1
            print(f"Initialized {words_in_w2v} / {vocab_size} vocabulary tokens with Word2Vec weights.")
        except Exception as e:
            print(f"Warning: Failed to train/apply Word2Vec embeddings: {e}. Falling back to default embeddings.")
            embedding_matrix = None
    else:
        print("Using standard PyTorch embedding layer initialized randomly.")
    
    # 5. Tokenize and Numericalize
    print("Tokenizing datasets...")
    X_train = tokenize_and_numericalize(train_cleaned, vocab, args.max_length)
    X_val = tokenize_and_numericalize(val_cleaned, vocab, args.max_length)
    X_test = tokenize_and_numericalize(test_cleaned, vocab, args.max_length)
    
    y_train = df_train['label'].values
    y_val = df_val['label'].values
    y_test = df_test['label'].values
    
    # 6. PyTorch DataLoaders
    train_dataset = LSTMDataset(X_train, y_train)
    val_dataset = LSTMDataset(X_val, y_val)
    test_dataset = LSTMDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # 7. Model Initialization
    model = LSTMSentimentClassifier(
        vocab_size=vocab_size,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_classes=num_classes,
        num_layers=args.num_layers,
        dropout=args.dropout,
        embedding_weights=embedding_matrix
    ).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1)
    
    # 8. Training Loop
    print("\nStarting LSTM training...")
    best_val_loss = float('inf')
    epochs_no_improve = 0
    
    model_save_path = os.path.join(args.output_dir, "lstm_model.pt")
    
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device, dtype=torch.long)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * batch_x.size(0)
            preds = torch.argmax(outputs, dim=1)
            correct_train += (preds == batch_y).sum().item()
            total_train += batch_x.size(0)
            
        epoch_train_loss = train_loss / total_train
        epoch_train_acc = correct_train / total_train
        
        # Validation epoch
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device, dtype=torch.long)
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                
                val_loss += loss.item() * batch_x.size(0)
                preds = torch.argmax(outputs, dim=1)
                correct_val += (preds == batch_y).sum().item()
                total_val += batch_x.size(0)
                
        epoch_val_loss = val_loss / total_val
        epoch_val_acc = correct_val / total_val
        
        scheduler.step(epoch_val_loss)
        
        print(f"Epoch {epoch+1}/{args.epochs} - "
              f"Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.4f} | "
              f"Val Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_acc:.4f}")
              
        # Early Stopping check
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            epochs_no_improve = 0
            # Save checkpoints
            torch.save({
                'model_state_dict': model.state_dict(),
                'hyperparameters': {
                    'vocab_size': vocab_size,
                    'embedding_dim': args.embedding_dim,
                    'hidden_dim': args.hidden_dim,
                    'num_classes': num_classes,
                    'num_layers': args.num_layers,
                    'dropout': args.dropout
                }
            }, model_save_path)
            print(f"Saved new best model checkpoint to {model_save_path}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"Early stopping triggered after {epoch+1} epochs.")
                break
                
    # 9. Test set evaluation
    print("\nEvaluating best model on test set...")
    checkpoint = torch.load(model_save_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    test_loss = 0.0
    correct_test = 0
    total_test = 0
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device, dtype=torch.long)
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            test_loss += loss.item() * batch_x.size(0)
            preds = torch.argmax(outputs, dim=1)
            correct_test += (preds == batch_y).sum().item()
            total_test += batch_x.size(0)
            
    print(f"Test Accuracy: {correct_test / total_test:.4f}")
    
    # Save summary stats
    metrics_path = os.path.join(args.report_dir, "lstm_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump({
            "test_accuracy": float(correct_test / total_test),
            "best_validation_loss": float(best_val_loss)
        }, f, indent=4)
        
    print(f"LSTM training complete. Metrics saved to {metrics_path}")

if __name__ == "__main__":
    main()
