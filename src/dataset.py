import os
import glob
import zipfile
import pandas as pd
import torch
from torch.utils.data import Dataset
from datasets import load_dataset, Dataset as HFDataset, DatasetDict

def load_custom_data(data_path=None, test_size=0.2, val_size=0.1, random_state=42):
    """
    Loads dataset from a local CSV, JSON, ZIP file, or defaults to HuggingFace SST-2.
    Returns a dictionary of Pandas DataFrames: {'train': df_train, 'validation': df_val, 'test': df_test}
    """
    df = None
    
    # Proactively check standard local paths if no path is specified
    if data_path is None:
        possible_paths = [
            'data/IMDB Dataset.csv',
            '../data/IMDB Dataset.csv',
            'data/labeled_data.csv',
            '../data/labeled_data.csv'
        ]
        for p in possible_paths:
            if os.path.exists(p):
                data_path = p
                break
                
    # Check if a zip or data file exists locally or if a path is specified
    if data_path and os.path.exists(data_path):
        if os.path.isdir(data_path):
            # Try to find files in directory
            for ext in ['csv', 'json', 'txt']:
                files = glob.glob(os.path.join(data_path, f'**/*.{ext}'), recursive=True)
                if files:
                    data_path = files[0]
                    break
        
        # Handle ZIP file
        if data_path.endswith('.zip'):
            print(f"Extracting local ZIP file: {data_path}...")
            extract_dir = os.path.join(os.path.dirname(data_path), 'temp_extracted')
            with zipfile.ZipFile(data_path, 'r') as zip_ref:
                zip_ref.extractall(extract_dir)
            # Find the first data file inside
            for ext in ['csv', 'json', 'txt']:
                files = glob.glob(os.path.join(extract_dir, f'**/*.{ext}'), recursive=True)
                if files:
                    data_path = files[0]
                    break
                    
        # Load the file based on extension
        print(f"Loading data file: {data_path}...")
        if data_path.endswith('.csv'):
            df = pd.read_csv(data_path)
        elif data_path.endswith('.json'):
            try:
                df = pd.read_json(data_path, lines=True)
            except ValueError:
                df = pd.read_json(data_path)
        elif data_path.endswith('.txt'):
            df = pd.read_csv(data_path, sep='\n', header=None, names=['sentence'])
            df['label'] = 0  # Dummy label if not present

    # If no local data loaded, download from HuggingFace SST-2
    if df is None:
        print("No local dataset loaded. Downloading SST-2 dataset from HuggingFace...")
        hf_dataset = load_dataset("stanfordnlp/sst2")
        
        # Convert HF DatasetDict to pandas DataFrames
        dfs = {}
        for split in hf_dataset.keys():
            split_df = hf_dataset[split].to_pandas()
            # Rename 'sentence' column if it is different (sst2 has 'sentence' and 'label')
            if 'sentence' not in split_df.columns and 'text' in split_df.columns:
                split_df = split_df.rename(columns={'text': 'sentence'})
            # Ensure index or id column exists
            dfs[split] = split_df[['sentence', 'label']]
        
        # SST-2 test split does not have true labels (all -1), so we use validation as test
        # and split train to get train and validation. Let's restructure to have train, val, and test.
        if 'test' in dfs and (dfs['test']['label'] == -1).all():
            print("SST-2 test set has hidden labels. Repartitioning Train and Validation...")
            # We will treat original validation as test set, and split train into train + validation
            df_train_full = dfs['train']
            df_test = dfs['validation']
            
            # Split train_full into train and val
            df_train = df_train_full.sample(frac=1-val_size, random_state=random_state)
            df_val = df_train_full.drop(df_train.index)
            
            return {
                'train': df_train.reset_index(drop=True),
                'validation': df_val.reset_index(drop=True),
                'test': df_test.reset_index(drop=True)
            }
        return dfs

    # For custom datasets, standardize column names
    text_col = next((col for col in ['sentence', 'text', 'review', 'tweet'] if col in df.columns), None)
    label_col = next((col for col in ['label', 'sentiment', 'category'] if col in df.columns), None)

    if not text_col:
        raise ValueError(f"Could not identify a text column in custom dataset columns: {list(df.columns)}")
        
    df = df.rename(columns={text_col: 'sentence'})
    if label_col:
        df = df.rename(columns={label_col: 'label'})
    else:
        df['label'] = 0  # Dummy label if missing
        
    # Map labels to integers if they are strings
    if not pd.api.types.is_integer_dtype(df['label']):
        unique_labels = df['label'].unique()
        label_map = {lbl: i for i, lbl in enumerate(sorted(unique_labels))}
        df['label'] = df['label'].map(label_map)
        print(f"Mapped categorical labels to integers: {label_map}")

    # Split custom dataset into train, validation, and test
    df_train = df.sample(frac=1 - test_size - val_size, random_state=random_state)
    df_temp = df.drop(df_train.index)
    
    val_ratio = val_size / (test_size + val_size)
    df_val = df_temp.sample(frac=val_ratio, random_state=random_state)
    df_test = df_temp.drop(df_val.index)

    return {
        'train': df_train.reset_index(drop=True),
        'validation': df_val.reset_index(drop=True),
        'test': df_test.reset_index(drop=True)
    }


class LSTMDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = torch.tensor(sequences, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


class BERTDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = self.labels[idx]
        return item
