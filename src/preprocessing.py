import os
import re
import string
import joblib
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Automatically download NLTK resources if not present
def download_nltk_resources():
    resources = ['punkt', 'punkt_tab', 'stopwords', 'wordnet']
    for resource in resources:
        try:
            if resource == 'punkt':
                nltk.data.find('tokenizers/punkt')
            elif resource == 'punkt_tab':
                nltk.data.find('tokenizers/punkt_tab')
            else:
                nltk.data.find(f'corpora/{resource}')
        except LookupError:
            print(f"Downloading NLTK resource: {resource}...")
            nltk.download(resource, quiet=True)

download_nltk_resources()

class TextPreprocessor:
    def __init__(self, lowercase=True, remove_punctuation=True, remove_stopwords=True, lemmatize=True):
        self.lowercase = lowercase
        self.remove_punctuation = remove_punctuation
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        
        try:
            self.stop_words = set(stopwords.words('english'))
        except Exception:
            self.stop_words = set()
            
        self.lemmatizer = WordNetLemmatizer()

    def clean_text(self, text):
        if not isinstance(text, str):
            return ""
            
        # Lowercase
        if self.lowercase:
            text = text.lower()
            
        # Remove HTML tags / XML
        text = re.sub(r'<[^>]+>', ' ', text)
        
        # Remove punctuation
        if self.remove_punctuation:
            text = text.translate(str.maketrans('', '', string.punctuation))
            
        # Tokenize
        tokens = word_tokenize(text)
        
        # Filter stop words and lemmatize
        cleaned_tokens = []
        for token in tokens:
            if self.remove_stopwords and token in self.stop_words:
                continue
            if self.lemmatize:
                token = self.lemmatizer.lemmatize(token)
            cleaned_tokens.append(token)
            
        return " ".join(cleaned_tokens)

    def transform(self, texts):
        return [self.clean_text(text) for text in texts]


class TFIDFPreprocessor:
    def __init__(self, max_features=10000, ngram_range=(1, 2)):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)

    def fit(self, texts):
        self.vectorizer.fit(texts)
        return self

    def transform(self, texts):
        return self.vectorizer.transform(texts)

    def fit_transform(self, texts):
        return self.vectorizer.fit_transform(texts)

    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.vectorizer, filepath)
        print(f"TF-IDF Vectorizer saved to {filepath}")

    @classmethod
    def load(cls, filepath):
        instance = cls()
        instance.vectorizer = joblib.load(filepath)
        print(f"TF-IDF Vectorizer loaded from {filepath}")
        return instance


def build_vocab(cleaned_texts, max_vocab_size=15000, min_freq=2):
    """
    Builds a vocabulary dictionary mapping word to index.
    Reserves index 0 for <PAD> and index 1 for <UNK>.
    """
    word_counts = {}
    for text in cleaned_texts:
        for word in text.split():
            word_counts[word] = word_counts.get(word, 0) + 1
            
    # Filter by min frequency
    vocab_words = [word for word, count in word_counts.items() if count >= min_freq]
    
    # Sort by frequency
    vocab_words = sorted(vocab_words, key=lambda w: word_counts[w], reverse=True)
    
    # Limit size
    if max_vocab_size is not None:
        vocab_words = vocab_words[:max_vocab_size - 2]
        
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for idx, word in enumerate(vocab_words):
        vocab[word] = idx + 2
        
    return vocab


def tokenize_and_numericalize(texts, vocab, max_length=128):
    """
    Converts text to padded/truncated sequences of indices.
    """
    sequences = []
    for text in texts:
        seq = []
        for word in text.split():
            seq.append(vocab.get(word, vocab["<UNK>"]))
        
        # Pad or truncate
        if len(seq) < max_length:
            seq = seq + [vocab["<PAD>"]] * (max_length - len(seq))
        else:
            seq = seq[:max_length]
        sequences.append(seq)
        
    return np.array(sequences, dtype=np.int64)
