"""
Political Text Classification Pipeline

This module implements an improved political bias classification system with:
1. Robust preprocessing with consistent text cleaning
2. Handle-based stratified splits to prevent data leakage
3. Cross-validation with confidence intervals
4. Class balancing and proper evaluation metrics
5. Vocabulary overlap analysis between corpora

Author: GitHub Copilot
Date: October 2025
"""

import os
import re
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Set
from collections import Counter, defaultdict
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from scipy import stats
import seaborn as sns
import matplotlib.pyplot as plt

# Constants
RANDOM_STATE = 67
CV_FOLDS = 5
TRAIN_SIZE = 0.8
MAX_FEATURES = 15000
MIN_DF = 3

class TextPreprocessor:
    """Handles text cleaning and preprocessing with consistent rules."""
    
    def __init__(self, remove_handles: bool = True, 
                 remove_hashtags: bool = True,
                 remove_punct: bool = True,
                 lowercase: bool = True):
        self.remove_handles = remove_handles
        self.remove_hashtags = remove_hashtags
        self.remove_punct = remove_punct
        self.lowercase = lowercase
        
        # Compile regex patterns once
        self.handle_pattern = re.compile(r'@[\w_]+')
        self.hashtag_pattern = re.compile(r'#[\w_]+')
        self.url_pattern = re.compile(r'https?://\S+|www\.\S+')
        self.punct_pattern = re.compile(r'[^\w\s]')
        
    def clean_text(self, text: str, debug: bool = False) -> str:
        """
        Clean text using specified preprocessing rules.
        
        Args:
            text: Raw text string to clean
            debug: If True, print intermediate steps
            
        Returns:
            Cleaned text string
        """
        if debug:
            print(f"Original: {text}")
            
        # Always remove URLs
        text = self.url_pattern.sub(' ', text)
        if debug:
            print(f"After URL removal: {text}")
            
        if self.remove_handles:
            text = self.handle_pattern.sub(' ', text)
            if debug:
                print(f"After handle removal: {text}")
                
        if self.remove_hashtags:
            text = self.hashtag_pattern.sub(' ', text)
            if debug:
                print(f"After hashtag removal: {text}")
                
        if self.remove_punct:
            text = self.punct_pattern.sub(' ', text)
            if debug:
                print(f"After punctuation removal: {text}")
                
        if self.lowercase:
            text = text.lower()
            if debug:
                print(f"After lowercasing: {text}")
                
        # Normalize whitespace
        text = ' '.join(text.split())
        if debug:
            print(f"Final: {text}")
            
        return text
        
    def preprocess_texts(self, texts: List[str], debug_sample: int = 0) -> List[str]:
        """Process a list of texts with optional debugging of first n samples."""
        cleaned = []
        for i, text in enumerate(texts):
            cleaned.append(self.clean_text(text, debug=(i < debug_sample)))
        return cleaned

class HandleBasedSplitter:
    """
    Splits data ensuring handles don't overlap between train/test sets
    while preserving class distribution.
    """
    
    def __init__(self, random_state: int = RANDOM_STATE):
        self.random_state = random_state
        
    def split(self, df: pd.DataFrame, 
              train_size: float = TRAIN_SIZE,
              stratify_col: str = 'party',
              handle_col: str = 'handle') -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split dataframe by handles while maintaining class ratios.
        
        Args:
            df: DataFrame containing tweets/texts
            train_size: Fraction for training set
            stratify_col: Column to preserve distribution of
            handle_col: Column containing author handles
            
        Returns:
            train_df, test_df: Split DataFrames
        """
        # Get handle-level class distribution
        handle_classes = df.groupby(handle_col)[stratify_col].agg(
            lambda x: x.value_counts().index[0]
        )
        
        # Split handles stratified by their majority class
        handles_train, handles_test = train_test_split(
            handle_classes.index,
            train_size=train_size,
            stratify=handle_classes.values,
            random_state=self.random_state
        )
        
        # Split data by handles
        train_df = df[df[handle_col].isin(handles_train)]
        test_df = df[df[handle_col].isin(handles_test)]
        
        print("=== Split Statistics ===")
        print(f"Training handles: {len(handles_train)}")
        print(f"Test handles: {len(handles_test)}")
        print("\nClass distribution:")
        print("Training:", train_df[stratify_col].value_counts(normalize=True))
        print("Test:", test_df[stratify_col].value_counts(normalize=True))
        
        return train_df, test_df

class CorpusAnalyzer:
    """Analyzes vocabulary overlap and distributional differences between corpora."""
    
    def __init__(self, max_features: int = MAX_FEATURES, 
                 min_df: int = MIN_DF):
        self.max_features = max_features
        self.min_df = min_df
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            min_df=min_df
        )
        
    def compute_overlap(self, texts1: List[str], 
                       texts2: List[str],
                       return_vocab: bool = False) -> Dict:
        """
        Compute vocabulary overlap statistics between two corpora.
        
        Args:
            texts1, texts2: Lists of text strings from each corpus
            return_vocab: If True, include full vocabulary details
            
        Returns:
            Dictionary of overlap statistics
        """
        # Fit vectorizer on combined corpus
        self.vectorizer.fit(texts1 + texts2)
        vocab = set(self.vectorizer.vocabulary_.keys())
        
        # Get vocab for each corpus
        vectorizer1 = TfidfVectorizer(vocabulary=vocab)
        vectorizer2 = TfidfVectorizer(vocabulary=vocab)
        
        # Transform each corpus
        X1 = vectorizer1.fit_transform(texts1)
        X2 = vectorizer2.fit_transform(texts2)
        
        # Get mean TF-IDF vectors
        mean1 = X1.mean(axis=0).A1
        mean2 = X2.mean(axis=0).A1
        
        # Compute similarity metrics
        cosine_sim = np.dot(mean1, mean2) / (np.linalg.norm(mean1) * np.linalg.norm(mean2))
        
        # Get vocab counts
        vocab1 = set(w for w, i in vectorizer1.vocabulary_.items() if X1[:, i].sum() > 0)
        vocab2 = set(w for w, i in vectorizer2.vocabulary_.items() if X2[:, i].sum() > 0)
        
        overlap = vocab1.intersection(vocab2)
        
        results = {
            'cosine_similarity': float(cosine_sim),
            'vocab_size_1': len(vocab1),
            'vocab_size_2': len(vocab2),
            'overlap_size': len(overlap),
            'overlap_percent': len(overlap) / len(vocab) * 100,
        }
        
        if return_vocab:
            results.update({
                'vocab1_only': sorted(vocab1 - vocab2),
                'vocab2_only': sorted(vocab2 - vocab1),
                'common_vocab': sorted(overlap)
            })
            
        return results

class CrossValidationEvaluator:
    """
    Handles cross-validation, metric computation, and uncertainty estimation.
    """
    
    def __init__(self, n_splits: int = CV_FOLDS,
                 random_state: int = RANDOM_STATE):
        self.n_splits = n_splits
        self.random_state = random_state
        self.cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state
        )
        
    def evaluate(self, model, X, y, groups=None) -> Dict:
        """
        Perform cross-validation and compute metrics with confidence intervals.
        
        Args:
            model: Classifier with fit/predict methods
            X: Feature matrix or texts
            y: Target labels
            groups: Optional array of groups for splitting
            
        Returns:
            Dictionary of metrics with confidence intervals
        """
        metrics = defaultdict(list)
        confusion_matrices = []
        
        # Perform CV
        for fold, (train_idx, val_idx) in enumerate(self.cv.split(X, y, groups)):
            X_train = X[train_idx] if isinstance(X, np.ndarray) else [X[i] for i in train_idx]
            X_val = X[val_idx] if isinstance(X, np.ndarray) else [X[i] for i in val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Fit and predict
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            
            # Compute fold metrics
            prec, rec, f1, _ = precision_recall_fscore_support(
                y_val, y_pred, average=None, 
                labels=['Democrat', 'Republican']
            )
            
            for metric, values in zip(['precision', 'recall', 'f1'], [prec, rec, f1]):
                for party, value in zip(['Democrat', 'Republican'], values):
                    metrics[f'{metric}_{party}'].append(value)
                metrics[f'{metric}_macro'].append(np.mean(values))
            
            confusion_matrices.append(
                confusion_matrix(y_val, y_pred, labels=['Democrat', 'Republican'])
            )
        
        # Compute confidence intervals
        results = {}
        for metric, values in metrics.items():
            mean = np.mean(values)
            ci = stats.t.interval(
                alpha=0.95,
                df=len(values)-1,
                loc=mean,
                scale=stats.sem(values)
            )
            results[metric] = {
                'mean': mean,
                'ci_lower': ci[0],
                'ci_upper': ci[1],
                'std': np.std(values)
            }
        
        # Average confusion matrix
        results['confusion_matrix'] = np.mean(confusion_matrices, axis=0)
        
        return results

def plot_metrics(metrics: Dict, title: str = "Model Performance"):
    """Plot metrics with confidence intervals."""
    plt.figure(figsize=(12, 6))
    
    # Prepare data
    parties = ['Democrat', 'Republican']
    metric_types = ['precision', 'recall', 'f1']
    
    x = np.arange(len(parties))
    width = 0.25
    
    for i, metric in enumerate(metric_types):
        means = [metrics[f'{metric}_{party}']['mean'] for party in parties]
        errors = [metrics[f'{metric}_{party}']['std'] for party in parties]
        
        plt.bar(x + i*width, means, width, 
               label=metric.capitalize(),
               yerr=errors, capsize=5)
    
    plt.ylabel('Score')
    plt.title(title)
    plt.xticks(x + width, parties)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    return plt.gcf()

# Main execution will be implemented in a separate file