"""
Naive Bayes classifiers with automatic class balancing via undersampling.
Supports both binary (Bernoulli) and frequency (Multinomial) features.
"""

import numpy as np
from typing import List, Dict
from collections import Counter
from sklearn.utils import resample

class BernoulliNBBalanced:
    """Bernoulli Naive Bayes with class balancing. Expects binary features."""
    
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.feature_prob = None
        self.class_prob = None
        self.classes_ = None
        self.n_features = None
        
    def _balance_data(self, X: np.ndarray, y: np.array):
        """Balance classes via undersampling."""
        classes, counts = np.unique(y, return_counts=True)
        min_samples = counts.min()
        
        # Collect indices for each class
        class_indices = {c: np.where(y == c)[0] for c in classes}
        
        # Undersample majority classes
        balanced_indices = []
        for c in classes:
            if len(class_indices[c]) > min_samples:
                sampled_indices = resample(
                    class_indices[c],
                    n_samples=min_samples,
                    random_state=67
                )
                balanced_indices.extend(sampled_indices)
            else:
                balanced_indices.extend(class_indices[c])
                
        return X[balanced_indices], y[balanced_indices]
        
    def fit(self, X: np.ndarray, y: np.array):
        """
        Fit Bernoulli NB on balanced data.
        
        Args:
            X: Binary feature matrix (n_samples, n_features)
            y: Target labels
        """
        # Balance the dataset
        X_balanced, y_balanced = self._balance_data(X, y)
        
        self.classes_ = np.unique(y_balanced)
        self.n_features = X_balanced.shape[1]
        
        # Compute class probabilities
        class_counts = Counter(y_balanced)
        total_samples = len(y_balanced)
        self.class_prob = {
            c: (count + self.alpha) / (total_samples + len(self.classes_) * self.alpha)
            for c, count in class_counts.items()
        }
        
        # Compute feature probabilities for each class
        self.feature_prob = {}
        for c in self.classes_:
            # Get samples for this class
            X_c = X_balanced[y_balanced == c]
            
            # Add smoothing and normalize
            counts = X_c.sum(axis=0) + self.alpha
            total = len(X_c) + 2 * self.alpha
            self.feature_prob[c] = counts / total
            
        return self
        
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        # Initialize log probabilities for each class
        log_probs = np.zeros((X.shape[0], len(self.classes_)))
        
        # Compute log probabilities for each class
        for i, c in enumerate(self.classes_):
            # Start with class prior
            class_log_prob = np.log(self.class_prob[c])
            
            # Add feature contributions
            feature_present = np.log(self.feature_prob[c])
            feature_absent = np.log(1 - self.feature_prob[c])
            
            log_probs[:, i] = class_log_prob + \
                             X.multiply(feature_present - feature_absent).sum(axis=1) + \
                             feature_absent.sum()
                             
        # Convert to probabilities
        probs = np.exp(log_probs)
        return probs / probs.sum(axis=1, keepdims=True)
        
    def predict(self, X: np.ndarray) -> np.array:
        """Predict most likely class."""
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

class MultinomialNBBalanced:
    """Multinomial Naive Bayes with class balancing. Expects frequency features."""
    
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.feature_prob = None
        self.class_prob = None
        self.classes_ = None
        self.n_features = None
        
    def _balance_data(self, X: np.ndarray, y: np.array):
        """Balance classes via undersampling."""
        classes, counts = np.unique(y, return_counts=True)
        min_samples = counts.min()
        
        # Collect indices for each class
        class_indices = {c: np.where(y == c)[0] for c in classes}
        
        # Undersample majority classes
        balanced_indices = []
        for c in classes:
            if len(class_indices[c]) > min_samples:
                sampled_indices = resample(
                    class_indices[c],
                    n_samples=min_samples,
                    random_state=67
                )
                balanced_indices.extend(sampled_indices)
            else:
                balanced_indices.extend(class_indices[c])
                
        return X[balanced_indices], y[balanced_indices]
        
    def fit(self, X: np.ndarray, y: np.array):
        """
        Fit Multinomial NB on balanced data.
        
        Args:
            X: Count feature matrix (n_samples, n_features)
            y: Target labels
        """
        # Balance the dataset
        X_balanced, y_balanced = self._balance_data(X, y)
        
        self.classes_ = np.unique(y_balanced)
        self.n_features = X_balanced.shape[1]
        
        # Compute class probabilities
        class_counts = Counter(y_balanced)
        total_samples = len(y_balanced)
        self.class_prob = {
            c: (count + self.alpha) / (total_samples + len(self.classes_) * self.alpha)
            for c, count in class_counts.items()
        }
        
        # Compute feature probabilities for each class
        self.feature_prob = {}
        for c in self.classes_:
            # Get samples for this class
            X_c = X_balanced[y_balanced == c]
            
            # Add smoothing and normalize
            counts = X_c.sum(axis=0) + self.alpha
            total = counts.sum()
            self.feature_prob[c] = counts / total
            
        return self
        
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        # Initialize log probabilities for each class
        log_probs = np.zeros((X.shape[0], len(self.classes_)))
        
        # Compute log probabilities for each class
        for i, c in enumerate(self.classes_):
            # Start with class prior
            log_probs[:, i] = np.log(self.class_prob[c])
            
            # Add feature contributions
            feature_probs = np.log(self.feature_prob[c])
            log_probs[:, i] += X.multiply(feature_probs).sum(axis=1)
            
        # Convert to probabilities
        probs = np.exp(log_probs)
        return probs / probs.sum(axis=1, keepdims=True)
        
    def predict(self, X: np.ndarray) -> np.array:
        """Predict most likely class."""
        return self.classes_[self.predict_proba(X).argmax(axis=1)]