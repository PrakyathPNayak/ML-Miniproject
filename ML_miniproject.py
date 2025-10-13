"""Pipeline for classifying political bias in congressional tweets and news articles."""

import os
import re
import json
import math
import csv
import glob
from datetime import datetime, timedelta
from collections import Counter, defaultdict
from typing import List, Tuple, Dict

import requests
import tqdm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import (accuracy_score, classification_report, 
                           precision_score, recall_score, f1_score,
                           confusion_matrix, precision_recall_curve)

# Data paths and configuration
DATA_DIR = 'data'
TWEETS_DIR = os.path.join(DATA_DIR,'tweets_json')
TWEETS_CSV = os.path.join(DATA_DIR,'congress_tweets_2021_Q1.csv')
HANDLES_PARTY_CSV = os.path.join(DATA_DIR,'handles_party.csv')
balanced_tweets_CSV = os.path.join(DATA_DIR,'balanced_tweets_articles.csv')

# Collection period
START_DATE = '2021-01-03'
END_DATE = '2025-04-01'

# Data source
GITHUB_BASE = 'https://raw.githubusercontent.com/alexlitel/congresstweets/master/data/'

# Known congressional handles and their party affiliations
TEST_HANDLES = {
    'JohnCornyn': 'Republican',
    'CAPAC': 'Democrat',
    'RepDwightEvans': 'Democrat',
    'RepDonBeyer': 'Democrat',
    'SenateDems': 'Democrat',
    'HouseGOP': 'Republican',
    'HouseJudiciary': 'Republican',
    'JudiciaryGOP': 'Republican',
    'mtgreenee': 'Republican',
    'RepLloydDoggett': 'Democrat',
    'Grace4NY': 'Democrat',
    'RepEspaillat': 'Democrat',
    'RepJayapal': 'Democrat',
    'IlhanMN': 'Democrat',
    'tedlieu': 'Democrat',
    'RepAndyBiggsAZ': 'Republican',
    'BillPascrell': 'Democrat',
    'RepMaloney': 'Democrat',
    'RoKhanna': 'Democrat',
    'Jenniffer2012': 'Republican'
}

# ------------------ UTIL: Test dataset creation ------------------

def normalize_handle(handle: str) -> str:
    """Normalize Twitter handles for consistent matching."""
    if not handle:
        return ''
        
    h = str(handle).lstrip('@').lower().strip()
    
    # First try exact match after lowercase
    if h in [handle.lower() for handle in TEST_HANDLES.keys()]:
        return h
    
    # Remove common prefixes if present
    prefixes = ['rep', 'sen', 'senator', 'speaker', 'leader', 'house', 'senate']
    for prefix in prefixes:
        if h.startswith(prefix):
            h = h[len(prefix):]
            break
            
    # Remove common suffixes
    suffixes = ['gop', 'dems']
    for suffix in suffixes:
        if h.endswith(suffix):
            h = h[:-len(suffix)]
            break
            
    # Special cases for institutional accounts
    special_cases = {
        'housejudiciary': 'housejudiciary',
        'judiciarygop': 'judiciarygop',
        'capac': 'capac'
    }
    if h in special_cases:
        return special_cases[h]
        
    return h.strip()

def create_test_dataset():
    """Create balanced test dataset from congressional tweets."""
    try:
        tweets_df = pd.read_csv(TWEETS_CSV)
        print(f"Loaded {len(tweets_df)} tweets from {TWEETS_CSV}")
        
        test_handle_map = {k.lower(): v for k, v in TEST_HANDLES.items()}
        print(f"\nLooking for {len(test_handle_map)} handles...")
        
        tweets_df['handle_norm'] = tweets_df['handle'].str.lstrip('@').str.lower()
        tweets_df['handle_norm2'] = tweets_df['handle'].apply(normalize_handle)
        
        test_tweets = []
        dem_count = 0
        rep_count = 0
        found_handles = set()
        
        for handle, party in test_handle_map.items():
            print(f"\nProcessing @{handle} ({party})...")
            original_handle = [k for k, v in TEST_HANDLES.items() if k.lower() == handle][0]
            
            handle_tweets = tweets_df[
                (tweets_df['handle_norm'] == handle) |
                (tweets_df['handle_norm2'] == handle)
            ]
            
            if not handle_tweets.empty:
                found_handles.add(original_handle)
                sample_size = min(5, len(handle_tweets))
                sampled_tweets = handle_tweets.sample(n=sample_size)
                
                for _, tweet in sampled_tweets.iterrows():
                    test_tweets.append({
                        'id': f"{original_handle}_{len(test_tweets)}",
                        'title': f"Tweet by {original_handle}",
                        'text': tweet['text'],
                        'label': party
                    })
                    if party == 'Democrat':
                        dem_count += 1
                    else:
                        rep_count += 1
        
        if not test_tweets:
            raise ValueError("No tweets could be collected from the specified handles!")
            
        test_df = pd.DataFrame(test_tweets)
        
        if len(test_df['label'].unique()) < 2:
            raise ValueError(f"Dataset only contains tweets from one party!")
        
        # Balance dataset
        dem_tweets = test_df[test_df['label'] == 'Democrat']
        rep_tweets = test_df[test_df['label'] == 'Republican']
        
        if len(dem_tweets) == 0 or len(rep_tweets) == 0:
            raise ValueError("Missing tweets from one party!")
        
        min_size = min(len(dem_tweets), len(rep_tweets))
        balanced_dem = dem_tweets.sample(n=min_size)
        balanced_rep = rep_tweets.sample(n=min_size)
        
        final_df = pd.concat([balanced_dem, balanced_rep])
        final_df = final_df.sample(frac=1).reset_index(drop=True)
        
        final_df.to_csv(balanced_tweets_CSV, index=False)
        print(f"\nSuccessfully created balanced test dataset with {len(final_df)} tweets")
        return final_df
        
    except Exception as e:
        print(f"\nError creating test dataset: {str(e)}")
        raise

# ------------------ UTIL: download tweets JSONs ------------------

def daterange(start_date: str, end_date: str) -> List[str]:
    s = datetime.strptime(start_date, '%Y-%m-%d')
    e = datetime.strptime(end_date, '%Y-%m-%d')
    out = []
    d = s
    while d <= e:
        out.append(d.strftime('%Y-%m-%d'))
        d += timedelta(days=1)
    return out


def download_daily_json(date_str: str) -> str:
    """Download tweet JSON for a specific date."""
    candidate_paths = [
        f'{date_str}.json',
        f'{date_str}.json.gz',
        f'{date_str}.tar.gz'
    ]
    for p in candidate_paths:
        url = GITHUB_BASE + p
        dest = os.path.join(TWEETS_DIR, p)
        r = requests.get(url, timeout=20)
        if r.status_code == 200:
            with open(dest, 'wb') as f:
                f.write(r.content)
            return dest
    return ''


def build_tweets_csv(start_date=START_DATE, end_date=END_DATE):
    """Compile tweets from daily JSONs into a single CSV."""
    dates = daterange(start_date, end_date)
    rows = []
    print('Downloading JSON daily files (may skip missing days)...')
    for d in tqdm.tqdm(dates):
        path = download_daily_json(d)
        if not path:
            # skip but continue
            continue
        # if gz, handle accordingly
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception:
            # try reading as gz
            try:
                import gzip
                with gzip.open(path,'rt',encoding='utf-8') as f:
                    data = json.load(f)
            except Exception:
                print('Failed to load', path)
                continue
        # data expected to be list of tweets
        for t in data:
            text = t.get('text') or t.get('full_text') or t.get('tweet')
            user = t.get('user') or {}
            handle = None
            if isinstance(user, dict):
                handle = user.get('screen_name') or user.get('handle') or t.get('handle')
            handle = handle or t.get('screen_name') or t.get('author')
            if not text or not handle:
                continue
            rows.append({'handle': handle.strip(), 'text': text, 'date': d})
    if not rows:
        print('No tweets downloaded. Check GITHUB_BASE or availability of daily files. You can also provide a local JSON dataset.')
        return
    df = pd.DataFrame(rows)
    df.to_csv(TWEETS_CSV, index=False)
    print('Wrote', TWEETS_CSV)

# ------------------ UTIL: load handles->party mapping ------------------

def normalize_handle(handle: str) -> str:
    """
    Normalize Twitter handle by removing common title prefixes (Rep/Sen/etc).
    This helps match handles that sometimes include or omit these prefixes.
    """
    h = str(handle).lstrip('@').lower().strip()
    prefixes = ['rep', 'sen', 'congressman', 'congresswoman', 'speaker', 'leader']
    for p in prefixes:
        if h.startswith(p):
            h = h[len(p):].strip()
    return h

def load_handles_party(path=HANDLES_PARTY_CSV) -> Dict[str,str]:
    df = pd.read_csv(path)
    mapping = {}
    
    # First pass: direct mapping
    for _,r in df.iterrows():
        h = str(r['handle']).lstrip('@').lower().strip()
        p = str(r['party']).strip()
        if p.lower().startswith('d'):
            mapping[h] = 'Democrat'
        elif p.lower().startswith('r'):
            mapping[h] = 'Republican'
    
    # Second pass: normalized variants
    variants = {}
    for h, party in mapping.items():
        norm_h = normalize_handle(h)
        if norm_h and norm_h != h:  # avoid empty strings
            variants[norm_h] = party
    
    # Add normalized variants
    mapping.update(variants)
    
    if mapping:
        print(f"Loaded {len(mapping)} handle mappings ({len(variants)} variants)")
        return mapping
    else:
        print('No handles_party.csv found at', path)
        print('Please provide a CSV with columns: handle,party (D/R or Democrat/Republican).')
        return {}

# ------------------ TEXT PREPROCESSING ------------------
"""
Text preprocessing options:
1. URLs: Removed to avoid domain bias
2. Handles/Hashtags: Optional removal to test impact
3. Punctuation: Unicode or ASCII-only processing
"""

RE_URL = re.compile(r'https?://\S+|www\.\S+')
RE_HANDLE = re.compile(r'@\w+')
RE_HASHTAG = re.compile(r'#\w+')

# Primary pattern handles both ASCII and Unicode punctuation, including:
# - Smart quotes (""), em/en dashes (–—), and other typographic marks
# - Fallback to catch any remaining non-word, non-whitespace chars
import string
PUNCT_CHARS = string.punctuation + '""''−–—'
RE_PUNCT = re.compile(f'[{re.escape(PUNCT_CHARS)}]|[^\w\s]', flags=re.UNICODE)

# Simplified ASCII pattern for performance-critical paths or when Unicode
# handling isn't necessary
RE_PUNCT2 = re.compile(r'[!"#$%&\'()*+,\-./:;<=>?@\[\\\]^_`{|}~]')


def clean_text(text: str, remove_handles=True, remove_hashtags=True, remove_punct=True, lower=True, debug=False) -> str:
    """Clean text by removing URLs, handles, hashtags, and punctuation as specified.
    
    Args:
        text: Input text to clean
        remove_handles: Remove @mentions
        remove_hashtags: Remove #hashtags
        remove_punct: Remove punctuation
        lower: Convert to lowercase
        debug: Print intermediate steps
    """
    t = str(text)
    if debug:
        print("\nCleaning text:")
        print("Original:", t)
    
    t = RE_URL.sub(' ', t)
    if debug:
        print("After URL removal:", t)
    
    if remove_handles:
        t = RE_HANDLE.sub(' ', t)
        if debug:
            print("After handle removal:", t)
    
    if remove_hashtags:
        t = RE_HASHTAG.sub(' ', t)
        if debug:
            print("After hashtag removal:", t)
    
    if remove_punct:
        t = RE_PUNCT2.sub(' ', t)
        if debug:
            print("After punct removal:", t)
    
    if lower:
        t = t.lower()
    
    # collapse whitespace
    t = re.sub(r'\s+', ' ', t).strip()
    
    if debug and not t:
        print("WARNING: Text was cleaned to empty string!")
    elif debug:
        print("Final:", t)
    
    return t

# ------------------ VOCAB & FEATURES ------------------
"""Feature engineering with frequency filtering and Unicode support."""


def build_vocabulary(texts: List[str], max_features=20000, min_df=2) -> List[str]:
    """Build vocabulary from text documents with frequency-based filtering."""
    vec = CountVectorizer(
        max_features=max_features,
        min_df=min_df,
        token_pattern=r'(?u)\b\w+\b'  # Unicode-aware word boundaries
    )
    vec.fit(texts)
    return vec.get_feature_names_out().tolist()


def texts_to_bernoulli(texts: List[str], vocab: List[str]) -> np.ndarray:
    """Convert texts to binary feature matrix using vocabulary."""
    vocab_index = {w:i for i,w in enumerate(vocab)}
    X = np.zeros((len(texts), len(vocab)), dtype=np.int8)
    for i,t in enumerate(texts):
        words = set(re.findall(r"\b\w+\b", t))
        for w in words:
            if w in vocab_index:
                X[i, vocab_index[w]] = 1
    return X


def texts_to_multinomial(texts: List[str], vocab: List[str]) -> np.ndarray:
    """Convert texts to term frequency matrix using vocabulary."""
    vocab_index = {w:i for i,w in enumerate(vocab)}
    X = np.zeros((len(texts), len(vocab)), dtype=np.int32)
    for i,t in enumerate(texts):
        words = re.findall(r"\b\w+\b", t)
        for w in words:
            if w in vocab_index:
                X[i, vocab_index[w]] += 1
    return X

# ------------------ NAIVE BAYES IMPLEMENTATIONS ------------------

class BernoulliNBFromScratch:
    """
    Custom implementation of Bernoulli Naive Bayes optimized for political text.
    
    This implementation specifically addresses challenges in political text classification:
    1. Binary Feature Representation:
       - Focuses on presence/absence of politically charged terms
       - Less sensitive to variations in political rhetoric style
       - Helps prevent overfitting to lengthy manifestos vs. short tweets
    
    2. Laplace Smoothing Strategy:
       - Uses alpha=1.0 by default to handle rare political terms
       - Prevents zero probabilities from unique partisan vocabulary
       - Balanced to avoid over-smoothing that could blur party distinctions
    
    Mathematical Model:
    P(class|text) ∝ P(class) * ∏ P(word|class)^presence * (1-P(word|class))^absence
    
    Where:
    - P(class) is estimated from training data proportions
    - P(word|class) uses Laplace smoothing: (count + alpha)/(n + 2*alpha)
    - All calculations are done in log space for numerical stability
    """
    
    def __init__(self, alpha=1.0):
        """
        Initialize Bernoulli Naive Bayes classifier.
        
        Args:
            alpha: Smoothing parameter (default=1.0)
                  Higher values reduce impact of rare political terms
                  Lower values make model more sensitive to partisan vocabulary
        """
        self.alpha = alpha
        self.class_log_prior_ = {}  # Log priors for each class
        self.feature_log_prob_ = {}  # Log probability of feature presence
        self.classes_ = []  # Ordered list of class labels

    def fit(self, X: np.ndarray, y: List[str]):
        n, m = X.shape
        classes = sorted(set(y))
        self.classes_ = classes
        for c in classes:
            idx = [i for i,lab in enumerate(y) if lab==c]
            Xc = X[idx, :]
            # apply Laplace smoothing for Bernoulli: count of docs with feature=1
            numerator = Xc.sum(axis=0) + self.alpha
            denominator = len(idx) + 2*self.alpha  # since binary
            prob = numerator / denominator
            self.feature_log_prob_[c] = np.log(prob)
            self.class_log_prior_[c] = math.log(len(idx)/n)

    def predict(self, X: np.ndarray) -> List[str]:
        preds = []
        for i in range(X.shape[0]):
            best_c = None
            best_score = -1e99
            for c in self.classes_:
                logprior = self.class_log_prior_[c]
                logprob = self.feature_log_prob_[c]
                # for Bernoulli, compute log P(x|c) = sum_{j: xj=1} log p_j + sum_{j: xj=0} log (1-p_j)
                # we precomputed log p_j; compute log(1-p_j)
                lp = logprob
                lnotp = np.log(1 - np.exp(logprob))
                score = logprior + (X[i]==1).dot(lp) + (X[i]==0).dot(lnotp)
                if score > best_score:
                    best_score = score
                    best_c = c
            preds.append(best_c)
        return preds

class MultinomialNBFromScratch:
    """Multinomial Naive Bayes classifier for text classification.
    Key Advantages for Political Text:
    1. Term Frequency Sensitivity:
       - Captures intensity of political rhetoric through word frequencies
       - Weights repeated partisan terms more heavily
       - Accounts for document length variations naturally
    
    2. Complement to Bernoulli NB:
       - While Bernoulli NB captures term presence/absence
       - Multinomial captures rhetoric intensity and emphasis
       - Together they provide robust political stance detection
    
    3. Smoothing Strategy:
       - Laplace smoothing (alpha=1.0) prevents zero probabilities
       - Critical for handling partisan-specific vocabulary
       - Balanced to maintain signal from strong partisan indicators
    
    Mathematical Model:
    P(class|text) ∝ P(class) * ∏ P(word|class)^count(word)
    
    Where:
    - P(class) is estimated from training proportions
    - P(word|class) uses Laplace smoothing: (count + alpha)/(total + alpha*|V|)
    - All calculations in log space for numerical stability
    """
    
    def __init__(self, alpha=1.0):
        """Initialize classifier with Laplace smoothing parameter alpha."""
        self.alpha = alpha
        self.class_log_prior_ = {}  # Log priors for each class
        self.feature_log_prob_ = {}  # Log probability of feature counts
        self.classes_ = []  # Ordered list of class labels

    def fit(self, X: np.ndarray, y: List[str]):
        n, m = X.shape
        classes = sorted(set(y))
        self.classes_ = classes
        for c in classes:
            idx = [i for i,lab in enumerate(y) if lab==c]
            Xc = X[idx, :]
            # Laplace smooth counts
            count_wc = Xc.sum(axis=0) + self.alpha
            total_count = count_wc.sum()
            prob = count_wc / total_count
            self.feature_log_prob_[c] = np.log(prob)
            self.class_log_prior_[c] = math.log(len(idx)/n)

    def predict(self, X: np.ndarray) -> List[str]:
        preds = []
        for i in range(X.shape[0]):
            best_c = None
            best_score = -1e99
            for c in self.classes_:
                logprior = self.class_log_prior_[c]
                logprob = self.feature_log_prob_[c]
                # log-likelihood = sum x_j * logprob_j
                score = logprior + X[i].dot(logprob)
                if score > best_score:
                    best_score = score
                    best_c = c
            preds.append(best_c)
        return preds

# ------------------ EVALUATION METRICS & STATISTICS ------------------
"""Evaluation metrics for political bias classification with fairness considerations."""

def compute_detailed_metrics(y_true: List[str], y_pred: List[str], model_name: str) -> Dict:
    """Compute comprehensive accuracy and fairness metrics for classification."""
    metrics = {
        'model_name': model_name,
        'accuracy': accuracy_score(y_true, y_pred),
        'macro_precision': precision_score(y_true, y_pred, average='macro'),
        'macro_recall': recall_score(y_true, y_pred, average='macro'),
        'macro_f1': f1_score(y_true, y_pred, average='macro'),
        'per_class': {}
    }
    
    # Per-class metrics
    labels = sorted(set(y_true))
    for label in labels:
        metrics['per_class'][label] = {
            'precision': precision_score(y_true, y_pred, pos_label=label, average='binary'),
            'recall': recall_score(y_true, y_pred, pos_label=label, average='binary'),
            'f1': f1_score(y_true, y_pred, pos_label=label, average='binary')
        }
    
    # Confusion matrix
    metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred).tolist()
    
    # Additional statistics
    observed_freqs = pd.Series(y_pred).value_counts()
    expected_freqs = pd.Series(y_true).value_counts()
    chi2, p_value = stats.chisquare(observed_freqs, expected_freqs)
    metrics['statistics'] = {
        'chi_square': float(chi2),
        'p_value': float(p_value),
        'class_distribution': {
            'predicted': observed_freqs.to_dict(),
            'actual': expected_freqs.to_dict()
        }
    }
    
    return metrics

def plot_confusion_matrix(y_true: List[str], y_pred: List[str], title: str):
    """Plot confusion matrix with seaborn."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix: {title}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()

def log_metrics(metrics: Dict, dataset: str = ""):
    """Print detailed metrics in a formatted way."""
    print(f"\n=== Detailed Metrics for {metrics['model_name']} {dataset} ===")
    print(f"Overall Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro Precision: {metrics['macro_precision']:.4f}")
    print(f"Macro Recall: {metrics['macro_recall']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    
    print("\nPer-Class Metrics:")
    for label, class_metrics in metrics['per_class'].items():
        print(f"\n{label}:")
        print(f"  Precision: {class_metrics['precision']:.4f}")
        print(f"  Recall: {class_metrics['recall']:.4f}")
        print(f"  F1: {class_metrics['f1']:.4f}")
    
    print("\nStatistical Tests:")
    print(f"Chi-square statistic: {metrics['statistics']['chi_square']:.4f}")
    print(f"p-value: {metrics['statistics']['p_value']:.4f}")
    
    print("\nClass Distribution:")
    print("Predicted:", metrics['statistics']['class_distribution']['predicted'])
    print("Actual:", metrics['statistics']['class_distribution']['actual'])

# ------------------ TOP INDICATIVE WORDS ------------------

def top_indicative_words_multinomial(nb: MultinomialNBFromScratch, vocab: List[str], topk=20) -> Dict[str,List[Tuple[str,float]]]:
    out = {}
    for c in nb.classes_:
        logp = nb.feature_log_prob_[c]
        pairs = sorted([(vocab[i], float(logp[i])) for i in range(len(vocab))], key=lambda x: x[1], reverse=True)[:topk]
        out[c] = pairs
    return out

# ------------------ EXPERIMENTS & RUN ------------------

def run_experiments(preproc_variants=None):
    if preproc_variants is None:
        preproc_variants = [
            {'remove_handles':True,'remove_hashtags':True,'remove_punct':True,'name':'no_handles_no_hashtags_no_punct'},
            {'remove_handles':False,'remove_hashtags':False,'remove_punct':False,'name':'keep_all'},
            {'remove_handles':True,'remove_hashtags':False,'remove_punct':True,'name':'keep_hashtags'}
        ]

    # Load preprocessed tweets CSV
    tweets_df = pd.read_csv(TWEETS_CSV)

    tweets_df = pd.read_csv(TWEETS_CSV)
    handles_map = load_handles_party()
    # Map party labels with both direct and normalized handles
    tweets_df['handle_norm'] = tweets_df['handle'].str.lstrip('@').str.lower()
    tweets_df['handle_norm2'] = tweets_df['handle'].apply(normalize_handle)
    
    # Debug info, TODO: remove later
    print(f"Total tweets before party mapping: {len(tweets_df)}")
    print("\nSample of handles before mapping (original -> normalized):")
    print(tweets_df[['handle', 'handle_norm', 'handle_norm2']].head())
    
    # Create mapping from TEST_HANDLES
    test_handle_map = {k.lower(): v for k, v in TEST_HANDLES.items()}
    
    # Try direct mapping first
    tweets_df['party'] = tweets_df['handle_norm'].map(test_handle_map)
    
    # Try normalized mapping for unmapped handles
    mask = tweets_df['party'].isna()
    tweets_df.loc[mask, 'party'] = tweets_df.loc[mask, 'handle_norm2'].map(test_handle_map)
    
    # Additional debug info
    print("\n=== Party Mapping Debug ===")
    print("Unique handles found:", len(tweets_df['handle_norm'].unique()))
    print("Unique normalized handles:", len(tweets_df['handle_norm2'].unique()))
    print("\nTest handles we're looking for:", list(test_handle_map.keys()))
    
    # Analyze handle mapping results
    mapped_count = tweets_df['party'].notna().sum()
    unmapped_count = tweets_df['party'].isna().sum()
    print(f"\n=== Handle Mapping Analysis ===")
    print(f"Total handles mapped: {mapped_count} ({(mapped_count/len(tweets_df))*100:.1f}%)")
    print(f"Total handles unmapped: {unmapped_count} ({(unmapped_count/len(tweets_df))*100:.1f}%)")
    
    print("\nTop 10 Successfully Mapped Handles:")
    mapped_handles = tweets_df[tweets_df['party'].notna()]['handle'].value_counts()
    for handle, count in mapped_handles.head(10).items():
        party = tweets_df[tweets_df['handle'] == handle]['party'].iloc[0]
        print(f"@{handle:<20} {party:<10} ({count} tweets)")
    
    print("\nTop 20 Unmapped Handles (potential missing mappings):")
    unmapped_handles = tweets_df[tweets_df['party'].isna()]['handle'].value_counts()
    for handle, count in unmapped_handles.head(20).items():
        norm_handle = tweets_df[tweets_df['handle'] == handle]['handle_norm2'].iloc[0]
        print(f"@{handle:<20} normalized: {norm_handle:<20} ({count} tweets)")
    
    # Save unmapped handles to CSV for future reference
    unmapped_df = tweets_df[tweets_df['party'].isna()][['handle', 'handle_norm', 'handle_norm2']].drop_duplicates()
    unmapped_df.to_csv('unmapped_handles.csv', index=False)
    print(f"\nSaved {len(unmapped_df)} unique unmapped handles to 'unmapped_handles.csv'")
    
    # Remove entries without party labels
    tweets_df = tweets_df.dropna(subset=['party'])
    print('\nFinal Party Distribution:')
    party_dist = tweets_df['party'].value_counts()
    for party, count in party_dist.items():
        print(f"{party:<10} {count:>6} tweets ({(count/len(tweets_df))*100:.1f}%)")
    
    # Map of congress handles for reference
    sample_handles = {
                # Representatives seen in the data
                'repmmm': 'R',           
                'repbentz': 'R',         
                'repharshbarger': 'R',   
                # Additional Representatives
                'RepDeanPhillips': 'D',
                'RepStephenF': 'D',
                'RepJeffries': 'D',
                'RepPeteAguilar': 'D',
                'RepKClark': 'D',
                'RepMcGovern': 'D',
                'RepRaskin': 'D',
                'RepKevinBrady': 'R',
                'RepStefanik': 'R',
                'RepMikeJohnson': 'R',
                'RepBryant': 'R',
                'RepBoebert': 'R',
                'RepMTG': 'R',
                # Senators
                'SenSchumer': 'D',
                'SenWarren': 'D',
                'SenSanders': 'D',
                'SenFeinstein': 'D',
                'SenBooker': 'D',
                'SenDuckworth': 'D',
                'SenMcConnell': 'R',
                'SenTedCruz': 'R',
                'SenRickScott': 'R',
                'SenTomCotton': 'R',
                'SenJohnThune': 'R',
                # Leadership
                'SpeakerMcCarthy': 'R',
                'LeaderJeffries': 'D',
                'SenatorDurbin': 'D',
                'GOPLeader': 'R',
                # Common variants
                'repmmiller': 'R',
                'RepMMiller': 'R',
                'RepBentz': 'R',
                'RepHarshbarger': 'R',
    }

    # Create test dataset if needed
    if not os.path.exists(balanced_tweets_CSV):
        create_test_dataset()
    
    # Load labeled news articles
    balanced_tweets_df = pd.read_csv(balanced_tweets_CSV)
    print('Loaded balanced tweets articles:', len(balanced_tweets_df))

    results = []

    for v in preproc_variants:
        name = v['name']
        print('\n\n=== Preprocessing variant:', name, '===')
        # clean tweets
        # Debug first few tweets to see preprocessing effect
        print("\nDebugging first tweet preprocessing:")
        if len(tweets_df) > 0:
            first_tweet = tweets_df.iloc[0]['text']
            clean_text(first_tweet, remove_handles=v['remove_handles'], 
                      remove_hashtags=v['remove_hashtags'], 
                      remove_punct=v['remove_punct'], debug=True)
        
        tweets_df['clean'] = tweets_df['text'].apply(lambda t: clean_text(t, 
            remove_handles=v['remove_handles'], 
            remove_hashtags=v['remove_hashtags'], 
            remove_punct=v['remove_punct']))
        
        # Debug cleaned content
        print("\nSample of cleaned tweets:")
        if len(tweets_df) > 0:
            print(tweets_df[['text', 'clean']].head())
        # build vocab from tweets (all)
        vocab = build_vocabulary(tweets_df['clean'].tolist(), max_features=15000, min_df=3)
        print('Vocab size:', len(vocab))

        # create features for tweets
        X_bern = texts_to_bernoulli(tweets_df['clean'].tolist(), vocab)
        X_multi = texts_to_multinomial(tweets_df['clean'].tolist(), vocab)
        y = tweets_df['party'].tolist()

        # Tweet classification: split 90/10
        Xb_train, Xb_test, y_train, y_test = train_test_split(X_bern, y, test_size=0.10, random_state=42, stratify=y)
        Xm_train, Xm_test, _, _ = train_test_split(X_multi, y, test_size=0.10, random_state=42, stratify=y)

        # Bernoulli NB
        bnb = BernoulliNBFromScratch(alpha=1.0)
        bnb.fit(Xb_train, y_train)
        y_pred_b = bnb.predict(Xb_test)
        metrics_bnb = compute_detailed_metrics(y_test, y_pred_b, "Bernoulli NB")
        log_metrics(metrics_bnb, "tweets")
        plot_confusion_matrix(y_test, y_pred_b, "Bernoulli NB (Tweets)")

        # Multinomial NB
        mnb = MultinomialNBFromScratch(alpha=1.0)
        mnb.fit(Xm_train, y_train)
        y_pred_m = mnb.predict(Xm_test)
        metrics_mnb = compute_detailed_metrics(y_test, y_pred_m, "Multinomial NB")
        log_metrics(metrics_mnb, "tweets")
        plot_confusion_matrix(y_test, y_pred_m, "Multinomial NB (Tweets)")

        # SVM on counts (use Xm_train)
        print("\nPerforming SVM grid search...")
        grid = GridSearchCV(
            LinearSVC(max_iter=10000), 
            param_grid={'C':[0.01,0.03,0.06,0.1,0.3]}, 
            cv=3,
            scoring=['accuracy', 'precision_macro', 'recall_macro', 'f1_macro'],
            refit='f1_macro'  # optimize for macro F1
        )
        grid.fit(Xm_train, y_train)
        print("\nGrid Search Results:")
        print("Best parameters:", grid.best_params_)
        print("Best cross-validation scores:")
        for metric in ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']:
            scores = grid.cv_results_[f'mean_test_{metric}']
            print(f"{metric}: {scores[grid.best_index_]:.4f}")
        
        bestC = grid.best_params_['C']
        svc_best = LinearSVC(C=bestC, max_iter=10000)
        svc_best.fit(Xm_train, y_train)
        y_pred_s = svc_best.predict(Xm_test)
        metrics_svc = compute_detailed_metrics(y_test, y_pred_s, "LinearSVC")
        log_metrics(metrics_svc, "tweets")
        plot_confusion_matrix(y_test, y_pred_s, "LinearSVC (Tweets)")

        # Indicative words from Multinomial NB
        top_words = top_indicative_words_multinomial(mnb, vocab, topk=30)

        # Evaluate on news (train on ALL tweets, then test on news_df)
        acc_b_news = acc_m_news = acc_s_news = None
        if balanced_tweets_df is not None:
            balanced_tweets_df['clean'] = balanced_tweets_df['text'].apply(lambda t: clean_text(t, remove_handles=v['remove_handles'], remove_hashtags=v['remove_hashtags'], remove_punct=v['remove_punct']))
            # filter to labels Democrat/Republican
            balanced_tweets_df = balanced_tweets_df[balanced_tweets_df['label'].isin(['Democrat','Republican'])]
            # ensure vocabulary consistent: transform news texts using the same vocab
            Xn_bern = texts_to_bernoulli(balanced_tweets_df['clean'].tolist(), vocab)
            Xn_multi = texts_to_multinomial(balanced_tweets_df['clean'].tolist(), vocab)
            y_balanced_tweets = balanced_tweets_df['label'].tolist()
            print("\nEvaluating on news articles...")
            # train on all tweets
            bnb_all = BernoulliNBFromScratch(alpha=1.0)
            bnb_all.fit(X_bern, y)
            y_pred_balanced_tweets_bnb = bnb_all.predict(Xn_bern)
            balanced_tweets_metrics_bnb = compute_detailed_metrics(y_balanced_tweets, y_pred_balanced_tweets_bnb, "Bernoulli NB")
            log_metrics(balanced_tweets_metrics_bnb, "balanced_tweets articles")
            plot_confusion_matrix(y_balanced_tweets, y_pred_balanced_tweets_bnb, "Bernoulli NB (balanced_tweets)")

            mnb_all = MultinomialNBFromScratch(alpha=1.0)
            mnb_all.fit(X_multi, y)
            y_pred_balanced_tweets_mnb = mnb_all.predict(Xn_multi)
            balanced_tweets_metrics_mnb = compute_detailed_metrics(y_balanced_tweets, y_pred_balanced_tweets_mnb, "Multinomial NB")
            log_metrics(balanced_tweets_metrics_mnb, "balanced_tweets articles")
            plot_confusion_matrix(y_balanced_tweets, y_pred_balanced_tweets_mnb, "Multinomial NB (balanced_tweets)")

            svc_all = LinearSVC(C=bestC, max_iter=10000)  # use best C from grid search
            svc_all.fit(X_multi, y)
            y_pred_balanced_tweets_svc = svc_all.predict(Xn_multi)
            balanced_tweets_metrics_svc = compute_detailed_metrics(y_balanced_tweets, y_pred_balanced_tweets_svc, "LinearSVC")
            log_metrics(balanced_tweets_metrics_svc, "balanced_tweets articles")
            plot_confusion_matrix(y_balanced_tweets, y_pred_balanced_tweets_svc, "LinearSVC (balanced_tweets)")

            # Statistical comparison between tweets and balanced_tweets performance
            print("\nPerformance Comparison (Tweets vs balanced_tweets):")
            for model, tweets_metrics, balanced_tweets_metrics in [
                ("Bernoulli NB", metrics_bnb, balanced_tweets_metrics_bnb),
                ("Multinomial NB", metrics_mnb, balanced_tweets_metrics_mnb),
                ("LinearSVC", metrics_svc, balanced_tweets_metrics_svc)
            ]:
                print(f"\n{model}:")
                print(f"  Tweets F1: {tweets_metrics['macro_f1']:.4f}")
                print(f"  balanced_tweets F1:   {balanced_tweets_metrics['macro_f1']:.4f}")
                print(f"  Delta:     {balanced_tweets_metrics['macro_f1'] - tweets_metrics['macro_f1']:.4f}")
        else:
            print('balanced_tweets dataset not provided; skipping balanced_tweets evaluation.')

        results.append({
            'variant': name,
            'vocab_size': len(vocab),
            'tweets_metrics': {
                'bernoulli_nb': metrics_bnb,
                'multinomial_nb': metrics_mnb,
                'linear_svc': metrics_svc
            },
            'balanced_tweets_metrics': {
                'bernoulli_nb': balanced_tweets_metrics_bnb if 'balanced_tweets_metrics_bnb' in locals() else None,
                'multinomial_nb': balanced_tweets_metrics_mnb if 'balanced_tweets_metrics_mnb' in locals() else None,
                'linear_svc': balanced_tweets_metrics_svc if 'balanced_tweets_metrics_svc' in locals() else None
            },
            'top_words': top_words,
            'svm_grid_search': {
                'best_params': grid.best_params_,
                'cv_results': {
                    metric: float(grid.cv_results_[f'mean_test_{metric}'][grid.best_index_])
                    for metric in ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
                }
            }
        })

    # Save results
    outp = os.path.join(DATA_DIR,'experiment_results.json')
    with open(outp,'w') as f:
        json.dump(results, f, indent=2)
    print('\nSaved experiment results to', outp)


if __name__=='__main__':
    # First create/update the test dataset
    create_test_dataset()
    # Then run the experiments
    run_experiments()
