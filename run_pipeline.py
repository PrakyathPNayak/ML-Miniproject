"""
Pipeline for classifying political texts by party affiliation.
Handles data preprocessing, feature extraction, and model evaluation
with built-in class balancing and data leakage prevention.
"""

import os
import json
import random
from datetime import datetime
from typing import Dict, List

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, BernoulliNB
from sklearn.svm import LinearSVC

# Configuration
RANDOM_STATE = 42                        # Fixed seed for reproducibility
DATA_DIR = os.path.join(os.path.expanduser('~'), 'data')
TWEETS_CSV = os.path.join(DATA_DIR, 'congress_tweets_2021_Q1.csv')     # Main dataset
ARTICLES_CSV = os.path.join(DATA_DIR, 'balanced_tweets_articles.csv')   # Test articles
HANDLES_PARTY_CSV = os.path.join(DATA_DIR, 'handles_party.csv')        # Party mappings
RESULTS_DIR = os.path.join(DATA_DIR, 'results')                        # Output directory

# Set global random seeds
np.random.seed(RANDOM_STATE)
random.seed(RANDOM_STATE)

# Import our preprocessing functions from ML_miniproject
from ML_miniproject import (
    clean_text, build_vocabulary, compute_detailed_metrics,
    texts_to_bernoulli, texts_to_multinomial,
    BernoulliNBFromScratch, MultinomialNBFromScratch,
    load_handles_party
)

def ensure_dirs():
    """Create necessary directories."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

def load_data() -> tuple:
    """Load and preprocess raw data."""
    if not os.path.exists(TWEETS_CSV):
        raise FileNotFoundError(f"Missing tweets data file: {TWEETS_CSV}")
        
    tweets_df = pd.read_csv(TWEETS_CSV)
    articles_df = pd.read_csv(ARTICLES_CSV) if os.path.exists(ARTICLES_CSV) else None
    
    # Load party mapping
    if not os.path.exists(HANDLES_PARTY_CSV):
        raise FileNotFoundError(f"Missing handles party mapping file: {HANDLES_PARTY_CSV}")
        
    print(f"Loading party mappings from {HANDLES_PARTY_CSV}")
    handle_party_map = load_handles_party(HANDLES_PARTY_CSV)
    print(f"Loaded {len(handle_party_map)} handle->party mappings")
    
    # Map handles to parties
    tweets_df['party'] = tweets_df['handle'].map(handle_party_map)
    
    # Filter out tweets without party labels
    n_before = len(tweets_df)
    tweets_df = tweets_df.dropna(subset=['party'])
    n_after = len(tweets_df)
    print(f"Filtered {n_before - n_after} tweets without party labels")
    
    # Basic validation
    print(f"Loaded {len(tweets_df)} tweets")
    print("Party distribution:")
    print(tweets_df['party'].value_counts(normalize=True))
    
    if articles_df is not None:
        print(f"Loaded {len(articles_df)} articles")
        print("Article label distribution:")
        print(articles_df['label'].value_counts(normalize=True))
    
    return tweets_df, articles_df

def preprocess_text(df: pd.DataFrame, variant: Dict, text_col: str = 'text', debug: bool = False) -> pd.DataFrame:
    """Clean text data with configurable preprocessing and empty text handling.
    
    Args:
        df: Input DataFrame
        variant: Cleaning configuration dict
        text_col: Text column name
        debug: Enable debug output
    Returns:
        DataFrame with 'clean' column
    """
    df = df.copy()  # Avoid SettingWithCopyWarning
    
    # Count initial empty/NA texts
    n_empty_before = df[text_col].isna().sum() + (df[text_col].str.strip() == '').sum()
    if n_empty_before > 0:
        print(f"Warning: Found {n_empty_before} empty/NA texts before preprocessing")
    
    # Clean texts with parameter validation
    if debug:
        # Debug first row only
        first_text = df[text_col].iloc[0]
        print("\nDebugging first text cleaning:")
        print("Original:", first_text)
        clean_result = clean_text(
            first_text,
            remove_handles=variant['params']['remove_handles'],
            remove_hashtags=variant['params']['remove_hashtags'],
            remove_punct=variant['params']['remove_punct'],
            debug=True
        )
        print("Cleaned:", clean_result)
        
    # Process all texts without debug flag
    df['clean'] = df[text_col].fillna('').apply(lambda t: clean_text(
        t,
        remove_handles=variant['params']['remove_handles'],
        remove_hashtags=variant['params']['remove_hashtags'],
        remove_punct=variant['params']['remove_punct'],
        debug=False
    ))
    
    # Handle empty texts after cleaning
    n_empty_after = (df['clean'].str.strip() == '').sum()
    if n_empty_after > n_empty_before:
        print(f"Warning: Preprocessing created {n_empty_after - n_empty_before} new empty texts")
        
        # For texts that became empty, use original with minimal cleaning
        empty_mask = df['clean'].str.strip() == ''
        df.loc[empty_mask, 'clean'] = df.loc[empty_mask, text_col].fillna('').apply(
            lambda t: clean_text(
                t,
                remove_handles=False,  # Keep more content
                remove_hashtags=False,
                remove_punct=True,     # Just normalize punctuation
                debug=False
            )
        )
        
        # Double check remaining empty texts
        n_still_empty = (df['clean'].str.strip() == '').sum()
        if n_still_empty > 0:
            print(f"Warning: Still have {n_still_empty} empty texts after fallback cleaning")
            # Use a special token for any remaining empty texts
            df.loc[df['clean'].str.strip() == '', 'clean'] = '[EMPTY]'
    
    return df

def create_preprocessing_variants() -> List[Dict]:
    """Define text cleaning variants: max cleaning, no cleaning, and selective cleaning.
    Returns list of preprocessing configurations."""
    return [
        {
            'name': 'no_handles_no_hashtags_no_punct',
            'params': {
                'remove_handles': True,
                'remove_hashtags': True,
                'remove_punct': True
            }
        },
        {
            'name': 'keep_all',
            'params': {
                'remove_handles': False,
                'remove_hashtags': False,
                'remove_punct': False
            }
        },
        {
            'name': 'keep_hashtags',
            'params': {
                'remove_handles': True,
                'remove_hashtags': False,
                'remove_punct': True
            }
        }
    ]

def run_pipeline():
    """Execute full classification pipeline."""
    print("Starting political text classification pipeline...")
    ensure_dirs()
    
    # Load data
    tweets_df, articles_df = load_data()
    
    if len(tweets_df) == 0:
        raise ValueError("No tweets with party labels found. Cannot proceed.")
    
    # Get preprocessing variants
    variants = create_preprocessing_variants()
    
    # Store results for all variants
    all_results = []
    
    # First preprocess all texts to ensure consistent cleaning across splits
    tweets_df_cleaned = tweets_df.copy()  # Create copy to avoid modifying original
    articles_df_cleaned = articles_df.copy() if articles_df is not None else None
    
    for variant in variants:
        print(f"\nProcessing variant: {variant['name']}")
        
        # Clean text with improved handling of empty texts
        print(f"\nPreprocessing tweets with variant: {variant['name']}")
        tweets_df_cleaned = preprocess_text(
            tweets_df_cleaned, 
            variant,
            debug=(variant == variants[0])  # Debug first variant only
        )
        
        if articles_df_cleaned is not None:
            articles_df_cleaned = preprocess_text(articles_df_cleaned, variant, debug=False)
        
        # Create stratified train/test split by handle
        handles = tweets_df_cleaned['handle'].unique()
        handle_party = tweets_df_cleaned.groupby('handle')['party'].first()
        train_handles, test_handles = train_test_split(
            handles,
            test_size=0.2,
            random_state=RANDOM_STATE,
            stratify=handle_party.values
        )
        
        # Split data ensuring no handle overlap
        train_df = tweets_df_cleaned[tweets_df_cleaned['handle'].isin(train_handles)]
        test_df = tweets_df_cleaned[tweets_df_cleaned['handle'].isin(test_handles)]
        
        print("\n=== Data Split Statistics ===")
        print(f"Training handles: {len(train_handles)}")
        print(f"Test handles: {len(test_handles)}")
        print("\nClass distribution:")
        print("Training:", train_df['party'].value_counts(normalize=True))
        print("Test:", test_df['party'].value_counts(normalize=True))
        
        # Create TF-IDF features for all datasets
        print("\nCreating TF-IDF features...")
        vectorizer = TfidfVectorizer(
            max_features=15000,
            min_df=3,
            token_pattern=r'(?u)\b\w+\b',
            use_idf=True,
            norm='l2'
        )
        
        # Fit vectorizer only on training data
        X_train_tfidf = vectorizer.fit_transform(train_df['clean'])
        print(f'Vocabulary size: {len(vectorizer.vocabulary_)}')
        print('Non-zero features per sample (avg):', X_train_tfidf.nnz / X_train_tfidf.shape[0])
        
        # Transform test data using fitted vectorizer
        X_test_tfidf = vectorizer.transform(test_df['clean'])
        
        # Create binary and count features
        print("\nCreating binary and count features...")
        # Training features
        X_train_bern = (X_train_tfidf > 0).astype(np.int8)
        X_train_multi = X_train_tfidf.copy()
        y_train = train_df['party'].values
        
        # Test features
        X_test_bern = (X_test_tfidf > 0).astype(np.int8)
        X_test_multi = X_test_tfidf.copy()
        y_test = test_df['party'].values
        
        if articles_df_cleaned is not None:
            X_articles_tfidf = vectorizer.transform(articles_df_cleaned['clean'])
            X_articles_bern = (X_articles_tfidf > 0).astype(np.int8)
            X_articles_multi = X_articles_tfidf.copy()
            y_articles = articles_df_cleaned['label'].values
            
        # Define models and their corresponding features
        model_configs = [
            {
                'name': 'bernoulli_nb',
                'model': BernoulliNB(alpha=1.0),
                'X_train': X_train_bern,
                'X_test': X_test_bern,
                'y_train': y_train,
                'y_test': y_test,
                'X_articles': X_articles_bern if articles_df_cleaned is not None else None,
                'y_articles': y_articles if articles_df_cleaned is not None else None,
                'feature_type': 'binary'
            },
            {
                'name': 'multinomial_nb',
                'model': MultinomialNB(alpha=1.0),
                'X_train': X_train_multi,
                'X_test': X_test_multi,
                'y_train': y_train,
                'y_test': y_test,
                'X_articles': X_articles_multi if articles_df_cleaned is not None else None,
                'y_articles': y_articles if articles_df_cleaned is not None else None,
                'feature_type': 'tf-idf'
            },
            {
                'name': 'linear_svc',
                'model': LinearSVC(
                    max_iter=10000,
                    random_state=RANDOM_STATE,
                    class_weight='balanced',
                    dual='auto'
                ),
                'X_train': X_train_multi,
                'X_test': X_test_multi,
                'y_train': y_train,
                'y_test': y_test,
                'X_articles': X_articles_multi if articles_df_cleaned is not None else None,
                'y_articles': y_articles if articles_df_cleaned is not None else None,
                'feature_type': 'tf-idf'
            }
        ]
        
        variant_results = []
        
        for config in model_configs:
            # Evaluate base model performance
            print(f"\nEvaluating {config['name']} with {config['feature_type']} features...")
            
            # Train the model and time it
            start_time = datetime.now()
            config['model'].fit(config['X_train'], config['y_train'])
            train_time = (datetime.now() - start_time).total_seconds()
            
            # Make predictions
            y_pred = config['model'].predict(config['X_test'])
            test_metrics = compute_detailed_metrics(config['y_test'], y_pred, config['name'])
            
            # Compute chi-square test between true and predicted labels
            observed_freqs = pd.Series(y_pred).value_counts()
            expected_freqs = pd.Series(config['y_test']).value_counts()
            chi2, p_value = stats.chisquare(
                observed_freqs.reindex(expected_freqs.index).values,
                expected_freqs.values
            )
            
            # Add additional metrics
            test_metrics.update({
                'training_time': train_time,
                'chi_square': float(chi2),
                'p_value': float(p_value)
            })
            
            # Evaluate on articles if available
            article_metrics = None
            if config['X_articles'] is not None:
                y_pred_articles = config['model'].predict(config['X_articles'])
                
                # Group predictions by article if we have article IDs
                if hasattr(articles_df_cleaned, 'id'):
                    article_preds = pd.DataFrame({
                        'id': articles_df_cleaned['id'],
                        'true_label': config['y_articles'],
                        'predicted': y_pred_articles
                    })
                    
                    # Use majority voting for article-level predictions
                    article_preds = article_preds.groupby('id').agg({
                        'true_label': lambda x: pd.Series.mode(x)[0],
                        'predicted': lambda x: pd.Series.mode(x)[0]
                    })
                    
                    article_metrics = compute_detailed_metrics(
                        article_preds['true_label'], 
                        article_preds['predicted'],
                        f"{config['name']}_articles"
                    )
                else:
                    article_metrics = compute_detailed_metrics(
                        config['y_articles'],
                        y_pred_articles,
                        f"{config['name']}_articles"
                    )
            
            # Save results
            result = {
                'model': config['name'],
                'preprocessing': variant['name'],
                'feature_type': config['feature_type'],
                'test_metrics': test_metrics,
                'article_metrics': article_metrics,
                'model_params': {
                    'vocab_size': len(vectorizer.vocabulary_),
                    'feature_sparsity': X_train_tfidf.nnz / (X_train_tfidf.shape[0] * X_train_tfidf.shape[1])
                }
            }
            
            variant_results.append(result)
            
            # Print results
            print(f"\nTest Set Results for {config['name']}:")
            print("------------------------")
            print(f"Training time: {train_time:.2f} seconds")
            print(f"Accuracy: {test_metrics['accuracy']:.4f}")
            print(f"Macro F1: {test_metrics['macro_f1']:.4f}")
            print(f"Chi-square statistic: {chi2:.4f}")
            print(f"P-value: {p_value:.4g}")
            
            print("\nPer-class metrics:")
            for party in ['Democrat', 'Republican']:
                print(f"\n{party}:")
                print(f"Precision: {test_metrics['per_class'][party]['precision']:.4f}")
                print(f"Recall: {test_metrics['per_class'][party]['recall']:.4f}")
                print(f"F1: {test_metrics['per_class'][party]['f1']:.4f}")
                
            if article_metrics:
                print(f"\nArticle Test Set Results for {config['name']}:")
                print("------------------------")
                print(f"Accuracy: {article_metrics['accuracy']:.4f}")
                print(f"Macro F1: {article_metrics['macro_f1']:.4f}")
                
            # Save model results
            output_path = os.path.join(
                RESULTS_DIR,
                f'{config["name"]}_{variant["name"]}_results.json'
            )
            with open(output_path, 'w') as f:
                json.dump(result, f, indent=2)
                
        all_results.extend(variant_results)
    
    # Save complete results
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    final_output = os.path.join(
        RESULTS_DIR,
        f'complete_results_{timestamp}.json'
    )
    with open(final_output, 'w') as f:
        json.dump(all_results, f, indent=2)
        
    print(f"\nComplete results saved to {final_output}")
    return all_results

if __name__ == '__main__':
    run_pipeline()