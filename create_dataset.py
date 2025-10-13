"""
Creates balanced test datasets from congressional tweets.
Handles tweet sampling, party balancing, and handle normalization.
"""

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

# Paths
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

def create_test_dataset():
    """Create balanced test dataset from congressional tweets."""
    try:
        # Read the original tweets
        tweets_df = pd.read_csv(TWEETS_CSV)
        print(f"Loaded {len(tweets_df)} tweets from {TWEETS_CSV}")
        
        # Create mappings
        test_handle_map = {k.lower(): v for k, v in TEST_HANDLES.items()}
        print(f"\nLooking for {len(test_handle_map)} handles...")
        
        # Normalize handles for matching
        tweets_df['handle_norm'] = tweets_df['handle'].str.lstrip('@').str.lower()
        tweets_df['handle_norm2'] = tweets_df['handle'].apply(normalize_handle)
        
        # Create test set dataframe
        test_tweets = []
        dem_count = 0
        rep_count = 0
        
        # Debug found handles
        found_handles = set()
        
        # Process each test handle
        for handle, party in test_handle_map.items():
            print(f"\nProcessing @{handle} ({party})...")
            original_handle = [k for k, v in TEST_HANDLES.items() if k.lower() == handle][0]
            
            # Try different forms of the handle
            handle_tweets = tweets_df[
                (tweets_df['handle_norm'] == handle) |
                (tweets_df['handle_norm2'] == handle)
            ]
            
            if not handle_tweets.empty:
                found_handles.add(original_handle)
                # Take up to 5 random tweets from each handle
                sample_size = min(5, len(handle_tweets))
                sampled_tweets = handle_tweets.sample(n=sample_size)
                print(f"  Found {len(handle_tweets)} tweets, sampled {sample_size}")
                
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
            else:
                print(f"  No tweets found for @{original_handle}")
                print(f"  Tried matching:")
                print(f"    - handle_norm: {handle}")
                unique_handles = tweets_df['handle_norm'].unique()
                close_matches = [h for h in unique_handles if handle in h or h in handle]
                if close_matches:
                    print(f"  Similar handles found: {close_matches}")
        
        # Print summary of found/missing handles
        print("\n=== Handle Processing Summary ===")
        print(f"Found handles ({len(found_handles)}/{len(TEST_HANDLES)}):")
        for handle in found_handles:
            print(f"  ✓ @{handle}")
        
        missing_handles = set(TEST_HANDLES.keys()) - found_handles
        if missing_handles:
            print(f"\nMissing handles ({len(missing_handles)}):")
            for handle in missing_handles:
                print(f"  ✗ @{handle}")
        
        if not test_tweets:
            raise ValueError("No tweets could be collected from the specified handles!")
            
        print(f"\nCollected tweets summary:")
        print(f"Democrats: {dem_count} tweets")
        print(f"Republicans: {rep_count} tweets")
        
        # Create initial dataset
        test_df = pd.DataFrame(test_tweets)
        
        if len(test_df['label'].unique()) < 2:
            # Debug information for single-party case
            only_party = test_df['label'].unique()[0]
            found_handles_party = {h: TEST_HANDLES[h] for h in found_handles}
            print("\nDebug: Handle mapping analysis")
            print(f"Found handles and their parties: {found_handles_party}")
            raise ValueError(f"Dataset only contains tweets from one party: {only_party}")
        
        # Ensure equal representation
        dem_tweets = test_df[test_df['label'] == 'Democrat']
        rep_tweets = test_df[test_df['label'] == 'Republican']
        
        if len(dem_tweets) == 0 or len(rep_tweets) == 0:
            found_by_party = {
                'Democrat': [h for h in found_handles if TEST_HANDLES[h] == 'Democrat'],
                'Republican': [h for h in found_handles if TEST_HANDLES[h] == 'Republican']
            }
            print("\nDebug: Found handles by party:")
            for party, handles in found_by_party.items():
                print(f"{party}: {handles}")
            raise ValueError("Missing tweets from one party!")
        
        # Take min number to ensure balance
        min_size = min(len(dem_tweets), len(rep_tweets))
        print(f"\nBalancing dataset to {min_size} tweets per party...")
        balanced_dem = dem_tweets.sample(n=min_size)
        balanced_rep = rep_tweets.sample(n=min_size)
        
        # Combine and shuffle
        final_df = pd.concat([balanced_dem, balanced_rep])
        final_df = final_df.sample(frac=1).reset_index(drop=True)
        
        # Save to CSV
        final_df.to_csv(balanced_tweets_CSV, index=False)
        print(f"\nSuccessfully created balanced test dataset with {len(final_df)} tweets")
        print("Party distribution:")
        print(final_df['label'].value_counts())
        return final_df
        
    except Exception as e:
        print(f"\nError creating test dataset: {str(e)}")
        print("Please check that:")
        print("1. The TWEETS_CSV file exists and contains tweets")
        print("2. The handles in TEST_HANDLES match the handles in the tweets")
        print("3. There are tweets available from both parties")
        raise
    return final_df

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
            break  # only remove one prefix
            
    # Remove common suffixes
    suffixes = ['gop', 'dems']
    for suffix in suffixes:
        if h.endswith(suffix):
            h = h[:-len(suffix)]
            break  # only remove one suffix
            
    # Special cases for institutional accounts
    special_cases = {
        'housejudiciary': 'housejudiciary',
        'judiciarygop': 'judiciarygop',
        'capac': 'capac'
    }
    if h in special_cases:
        return special_cases[h]
        
    return h.strip()