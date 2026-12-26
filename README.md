# ML-Miniproject
For the ML miniproject/assignment on classification of political tweets

## Data Setup
Large raw CSV/JSON tweet datasets (`data/congress_tweets_2021_Q1.csv`, `data/tweets_json/`, and the duplicate `tweets_json/` directory) were removed from git history to keep the repository lightweight.

To reproduce runs locally:
- Place `congress_tweets_2021_Q1.csv` and the daily JSON files (`tweets_json/`) under `data/`, **or**
- Run `create_dataset.py` to download/build the dataset from `alexlitel/congresstweets` (`https://raw.githubusercontent.com/alexlitel/congresstweets/master/data/`).
