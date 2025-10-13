import csv

# Read the content from 'news_articles.csv' (assumed to be in the correct comma-separated format)
with open("news_articles.txt", "r", encoding="utf-8") as infile:
    lines = infile.readlines()

# Write to a new CSV file with proper CSV formatting
with open("output_tweets.csv", "w", encoding="utf-8", newline='') as outfile:
    writer = csv.writer(outfile)
    for line in lines:
        # Split only on the first three commas to protect text fields containing commas
        cols = line.rstrip('\n').split(",", 3)
        # Further split the last column in case label contains comma (very rare, but safe)
        if len(cols) > 4:
            cols = cols[:3] + [",".join(cols[3:])]
        writer.writerow(cols)
