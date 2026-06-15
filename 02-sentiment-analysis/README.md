# Play Store Review Sentiment Analysis

End-to-end NLP project: scraping app reviews from the Google Play Store and training sentiment
classification models on the resulting text data.

## Contents
- `1_scraping_playstore.ipynb` — scrapes app reviews from the Google Play Store and builds the
  raw dataset
- `2_sentiment_analysis.ipynb` — text preprocessing, TF-IDF feature extraction, and training of
  sentiment classification models
- `dataset_sentiment.csv` — scraped and labeled review dataset
- `tfidf_vectorizer.pkl` — fitted TF-IDF vectorizer
- `sentiment_model.pkl`, `svm_model.pkl`, `rf_model.pkl` — trained sentiment classification
  models (different algorithms compared)
- `requirements.txt` — Python dependencies

## How to run
1. Install dependencies: `pip install -r requirements.txt`
2. (Optional) Run `1_scraping_playstore.ipynb` to re-scrape fresh review data
3. Run `2_sentiment_analysis.ipynb` to preprocess the data and train/evaluate the sentiment
   models
