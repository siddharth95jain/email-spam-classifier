# Email/SMS Spam Classifier

A web app that predicts whether a message is spam, built with Python and Streamlit.

## How it works
1. Text is lowercased, tokenized, cleaned of stop words and punctuation, and stemmed.
2. It is converted to numbers using TF-IDF (3000 features).
3. A Multinomial Naive Bayes model classifies it.

## Results (test set)
- Accuracy: 97%
- Precision: 100%

## Dataset
SMS Spam Collection from the UCI Machine Learning Repository.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```