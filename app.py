from flask import Flask, render_template, request, jsonify
import yfinance as yf
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import tweepy
from sklearn.preprocessing import RobustScaler
import pickle
from tensorflow.keras.models import load_model
import tensorflow as tf
import joblib
from datetime import datetime, timedelta

# ─────────────── FLASK SETUP ─────────────── #
app = Flask(__name__)

# ─────────────── LOAD MODEL + SCALERS ─────────────── #
class SliceLastFive(tf.keras.layers.Layer):

    def call(self, x):

        return x[:, -5:, :]
    

model = load_model("stock_predictor.keras", custom_objects={'SliceLastFive': SliceLastFive})

# Load feature scalers
with open("feature_scalers.pkl", "rb") as f:
    feature_scalers = joblib.load(f)

# Load target scaler
with open("y_scaler.pkl", "rb") as f:
    y_scaler = joblib.load(f)

# ─────────────── FINBERT SETUP ─────────────── #
MODEL_NAME = "yiyanghkust/finbert-tone"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
finbert = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
finbert.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
finbert.to(device)

# ─────────────── TWITTER API KEYS ─────────────── #
# (replace with your own keys)
import constants as ct
auth = tweepy.OAuthHandler(ct.consumer_key, ct.consumer_secret)
auth.set_access_token(ct.access_token, ct.access_token_secret)
api = tweepy.API(auth)

# ─────────────── CONFIG ─────────────── #
SEQUENCE_LENGTH = 20
FEATURE_COLS = [
    "Open", "High", "Low", "Close", "Adj Close", "Volume",
    "fin_pos", "fin_neg", "fin_neu", "tweet_count"
]


# ─────────────── UTILITIES ─────────────── #
def get_finbert_scores(text):
    """Return FinBERT sentiment scores for a given text."""
    inputs = tokenizer(
        text, return_tensors="pt", truncation=True,
        padding=True, max_length=128
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = finbert(**inputs).logits
    probs = torch.softmax(logits, dim=-1).cpu().numpy().squeeze()
    return {"fin_pos": float(probs[0]), "fin_neg": float(probs[1]), "fin_neu": float(probs[2])}


# def get_twitter_sentiment(symbol):
#     """Fetch latest tweets and aggregate FinBERT sentiment."""
#     tweets = tweepy.Cursor(api.search_tweets, q=symbol, lang="en", tweet_mode="extended").items(100)
#     fin_pos, fin_neg, fin_neu, count = 0, 0, 0, 0
#     for tweet in tweets:
#         text = tweet.full_text
#         scores = get_finbert_scores(text)
#         fin_pos += scores["fin_pos"]
#         fin_neg += scores["fin_neg"]
#         fin_neu += scores["fin_neu"]
#         count += 1
#     if count == 0:
#         return 0, 0, 0, 0
#     return fin_pos, fin_neg, fin_neu, count

def get_twitter_sentiment(symbol):
    print(f"⚠️ Twitter API access unavailable — using neutral sentiment for {symbol}")
    return 0, 0, 0, 0


# def prepare_data_for_prediction(ticker):
#     """Fetch stock + tweets, merge, and build the input window."""
#     end = datetime.now()
#     start = end - timedelta(days=60)  # fetch last ~2 months
#     df = yf.download(ticker, start=start, end=end)
#     df.reset_index(inplace=True)

#     # Add placeholders
#     df["Date_only"] = df["Date"].dt.date
#     df["Stock Name"] = ticker

#     # Get aggregated tweet sentiment for recent days
#     sentiments = []
#     for date in df["Date_only"].unique():
#         fin_pos, fin_neg, fin_neu, count = get_twitter_sentiment(ticker)
#         sentiments.append({
#             "Date_only": date,
#             "fin_pos": fin_pos,
#             "fin_neg": fin_neg,
#             "fin_neu": fin_neu,
#             "tweet_count": count
#         })

#     sent_df = pd.DataFrame(sentiments)


#     df["Date_only"] = pd.to_datetime(df["Date_only"]).dt.date
#     sent_df["Date_only"] = pd.to_datetime(sent_df["Date_only"]).dt.date
#     merged = df.merge(sent_df, on="Date_only", how="left").fillna(0)

#     # Take last SEQUENCE_LENGTH rows
#     recent = merged.tail(SEQUENCE_LENGTH)

#     # Apply per-column scaling
#     for col in FEATURE_COLS:
#         scaler = feature_scalers[col]
#         recent[col] = scaler.transform(recent[[col]])

#     # Reshape to (1, 20, 10)
#     X_input = recent[FEATURE_COLS].values.reshape(1, SEQUENCE_LENGTH, len(FEATURE_COLS))
#     return X_input



def prepare_data_for_prediction(ticker):
    """Fetch stock + tweets, merge, and build the input window."""
    end = datetime.now()
    start = end - timedelta(days=60)

    # ✅ Download data (flattened)
    df = yf.download(ticker, start=start, end=end, group_by="ticker")

    # --- flatten columns completely ---
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ['_'.join([str(c) for c in col if c]).strip() for col in df.columns.values]
    else:
        df.columns = [str(c).strip() for c in df.columns]

    # --- Reset index and add Date column ---
    if "Date" not in df.columns:
        df.reset_index(inplace=True)
    else:
        df["Date"] = pd.to_datetime(df["Date"])

    df["Date_only"] = df["Date"].dt.date
    df["Stock Name"] = ticker

    # ✅ Normalize the yfinance column names
    rename_map = {}
    for col in df.columns:
        c = col.lower()
        if "open" in c:
            rename_map[col] = "Open"
        elif "high" in c:
            rename_map[col] = "High"
        elif "low" in c:
            rename_map[col] = "Low"
        elif "close" in c and "adj" not in c:
            rename_map[col] = "Close"
        elif "adj" in c:
            rename_map[col] = "Adj Close"
        elif "volume" in c:
            rename_map[col] = "Volume"

    df.rename(columns=rename_map, inplace=True)

    # ✅ Verify all required columns exist
    missing = [c for c in ["Open", "High", "Low", "Close", "Adj Close", "Volume"] if c not in df.columns]
    for m in missing:
        df[m] = df["Close"] if "Close" in df.columns else 0

    # --- get twitter sentiment ---
    sentiments = []
    for date in df["Date_only"].unique():
        fin_pos, fin_neg, fin_neu, count = get_twitter_sentiment(ticker)
        sentiments.append({
            "Date_only": date,
            "fin_pos": fin_pos,
            "fin_neg": fin_neg,
            "fin_neu": fin_neu,
            "tweet_count": count
        })

    sent_df = pd.DataFrame(sentiments)
    df["Date_only"] = pd.to_datetime(df["Date_only"]).dt.date
    sent_df["Date_only"] = pd.to_datetime(sent_df["Date_only"]).dt.date

    merged = pd.merge(df, sent_df, on="Date_only", how="left").fillna(0)

    # --- Take last SEQUENCE_LENGTH days ---
    recent = merged.tail(SEQUENCE_LENGTH).copy()

    # --- Apply feature scalers safely ---
    for col in FEATURE_COLS:
        if col in recent.columns:
            recent[col] = feature_scalers[col].transform(recent[[col]])
        else:
            recent[col] = 0  # fallback if missing

    # --- Reshape for model ---
    X_input = recent[FEATURE_COLS].values.reshape(1, SEQUENCE_LENGTH, len(FEATURE_COLS))
    return X_input





# ─────────────── ROUTES ─────────────── #
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    ticker = request.form["ticker"].upper()

    try:
        X_input = prepare_data_for_prediction(ticker)
        pred_scaled = model.predict(X_input)
        pred_raw = y_scaler.inverse_transform(pred_scaled)
        result = round(float(pred_raw[0, 0]), 2)
        return jsonify({
            "ticker": ticker,
            "predicted_close": result,
            "message": f"Predicted next-day closing price for {ticker}: {result}"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ─────────────── MAIN ─────────────── #
if __name__ == "__main__":
    app.run(debug=True)
