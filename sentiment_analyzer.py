from transformers import pipeline
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    sentiment_pipeline = pipeline(
        "sentiment-analysis",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest",
        device=-1
    )
    logger.info("Sentiment model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    sentiment_pipeline = None

def analyze_sentiment(feedback: str):
    if not feedback.strip():
        return "neutral", 0.5
    if sentiment_pipeline is None:
        return "neutral", 0.5
    result = sentiment_pipeline(feedback)[0]
    print(f"DEBUG - Model output: {result}")
    label = result['label'].upper()
    if label == "NEGATIVE":
        sentiment = "negative"
    elif label == "POSITIVE":
        sentiment = "positive"
    elif label == "NEUTRAL":
        sentiment = "neutral"
    else:
        label_map = {"LABEL_0": "negative", "LABEL_1": "neutral", "LABEL_2": "positive"}
        sentiment = label_map.get(label, "neutral")
    score = result['score']
    return sentiment, score