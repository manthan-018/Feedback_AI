import os
import sqlite3
import base64
import re
from io import BytesIO
from flask import Flask, render_template, request, jsonify, abort, Response
from dotenv import load_dotenv
from sendgrid import SendGridAPIClient
from sendgrid.helpers.mail import Mail
from twilio.rest import Client
from sentiment_analyzer import analyze_sentiment
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import requests
import logging

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

app = Flask(__name__)

# Database (writable on AWS /tmp)
DB_PATH = "/tmp/feedback.db" if 'EB' in os.environ else "feedback.db"
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
cur = conn.cursor()
cur.execute('''
    CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        text TEXT,
        sentiment TEXT,
        score REAL,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        escalated INTEGER DEFAULT 0
    )
''')
conn.commit()

# Helpers
def send_response(email: str, phone: str, message: str):
    if email and os.getenv('SENDGRID_API_KEY'):
        try:
            sg = SendGridAPIClient(os.getenv('SENDGRID_API_KEY'))
            mail = Mail(
                from_email='no-reply@yourcompany.com',
                to_emails=email,
                subject='Feedback Response',
                plain_text_content=message
            )
            sg.send(mail)
            logger.info(f"Email sent to {email}")
        except Exception as e:
            logger.error(f"Email failed: {e}")

    if phone and os.getenv('TWILIO_SID'):
        try:
            client = Client(os.getenv('TWILIO_SID'), os.getenv('TWILIO_AUTH_TOKEN'))
            client.messages.create(body=message,
                                   from_=os.getenv('TWILIO_PHONE'),
                                   to=phone)
            logger.info(f"SMS sent to {phone}")
        except Exception as e:
            logger.error(f"SMS failed: {e}")

def escalate_to_support(text: str, fid: int):
    if os.getenv('SENDGRID_API_KEY') and os.getenv('SUPPORT_EMAIL'):
        try:
            sg = SendGridAPIClient(os.getenv('SENDGRID_API_KEY'))
            body = f"🚨 Negative feedback #{fid}\n\nText: {text}\n\nAction Required!"
            mail = Mail(
                from_email='system@yourcompany.com',
                to_emails=os.getenv('SUPPORT_EMAIL'),
                subject=f'URGENT: Negative Feedback #{fid}',
                plain_text_content=body
            )
            sg.send(mail)
            cur.execute("UPDATE feedback SET escalated = 1 WHERE id = ?", (fid,))
            conn.commit()
            logger.info(f"Escalated #{fid} to support")
        except Exception as e:
            logger.error(f"Escalation failed: {e}")

# Routes
@app.route("/", methods=["GET"])
@app.route("/submit", methods=["GET"])
def submit_form():
    return render_template("submit.html")

@app.route("/results", methods=["POST"])
def results():
    text = request.form.get("text")
    if not text or not text.strip():
        return render_template("submit.html", error="Feedback text is required")

    sentiment, score = analyze_sentiment(text)

    cur.execute("INSERT INTO feedback (text, sentiment, score) VALUES (?, ?, ?)",
                (text, sentiment, score))
    conn.commit()
    fid = cur.lastrowid

    msgs = {
        "positive": "Thank you for your positive feedback! 😊",
        "negative": "We're sorry for the issue – our team is on it! 🔧",
        "neutral": "Thanks for your feedback! 🙏"
    }
    msg = msgs.get(sentiment, "Thanks for your feedback!")

    send_response(request.form.get("customer_email"), request.form.get("customer_phone"), msg)

    if sentiment == "negative":
        escalate_to_support(text, fid)

    return render_template("results.html", sentiment=sentiment, score=score, message=msg)

@app.route("/youtube", methods=["GET"])
def youtube_form():
    return render_template("youtube.html")

@app.route("/youtube_results", methods=["POST"])
def youtube_results():
    video_url = request.form.get("video_url")
    if not video_url:
        return render_template("youtube.html", error="Video URL or ID required")

    video_id_match = re.search(r"(?:v=|\/)([0-9A-Za-z_-]{11}).*", video_url)
    if not video_id_match:
        return render_template("youtube.html", error="Invalid YouTube video URL or ID")

    video_id = video_id_match.group(1)

    api_key = os.getenv("YOUTUBE_API_KEY")
    if not api_key:
        return render_template("youtube.html", error="YouTube API key not configured")

    base_url = "https://www.googleapis.com/youtube/v3/commentThreads"
    comments = []
    next_page_token = None

    for _ in range(4):
        params = {
            'part': 'snippet',
            'videoId': video_id,
            'key': api_key,
            'maxResults': 50,
            'order': 'time',
            'pageToken': next_page_token if next_page_token else ''
        }

        response = requests.get(base_url, params=params)
        if response.status_code != 200:
            return render_template("youtube.html", error="Failed to fetch comments")

        data = response.json()
        items = data.get('items', [])

        for item in items:
            snippet = item['snippet']['topLevelComment']['snippet']
            comment_text = snippet['textDisplay']
            if comment_text.strip():
                sentiment, score = analyze_sentiment(comment_text)
                comments.append({
                    'author': snippet['authorDisplayName'],
                    'text': comment_text[:100] + "..." if len(comment_text) > 100 else comment_text,
                    'sentiment': sentiment,
                    'score': score
                })

        next_page_token = data.get('nextPageToken')
        if not next_page_token:
            break

    if not comments:
        return render_template("youtube.html", error="No comments found for this video")

    total = len(comments)
    positive = sum(1 for c in comments if c['sentiment'] == 'positive')
    negative = sum(1 for c in comments if c['sentiment'] == 'negative')
    neutral = total - positive - negative
    avg_score = sum(c['score'] for c in comments) / total if total > 0 else 0

    cur.execute("INSERT INTO feedback (text, sentiment, score) VALUES (?, ?, ?)",
                (f"YouTube {video_id} - {total} comments", "mixed", avg_score))
    conn.commit()

    return render_template("youtube_results.html", comments=comments, total=total, positive=positive, negative=negative, neutral=neutral, avg_score=avg_score, video_id=video_id)

@app.route("/dashboard", methods=["GET"])
def dashboard():
    return render_template("dashboard.html")

@app.route("/analytics", methods=["GET"])
def analytics():
    df = pd.read_sql_query("SELECT * FROM feedback ORDER BY timestamp DESC", conn)
    if df.empty:
        return jsonify({"trends": {}, "themes": [], "metrics": {}, "chart": ""})

    trends = df['sentiment'].value_counts().to_dict()

    themes = []
    neg = df[df['sentiment'] == 'negative']
    if len(neg) > 0:
        try:
            vec = CountVectorizer(stop_words='english', max_features=100)
            X = vec.fit_transform(neg['text'])
            n_topics = min(3, len(neg))
            lda = LatentDirichletAllocation(n_components=n_topics, random_state=42)
            lda.fit(X)
            for i, topic in enumerate(lda.components_):
                words = [vec.get_feature_names_out()[idx] for idx in topic.argsort()[-5:]]
                themes.append(f"Theme {i+1}: {' '.join(words)}")
        except Exception as e:
            logger.warning(f"LDA failed: {e}")
            themes = ["Unable to compute themes"]

    metrics = {
        "total": len(df),
        "positive": trends.get("positive", 0),
        "negative": trends.get("negative", 0),
        "neutral": trends.get("neutral", 0),
        "avg_score": round(df['score'].mean(), 3),
        "escalated": int(df['escalated'].sum())
    }

    fig, ax = plt.subplots(figsize=(6, 6))
    counts = df['sentiment'].value_counts()
    colors = {"positive": "#4CAF50", "neutral": "#FFC107", "negative": "#F44336"}
    ax.pie(
        counts.values,
        labels=counts.index,
        autopct='%1.1f%%',
        colors=[colors.get(s, "#ccc") for s in counts.index],
        startangle=90
    )
    ax.set_title("Sentiment Distribution")
    buf = BytesIO()
    plt.savefig(buf, format="png", bbox_inches='tight')
    buf.seek(0)
    chart_b64 = base64.b64encode(buf.read()).decode()
    plt.close(fig)

    return jsonify({
        "trends": trends,
        "themes": themes,
        "metrics": metrics,
        "chart": chart_b64
    })

@app.route("/recent", methods=["GET"])
def recent_feedback():
    df = pd.read_sql_query("SELECT id, text, sentiment, score, escalated, timestamp FROM feedback ORDER BY timestamp DESC LIMIT 10", conn)
    return jsonify(df.to_dict('records'))

# For AWS EB
application = app

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), debug=True)