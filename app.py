from flask import Flask, render_template, request
import joblib
import re

# Load saved model, vectorizer, and label encoder
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
le = joblib.load("label_encoder.pkl")

# Flask app
app = Flask(__name__)

# Preprocess function
def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    return text

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        news_text = request.form["news"]
        processed_text = preprocess(news_text)
        prediction_num = model.predict(vectorizer.transform([processed_text]))[0]
        prediction = le.inverse_transform([prediction_num])[0]  # fake/real
    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
