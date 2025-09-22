from flask import Flask, render_template, request
import os
import pickle
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

app = Flask(__name__)

# Load trained model
model_path = os.path.join(os.path.dirname(__file__), "models", "expense_model.pkl")
with open(model_path, "rb") as f:
    model = pickle.load(f)

# Text preprocessing function
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = " ".join([w for w in text.split() if w not in ENGLISH_STOP_WORDS])
    return text

# Store past predictions
past_predictions = []

# Define categories
categories = ["Food", "Travel", "Shopping", "Entertainment", "Bills"]

@app.route("/", methods=["GET", "POST"])
def index():
    global past_predictions
    category = None

    if request.method == "POST":
        expense = request.form.get("description")  # Updated key to match HTML input
        if expense:
            cleaned_expense = clean_text(expense)
            category = model.predict([cleaned_expense])[0]
            # Store the new prediction
            past_predictions.insert(0, {'expense': expense, 'category': category})

    return render_template("index.html", category=category, past_predictions=past_predictions, categories=categories)

if __name__ == "__main__":
    app.run(debug=True)