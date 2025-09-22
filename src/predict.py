import os
import pickle
import re

# Function to clean text (same as train.py)
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = " ".join([w for w in text.split() if w not in ENGLISH_STOP_WORDS])
    return text

def main():
    # Load trained model
    model_path = os.path.join(os.path.dirname(__file__), "..", "models", "expense_model.pkl")
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    print("✅ Model loaded successfully!")

    while True:
        expense = input("\nEnter expense description (or type 'exit' to quit): ")
        if expense.lower() == "exit":
            break
        cleaned_expense = clean_text(expense)
        prediction = model.predict([cleaned_expense])[0]
        print(f"Predicted Category: {prediction}")

if __name__ == "__main__":
    main()