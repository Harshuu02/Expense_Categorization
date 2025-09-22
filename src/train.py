import os
import pandas as pd
import re
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# Function to clean text
def clean_text(text):
    text = text.lower()  # lowercase
    text = re.sub(r"[^a-zA-Z\s]", "", text)  # remove numbers & punctuation
    text = " ".join([w for w in text.split() if w not in ENGLISH_STOP_WORDS])  # remove stopwords
    return text

def main():
    # Load dataset
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "expenses.csv")
    df = pd.read_csv(data_path)

    df["Cleaned_Text"] = df["Expense_Description"].apply(clean_text)

    # Features & Labels
    X = df["Cleaned_Text"]
    y = df["Category"]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Pipeline: TF-IDF + Naive Bayes
    model = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words='english')),
        ("clf", MultinomialNB())
    ])

    # Train
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    # Save model
    models_dir = os.path.join(os.path.dirname(__file__), "..", "models")
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "expense_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    print(f"✅ Model training complete. Model saved to {model_path}")

if __name__ == "__main__":
    main()