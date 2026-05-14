"""
chatbot.py — AI Chatbot Core: NLP Pipeline + ML Intent Classifier
Author: Aryan Vishwakarma | O23BCA110203
Project: AI-Powered Customer Support Chatbot
"""

import json
import random
import pickle
import os
import nltk
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

# Download NLTK resources
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

MODEL_PATH = "model.pkl"
INTENTS_PATH = "intents.json"

stemmer = PorterStemmer()


def preprocess(text):
    """Tokenize, lowercase, and stem input text."""
    tokens = nltk.word_tokenize(text.lower())
    stemmed = [stemmer.stem(t) for t in tokens if t.isalnum()]
    return " ".join(stemmed)


def load_intents():
    with open(INTENTS_PATH, "r") as f:
        return json.load(f)["intents"]


def train_model():
    """Train intent classification model and save to disk."""
    intents = load_intents()

    X, y = [], []
    for intent in intents:
        for pattern in intent["patterns"]:
            X.append(preprocess(pattern))
            y.append(intent["tag"])

    # Train/test split for evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Pipeline: TF-IDF + Logistic Regression
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
        ("clf", LogisticRegression(max_iter=1000, C=10, solver="lbfgs"))
    ])
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n[MODEL TRAINED] Accuracy: {acc * 100:.1f}%")
    print(classification_report(y_test, y_pred, zero_division=0))

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    print(f"[MODEL SAVED] -> {MODEL_PATH}")
    return model


def load_model():
    """Load trained model from disk or train if not found."""
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    else:
        print("[INFO] No model found — training now...")
        return train_model()


class ChatBot:
    """Main chatbot class wrapping the NLP + ML pipeline."""

    CONFIDENCE_THRESHOLD = 0.35
    FALLBACK_RESPONSES = [
        "I'm not sure I understand. Could you rephrase that?",
        "Hmm, that's outside my knowledge. Please try asking differently.",
        "I didn't quite catch that. Could you be more specific?",
        "I'm still learning! For complex issues, I can connect you to a human agent.",
    ]

    def __init__(self):
        self.model = load_model()
        self.intents = load_intents()
        self.response_map = {
            intent["tag"]: intent["responses"]
            for intent in self.intents
        }
        print("[CHATBOT] Ready to serve!")

    def get_response(self, user_input):
        """
        Process user input and return (response, intent, confidence).
        """
        if not user_input.strip():
            return "Please type a message!", "none", 0.0

        processed = preprocess(user_input)

        # Predict intent with probability
        proba = self.model.predict_proba([processed])[0]
        classes = self.model.classes_
        best_idx = np.argmax(proba)
        confidence = proba[best_idx]
        intent = classes[best_idx]

        if confidence < self.CONFIDENCE_THRESHOLD:
            response = random.choice(self.FALLBACK_RESPONSES)
            return response, "unknown", float(confidence)

        responses = self.response_map.get(intent, self.FALLBACK_RESPONSES)
        response = random.choice(responses)
        return response, intent, float(confidence)


# Singleton instance
_bot_instance = None


def get_bot():
    global _bot_instance
    if _bot_instance is None:
        _bot_instance = ChatBot()
    return _bot_instance


if __name__ == "__main__":
    # Interactive CLI test
    bot = ChatBot()
    print("\n" + "=" * 60)
    print("  AI Customer Support Chatbot — CLI Mode")
    print("  Type 'quit' to exit")
    print("=" * 60 + "\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit", "bye"):
            print("Bot: Goodbye! Have a great day!")
            break
        response, intent, confidence = bot.get_response(user_input)
        print(f"Bot: {response}")
        print(f"     [Intent: {intent} | Confidence: {confidence:.0%}]\n")
