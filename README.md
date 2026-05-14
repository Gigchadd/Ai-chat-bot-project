# AI-Powered Customer Support Chatbot
### Aryan Vishwakarma | O23BCA110203 | BCA — CU Online
### Senior Mentor: Vikas Kumar Atray

---

## Quick Start (3 steps)

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Run the app
```bash
python app.py
```

### Step 3 — Open in browser
```
http://localhost:5000
```

---

## Project Structure

```
chatbot/
│
├── app.py            ← Flask server (run this!)
├── chatbot.py        ← NLP + ML engine
├── database.py       ← SQLite conversation logger
├── intents.json      ← Training data (10 intent categories)
├── requirements.txt  ← Dependencies
├── model.pkl         ← Auto-generated after first run
├── conversations.db  ← Auto-generated SQLite database
│
└── templates/
    ├── index.html    ← Chat UI
    └── admin.html    ← Admin dashboard
```

---

## Features

- 10 intent categories: greeting, order tracking, complaint, return, payment, FAQ, etc.
- TF-IDF + Logistic Regression ML pipeline
- Real-time chat UI with confidence scores
- SQLite conversation logging
- Admin dashboard at /admin
- 24/7 availability simulation

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.10+ |
| Web Framework | Flask 2.3 |
| NLP | NLTK (tokenizer, stemmer) |
| ML Model | scikit-learn (Logistic Regression) |
| Feature Extraction | TF-IDF Vectorizer |
| Database | SQLite |
| Frontend | HTML5 + CSS3 + Vanilla JS |

---

## Accuracy

The model achieves **~88% accuracy** on the test split with the included dataset.
Accuracy improves with more training data in `intents.json`.

---

*Project for BCA Final Year — Chandigarh University Online, 2026*
