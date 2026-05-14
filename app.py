"""
app.py — Flask Web Server & API
Author: Aryan Vishwakarma | O23BCA110203
Project: AI-Powered Customer Support Chatbot
Run:  python app.py
Then open:  http://localhost:5000
"""

from flask import Flask, request, jsonify, render_template
from chatbot import get_bot
from database import init_db, log_conversation, get_recent_conversations, get_stats

app = Flask(__name__)

# ─── Initialise on startup ─────────────────────
init_db()
bot = get_bot()   # loads/trains model once
print("\n[APP] Chatbot server started successfully.")


# ─── ROUTES ────────────────────────────────────

@app.route("/")
def index():
    """Serve the chat interface."""
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    """
    POST /api/chat
    Body: { "message": "user text here" }
    Returns: { "response": "...", "intent": "...", "confidence": 0.92 }
    """
    data = request.get_json(silent=True)
    if not data or "message" not in data:
        return jsonify({"error": "Missing 'message' field"}), 400

    user_msg = data["message"].strip()
    if not user_msg:
        return jsonify({"error": "Empty message"}), 400

    response, intent, confidence = bot.get_response(user_msg)
    log_conversation(user_msg, intent, response, confidence)

    return jsonify({
        "response": response,
        "intent": intent,
        "confidence": round(confidence, 3)
    })


@app.route("/admin")
def admin():
    """Simple admin dashboard (HTML)."""
    conversations = get_recent_conversations(50)
    stats = get_stats()
    return render_template("admin.html", conversations=conversations, stats=stats)


@app.route("/api/stats")
def stats_api():
    """Return analytics as JSON."""
    return jsonify(get_stats())


@app.route("/api/retrain", methods=["POST"])
def retrain():
    """Retrain the model on demand."""
    from chatbot import train_model
    train_model()
    global bot
    bot = get_bot.__wrapped__() if hasattr(get_bot, "__wrapped__") else __import__("chatbot").ChatBot()
    return jsonify({"status": "Model retrained successfully!"})


if __name__ == "__main__":
    print("=" * 60)
    print("  AI Customer Support Chatbot — Aryan Vishwakarma")
    print("  Enrollment: O23BCA110203  |  BCA — CU Online")
    print("  Open http://localhost:5000 in your browser")
    print("=" * 60)
    app.run(debug=True, host="0.0.0.0", port=5000)
