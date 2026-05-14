import sqlite3
import datetime

DB_FILE = "chatbot.db"

def init_db():
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_msg TEXT,
            intent TEXT,
            bot_response TEXT,
            confidence REAL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()
    print("[DB] Database initialized.")

def log_conversation(user_msg, intent, response, confidence):
    try:
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO conversations (user_msg, intent, bot_response, confidence)
            VALUES (?, ?, ?, ?)
        ''', (user_msg, intent, response, confidence))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[DB ERROR] Failed to log conversation: {e}")

def get_recent_conversations(limit=50):
    try:
        conn = sqlite3.connect(DB_FILE)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM conversations ORDER BY timestamp DESC LIMIT ?', (limit,))
        rows = cursor.fetchall()
        conn.close()
        return [dict(row) for row in rows]
    except Exception as e:
        print(f"[DB ERROR] Failed to fetch conversations: {e}")
        return []

def get_stats():
    try:
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        cursor.execute('SELECT COUNT(*) FROM conversations')
        total = cursor.fetchone()[0]
        
        cursor.execute('SELECT AVG(confidence) FROM conversations')
        avg_conf = cursor.fetchone()[0] or 0.0
        
        conn.close()
        return {
            "total_conversations": total,
            "avg_confidence": round(avg_conf, 2)
        }
    except Exception as e:
        print(f"[DB ERROR] Failed to get stats: {e}")
        return {"total_conversations": 0, "avg_confidence": 0.0}
