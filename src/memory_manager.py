import sqlite3

def get_connection():
    conn = sqlite3.connect('copd_memory.db')
    conn.execute("CREATE TABLE IF NOT EXISTS recipes (id INTEGER PRIMARY KEY, fingerprint TEXT, task TEXT, code TEXT)")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chat_memory (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            role TEXT,
            content TEXT,
            reasoning TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    return conn

def save_recipe(fingerprint, task, code):
    conn = get_connection()
    conn.execute("INSERT INTO recipes (fingerprint, task, code) VALUES (?, ?, ?)", (fingerprint, task, code))
    conn.commit()
    conn.close()

def find_recipe(fingerprint, task):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT code FROM recipes WHERE fingerprint=? AND task=?", (fingerprint, task))
    row = cursor.fetchone()
    conn.close()
    return row[0] if row else None

def save_chat_message(session_id: str, role: str, content: str, reasoning: str = ""):
    conn = get_connection()
    conn.execute(
        "INSERT INTO chat_memory (session_id, role, content, reasoning) VALUES (?, ?, ?, ?)",
        (session_id, role, content, reasoning)
    )
    conn.commit()
    conn.close()

def get_chat_history(session_id: str, limit: int = 15):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT role, content, reasoning, timestamp FROM chat_memory WHERE session_id=? ORDER BY id ASC LIMIT ?",
        (session_id, limit)
    )
    rows = cursor.fetchall()
    conn.close()
    return [{"role": r[0], "content": r[1], "reasoning": r[2], "timestamp": r[3]} for r in rows]

def clear_chat_history(session_id: str):
    conn = get_connection()
    conn.execute("DELETE FROM chat_memory WHERE session_id=?", (session_id,))
    conn.commit()
    conn.close()