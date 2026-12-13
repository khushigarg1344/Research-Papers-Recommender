import os
import sqlite3
import hashlib
from datetime import datetime

DB_FILENAME = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'research_recommender.db')


def get_db():
    conn = sqlite3.connect(os.path.abspath(DB_FILENAME), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    os.makedirs(os.path.dirname(os.path.abspath(DB_FILENAME)), exist_ok=True)
    conn = get_db()
    cursor = conn.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            interests TEXT DEFAULT ''
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS bookmarks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            paper_link TEXT NOT NULL,
            title TEXT,
            subject TEXT,
            added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(user_id, paper_link)
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            action TEXT NOT NULL,
            description TEXT,
            paper_link TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS paper_stats (
            paper_link TEXT PRIMARY KEY,
            title TEXT,
            subject TEXT,
            views INTEGER DEFAULT 0,
            saves INTEGER DEFAULT 0,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    conn.commit()
    conn.close()


def hash_password(password):
    return hashlib.sha256(password.encode('utf-8')).hexdigest()


def create_user(username, password, interests=''):
    conn = get_db()
    cursor = conn.cursor()
    password_hash = hash_password(password)
    try:
        cursor.execute(
            "INSERT INTO users (username, password_hash, interests) VALUES (?, ?, ?)",
            (username, password_hash, interests.strip())
        )
        conn.commit()
        return cursor.lastrowid
    except sqlite3.IntegrityError:
        return None
    finally:
        conn.close()


def get_user_by_username(username):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
    user = cursor.fetchone()
    conn.close()
    return user


def get_user_by_id(user_id):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))
    user = cursor.fetchone()
    conn.close()
    return user


def verify_user(username, password):
    user = get_user_by_username(username)
    if not user:
        return None
    if user['password_hash'] == hash_password(password):
        return user
    return None


def add_history(user_id, action, description='', paper_link=None):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO history (user_id, action, description, paper_link) VALUES (?, ?, ?, ?)",
        (user_id, action, description, paper_link)
    )
    conn.commit()
    conn.close()


def get_history(user_id, limit=10):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM history WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
        (user_id, limit)
    )
    rows = cursor.fetchall()
    conn.close()
    return rows


def get_recent_searches(user_id, limit=10):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM history WHERE user_id = ? AND action = 'search' ORDER BY created_at DESC LIMIT ?",
        (user_id, limit)
    )
    rows = cursor.fetchall()
    conn.close()
    return rows


def add_bookmark(user_id, paper_link, title='', subject=''):
    conn = get_db()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT INTO bookmarks (user_id, paper_link, title, subject) VALUES (?, ?, ?, ?)",
            (user_id, paper_link, title, subject)
        )
        cursor.execute(
            "INSERT INTO paper_stats (paper_link, title, subject, saves, updated_at) VALUES (?, ?, ?, 1, CURRENT_TIMESTAMP)"
            " ON CONFLICT(paper_link) DO UPDATE SET saves = saves + 1, updated_at = CURRENT_TIMESTAMP",
            (paper_link, title, subject)
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def remove_bookmark(user_id, paper_link):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM bookmarks WHERE user_id = ? AND paper_link = ?", (user_id, paper_link))
    conn.commit()
    conn.close()


def get_bookmarks(user_id, limit=10):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM bookmarks WHERE user_id = ? ORDER BY added_at DESC LIMIT ?",
        (user_id, limit)
    )
    rows = cursor.fetchall()
    conn.close()
    return rows


def increment_paper_view(paper_link, title='', subject=''):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO paper_stats (paper_link, title, subject, views, updated_at) VALUES (?, ?, ?, 1, CURRENT_TIMESTAMP)"
        " ON CONFLICT(paper_link) DO UPDATE SET views = views + 1, title = excluded.title, subject = excluded.subject, updated_at = CURRENT_TIMESTAMP",
        (paper_link, title, subject)
    )
    conn.commit()
    conn.close()


def get_trending_papers(limit=6):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT paper_link, title, subject, views, saves FROM paper_stats ORDER BY views DESC, saves DESC LIMIT ?",
        (limit,)
    )
    rows = cursor.fetchall()
    conn.close()
    return rows


def get_user_interests(user_id):
    user = get_user_by_id(user_id)
    if not user:
        return []
    return [i.strip() for i in user['interests'].split(',') if i.strip()]
