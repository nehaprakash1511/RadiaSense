
import sqlite3
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parents[1]
DATABASE_PATH = BASE_DIR / "data" / "radiasense_history.db"


def initialize_database():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS scan_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                scan_time TEXT NOT NULL,
                model TEXT NOT NULL
            )
        """)
        connection.commit()


def save_scan(filename, prediction, confidence, model="HOG + Linear SVM"):
    initialize_database()
    scan_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute("""
            INSERT INTO scan_history
            (filename, prediction, confidence, scan_time, model)
            VALUES (?, ?, ?, ?, ?)
        """, (filename, prediction, confidence, scan_time, model))
        connection.commit()


def get_scan_history(limit=500):
    initialize_database()

    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute("""
            SELECT id, filename, prediction, confidence, scan_time, model
            FROM scan_history
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

    return [dict(row) for row in rows]


if __name__ == "__main__":
    initialize_database()
    print("RadiaSense database initialized successfully!")
    print("Database location:", DATABASE_PATH)
