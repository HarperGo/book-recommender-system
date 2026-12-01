"""Local accounts and their history are independent of model user IDs."""

from pathlib import Path
import sqlite3

from flask import current_app, g


SCHEMA = """
CREATE TABLE IF NOT EXISTS app_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    profile_id INTEGER
);
CREATE TABLE IF NOT EXISTS history (
    user_id INTEGER NOT NULL REFERENCES users(id),
    book_id INTEGER NOT NULL,
    viewed_at INTEGER NOT NULL,
    PRIMARY KEY (user_id, book_id)
);
CREATE TABLE IF NOT EXISTS likes (
    user_id INTEGER NOT NULL REFERENCES users(id),
    book_id INTEGER NOT NULL,
    liked_at INTEGER NOT NULL,
    PRIMARY KEY (user_id, book_id)
);
"""


def get_db():
    if "database" not in g:
        connection = sqlite3.connect(current_app.config["DATABASE"], timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        g.database = connection
    return g.database


def init_db(app):
    Path(app.config["DATABASE"]).parent.mkdir(parents=True, exist_ok=True)
    app.teardown_appcontext(close_db)
    with app.app_context():
        database = get_db()
        database.executescript(SCHEMA)
        identity = database.execute("SELECT value FROM app_metadata WHERE key = 'dataset_sha256'").fetchone()
        if identity is not None and identity[0] != app.config["DATASET_SHA256"]:
            raise ValueError("Database belongs to a different ratings dataset; choose a new --database path")
        database.execute("INSERT OR IGNORE INTO app_metadata VALUES ('dataset_sha256', ?)",
                         (app.config["DATASET_SHA256"],))
        database.commit()


def close_db(error=None):
    connection = g.pop("database", None)
    if connection is not None:
        connection.close()
