"""Flask book browser backed by the same catalog and checkpoints as the CLI."""

from functools import wraps
import hmac
import hashlib
import os
from pathlib import Path
import secrets
import sqlite3
import time

from flask import Flask, abort, flash, g, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash
from scripts.common import file_identity

from .catalog import Catalog
from .db import get_db, init_db


ROOT = Path(__file__).resolve().parents[1]


def create_app(config=None):
    app = Flask(__name__, instance_path=str(ROOT / "instance"))
    app.config.from_mapping(
        DATABASE=None,
        BOOKS_PATH=None,
        RATINGS_PATH=None,
        MODEL_CHECKPOINT=os.environ.get("RECOMMENDER_CHECKPOINT"),
        DEVICE="cpu",
        SECRET_KEY=os.environ.get("SECRET_KEY"),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        MAX_CONTENT_LENGTH=16 * 1024,
    )
    app.config.update(config or {})
    if not app.config["SECRET_KEY"]:
        Path(app.instance_path).mkdir(parents=True, exist_ok=True)
        key_path = Path(app.instance_path) / "secret_key"
        try:
            with key_path.open("x", encoding="ascii") as stream:
                stream.write(secrets.token_hex(32))
        except FileExistsError:
            pass
        app.config["SECRET_KEY"] = key_path.read_text(encoding="ascii").strip()
    if not app.config["BOOKS_PATH"]:
        local_books = ROOT / "data/raw/books.csv"
        app.config["BOOKS_PATH"] = str(local_books if local_books.exists() else ROOT / "data/examples/books.csv")
    catalog = Catalog(app.config["BOOKS_PATH"], app.config["RATINGS_PATH"],
                      app.config["MODEL_CHECKPOINT"], app.config["DEVICE"])
    app.extensions["catalog"] = catalog
    ratings_hash = file_identity(app.config["RATINGS_PATH"])["sha256"] if app.config["RATINGS_PATH"] else ""
    fingerprint = hashlib.sha256(("books-v1:" + catalog.identity + ":" + ratings_hash).encode()).hexdigest()
    app.config["DATASET_SHA256"] = fingerprint
    if not app.config["DATABASE"]:
        app.config["DATABASE"] = str(ROOT / f"instance/books-{fingerprint[:12]}.sqlite3")
    if "SESSION_COOKIE_NAME" not in (config or {}):
        namespace = str(Path(app.config["DATABASE"]).resolve()) + fingerprint
        app.config["SESSION_COOKIE_NAME"] = "book_session_" + hashlib.sha256(namespace.encode()).hexdigest()[:12]
    init_db(app)

    def login_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if g.user is None:
                return redirect(url_for("login"))
            return view(*args, **kwargs)
        return wrapped

    @app.before_request
    def prepare_request():
        session.setdefault("csrf_token", secrets.token_hex(32))
        user_id = session.get("user_id")
        g.user = get_db().execute("SELECT id, username, profile_id FROM users WHERE id = ?", (user_id,)).fetchone() if user_id else None
        if request.method == "POST":
            token = request.form.get("csrf_token", "")
            if not hmac.compare_digest(token.encode(), session["csrf_token"].encode()):
                abort(400, "表单已过期，请刷新页面后重试。")

    @app.context_processor
    def shared_context():
        return {"current_user": g.user, "csrf_token": session["csrf_token"],
                "has_model": catalog.agent is not None}

    @app.route("/")
    def index():
        query = request.args.get("q", "").strip()[:100]
        if query:
            books, mode = catalog.search(query), "search"
        else:
            user = g.user
            liked, seen = [], []
            if user:
                db = get_db()
                liked = [r[0] for r in db.execute("SELECT book_id FROM likes WHERE user_id = ? ORDER BY liked_at, book_id", (user["id"],))]
                seen = [r[0] for r in db.execute("SELECT book_id FROM history WHERE user_id = ?", (user["id"],))]
            profile = user["profile_id"] if user and catalog.agent and user["profile_id"] in catalog.dataset.train else None
            books, mode = catalog.recommend(profile, liked, seen)
        return render_template("index.html", books=books, mode=mode, query=query,
                               profile_example=min(catalog.dataset.train) if catalog.agent else None)

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            confirm = request.form.get("confirm", "")
            if not 3 <= len(username) <= 32 or not 8 <= len(password) <= 128:
                flash("用户名需为 3–32 个字符，密码需为 8–128 个字符。")
            elif password != confirm:
                flash("两次输入的密码不一致。")
            else:
                db = get_db()
                try:
                    cursor = db.execute("INSERT INTO users (username, password_hash) VALUES (?, ?)",
                                        (username, generate_password_hash(password)))
                    db.commit()
                except sqlite3.IntegrityError:
                    db.rollback()
                    flash("该用户名已被使用。")
                else:
                    session.clear()
                    session["user_id"] = cursor.lastrowid
                    return redirect(url_for("index"))
        return render_template("auth.html", registering=True)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            user = get_db().execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
            if len(password) <= 128 and user and check_password_hash(user["password_hash"], password):
                session.clear()
                session["user_id"] = user["id"]
                return redirect(url_for("index"))
            flash("用户名或密码不正确。")
        return render_template("auth.html", registering=False)

    @app.post("/logout")
    @login_required
    def logout():
        session.clear()
        return redirect(url_for("index"))

    @app.post("/profile")
    @login_required
    def profile():
        if not catalog.agent:
            abort(400, "当前使用图书内容推荐，无需选择训练档案。")
        value = request.form.get("profile_id", "").strip()
        profile_id = None
        if value:
            try:
                profile_id = int(value)
            except ValueError:
                abort(400, "档案编号须为整数。")
            if profile_id not in catalog.dataset.train:
                abort(400, "未找到该体验档案。")
        db = get_db()
        db.execute("UPDATE users SET profile_id = ? WHERE id = ?", (profile_id, g.user["id"]))
        db.commit()
        flash("读者档案已更新。" if profile_id else "已切换为个人阅读偏好推荐。")
        return redirect(url_for("index"))

    @app.get("/books/<int:book_id>")
    def book(book_id):
        item = catalog.books.get(book_id)
        if item is None:
            abort(404)
        liked = False
        if g.user:
            db = get_db()
            db.execute("INSERT INTO history VALUES (?, ?, ?) ON CONFLICT(user_id, book_id) DO UPDATE SET viewed_at=excluded.viewed_at",
                       (g.user["id"], book_id, time.time_ns()))
            db.commit()
            liked = db.execute("SELECT 1 FROM likes WHERE user_id = ? AND book_id = ?", (g.user["id"], book_id)).fetchone() is not None
        return render_template("book.html", book=item, liked=liked)

    @app.post("/books/<int:book_id>/like")
    @login_required
    def like(book_id):
        if book_id not in catalog.books:
            abort(404)
        value = request.form.get("liked")
        if value not in {"yes", "no"}:
            abort(400)
        db = get_db()
        if value == "yes":
            db.execute("INSERT INTO likes VALUES (?, ?, ?) ON CONFLICT(user_id, book_id) DO NOTHING",
                       (g.user["id"], book_id, time.time_ns()))
        else:
            db.execute("DELETE FROM likes WHERE user_id = ? AND book_id = ?", (g.user["id"], book_id))
        db.commit()
        return redirect(url_for("book", book_id=book_id))

    @app.get("/history")
    @login_required
    def history():
        db = get_db()
        liked = {row[0] for row in db.execute("SELECT book_id FROM likes WHERE user_id = ?", (g.user["id"],))}
        rows = db.execute("SELECT book_id FROM history WHERE user_id = ? ORDER BY viewed_at DESC, book_id", (g.user["id"],)).fetchall()
        books = [catalog.books[row[0]] for row in rows if row[0] in catalog.books]
        return render_template("history.html", books=books, liked=liked)

    return app
