from pathlib import Path
from unittest.mock import patch

import pytest

from recommender import Agent, Config
from recommender.books import catalog_identity, load_books
from scripts.common import file_identity
from web import create_app
from web.db import get_db


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def app(tmp_path):
    return create_app({"TESTING": True, "SECRET_KEY": "test-only",
                       "DATABASE": str(tmp_path / "web.sqlite3"), "MODEL_CHECKPOINT": None,
                       "BOOKS_PATH": str(ROOT / "data/examples/books.csv")})


def post(client, path, **data):
    client.get("/")
    with client.session_transaction() as session:
        token = session["csrf_token"]
    return client.post(path, data={"csrf_token": token, **data}, follow_redirects=True)


def register(client, name):
    return post(client, "/register", username=name, password="test-password", confirm="test-password")


def test_account_history_and_likes_are_isolated_and_persistent(app):
    alice, bob = app.test_client(), app.test_client()
    assert register(alice, "alice").status_code == 200
    assert register(bob, "bob").status_code == 200
    alice.get("/books/12")
    alice.get("/books/12")
    post(alice, "/books/12/like", liked="yes")
    post(alice, "/books/12/like", liked="yes")
    assert "从地球到月球" in alice.get("/history").get_data(as_text=True)
    assert "从地球到月球" not in bob.get("/history").get_data(as_text=True)
    with app.app_context():
        assert get_db().execute("SELECT COUNT(*) FROM history").fetchone()[0] == 1
        assert get_db().execute("SELECT COUNT(*) FROM likes").fetchone()[0] == 1
        assert get_db().execute("SELECT password_hash FROM users WHERE username = 'alice'").fetchone()[0] != "test-password"
    post(alice, "/logout")
    assert alice.get("/history").status_code == 302
    response = post(alice, "/login", username="alice", password="wrong-password")
    assert "用户名或密码不正确" in response.get_data(as_text=True)
    post(alice, "/login", username="alice", password="test-password")
    assert "从地球到月球" in alice.get("/history").get_data(as_text=True)
    post(alice, "/books/12/like", liked="no")
    with app.app_context():
        assert get_db().execute("SELECT COUNT(*) FROM likes").fetchone()[0] == 0


def test_auth_csrf_validation_search_and_missing_books(app):
    client = app.test_client()
    assert client.get("/").status_code == 200
    assert client.post("/register", data={"username": "test"}).status_code == 400
    assert client.post("/register", data={"csrf_token": "非ASCII"}).status_code == 400
    assert client.get("/books/999").status_code == 404
    assert "从地球到月球" in client.get("/?q=月球").get_data(as_text=True)
    assert "海底两万里" in client.get("/?q=凡尔纳").get_data(as_text=True)
    assert register(client, "same-name").status_code == 200
    other = app.test_client()
    assert "已被使用" in register(other, "SAME-NAME").get_data(as_text=True)
    response = post(client, "/profile", profile_id="9999")
    assert response.status_code == 400
    assert client.get("/logout").status_code == 405


def test_loaded_model_uses_explicit_dataset_profile_and_only_positive_feedback(tmp_path):
    config = Config(user_num=3, item_num=30, embedding_dim=8, hidden_dim=16)
    checkpoint = tmp_path / "model.pt"
    agent = Agent(config, "cpu")
    agent.metadata = {"domain": "books", "catalog_sha256": catalog_identity(load_books(ROOT / "data/examples/books.csv")),
                      "ratings_sha256": file_identity(ROOT / "data/examples/ratings.csv")["sha256"]}
    agent.save(checkpoint)
    with patch("web.catalog.Agent.load", wraps=Agent.load) as loader:
        app = create_app({"TESTING": True, "SECRET_KEY": "test-only",
                          "DATABASE": str(tmp_path / "web.sqlite3"), "MODEL_CHECKPOINT": str(checkpoint),
                          "BOOKS_PATH": str(ROOT / "data/examples/books.csv"),
                          "RATINGS_PATH": str(ROOT / "data/examples/ratings.csv")})
        alice, bob = app.test_client(), app.test_client()
        register(alice, "new-user")
        register(bob, "other-user")
        catalog = app.extensions["catalog"]
        with patch.object(catalog.agent, "act", wraps=catalog.agent.act) as act:
            alice.get("/")
            assert act.call_count == 0  # Local account ID must not become model user ID.
            post(alice, "/profile", profile_id="2")
            assert act.call_args.args[0] == 2
            alice.get("/books/26")  # Viewing alone must not become positive feedback.
            alice.get("/")
            assert 26 not in act.call_args.args[1]
            assert 26 not in act.call_args.args[2]
            post(alice, "/books/26/like", liked="yes")
            alice.get("/")
            assert act.call_args.args[1][-1] == 26
            training_items = {row.item_id for row in catalog.dataset.train[2]}
            assert not training_items.intersection(act.call_args.args[2])
            calls = act.call_count
            bob.get("/")
            assert act.call_count == calls
        assert loader.call_count == 1


def test_catalog_handles_small_empty_candidates():
    from web.catalog import Catalog

    catalog = Catalog(ROOT / "data/examples/books.csv")
    items, mode = catalog.recommend(seen=set(catalog.books) - {1})
    assert [book.id for book in items] == [1]
    assert mode == "popular"
    assert catalog.recommend(seen=catalog.books) == ([], "empty")
    with pytest.raises(ValueError):
        catalog.recommend(profile_id=4)


def test_configured_invalid_checkpoint_fails_on_startup(tmp_path):
    with pytest.raises(FileNotFoundError):
        create_app({"SECRET_KEY": "test-only", "BOOKS_PATH": str(ROOT / "data/examples/books.csv"),
                    "MODEL_CHECKPOINT": str(tmp_path / "missing.pt"),
                    "DATABASE": str(tmp_path / "unused.sqlite3")})


def test_explicit_database_cannot_mix_datasets(tmp_path):
    settings = {"TESTING": True, "SECRET_KEY": "test-only", "MODEL_CHECKPOINT": None,
                "DATABASE": str(tmp_path / "shared.sqlite3"), "BOOKS_PATH": str(ROOT / "data/examples/books.csv")}
    create_app(settings)
    altered = tmp_path / "other.csv"
    altered.write_bytes((ROOT / "data/examples/books.csv").read_bytes().replace(b"1,", b"101,", 1))
    with pytest.raises(ValueError, match="different ratings dataset"):
        create_app({**settings, "BOOKS_PATH": str(altered)})
