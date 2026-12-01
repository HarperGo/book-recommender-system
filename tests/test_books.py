from dataclasses import asdict, replace
import json
from pathlib import Path

import pytest

from recommender import Agent, Config
from recommender.books import Book, ContentRanker, catalog_identity, load_books
from scripts.common import file_identity
from web.catalog import Catalog


ROOT = Path(__file__).resolve().parents[1]
BOOKS = ROOT / "data/examples/books.csv"
RATINGS = ROOT / "data/examples/ratings.csv"


def test_load_original_metadata_without_ratings_and_preserve_ids(tmp_path):
    path = tmp_path / "original.csv"
    path.write_text('title,authors,categories,isbn13,average_rating,ratings_count\nA book,An Author,Science,9780002005883,4.2,10\n', encoding="utf-8")
    books = load_books(path)
    assert books[1].isbn13 == "9780002005883"
    assert books[1].authors == "An Author"
    assert Catalog(path).dataset is None
    assert Catalog(path).recommend()[0][0].id == 1


def test_json_lines_and_array_have_same_catalog_identity(tmp_path):
    rows = [{"book_id": 7, "title": "Amélie", "authors": "Author", "categories": "Literature"}]
    array, lines = tmp_path / "array.json", tmp_path / "lines.json"
    array.write_text("\n " + json.dumps(rows, indent=2), encoding="utf-8")
    lines.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    assert catalog_identity(load_books(array)) == catalog_identity(load_books(lines))


def test_content_likes_change_ranking_without_a_trained_user():
    books = {
        1: Book(1, "Sea voyage", "Writer A", "Science Fiction", "An underwater voyage"),
        2: Book(2, "Moon voyage", "Writer A", "Science Fiction", "A voyage to the moon"),
        3: Book(3, "Garden", "Writer B", "Gardening", "Flowers and plants", average_rating=5, ratings_count=10000),
    }
    ranker = ContentRanker(books)
    assert ranker.recommend([], {2, 3}, 1) == [3]
    assert ranker.recommend([1], {2, 3}, 1) == [2]
    assert ranker.recommend([], set(), 9) == []


def test_web_service_content_uses_only_likes_not_passive_views():
    catalog = Catalog(BOOKS)
    initial, initial_mode = catalog.recommend(seen=[1])
    personalized, mode = catalog.recommend(liked=[1], seen=[1])
    assert initial_mode == "popular" and mode == "content"
    assert personalized[0].authors == catalog.books[1].authors
    assert all(book.id != 1 for book in personalized)
    assert [book.id for book in initial] != [book.id for book in personalized]


@pytest.mark.parametrize("metadata", [{}, {"domain": "movies"}, {"domain": "books", "catalog_sha256": "wrong"}])
def test_movie_or_unbound_checkpoints_are_rejected_even_if_dimensions_match(tmp_path, metadata):
    agent = Agent(Config(user_num=3, item_num=30, embedding_dim=8, hidden_dim=16), "cpu")
    agent.metadata = metadata
    agent.save(tmp_path / "model.pt")
    with pytest.raises(ValueError, match="not bound"):
        Catalog(BOOKS, RATINGS, tmp_path / "model.pt")


def test_bound_checkpoint_rejects_changed_interactions(tmp_path):
    agent = Agent(Config(user_num=3, item_num=30, embedding_dim=8, hidden_dim=16), "cpu")
    agent.metadata = {"domain": "books", "catalog_sha256": catalog_identity(load_books(BOOKS)),
                      "ratings_sha256": file_identity(RATINGS)["sha256"]}
    agent.save(tmp_path / "model.pt")
    other = tmp_path / "ratings.csv"
    other.write_bytes(RATINGS.read_bytes().replace(b"1,1,5,100", b"1,1,4,100"))
    with pytest.raises(ValueError, match="not bound"):
        Catalog(BOOKS, other, tmp_path / "model.pt")


def test_catalog_identity_changes_with_book_mapping():
    books = load_books(BOOKS)
    before = catalog_identity(books)
    books[1] = replace(books[1], title="Another title")
    assert catalog_identity(books) != before


def test_offline_content_baseline_ignores_global_rating_statistics():
    from recommender.baselines import BookContentRanker

    books = {1: Book(1, "Alpha", average_rating=1, ratings_count=1),
             2: Book(2, "Beta", average_rating=5, ratings_count=100000)}
    ranker = BookContentRanker(books)
    assert ranker.act(1, [0, 0, 0, 0, 0], {1, 2}, top_k=2)[1] == [1, 2]


def test_books_without_training_interactions_use_content_not_random_embedding(tmp_path):
    books = load_books(BOOKS)
    books[31] = Book(31, "A new science book", categories="Science")
    path = tmp_path / "books.json"
    path.write_text(json.dumps([asdict(book) for book in books.values()]), encoding="utf-8")
    agent = Agent(Config(user_num=3, item_num=30, embedding_dim=8, hidden_dim=16), "cpu")
    agent.metadata = {"domain": "books", "catalog_sha256": catalog_identity(books),
                      "ratings_sha256": file_identity(RATINGS)["sha256"]}
    agent.save(tmp_path / "model.pt")
    catalog = Catalog(path, RATINGS, tmp_path / "model.pt")
    recommendations, mode = catalog.recommend(profile_id=1, seen=set(books) - {31})
    assert [book.id for book in recommendations] == [31]
    assert mode == "personalized"
