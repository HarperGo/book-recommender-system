"""Book recommendations with content fallback and optional verified book RL."""

from recommender import Agent
from recommender.books import ContentRanker, catalog_identity, load_books
from recommender.data import load_ratings, positive_history
from scripts.common import file_identity, validate_bounds


class Catalog:
    def __init__(self, books_path, ratings_path=None, checkpoint=None, device="cpu"):
        self.books = load_books(books_path)
        self.identity = catalog_identity(self.books)
        self.content = ContentRanker(self.books)
        self.dataset = load_ratings(ratings_path) if ratings_path else None
        if self.dataset and not set(self.dataset.catalog).issubset(self.books):
            raise ValueError("interaction book IDs must exist in the book catalog")
        self.agent = Agent.load(checkpoint, device) if checkpoint else None
        if self.agent:
            if not self.dataset:
                raise ValueError("a book checkpoint requires its matching --ratings file")
            metadata = self.agent.metadata
            if (metadata.get("domain") != "books" or metadata.get("catalog_sha256") != self.identity
                    or metadata.get("ratings_sha256") != file_identity(ratings_path)["sha256"]):
                raise ValueError("checkpoint is not bound to these books and interactions; train with --domain books --books <catalog>")
            validate_bounds(self.agent.config, self.dataset)

    def search(self, query, limit=60):
        query = query.casefold()
        return [book for book in self.books.values()
                if query in " ".join((book.title, book.subtitle, book.authors, book.categories, book.isbn13)).casefold()][:limit]

    def recommend(self, profile_id=None, liked=(), seen=(), top_k=9):
        candidates = set(self.books) - set(seen) - set(liked)
        if profile_id is not None:
            if not self.dataset or profile_id not in self.dataset.train:
                raise ValueError("profile must be an existing book-interaction user")
            candidates -= {row.item_id for row in self.dataset.train[profile_id]}
        if not candidates:
            return [], "empty"
        if self.agent and profile_id is not None:
            size = self.agent.config.history_size
            history = [item for item in positive_history(self.dataset.train[profile_id], size) if item]
            for item in liked:
                if item in self.dataset.catalog:
                    if item in history:
                        history.remove(item)
                    history.append(item)
            history = (0,) * max(0, size - len(history)) + tuple(history[-size:])
            trained = candidates.intersection(self.dataset.catalog)
            ids = self.agent.act(profile_id, history, trained, top_k=top_k)[1] if trained else []
            ids += self.content.recommend(liked, candidates - set(ids), max(1, top_k - len(ids)))[:top_k - len(ids)]
            mode = "personalized"
        else:
            ids = self.content.recommend(liked, candidates, top_k)
            mode = "content" if any(item in self.books for item in liked) else "popular"
        return [self.books[item] for item in ids], mode
