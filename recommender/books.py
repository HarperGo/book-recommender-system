"""Book metadata loading, stable catalog identity and sparse content ranking."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import csv
import hashlib
import json
import math
from pathlib import Path
import re


@dataclass(frozen=True)
class Book:
    id: int
    title: str
    authors: str = ""
    categories: str = ""
    description: str = ""
    subtitle: str = ""
    isbn13: str = ""
    published_year: str = ""
    average_rating: float = 0.0
    ratings_count: int = 0
    num_pages: str = ""


def load_books(path):
    """Accept catalog CSV, a JSON array, or JSON Lines from the original website.

    Without book_id/id, assign 1-based source row IDs. ISBNs are metadata, not
    embedding indices. Reject duplicate/invalid IDs rather than silently remap.
    """
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix.lower() == ".csv":
            rows = list(csv.DictReader(stream))
        else:
            content = stream.read()
            rows = json.loads(content) if content.lstrip().startswith("[") else [json.loads(line) for line in content.splitlines() if line.strip()]
    books = {}
    for number, row in enumerate(rows, 1):
        try:
            item = int(row.get("book_id") or row.get("id") or number)
            title = str(row.get("title") or "").strip()
            rating = float(row.get("average_rating") or 0)
            count = int(row.get("ratings_count") or 0)
            if item < 1 or item in books or not title:
                raise ValueError("ID must be unique and positive, and title cannot be empty")
            if not math.isfinite(rating) or not 0 <= rating <= 5 or count < 0:
                raise ValueError("invalid rating statistics")
            values = {key: str(row.get(key) or "").strip() for key in
                      ("authors", "categories", "description", "subtitle", "isbn13", "published_year", "num_pages")}
            books[item] = Book(item, title, average_rating=rating, ratings_count=count, **values)
        except (ValueError, TypeError, AttributeError) as error:
            raise ValueError(f"{path.name}: invalid book at row {number}: {error}") from error
    if not books:
        raise ValueError("book catalog is empty")
    return books


def catalog_identity(books):
    canonical = [asdict(books[item]) for item in sorted(books)]
    return hashlib.sha256(json.dumps(canonical, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


STOPWORDS = set("a an and are as at be been by for from has have he her his i in is it its of on or she that the their this to was were will with you your".split())


def tokens(text):
    result = []
    for word in re.findall(r"[a-zà-ÿ0-9]+|[\u4e00-\u9fff]+", text.casefold()):
        if "\u4e00" <= word[0] <= "\u9fff":
            result.extend(word[i:i + 2] for i in range(max(1, len(word) - 1)))
        elif len(word) > 1 and word not in STOPWORDS:
            result.append(word)
    return result


class ContentRanker:
    """TF-IDF over metadata; explicit likes build a private content profile."""

    def __init__(self, books):
        self.books = books
        features = {}
        frequency = Counter()
        for item, book in books.items():
            terms = Counter()
            for field, weight in ((book.title + " " + book.subtitle, 2.0),
                                  (book.description[:4000], 0.5)):
                for term, count in Counter(tokens(field)).most_common(120):
                    terms["text:" + term] += weight * count
            for category in re.split(r"[;|]", book.categories):
                if category.strip():
                    terms["category:" + category.strip().casefold()] += 4
            for author in re.split(r"[;|]", book.authors):
                if author.strip():
                    terms["author:" + author.strip().casefold()] += 3
            features[item] = terms
            frequency.update(terms.keys())
        self.vectors, self.index = {}, defaultdict(list)
        for item, terms in features.items():
            weighted = {term: value * (1 + math.log((len(books) + 1) / (frequency[term] + 1)))
                        for term, value in terms.items()}
            norm = math.sqrt(sum(value * value for value in weighted.values())) or 1.0
            vector = {term: value / norm for term, value in weighted.items()}
            self.vectors[item] = vector
            for term, value in vector.items():
                self.index[term].append((item, value))
        rated = [book.average_rating for book in books.values() if book.average_rating > 0]
        prior = sum(rated) / len(rated) if rated else 0.0
        self.quality = {item: (book.ratings_count * book.average_rating + 50 * prior) / (book.ratings_count + 50)
                        for item, book in books.items()}

    def recommend(self, liked, candidates, top_k=9):
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        candidates = set(candidates)
        if not candidates.issubset(self.books):
            raise ValueError("unknown candidate book")
        liked = list(dict.fromkeys(item for item in liked if item in self.books))[-20:]
        profile = Counter()
        for item in liked:
            profile.update(self.vectors[item])
        norm = math.sqrt(sum(value * value for value in profile.values())) or 1.0
        scores = defaultdict(float)
        for term, value in profile.items():
            for item, weight in self.index[term]:
                if item in candidates:
                    scores[item] += value / norm * weight
        ranked = sorted(candidates, key=lambda item: (-scores[item], -self.quality[item],
                                                      -self.books[item].ratings_count, item))
        return ranked[:top_k]
