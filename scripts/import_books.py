"""Convert the original catalog into a local, ignored book metadata CSV."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

from recommender.books import catalog_identity, load_books
from .common import file_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Original book CSV, JSON array or JSON Lines")
    parser.add_argument("--output", default="data/raw/books.csv")
    args = parser.parse_args()
    output = Path(args.output)
    provenance = output.with_suffix(".source.json")
    if output.exists() or provenance.exists():
        parser.error("output already exists; choose a new path")
    books = load_books(args.source)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["book_id", "title", "authors", "categories", "description", "subtitle", "isbn13",
              "published_year", "average_rating", "ratings_count", "num_pages"]
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for book in books.values():
            row = asdict(book)
            row["book_id"] = row.pop("id")
            writer.writerow(row)
    provenance.write_text(json.dumps({"source": file_identity(args.source), "books": len(books),
                                      "catalog_sha256": catalog_identity(books)}, indent=2) + "\n", encoding="utf-8")
    print(f"Imported {len(books)} books to {output}")


if __name__ == "__main__":
    main()
