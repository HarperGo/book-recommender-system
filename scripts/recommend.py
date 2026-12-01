import argparse
import json

from recommender import Agent
from recommender.books import catalog_identity, load_books
from recommender.data import load_ratings, positive_history
from .common import validate_model_data


def main():
    parser = argparse.ArgumentParser(description="Recommend unseen items using a saved model")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--ratings", required=True)
    parser.add_argument("--user-id", type=int, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--books", help="Optional matching book catalog to include titles")
    args = parser.parse_args()
    agent = Agent.load(args.checkpoint, args.device)
    dataset = load_ratings(args.ratings)
    validate_model_data(agent, dataset, args.ratings)
    if args.user_id not in dataset.train:
        parser.error("user is not in the dataset; cold-start users require a separate fallback")
    rows = dataset.train[args.user_id]
    history = positive_history(rows, agent.config.history_size)
    candidates = set(dataset.catalog) - {row.item_id for row in rows}
    _, items = agent.act(args.user_id, history, candidates, top_k=args.top_k)
    result = {"user_id": args.user_id, "history": history, "recommended_item_ids": items,
              "domain": agent.metadata.get("domain", "generic")}
    if args.books:
        books = load_books(args.books)
        if (agent.metadata.get("domain") != "books"
                or agent.metadata.get("catalog_sha256") != catalog_identity(books)):
            parser.error("checkpoint is not bound to this book catalog")
        result["recommended_books"] = [{"book_id": item, "title": books[item].title,
                                         "authors": books[item].authors} for item in items]
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
