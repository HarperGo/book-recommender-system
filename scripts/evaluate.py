import argparse
import json
from pathlib import Path
import torch

from recommender import Agent
from recommender.baselines import BookContentRanker, PopularityRanker, RandomRanker
from recommender.books import catalog_identity, load_books
from recommender.data import load_ratings
from recommender.evaluation import evaluate
from .common import data_identity, file_identity, validate_model_data


def main():
    parser = argparse.ArgumentParser(description="Evaluate static full-catalog NDCG and Recall")
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--checkpoint")
    model.add_argument("--baseline", choices=["random", "popularity", "content"])
    parser.add_argument("--books", help="Book catalog; required for --baseline content")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ratings", required=True)
    parser.add_argument("--top-k", type=int, nargs="+", default=[5, 10])
    parser.add_argument("--output")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    torch.set_num_threads(args.threads)
    dataset = load_ratings(args.ratings)
    books = load_books(args.books) if args.books else None
    if books is not None and not set(dataset.catalog).issubset(books):
        parser.error("interaction book IDs are absent from the book catalog")
    if args.checkpoint:
        agent = Agent.load(args.checkpoint, args.device)
        validate_model_data(agent, dataset, args.ratings)
        if books is not None and (agent.metadata.get("domain") != "books"
                                  or agent.metadata.get("catalog_sha256") != catalog_identity(books)):
            parser.error("checkpoint is not bound to this book catalog")
    elif args.baseline == "content":
        if books is None:
            parser.error("--baseline content requires --books")
        agent = BookContentRanker(books)
    else:
        agent = PopularityRanker(dataset.train) if args.baseline == "popularity" else RandomRanker(args.seed)
    result = evaluate(agent, dataset, args.top_k)
    result.update(data=data_identity(args.ratings), ranker=args.baseline or agent.config.algorithm)
    if books is not None:
        result["catalog_sha256"] = catalog_identity(books)
    if args.checkpoint:
        result.update(config=agent.config.to_dict(), checkpoint=file_identity(args.checkpoint))
    elif args.baseline == "random":
        result["seed"] = args.seed
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
