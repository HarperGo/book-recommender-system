"""Compare historical inference checkpoints and baselines on the same split."""

import argparse
import json
from pathlib import Path
import statistics

import torch

from recommender import Agent
from recommender.baselines import BookContentRanker, PopularityRanker, RandomRanker
from recommender.books import catalog_identity, load_books
from recommender.data import load_ratings
from recommender.evaluation import evaluate
from .common import data_identity, file_identity, validate_model_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", required=True)
    parser.add_argument("--books", help="Book catalog to compare the content baseline as well")
    parser.add_argument("--ddpg")
    parser.add_argument("--td3")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--top-k", type=int, nargs="+", default=[5, 10])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.threads < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("threads must be positive and seeds must be unique")
    output = Path(args.output)
    if output.exists():
        parser.error("output already exists; select a new path")
    torch.set_num_threads(args.threads)
    dataset = load_ratings(args.ratings)
    books = load_books(args.books) if args.books else None
    if books is not None and not set(dataset.catalog).issubset(books):
        parser.error("interaction book IDs are absent from the book catalog")
    report = {
        "data": data_identity(args.ratings),
        "protocol": "static-full-catalog-v1",
        "note": "Checkpoint re-evaluation; checkpoint training histories and hyperparameter selection are not independently audited. Random seeds apply only to the random baseline, not RL retraining.",
        "results": {},
    }
    for name in ("ddpg", "td3"):
        checkpoint = getattr(args, name)
        if not checkpoint:
            continue
        agent = Agent.load(checkpoint, args.device)
        if agent.config.algorithm != name:
            parser.error(f"{name} checkpoint contains algorithm {agent.config.algorithm}")
        validate_model_data(agent, dataset, args.ratings)
        if books is not None and (agent.metadata.get("domain") != "books"
                                  or agent.metadata.get("catalog_sha256") != catalog_identity(books)):
            parser.error("checkpoint is not bound to this book catalog")
        result = evaluate(agent, dataset, args.top_k)
        result.update(checkpoint=file_identity(checkpoint), config=agent.config.to_dict())
        report["results"][name] = result
        print(f"{name}: {result['metrics']}", flush=True)
        del agent
    report["results"]["popularity"] = evaluate(PopularityRanker(dataset.train), dataset, args.top_k)
    if books is not None:
        report["catalog_sha256"] = catalog_identity(books)
        report["results"]["content"] = evaluate(BookContentRanker(books), dataset, args.top_k)
    runs = [dict(seed=seed, **evaluate(RandomRanker(seed), dataset, args.top_k)) for seed in args.seeds]
    keys = runs[0]["metrics"]
    report["results"]["random"] = {
        "runs": runs,
        "mean": {key: statistics.mean(run["metrics"][key] for run in runs) for key in keys},
        "std": {key: statistics.pstdev(run["metrics"][key] for run in runs) for key in keys},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Saved comparison to {output}", flush=True)


if __name__ == "__main__":
    main()
