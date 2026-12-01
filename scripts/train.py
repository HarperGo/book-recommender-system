"""Train without network access or an experiment-service account."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform

import numpy as np
import torch

from recommender import Agent, Config
from recommender.books import catalog_identity, load_books
from recommender.data import load_ratings
from recommender.env import RecommendationEnv
from recommender.replay import ReplayBuffer
from .common import data_identity, file_identity, seed_everything, validate_bounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/ddpg.json")
    parser.add_argument("--ratings", required=True)
    parser.add_argument("--output", required=True, help="New, empty run directory")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--domain", choices=["generic", "books", "movies"], default="generic")
    parser.add_argument("--books", help="Book metadata CSV/JSON, required for a book checkpoint")
    args = parser.parse_args()
    overrides = {key: value for key, value in {"episodes": args.episodes, "max_steps": args.max_steps}.items() if value is not None}
    config = replace(Config.load(args.config), **overrides)
    dataset = load_ratings(args.ratings)
    validate_bounds(config, dataset)
    model_metadata = {"domain": args.domain, "ratings_sha256": file_identity(args.ratings)["sha256"]}
    if args.domain == "books":
        if not args.books:
            parser.error("--domain books requires --books")
        books = load_books(args.books)
        if not set(dataset.catalog).issubset(books):
            parser.error("ratings contain book IDs missing from --books")
        model_metadata["catalog_sha256"] = catalog_identity(books)
    elif args.books:
        parser.error("--books requires --domain books")
    output = Path(args.output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("output must be a new or empty directory; existing runs are not overwritten")
    seed_everything(config.seed)
    agent = Agent(config, args.device)
    agent.metadata = model_metadata
    env = RecommendationEnv(dataset.train, dataset.catalog, config.history_size, config.max_steps, config.seed)
    replay = ReplayBuffer(config.buffer_capacity, config.seed)
    metadata = {"config": config.to_dict(), "data": data_identity(args.ratings), "model_metadata": model_metadata,
                "python": platform.python_version(), "torch": str(torch.__version__),
                "numpy": np.__version__, "device": str(agent.device),
                "note": "New organized training implementation; not a reproduction of archived metrics."}
    output.mkdir(parents=True, exist_ok=True)
    (output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with (output / "training.jsonl").open("w", encoding="utf-8") as log:
        for episode in range(1, config.episodes + 1):
            state = env.reset()
            reward_sum, losses = 0.0, {}
            done = False
            while not done:
                action, items = agent.act(*state, env.available, explore=True)
                next_state, reward, done = env.step(items[0])
                replay.add(state, action, reward, next_state, done)
                if len(replay) >= max(config.batch_size, config.warmup_steps):
                    losses = agent.update(replay.sample(config.batch_size))
                state = next_state
                reward_sum += reward
            record = {"episode": episode, "steps": env.steps, "reward": reward_sum,
                      "mean_reward": reward_sum / env.steps, "updates": agent.total_updates, **losses}
            line = json.dumps(record, allow_nan=False)
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)
            if episode % config.save_every == 0:
                agent.save(output / f"episode_{episode}.pt")
    agent.save(output / "model.pt")


if __name__ == "__main__":
    main()
