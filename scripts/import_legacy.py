import argparse
from pathlib import Path

from recommender import Agent, Config


def main():
    parser = argparse.ArgumentParser(description="Convert the original research checkpoints for inference")
    parser.add_argument("--config", required=True)
    parser.add_argument("--actor", required=True)
    parser.add_argument("--critic", required=True)
    parser.add_argument("--state-repr", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error("output already exists; choose a new checkpoint path")
    agent = Agent(Config.load(args.config), device="cpu")
    agent.import_legacy(args.actor, args.critic, args.state_repr)
    agent.save(args.output)
    print(f"Converted {agent.config.algorithm} inference checkpoint to {args.output}")


if __name__ == "__main__":
    main()
