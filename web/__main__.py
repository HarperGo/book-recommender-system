import argparse
from pathlib import Path

import torch

from . import create_app


def main():
    parser = argparse.ArgumentParser(description="Run the book recommendation website")
    parser.add_argument("--books", help="Book metadata CSV, JSON array or JSON Lines")
    parser.add_argument("--ratings", help="Optional book interactions matching a book-trained model")
    parser.add_argument("--checkpoint", help="Verified book checkpoint; requires --ratings")
    parser.add_argument("--database")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = {"DEVICE": args.device}
    for key, value in (("BOOKS_PATH", args.books), ("RATINGS_PATH", args.ratings),
                       ("MODEL_CHECKPOINT", args.checkpoint), ("DATABASE", args.database)):
        if value:
            config[key] = str(Path(value).resolve())
    app = create_app(config)
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
