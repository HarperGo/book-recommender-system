import argparse
import json

from recommender.data import load_ratings


def main():
    parser = argparse.ArgumentParser(description="Inspect a chronological interaction split")
    parser.add_argument("--ratings", required=True)
    args = parser.parse_args()
    data = load_ratings(args.ratings)
    print(json.dumps({"users": len(data.train), "items": len(data.catalog),
                      "max_user_id": data.user_num, "max_item_id": data.item_num,
                      "ratings": data.rating_count,
                      "train_ratings": sum(map(len, data.train.values())),
                      "test_ratings": sum(map(len, data.test.values()))}, indent=2))


if __name__ == "__main__":
    main()
