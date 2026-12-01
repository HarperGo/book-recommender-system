# Book Recommender System

A Flask based book recommendation website with a PyTorch recommendation research toolkit. The application supports book search, detail pages, favorites, browsing history, and personalized recommendations based on book metadata and explicit user preferences.

## Features

- **Content based recommendations** using book titles, authors, categories, subtitles, and descriptions.
- **Popularity fallback** using smoothed rating statistics when a user has no preference history.
- **Book catalog tools** for CSV, JSON array, and JSON Lines sources, including ISBN and bibliographic metadata.
- **Web application** with registration, login, search, book details, favorites, and per account browsing history.
- **Optional PyTorch experiments** with DDPG and TD3, chronological data splitting, Top K evaluation, and baseline comparisons.

The website uses content based recommendations by default. A reinforcement learning checkpoint is accepted only when it is explicitly bound to the same book catalog and interaction data.

## Quick start

Use Python 3.10 or later:

```powershell
python -m pip install -r requirements.txt
python -m web
```

Open <http://127.0.0.1:5000>. The application uses the local `data/raw/books.csv` catalog when available and otherwise falls back to the small example catalog in `data/examples/books.csv`. No external database is required.

After creating an account, mark books as liked to update your content based recommendations.

## Use another book catalog

```powershell
python -m web --books path/to/books.csv
```

Supported catalog formats are UTF 8 CSV, JSON arrays, and JSON Lines. See [data preparation](data/README.md) for the required fields and the import command.

## Train a book recommendation model

Training requires user item interactions in addition to the book catalog. The interaction file must contain:

```text
user_id,item_id,rating,timestamp
```

The item IDs must exist in the same book catalog. The following commands use the synthetic example data included in this repository:

```powershell
python -m scripts.train --config configs/smoke.json --ratings data/examples/ratings.csv --books data/examples/books.csv --domain books --output runs/books-example --device cpu
python -m scripts.evaluate --checkpoint runs/books-example/model.pt --ratings data/examples/ratings.csv --books data/examples/books.csv --device cpu
python -m web --books data/examples/books.csv --ratings data/examples/ratings.csv --checkpoint runs/books-example/model.pt
```

Use `configs/smoke-td3.json` for the TD3 smoke run. The example data only verifies the pipeline; it is not a real recommendation benchmark.

Models trained with `--domain books` record the catalog and interaction file fingerprints. The website rejects checkpoints from another domain or another dataset instead of silently mixing item IDs.

## Repository layout

```text
recommender/    Models, data loading, environment, replay, books, and evaluation
configs/        DDPG, TD3, and smoke test configurations
scripts/        Training, recommendation, evaluation, import, and benchmark commands
web/            Flask book recommendation website
data/examples/  Small synthetic book catalog and interaction data
docs/           Website, evaluation, validation, and source notes
tests/          Algorithm, data, model boundary, and web tests
```

See [website usage](docs/WEB.md), [evaluation protocol](docs/EVALUATION.md), and [data preparation](data/README.md).

## Attribution and contribution scope

The DDPG / TD3 base networks, state representation, and parts of the training flow were adapted from code provided through [recommended-system](https://github.com/jiaxuangong/recommended-system). This repository does not include that project's Git history. The upstream repository did not contain an obvious LICENSE file when checked, so public redistribution should be made only after confirming the original author's permission. See [NOTICE.md](NOTICE.md) and [source notes](docs/SOURCES.md).

The book catalog adapter, content based book ranking, Flask application, SQLite account and history storage, dataset and checkpoint binding, evaluation safeguards, baselines, tests, documentation, and repository organization were added or rewritten for this repository. The exact division of work should follow the project's actual collaboration record.
