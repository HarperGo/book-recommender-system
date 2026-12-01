import hashlib
from pathlib import Path
import random

import numpy as np
import torch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # CPU is used for regression tests; GPU results can still vary across platforms.


def file_identity(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"filename": Path(path).name, "sha256": digest.hexdigest()}


def data_identity(path):
    return {**file_identity(path), "train_ratio": 0.8}


def validate_bounds(config, dataset):
    if dataset.user_num > config.user_num or dataset.item_num > config.item_num:
        raise ValueError("dataset IDs exceed model bounds; update user_num/item_num in the config")


def validate_model_data(agent, dataset, ratings_path):
    validate_bounds(agent.config, dataset)
    if agent.metadata.get("domain") == "books":
        if agent.metadata.get("ratings_sha256") != file_identity(ratings_path)["sha256"]:
            raise ValueError("book checkpoint does not match this interaction dataset")
