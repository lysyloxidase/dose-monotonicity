"""Shared utilities: config loading, seeding, logging."""
from __future__ import annotations

import logging
import os
import random
from pathlib import Path

import numpy as np
import yaml


def load_config(path: str = "config/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def set_seeds(seed: int) -> None:
    """Seed numpy + stdlib random (torch too if present). Sekcja 12."""
    random.seed(seed)
    np.random.seed(seed)
    try:  # torch only present in the model stages
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def get_logger(name: str, log_dir: str = "results/logs", level: str = "INFO") -> logging.Logger:
    """Logger writing to results/logs/<name>.log and the console (Sekcja 12)."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(getattr(logging, level))
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s | %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(os.path.join(log_dir, f"{name}.log"))
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger
