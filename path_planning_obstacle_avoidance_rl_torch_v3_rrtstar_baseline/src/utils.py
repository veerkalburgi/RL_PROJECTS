from __future__ import annotations

import csv
import os
import random
from typing import Iterable

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> torch.device:
    """Resolve runtime device with safe fallback for CUDA/MPS/CPU."""
    requested = device.lower()

    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if requested == "cuda" and not torch.cuda.is_available():
        if torch.backends.mps.is_available():
            print("CUDA not available. Falling back to MPS.")
            return torch.device("mps")
        print("CUDA not available. Falling back to CPU.")
        return torch.device("cpu")

    if requested == "mps" and not torch.backends.mps.is_available():
        if torch.cuda.is_available():
            print("MPS not available. Falling back to CUDA.")
            return torch.device("cuda")
        print("MPS not available. Falling back to CPU.")
        return torch.device("cpu")

    return torch.device(requested)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


class CSVLogger:
    def __init__(self, path: str, fieldnames: Iterable[str]):
        self.path = path
        self.fieldnames = list(fieldnames)
        self._f = open(path, "w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self._f, fieldnames=self.fieldnames)
        self.writer.writeheader()

    def log(self, row: dict) -> None:
        self.writer.writerow(row)
        self._f.flush()

    def close(self) -> None:
        self._f.close()
