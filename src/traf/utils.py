from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


@dataclass
class EpisodeBatch:
    support_x: torch.Tensor  # [N*K, 3, 1, H, W]
    support_y: torch.Tensor  # [N*K]
    query_x: torch.Tensor    # [N*Q, 3, 1, H, W]
    query_y: torch.Tensor    # [N*Q]
