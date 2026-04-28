from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class SyntheticTriViewDataset(Dataset):
    """Synthetic tri-view dataset for public demo only.

    X.npy shape: [N, 3, 1, H, W]
    y.npy shape: [N]
    """

    def __init__(self, root: str):
        self.x = np.load(f"{root}/X.npy").astype("float32")
        self.y = np.load(f"{root}/y.npy").astype("int64")
        if self.x.ndim != 5 or self.x.shape[1] != 3:
            raise ValueError("Expected X shape [N, 3, 1, H, W].")

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.x[idx]), torch.tensor(self.y[idx], dtype=torch.long)

    @property
    def labels(self) -> np.ndarray:
        return self.y
