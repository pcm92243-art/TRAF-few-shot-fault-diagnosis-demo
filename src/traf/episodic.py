from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

from traf.utils import EpisodeBatch


class EpisodicSampler:
    """Sample N-way K-shot episodes from a labeled dataset."""

    def __init__(self, dataset, n_way: int, k_shot: int, q_query: int, seed: int = 42):
        self.dataset = dataset
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query
        self.rng = np.random.default_rng(seed)
        self.index_by_class: Dict[int, List[int]] = {}
        for idx, label in enumerate(dataset.labels.tolist()):
            self.index_by_class.setdefault(int(label), []).append(idx)
        self.classes = sorted(self.index_by_class.keys())
        if len(self.classes) < n_way:
            raise ValueError(f"Dataset has {len(self.classes)} classes, but n_way={n_way}.")

    def sample(self) -> EpisodeBatch:
        selected_classes = self.rng.choice(self.classes, size=self.n_way, replace=False)
        support_x, support_y, query_x, query_y = [], [], [], []

        for new_label, cls in enumerate(selected_classes):
            candidates = self.index_by_class[int(cls)]
            required = self.k_shot + self.q_query
            if len(candidates) < required:
                raise ValueError(f"Class {cls} has fewer than {required} samples.")
            chosen = self.rng.choice(candidates, size=required, replace=False)
            support_indices = chosen[: self.k_shot]
            query_indices = chosen[self.k_shot :]

            for idx in support_indices:
                x, _ = self.dataset[int(idx)]
                support_x.append(x)
                support_y.append(new_label)
            for idx in query_indices:
                x, _ = self.dataset[int(idx)]
                query_x.append(x)
                query_y.append(new_label)

        return EpisodeBatch(
            support_x=torch.stack(support_x),
            support_y=torch.tensor(support_y, dtype=torch.long),
            query_x=torch.stack(query_x),
            query_y=torch.tensor(query_y, dtype=torch.long),
        )
