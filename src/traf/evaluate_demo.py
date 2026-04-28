from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn.functional as F

from traf.datasets.synthetic import SyntheticTriViewDataset
from traf.episodic import EpisodicSampler
from traf.models.traf_demo import TRAFDemoModel, prototype_logits
from traf.utils import load_yaml, set_seed


def evaluate(config_path: str, checkpoint: str) -> None:
    cfg = load_yaml(config_path)
    set_seed(int(cfg["seed"]) + 1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = SyntheticTriViewDataset(cfg["data"]["root"])
    sampler = EpisodicSampler(
        dataset,
        n_way=int(cfg["episode"]["n_way"]),
        k_shot=int(cfg["episode"]["k_shot"]),
        q_query=int(cfg["episode"]["q_query"]),
        seed=int(cfg["seed"]) + 1,
    )

    model = TRAFDemoModel(
        in_channels=int(cfg["model"]["in_channels"]),
        feature_dim=int(cfg["model"]["feature_dim"]),
        residual_hidden_dim=int(cfg["model"]["residual_hidden_dim"]),
    ).to(device)
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state["model"])
    model.eval()

    acc_list = []
    alpha_list = []
    eval_episodes = int(cfg["episode"]["eval_episodes"])
    with torch.no_grad():
        for _ in range(eval_episodes):
            batch = sampler.sample()
            support_x = batch.support_x.to(device)
            support_y = batch.support_y.to(device)
            query_x = batch.query_x.to(device)
            query_y = batch.query_y.to(device)

            support_branch = model.encode_branches(support_x)
            support_feat, _, _ = model.fuse_and_calibrate(support_x, support_branch, support_y)
            query_feat, alpha, _ = model.fuse_and_calibrate(query_x, support_branch, support_y)
            logits = prototype_logits(support_feat, support_y, query_feat)
            acc_list.append((logits.argmax(dim=1) == query_y).float().mean().item())
            alpha_list.append(alpha.cpu().numpy())

    print(f"Mean episode accuracy: {np.mean(acc_list):.4f} ± {np.std(acc_list):.4f}")
    print(f"Mean branch weights [time, time_frequency, frequency]: {np.mean(alpha_list, axis=0).round(3).tolist()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/demo.yaml")
    parser.add_argument("--checkpoint", type=str, default="outputs/traf_demo.pt")
    args = parser.parse_args()
    evaluate(args.config, args.checkpoint)
