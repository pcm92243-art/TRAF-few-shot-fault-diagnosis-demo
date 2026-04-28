from __future__ import annotations

import argparse
import os

import torch
import torch.nn.functional as F

from traf.datasets.synthetic import SyntheticTriViewDataset
from traf.episodic import EpisodicSampler
from traf.models.traf_demo import TRAFDemoModel, prototype_logits
from traf.utils import ensure_dir, load_yaml, set_seed


def train(config_path: str) -> None:
    cfg = load_yaml(config_path)
    set_seed(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = SyntheticTriViewDataset(cfg["data"]["root"])
    sampler = EpisodicSampler(
        dataset,
        n_way=int(cfg["episode"]["n_way"]),
        k_shot=int(cfg["episode"]["k_shot"]),
        q_query=int(cfg["episode"]["q_query"]),
        seed=int(cfg["seed"]),
    )

    model = TRAFDemoModel(
        in_channels=int(cfg["model"]["in_channels"]),
        feature_dim=int(cfg["model"]["feature_dim"]),
        residual_hidden_dim=int(cfg["model"]["residual_hidden_dim"]),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["optim"]["lr"]),
        weight_decay=float(cfg["optim"]["weight_decay"]),
    )

    train_episodes = int(cfg["episode"]["train_episodes"])
    lambda_residual = float(cfg["optim"]["lambda_residual"])
    model.train()

    for episode_idx in range(1, train_episodes + 1):
        batch = sampler.sample()
        support_x = batch.support_x.to(device)
        support_y = batch.support_y.to(device)
        query_x = batch.query_x.to(device)
        query_y = batch.query_y.to(device)

        support_branch = model.encode_branches(support_x)
        support_feat, alpha_s, residual_reg_s = model.fuse_and_calibrate(support_x, support_branch, support_y)
        query_feat, alpha_q, residual_reg_q = model.fuse_and_calibrate(query_x, support_branch, support_y)

        logits = prototype_logits(support_feat, support_y, query_feat)
        cls_loss = F.cross_entropy(logits, query_y)
        residual_reg = 0.5 * (residual_reg_s + residual_reg_q)
        loss = cls_loss + lambda_residual * residual_reg

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        acc = (logits.argmax(dim=1) == query_y).float().mean().item()
        if episode_idx == 1 or episode_idx % 10 == 0:
            print(
                f"episode={episode_idx:04d} loss={loss.item():.4f} "
                f"acc={acc:.4f} alpha={alpha_q.detach().cpu().numpy().round(3).tolist()}"
            )

    ensure_dir(cfg["output"]["dir"])
    torch.save({"model": model.state_dict(), "config": cfg}, cfg["output"]["checkpoint"])
    print(f"Saved checkpoint to {cfg['output']['checkpoint']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/demo.yaml")
    args = parser.parse_args()
    train(args.config)
