"""Deterministic baseline trainer evaluated strictly on the held-out validation set."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn

from src.data import get_train_val_loaders
from src.models.baseline import (
    build_baseline,
    count_parameters,
    evaluate_model,
    save_baseline_checkpoint,
)
from src.utils import get_machine_info, load_config, set_seed


def train_baseline(cfg: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    proj_cfg = cfg["project"]
    data_cfg = cfg["data"]
    base_cfg = cfg["baseline"]

    seed = int(proj_cfg["seed"])
    deterministic = bool(proj_cfg.get("deterministic", True))
    set_seed(seed, deterministic=deterministic)

    device = base_cfg.get("device", "cpu")
    ckpt_path = Path(base_cfg["checkpoint"])

    train_loader, val_loader = get_train_val_loaders(
        root=data_cfg["root"],
        val_size=int(data_cfg["val_size"]),
        batch_size=int(data_cfg["batch_size"]),
        seed=seed,
        num_workers=int(data_cfg.get("num_workers", 0)),
        download=True,
    )

    if ckpt_path.exists() and not force:
        from src.models.baseline import load_baseline

        model, payload = load_baseline(ckpt_path, device=device)
        val_acc, val_loss = evaluate_model(model, val_loader, device=device)
        print(
            f"[baseline] Loaded existing checkpoint: {ckpt_path} "
            f"(params={payload['num_params']:,}, val_acc={val_acc:.2f}%, val_loss={val_loss:.4f})"
        )
        return {
            "checkpoint": str(ckpt_path),
            "val_acc": val_acc,
            "val_loss": val_loss,
            "num_params": payload["num_params"],
            "loaded_from_disk": True,
        }

    model = build_baseline(base_cfg).to(device)
    num_params = count_parameters(model)
    epochs = int(base_cfg["epochs"])
    lr = float(base_cfg["lr"])
    weight_decay = float(base_cfg.get("weight_decay", 0.0))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    print(
        f"[baseline] Training arch={base_cfg['arch']} on {device} "
        f"(seed={seed}, deterministic={deterministic}, params={num_params:,}, epochs={epochs})"
    )
    machine = get_machine_info()
    print(f"[baseline] Machine: {machine['os']} | {machine['processor']} | cpus={machine['cpu_count']}")

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        running_loss = 0.0
        seen = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * x.size(0)
            seen += int(x.size(0))
        scheduler.step()
        train_loss = running_loss / max(seen, 1)
        val_acc, val_loss = evaluate_model(model, val_loader, device=device)
        ep_dt = time.perf_counter() - ep_t0
        print(
            f"  epoch {epoch:02d}/{epochs:02d} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.2f}% | {ep_dt:.1f}s"
        )
        if val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    elapsed = time.perf_counter() - t0
    assert best_state is not None
    model.load_state_dict(best_state)
    final_val_acc, final_val_loss = evaluate_model(model, val_loader, device=device)

    metrics = {
        "best_epoch": best_epoch,
        "val_acc": round(final_val_acc, 4),
        "val_loss": round(final_val_loss, 6),
        "train_time_sec": round(elapsed, 2),
        "seed": seed,
        "val_size": int(data_cfg["val_size"]),
    }
    save_baseline_checkpoint(model, ckpt_path, base_cfg, metrics)
    ckpt_bytes = ckpt_path.stat().st_size
    print(
        f"[baseline] Saved best checkpoint (epoch {best_epoch}) -> {ckpt_path} "
        f"({ckpt_bytes:,} bytes, val_acc={final_val_acc:.2f}%, total={elapsed:.1f}s)"
    )
    return {
        "checkpoint": str(ckpt_path),
        "val_acc": final_val_acc,
        "val_loss": final_val_loss,
        "num_params": num_params,
        "checkpoint_bytes": ckpt_bytes,
        "best_epoch": best_epoch,
        "train_time_sec": elapsed,
        "loaded_from_disk": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TinySheet placeholder baseline CNN.")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config.")
    parser.add_argument("--force", action="store_true", help="Retrain even if checkpoint exists.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    train_baseline(cfg, force=args.force)


if __name__ == "__main__":
    main()
