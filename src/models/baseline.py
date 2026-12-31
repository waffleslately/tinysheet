"""Swappable baseline classifier interface and placeholder SmallCNN."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn


class SmallCNN(nn.Module):
    """Placeholder baseline CNN for Fashion-MNIST.

    Input: float tensor of shape (N, 1, 28, 28) scaled to [0, 1].
    Output: logits tensor of shape (N, 10).
    """

    def __init__(
        self,
        channels: Tuple[int, int] | list[int] = (16, 32),
        hidden_dim: int = 64,
        dropout: float = 0.25,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        c1, c2 = int(channels[0]), int(channels[1])
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 28 -> 14
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14 -> 7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c2 * 7 * 7, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


BASELINE_REGISTRY: Dict[str, Callable[[Dict[str, Any]], nn.Module]] = {
    "small_cnn": lambda cfg: SmallCNN(
        channels=cfg.get("channels", [16, 32]),
        hidden_dim=int(cfg.get("hidden_dim", 64)),
        dropout=float(cfg.get("dropout", 0.25)),
    ),
}


def build_baseline(baseline_cfg: Dict[str, Any]) -> nn.Module:
    arch = baseline_cfg.get("arch", "small_cnn")
    if arch not in BASELINE_REGISTRY:
        raise ValueError(f"Unknown baseline arch '{arch}'. Available: {list(BASELINE_REGISTRY)}")
    return BASELINE_REGISTRY[arch](baseline_cfg)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save_baseline_checkpoint(
    model: nn.Module,
    path: str | Path,
    baseline_cfg: Dict[str, Any],
    metrics: Dict[str, Any],
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": baseline_cfg.get("arch", "small_cnn"),
        "baseline_cfg": dict(baseline_cfg),
        "state_dict": model.state_dict(),
        "metrics": dict(metrics),
        "input_range": "float [0, 1], shape (N, 1, 28, 28)",
        "num_params": count_parameters(model),
    }
    torch.save(payload, out_path)
    return out_path


def load_baseline(path: str | Path, device: str = "cpu") -> Tuple[nn.Module, Dict[str, Any]]:
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    model = build_baseline(payload["baseline_cfg"])
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: str = "cpu",
) -> Tuple[float, float]:
    """Return (accuracy_pct, avg_loss)."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    correct = 0
    total = 0
    loss_sum = 0.0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        loss_sum += float(loss.item()) * x.size(0)
        preds = logits.argmax(dim=1)
        correct += int((preds == y).sum().item())
        total += int(x.size(0))
    return 100.0 * correct / max(total, 1), loss_sum / max(total, 1)


@torch.no_grad()
def predict_baseline_uint8(
    model: nn.Module,
    images_uint8: np.ndarray,
    batch_size: int = 256,
    device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict classes and logits for uint8 images shaped (N, 28, 28) or (N, 1, 28, 28)."""
    arr = np.asarray(images_uint8, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, None, :, :]
    elif arr.ndim != 4:
        raise ValueError(f"Expected 3D or 4D array, got shape {arr.shape}")
    arr = arr / 255.0

    model.eval()
    all_logits = []
    for start in range(0, len(arr), batch_size):
        batch = torch.from_numpy(arr[start : start + batch_size]).to(device)
        logits = model(batch).cpu().numpy()
        all_logits.append(logits)
    logits_np = np.concatenate(all_logits, axis=0)
    preds_np = logits_np.argmax(axis=1).astype(np.int64)
    return preds_np, logits_np
