"""Phase 1 tests: data split integrity, determinism, and baseline checkpoint interface."""

from pathlib import Path

import numpy as np
import torch

from src.data import _make_split_indices, get_train_val_datasets
from src.models.baseline import (
    build_baseline,
    load_baseline,
    predict_baseline_uint8,
)
from src.utils import load_config, set_seed


def test_split_indices_disjoint_and_deterministic() -> None:
    tr1, va1 = _make_split_indices(total=60000, val_size=5000, seed=42)
    tr2, va2 = _make_split_indices(total=60000, val_size=5000, seed=42)
    assert tr1 == tr2
    assert va1 == va2
    assert len(tr1) == 55000
    assert len(va1) == 5000
    assert set(tr1).isdisjoint(set(va1))
    assert len(set(tr1) | set(va1)) == 60000


def test_dataset_shapes_and_range() -> None:
    cfg = load_config("config.yaml")
    data_root = Path(cfg["data"]["root"])
    if not data_root.exists():
        # Skip only if dataset wasn't downloaded yet.
        return
    train_ds, val_ds, train_idx, val_idx = get_train_val_datasets(
        root=data_root,
        val_size=int(cfg["data"]["val_size"]),
        seed=int(cfg["project"]["seed"]),
        download=False,
    )
    assert len(train_ds) == 55000
    assert len(val_ds) == 5000
    assert set(train_idx).isdisjoint(set(val_idx))
    x, y = val_ds[0]
    assert x.shape == (1, 28, 28)
    assert 0.0 <= float(x.min()) and float(x.max()) <= 1.0
    assert 0 <= int(y) <= 9


def test_baseline_forward_determinism_and_checkpoint() -> None:
    cfg = load_config("config.yaml")
    set_seed(42, deterministic=True)
    m1 = build_baseline(cfg["baseline"])
    set_seed(42, deterministic=True)
    m2 = build_baseline(cfg["baseline"])
    x = torch.rand(4, 1, 28, 28)
    m1.eval()
    m2.eval()
    with torch.no_grad():
        y1 = m1(x)
        y2 = m2(x)
    assert y1.shape == (4, 10)
    assert torch.equal(y1, y2)

    ckpt_path = Path(cfg["baseline"]["checkpoint"])
    assert ckpt_path.exists(), f"Missing baseline checkpoint: {ckpt_path}"
    loaded, payload = load_baseline(ckpt_path, device="cpu")
    assert payload["metrics"]["val_acc"] > 80.0
    dummy = np.zeros((3, 28, 28), dtype=np.uint8)
    preds, logits = predict_baseline_uint8(loaded, dummy)
    assert preds.shape == (3,)
    assert logits.shape == (3, 10)
