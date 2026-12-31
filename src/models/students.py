"""Spreadsheet-expressible student architectures with BN folding and structured pruning."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Fold a BatchNorm2d into a preceding Conv2d and return a plain Conv2d with bias."""
    w = conv.weight.detach().clone()
    b = (
        conv.bias.detach().clone()
        if conv.bias is not None
        else torch.zeros(conv.out_channels, dtype=w.dtype, device=w.device)
    )
    mean = bn.running_mean.detach()
    var = bn.running_var.detach()
    gamma = bn.weight.detach()
    beta = bn.bias.detach()
    eps = bn.eps

    inv_std = torch.rsqrt(var + eps)
    scale = gamma * inv_std
    w_folded = w * scale.reshape(-1, 1, 1, 1)
    b_folded = (b - mean) * scale + beta

    new_conv = nn.Conv2d(
        in_channels=conv.in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        bias=True,
    )
    new_conv.weight.data.copy_(w_folded)
    new_conv.bias.data.copy_(b_folded)
    return new_conv


def fold_linear_bn(linear: nn.Linear, bn: nn.BatchNorm1d) -> nn.Linear:
    """Fold a BatchNorm1d into a preceding Linear layer."""
    w = linear.weight.detach().clone()
    b = (
        linear.bias.detach().clone()
        if linear.bias is not None
        else torch.zeros(linear.out_features, dtype=w.dtype, device=w.device)
    )
    mean = bn.running_mean.detach()
    var = bn.running_var.detach()
    gamma = bn.weight.detach()
    beta = bn.bias.detach()
    inv_std = torch.rsqrt(var + bn.eps)
    scale = gamma * inv_std

    new_lin = nn.Linear(linear.in_features, linear.out_features, bias=True)
    new_lin.weight.data.copy_(w * scale.reshape(-1, 1))
    new_lin.bias.data.copy_((b - mean) * scale + beta)
    return new_lin


def _topk_indices(scores: torch.Tensor, keep: int) -> torch.Tensor:
    idx = torch.topk(scores, k=keep, largest=True, sorted=False).indices
    return torch.sort(idx).values


class TinyCNN(nn.Module):
    """Tiny formula-friendly CNN for Fashion-MNIST.

    Input: float tensor (N, 1, 28, 28) in [0, 1].
    Modes:
      - pool_mode="stride": conv1(3x3,s=2,p=1)->14x14, conv2(3x3,s=2,p=1)->7x7 (no pool cells)
      - pool_mode="maxpool": conv1(3x3,s=1,p=1)+MaxPool2 -> 14x14, conv2(3x3,s=1,p=1)+MaxPool2 -> 7x7
      - pool_mode="stride_pool": conv1(3x3,s=2,p=1)->14x14, conv2(3x3,s=1,p=1)+MaxPool2 -> 7x7
      - pool_mode="s2_s2_pool": conv1(3x3,s=2,p=1)->14x14, conv2(3x3,s=2,p=1)->7x7, AvgPool(2x2)->3x3 (valid)
    hidden_dim=0 connects flattened conv2 directly to the 10-class output layer.
    """

    def __init__(
        self,
        channels: Tuple[int, int] | List[int] = (8, 12),
        hidden_dim: int = 32,
        pool_mode: str = "stride",
        use_bn: bool = True,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        if pool_mode not in ("stride", "maxpool", "stride_pool", "compact3"):
            raise ValueError(f"Unsupported pool_mode: {pool_mode}")
        c1, c2 = int(channels[0]), int(channels[1])
        self.channels = (c1, c2)
        self.hidden_dim = int(hidden_dim)
        self.pool_mode = pool_mode
        self.use_bn = use_bn
        self.num_classes = num_classes

        s1 = 2 if pool_mode in ("stride", "stride_pool", "compact3") else 1
        s2 = 2 if pool_mode in ("stride", "compact3") else 1
        self.conv1 = nn.Conv2d(1, c1, kernel_size=3, stride=s1, padding=1, bias=not use_bn)
        self.bn1 = nn.BatchNorm2d(c1) if use_bn else nn.Identity()
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, stride=s2, padding=1, bias=not use_bn)
        self.bn2 = nn.BatchNorm2d(c2) if use_bn else nn.Identity()

        if pool_mode == "compact3":
            self.spatial_out = 3  # 7x7 -> AvgPool2d(2, stride=2) -> 3x3
        else:
            self.spatial_out = 7

        flat_dim = c2 * self.spatial_out * self.spatial_out
        if self.hidden_dim > 0:
            self.fc1 = nn.Linear(flat_dim, self.hidden_dim)
            self.fc2 = nn.Linear(self.hidden_dim, num_classes)
        else:
            self.fc1 = None
            self.fc2 = nn.Linear(flat_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        x = F.relu(self.bn1(self.conv1(x)))
        if self.pool_mode == "maxpool":
            x = F.max_pool2d(x, 2)
        a1 = x
        x = F.relu(self.bn2(self.conv2(x)))
        if self.pool_mode in ("maxpool", "stride_pool"):
            x = F.max_pool2d(x, 2)
        elif self.pool_mode == "compact3":
            x = F.avg_pool2d(x, kernel_size=2, stride=2)
        a2 = x
        flat = torch.flatten(x, 1)
        if self.fc1 is not None:
            h = F.relu(self.fc1(flat))
            out = self.fc2(h)
            return a1, a2, h, out
        out = self.fc2(flat)
        return a1, a2, out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)[-1]

    def fold_bn(self) -> "TinyCNN":
        """Return a copy with BatchNorm folded into Conv layers."""
        if not self.use_bn:
            import copy

            return copy.deepcopy(self)
        folded = TinyCNN(
            channels=self.channels,
            hidden_dim=self.hidden_dim,
            pool_mode=self.pool_mode,
            use_bn=False,
            num_classes=self.num_classes,
        )
        folded.conv1 = fold_conv_bn(self.conv1, self.bn1)
        folded.conv2 = fold_conv_bn(self.conv2, self.bn2)
        if self.fc1 is not None and folded.fc1 is not None:
            folded.fc1.load_state_dict(self.fc1.state_dict())
        folded.fc2.load_state_dict(self.fc2.state_dict())
        return folded

    def prune_structured(self, ratio: float) -> "TinyCNN":
        """Physically remove lowest L1-norm filters/neurons; returns a smaller TinyCNN."""
        if ratio <= 0.0:
            return self.fold_bn()
        base = self.fold_bn()
        c1, c2 = base.channels
        new_c1 = max(2, int(round(c1 * (1.0 - ratio))))
        new_c2 = max(2, int(round(c2 * (1.0 - ratio))))
        new_h = max(4, int(round(base.hidden_dim * (1.0 - ratio)))) if base.hidden_dim > 0 else 0

        # L1 norms of output filters / neurons
        c1_scores = base.conv1.weight.detach().abs().sum(dim=(1, 2, 3))
        idx1 = _topk_indices(c1_scores, new_c1)

        c2_scores = base.conv2.weight.detach()[:, idx1, :, :].abs().sum(dim=(1, 2, 3))
        idx2 = _topk_indices(c2_scores, new_c2)

        sp2 = base.spatial_out * base.spatial_out
        flat_idx = torch.cat([idx2 * sp2 + torch.arange(sp2) for idx2 in idx2.tolist()])

        pruned = TinyCNN(
            channels=(new_c1, new_c2),
            hidden_dim=new_h,
            pool_mode=base.pool_mode,
            use_bn=False,
            num_classes=base.num_classes,
        )
        pruned.conv1.weight.data.copy_(base.conv1.weight.data[idx1])
        pruned.conv1.bias.data.copy_(base.conv1.bias.data[idx1])

        pruned.conv2.weight.data.copy_(base.conv2.weight.data[idx2][:, idx1])
        pruned.conv2.bias.data.copy_(base.conv2.bias.data[idx2])

        if base.fc1 is not None and pruned.fc1 is not None:
            fc1_w_sub = base.fc1.weight.data[:, flat_idx]
            h_scores = fc1_w_sub.abs().sum(dim=1)
            idxh = _topk_indices(h_scores, new_h)
            pruned.fc1.weight.data.copy_(fc1_w_sub[idxh])
            pruned.fc1.bias.data.copy_(base.fc1.bias.data[idxh])
            pruned.fc2.weight.data.copy_(base.fc2.weight.data[:, idxh])
            pruned.fc2.bias.data.copy_(base.fc2.bias.data)
        else:
            pruned.fc2.weight.data.copy_(base.fc2.weight.data[:, flat_idx])
            pruned.fc2.bias.data.copy_(base.fc2.bias.data)
        return pruned


class TinyMLP(nn.Module):
    """Tiny formula-friendly MLP with optional 2x2 spatial pooling on the 28x28 input.

    input_pool=1 -> 784 inputs; input_pool=2 -> 14x14 = 196 inputs (4x fewer weights!).
    Note: avg_pool2d(2) is mathematically equivalent to integer sum-pool / 4.
    """

    def __init__(
        self,
        hidden_dim: int = 48,
        input_pool: int = 2,
        num_classes: int = 10,
        use_bn: bool = True,
    ) -> None:
        super().__init__()
        if input_pool not in (1, 2):
            raise ValueError(f"input_pool must be 1 or 2, got {input_pool}")
        self.hidden_dim = int(hidden_dim)
        self.input_pool = int(input_pool)
        self.num_classes = num_classes
        self.use_bn = use_bn
        in_dim = (28 // self.input_pool) ** 2

        self.fc1 = nn.Linear(in_dim, self.hidden_dim, bias=not use_bn)
        self.bn1 = nn.BatchNorm1d(self.hidden_dim) if use_bn else nn.Identity()
        self.fc2 = nn.Linear(self.hidden_dim, num_classes)

    def forward_pool(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_pool == 2:
            # Sum-pool scaled by 1/4 so range stays in [0, 1] during float training.
            x = F.avg_pool2d(x, kernel_size=2, stride=2)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = self.forward_pool(x)
        h = F.relu(self.bn1(self.fc1(flat)))
        return self.fc2(h)

    def fold_bn(self) -> "TinyMLP":
        if not self.use_bn:
            import copy

            return copy.deepcopy(self)
        folded = TinyMLP(
            hidden_dim=self.hidden_dim,
            input_pool=self.input_pool,
            num_classes=self.num_classes,
            use_bn=False,
        )
        folded.fc1 = fold_linear_bn(self.fc1, self.bn1)
        folded.fc2.load_state_dict(self.fc2.state_dict())
        return folded

    def prune_structured(self, ratio: float) -> "TinyMLP":
        if ratio <= 0.0:
            return self.fold_bn()
        base = self.fold_bn()
        new_h = max(4, int(round(base.hidden_dim * (1.0 - ratio))))
        scores = base.fc1.weight.detach().abs().sum(dim=1)
        idxh = _topk_indices(scores, new_h)
        pruned = TinyMLP(
            hidden_dim=new_h,
            input_pool=base.input_pool,
            num_classes=base.num_classes,
            use_bn=False,
        )
        pruned.fc1.weight.data.copy_(base.fc1.weight.data[idxh])
        pruned.fc1.bias.data.copy_(base.fc1.bias.data[idxh])
        pruned.fc2.weight.data.copy_(base.fc2.weight.data[:, idxh])
        pruned.fc2.bias.data.copy_(base.fc2.bias.data)
        return pruned


def build_student(student_cfg: Dict[str, Any]) -> nn.Module:
    arch = student_cfg.get("arch", "tiny_cnn")
    if arch == "tiny_cnn":
        return TinyCNN(
            channels=student_cfg.get("channels", [8, 12]),
            hidden_dim=int(student_cfg.get("hidden_dim", 32)),
            pool_mode=str(student_cfg.get("pool_mode", "stride")),
            use_bn=bool(student_cfg.get("use_bn", True)),
        )
    if arch == "mlp":
        return TinyMLP(
            hidden_dim=int(student_cfg.get("hidden_dim", 48)),
            input_pool=int(student_cfg.get("input_pool", 2)),
            use_bn=bool(student_cfg.get("use_bn", True)),
        )
    raise ValueError(f"Unknown student arch: {arch}")
