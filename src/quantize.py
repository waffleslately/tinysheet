"""Quantization-aware training (QAT), exact integer export, and predict() adapter.

Spreadsheet arithmetic contract (identical in Python int64 and Excel/LibreOffice float64):
  - Input pixels: exact integers in [0, 255].
  - MLP 2x2 pool (if used): exact integer 2x2 sum in [0, 1020] (input_scale = 1/1020).
  - Weights: signed integers in [-w_qmax, w_qmax] (w_qmax=127 for int8, 7 for int4).
  - Biases: signed integers scaled by (in_scale * w_scale).
  - ReLU layer requantization (bit-exact in IEEE-754 float64 when acc*M_int < 2^53):
        a_q = min(a_qmax, max(0, floor((acc * M_int + 2^(S-1)) / 2^S)))
  - Final output layer scores: exact integer accumulator * out_scale (or raw int64 if unscaled).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.students import TinyCNN, TinyMLP


def _w_qmax(bit_width: int) -> int:
    if bit_width == 8:
        return 127
    if bit_width == 4:
        return 7
    raise ValueError(f"Unsupported bit_width={bit_width}; expected 8 or 4.")


def _a_qmax(bit_width: int) -> int:
    if bit_width == 8:
        return 127
    if bit_width == 4:
        return 15
    raise ValueError(f"Unsupported bit_width={bit_width}; expected 8 or 4.")


class _FakeQuantWeightSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, w: torch.Tensor, scale: torch.Tensor, qmax: int) -> torch.Tensor:
        w_q = torch.clamp(torch.round(w / scale), -qmax, qmax)
        return w_q * scale

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None, None]:
        return grad_output, None, None


class _FakeQuantActSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, scale: torch.Tensor, qmax: int) -> torch.Tensor:
        x_q = torch.clamp(torch.round(x / scale), 0, qmax)
        return x_q * scale

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None, None]:
        return grad_output, None, None


def fake_quant_weight(w: torch.Tensor, qmax: int) -> torch.Tensor:
    max_abs = w.detach().abs().max().clamp(min=1e-8)
    scale = max_abs / float(qmax)
    return _FakeQuantWeightSTE.apply(w, scale, qmax)


def fake_quant_act(x: torch.Tensor, a_max: float, qmax: int) -> torch.Tensor:
    scale = torch.tensor(max(float(a_max), 1e-6) / float(qmax), dtype=x.dtype, device=x.device)
    return _FakeQuantActSTE.apply(x, scale, qmax)


class QATWrapper(nn.Module):
    """Wraps a BN-folded TinyCNN or TinyMLP with fake quantization during QAT."""

    def __init__(self, model: nn.Module, bit_width: int = 8) -> None:
        super().__init__()
        self.model = model
        self.bit_width = int(bit_width)
        self.wq = _w_qmax(self.bit_width)
        self.aq = _a_qmax(self.bit_width)
        # Running max activation observers (calibrated before/during QAT).
        self.act_max: Dict[str, float] = {"a1": 1.0, "a2": 1.0, "h": 1.0}
        self._ema = 0.9

    def _update_obs(self, name: str, t: torch.Tensor, training: bool) -> float:
        cur = float(t.detach().max().item())
        if training:
            # Slightly damp spikes while tracking upper range.
            prev = self.act_max[name]
            self.act_max[name] = max(1e-4, self._ema * prev + (1.0 - self._ema) * cur)
        return self.act_max[name]

    def calibrate(self, loader: torch.utils.data.DataLoader, num_batches: int = 20) -> None:
        """Estimate activation maxima using percentile-free max across calibration batches."""
        self.eval()
        maxes = {"a1": 0.0, "a2": 0.0, "h": 0.0}
        with torch.no_grad():
            for i, (x, _) in enumerate(loader):
                if i >= num_batches:
                    break
                if isinstance(self.model, TinyCNN):
                    m = self.model
                    a1 = F.relu(m.conv1(x))
                    if m.pool_mode == "maxpool":
                        a1 = F.max_pool2d(a1, 2)
                    maxes["a1"] = max(maxes["a1"], float(torch.quantile(a1.flatten(), 0.9995).item()))
                    a2 = F.relu(m.conv2(a1))
                    if m.pool_mode in ("maxpool", "stride_pool"):
                        a2 = F.max_pool2d(a2, 2)
                    elif m.pool_mode == "compact3":
                        a2 = F.avg_pool2d(a2, 2, stride=2)
                    maxes["a2"] = max(maxes["a2"], float(torch.quantile(a2.flatten(), 0.9995).item()))
                    flat = torch.flatten(a2, 1)
                    if m.fc1 is not None:
                        h = F.relu(m.fc1(flat))
                        maxes["h"] = max(maxes["h"], float(torch.quantile(h.flatten(), 0.9995).item()))
                elif isinstance(self.model, TinyMLP):
                    flat = self.model.forward_pool(x)
                    h = F.relu(self.model.fc1(flat))
                    maxes["h"] = max(maxes["h"], float(torch.quantile(h.flatten(), 0.9995).item()))
        for k, v in maxes.items():
            if v > 0:
                self.act_max[k] = v

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(self.model, TinyCNN):
            m = self.model
            # Input quantized to uint8 [0, 255]
            x = fake_quant_act(x, 1.0, 255)
            w1 = fake_quant_weight(m.conv1.weight, self.wq)
            a1 = F.relu(F.conv2d(x, w1, m.conv1.bias, stride=m.conv1.stride, padding=m.conv1.padding))
            if m.pool_mode == "maxpool":
                a1 = F.max_pool2d(a1, 2)
            a1_max = self._update_obs("a1", a1, self.training)
            a1 = fake_quant_act(a1, a1_max, self.aq)

            w2 = fake_quant_weight(m.conv2.weight, self.wq)
            a2 = F.relu(F.conv2d(a1, w2, m.conv2.bias, stride=m.conv2.stride, padding=m.conv2.padding))
            if m.pool_mode in ("maxpool", "stride_pool"):
                a2 = F.max_pool2d(a2, 2)
            elif m.pool_mode == "compact3":
                a2 = F.avg_pool2d(a2, 2, stride=2)
            a2_max = self._update_obs("a2", a2, self.training)
            a2 = fake_quant_act(a2, a2_max, self.aq)

            flat = torch.flatten(a2, 1)
            if m.fc1 is not None:
                wf1 = fake_quant_weight(m.fc1.weight, self.wq)
                h = F.relu(F.linear(flat, wf1, m.fc1.bias))
                h_max = self._update_obs("h", h, self.training)
                h = fake_quant_act(h, h_max, self.aq)
                wf2 = fake_quant_weight(m.fc2.weight, self.wq)
                return F.linear(h, wf2, m.fc2.bias)
            wf2 = fake_quant_weight(m.fc2.weight, self.wq)
            return F.linear(flat, wf2, m.fc2.bias)

        if isinstance(self.model, TinyMLP):
            m = self.model
            flat = m.forward_pool(x)
            in_qmax = 1020 if m.input_pool == 2 else 255
            flat = fake_quant_act(flat, 1.0, in_qmax)
            wf1 = fake_quant_weight(m.fc1.weight, self.wq)
            h = F.relu(F.linear(flat, wf1, m.fc1.bias))
            h_max = self._update_obs("h", h, self.training)
            h = fake_quant_act(h, h_max, self.aq)
            wf2 = fake_quant_weight(m.fc2.weight, self.wq)
            return F.linear(h, wf2, m.fc2.bias)

        raise TypeError(f"Unsupported model type for QAT: {type(self.model)}")


def _quantize_ratio_to_int_shift(ratio: float, shift: int = 20) -> Tuple[int, int]:
    """Approximate positive float ratio as M_int / 2^shift."""
    m_int = max(1, int(round(ratio * (1 << shift))))
    return m_int, shift


def _quantize_tensor_sym(w: np.ndarray, qmax: int) -> Tuple[np.ndarray, float]:
    max_abs = float(np.max(np.abs(w)))
    scale = max(max_abs, 1e-8) / float(qmax)
    w_q = np.clip(np.round(w / scale), -qmax, qmax).astype(np.int64)
    return w_q, scale


def _quantize_bias(b: np.ndarray, acc_scale: float) -> np.ndarray:
    return np.round(b / acc_scale).astype(np.int64)


def export_quantized_spec(
    model: nn.Module,
    bit_width: int,
    act_max: Dict[str, float],
    shift: int = 20,
    metadata: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Convert a BN-folded TinyCNN or TinyMLP into an exact integer spec dict."""
    wq = _w_qmax(bit_width)
    aq = _a_qmax(bit_width)
    model_cpu = model.eval().cpu()

    if isinstance(model_cpu, TinyCNN):
        layers: List[Dict[str, Any]] = []
        in_scale = 1.0 / 255.0

        # Conv1
        w1 = model_cpu.conv1.weight.detach().numpy()
        b1 = model_cpu.conv1.bias.detach().numpy()
        w1_q, w1_s = _quantize_tensor_sym(w1, wq)
        b1_q = _quantize_bias(b1, in_scale * w1_s)
        a1_s = max(float(act_max.get("a1", 1.0)), 1e-6) / float(aq)
        m1, s1 = _quantize_ratio_to_int_shift((in_scale * w1_s) / a1_s, shift=shift)
        layers.append({
            "type": "conv2d",
            "name": "conv1",
            "stride": int(model_cpu.conv1.stride[0]),
            "padding": int(model_cpu.conv1.padding[0]),
            "pool": "max2" if model_cpu.pool_mode == "maxpool" else "none",
            "weight": w1_q.tolist(),
            "bias": b1_q.tolist(),
            "M_int": int(m1),
            "shift": int(s1),
            "out_qmax": int(aq),
            "weight_scale": float(w1_s),
        })

        # Conv2
        w2 = model_cpu.conv2.weight.detach().numpy()
        b2 = model_cpu.conv2.bias.detach().numpy()
        w2_q, w2_s = _quantize_tensor_sym(w2, wq)
        b2_q = _quantize_bias(b2, a1_s * w2_s)
        a2_s = max(float(act_max.get("a2", 1.0)), 1e-6) / float(aq)
        if model_cpu.pool_mode == "compact3":
            # AvgPool2d(2) implemented as integer sum-pool (4x) absorbed into scale!
            pool2 = "sum2"
            a2_eff_s = a2_s / 4.0
        elif model_cpu.pool_mode in ("maxpool", "stride_pool"):
            pool2 = "max2"
            a2_eff_s = a2_s
        else:
            pool2 = "none"
            a2_eff_s = a2_s
        m2, s2 = _quantize_ratio_to_int_shift((a1_s * w2_s) / a2_s, shift=shift)
        layers.append({
            "type": "conv2d",
            "name": "conv2",
            "stride": int(model_cpu.conv2.stride[0]),
            "padding": int(model_cpu.conv2.padding[0]),
            "pool": pool2,
            "weight": w2_q.tolist(),
            "bias": b2_q.tolist(),
            "M_int": int(m2),
            "shift": int(s2),
            "out_qmax": int(aq),
            "weight_scale": float(w2_s),
        })

        cur_scale = a2_eff_s
        if model_cpu.fc1 is not None:
            wf1 = model_cpu.fc1.weight.detach().numpy()
            bf1 = model_cpu.fc1.bias.detach().numpy()
            wf1_q, wf1_s = _quantize_tensor_sym(wf1, wq)
            bf1_q = _quantize_bias(bf1, cur_scale * wf1_s)
            h_s = max(float(act_max.get("h", 1.0)), 1e-6) / float(aq)
            mf1, sf1 = _quantize_ratio_to_int_shift((cur_scale * wf1_s) / h_s, shift=shift)
            layers.append({
                "type": "linear",
                "name": "fc1",
                "relu": True,
                "weight": wf1_q.tolist(),
                "bias": bf1_q.tolist(),
                "M_int": int(mf1),
                "shift": int(sf1),
                "out_qmax": int(aq),
                "weight_scale": float(wf1_s),
            })
            cur_scale = h_s

        wf2 = model_cpu.fc2.weight.detach().numpy()
        bf2 = model_cpu.fc2.bias.detach().numpy()
        wf2_q, wf2_s = _quantize_tensor_sym(wf2, wq)
        bf2_q = _quantize_bias(bf2, cur_scale * wf2_s)
        out_scale = float(cur_scale * wf2_s)
        layers.append({
            "type": "linear",
            "name": "fc_out",
            "relu": False,
            "weight": wf2_q.tolist(),
            "bias": bf2_q.tolist(),
            "out_scale": out_scale,
            "weight_scale": float(wf2_s),
        })
        return {
            "arch": "tiny_cnn",
            "pool_mode": model_cpu.pool_mode,
            "channels": list(model_cpu.channels),
            "hidden_dim": int(model_cpu.hidden_dim),
            "bit_width": int(bit_width),
            "input_pool": 1,
            "quantized": True,
            "layers": layers,
            "metadata": metadata or {},
        }

    if isinstance(model_cpu, TinyMLP):
        in_scale = (1.0 / 1020.0) if model_cpu.input_pool == 2 else (1.0 / 255.0)
        wf1 = model_cpu.fc1.weight.detach().numpy()
        bf1 = model_cpu.fc1.bias.detach().numpy()
        wf1_q, wf1_s = _quantize_tensor_sym(wf1, wq)
        bf1_q = _quantize_bias(bf1, in_scale * wf1_s)
        h_s = max(float(act_max.get("h", 1.0)), 1e-6) / float(aq)
        mf1, sf1 = _quantize_ratio_to_int_shift((in_scale * wf1_s) / h_s, shift=shift)

        wf2 = model_cpu.fc2.weight.detach().numpy()
        bf2 = model_cpu.fc2.bias.detach().numpy()
        wf2_q, wf2_s = _quantize_tensor_sym(wf2, wq)
        bf2_q = _quantize_bias(bf2, h_s * wf2_s)
        out_scale = float(h_s * wf2_s)

        layers = [
            {
                "type": "linear",
                "name": "fc1",
                "relu": True,
                "weight": wf1_q.tolist(),
                "bias": bf1_q.tolist(),
                "M_int": int(mf1),
                "shift": int(sf1),
                "out_qmax": int(aq),
                "weight_scale": float(wf1_s),
            },
            {
                "type": "linear",
                "name": "fc_out",
                "relu": False,
                "weight": wf2_q.tolist(),
                "bias": bf2_q.tolist(),
                "out_scale": out_scale,
                "weight_scale": float(wf2_s),
            },
        ]
        return {
            "arch": "mlp",
            "hidden_dim": int(model_cpu.hidden_dim),
            "bit_width": int(bit_width),
            "input_pool": int(model_cpu.input_pool),
            "quantized": True,
            "layers": layers,
            "metadata": metadata or {},
        }

    raise TypeError(f"Unsupported model type for export: {type(model)}")


def export_float_spec(
    model: nn.Module,
    metadata: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Export a BN-folded float student (when quantization is switched off)."""
    model_cpu = model.eval().cpu()
    if isinstance(model_cpu, TinyCNN):
        layers: List[Dict[str, Any]] = [
            {
                "type": "conv2d",
                "name": "conv1",
                "stride": int(model_cpu.conv1.stride[0]),
                "padding": int(model_cpu.conv1.padding[0]),
                "pool": "max2" if model_cpu.pool_mode == "maxpool" else "none",
                "weight": np.round(model_cpu.conv1.weight.detach().numpy(), 6).tolist(),
                "bias": np.round(model_cpu.conv1.bias.detach().numpy(), 6).tolist(),
            },
            {
                "type": "conv2d",
                "name": "conv2",
                "stride": int(model_cpu.conv2.stride[0]),
                "padding": int(model_cpu.conv2.padding[0]),
                "pool": (
                    "avg2" if model_cpu.pool_mode == "compact3"
                    else ("max2" if model_cpu.pool_mode in ("maxpool", "stride_pool") else "none")
                ),
                "weight": np.round(model_cpu.conv2.weight.detach().numpy(), 6).tolist(),
                "bias": np.round(model_cpu.conv2.bias.detach().numpy(), 6).tolist(),
            },
        ]
        if model_cpu.fc1 is not None:
            layers.append({
                "type": "linear",
                "name": "fc1",
                "relu": True,
                "weight": np.round(model_cpu.fc1.weight.detach().numpy(), 6).tolist(),
                "bias": np.round(model_cpu.fc1.bias.detach().numpy(), 6).tolist(),
            })
        layers.append({
            "type": "linear",
            "name": "fc_out",
            "relu": False,
            "weight": np.round(model_cpu.fc2.weight.detach().numpy(), 6).tolist(),
            "bias": np.round(model_cpu.fc2.bias.detach().numpy(), 6).tolist(),
        })
        return {
            "arch": "tiny_cnn",
            "pool_mode": model_cpu.pool_mode,
            "channels": list(model_cpu.channels),
            "hidden_dim": int(model_cpu.hidden_dim),
            "bit_width": 32,
            "input_pool": 1,
            "quantized": False,
            "layers": layers,
            "metadata": metadata or {},
        }
    if isinstance(model_cpu, TinyMLP):
        return {
            "arch": "mlp",
            "hidden_dim": int(model_cpu.hidden_dim),
            "bit_width": 32,
            "input_pool": int(model_cpu.input_pool),
            "quantized": False,
            "layers": [
                {
                    "type": "linear",
                    "name": "fc1",
                    "relu": True,
                    "weight": np.round(model_cpu.fc1.weight.detach().numpy(), 6).tolist(),
                    "bias": np.round(model_cpu.fc1.bias.detach().numpy(), 6).tolist(),
                },
                {
                    "type": "linear",
                    "name": "fc_out",
                    "relu": False,
                    "weight": np.round(model_cpu.fc2.weight.detach().numpy(), 6).tolist(),
                    "bias": np.round(model_cpu.fc2.bias.detach().numpy(), 6).tolist(),
                },
            ],
            "metadata": metadata or {},
        }
    raise TypeError(f"Unsupported model type: {type(model)}")


def count_spec_params(spec: Dict[str, Any]) -> int:
    total = 0
    for layer in spec["layers"]:
        total += int(np.asarray(layer["weight"]).size)
        total += int(np.asarray(layer["bias"]).size)
    return total


def _requant_relu_int64(acc: np.ndarray, m_int: int, shift: int, out_qmax: int) -> np.ndarray:
    """Bit-exact fixed-point ReLU requantization matching Calc/Excel INT((acc*M + half)/2^S)."""
    half = 1 << (shift - 1)
    # Only apply shift to positive values; negatives clamp to 0 immediately.
    pos = np.maximum(acc, 0)
    scaled = (pos * np.int64(m_int) + np.int64(half)) >> np.int64(shift)
    return np.minimum(scaled, np.int64(out_qmax))


def _conv2d_numpy_int64(
    x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int, padding: int
) -> np.ndarray:
    """x: (N, C_in, H, W) int64; w: (C_out, C_in, kH, kW) int64; b: (C_out,) int64."""
    n, c_in, h, ww = x.shape
    c_out, _, kh, kw = w.shape
    if padding > 0:
        x_pad = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)), mode="constant")
    else:
        x_pad = x
    oh = (h + 2 * padding - kh) // stride + 1
    ow = (ww + 2 * padding - kw) // stride + 1
    out = np.zeros((n, c_out, oh, ow), dtype=np.int64)
    for dy in range(kh):
        y_end = dy + oh * stride
        for dx in range(kw):
            x_end = dx + ow * stride
            patch = x_pad[:, :, dy:y_end:stride, dx:x_end:stride]  # (N, C_in, oh, ow)
            # (N, C_in, oh, ow) x (C_out, C_in) -> (N, C_out, oh, ow)
            out += np.einsum("nihw,oi->nohw", patch, w[:, :, dy, dx])
    out += b[None, :, None, None]
    return out


def _maxpool2_numpy(x: np.ndarray) -> np.ndarray:
    n, c, h, w = x.shape
    oh, ow = h // 2, w // 2
    cropped = x[:, :, : oh * 2, : ow * 2].reshape(n, c, oh, 2, ow, 2)
    return cropped.max(axis=(3, 5))


def _sumpool2_numpy(x: np.ndarray) -> np.ndarray:
    n, c, h, w = x.shape
    oh, ow = h // 2, w // 2
    cropped = x[:, :, : oh * 2, : ow * 2].reshape(n, c, oh, 2, ow, 2)
    return cropped.sum(axis=(3, 5))


def run_spec_inference(
    spec: Dict[str, Any],
    images_uint8: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run exact spreadsheet-matching inference on uint8 images shaped (N,28,28) or (N,1,28,28).

    Returns (preds_int64[N], scores_float64[N, 10]).
    For quantized specs, internal arithmetic is pure int64 and tracks max_abs_intermediate
    compatibility (< 2^53 for IEEE-754 float64 exactness).
    """
    arr = np.asarray(images_uint8)
    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0, :, :]
    if arr.ndim != 3 or arr.shape[1:] != (28, 28):
        raise ValueError(f"Expected images of shape (N, 28, 28) or (N, 1, 28, 28), got {arr.shape}")

    if spec.get("quantized", True):
        x = np.rint(arr).astype(np.int64)[:, None, :, :]  # (N, 1, 28, 28)
        if spec.get("input_pool", 1) == 2:
            x = _sumpool2_numpy(x)  # (N, 1, 14, 14), range 0..1020
        cur: np.ndarray = x
        for layer in spec["layers"]:
            ltype = layer["type"]
            w = np.asarray(layer["weight"], dtype=np.int64)
            b = np.asarray(layer["bias"], dtype=np.int64)
            if ltype == "conv2d":
                acc = _conv2d_numpy_int64(
                    cur, w, b, stride=int(layer["stride"]), padding=int(layer["padding"])
                )
                act = _requant_relu_int64(acc, int(layer["M_int"]), int(layer["shift"]), int(layer["out_qmax"]))
                pool = layer.get("pool", "none")
                if pool == "max2":
                    act = _maxpool2_numpy(act)
                elif pool == "sum2":
                    act = _sumpool2_numpy(act)
                cur = act
            elif ltype == "linear":
                flat = cur.reshape(cur.shape[0], -1)
                acc = flat @ w.T + b[None, :]
                if layer.get("relu", False):
                    cur = _requant_relu_int64(acc, int(layer["M_int"]), int(layer["shift"]), int(layer["out_qmax"]))
                else:
                    out_scale = float(layer.get("out_scale", 1.0))
                    scores = acc.astype(np.float64) * out_scale
                    preds = scores.argmax(axis=1).astype(np.int64)
                    return preds, scores
            else:
                raise ValueError(f"Unknown layer type: {ltype}")
        raise RuntimeError("Spec missing final non-relu linear layer.")

    # Float (non-quantized) fallback path for ablation when quantization.enabled=false.
    x_f = arr.astype(np.float64)[:, None, :, :] / 255.0
    if spec.get("input_pool", 1) == 2:
        x_f = _sumpool2_numpy(x_f) / 4.0
    cur_f = x_f
    for layer in spec["layers"]:
        w = np.asarray(layer["weight"], dtype=np.float64)
        b = np.asarray(layer["bias"], dtype=np.float64)
        if layer["type"] == "conv2d":
            t = torch.nn.functional.conv2d(
                torch.from_numpy(cur_f),
                torch.from_numpy(w),
                torch.from_numpy(b),
                stride=int(layer["stride"]),
                padding=int(layer["padding"]),
            ).numpy()
            t = np.maximum(t, 0.0)
            pool = layer.get("pool", "none")
            if pool == "max2":
                t = _maxpool2_numpy(t)
            elif pool == "avg2":
                t = _sumpool2_numpy(t) / 4.0
            cur_f = t
        elif layer["type"] == "linear":
            flat = cur_f.reshape(cur_f.shape[0], -1)
            acc = flat @ w.T + b[None, :]
            if layer.get("relu", False):
                cur_f = np.maximum(acc, 0.0)
            else:
                preds = acc.argmax(axis=1).astype(np.int64)
                return preds, acc
    raise RuntimeError("Spec missing final linear layer.")


def save_spec(spec: Dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(spec, f, separators=(",", ":"))
    return out


def load_spec(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def max_float64_safe_check(spec: Dict[str, Any], images_uint8: np.ndarray) -> int:
    """Return max absolute value of (acc * M_int + half) across layers to verify < 2^53."""
    if not spec.get("quantized", True):
        return 0
    x = np.rint(np.asarray(images_uint8)).astype(np.int64)
    if x.ndim == 3:
        x = x[:, None, :, :]
    if spec.get("input_pool", 1) == 2:
        x = _sumpool2_numpy(x)
    cur = x
    max_val = 0
    for layer in spec["layers"]:
        w = np.asarray(layer["weight"], dtype=np.int64)
        b = np.asarray(layer["bias"], dtype=np.int64)
        if layer["type"] == "conv2d":
            acc = _conv2d_numpy_int64(cur, w, b, int(layer["stride"]), int(layer["padding"]))
            half = 1 << (int(layer["shift"]) - 1)
            m_int = int(layer["M_int"])
            pos_max = int(np.max(np.maximum(acc, 0)))
            max_val = max(max_val, pos_max * m_int + half)
            act = _requant_relu_int64(acc, m_int, int(layer["shift"]), int(layer["out_qmax"]))
            if layer.get("pool") == "max2":
                act = _maxpool2_numpy(act)
            elif layer.get("pool") == "sum2":
                act = _sumpool2_numpy(act)
            cur = act
        else:
            flat = cur.reshape(cur.shape[0], -1)
            acc = flat @ w.T + b[None, :]
            if layer.get("relu", False):
                half = 1 << (int(layer["shift"]) - 1)
                m_int = int(layer["M_int"])
                pos_max = int(np.max(np.maximum(acc, 0)))
                max_val = max(max_val, pos_max * m_int + half)
                cur = _requant_relu_int64(acc, m_int, int(layer["shift"]), int(layer["out_qmax"]))
            else:
                max_val = max(max_val, int(np.max(np.abs(acc))))
    return max_val


class QuantizedPredictor:
    """Adapter exposing predict(images) for evaluation scripts."""

    def __init__(self, spec_path: str | Path = "checkpoints/student_best.json") -> None:
        self.spec = load_spec(spec_path)

    def predict_scores(self, images: np.ndarray) -> np.ndarray:
        _, scores = run_spec_inference(self.spec, images)
        return scores

    def predict(self, images: np.ndarray) -> np.ndarray:
        preds, _ = run_spec_inference(self.spec, images)
        return preds


def predict(images: np.ndarray, spec_path: str | Path = "checkpoints/student_best.json") -> np.ndarray:
    """Module-level predict(images) adapter running exact spreadsheet integer arithmetic."""
    return QuantizedPredictor(spec_path).predict(images)
