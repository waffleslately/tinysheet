"""Configurable 3-stage compression pipeline: Distillation -> Structured Pruning -> QAT."""

from __future__ import annotations

import argparse
import copy
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.data import get_train_val_datasets, get_val_uint8
from src.models.baseline import count_parameters, evaluate_model, load_baseline, predict_baseline_uint8
from src.models.students import build_student
from src.quantize import (
    QATWrapper,
    count_spec_params,
    export_float_spec,
    export_quantized_spec,
    max_float64_safe_check,
    run_spec_inference,
    save_spec,
)
from src.utils import load_config, set_seed
from src.xlsx_size import measure_minimal_xlsx_bytes


@torch.no_grad()
def precompute_teacher_logits(
    teacher: nn.Module,
    dataset: torch.utils.data.Dataset,
    batch_size: int = 256,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (images, targets, teacher_logits) tensors for fast deterministic distillation."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    xs, ys, ls = [], [], []
    teacher.eval()
    for x, y in loader:
        xs.append(x)
        ys.append(y)
        ls.append(teacher(x.to(device)).cpu())
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0), torch.cat(ls, dim=0)


def _distill_loss(
    student_logits: torch.Tensor,
    targets: torch.Tensor,
    teacher_logits: Optional[torch.Tensor],
    distill_enabled: bool,
    temperature: float,
    alpha: float,
) -> torch.Tensor:
    ce = F.cross_entropy(student_logits, targets)
    if not distill_enabled or teacher_logits is None:
        return ce
    t = float(temperature)
    log_p = F.log_softmax(student_logits / t, dim=1)
    q = F.softmax(teacher_logits / t, dim=1)
    kd = F.kl_div(log_p, q, reduction="batchmean") * (t * t)
    return float(alpha) * kd + (1.0 - float(alpha)) * ce


def _train_epochs(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
    distill_enabled: bool,
    temperature: float,
    alpha: float,
    seed: int,
    label: str = "stage",
) -> Tuple[nn.Module, float]:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    best_acc = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for ep in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            if len(batch) == 3:
                x, y, t_logits = batch
            else:
                x, y = batch
                t_logits = None
            optimizer.zero_grad()
            logits = model(x)
            loss = _distill_loss(logits, y, t_logits, distill_enabled, temperature, alpha)
            loss.backward()
            optimizer.step()
        scheduler.step()
        val_acc, _ = evaluate_model(model, val_loader, device="cpu")
        if val_acc >= best_acc:
            best_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    print(f"    [{label}] best_val_acc={best_acc:.2f}% ({epochs} epochs)")
    return model, best_acc


def init_wandb_run(
    wandb_cfg: Dict[str, Any],
    run_name: str,
    config_dict: Dict[str, Any],
    group: str | None = None,
) -> Any:
    if not wandb_cfg.get("enabled", False):
        return None
    import wandb

    # Pure-Python legacy service avoids Windows Application Control blocks on wandb-core.exe.
    if os.name == "nt":
        try:
            wandb.require("legacy-service")
        except Exception:
            pass

    mode = wandb_cfg.get("mode", "offline")
    if mode == "online" and not os.environ.get("WANDB_API_KEY"):
        mode = "offline"
    return wandb.init(
        project=wandb_cfg.get("project", "tinysheet"),
        entity=wandb_cfg.get("entity") or None,
        name=run_name,
        group=group,
        config=config_dict,
        mode=mode,
        reinit=True,
        settings=wandb.Settings(_disable_stats=True),
    )


def run_compression(
    cfg: Dict[str, Any],
    teacher_cache: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    val_bundle: Optional[Tuple[DataLoader, np.ndarray, np.ndarray, np.ndarray, float]] = None,
    run_name: Optional[str] = None,
    wandb_group: Optional[str] = None,
    save_path: Optional[str | Path] = None,
    log_wandb: bool = True,
) -> Dict[str, Any]:
    """Run one compression experiment strictly on train/val splits."""
    seed = int(cfg["project"]["seed"])
    set_seed(seed, deterministic=bool(cfg["project"].get("deterministic", True)))
    data_cfg = cfg["data"]
    comp_cfg = cfg["compression"]
    student_cfg = comp_cfg["student"]
    dist_cfg = comp_cfg["distillation"]
    prune_cfg = comp_cfg["pruning"]
    quant_cfg = comp_cfg["quantization"]

    t0 = time.perf_counter()

    # Load validation data + baseline predictions (cached across sweep runs).
    if val_bundle is None or teacher_cache is None:
        baseline_model, base_payload = load_baseline(cfg["baseline"]["checkpoint"], device="cpu")
        train_ds, val_ds, _, _ = get_train_val_datasets(
            root=data_cfg["root"],
            val_size=int(data_cfg["val_size"]),
            seed=seed,
            download=False,
        )
        if teacher_cache is None:
            teacher_cache = precompute_teacher_logits(baseline_model, train_ds, batch_size=256)
        if val_bundle is None:
            val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)
            val_u8, val_y = get_val_uint8(
                root=data_cfg["root"],
                val_size=int(data_cfg["val_size"]),
                seed=seed,
                download=False,
            )
            base_preds, _ = predict_baseline_uint8(baseline_model, val_u8)
            base_val_acc = float(100.0 * np.mean(base_preds == val_y))
            val_bundle = (val_loader, val_u8, val_y, base_preds, base_val_acc)

    val_loader, val_u8, val_y, base_preds, base_val_acc = val_bundle
    tx, ty, tl = teacher_cache

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(tx, ty, tl),
        batch_size=int(data_cfg.get("batch_size", 128)),
        shuffle=True,
        num_workers=0,
        generator=gen,
    )
    calib_loader = DataLoader(TensorDataset(tx[:4096], ty[:4096]), batch_size=256, shuffle=False)

    # Reset seed immediately before student initialization so standalone runs match
    # cached-teacher sweep runs identically (load_baseline advances RNG via build_baseline).
    set_seed(seed, deterministic=bool(cfg["project"].get("deterministic", True)))

    # Build student
    student = build_student(student_cfg)
    raw_params = count_parameters(student)
    arch = student_cfg["arch"]
    dist_on = bool(dist_cfg.get("enabled", True))
    prune_on = bool(prune_cfg.get("enabled", True)) and float(prune_cfg.get("ratio", 0.0)) > 0.0
    quant_on = bool(quant_cfg.get("enabled", True))

    if run_name is None:
        bw = int(quant_cfg.get("bit_width", 8)) if quant_on else 32
        run_name = f"{arch}_d{int(dist_on)}_p{int(prune_on)}_b{bw}"

    print(
        f"[compress] {run_name} | raw_params={raw_params:,} | "
        f"distill={dist_on} | prune={prune_on} ({prune_cfg.get('ratio', 0.0)}) | quant={quant_on} (b={quant_cfg.get('bit_width', 8)})"
    )

    # Stage 1: Train student (with or without knowledge distillation).
    student, stage1_acc = _train_epochs(
        model=student,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=int(dist_cfg.get("epochs", 15)),
        lr=float(dist_cfg.get("lr", 0.001)),
        distill_enabled=dist_on,
        temperature=float(dist_cfg.get("temperature", 3.0)),
        alpha=float(dist_cfg.get("alpha", 0.7)),
        seed=seed,
        label="stage1_train",
    )

    # Stage 2: Structured pruning (physically removes filters/neurons) + fine-tune.
    if prune_on:
        ratio = float(prune_cfg.get("ratio", 0.25))
        student = student.prune_structured(ratio)
        pruned_params = count_parameters(student)
        print(f"    [stage2_prune] physically shrunk params: {raw_params:,} -> {pruned_params:,}")
        student, stage2_acc = _train_epochs(
            model=student,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=int(prune_cfg.get("finetune_epochs", 8)),
            lr=float(prune_cfg.get("lr", 0.0005)),
            distill_enabled=dist_on,
            temperature=float(dist_cfg.get("temperature", 3.0)),
            alpha=float(dist_cfg.get("alpha", 0.7)),
            seed=seed,
            label="stage2_finetune",
        )
    else:
        student = student.fold_bn()
        pruned_params = count_parameters(student)
        stage2_acc = stage1_acc

    # Stage 3: QAT + integer export (or float export when quantization disabled).
    bit_width = int(quant_cfg.get("bit_width", 8)) if quant_on else 32
    if quant_on:
        qat = QATWrapper(student, bit_width=bit_width)
        qat.calibrate(calib_loader, num_batches=16)
        qat, stage3_acc = _train_epochs(
            model=qat,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=int(quant_cfg.get("qat_epochs", 8)),
            lr=float(quant_cfg.get("lr", 0.0003)),
            distill_enabled=dist_on,
            temperature=float(dist_cfg.get("temperature", 3.0)),
            alpha=float(dist_cfg.get("alpha", 0.7)),
            seed=seed,
            label=f"stage3_qat_int{bit_width}",
        )
        # Re-calibrate post-QAT for tight fixed-point scales.
        qat.calibrate(calib_loader, num_batches=16)
        spec = export_quantized_spec(
            qat.model,
            bit_width=bit_width,
            act_max=qat.act_max,
            shift=20,
            metadata={"run_name": run_name, "config": copy.deepcopy(comp_cfg)},
        )
    else:
        stage3_acc = stage2_acc
        spec = export_float_spec(
            student,
            metadata={"run_name": run_name, "config": copy.deepcopy(comp_cfg)},
        )

    # Evaluate exact exported spec (pure integer arithmetic for quantized models).
    val_preds, _ = run_spec_inference(spec, val_u8)
    val_acc = float(100.0 * np.mean(val_preds == val_y))
    val_drop = float(base_val_acc - val_acc)
    agreement = float(100.0 * np.mean(val_preds == base_preds))
    max_f64_int = max_float64_safe_check(spec, val_u8[:256])
    size_info = measure_minimal_xlsx_bytes(spec)
    final_params = count_spec_params(spec)
    elapsed = time.perf_counter() - t0

    spec["metadata"].update({
        "baseline_val_acc": round(base_val_acc, 4),
        "val_acc": round(val_acc, 4),
        "val_drop_pp": round(val_drop, 4),
        "val_agreement_pct": round(agreement, 4),
        "num_params": final_params,
        "raw_params": raw_params,
        "xlsx_bytes_est": size_info["xlsx_bytes_est"],
        "formula_cells": size_info["formula_cells"],
        "weight_cells": size_info["weight_cells"],
        "max_f64_int": int(max_f64_int),
        "float64_exact_safe": bool(max_f64_int < (1 << 53)),
    })

    result = {
        "run_name": run_name,
        "arch": arch,
        "pool_mode": student_cfg.get("pool_mode", "n/a"),
        "input_pool": int(student_cfg.get("input_pool", 1)),
        "distill": dist_on,
        "prune": prune_on,
        "prune_ratio": float(prune_cfg.get("ratio", 0.0)) if prune_on else 0.0,
        "quantized": quant_on,
        "bit_width": bit_width,
        "raw_params": raw_params,
        "final_params": final_params,
        "stage1_acc": round(stage1_acc, 4),
        "stage2_acc": round(stage2_acc, 4),
        "stage3_qat_acc": round(stage3_acc, 4),
        "baseline_val_acc": round(base_val_acc, 4),
        "val_acc": round(val_acc, 4),
        "val_drop_pp": round(val_drop, 4),
        "val_agreement_pct": round(agreement, 4),
        "xlsx_bytes_est": size_info["xlsx_bytes_est"],
        "weight_cells": size_info["weight_cells"],
        "formula_cells": size_info["formula_cells"],
        "max_f64_int": int(max_f64_int),
        "float64_exact_safe": bool(max_f64_int < (1 << 53)),
        "elapsed_sec": round(elapsed, 2),
        "student_cfg": copy.deepcopy(student_cfg),
    }

    if save_path is not None:
        save_spec(spec, save_path)

    print(
        f"    -> RESULT {run_name}: val_acc={val_acc:.2f}% (drop={val_drop:+.2f} pp), "
        f"agree={agreement:.2f}%, params={final_params:,}, "
        f"xlsx_est={size_info['xlsx_bytes_est']:,} B, f_cells={size_info['formula_cells']:,}, "
        f"max_f64={max_f64_int:.2e} ({elapsed:.1f}s)"
    )

    if log_wandb and cfg.get("wandb", {}).get("enabled", False):
        wb_run = init_wandb_run(
            cfg["wandb"],
            run_name=run_name,
            config_dict={"compression": comp_cfg, "seed": seed},
            group=wandb_group,
        )
        if wb_run is not None:
            wb_run.log({
                "val_acc": val_acc,
                "baseline_val_acc": base_val_acc,
                "val_drop_pp": val_drop,
                "val_agreement_pct": agreement,
                "raw_params": raw_params,
                "final_params": final_params,
                "xlsx_bytes_est": size_info["xlsx_bytes_est"],
                "weight_cells": size_info["weight_cells"],
                "formula_cells": size_info["formula_cells"],
                "bit_width": bit_width,
                "elapsed_sec": elapsed,
            })
            wb_run.finish()

    result["_spec"] = spec
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compress baseline into TinySheet student spec.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", default="checkpoints/student_best.json")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_compression(cfg, save_path=args.output, log_wandb=True)


if __name__ == "__main__":
    main()
