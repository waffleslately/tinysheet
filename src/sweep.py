"""Phase 2 validation sweep: compare tiny CNN vs MLP, compression ablations, int8 vs int4."""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader

from src.compress import precompute_teacher_logits, run_compression
from src.data import get_train_val_datasets, get_val_uint8
from src.models.baseline import load_baseline, predict_baseline_uint8
from src.quantize import save_spec
from src.utils import load_config


def build_sweep_configs(base_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Small, targeted grid covering student archs, pruning, distillation, and bit width."""
    runs = [
        # --- Tiny CNN (stride-2 convs, no pool cells) ---
        {
            "name": "cnn_s_c6_10_h0_d1_p0_b8",
            "student": {"arch": "tiny_cnn", "channels": [6, 10], "hidden_dim": 0, "pool_mode": "stride"},
            "distill": {"enabled": True, "epochs": 12, "temperature": 3.0, "alpha": 0.7, "lr": 0.002},
            "prune": {"enabled": False, "ratio": 0.0},
            "quant": {"enabled": True, "bit_width": 8, "qat_epochs": 6, "lr": 0.0005},
        },
        {
            "name": "cnn_s_c8_12_h0_d1_p0_b8",
            "student": {"arch": "tiny_cnn", "channels": [8, 12], "hidden_dim": 0, "pool_mode": "stride"},
            "distill": {"enabled": True, "epochs": 12, "temperature": 3.0, "alpha": 0.7, "lr": 0.002},
            "prune": {"enabled": False, "ratio": 0.0},
            "quant": {"enabled": True, "bit_width": 8, "qat_epochs": 6, "lr": 0.0005},
        },
        {
            "name": "cnn_s_c8_12_h0_d0_p0_b8",  # ablation: no distillation
            "student": {"arch": "tiny_cnn", "channels": [8, 12], "hidden_dim": 0, "pool_mode": "stride"},
            "distill": {"enabled": False, "epochs": 12, "temperature": 3.0, "alpha": 0.7, "lr": 0.002},
            "prune": {"enabled": False, "ratio": 0.0},
            "quant": {"enabled": True, "bit_width": 8, "qat_epochs": 6, "lr": 0.0005},
        },
        {
            "name": "cnn_s_c10_14_h0_d1_p25_b8",  # structured pruning 25%
            "student": {"arch": "tiny_cnn", "channels": [10, 14], "hidden_dim": 0, "pool_mode": "stride"},
            "distill": {"enabled": True, "epochs": 12, "temperature": 3.0, "alpha": 0.7, "lr": 0.002},
            "prune": {"enabled": True, "ratio": 0.25, "finetune_epochs": 6, "lr": 0.001},
            "quant": {"enabled": True, "bit_width": 8, "qat_epochs": 6, "lr": 0.0005},
        },
        {
            "name": "cnn_s_c12_16_h0_d1_p25_b8",
            "student": {"arch": "tiny_cnn", "channels": [12, 16], "hidden_dim": 0, "pool_mode": "stride"},
            "distill": {"enabled": True, "epochs": 14, "temperature": 3.0, "alpha": 0.7, "lr": 0.002},
            "prune": {"enabled": True, "ratio": 0.25, "finetune_epochs": 6, "lr": 0.001},
            "quant": {"enabled": True, "bit_width": 8, "qat_epochs": 6, "lr": 0.0005},
        },
        {
            "name": "cnn_s_c12_16_h0_d1_p25_b4",  # int4 ablation
            "student": {"arch": "tiny_cnn", "channels": [12, 16], "hidden_dim": 0, "pool_mode": "stride"},
            "distill": {"enabled": True, "epochs": 14, "temperature": 3.0, "alpha": 0.7, "lr": 0.002},
            "prune": {"enabled": True, "ratio": 0.25, "finetune_epochs": 6, "lr": 0.001},
            "quant": {"enabled": True, "bit_width": 4, "qat_epochs": 8, "lr": 0.0005},
        },
        {
            "name": "cnn_c3_c10_16_h24_d1_p25_b8",  # compact3 (7x7 -> sum2 -> 3x3)
            "student": {"arch": "tiny_cnn", "channels": [10, 16], "hidden_dim": 24, "pool_mode": "compact3"},
            "distill": {"enabled": True, "epochs": 14, "temperature": 3.0, "alpha": 0.7, "lr": 0.002},
            "prune": {"enabled": True, "ratio": 0.25, "finetune_epochs": 6, "lr": 0.001},
            "quant": {"enabled": True, "bit_width": 8, "qat_epochs": 6, "lr": 0.0005},
        },
        {
            "name": "cnn_s_c16_24_h0_d1_p25_b8",
            "student": {"arch": "tiny_cnn", "channels": [16, 24], "hidden_dim": 0, "pool_mode": "stride"},
            "distill": {"enabled": True, "epochs": 15, "temperature": 3.0, "alpha": 0.7, "lr": 0.002},
            "prune": {"enabled": True, "ratio": 0.25, "finetune_epochs": 6, "lr": 0.001},
            "quant": {"enabled": True, "bit_width": 8, "qat_epochs": 6, "lr": 0.0005},
        },
        # --- Tiny MLP comparisons ---
        {
            "name": "mlp_p2_h48_d1_p25_b8",  # 14x14 input (196)
            "student": {"arch": "mlp", "hidden_dim": 48, "input_pool": 2},
            "distill": {"enabled": True, "epochs": 12, "temperature": 3.0, "alpha": 0.7, "lr": 0.002},
            "prune": {"enabled": True, "ratio": 0.25, "finetune_epochs": 6, "lr": 0.001},
            "quant": {"enabled": True, "bit_width": 8, "qat_epochs": 6, "lr": 0.0005},
        },
        {
            "name": "mlp_p1_h64_d1_p25_b8",  # 28x28 input (784)
            "student": {"arch": "mlp", "hidden_dim": 64, "input_pool": 1},
            "distill": {"enabled": True, "epochs": 12, "temperature": 3.0, "alpha": 0.7, "lr": 0.002},
            "prune": {"enabled": True, "ratio": 0.25, "finetune_epochs": 6, "lr": 0.001},
            "quant": {"enabled": True, "bit_width": 8, "qat_epochs": 6, "lr": 0.0005},
        },
    ]

    cfgs = []
    for r in runs:
        c = copy.deepcopy(base_cfg)
        c["compression"]["student"] = r["student"]
        c["compression"]["distillation"].update(r["distill"])
        c["compression"]["pruning"].update(r["prune"])
        c["compression"]["quantization"].update(r["quant"])
        c["_run_name"] = r["name"]
        cfgs.append(c)
    return cfgs


def plot_accuracy_vs_bytes(
    results: List[Dict[str, Any]],
    baseline_val_acc: float,
    selected_name: str | None,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)

    for arch, marker, color in [("tiny_cnn", "o", "#1f77b4"), ("mlp", "s", "#ff7f0e")]:
        pts = [r for r in results if r["arch"] == arch]
        if not pts:
            continue
        xs = [r["xlsx_bytes_est"] / 1024.0 for r in pts]
        ys = [r["val_acc"] for r in pts]
        ax.scatter(xs, ys, s=70, marker=marker, color=color, label=arch, zorder=3)
        for r, x, y in zip(pts, xs, ys):
            short = r["run_name"].replace("_d1", "").replace("_d0", "(noKD)")
            ax.annotate(short, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=6.5)

    if selected_name:
        sel = next((r for r in results if r["run_name"] == selected_name), None)
        if sel:
            ax.scatter(
                [sel["xlsx_bytes_est"] / 1024.0],
                [sel["val_acc"]],
                s=180,
                facecolors="none",
                edgecolors="#2ca02c",
                linewidths=2.2,
                zorder=4,
                label=f"selected: {selected_name}",
            )

    ax.axhline(baseline_val_acc, color="#333333", linestyle="-", linewidth=1.2, label=f"baseline ({baseline_val_acc:.2f}%)")
    ax.axhline(baseline_val_acc - 2.5, color="#2ca02c", linestyle="--", linewidth=1.1, label=f"margin target ({baseline_val_acc-2.5:.2f}%)")
    ax.axhline(baseline_val_acc - 3.0, color="#d62728", linestyle=":", linewidth=1.2, label=f"hard limit ({baseline_val_acc-3.0:.2f}%)")

    ax.set_xlabel("Estimated zipped .xlsx size (KiB)")
    ax.set_ylabel("Validation accuracy (%) [5,000 held-out]")
    ax.set_title("TinySheet Phase 2 Sweep: Accuracy vs. Spreadsheet Size")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_sweep(config_path: str = "config.yaml") -> None:
    base_cfg = load_config(config_path)
    seed = int(base_cfg["project"]["seed"])
    data_cfg = base_cfg["data"]

    baseline_model, _ = load_baseline(base_cfg["baseline"]["checkpoint"], device="cpu")
    train_ds, val_ds, _, _ = get_train_val_datasets(
        root=data_cfg["root"],
        val_size=int(data_cfg["val_size"]),
        seed=seed,
        download=False,
    )
    print("[sweep] Precomputing teacher logits on 55k train set (once)...")
    teacher_cache = precompute_teacher_logits(baseline_model, train_ds, batch_size=256)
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
    print(f"[sweep] Baseline val_acc={base_val_acc:.2f}% | margin target>={base_val_acc - 2.5:.2f}% | hard limit>={base_val_acc - 3.0:.2f}%")

    sweep_cfgs = build_sweep_configs(base_cfg)
    results: List[Dict[str, Any]] = []
    specs_by_name: Dict[str, Dict[str, Any]] = {}

    for i, c in enumerate(sweep_cfgs, start=1):
        name = c.pop("_run_name")
        print(f"\n=== Sweep {i}/{len(sweep_cfgs)}: {name} ===")
        res = run_compression(
            c,
            teacher_cache=teacher_cache,
            val_bundle=val_bundle,
            run_name=name,
            wandb_group="phase2_sweep",
            save_path=None,
            log_wandb=True,
        )
        spec = res.pop("_spec")
        results.append(res)
        specs_by_name[name] = spec

    # Pick smallest model with at least 0.5 pp margin (val_drop <= 2.5 pp) and float64-safe arithmetic.
    eligible = [r for r in results if r["val_drop_pp"] <= 2.5 and r["float64_exact_safe"]]
    if eligible:
        selected = min(eligible, key=lambda r: (r["xlsx_bytes_est"], -r["val_acc"]))
        sel_reason = "smallest with >= 0.5 pp margin (val_drop <= 2.5 pp)"
    else:
        hard_ok = [r for r in results if r["val_drop_pp"] <= 3.0 and r["float64_exact_safe"]]
        if hard_ok:
            selected = min(hard_ok, key=lambda r: (r["xlsx_bytes_est"], -r["val_acc"]))
            sel_reason = "no model met 0.5 pp margin; smallest within 3.0 pp hard limit"
        else:
            selected = max(results, key=lambda r: r["val_acc"])
            sel_reason = "WARNING: no model met 3.0 pp limit; picked highest val_acc"

    sel_name = selected["run_name"]
    save_spec(specs_by_name[sel_name], "checkpoints/student_best.json")

    art_dir = Path("artifacts")
    art_dir.mkdir(parents=True, exist_ok=True)
    with open(art_dir / "sweep_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "baseline_val_acc": round(base_val_acc, 4),
                "margin_target_val_acc": round(base_val_acc - 2.5, 4),
                "hard_limit_val_acc": round(base_val_acc - 3.0, 4),
                "selected_run": sel_name,
                "selection_reason": sel_reason,
                "runs": results,
            },
            f,
            indent=2,
        )

    cols = [
        "run_name", "arch", "pool_mode", "input_pool", "distill", "prune", "prune_ratio",
        "bit_width", "raw_params", "final_params", "val_acc", "val_drop_pp",
        "val_agreement_pct", "xlsx_bytes_est", "weight_cells", "formula_cells",
        "float64_exact_safe", "elapsed_sec",
    ]
    with open(art_dir / "sweep_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in cols})

    plot_path = art_dir / "accuracy_vs_bytes.png"
    plot_accuracy_vs_bytes(results, base_val_acc, sel_name, plot_path)

    print("\n================ SWEEP SUMMARY ================")
    print(f"Baseline val_acc: {base_val_acc:.2f}% | Margin target: >= {base_val_acc-2.5:.2f}% | Hard limit: >= {base_val_acc-3.0:.2f}%")
    print(f"{'Run':<28} {'Params':>7} {'ValAcc':>7} {'Drop':>7} {'Agree':>7} {'xlsx(B)':>9} {'FCells':>7} {'Safe':>5}")
    for r in sorted(results, key=lambda x: x["xlsx_bytes_est"]):
        mark = " *" if r["run_name"] == sel_name else ""
        print(
            f"{r['run_name']:<28} {r['final_params']:>7,} {r['val_acc']:>6.2f}% "
            f"{r['val_drop_pp']:>+6.2f} {r['val_agreement_pct']:>6.2f}% "
            f"{r['xlsx_bytes_est']:>9,} {r['formula_cells']:>7,} {str(r['float64_exact_safe']):>5}{mark}"
        )
    print(f"\nSelected: {sel_name} ({sel_reason})")
    print(f"Saved spec -> checkpoints/student_best.json")
    print(f"Saved plot -> {plot_path}")


if __name__ == "__main__":
    run_sweep()
