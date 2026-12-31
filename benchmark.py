"""Benchmark TinySheet size, accuracy, and latency inside LibreOffice Calc via UNO."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from src.compress import init_wandb_run
from src.data import get_test_uint8
from src.lo_eval import eval_workbook_uno, find_libreoffice, get_libreoffice_info
from src.models.baseline import load_baseline, predict_baseline_uint8
from src.quantize import load_spec, run_spec_inference
from src.utils import get_machine_info, load_config


def run_benchmark(
    config_path: str = "config.yaml",
    xlsx_path: str | None = None,
    spec_path: str | None = None,
    samples: int | None = None,
    log_wandb: bool = True,
) -> Dict[str, Any]:
    cfg = load_config(config_path)
    wb_cfg = cfg["workbook"]
    bm_cfg = cfg["benchmark"]

    xlsx = Path(xlsx_path or wb_cfg["output_path"])
    if not xlsx.exists():
        raise FileNotFoundError(f"Workbook not found: {xlsx}. Run src.build_xlsx or run.py first.")
    spec_p = Path(spec_path or wb_cfg.get("spec_path", "checkpoints/student_best.json"))
    spec = load_spec(spec_p)

    n_samples = int(samples if samples is not None else bm_cfg.get("samples", 10000))
    lo_hint = bm_cfg.get("libreoffice_path", "auto")

    lo = find_libreoffice(lo_hint)
    if lo is None:
        raise RuntimeError("LibreOffice not found. Install LibreOffice to run the benchmark.")
    soffice_exe, _ = lo
    lo_info = get_libreoffice_info(soffice_exe)

    # Size measurement: shipped artifact vs host runtime (reported separately).
    xlsx_bytes = xlsx.stat().st_size
    xlsx_sha256 = hashlib.sha256(xlsx.read_bytes()).hexdigest()

    # Load public test set (reserved strictly for final benchmark/report).
    test_u8, test_y = get_test_uint8(root=cfg["data"]["root"], download=False)
    n_eval = min(n_samples, len(test_y))
    imgs = test_u8[:n_eval]
    labels = test_y[:n_eval]

    # Baseline accuracy on the same public test subset.
    baseline_model, base_payload = load_baseline(cfg["baseline"]["checkpoint"], device="cpu")
    base_preds, _ = predict_baseline_uint8(baseline_model, imgs)
    base_test_acc = float(100.0 * np.mean(base_preds == labels))

    # Python integer-arithmetic reference check.
    py_preds, py_scores = run_spec_inference(spec, imgs)
    py_test_acc = float(100.0 * np.mean(py_preds == labels))

    # Real LibreOffice Calc UNO evaluation.
    print(f"[benchmark] Evaluating {n_eval:,} public test images inside LibreOffice Calc (UNO)...")
    print(f"[benchmark] Workbook: {xlsx} ({xlsx_bytes:,} bytes, sha256={xlsx_sha256[:16]}...)")
    print(f"[benchmark] Host runtime (separate): {lo_info['version']} ({lo_info['runtime_bytes']:,} bytes)")
    t0 = time.perf_counter()
    lo_res = eval_workbook_uno(
        xlsx,
        imgs,
        libreoffice_hint=lo_hint,
        check_errors=True,
        port=2025,
        timeout=1800,
    )
    wall_sec = time.perf_counter() - t0

    lo_preds = lo_res["preds"]
    lo_scores = lo_res["scores"]
    lo_test_acc = float(100.0 * np.mean(lo_preds == labels))
    drop_pp = float(base_test_acc - lo_test_acc)
    agree_vs_base = float(100.0 * np.mean(lo_preds == base_preds))
    match_vs_py = int(np.sum(lo_preds == py_preds))
    denom = np.maximum(np.abs(py_scores), 1e-12)
    max_rel_err = float(np.max(np.abs(lo_scores - py_scores) / denom))
    max_abs_err = float(np.max(np.abs(lo_scores - py_scores)))
    n_errors = len(lo_res["formula_errors"])

    results: Dict[str, Any] = {
        "xlsx_path": str(xlsx),
        "xlsx_bytes": int(xlsx_bytes),
        "xlsx_sha256": xlsx_sha256,
        "shipped_bytes_note": "Single .xlsx file only; LibreOffice/Excel host application reported separately.",
        "host_runtime": lo_info,
        "machine": get_machine_info(),
        "model": {
            "run_name": spec.get("metadata", {}).get("run_name", "custom"),
            "arch": spec.get("arch"),
            "channels": spec.get("channels"),
            "hidden_dim": spec.get("hidden_dim"),
            "pool_mode": spec.get("pool_mode"),
            "bit_width": spec.get("bit_width"),
            "num_params": spec.get("metadata", {}).get("num_params"),
            "formula_cells": spec.get("metadata", {}).get("formula_cells"),
            "baseline_num_params": base_payload.get("num_params"),
            "baseline_checkpoint_bytes": Path(cfg["baseline"]["checkpoint"]).stat().st_size,
        },
        "eval": {
            "dataset": "Fashion-MNIST public test",
            "n_samples": int(n_eval),
            "baseline_test_acc_pct": round(base_test_acc, 4),
            "libreoffice_test_acc_pct": round(lo_test_acc, 4),
            "python_int_test_acc_pct": round(py_test_acc, 4),
            "accuracy_drop_pp": round(drop_pp, 4),
            "top1_agreement_vs_baseline_pct": round(agree_vs_base, 4),
            "lo_vs_python_class_match": match_vs_py,
            "lo_vs_python_max_abs_err": max_abs_err,
            "lo_vs_python_max_rel_err": max_rel_err,
            "formula_error_count": n_errors,
            "formula_errors": lo_res["formula_errors"],
            "sheets": lo_res["sheet_names"],
        },
        "latency_ms": {
            "median": round(lo_res["median_ms"], 4),
            "p95": round(lo_res["p95_ms"], 4),
            "mean": round(lo_res["mean_ms"], 4),
            "wall_total_sec": round(wall_sec, 2),
        },
    }

    out_path = Path(bm_cfg.get("results_path", "artifacts/benchmark_results.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n================ LIBREOFFICE BENCHMARK ================")
    print(f"Workbook bytes (shipped):   {xlsx_bytes:,} B ({xlsx_bytes/1024:.2f} KiB)")
    print(f"Workbook SHA-256:           {xlsx_sha256}")
    print(f"Host runtime (separate):    {lo_info['version']} ({lo_info['runtime_bytes']/1e6:.1f} MB)")
    print(f"Public test samples:        {n_eval:,}")
    print(f"Baseline test accuracy:     {base_test_acc:.2f}%")
    print(f"LibreOffice test accuracy:  {lo_test_acc:.2f}% (drop = {drop_pp:+.2f} pp)")
    print(f"Top-1 agree vs baseline:    {agree_vs_base:.2f}%")
    print(f"LO vs Python class match:   {match_vs_py:,} / {n_eval:,}")
    print(f"LO vs Python max rel err:   {max_rel_err:.3e} (max abs {max_abs_err:.3e})")
    print(f"Formula errors (all cells): {n_errors}")
    print(f"Recalc latency median/p95:  {lo_res['median_ms']:.2f} ms / {lo_res['p95_ms']:.2f} ms (mean {lo_res['mean_ms']:.2f} ms)")
    print(f"Total wall time:            {wall_sec:.1f}s")
    print(f"Saved results -> {out_path}")

    if log_wandb and cfg.get("wandb", {}).get("enabled", False):
        wb_run = init_wandb_run(
            cfg["wandb"],
            run_name=f"final_benchmark_{n_eval}",
            config_dict=cfg,
            group="final_benchmark",
        )
        if wb_run is not None:
            wb_run.log({
                "final/xlsx_bytes": xlsx_bytes,
                "final/host_runtime_bytes": lo_info["runtime_bytes"],
                "final/n_samples": n_eval,
                "final/baseline_test_acc_pct": base_test_acc,
                "final/libreoffice_test_acc_pct": lo_test_acc,
                "final/accuracy_drop_pp": drop_pp,
                "final/top1_agreement_vs_baseline_pct": agree_vs_base,
                "final/lo_vs_python_class_match": match_vs_py,
                "final/lo_vs_python_max_rel_err": max_rel_err,
                "final/formula_error_count": n_errors,
                "final/latency_median_ms": lo_res["median_ms"],
                "final/latency_p95_ms": lo_res["p95_ms"],
                "final/latency_mean_ms": lo_res["mean_ms"],
                "final/num_params": results["model"]["num_params"],
            })
            wb_run.finish()

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark TinySheet inside LibreOffice Calc (UNO).")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--xlsx", default=None)
    parser.add_argument("--spec", default=None)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    run_benchmark(
        config_path=args.config,
        xlsx_path=args.xlsx,
        spec_path=args.spec,
        samples=args.samples,
        log_wandb=not args.no_wandb,
    )


if __name__ == "__main__":
    main()
