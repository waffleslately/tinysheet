"""One-command reproducible TinySheet pipeline.

Usage:
  python run.py --config config.yaml
Steps:
  1. Ensure Fashion-MNIST data is present (deterministic 55k train / 5k val split).
  2. Train baseline CNN (or load committed checkpoint if it exists).
  3. Compress baseline into formula-friendly student (KD + structured pruning + QAT).
  4. Build deterministic, macro-free .xlsx workbook (fixed ZIP headers/timestamps).
  5. Benchmark size, accuracy, and latency inside LibreOffice Calc via UNO.
  6. Log final config, size, accuracy, and latency to Weights & Biases (W&B).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmark import run_benchmark
from src.build_xlsx import build_workbook
from src.compress import run_compression
from src.quantize import load_spec
from src.train_baseline import train_baseline
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full TinySheet pipeline end-to-end.")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML configuration.")
    parser.add_argument("--force-baseline", action="store_true", help="Retrain baseline even if checkpoint exists.")
    parser.add_argument("--skip-benchmark", action="store_true", help="Skip LibreOffice UNO benchmark step.")
    parser.add_argument("--benchmark-samples", type=int, default=None, help="Override benchmark sample count.")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B logging for this invocation.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.no_wandb:
        cfg.setdefault("wandb", {})["enabled"] = False

    print("[run] Step 1-2/5: Data & baseline checkpoint")
    train_baseline(cfg, force=args.force_baseline)

    print("\n[run] Step 3/5: Compression (distillation -> structured pruning -> QAT)")
    spec_path = Path(cfg["workbook"].get("spec_path", "checkpoints/student_best.json"))
    st_cfg = cfg["compression"]["student"]
    d_on = int(bool(cfg["compression"]["distillation"].get("enabled", True)))
    p_cfg = cfg["compression"]["pruning"]
    p_pct = int(round(float(p_cfg.get("ratio", 0.0)) * 100)) if p_cfg.get("enabled", True) else 0
    q_cfg = cfg["compression"]["quantization"]
    bw = int(q_cfg.get("bit_width", 8)) if q_cfg.get("enabled", True) else 32
    if st_cfg["arch"] == "tiny_cnn":
        ch = "_".join(str(x) for x in st_cfg.get("channels", []))
        pm = {"stride": "s", "maxpool": "m", "stride_pool": "sp", "compact3": "c3"}.get(
            st_cfg.get("pool_mode", "stride"), st_cfg.get("pool_mode", "s")
        )
        run_name = f"cnn_{pm}_c{ch}_h{int(st_cfg.get('hidden_dim', 0))}_d{d_on}_p{p_pct}_b{bw}"
    else:
        run_name = f"mlp_p{int(st_cfg.get('input_pool', 1))}_h{int(st_cfg.get('hidden_dim', 0))}_d{d_on}_p{p_pct}_b{bw}"
    run_compression(
        cfg,
        run_name=run_name,
        wandb_group="pipeline",
        save_path=spec_path,
        log_wandb=bool(cfg.get("wandb", {}).get("enabled", False)),
    )

    print("\n[run] Step 4/5: Build deterministic .xlsx workbook")
    wb_cfg = cfg["workbook"]
    spec = load_spec(spec_path)
    build_info = build_workbook(
        spec=spec,
        output_path=wb_cfg["output_path"],
        fixed_timestamp=wb_cfg.get("fixed_timestamp", "2026-01-01T00:00:00"),
        data_root=cfg["data"]["root"],
        val_size=int(cfg["data"]["val_size"]),
        seed=int(cfg["project"]["seed"]),
        num_examples=int(wb_cfg.get("num_examples", 3)),
    )
    print(
        f"[run] Built {build_info['output_path']} | bytes={build_info['xlsx_bytes']:,} | "
        f"sha256={build_info['sha256']}"
    )

    if not args.skip_benchmark:
        print("\n[run] Step 5/5: Benchmark inside LibreOffice Calc (UNO) & log to W&B")
        run_benchmark(
            config_path=args.config,
            xlsx_path=wb_cfg["output_path"],
            spec_path=str(spec_path),
            samples=args.benchmark_samples,
            log_wandb=bool(cfg.get("wandb", {}).get("enabled", False)),
        )
    else:
        print("\n[run] Step 5/5: Benchmark skipped (--skip-benchmark).")


if __name__ == "__main__":
    main()
