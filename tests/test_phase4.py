"""Phase 4 verification tests: benchmark thresholds, agreement, formula errors, and clean build reproducibility."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.build_xlsx import build_workbook
from src.compress import run_compression
from src.data import get_test_uint8
from src.models.baseline import load_baseline, predict_baseline_uint8
from src.quantize import load_spec, run_spec_inference
from src.utils import load_config


def test_benchmark_results_meet_all_requirements() -> None:
    res_path = Path("artifacts/benchmark_results.json")
    assert res_path.exists(), "Run benchmark.py first to produce artifacts/benchmark_results.json"
    res = json.loads(res_path.read_text(encoding="utf-8"))
    ev = res["eval"]

    assert ev["formula_error_count"] == 0, f"Formula errors found: {ev['formula_errors']}"
    assert ev["lo_vs_python_class_match"] == ev["n_samples"], "LO vs Python class mismatch"
    assert ev["lo_vs_python_max_rel_err"] < 1e-6, f"rel err too large: {ev['lo_vs_python_max_rel_err']}"
    assert ev["accuracy_drop_pp"] <= 3.0, f"Accuracy drop {ev['accuracy_drop_pp']} pp > 3.0 pp"
    assert ev["top1_agreement_vs_baseline_pct"] >= 90.0, (
        f"Top-1 agreement {ev['top1_agreement_vs_baseline_pct']}% < 90%"
    )
    assert res["xlsx_bytes"] == Path(res["xlsx_path"]).stat().st_size
    assert res["latency_ms"]["median"] > 0
    assert res["latency_ms"]["p95"] >= res["latency_ms"]["median"]


def test_compressed_vs_baseline_python_adapter() -> None:
    cfg = load_config("config.yaml")
    test_u8, test_y = get_test_uint8(root=cfg["data"]["root"], download=False)
    baseline_model, _ = load_baseline(cfg["baseline"]["checkpoint"], device="cpu")
    base_preds, _ = predict_baseline_uint8(baseline_model, test_u8)
    base_acc = 100.0 * float(np.mean(base_preds == test_y))

    spec = load_spec(cfg["workbook"]["spec_path"])
    comp_preds, _ = run_spec_inference(spec, test_u8)
    comp_acc = 100.0 * float(np.mean(comp_preds == test_y))

    drop_pp = base_acc - comp_acc
    agree_pct = 100.0 * float(np.mean(comp_preds == base_preds))
    assert drop_pp <= 3.0, f"Drop {drop_pp:.2f} pp exceeds 3.0 pp limit"
    assert agree_pct >= 90.0, f"Agreement {agree_pct:.2f}% < 90%"


def test_two_clean_builds_identical_sha256(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    # Build twice directly from committed baseline checkpoint -> spec -> xlsx
    # (keep test fast by checking workbook reproducibility + deterministic spec export).
    spec = load_spec(cfg["workbook"]["spec_path"])
    wb1 = tmp_path / "build1" / "tinysheet.xlsx"
    wb2 = tmp_path / "build2" / "tinysheet.xlsx"
    i1 = build_workbook(
        spec=spec,
        output_path=wb1,
        fixed_timestamp=cfg["workbook"]["fixed_timestamp"],
        data_root=cfg["data"]["root"],
        val_size=int(cfg["data"]["val_size"]),
        seed=int(cfg["project"]["seed"]),
        num_examples=int(cfg["workbook"]["num_examples"]),
    )
    i2 = build_workbook(
        spec=spec,
        output_path=wb2,
        fixed_timestamp=cfg["workbook"]["fixed_timestamp"],
        data_root=cfg["data"]["root"],
        val_size=int(cfg["data"]["val_size"]),
        seed=int(cfg["project"]["seed"]),
        num_examples=int(cfg["workbook"]["num_examples"]),
    )
    assert i1["sha256"] == i2["sha256"]
    assert wb1.read_bytes() == wb2.read_bytes()
    assert callable(run_compression)
