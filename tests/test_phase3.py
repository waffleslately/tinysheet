"""Phase 3 tests: workbook structure, determinism, image_to_grid, and LibreOffice UNO parity."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.image_to_grid import image_to_grid
from src.build_xlsx import build_workbook
from src.data import get_val_uint8
from src.lo_eval import eval_workbook_uno, find_libreoffice
from src.models.students import TinyCNN, TinyMLP
from src.quantize import export_quantized_spec, load_spec, run_spec_inference


def _max_rel_err(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.maximum(np.abs(b), 1e-12)
    return float(np.max(np.abs(a - b) / denom))


def test_build_xlsx_deterministic_sha256(tmp_path: Path) -> None:
    spec = load_spec("checkpoints/student_best.json")
    p1 = tmp_path / "b1.xlsx"
    p2 = tmp_path / "b2.xlsx"
    i1 = build_workbook(spec, p1, num_examples=2)
    i2 = build_workbook(spec, p2, num_examples=2)
    assert i1["sha256"] == i2["sha256"]
    assert p1.read_bytes() == p2.read_bytes()


def test_image_to_grid_script(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.png"
    arr_in = np.linspace(0, 255, 56 * 56, dtype=np.uint8).reshape(56, 56)
    Image.fromarray(arr_in, mode="L").save(img_path)
    out_tsv = tmp_path / "grid.tsv"
    grid = image_to_grid(img_path, output_path=out_tsv)
    assert grid.shape == (28, 28)
    lines = out_tsv.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 28
    assert len(lines[0].split("\t")) == 28


@pytest.mark.skipif(find_libreoffice() is None, reason="LibreOffice not installed")
def test_smoke_tiny_models_in_libreoffice(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    imgs = rng.integers(0, 256, size=(5, 28, 28), dtype=np.uint8)

    # 1. Tiny CNN (2->2 channels, stride=2, h=0, int8)
    cnn = TinyCNN(channels=(2, 2), hidden_dim=0, pool_mode="stride", use_bn=False).eval()
    cnn_spec = export_quantized_spec(cnn, bit_width=8, act_max={"a1": 2.0, "a2": 2.0})
    cnn_xlsx = tmp_path / "smoke_cnn.xlsx"
    build_workbook(cnn_spec, cnn_xlsx, include_about_examples=False)
    py_preds, py_scores = run_spec_inference(cnn_spec, imgs)
    lo_res = eval_workbook_uno(cnn_xlsx, imgs, check_errors=True, port=2011)
    assert lo_res["formula_errors"] == [], f"Formula errors: {lo_res['formula_errors']}"
    assert np.array_equal(lo_res["preds"], py_preds)
    assert _max_rel_err(lo_res["scores"], py_scores) < 1e-6

    # 2. Tiny MLP (14x14 pool, h=8, int8)
    mlp = TinyMLP(hidden_dim=8, input_pool=2, use_bn=False).eval()
    mlp_spec = export_quantized_spec(mlp, bit_width=8, act_max={"h": 2.0})
    mlp_xlsx = tmp_path / "smoke_mlp.xlsx"
    build_workbook(mlp_spec, mlp_xlsx, include_about_examples=False)
    py_preds_m, py_scores_m = run_spec_inference(mlp_spec, imgs)
    lo_res_m = eval_workbook_uno(mlp_xlsx, imgs, check_errors=True, port=2012)
    assert lo_res_m["formula_errors"] == [], f"Formula errors: {lo_res_m['formula_errors']}"
    assert np.array_equal(lo_res_m["preds"], py_preds_m)
    assert _max_rel_err(lo_res_m["scores"], py_scores_m) < 1e-6


@pytest.mark.skipif(find_libreoffice() is None, reason="LibreOffice not installed")
def test_student_best_100_images_match_libreoffice(tmp_path: Path) -> None:
    spec = load_spec("checkpoints/student_best.json")
    xlsx = tmp_path / "student_best.xlsx"
    build_workbook(spec, xlsx, num_examples=3)
    val_u8, _ = get_val_uint8(root="data", val_size=5000, seed=42, download=False)
    imgs = val_u8[:100]
    py_preds, py_scores = run_spec_inference(spec, imgs)
    lo_res = eval_workbook_uno(xlsx, imgs, check_errors=True, port=2013)
    assert lo_res["formula_errors"] == [], f"Formula errors: {lo_res['formula_errors']}"
    assert set(lo_res["sheet_names"]) == {"Draw", "Weights", "Compute", "About"}
    assert np.array_equal(lo_res["preds"], py_preds), (
        f"Class mismatch: {(lo_res['preds'] != py_preds).sum()}/100"
    )
    rel_err = _max_rel_err(lo_res["scores"], py_scores)
    assert rel_err < 1e-6, f"Relative score error {rel_err} >= 1e-6"
