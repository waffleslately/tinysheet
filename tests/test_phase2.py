"""Phase 2 tests: physical structured pruning, float/int export parity, QAT bit widths, predict()."""

from pathlib import Path

import numpy as np
import torch

from src.models.baseline import count_parameters
from src.models.students import TinyCNN, TinyMLP
from src.quantize import (
    export_float_spec,
    export_quantized_spec,
    load_spec,
    max_float64_safe_check,
    predict,
    run_spec_inference,
)


def test_structured_pruning_physically_shrinks_cnn() -> None:
    for mode in ("stride", "maxpool", "stride_pool", "compact3"):
        for hdim in (0, 24):
            m = TinyCNN(channels=(8, 12), hidden_dim=hdim, pool_mode=mode, use_bn=True)
            m.eval()
            p_before = count_parameters(m.fold_bn())
            pruned = m.prune_structured(0.25)
            p_after = count_parameters(pruned)
            assert p_after < p_before, f"{mode}/{hdim}: expected shrinkage {p_after} < {p_before}"
            assert pruned.channels[0] < 8
            assert pruned.channels[1] < 12
            if hdim > 0:
                assert pruned.hidden_dim < hdim
            out = pruned(torch.rand(2, 1, 28, 28))
            assert out.shape == (2, 10)


def test_structured_pruning_physically_shrinks_mlp() -> None:
    for ip in (1, 2):
        m = TinyMLP(hidden_dim=48, input_pool=ip, use_bn=True)
        m.eval()
        p_before = count_parameters(m.fold_bn())
        pruned = m.prune_structured(0.25)
        p_after = count_parameters(pruned)
        assert p_after < p_before
        assert pruned.hidden_dim == 36
        out = pruned(torch.rand(2, 1, 28, 28))
        assert out.shape == (2, 10)


def test_float_spec_matches_pytorch_exact() -> None:
    rng = np.random.default_rng(123)
    imgs_u8 = rng.integers(0, 256, size=(8, 28, 28), dtype=np.uint8)
    x_t = torch.from_numpy(imgs_u8.astype(np.float32) / 255.0).unsqueeze(1)

    for mode in ("stride", "maxpool", "stride_pool", "compact3"):
        m = TinyCNN(channels=(4, 6), hidden_dim=12, pool_mode=mode, use_bn=True).eval()
        with torch.no_grad():
            _ = m(x_t)  # populate BN running stats
        folded = m.fold_bn().eval()
        with torch.no_grad():
            pt_logits = folded(x_t).numpy()
        spec = export_float_spec(folded)
        _, spec_logits = run_spec_inference(spec, imgs_u8)
        assert np.allclose(pt_logits, spec_logits, atol=1e-4, rtol=1e-4), f"Mismatch in {mode}"

    mlp = TinyMLP(hidden_dim=16, input_pool=2, use_bn=True).eval()
    with torch.no_grad():
        _ = mlp(x_t)
    folded_m = mlp.fold_bn().eval()
    with torch.no_grad():
        pt_logits = folded_m(x_t).numpy()
    spec_m = export_float_spec(folded_m)
    _, spec_logits_m = run_spec_inference(spec_m, imgs_u8)
    assert np.allclose(pt_logits, spec_logits_m, atol=1e-4, rtol=1e-4)


def test_quantized_int8_and_int4_bounds_and_f64_safety() -> None:
    rng = np.random.default_rng(7)
    imgs_u8 = rng.integers(0, 256, size=(10, 28, 28), dtype=np.uint8)
    for bw, wmax in [(8, 127), (4, 7)]:
        m = TinyCNN(channels=(4, 6), hidden_dim=0, pool_mode="stride", use_bn=False).eval()
        spec = export_quantized_spec(m, bit_width=bw, act_max={"a1": 2.0, "a2": 2.0, "h": 2.0})
        for layer in spec["layers"]:
            w = np.asarray(layer["weight"])
            assert int(np.max(np.abs(w))) <= wmax
        preds, scores = run_spec_inference(spec, imgs_u8)
        assert preds.shape == (10,)
        assert scores.shape == (10, 10)
        assert max_float64_safe_check(spec, imgs_u8) < (1 << 53)


def test_best_student_spec_and_predict_adapter() -> None:
    spec_path = Path("checkpoints/student_best.json")
    if not spec_path.exists():
        return
    spec = load_spec(spec_path)
    assert spec["metadata"]["float64_exact_safe"] is True
    rng = np.random.default_rng(99)
    imgs = rng.integers(0, 256, size=(5, 28, 28), dtype=np.uint8)
    preds = predict(imgs, spec_path=spec_path)
    assert preds.shape == (5,)
    assert preds.dtype == np.int64
    assert np.all((preds >= 0) & (preds <= 9))
