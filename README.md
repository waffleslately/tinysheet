# TinySheet

A compressed Fashion-MNIST classifier that runs **entirely inside a single `.xlsx` spreadsheet** using plain Excel/LibreOffice cell formulas — no macros, no add-ins, no external links, and no server.

## Final Measured Results

All final accuracy, latency, and error-check metrics below were measured inside **LibreOffice Calc 26.8 (`buildid=5c56e20be6e8`)** via UNO recalculating the real shipped workbook [dist/tinysheet.xlsx](dist/tinysheet.xlsx) on the **full 10,000-image Fashion-MNIST public test set** (see [artifacts/benchmark_results.json](artifacts/benchmark_results.json)):

| Metric | Measured Value | Requirement |
| --- | --- | --- |
| Shipped artifact (`dist/tinysheet.xlsx`) | **76,020 bytes** (74.24 KiB) | Smallest possible |
| Host runtime (reported separately) | LibreOffice 26.8 (`734,368,848 bytes`) | Reported separately |
| Workbook SHA-256 | `6b87db3ac04eb1b8b70ef86faad4cd933c16db1058880ab2f8eabe558f1cc542` | Reproducible |
| Model parameters (weight + bias cells) | **5,720** (vs. `105,962` baseline, 18.5× smaller) | >= 2 compression techniques |
| Formula cells | **2,069** (0 errors across all cells) | Zero formula errors |
| Baseline test accuracy (`SmallCNN`, 10k) | **91.81%** (`430,902 B` checkpoint) | — |
| TinySheet test accuracy (LibreOffice Calc, 10k) | **89.20%** (drop **+2.61 pp**) | Drop <= 3.0 pp |
| Top-1 agreement vs. baseline (10k) | **93.37%** | >= 90.0% |
| LibreOffice vs. Python `int64` class match | **10,000 / 10,000** | 100% |
| Max relative / absolute score error | **3.337e-16** / **3.553e-15** | `< 1e-6` relative |
| Calc recalculation latency (median / p95 / mean) | **19.39 ms / 25.60 ms / 20.17 ms** | Measured in Calc |
| Total 10k UNO benchmark wall time | **256.2 s** | — |

**Machine measured on:** `Windows-10-10.0.26300-SP0`, `Intel64 Family 6 Model 186 Stepping 2, GenuineIntel`, `16` CPUs, Python `3.11.16`, PyTorch `2.5.1+cpu`.

## Quick Start (One Command)

```powershell
# 1. Create venv (Python 3.11+) and install pinned dependencies
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

# 2. Run the entire pipeline (data -> baseline/load -> compress -> build xlsx -> LibreOffice benchmark -> W&B log)
.venv\Scripts\python.exe run.py --config config.yaml
```

Individual commands:

```powershell
.venv\Scripts\python.exe benchmark.py --config config.yaml   # Size, accuracy, latency inside LibreOffice (UNO)
.venv\Scripts\python.exe -m pytest -v                        # Automated tests (Phases 1–4)
.venv\Scripts\python.exe -m src.sweep                        # Phase 2 validation-only compression sweep
```

## Using the Spreadsheet (`dist/tinysheet.xlsx`)

Sheets:
- **`Draw`**: 28×28 input grid at `C4:AD31` (values `0–255`, grayscale conditional formatting `0=black, 255=white`), live predicted class (`AG5`, `AH5`), and all 10 class scores (`AH8:AH17`). Rows `3`/`32` and columns `B`/`AE` are intentionally left empty to provide exact zero-padding for Conv1 `padding=1`.
- **`Weights`**: Reserved scaling constants in rows `1–4` (`A..C`), quantized integer weights & biases from row `5` onward.
- **`Compute`**: Plain `SUMPRODUCT`, `MAX`, `MIN`, `INT`, and `MATCH` cell formulas executing the full forward pass live from `Draw!C4:AD31`.
- **`About`**: Model summary and 3 copyable 28×28 Fashion-MNIST validation examples.

To classify your own image:

```powershell
.venv\Scripts\python.exe scripts/image_to_grid.py path/to/image.png --invert -o my_grid.tsv
```

Open `my_grid.tsv`, copy the 28×28 tab-separated numbers, and paste into `Draw!C4:AD31` (`--invert` is useful for dark objects on a light background).

## Python Evaluation Adapter

`src/quantize.py` exposes `predict(images)` running the exact same integer arithmetic (`int64`) as the spreadsheet:

```python
from src.quantize import predict
preds = predict(images_uint8)  # shape (N, 28, 28) or (N, 1, 28, 28), dtype uint8 -> int64 class IDs [0..9]
```

## Compression Pipeline & Design Decisions

All three techniques are configurable and toggleable in [config.yaml](config.yaml):

1. **Knowledge Distillation (`distillation`)**: Trains a compact student from the swappable baseline (`src/models/baseline.py`) using KL divergence (`T=3.0`, `alpha=0.7`) plus cross-entropy.
2. **Structured Pruning (`pruning`)**: Folds BatchNorm into Conv layers and physically removes the lowest L1-norm output filters/neurons (`ratio=0.25`, shrinking `[10, 14]` → `[8, 10]`, `8,268` → `5,720` parameters) before fine-tuning. Zero-masked weights are never shipped.
3. **Quantization-Aware Training (`quantization`)**: Symmetric `int8` (or `int4`) fake quantization with straight-through estimators, exported to pure integer weights/biases and fixed-point ReLU requantization (`INT((MAX(0, acc) * M_int + 2^(S-1)) / 2^S)` with `S=20`). All intermediates stay below `2.0e8` (`<< 2^53`), guaranteeing bit-exact agreement with IEEE-754 `float64` inside Excel and LibreOffice.

### Key Validation Sweep Findings (5,000 held-out images)

See [artifacts/sweep_results.csv](artifacts/sweep_results.csv) and [artifacts/accuracy_vs_bytes.png](artifacts/accuracy_vs_bytes.png):

- **`tiny_cnn` (stride-2 convs, no pooling layer, `hidden_dim=0`)** beat `mlp` by ~4.2× in estimated `.xlsx` bytes at ~89–90% accuracy (`35 KB` vs `147 KB` estimator).
- **Selected model**: `cnn_s_c10_14_h0_d1_p25_b8` (`89.78%` val acc, `+2.42 pp` drop vs `92.20%` baseline val acc, `5,720` params) — smallest run meeting the 0.5 pp margin target on validation.
- **`int4` vs `int8`**: `int4` (`cnn_s_c12_16_h0_d1_p25_b4`: `87.40%`, `32,702 B` est.) lost `2.20 pp` vs `int8` (`89.60%`, `39,940 B` est.) for only ~18% fewer estimated bytes because formula XML dominates workbook size.
- **Zero-copy 2D layout**: Keeping empty padding cells around `Draw!C4:AD31` and Conv1 feature maps lets every 3×3 convolution window use a direct contiguous `SUMPRODUCT`, and laying out Conv2 as a `(C2, 49)` matrix lets each output neuron run a single `SUMPRODUCT`.
- **Deterministic `.xlsx` bytes**: Fixed core properties, rewritten `<dcterms:modified>` inside `docProps/core.xml` (because `openpyxl` overwrites it on save), sorted ZIP entries, fixed ZIP timestamps (`2026-01-01 00:00:00`), and fixed compression level (`9`).

### Shipped Size Breakdown (`dist/tinysheet.xlsx` = `76,020 B`)

Measured prior to reducing `About` from 5 → 3 examples (`80,692 B` total): `Compute` (`33.6 KB`), `Weights` (`23.5 KB`), `About` examples (`~14.2 KB` at 5 examples; reduced by `4.7 KB` to 3 examples), `Draw` (`4.2 KB`), theme/styles/metadata (`~5 KB`).

## W&B Logging

All Phase 2 sweep runs (`10` runs) and the final 10k LibreOffice benchmark run are logged to W&B in `offline` mode (`wandb/`, kept out of git; no keys stored in the repo). To sync online after authenticating (`wandb login`):

```powershell
.venv\Scripts\wandb sync wandb\offline-run-*
```

*(On Windows, `src/compress.py` uses W&B's pure-Python `legacy-service` backend to avoid Application Control blocks on `wandb-core.exe`.)*

## Limitations & Open Unknowns

- **Placeholder baseline & interface**: The organizers' final baseline architecture, evaluation script interface (`predict(images)` dtype/shape/return format), exact definition of "3%" (assumed **3.0 percentage points**), and whether the spreadsheet host app counts toward runtime bytes (assumed **`.xlsx` bytes only**, with LibreOffice reported separately) are still unspecified. `SmallCNN` sits behind a swappable registry in `src/models/baseline.py`.
- **Single-image Calc interface**: Live inference classifies one 28×28 image at a time in `Draw!C4:AD31`; batch benchmarking drives Calc via UNO.
- **No Excel execution check in this environment**: Formulas use only classic functions (`SUMPRODUCT`, `MAX`, `MIN`, `INT`, `MATCH`, `INDEX`) compatible with both Excel and LibreOffice, and were verified on LibreOffice 26.8. Microsoft Excel itself was not available here to execute a parallel check.
- **Further size optimizations not yet applied**: Removing example images from `About`, shortening cell formula strings, or using shared formulas could reduce `dist/tinysheet.xlsx` further below `76 KB` at the cost of complexity or losing built-in examples.
- **Knowledge distillation ablation**: On `cnn_s_c8_12`, 12-epoch training without KD (`89.56%`) slightly edged out KD (`89.04%`) on raw val accuracy, while KD increased baseline agreement (`92.84%` vs `92.44%`).
- **`compact3` bug fixed after sweep**: `cnn_c3_c10_16_h24_d1_p25_b8` scored `65.00%` in the sweep due to an inverted `4×` scale factor in `export_quantized_spec` (fixed afterward in `src/quantize.py`, not re-swept).
- **W&B offline only**: Runs were logged offline because no `WANDB_API_KEY` was configured.
