# TinySheet: a compressed Fashion-MNIST classifier running inside a spreadsheet

## Task (all mandatory)
- Take a trained baseline classifier; apply at least two configurable compression techniques.
- One command runs the whole pipeline.
- Measure actual bytes of everything shipped, including any required runtime.
- Compressed accuracy within 3 percentage points of baseline, on a hidden test set, using the organizers' evaluation script.
- Inference happens inside the target environment, on live user input. No server.
- Benchmark size, accuracy and latency inside the target environment.
- Automated tests: compressed vs original agreement within a stated tolerance; reproducible build from a clean checkout.
- Log final config, size, accuracy and latency to Weights & Biases (W&B).

## Unknowns (ask, never invent)
Baseline architecture (will be specified), evaluation script and its model interface, whether "3%" means points, whether the spreadsheet app counts as runtime bytes. Until known: use a small CNN as a placeholder baseline behind a swappable module, and assume points.

## Stack
Python 3.11+, PyTorch, torchvision, NumPy, openpyxl, LibreOffice headless (benchmark), pytest, PyYAML, wandb. Pinned versions.

## Target
One .xlsx file, plain cell formulas only: no macros, add-ins or external links. Must work in Excel and LibreOffice.
Sheets: Draw (28x28 input cells, grayscale conditional formatting, prediction and 10 class scores), Weights, Compute, About.
Live input: user types or pastes values 0-255 into the grid. Include a few example images to copy, and a script that converts a user's image to a pasteable grid.

## Compression (all set in config.yaml, each can be switched off)
1. Knowledge distillation from the baseline into a small student (temperature, alpha, architecture).
2. Structured pruning of student channels/neurons (ratio), then fine-tune. Zeroed weights that are still stored do not count.
3. Quantization-aware training to int8 or int4 (bit width).
Student must be expressible in formulas: start with a tiny CNN (few 3x3 filters, pooling, small dense layers) and compare with an MLP.

## Experiments
Hold out 5,000 training images for validation. Choose configs on validation only; use the public test set once for the final report. Sweep a small grid, log every run to W&B, and plot accuracy against xlsx bytes. Pick the smallest model that stays within the limit with at least 0.5 points of margin.

## Commands
- python run.py --config config.yaml : data, baseline (or load checkpoint), compress, build xlsx, benchmark, log
- python benchmark.py : size, accuracy, latency
- pytest

## Benchmark
- Size: bytes of the xlsx (the only shipped file). Report the host application separately and state this.
- Accuracy and latency must come from LibreOffice recalculating the real workbook (UNO), not from a Python copy of the model. Full test set for the final run; report median and p95 recalculation time and the machine used.
- Also provide a predict(images) adapter for the evaluation script that runs the same integer arithmetic.

## Tests
- Spreadsheet vs Python quantized model on 100 images: same class on all, scores within 1e-6 relative.
- Compressed vs baseline: accuracy drop <= 3.0 points; report top-1 agreement and require >= 90%.
- Reproducibility: fixed seeds, deterministic CPU ops, pinned dependencies, fixed timestamps inside the xlsx. Two builds from a clean clone using the committed baseline checkpoint give identical SHA-256.
- No formula errors in any cell.

## Rules
No hardcoded predictions, metrics or sample results. Never report a number you did not measure. If accuracy misses the limit, say so. Keep W&B keys out of the repo. One phase at a time, short replies.
