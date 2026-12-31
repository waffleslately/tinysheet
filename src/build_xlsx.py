"""Deterministic, macro-free .xlsx builder for TinySheet (Excel & LibreOffice compatible).

Sheets (per specification):
  - Draw: 28x28 live input grid (values 0-255), grayscale conditional formatting,
          predicted class name, class index, and all 10 class scores.
  - Weights: quantized integer weights & biases (and scaling constants).
  - Compute: plain cell formulas computing the neural network forward pass directly
             from Draw (no macros, add-ins, LET/LAMBDA, dynamic arrays, or external links).
  - About: model summary, compression details, usage instructions, and copyable
           example Fashion-MNIST images (28x28 grids ready to copy-paste into Draw).
"""

from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from src.data import CLASS_NAMES, get_val_uint8
from src.quantize import load_spec, run_spec_inference
from src.utils import load_config

FIXED_ZIP_DT = (2026, 1, 1, 0, 0, 0)

# Draw input grid geometry: C4:AD31 (28x28).
# B3:AE32 is kept strictly empty around it so Conv1 padding=1 reads blank cells as 0!
DRAW_START_ROW = 4
DRAW_START_COL = 3  # Column C


def _draw_cell_range(y0: int, x0: int, h: int, w: int) -> str:
    c1 = get_column_letter(DRAW_START_COL + x0)
    c2 = get_column_letter(DRAW_START_COL + x0 + w - 1)
    r1 = DRAW_START_ROW + y0
    r2 = DRAW_START_ROW + y0 + h - 1
    return f"Draw!{c1}{r1}:{c2}{r2}"


def _write_fixed_zip(wb: Workbook, out_path: Path, fixed_iso: str = "2026-01-01T00:00:00") -> bytes:
    """Save workbook with fixed core properties and deterministic ZIP headers/timestamps."""
    import datetime as dt

    ts = dt.datetime.fromisoformat(fixed_iso)
    wb.properties.creator = "TinySheet"
    wb.properties.lastModifiedBy = "TinySheet"
    wb.properties.created = ts
    wb.properties.modified = ts
    wb.properties.title = "TinySheet Fashion-MNIST Classifier"

    raw_buf = io.BytesIO()
    wb.save(raw_buf)
    raw_buf.seek(0)

    import re

    out_buf = io.BytesIO()
    fixed_w3cdtf = ts.strftime("%Y-%m-%dT%H:%M:%SZ").encode("utf-8")
    with zipfile.ZipFile(raw_buf, "r") as src, zipfile.ZipFile(
        out_buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as dst:
        for name in sorted(src.namelist()):
            data = src.read(name)
            if name == "docProps/core.xml":
                # openpyxl overwrites dcterms:modified with utcnow() during save().
                data = re.sub(
                    rb"(<dcterms:modified[^>]*>)[^<]*(</dcterms:modified>)",
                    rb"\g<1>" + fixed_w3cdtf + rb"\g<2>",
                    data,
                )
            info = zipfile.ZipInfo(filename=name, date_time=FIXED_ZIP_DT)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            dst.writestr(info, data)

    final_bytes = out_buf.getvalue()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(final_bytes)
    return final_bytes


def _write_weights_and_compute(
    wb: Workbook,
    spec: Dict[str, Any],
) -> Dict[str, Any]:
    """Populate Weights and Compute sheets for TinyCNN or TinyMLP specs.

    Returns layout metadata containing exact output score cell addresses.
    """
    ws_w = wb["Weights"]
    ws_c = wb["Compute"]

    arch = spec["arch"]
    quantized = bool(spec.get("quantized", True))
    # Reserve rows 1-4 on Weights strictly for scaling constants (zero collision for any layer width!).
    #   Row 1: Conv1 (M_int, half, div)
    #   Row 2: Conv2 (M_int, half, div)
    #   Row 3: Dense relu (M_int, half, div)
    #   Row 4: Final out_scale
    w_row = 5
    c_row = 2  # Row 1 kept strictly empty for Conv2 padding=1 above first feature map!
    formula_cells = 0
    weight_cells = 0

    if arch == "tiny_cnn":
        layers = spec["layers"]
        assert layers[0]["type"] == "conv2d" and layers[1]["type"] == "conv2d"

        # ---------------- Conv1 ----------------
        conv1 = layers[0]
        w1 = np.asarray(conv1["weight"])  # (c1, 1, 3, 3)
        b1 = np.asarray(conv1["bias"])
        c1, _, kh1, kw1 = w1.shape
        s1 = int(conv1["stride"])
        p1 = int(conv1["padding"])
        assert kh1 == 3 and kw1 == 3 and p1 == 1
        oh1 = (28 + 2 * p1 - kh1) // s1 + 1  # 14 (stride=2) or 28 (stride=1)

        # Store each 3x3 filter in a compact 3x3 block + bias in col E.
        conv1_w_refs: List[Tuple[str, str]] = []
        for o in range(c1):
            r0 = w_row
            for dy in range(3):
                for dx in range(3):
                    ws_w.cell(row=r0 + dy, column=1 + dx, value=w1[o, 0, dy, dx].item())
                    weight_cells += 1
            ws_w.cell(row=r0, column=5, value=b1[o].item())
            weight_cells += 1
            conv1_w_refs.append((f"Weights!$A${r0}:$C${r0+2}", f"Weights!$E${r0}"))
            w_row += 3

        # Quantization constants for conv1 stored in reserved row 1 (cols A..C).
        if quantized:
            m1_val = int(conv1["M_int"])
            sh1_val = int(conv1["shift"])
            half1_val = 1 << (sh1_val - 1)
            div1_val = 1 << sh1_val
            qmax1 = int(conv1["out_qmax"])
            ws_w.cell(row=1, column=1, value=m1_val)
            ws_w.cell(row=1, column=2, value=half1_val)
            ws_w.cell(row=1, column=3, value=div1_val)
            m1_ref, h1_ref, d1_ref = "Weights!$A$1", "Weights!$B$1", "Weights!$C$1"

        # Lay out Conv1 feature maps vertically: each map occupies oh1 rows,
        # separated by 1 blank row (and cols 1 and oh1+2 are kept blank for Conv2 padding=1!).
        conv1_map_starts: List[int] = []
        c1_stride_rows = oh1 + 1
        c1_col_start = 2  # Column B; column A is empty padding!
        for o in range(c1):
            r_start = c_row + o * c1_stride_rows
            conv1_map_starts.append(r_start)
            w_rng, b_ref = conv1_w_refs[o]
            for oy in range(oh1):
                y0 = oy * s1 - p1
                for ox in range(oh1):
                    x0 = ox * s1 - p1
                    in_rng = _draw_cell_range(y0, x0, 3, 3)
                    raw_expr = f"SUMPRODUCT({in_rng},{w_rng})+{b_ref}"
                    if quantized:
                        f_str = f"=MIN({qmax1},INT((MAX(0,{raw_expr})*{m1_ref}+{h1_ref})/{d1_ref}))"
                    else:
                        f_str = f"=MAX(0,{raw_expr})"
                    ws_c.cell(row=r_start + oy, column=c1_col_start + ox, value=f_str)
                    formula_cells += 1

        c_row += c1 * c1_stride_rows

        # Optional MaxPool2 after Conv1
        if conv1.get("pool") == "max2":
            ph1 = oh1 // 2
            p1_stride_rows = ph1 + 1
            pool1_starts: List[int] = []
            for o in range(c1):
                src_r = conv1_map_starts[o]
                dst_r = c_row + o * p1_stride_rows
                pool1_starts.append(dst_r)
                for py in range(ph1):
                    for px in range(ph1):
                        sc1 = get_column_letter(c1_col_start + px * 2)
                        sc2 = get_column_letter(c1_col_start + px * 2 + 1)
                        sr1 = src_r + py * 2
                        sr2 = sr1 + 1
                        ws_c.cell(row=dst_r + py, column=c1_col_start + px, value=f"=MAX({sc1}{sr1}:{sc2}{sr2})")
                        formula_cells += 1
            c_row += c1 * p1_stride_rows
            conv1_out_starts = pool1_starts
            in2_hw = ph1
        else:
            conv1_out_starts = conv1_map_starts
            in2_hw = oh1

        # ---------------- Conv2 ----------------
        conv2 = layers[1]
        w2 = np.asarray(conv2["weight"])  # (c2, c1, 3, 3)
        b2 = np.asarray(conv2["bias"])
        c2, _, kh2, kw2 = w2.shape
        s2 = int(conv2["stride"])
        p2 = int(conv2["padding"])
        assert kh2 == 3 and kw2 == 3 and p2 == 1
        oh2 = (in2_hw + 2 * p2 - kh2) // s2 + 1  # 7 for stride=2 on 14x14

        # Store Conv2 weights compactly: each output channel o takes 3 rows x (c1 * 3) cols + bias.
        # Put each 3x3 slice contiguous in its own 3x3 block for direct SUMPRODUCT.
        w_row += 1
        conv2_w_refs: List[Tuple[List[str], str]] = []
        for o in range(c2):
            r0 = w_row
            slice_refs: List[str] = []
            for ic in range(c1):
                col0 = 1 + ic * 3
                for dy in range(3):
                    for dx in range(3):
                        ws_w.cell(row=r0 + dy, column=col0 + dx, value=w2[o, ic, dy, dx].item())
                        weight_cells += 1
                c_a = get_column_letter(col0)
                c_b = get_column_letter(col0 + 2)
                slice_refs.append(f"Weights!${c_a}${r0}:${c_b}${r0+2}")
            b_col = 1 + c1 * 3
            ws_w.cell(row=r0, column=b_col, value=b2[o].item())
            weight_cells += 1
            b_letter = get_column_letter(b_col)
            conv2_w_refs.append((slice_refs, f"Weights!${b_letter}${r0}"))
            w_row += 3

        if quantized:
            m2_val = int(conv2["M_int"])
            sh2_val = int(conv2["shift"])
            half2_val = 1 << (sh2_val - 1)
            div2_val = 1 << sh2_val
            qmax2 = int(conv2["out_qmax"])
            ws_w.cell(row=2, column=1, value=m2_val)
            ws_w.cell(row=2, column=2, value=half2_val)
            ws_w.cell(row=2, column=3, value=div2_val)
            m2_ref, h2_ref, d2_ref = "Weights!$A$2", "Weights!$B$2", "Weights!$C$2"

        # Lay out Conv2 outputs directly as a 2D matrix of shape (c2, oh2*oh2) so downstream
        # fc_out / fc1 can use a SINGLE 2D SUMPRODUCT per output neuron!
        # (If Conv2 has pooling, first emit spatial maps then pool into the 2D flat matrix.)
        pool2 = conv2.get("pool", "none")
        if pool2 == "none":
            conv2_flat_row = c_row
            sp2 = oh2 * oh2
            for o in range(c2):
                slice_refs, b_ref = conv2_w_refs[o]
                for oy in range(oh2):
                    y0 = oy * s2 - p2
                    for ox in range(oh2):
                        x0 = ox * s2 - p2
                        col_in_a = get_column_letter(c1_col_start + x0)
                        col_in_b = get_column_letter(c1_col_start + x0 + 2)
                        terms = [
                            f"SUMPRODUCT({col_in_a}{conv1_out_starts[ic] + y0}:{col_in_b}{conv1_out_starts[ic] + y0 + 2},{slice_refs[ic]})"
                            for ic in range(c1)
                        ]
                        raw_expr = "+".join(terms) + f"+{b_ref}"
                        if quantized:
                            f_str = f"=MIN({qmax2},INT((MAX(0,{raw_expr})*{m2_ref}+{h2_ref})/{d2_ref}))"
                        else:
                            f_str = f"=MAX(0,{raw_expr})"
                        ws_c.cell(row=conv2_flat_row + o, column=1 + oy * oh2 + ox, value=f_str)
                        formula_cells += 1
            c_row += c2 + 1
            flat_r1, flat_r2 = conv2_flat_row, conv2_flat_row + c2 - 1
            flat_cols = sp2
        else:
            # Emit spatial oh2 x oh2 maps then pool (max2 / sum2 / avg2) into (c2, ph2*ph2) matrix
            c2_sp_starts: List[int] = []
            c2_sp_stride = oh2 + 1
            for o in range(c2):
                r_start = c_row + o * c2_sp_stride
                c2_sp_starts.append(r_start)
                slice_refs, b_ref = conv2_w_refs[o]
                for oy in range(oh2):
                    y0 = oy * s2 - p2
                    for ox in range(oh2):
                        x0 = ox * s2 - p2
                        col_in_a = get_column_letter(c1_col_start + x0)
                        col_in_b = get_column_letter(c1_col_start + x0 + 2)
                        terms = [
                            f"SUMPRODUCT({col_in_a}{conv1_out_starts[ic] + y0}:{col_in_b}{conv1_out_starts[ic] + y0 + 2},{slice_refs[ic]})"
                            for ic in range(c1)
                        ]
                        raw_expr = "+".join(terms) + f"+{b_ref}"
                        if quantized:
                            f_str = f"=MIN({qmax2},INT((MAX(0,{raw_expr})*{m2_ref}+{h2_ref})/{d2_ref}))"
                        else:
                            f_str = f"=MAX(0,{raw_expr})"
                        ws_c.cell(row=r_start + oy, column=1 + ox, value=f_str)
                        formula_cells += 1
            c_row += c2 * c2_sp_stride
            ph2 = oh2 // 2
            conv2_flat_row = c_row
            pool_fn = "MAX" if pool2 == "max2" else "SUM"
            suffix = "/4" if pool2 == "avg2" else ""
            for o in range(c2):
                src_r = c2_sp_starts[o]
                for py in range(ph2):
                    for px in range(ph2):
                        sc1 = get_column_letter(1 + px * 2)
                        sc2 = get_column_letter(1 + px * 2 + 1)
                        sr1 = src_r + py * 2
                        sr2 = sr1 + 1
                        ws_c.cell(
                            row=conv2_flat_row + o,
                            column=1 + py * ph2 + px,
                            value=f"={pool_fn}({sc1}{sr1}:{sc2}{sr2}){suffix}",
                        )
                        formula_cells += 1
            c_row += c2 + 1
            flat_r1, flat_r2 = conv2_flat_row, conv2_flat_row + c2 - 1
            flat_cols = ph2 * ph2

        cur_rng = f"A{flat_r1}:{get_column_letter(flat_cols)}{flat_r2}"
        cur_rows = c2
        cur_cols = flat_cols
        dense_layers = layers[2:]

    elif arch == "mlp":
        input_pool = int(spec.get("input_pool", 1))
        if input_pool == 2:
            # Emit 14x14 2x2 sum-pool (or avg-pool if float) directly from Draw!
            in_r = c_row
            for py in range(14):
                for px in range(14):
                    patch = _draw_cell_range(py * 2, px * 2, 2, 2)
                    expr = f"=SUM({patch})" if quantized else f"=SUM({patch})/1020"
                    ws_c.cell(row=in_r + py, column=1 + px, value=expr)
                    formula_cells += 1
            cur_rng = f"A{in_r}:N{in_r + 13}"
            cur_rows, cur_cols = 14, 14
            c_row += 15
        else:
            cur_rng = _draw_cell_range(0, 0, 28, 28) if quantized else None
            if not quantized:
                in_r = c_row
                for py in range(28):
                    for px in range(28):
                        d_ref = _draw_cell_range(py, px, 1, 1)
                        ws_c.cell(row=in_r + py, column=1 + px, value=f"={d_ref}/255")
                        formula_cells += 1
                cur_rng = f"A{in_r}:AB{in_r + 27}"
                c_row += 29
            cur_rows, cur_cols = 28, 28
        dense_layers = spec["layers"]
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    # ---------------- Dense Layers ----------------
    w_row += 1
    score_cells: List[str] = []
    for li, layer in enumerate(dense_layers):
        w = np.asarray(layer["weight"])  # (out_n, cur_rows*cur_cols)
        b = np.asarray(layer["bias"])
        out_n, in_n = w.shape
        assert in_n == cur_rows * cur_cols, f"Shape mismatch {in_n} != {cur_rows}*{cur_cols}"
        is_relu = bool(layer.get("relu", False))

        # Store each neuron's weight matrix reshaped to (cur_rows, cur_cols) for single SUMPRODUCT!
        if cur_rows == 1:
            # 1D fast path
            w_end_col = get_column_letter(cur_cols)
            b_col = cur_cols + 1
            b_letter = get_column_letter(b_col)
            layer_w_refs = []
            for o in range(out_n):
                r = w_row + o
                for j in range(cur_cols):
                    ws_w.cell(row=r, column=1 + j, value=w[o, j].item())
                    weight_cells += 1
                ws_w.cell(row=r, column=b_col, value=b[o].item())
                weight_cells += 1
                layer_w_refs.append((f"Weights!$A${r}:${w_end_col}${r}", f"Weights!${b_letter}${r}"))
            w_row += out_n + 1
        else:
            w_end_col = get_column_letter(cur_cols)
            b_col = cur_cols + 1
            b_letter = get_column_letter(b_col)
            layer_w_refs = []
            for o in range(out_n):
                r0 = w_row
                w2d = w[o].reshape(cur_rows, cur_cols)
                for rr in range(cur_rows):
                    for cc in range(cur_cols):
                        ws_w.cell(row=r0 + rr, column=1 + cc, value=w2d[rr, cc].item())
                        weight_cells += 1
                ws_w.cell(row=r0, column=b_col, value=b[o].item())
                weight_cells += 1
                layer_w_refs.append((f"Weights!$A${r0}:${w_end_col}${r0 + cur_rows - 1}", f"Weights!${b_letter}${r0}"))
                w_row += cur_rows
            w_row += 1

        out_row = c_row
        if is_relu:
            if quantized:
                m_val = int(layer["M_int"])
                sh_val = int(layer["shift"])
                half_val = 1 << (sh_val - 1)
                div_val = 1 << sh_val
                qmax_l = int(layer["out_qmax"])
                ws_w.cell(row=3, column=1, value=m_val)
                ws_w.cell(row=3, column=2, value=half_val)
                ws_w.cell(row=3, column=3, value=div_val)
                m_ref, h_ref, d_ref = "Weights!$A$3", "Weights!$B$3", "Weights!$C$3"
            for o in range(out_n):
                w_rng, b_ref = layer_w_refs[o]
                raw_expr = f"SUMPRODUCT({cur_rng},{w_rng})+{b_ref}"
                if quantized:
                    f_str = f"=MIN({qmax_l},INT((MAX(0,{raw_expr})*{m_ref}+{h_ref})/{d_ref}))"
                else:
                    f_str = f"=MAX(0,{raw_expr})"
                ws_c.cell(row=out_row, column=1 + o, value=f_str)
                formula_cells += 1
            cur_rng = f"A{out_row}:{get_column_letter(out_n)}{out_row}"
            cur_rows, cur_cols = 1, out_n
            c_row += 2
        else:
            # Final output logits (10 class scores)
            if quantized:
                out_scale = float(layer.get("out_scale", 1.0))
                ws_w.cell(row=4, column=1, value=out_scale)
                scale_ref = "Weights!$A$4"
            for o in range(out_n):
                w_rng, b_ref = layer_w_refs[o]
                raw_expr = f"SUMPRODUCT({cur_rng},{w_rng})+{b_ref}"
                f_str = f"=({raw_expr})*{scale_ref}" if quantized else f"={raw_expr}"
                ws_c.cell(row=out_row, column=1 + o, value=f_str)
                score_cells.append(f"Compute!{get_column_letter(1 + o)}{out_row}")
                formula_cells += 1
            c_row += 1

    # Add prediction helper cell on Compute (0-indexed class id) so UNO can read it cleanly.
    pred_col = len(score_cells) + 2
    pred_row = c_row - 1
    score_rng = f"Compute!A{pred_row}:{get_column_letter(len(score_cells))}{pred_row}"
    ws_c.cell(row=pred_row, column=pred_col, value=f"=MATCH(MAX({score_rng}),{score_rng},0)-1")
    formula_cells += 1

    return {
        "score_cells": score_cells,
        "score_range": score_rng,
        "pred_idx_cell": f"Compute!{get_column_letter(pred_col)}{pred_row}",
        "weight_cells": weight_cells,
        "formula_cells": formula_cells,
    }


def _populate_draw_sheet(
    ws: Any,
    layout: Dict[str, Any],
    default_image: np.ndarray | None = None,
) -> None:
    ws.sheet_view.showGridLines = False

    # Title banner (row 1 only; rows 3 and 32 and cols B and AE remain strictly empty padding!)
    ws["C1"] = "TinySheet — Fashion-MNIST Classifier (Pure Spreadsheet Formulas)"
    ws["C1"].font = Font(size=13, bold=True)
    ws["C2"] = "Enter or paste integer pixels 0–255 into C4:AD31. All inference runs live via cell formulas."
    ws["C2"].font = Font(size=9, italic=True, color="555555")

    # Column widths for a compact square 28x28 drawing grid
    ws.column_dimensions["A"].width = 3.5
    ws.column_dimensions["B"].width = 1.2
    for c in range(DRAW_START_COL, DRAW_START_COL + 28):
        ws.column_dimensions[get_column_letter(c)].width = 2.6
    ws.column_dimensions["AE"].width = 1.5
    ws.column_dimensions["AF"].width = 2.0
    ws.column_dimensions["AG"].width = 16.0
    ws.column_dimensions["AH"].width = 12.0

    # Set row heights for grid
    for r in range(DRAW_START_ROW, DRAW_START_ROW + 28):
        ws.row_dimensions[r].height = 14.5

    # Populate 28x28 input cells (zeros or an initial Fashion-MNIST validation image)
    thin = Side(style="hair", color="DDDDDD")
    grid_border = Border(left=thin, right=thin, top=thin, bottom=thin)
    for y in range(28):
        for x in range(28):
            val = int(default_image[y, x]) if default_image is not None else 0
            cell = ws.cell(row=DRAW_START_ROW + y, column=DRAW_START_COL + x, value=val)
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.font = Font(size=7)
            cell.border = grid_border

    # Grayscale conditional formatting (0=black, 255=white, matching Fashion-MNIST)
    grid_ref = f"C{DRAW_START_ROW}:AD{DRAW_START_ROW + 27}"
    rule = ColorScaleRule(
        start_type="num", start_value=0, start_color="000000",
        end_type="num", end_value=255, end_color="FFFFFF",
    )
    ws.conditional_formatting.add(grid_ref, rule)

    # Prediction & 10 class scores panel to the right (columns AG:AH, completely outside AE padding!)
    ws["AG4"] = "Prediction"
    ws["AG4"].font = Font(size=11, bold=True)
    ws["AG5"] = f"=INDEX(AG8:AG17,{layout['pred_idx_cell']}+1)"
    ws["AG5"].font = Font(size=14, bold=True, color="1F4E79")
    ws["AH5"] = f"={layout['pred_idx_cell']}"
    ws["AH5"].number_format = '"Class "0'
    ws["AH5"].font = Font(size=10, color="555555")

    ws["AG7"] = "Class"
    ws["AH7"] = "Score (logit)"
    ws["AG7"].font = Font(bold=True)
    ws["AH7"].font = Font(bold=True)
    header_fill = PatternFill("solid", fgColor="EFEFEF")
    ws["AG7"].fill = header_fill
    ws["AH7"].fill = header_fill

    for i, name in enumerate(CLASS_NAMES):
        r = 8 + i
        ws.cell(row=r, column=33, value=name)
        sc = ws.cell(row=r, column=34, value=f"={layout['score_cells'][i]}")
        sc.number_format = "0.000"

    # Subtle tip box below scores
    ws["AG19"] = "How to try examples:"
    ws["AG19"].font = Font(bold=True, size=9)
    ws["AG20"] = "Open 'About' sheet, copy any"
    ws["AG21"] = "28x28 grid, paste values into"
    ws["AG22"] = "Draw!C4:AD31. Or convert an"
    ws["AG23"] = "image with scripts/image_to_grid.py."
    for r in range(20, 24):
        ws.cell(row=r, column=33).font = Font(size=8, color="555555")


def _populate_about_sheet(
    ws: Any,
    spec: Dict[str, Any],
    layout: Dict[str, Any],
    examples: List[Tuple[int, np.ndarray]],
) -> None:
    meta = spec.get("metadata", {})
    ws["A1"] = "TinySheet — About & Example Images"
    ws["A1"].font = Font(size=13, bold=True)

    rows = [
        ("Architecture", spec.get("arch", "unknown")),
        ("Channels / Hidden", f"channels={spec.get('channels', 'n/a')}, hidden={spec.get('hidden_dim', 0)}, pool_mode={spec.get('pool_mode', 'n/a')}"),
        ("Quantization", f"int{spec.get('bit_width', 32)}" if spec.get("quantized", True) else "float32 (off)"),
        ("Parameters (weight+bias cells)", layout["weight_cells"]),
        ("Formula cells", layout["formula_cells"]),
        ("Validation accuracy (5k)", f"{meta.get('val_acc', 'n/a')}% (baseline {meta.get('baseline_val_acc', 'n/a')}%)"),
        ("Validation drop (pp)", meta.get("val_drop_pp", "n/a")),
        ("Agreement w/ baseline (val)", f"{meta.get('val_agreement_pct', 'n/a')}%"),
        ("Run name", meta.get("run_name", "custom")),
        ("Macros / Add-ins / External links", "None (plain Excel & LibreOffice cell formulas only)"),
    ]
    for i, (k, v) in enumerate(rows, start=3):
        ws.cell(row=i, column=1, value=k).font = Font(bold=True)
        ws.cell(row=i, column=2, value=v)
    ws.column_dimensions["A"].width = 34
    ws.column_dimensions["B"].width = 52

    ws.cell(row=14, column=1, value="Copyable Example Images (28x28 uint8 values 0-255)").font = Font(size=11, bold=True)
    ws.cell(row=15, column=1, value="Select a 28x28 block below, copy, and paste into Draw!C4:AD31.").font = Font(italic=True, size=9)

    r_cursor = 17
    for idx, (label, img) in enumerate(examples, start=1):
        ws.cell(row=r_cursor, column=1, value=f"Example {idx}: {CLASS_NAMES[label]} (class {label})").font = Font(bold=True)
        r_cursor += 1
        for y in range(28):
            for x in range(28):
                ws.cell(row=r_cursor + y, column=1 + x, value=int(img[y, x]))
        r_cursor += 29


def _select_examples(
    spec: Dict[str, Any],
    data_root: str | Path,
    val_size: int,
    seed: int,
    num_examples: int,
) -> List[Tuple[int, np.ndarray]]:
    if num_examples <= 0 or not Path(data_root).exists():
        return []
    val_u8, val_y = get_val_uint8(root=data_root, val_size=val_size, seed=seed, download=False)
    preds, _ = run_spec_inference(spec, val_u8[:200])
    chosen: List[Tuple[int, np.ndarray]] = []
    seen_classes = set()
    for i in range(min(200, len(val_y))):
        lbl = int(val_y[i])
        if lbl not in seen_classes and int(preds[i]) == lbl:
            chosen.append((lbl, val_u8[i]))
            seen_classes.add(lbl)
            if len(chosen) >= num_examples:
                break
    return chosen


def build_workbook(
    spec: Dict[str, Any],
    output_path: str | Path,
    fixed_timestamp: str = "2026-01-01T00:00:00",
    data_root: str | Path = "data",
    val_size: int = 5000,
    seed: int = 42,
    num_examples: int = 3,
    include_about_examples: bool = True,
) -> Dict[str, Any]:
    wb = Workbook()
    ws_draw = wb.active
    ws_draw.title = "Draw"
    wb.create_sheet("Weights")
    wb.create_sheet("Compute")
    ws_about = wb.create_sheet("About")

    # Compact layout first so we have exact cell coordinates for Draw.
    layout = _write_weights_and_compute(wb, spec)
    examples = (
        _select_examples(spec, data_root, val_size, seed, num_examples)
        if include_about_examples
        else []
    )
    default_img = examples[0][1] if examples else None
    _populate_draw_sheet(ws_draw, layout, default_image=default_img)
    _populate_about_sheet(ws_about, spec, layout, examples)

    out_path = Path(output_path)
    raw_bytes = _write_fixed_zip(wb, out_path, fixed_iso=fixed_timestamp)

    import hashlib

    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    info = {
        "output_path": str(out_path),
        "xlsx_bytes": len(raw_bytes),
        "sha256": sha256,
        **layout,
    }
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deterministic TinySheet .xlsx workbook.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--spec", default="checkpoints/student_best.json")
    parser.add_argument("--output", default=None)
    parser.add_argument("--num-examples", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    wb_cfg = cfg["workbook"]
    spec = load_spec(args.spec)
    out = args.output or wb_cfg["output_path"]
    n_ex = args.num_examples if args.num_examples is not None else int(wb_cfg.get("num_examples", 3))
    info = build_workbook(
        spec=spec,
        output_path=out,
        fixed_timestamp=wb_cfg.get("fixed_timestamp", "2026-01-01T00:00:00"),
        data_root=cfg["data"]["root"],
        val_size=int(cfg["data"]["val_size"]),
        seed=int(cfg["project"]["seed"]),
        num_examples=n_ex,
    )
    print(
        f"[build_xlsx] Built {info['output_path']} | bytes={info['xlsx_bytes']:,} | "
        f"weight_cells={info['weight_cells']:,} | formula_cells={info['formula_cells']:,} | "
        f"sha256={info['sha256'][:16]}..."
    )


if __name__ == "__main__":
    main()
