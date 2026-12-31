"""Lightweight deterministic .xlsx byte estimator writing real Weights+Compute sheets."""

from __future__ import annotations

import io
import zipfile
from typing import Any, Dict

import numpy as np
from openpyxl import Workbook
from openpyxl.utils import get_column_letter

FIXED_ZIP_DT = (2026, 1, 1, 0, 0, 0)


def normalize_xlsx_bytes(raw_bytes: bytes) -> bytes:
    """Re-pack an .xlsx ZIP archive with deterministic entry order and timestamps."""
    src = zipfile.ZipFile(io.BytesIO(raw_bytes), "r")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as dst:
        for name in sorted(src.namelist()):
            data = src.read(name)
            info = zipfile.ZipInfo(filename=name, date_time=FIXED_ZIP_DT)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            dst.writestr(info, data)
    return buf.getvalue()


def measure_minimal_xlsx_bytes(spec: Dict[str, Any]) -> Dict[str, int]:
    """Write a real formula-populated workbook (in memory) and return actual zipped bytes."""
    wb = Workbook()
    ws_w = wb.active
    ws_w.title = "Weights"
    ws_c = wb.create_sheet("Compute")

    formula_cells = 0
    weight_cells = 0

    row_w = 1
    row_c = 1
    for layer in spec["layers"]:
        w = np.asarray(layer["weight"])
        b = np.asarray(layer["bias"])
        # Write weights compactly in rows (one row per output filter/neuron).
        w_flat = w.reshape(w.shape[0], -1)
        for o in range(w_flat.shape[0]):
            vals = w_flat[o]
            for j in range(len(vals)):
                ws_w.cell(row=row_w, column=j + 1, value=vals[j].item())
                weight_cells += 1
            ws_w.cell(row=row_w, column=len(vals) + 1, value=b[o].item())
            weight_cells += 1
            row_w += 1

        # Approximate exact compute formula cells for accurate deflated size.
        if layer["type"] == "conv2d":
            c_out, c_in, kh, kw = w.shape
            stride = int(layer["stride"])
            in_hw = 28 if layer["name"] == "conv1" else 14
            oh = (in_hw + 2 * int(layer["padding"]) - kh) // stride + 1
            k_len = c_in * kh * kw
            for o in range(c_out):
                w_end_col = get_column_letter(k_len)
                for p in range(oh * oh):
                    col_c = (p % oh) + 1
                    r_c = row_c + (p // oh)
                    ws_c.cell(
                        row=r_c,
                        column=col_c,
                        value=f"=MIN({layer.get('out_qmax',127)},MAX(0,INT((SUMPRODUCT(Weights!A{row_w - w_flat.shape[0] + o}:{w_end_col}{row_w - w_flat.shape[0] + o},A{r_c}:{w_end_col}{r_c})*{layer.get('M_int',1)}+{1<<(int(layer.get('shift',20))-1)})/{1<<int(layer.get('shift',20))})))",
                    )
                    formula_cells += 1
                row_c += oh
            pool = layer.get("pool", "none")
            if pool in ("max2", "sum2", "avg2"):
                ph = oh // 2
                fn = "MAX" if pool == "max2" else "SUM"
                for o in range(c_out):
                    for p in range(ph * ph):
                        col_c = (p % ph) + 1
                        r_c = row_c + (p // ph)
                        ws_c.cell(row=r_c, column=col_c, value=f"={fn}(A{r_c}:B{r_c+1})")
                        formula_cells += 1
                    row_c += ph
        else:
            out_n, in_n = w.shape
            end_col = get_column_letter(in_n)
            for o in range(out_n):
                if layer.get("relu", False):
                    ws_c.cell(
                        row=row_c,
                        column=o + 1,
                        value=f"=MIN({layer.get('out_qmax',127)},MAX(0,INT((SUMPRODUCT(Weights!A{row_w - out_n + o}:{end_col}{row_w - out_n + o},A1:{end_col}1)*{layer.get('M_int',1)}+{1<<(int(layer.get('shift',20))-1)})/{1<<int(layer.get('shift',20))})))",
                    )
                else:
                    ws_c.cell(
                        row=row_c,
                        column=o + 1,
                        value=f"=SUMPRODUCT(Weights!A{row_w - out_n + o}:{end_col}{row_w - out_n + o},A1:{end_col}1)*{layer.get('out_scale',1.0)}",
                    )
                formula_cells += 1
            row_c += 1

    buf = io.BytesIO()
    wb.save(buf)
    norm_bytes = normalize_xlsx_bytes(buf.getvalue())
    return {
        "xlsx_bytes_est": len(norm_bytes),
        "weight_cells": weight_cells,
        "formula_cells": formula_cells,
    }
