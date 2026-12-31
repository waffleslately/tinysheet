"""LibreOffice headless + UNO evaluator bridge.

Works cleanly on Windows where LibreOffice bundles its own Python interpreter (for `import uno`)
separate from the project `.venv` (torch/numpy/wandb).

Usage:
  from src.lo_eval import find_libreoffice, eval_workbook_uno
  res = eval_workbook_uno("dist/tinysheet.xlsx", images_u8)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ERROR_TOKENS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "Err:")


def find_libreoffice(hint: str = "auto") -> Optional[Tuple[Path, Path]]:
    """Return (soffice_exe, lo_python_exe) or None if not installed."""
    if hint and hint != "auto":
        so = Path(hint)
        if so.exists():
            py = so.parent / "python.exe"
            if not py.exists():
                py = so.parent / "python"
            return (so, py) if py.exists() else None

    candidates = [
        Path(r"C:\Program Files\LibreOffice\program\soffice.exe"),
        Path(r"C:\Program Files (x86)\LibreOffice\program\soffice.exe"),
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "LibreOffice" / "program" / "soffice.exe",
    ]
    which_so = shutil.which("soffice")
    if which_so:
        candidates.insert(0, Path(which_so))

    for so in candidates:
        if so.exists():
            py = so.parent / "python.exe"
            if not py.exists():
                py = so.parent / "python"
            if py.exists():
                return so, py
    return None


def get_libreoffice_info(soffice_exe: Path) -> Dict[str, Any]:
    """Return LibreOffice version string and installed directory size in bytes."""
    ver = ""
    try:
        out = subprocess.run(
            [str(soffice_exe), "--headless", "--version"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        ver = (out.stdout or out.stderr).strip()
    except Exception:
        ver = ""

    if not ver:
        # On Windows soffice.exe is a GUI subsystem binary and writes nothing to stdout.
        prod_key = ""
        build_id = ""
        boot_ini = soffice_exe.parent / "bootstrap.ini"
        ver_ini = soffice_exe.parent / "version.ini"
        if boot_ini.exists():
            for line in boot_ini.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("ProductKey="):
                    prod_key = line.split("=", 1)[1].strip()
        if ver_ini.exists():
            for line in ver_ini.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("buildid="):
                    build_id = line.split("=", 1)[1].strip()
        if prod_key or build_id:
            ver = f"{prod_key} (buildid={build_id[:12]})".strip()
        else:
            ver = "unknown"

    root_dir = soffice_exe.parent.parent
    total_bytes = 0
    for dirpath, _, filenames in os.walk(root_dir):
        for fn in filenames:
            try:
                total_bytes += os.path.getsize(os.path.join(dirpath, fn))
            except OSError:
                pass
    return {"version": ver, "install_dir": str(root_dir), "runtime_bytes": total_bytes}


# Self-contained script executed by LibreOffice's bundled python.exe (has `uno`).
_UNO_WORKER_CODE = r'''
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import uno
from com.sun.star.beans import PropertyValue

ERROR_TOKENS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "Err:")


def make_prop(name, value):
    p = PropertyValue()
    p.Name = name
    p.Value = value
    return p


def file_url(path):
    p = Path(path).resolve()
    return uno.systemPathToFileUrl(str(p))


def wait_for_port(port, timeout=45.0):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                return True
        except OSError:
            time.sleep(0.25)
    return False


def main():
    req_path = Path(sys.argv[1])
    resp_path = Path(sys.argv[2])
    req = json.loads(req_path.read_text(encoding="utf-8"))

    soffice_exe = req["soffice_exe"]
    xlsx_path = req["xlsx_path"]
    images_bin_path = req["images_bin_path"]
    n_images = int(req["n_images"])
    check_errors = bool(req.get("check_errors", True))
    port = int(req.get("port", 2002))

    # Load raw uint8 pixels (n_images * 784 bytes)
    raw_pixels = Path(images_bin_path).read_bytes()
    assert len(raw_pixels) == n_images * 784

    profile_dir = Path(req["profile_dir"]).resolve()
    profile_dir.mkdir(parents=True, exist_ok=True)
    profile_url = uno.systemPathToFileUrl(str(profile_dir))

    cmd = [
        soffice_exe,
        "--headless",
        "--invisible",
        "--nocrashreport",
        "--nodefault",
        "--nofirststartwizard",
        "--nolockcheck",
        "--nologo",
        "--norestore",
        f"-env:UserInstallation={profile_url}",
        f"--accept=socket,host=127.0.0.1,port={port};urp;StarOffice.ServiceManager",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    desktop = None
    doc = None
    try:
        if not wait_for_port(port, timeout=60.0):
            raise RuntimeError(f"LibreOffice UNO socket did not open on port {port}")

        local_ctx = uno.getComponentContext()
        resolver = local_ctx.ServiceManager.createInstanceWithContext(
            "com.sun.star.bridge.UnoUrlResolver", local_ctx
        )
        ctx = None
        for _ in range(40):
            try:
                ctx = resolver.resolve(
                    f"uno:socket,host=127.0.0.1,port={port};urp;StarOffice.ComponentContext"
                )
                break
            except Exception:
                time.sleep(0.25)
        if ctx is None:
            raise RuntimeError("Failed to connect to LibreOffice UNO context")

        smgr = ctx.ServiceManager
        desktop = smgr.createInstanceWithContext("com.sun.star.frame.Desktop", ctx)

        doc = desktop.loadComponentFromURL(
            file_url(xlsx_path),
            "_blank",
            0,
            (make_prop("Hidden", True), make_prop("ReadOnly", False)),
        )
        if doc is None:
            raise RuntimeError(f"Failed to load workbook: {xlsx_path}")

        sheets = doc.getSheets()
        ws_draw = sheets.getByName("Draw")
        grid_rng = ws_draw.getCellRangeByName("C4:AD31")
        scores_rng = ws_draw.getCellRangeByName("AH8:AH17")
        pred_cell = ws_draw.getCellRangeByName("AH5")

        # Initial full recalc to ensure cache is warmed
        doc.calculateAll()

        formula_errors = []
        if check_errors:
            for sname in sheets.getElementNames():
                ws = sheets.getByName(sname)
                cur = ws.createCursor()
                cur.gotoEndOfUsedArea(True)
                ra = cur.getRangeAddress()
                data = cur.getDataArray()
                for ri, row in enumerate(data):
                    for ci, val in enumerate(row):
                        if isinstance(val, str):
                            for tok in ERROR_TOKENS:
                                if tok in val:
                                    formula_errors.append({
                                        "sheet": sname,
                                        "row": ra.StartRow + ri + 1,
                                        "col": ra.StartColumn + ci + 1,
                                        "value": val,
                                    })
                                    if len(formula_errors) >= 20:
                                        break
                        if len(formula_errors) >= 20:
                            break
                    if len(formula_errors) >= 20:
                        break

        preds = []
        scores_all = []
        latencies_ms = []

        # Disable automatic recalc during write and trigger explicit calculate() per image
        # to measure true single-inference recalculation latency accurately.
        doc.enableAutomaticCalculation(False)
        for i in range(n_images):
            off = i * 784
            chunk = raw_pixels[off : off + 784]
            grid_data = tuple(
                tuple(float(chunk[y * 28 + x]) for x in range(28))
                for y in range(28)
            )
            grid_rng.setDataArray(grid_data)
            t0 = time.perf_counter()
            doc.calculate()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)

            s_data = scores_rng.getDataArray()
            scores_i = []
            for r in s_data:
                v = r[0]
                if not isinstance(v, (int, float)):
                    raise RuntimeError(
                        f"Non-numeric score cell on image {i}: {v!r}; formula_errors={formula_errors[:5]}"
                    )
                scores_i.append(float(v))
            scores_all.append(scores_i)
            pv = pred_cell.getValue()
            preds.append(int(round(pv)))

        resp = {
            "preds": preds,
            "scores": scores_all,
            "latencies_ms": latencies_ms,
            "formula_errors": formula_errors,
            "sheet_names": list(sheets.getElementNames()),
        }
        resp_path.write_text(json.dumps(resp), encoding="utf-8")
    finally:
        if doc is not None:
            try:
                doc.close(True)
            except Exception:
                pass
        if desktop is not None:
            try:
                desktop.terminate()
            except Exception:
                pass
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
'''


def eval_workbook_uno(
    xlsx_path: str | Path,
    images_uint8: np.ndarray,
    libreoffice_hint: str = "auto",
    check_errors: bool = True,
    port: int = 2002,
    timeout: int = 900,
) -> Dict[str, Any]:
    """Run live LibreOffice Calc recalculation on `images_uint8` via UNO."""
    lo = find_libreoffice(libreoffice_hint)
    if lo is None:
        raise RuntimeError(
            "LibreOffice not found. Install LibreOffice so soffice.exe and its bundled python.exe are available."
        )
    soffice_exe, lo_python = lo

    arr = np.asarray(images_uint8, dtype=np.uint8)
    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0, :, :]
    if arr.ndim != 3 or arr.shape[1:] != (28, 28):
        raise ValueError(f"Expected (N, 28, 28) uint8 array, got {arr.shape}")

    with tempfile.TemporaryDirectory(prefix="tinysheet_uno_") as td:
        td_path = Path(td)
        worker_py = td_path / "uno_worker.py"
        req_json = td_path / "req.json"
        resp_json = td_path / "resp.json"
        img_bin = td_path / "images.bin"
        profile_dir = td_path / "lo_profile"

        worker_py.write_text(_UNO_WORKER_CODE, encoding="utf-8")
        # Copy workbook into temp dir so Calc never locks or touches the shipped file.
        xlsx_copy = td_path / "workbook.xlsx"
        shutil.copy2(Path(xlsx_path).resolve(), xlsx_copy)
        img_bin.write_bytes(np.ascontiguousarray(arr).tobytes())
        req_json.write_text(
            json.dumps({
                "soffice_exe": str(soffice_exe),
                "xlsx_path": str(xlsx_copy.resolve()),
                "images_bin_path": str(img_bin),
                "n_images": int(len(arr)),
                "check_errors": bool(check_errors),
                "port": int(port),
                "profile_dir": str(profile_dir),
            }),
            encoding="utf-8",
        )

        proc = subprocess.run(
            [str(lo_python), str(worker_py), str(req_json), str(resp_json)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0 or not resp_json.exists():
            raise RuntimeError(
                f"LibreOffice UNO worker failed (rc={proc.returncode}):\n"
                f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
            )
        data = json.loads(resp_json.read_text(encoding="utf-8"))

    lat = np.asarray(data["latencies_ms"], dtype=np.float64)
    return {
        "preds": np.asarray(data["preds"], dtype=np.int64),
        "scores": np.asarray(data["scores"], dtype=np.float64),
        "latencies_ms": lat,
        "median_ms": float(np.median(lat)) if len(lat) else 0.0,
        "p95_ms": float(np.percentile(lat, 95)) if len(lat) else 0.0,
        "mean_ms": float(np.mean(lat)) if len(lat) else 0.0,
        "formula_errors": data["formula_errors"],
        "sheet_names": data["sheet_names"],
    }
