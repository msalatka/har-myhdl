"""Konwersja do Verilogu (MyHDL) i synteza w Yosys na rodzinę Xilinx 7-series."""
import os
import re
import shutil
import subprocess

from .hw import har_core
from .sim import core_ports, make_ports

FF_CELLS = ("FDRE", "FDSE", "FDCE", "FDPE")


def convert_verilog(P, K, SH, outdir="verilog", H=64, C=6):
    """Zapisuje ``har_core_P{P}_K{K}.v`` i zwraca ścieżkę do pliku."""
    os.makedirs(outdir, exist_ok=True)
    name = f"har_core_P{P}_K{K}"
    core = har_core(*core_ports(make_ports(P, K, H, C)), P=P, K=K, H=H, C=C, SH=SH)
    core.convert(hdl="Verilog", path=outdir, name=name)
    return os.path.join(outdir, name + ".v")


def yosys_available():
    return shutil.which("yosys") is not None


def parse_stat(text):
    """Liczniki komórek z raportu ``stat`` (oba formaty: "NAZWA liczba" i "liczba NAZWA")."""
    cells = {m.group(1): int(m.group(2))
             for m in re.finditer(r"^\s+([A-Z]\w+)\s+(\d+)\s*$", text, re.M)}
    cells.update({m.group(2): int(m.group(1))
                  for m in re.finditer(r"^\s+(\d+)\s+([A-Z]\w+)\s*$", text, re.M)})
    return cells


def summarize(cells):
    ramb36, ramb18 = cells.get("RAMB36E1", 0), cells.get("RAMB18E1", 0)
    return dict(
        LUT=sum(v for k, v in cells.items() if re.fullmatch(r"LUT\d", k)),
        LUTRAM=sum(v for k, v in cells.items() if k.startswith("RAM") and not k.startswith("RAMB")),
        FF=sum(cells.get(k, 0) for k in FF_CELLS),
        DSP=cells.get("DSP48E1", 0),
        RAMB36=ramb36,
        RAMB18=ramb18,
        BRAM36=ramb36 + ramb18 / 2,
    )


def run_yosys(verilog_path, timeout=1800):
    """Synteza ``synth_xilinx``. Zwraca podsumowanie zasobów i pełne liczniki komórek."""
    top = os.path.splitext(os.path.basename(verilog_path))[0]
    stat_path = os.path.splitext(verilog_path)[0] + "_stat.txt"
    script = f"read_verilog {verilog_path}; synth_xilinx -top {top} -flatten; tee -o {stat_path} stat"
    r = subprocess.run(["yosys", "-q", "-p", script], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout)[-2000:])
    with open(stat_path) as f:
        cells = parse_stat(f.read())
    return dict(summarize(cells), cells=cells)
