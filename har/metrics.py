"""Szacunki zasobów FPGA i energii obliczeń (bez syntezy)."""
import math

from .hw import expected_cycles, geometry

# Horowitz, "Computing's Energy Problem", ISSCC 2014 (technologia 45 nm)
E_MUL8_PJ = 0.2     # mnożenie 8-bit
E_ADD32_PJ = 0.1    # dodawanie 32-bit


def macs(K, H=64, C=6):
    """Liczba operacji mnóż-dodaj na jedno okno."""
    return K * H + H * C


def bram18_blocks(depth, width=8):
    """Bloki BRAM18 dla pamięci 8-bitowej (konfiguracja 2K × 9).
    Pamięci płytsze niż 128 słów trafiają do LUTRAM."""
    if depth < 128:
        return 0
    return math.ceil(depth / 2048) * math.ceil(width / 9)


def estimate(P, K, H=64, C=6, f_clk_mhz=100):
    """Szacunek dla wersji z P jednostkami MAC i K cechami."""
    geo = geometry(P, K, H, C)
    bram18 = P * bram18_blocks(geo["depth"]) + bram18_blocks(K)
    n_mac = macs(K, H, C)
    cycles = expected_cycles(P, K, H, C)
    return dict(
        cycles=cycles,
        time_us=cycles / f_clk_mhz,
        dsp=P,
        bram36=bram18 / 2,
        weight_bytes=K * H + H * C,
        macs=n_mac,
        energy_nj=n_mac * (E_MUL8_PJ + E_ADD32_PJ) / 1000.0,
    )
