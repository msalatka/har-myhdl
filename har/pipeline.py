"""Cały eksperyment krok po kroku: dane → sieć → int8 → W0 / W1 / W2 → synteza → wyniki."""
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from . import data, metrics, model, report, sim, synth


@dataclass
class Config:
    data: str = "uci"                       # "uci" albo "synthetic" (test bez internetu)
    data_dir: str = "data"
    out: str = "results"
    seed: int = 0
    n_sim_w0: int = 20                      # okna symulowane dla W0 (1 okno ≈ 37 tys. taktów)
    p_list: tuple = (4, 16, 64)             # W1: liczba jednostek MAC
    n_sim_w1: int = 5
    k_list: tuple = (256, 128, 64, 32)      # W2: liczba cech
    n_sim_w2: int = 30
    f_clk_mhz: float = 100.0                # założony zegar, tylko do przeliczenia na µs
    synth: bool = False                     # konwersja do Verilogu + Yosys
    synth_p: tuple = (1, 16)


@dataclass
class Baseline:
    ds: data.Dataset
    clf: object
    q: model.QuantizedMLP
    acc_float: float
    acc_int8: float
    agree: float
    confusion: np.ndarray = field(repr=False)


def load_data(cfg):
    if cfg.data == "uci":
        return data.load_uci_har(cfg.data_dir)
    return data.synthetic_har(seed=cfg.seed)


def train_baseline(cfg, ds):
    """Sieć float na wszystkich 561 cechach i jej wersja int8."""
    clf = model.train_mlp(ds.X_train, ds.y_train, seed=cfg.seed)
    q = model.quantize(clf, ds.X_train, ds.y_train)
    pred_float = clf.predict(ds.X_test)
    pred_int = model.forward_int(q, model.quant_input(ds.X_test))
    return Baseline(ds, clf, q,
                    acc_float=model.accuracy(ds.y_test, pred_float),
                    acc_int8=model.accuracy(ds.y_test, pred_int),
                    agree=model.accuracy(pred_float, pred_int),
                    confusion=model.confusion(ds.y_test, pred_int))


def run_variant(name, q, X_test, y_test, P, n_sim, cfg, acc_float=None):
    """Dokładność z modelu NumPy (wszystkie okna) + symulacja n_sim okien w MyHDL."""
    Xq = model.quant_input(X_test)
    ref = model.forward_int(q, Xq)
    t0 = time.time()
    preds, cycles, load_cycles = sim.simulate(q, Xq[:n_sim], P=P)
    v = dict(name=name, P=P, K=q.K, SH=q.SH, n_sim=n_sim,
             match=bool(np.array_equal(np.array(preds), ref[:n_sim])),
             load_cycles=load_cycles, acc_int8=model.accuracy(y_test, ref),
             sim_seconds=round(time.time() - t0, 1))
    if acc_float is not None:
        v["acc_float"] = acc_float
    v.update(metrics.estimate(P, q.K, q.H, q.C, cfg.f_clk_mhz))
    v["cycles_formula"] = v["cycles"]
    v["cycles"] = int(max(cycles))
    print(f"{name:12s} P={P:2d} K={q.K:3d}: zgodność z NumPy {'TAK' if v['match'] else 'NIE'} "
          f"({report.windows(n_sim)}), takty {v['cycles']} (wzór {v['cycles_formula']}), "
          f"dokładność {100 * v['acc_int8']:.2f} %, {v['sim_seconds']} s")
    return v


def run_w0(cfg, base):
    ds = base.ds
    return [run_variant("W0", base.q, ds.X_test, ds.y_test, 1, cfg.n_sim_w0, cfg, base.acc_float)]


def run_w1(cfg, base):
    ds = base.ds
    return [run_variant(f"W1 (P={P})", base.q, ds.X_test, ds.y_test, P, cfg.n_sim_w1, cfg, base.acc_float)
            for P in cfg.p_list]


def run_w2(cfg, base):
    ds, out = base.ds, []
    for K in cfg.k_list:
        idx = model.select_features(ds.X_train, ds.y_train, K)
        clf = model.train_mlp(ds.X_train[:, idx], ds.y_train, seed=cfg.seed)
        q = model.quantize(clf, ds.X_train[:, idx], ds.y_train)
        acc_f = model.accuracy(ds.y_test, clf.predict(ds.X_test[:, idx]))
        v = run_variant(f"W2 (K={K})", q, ds.X_test[:, idx], ds.y_test, 1, cfg.n_sim_w2, cfg, acc_f)
        v["features"] = idx.tolist()
        out.append(v)
    return out


def synthesize(cfg, base, variants):
    """Verilog + Yosys dla wersji z pełnym zestawem cech i P z ``cfg.synth_p``."""
    vdir = os.path.join(cfg.out, "verilog")
    have_yosys = synth.yosys_available()
    if not have_yosys:
        print("Brak programu yosys: tylko konwersja do Verilogu.")
    for v in variants:
        if v["K"] != base.q.K or v["P"] not in cfg.synth_p:
            continue
        try:
            path = synth.convert_verilog(v["P"], v["K"], v["SH"], outdir=vdir)
            v["verilog"] = os.path.relpath(path, cfg.out)
            if have_yosys:
                v["synth"] = synth.run_yosys(path)
                s = v["synth"]
                print(f"{v['name']:12s} synteza: LUT {s['LUT']}, LUTRAM {s['LUTRAM']}, FF {s['FF']}, "
                      f"DSP {s['DSP']}, BRAM36 {s['BRAM36']:g}")
        except Exception as e:  # wyniki symulacji są ważne niezależnie od syntezy
            v["synth_error"] = f"{type(e).__name__}: {e}"
            print(f"{v['name']}: {v['synth_error']}")


def save(cfg, base, variants):
    os.makedirs(cfg.out, exist_ok=True)
    results = dict(
        config=asdict(cfg), data=base.ds.source,
        n_train=int(len(base.ds.y_train)), n_test=int(len(base.ds.y_test)),
        acc_float=base.acc_float, acc_int8=base.acc_int8, agree_float_int8=base.agree,
        SH=base.q.SH, classes=data.CLASSES, confusion=base.confusion.tolist(),
        variants=variants)
    report.write_json(results, cfg.out)
    md = report.write_tables(variants, cfg.out)
    report.plot_confusion(base.confusion.tolist(), data.CLASSES, os.path.join(cfg.out, "macierz_pomylek.png"))
    report.plot_variants(variants, os.path.join(cfg.out, "wykresy_wariantow.png"))
    return results, md


def run(cfg):
    t0 = time.time()
    ds = load_data(cfg)
    print(f"Dane: {ds.source}, uczące {ds.X_train.shape}, testowe {ds.X_test.shape}")
    base = train_baseline(cfg, ds)
    print(f"Dokładność: float {100 * base.acc_float:.2f} %, int8 {100 * base.acc_int8:.2f} %, "
          f"te same decyzje {100 * base.agree:.2f} %, SH = {base.q.SH}")
    variants = run_w0(cfg, base) + run_w1(cfg, base) + run_w2(cfg, base)
    if cfg.synth:
        synthesize(cfg, base, variants)
    results, md = save(cfg, base, variants)
    print("\n" + md)
    print(f"Gotowe w {time.time() - t0:.0f} s, wyniki w katalogu {cfg.out}/")
    return results
