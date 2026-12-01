"""Uruchamia cały eksperyment i zapisuje wyniki do katalogu results/.

Przykłady:
    python scripts/run_all.py                    # pełny przebieg na UCI HAR
    python scripts/run_all.py --synth            # + Verilog i synteza w Yosys
    python scripts/run_all.py --data synthetic --n-sim-w0 2 --n-sim-w1 1 --n-sim-w2 3   # szybki test
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from har.pipeline import Config, run  # noqa: E402


def ints(text):
    return tuple(int(t) for t in text.split(","))


def main():
    d = Config()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", choices=["uci", "synthetic"], default=d.data)
    p.add_argument("--data-dir", default=d.data_dir)
    p.add_argument("--out", default=d.out)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--n-sim-w0", type=int, default=d.n_sim_w0)
    p.add_argument("--p-list", type=ints, default=d.p_list, help="np. 4,16,64")
    p.add_argument("--n-sim-w1", type=int, default=d.n_sim_w1)
    p.add_argument("--k-list", type=ints, default=d.k_list, help="np. 256,128,64,32")
    p.add_argument("--n-sim-w2", type=int, default=d.n_sim_w2)
    p.add_argument("--f-clk-mhz", type=float, default=d.f_clk_mhz)
    p.add_argument("--synth", action="store_true", help="Verilog + synteza w Yosys")
    p.add_argument("--synth-p", type=ints, default=d.synth_p)
    a = p.parse_args()
    run(Config(**{k.replace("-", "_"): v for k, v in vars(a).items()}))


if __name__ == "__main__":
    main()
