"""Układ w MyHDL musi liczyć dokładnie tak jak model wzorcowy w NumPy."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from har import data, hw, metrics, model, sim, synth  # noqa: E402


@pytest.fixture(scope="module")
def small_net():
    """Mała sieć (32 cechy) na danych syntetycznych z szumem, żeby zdarzały się pomyłki."""
    ds = data.synthetic_har(n_train=600, n_test=200, k=32, noise=1.2, seed=3)
    clf = model.train_mlp(ds.X_train, ds.y_train)
    q = model.quantize(clf, ds.X_train, ds.y_train)
    Xq = model.quant_input(ds.X_test)
    return q, Xq, model.forward_int(q, Xq)


@pytest.mark.parametrize("P", [1, 4, 8, 64])
def test_bit_exact_and_cycles(small_net, P):
    q, Xq, ref = small_net
    n = 15
    preds, cycles, _ = sim.simulate(q, Xq[:n], P=P)
    assert preds == list(ref[:n])
    assert set(cycles) == {hw.expected_cycles(P, q.K)}


def test_requant_matches_relu_and_clip():
    acc = np.array([-5000, -1, 0, 1023, 1024, 10 ** 6])
    assert model.requant(acc, 11).tolist() == [0, 0, 0, 0, 1, 127]


def test_cycles_formula_uci():
    assert hw.expected_cycles(1, 561) == 37135
    assert metrics.macs(561) == 36288


def test_verilog_conversion(small_net, tmp_path):
    q, _, _ = small_net
    try:
        path = synth.convert_verilog(1, q.K, q.SH, outdir=str(tmp_path))
    except NotImplementedError:
        pytest.skip("konwersja niedostępna w tym środowisku")
    assert os.path.getsize(path) > 1000
