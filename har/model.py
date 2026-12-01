"""Sieć MLP K → 64 → 6: trening (float), kwantyzacja int8 i model wzorcowy w NumPy.

Model wzorcowy ``forward_int`` liczy dokładnie tak jak układ w ``har.hw``:

    acc1  = x_q · W1_q + b1_q                       (int32)
    h_q   = clip((acc1 + 2^(SH-1)) >> SH, 0, 127)   (ReLU + przeskalowanie przesunięciem)
    acc2  = h_q · W2_q + b2_q                       (int32)
    klasa = argmax(acc2)                            (pierwsze maksimum)
"""
from dataclasses import dataclass

import numpy as np
from sklearn.feature_selection import f_classif
from sklearn.neural_network import MLPClassifier


@dataclass
class QuantizedMLP:
    """Sieć po kwantyzacji. W1: (K, H), W2: (H, C) — int8; b1, b2 — int32."""
    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray
    SH: int

    @property
    def K(self):
        return self.W1.shape[0]

    @property
    def H(self):
        return self.W1.shape[1]

    @property
    def C(self):
        return self.W2.shape[1]


# ------------------------------------------------------------------ float
def train_mlp(X, y, hidden=64, seed=0, max_iter=300):
    clf = MLPClassifier(hidden_layer_sizes=(hidden,), activation="relu", solver="adam",
                        alpha=1e-4, batch_size=64, learning_rate_init=1e-3, max_iter=max_iter,
                        early_stopping=True, validation_fraction=0.1, n_iter_no_change=15,
                        random_state=seed)
    clf.fit(X, y)
    return clf


def select_features(X, y, k):
    """Indeksy k cech o największej statystyce F (ANOVA), rosnąco."""
    if k >= X.shape[1]:
        return np.arange(X.shape[1])
    F, _ = f_classif(X, y)
    return np.sort(np.argsort(-np.nan_to_num(F))[:k])


# ------------------------------------------------------------------ int8
def quant_input(X):
    """Cechy UCI HAR leżą w [-1, 1] -> int8 ze skalą 1/127."""
    return np.clip(np.round(X * 127), -127, 127).astype(np.int64)


def _quant_symmetric(W):
    scale = np.max(np.abs(W)) / 127.0
    return np.clip(np.round(W / scale), -127, 127).astype(np.int64), scale


def requant(acc, sh):
    return np.clip((acc + (1 << (sh - 1))) >> sh, 0, 127)


def forward_int(q, Xq, return_all=False):
    acc1 = Xq @ q.W1 + q.b1
    h = requant(acc1, q.SH)
    acc2 = h @ q.W2 + q.b2
    pred = np.argmax(acc2, axis=1)
    return (pred, acc1, h, acc2) if return_all else pred


def quantize(clf, X_cal, y_cal):
    """Kwantyzacja po treningu.

    Wagi int8 (symetrycznie, jedna skala na warstwę), biasy int32 w skali iloczynu,
    warstwa ukryta przeskalowana przesunięciem o SH bitów. SH wybieramy na zbiorze
    kalibracyjnym spośród dwóch wartości najbliższych zakresowi akumulatora.
    """
    (W1, W2), (b1, b2) = clf.coefs_, clf.intercepts_
    sx = 1.0 / 127
    W1q, s1 = _quant_symmetric(W1)
    W2q, s2 = _quant_symmetric(W2)
    b1q = np.round(b1 / (sx * s1)).astype(np.int64)
    Xq = quant_input(X_cal)
    acc_max = max(1, int((Xq @ W1q + b1q).max()))
    sh_hi = max(1, int(np.ceil(np.log2(acc_max / 127.0))))

    best = None
    for sh in sorted({max(1, sh_hi - 1), sh_hi}):
        b2q = np.round(b2 / (sx * s1 * 2 ** sh * s2)).astype(np.int64)
        q = QuantizedMLP(W1q, b1q, W2q, b2q, int(sh))
        acc = float(np.mean(forward_int(q, Xq) == y_cal))
        if best is None or acc > best[0]:
            best = (acc, q)
    q = best[1]

    _, a1, _, a2 = forward_int(q, Xq, return_all=True)
    peak = max(np.abs(a1).max(), np.abs(a2).max(), np.abs(q.b1).max(), np.abs(q.b2).max())
    if peak >= 2 ** 31:
        raise OverflowError("akumulator nie mieści się w int32")
    return q


# ------------------------------------------------------------------ ocena
def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def confusion(y_true, y_pred, n=6):
    M = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        M[t, p] += 1
    return M
