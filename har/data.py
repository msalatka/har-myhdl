"""Zbiór UCI HAR: pobranie i wczytanie (oraz dane syntetyczne do testów)."""
import glob
import io
import os
import urllib.request
import zipfile
from dataclasses import dataclass

import numpy as np

UCI_URL = ("https://archive.ics.uci.edu/static/public/240/"
           "human+activity+recognition+using+smartphones.zip")
CLASSES = ["chodzenie", "schody w górę", "schody w dół", "siedzenie", "stanie", "leżenie"]


@dataclass
class Dataset:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    source: str


def _extract(zip_bytes, dest):
    """Rozpakowuje archiwum; archiwum z UCI ma w środku drugi zip."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        z.extractall(dest)
    for inner in glob.glob(os.path.join(dest, "**", "*.zip"), recursive=True):
        with open(inner, "rb") as f:
            data = f.read()
        os.remove(inner)
        _extract(data, os.path.dirname(inner))


def load_uci_har(root="data"):
    """Pobiera zbiór (przy pierwszym uruchomieniu) i zwraca podział z UCI: 21 osób / 9 osób."""
    pattern = os.path.join(root, "**", "train", "X_train.txt")
    hits = glob.glob(pattern, recursive=True)
    if not hits:
        os.makedirs(root, exist_ok=True)
        print("Pobieram zbiór UCI HAR ...")
        with urllib.request.urlopen(UCI_URL) as r:
            _extract(r.read(), root)
        hits = glob.glob(pattern, recursive=True)
    base = os.path.dirname(os.path.dirname(hits[0]))

    def part(name):
        X = np.loadtxt(os.path.join(base, name, f"X_{name}.txt"))
        y = np.loadtxt(os.path.join(base, name, f"y_{name}.txt")).astype(int) - 1  # 1..6 -> 0..5
        return X, y

    X_tr, y_tr = part("train")
    X_te, y_te = part("test")
    return Dataset(X_tr, y_tr, X_te, y_te, "uci")


def synthetic_har(n_train=1200, n_test=400, k=561, noise=0.35, seed=0):
    """Sztuczne dane o kształcie UCI HAR — tylko do testów bez internetu."""
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-0.6, 0.6, size=(len(CLASSES), k))

    def make(n):
        y = rng.integers(0, len(CLASSES), n)
        X = np.clip(centers[y] + rng.normal(0, noise, size=(n, k)), -1, 1)
        return X, y

    X_tr, y_tr = make(n_train)
    X_te, y_te = make(n_test)
    return Dataset(X_tr, y_tr, X_te, y_te, "synthetic")


def load(source="uci", **kw):
    if source == "uci":
        return load_uci_har(**kw)
    if source == "synthetic":
        return synthetic_har(**kw)
    raise ValueError(f"nieznane źródło danych: {source}")
