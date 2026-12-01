"""Zapis wyników: JSON, tabela CSV i Markdown, wykresy."""
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

COLUMNS = [
    ("wersja", "name"), ("P (MAC)", "P"), ("K (cechy)", "K"), ("takty/okno", "cycles"),
    ("czas [µs]", "time_us"), ("DSP", "dsp"), ("BRAM36", "bram36"), ("wagi [B]", "weight_bytes"),
    ("dokładność int8 [%]", "acc_int8_pct"), ("energia obl. [nJ]", "energy_nj"),
    ("zgodność z NumPy", "match"),
]


def windows(n):
    """Odmiana: 1 okno, 2–4 okna, 5 okien."""
    if n == 1:
        return "1 okno"
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return f"{n} okna"
    return f"{n} okien"


def _row(v):
    return {
        "name": v["name"], "P": v["P"], "K": v["K"], "cycles": v["cycles"],
        "time_us": f"{v['time_us']:.1f}",
        "dsp": v["synth"]["DSP"] if v.get("synth") else f"{v['dsp']} (szac.)",
        "bram36": v["synth"]["BRAM36"] if v.get("synth") else f"{v['bram36']:g} (szac.)",
        "weight_bytes": v["weight_bytes"], "acc_int8_pct": f"{100 * v['acc_int8']:.2f}",
        "energy_nj": f"{v['energy_nj']:.2f}",
        "match": f"{'TAK' if v['match'] else 'NIE'} ({windows(v['n_sim'])})",
    }


def write_tables(variants, outdir):
    rows = [_row(v) for v in variants]
    with open(os.path.join(outdir, "tabela_wynikow.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([c for c, _ in COLUMNS])
        w.writerows([[r[k] for _, k in COLUMNS] for r in rows])
    lines = ["| " + " | ".join(c for c, _ in COLUMNS) + " |",
             "|" + " --- |" * len(COLUMNS)]
    lines += ["| " + " | ".join(str(r[k]) for _, k in COLUMNS) + " |" for r in rows]
    md = "\n".join(lines) + "\n"
    with open(os.path.join(outdir, "tabela_wynikow.md"), "w") as f:
        f.write(md)
    return md


def write_json(results, outdir):
    with open(os.path.join(outdir, "wyniki.json"), "w") as f:
        json.dump(results, f, indent=1, ensure_ascii=False, default=float)


def plot_confusion(M, classes, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(M, cmap="Greens")
    ax.set_xticks(range(len(classes)), classes, rotation=40, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, M[i][j], ha="center", va="center",
                    color="white" if M[i][j] > max(map(max, M)) / 2 else "black")
    ax.set_xlabel("rozpoznana")
    ax.set_ylabel("prawdziwa")
    ax.set_title("Macierz pomyłek (int8, zbiór testowy)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_variants(variants, path):
    full_k = max(v["K"] for v in variants)
    w1 = sorted((v for v in variants if v["K"] == full_k), key=lambda v: v["P"])
    w2 = sorted((v for v in variants if v["P"] == 1), key=lambda v: v["K"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))

    a.plot([v["P"] for v in w1], [v["cycles"] for v in w1], "o-", color="tab:blue")
    a.set_xscale("log", base=2)
    a.set_yscale("log")
    a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_xlabel("P (jednostki MAC)")
    a.set_ylabel("takty na okno", color="tab:blue")
    a.set_title("W1: takty i pamięć a liczba MAC-ów")
    a2 = a.twinx()
    a2.plot([v["P"] for v in w1], [v["synth"]["BRAM36"] if v.get("synth") else v["bram36"] for v in w1],
            "s--", color="tab:orange")
    a2.set_ylabel("BRAM36", color="tab:orange")

    b.plot([v["energy_nj"] for v in w2], [100 * v["acc_int8"] for v in w2], "o-")
    for v in w2:
        b.annotate(f"K={v['K']}", (v["energy_nj"], 100 * v["acc_int8"]),
                   textcoords="offset points", xytext=(6, -12))
    b.set_xscale("log", base=2)
    b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    b.margins(x=0.15)
    b.set_xlabel("energia obliczeń na decyzję [nJ]")
    b.set_ylabel("dokładność int8 [%]")
    b.set_title("W2: dokładność a energia (liczba cech K)")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
