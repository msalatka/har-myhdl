# HAR: sieć neuronowa jako układ cyfrowy w MyHDL

Rozpoznawanie aktywności człowieka (chodzenie, schody w górę, schody w dół, siedzenie, stanie, leżenie)
z sygnałów smartfona. Sieć MLP 561 → 64 → 6 jest kwantyzowana do int8 i zbudowana jako układ cyfrowy
w [MyHDL](https://github.com/myhdl/myhdl). Układ sprawdzamy w symulacji: jego wyniki muszą być
identyczne bit w bit z modelem wzorcowym w NumPy. Opcjonalnie generujemy Verilog i robimy syntezę w Yosys.

Projekt z przedmiotu ESL (Embedded ML), temat 12, rok 2026/2027.
AGH University of Krakow · Jurek, Książek, Surówka.

- **Notatnik w Colabie:** [otwórz](https://colab.research.google.com/drive/1zr9OJOeB5OggMHa4xi-P9h1xO7qTa0wt?usp=sharing)
- **Sprawozdanie:** [`docs/Sprawozdanie_HAR_MLP_MyHDL.docx`](docs/Sprawozdanie_HAR_MLP_MyHDL.docx)
- **Prezentacja z wynikami:** [`docs/Prezentacja_wyniki.pptx`](docs/Prezentacja_wyniki.pptx)
  (plan projektu: [`docs/Prezentacja_plan.pptx`](docs/Prezentacja_plan.pptx))
- **Gotowe wyniki:** katalog [`results/`](results/) — tabela, wykresy, wygenerowany Verilog i raporty syntezy

## Wyniki (UCI HAR, 2947 okien testowych)

| | Wynik |
| --- | --- |
| Dokładność float | 94,91 % |
| Dokładność int8 | 95,05 % |
| Te same decyzje float i int8 | 99,80 % okien |
| Najczęstsza pomyłka | siedzenie ↔ stanie (53 % błędów) |

Wszystkie zasymulowane okna dały w układzie te same klasy co model NumPy.

Wszystkie wersje (takty z symulacji, czas przy zegarze 100 MHz; DSP i BRAM bez dopisku „szac.” z syntezy w Yosys, pozostałe wyliczone):

| wersja | P (MAC) | K (cechy) | takty na okno | czas [µs] | DSP | BRAM36 | wagi [B] | dokładność int8 [%] | energia obl. [nJ] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **W0** | 1 | 561 | 37 135 | 371,4 | 1 | 10 | 36 288 | 95,05 | 10,89 |
| W1 | 4 | 561 | 9 743 | 97,4 | 4 (szac.) | 10,5 (szac.) | 36 288 | 95,05 | 10,89 |
| W1 | 16 | 561 | 2 895 | 29,0 | 16 | 16,5 | 36 288 | 95,05 | 10,89 |
| W1 | 64 | 561 | 1 200 | 12,0 | 64 (szac.) | 32,5 (szac.) | 36 288 | 95,05 | 10,89 |
| W2 | 1 | 256 | 17 310 | 173,1 | 1 (szac.) | 5 (szac.) | 16 768 | 91,11 | 5,03 |
| **W2** | 1 | 128 | 8 990 | 89,9 | 1 (szac.) | 3 (szac.) | 8 576 | 90,91 | 2,57 |
| W2 | 1 | 64 | 4 830 | 48,3 | 1 (szac.) | 1,5 (szac.) | 4 480 | 87,51 | 1,34 |
| W2 | 1 | 32 | 2 750 | 27,5 | 1 (szac.) | 1 (szac.) | 2 432 | 84,05 | 0,73 |

W0 to wersja podstawowa, W1 ma więcej jednostek MAC, W2 mniej cech na wejściu. Pogrubione: wersje polecane
(W0, gdy liczy się dokładność; W2 ze 128 cechami, gdy liczy się energia i pamięć).

![Wykresy wersji](results/wykresy_wariantow.png)

![Macierz pomyłek](results/macierz_pomylek.png)

Uruchomienie `scripts/run_all.py --synth` odtwarza wszystkie pliki w `results/`.

## Jak uruchomić

**Google Colab:** *Plik → Otwórz notatnik → GitHub*, wklej adres tego repozytorium i otwórz
`notebooks/HAR_colab.ipynb`. W pierwszej komórce wpisz adres repozytorium (`REPO_URL`)
i wybierz *Środowisko wykonawcze → Uruchom wszystko*.

**Lokalnie:**

```bash
pip install -r requirements.txt
python scripts/run_all.py            # dane, trening, symulacje W0/W1/W2, wyniki w results/
python scripts/run_all.py --synth    # + Verilog i synteza (wymaga programu yosys)
pytest                               # testy zgodności układu z modelem NumPy
```

Szybki test bez internetu (dane syntetyczne):

```bash
python scripts/run_all.py --data synthetic --n-sim-w0 2 --n-sim-w1 1 --n-sim-w2 3
```

Zbiór UCI HAR (ok. 60 MB) pobiera się automatycznie do `data/` przy pierwszym uruchomieniu.
Pełny przebieg z syntezą trwa w Colabie ok. 4–5 minut, najdłużej trwają symulacje.

## Struktura

```
docs/          sprawozdanie i prezentacje
results/       wyniki pełnego przebiegu (tabela, wykresy, Verilog, raporty syntezy)
har/
  data.py      pobranie i wczytanie UCI HAR (+ dane syntetyczne do testów)
  model.py     sieć MLP, kwantyzacja int8, model wzorcowy forward_int
  hw.py        układ w MyHDL: jednostka MAC (mac_lane) i sterownik (har_core)
  sim.py       testbench: ładowanie wag, podawanie okien, liczenie taktów
  synth.py     konwersja do Verilogu i synteza w Yosys
  metrics.py   szacunki zasobów i energii
  report.py    tabele, JSON, wykresy
  pipeline.py  cały eksperyment krok po kroku
scripts/run_all.py         uruchomienie z wiersza poleceń
notebooks/HAR_colab.ipynb  ten sam eksperyment w Colabie
tests/test_hw.py           zgodność bit w bit i liczba taktów
```

## Jak działa układ

- **Kwantyzacja.** Wejścia: cecha × 127 → int8. Wagi: int8, jedna skala na warstwę. Biasy: int32.
  Warstwa ukryta: ReLU i przeskalowanie samym przesunięciem bitowym o `SH` bitów, bez mnożenia.
  Wyjście: klasa o największej sumie (argmax).
- **Jednostki MAC.** `P` jednostek liczy równolegle. Jednostka `p` liczy neurony `p, p+P, p+2P, ...`.
  Każda ma własną pamięć wag obu warstw, ułożonych w kolejności odczytu, więc adres to licznik.
  Na jednostkę przypada jedno mnożenie 8 × 8 bitów.
- **Sterownik.** Automat stanów: wczytanie okna → warstwa 1 (grupy po P neuronów) → warstwa 2 → argmax.
- **Liczba taktów:** `T = K + G1·(K + 4) + G2·(H + 4) + C`, gdzie `G1 = H/P`, `G2 = ⌈C/P⌉`, `H = 64`, `C = 6`.

## Ograniczenia

- Energia to szacunek samych obliczeń: liczba MAC × (0,2 pJ + 0,1 pJ), według wartości dla technologii 45 nm
  (Horowitz, ISSCC 2014). Nie obejmuje odczytów pamięci ani poboru w spoczynku.
- Czas w µs zakłada zegar 100 MHz.
- Symulowana jest część okien testowych (symulacja w Pythonie jest wolna). Dokładność na wszystkich
  oknach liczy model NumPy, który liczy identycznie jak układ.
- Zasoby z Yosys są orientacyjne; dokładne liczby i moc daje Vivado.
- Układ nie był uruchamiany na fizycznej płytce FPGA: weryfikacja to symulacja i synteza.
- Nie zrobiono: pomiaru mocy i maksymalnej częstotliwości zegara (wymaga Vivado) ani wersji ze splotem 1D
  na surowym sygnale (W3).

## Źródła

- D. Anguita i in., *A Public Domain Dataset for Human Activity Recognition Using Smartphones*, ESANN 2013;
  [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).
- M. Horowitz, *Computing's Energy Problem (and what we can do about it)*, ISSCC 2014,
  [doi:10.1109/ISSCC.2014.6757323](https://doi.org/10.1109/ISSCC.2014.6757323).
