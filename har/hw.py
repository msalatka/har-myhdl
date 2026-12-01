"""Układ sprzętowy sieci MLP (K → 64 → 6) w MyHDL.

Budowa
------
* ``mac_lane`` — jedna jednostka MAC z własną pamięcią wag i biasów.
  Jednostka ``p`` liczy neurony ``p, p + P, p + 2P, ...`` warstwy ukrytej
  oraz wyjścia ``p, p + P, ...`` warstwy wyjściowej. Wagi obu warstw leżą
  w jednej pamięci, kolejno, w takiej kolejności, w jakiej są czytane,
  więc adres to zwykły licznik (bez mnożenia).
* ``har_core`` — sterownik (automat stanów), pamięć wejść ``xmem``,
  pamięć warstwy ukrytej ``hmem``, rejestry wyników i wybór klasy (argmax).

Interfejs
---------
* Ładowanie wag (raz, przed pracą): ``we``, ``wsel`` (0 = waga, 1 = bias),
  ``wlane`` (numer jednostki), ``waddr``, ``wdata``.
* Okno wejściowe: ``x_valid`` / ``x_data`` — K liczb int8, jedna na takt.
* Wynik: ``done`` = 1 przez jeden takt, ``cls`` = numer klasy.

Arytmetyka jest identyczna z ``har.model.forward_int``.
"""
import math

from myhdl import Signal, always, block, enum, instances, intbv

INT32_MIN, INT32_MAX = -2 ** 31, 2 ** 31
WSEL_WEIGHT, WSEL_BIAS = 0, 1


def geometry(P, K, H=64, C=6):
    """Rozmiary wynikające z liczby jednostek MAC (P) i liczby cech (K)."""
    if H % P:
        raise ValueError("P musi dzielić H")
    G1 = H // P              # grupy neuronów warstwy ukrytej na jednostkę
    G2 = math.ceil(C / P)    # grupy wyjść na jednostkę
    D1 = G1 * K              # wagi warstwy 1 w jednej jednostce
    D2 = G2 * H              # wagi warstwy 2 w jednej jednostce
    return dict(P=P, K=K, H=H, C=C, G1=G1, G2=G2, D1=D1, D2=D2,
                depth=D1 + D2, bias_depth=G1 + G2)


@block
def mac_lane(clk, we, wsel, wlane, waddr, wdata, ra, ba, clr, en, xin, acc,
             lane_id, depth, bias_depth):
    """Jednostka MAC: acc = bias, potem acc += xin * waga (1 mnożenie na takt)."""
    wmem = [Signal(intbv(0, min=-128, max=128)) for _ in range(depth)]
    bmem = [Signal(intbv(0, min=INT32_MIN, max=INT32_MAX)) for _ in range(bias_depth)]
    w_rd = Signal(intbv(0, min=-128, max=128))
    b_rd = Signal(intbv(0, min=INT32_MIN, max=INT32_MAX))
    clr_d = Signal(bool(0))
    en_d = Signal(bool(0))

    @always(clk.posedge)
    def weight_ram():
        if we and wsel == WSEL_WEIGHT and wlane == lane_id:
            wmem[int(waddr)].next = wdata
        w_rd.next = wmem[int(ra)]

    @always(clk.posedge)
    def bias_ram():
        if we and wsel == WSEL_BIAS and wlane == lane_id:
            bmem[int(waddr)].next = wdata
        b_rd.next = bmem[int(ba)]

    @always(clk.posedge)
    def mac():
        # odczyt z pamięci trwa 1 takt, więc sterowanie też opóźniamy o 1 takt
        clr_d.next = clr
        en_d.next = en
        if clr_d:
            acc.next = b_rd
        elif en_d:
            acc.next = acc + xin * w_rd

    return instances()


@block
def har_core(clk, reset, we, wsel, wlane, waddr, wdata, x_valid, x_data, done, cls,
             P=1, K=561, H=64, C=6, SH=11):
    """Cały układ: P jednostek MAC + sterownik."""
    g = geometry(P, K, H, C)
    G1, G2, depth, bias_depth = g["G1"], g["G2"], g["depth"], g["bias_depth"]
    RND = 1 << (SH - 1)
    N = max(K, H)

    t_state = enum("IDLE", "L1_CLR", "L1_MAC", "L1_WAIT", "L1_STORE",
                   "L2_CLR", "L2_MAC", "L2_WAIT", "L2_STORE", "ARGMAX")
    state = Signal(t_state.IDLE)

    xmem = [Signal(intbv(0, min=-128, max=128)) for _ in range(K)]
    hmem = [Signal(intbv(0, min=-128, max=128)) for _ in range(H)]
    logits = [Signal(intbv(0, min=INT32_MIN, max=INT32_MAX)) for _ in range(C)]

    xcnt = Signal(intbv(0, min=0, max=K + 1))         # licznik wczytanych wejść
    cnt = Signal(intbv(0, min=0, max=N + 1))          # indeks wejścia w grupie
    grp = Signal(intbv(0, min=0, max=max(G1, G2) + 1))
    stall = Signal(intbv(0, min=0, max=3))
    waddr_next = Signal(intbv(0, min=0, max=depth + 1))       # następny adres wagi
    baddr_next = Signal(intbv(0, min=0, max=bias_depth + 1))  # następny adres biasu
    best_val = Signal(intbv(0, min=INT32_MIN, max=INT32_MAX))
    best_idx = Signal(intbv(0, min=0, max=C + 1))

    ra = Signal(intbv(0, min=0, max=depth + 1))
    ba = Signal(intbv(0, min=0, max=bias_depth + 1))
    oaddr = Signal(intbv(0, min=0, max=N + 1))        # indeks wejścia dla MAC-ów
    layer2 = Signal(bool(0))
    clr = Signal(bool(0))
    en = Signal(bool(0))
    xin = Signal(intbv(0, min=-128, max=128))
    accs = [Signal(intbv(0, min=INT32_MIN, max=INT32_MAX)) for _ in range(P)]

    lanes = []
    for p in range(P):
        lanes.append(mac_lane(clk, we, wsel, wlane, waddr, wdata, ra, ba, clr, en, xin, accs[p],
                              p, depth, bias_depth))

    @always(clk.posedge)
    def operand():
        """Wejście rozsyłane do wszystkich jednostek: x (warstwa 1) albo h (warstwa 2)."""
        if layer2:
            if oaddr < H:
                xin.next = hmem[int(oaddr)]
        else:
            if oaddr < K:
                xin.next = xmem[int(oaddr)]

    @always(clk.posedge)
    def ctrl():
        v = 0
        bv = 0
        bi = 0
        clr.next = 0
        en.next = 0
        done.next = 0
        if reset:
            state.next = t_state.IDLE
            xcnt.next = 0
            cnt.next = 0
            grp.next = 0
            stall.next = 0
        elif state == t_state.IDLE:
            if x_valid:
                xmem[int(xcnt)].next = x_data
                if xcnt == K - 1:
                    xcnt.next = 0
                    grp.next = 0
                    waddr_next.next = 0
                    baddr_next.next = 0
                    state.next = t_state.L1_CLR
                else:
                    xcnt.next = xcnt + 1

        # ---- warstwa 1: G1 grup po P neuronów, każda K kroków MAC
        elif state == t_state.L1_CLR:
            clr.next = 1
            layer2.next = 0
            ba.next = baddr_next
            baddr_next.next = baddr_next + 1
            cnt.next = 0
            state.next = t_state.L1_MAC
        elif state == t_state.L1_MAC:
            en.next = 1
            ra.next = waddr_next
            waddr_next.next = waddr_next + 1
            oaddr.next = cnt
            if cnt == K - 1:
                stall.next = 0
                state.next = t_state.L1_WAIT
            else:
                cnt.next = cnt + 1
        elif state == t_state.L1_WAIT:
            # 2 takty: odczyt pamięci + rejestr akumulatora
            if stall == 1:
                state.next = t_state.L1_STORE
            else:
                stall.next = stall + 1
        elif state == t_state.L1_STORE:
            for p in range(P):
                v = (accs[p] + RND) >> SH     # ReLU + przeskalowanie przesunięciem
                if v < 0:
                    v = 0
                elif v > 127:
                    v = 127
                hmem[int(grp) * P + p].next = v
            if grp == G1 - 1:
                grp.next = 0
                state.next = t_state.L2_CLR
            else:
                grp.next = grp + 1
                state.next = t_state.L1_CLR

        # ---- warstwa 2: G2 grup po P wyjść, każda H kroków MAC
        elif state == t_state.L2_CLR:
            clr.next = 1
            layer2.next = 1
            ba.next = baddr_next
            baddr_next.next = baddr_next + 1
            cnt.next = 0
            state.next = t_state.L2_MAC
        elif state == t_state.L2_MAC:
            en.next = 1
            ra.next = waddr_next
            waddr_next.next = waddr_next + 1
            oaddr.next = cnt
            if cnt == H - 1:
                stall.next = 0
                state.next = t_state.L2_WAIT
            else:
                cnt.next = cnt + 1
        elif state == t_state.L2_WAIT:
            if stall == 1:
                state.next = t_state.L2_STORE
            else:
                stall.next = stall + 1
        elif state == t_state.L2_STORE:
            for p in range(P):
                if int(grp) * P + p < C:
                    logits[int(grp) * P + p].next = accs[p]
            if grp == G2 - 1:
                cnt.next = 0
                state.next = t_state.ARGMAX
            else:
                grp.next = grp + 1
                state.next = t_state.L2_CLR

        # ---- wybór klasy: pierwsze maksimum, jak numpy.argmax
        elif state == t_state.ARGMAX:
            v = int(logits[int(cnt)])
            bv = int(best_val)
            bi = int(best_idx)
            if cnt == 0 or v > best_val:
                bv = v
                bi = int(cnt)
            best_val.next = bv
            best_idx.next = bi
            if cnt == C - 1:
                cls.next = bi
                done.next = 1
                state.next = t_state.IDLE
            else:
                cnt.next = cnt + 1

    return instances()


def expected_cycles(P, K, H=64, C=6):
    """Takty od pierwszej liczby okna do ``done`` (wynika z automatu stanów)."""
    g = geometry(P, K, H, C)
    return K + g["G1"] * (K + 4) + g["G2"] * (H + 4) + C
