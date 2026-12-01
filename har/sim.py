"""Symulacja układu w MyHDL: ładowanie wag, podawanie okien, odczyt klas i liczby taktów."""
from myhdl import Signal, StopSimulation, always, block, delay, instance, instances, intbv

from .hw import INT32_MAX, INT32_MIN, WSEL_BIAS, WSEL_WEIGHT, geometry, har_core


def weight_writes(q, P):
    """Zapisy (wsel, jednostka, adres, wartość) w kolejności, w jakiej układ czyta wagi.

    Jednostka p: wagi warstwy 1 dla neuronów o = g*P + p (adres g*K + i),
    za nimi wagi warstwy 2 dla wyjść c = g*P + p (adres D1 + g*H + j);
    biasy: najpierw warstwy 1 (adres g), potem warstwy 2 (adres G1 + g).
    """
    geo = geometry(P, q.K, q.H, q.C)
    K, H, C, G1, D1 = q.K, q.H, q.C, geo["G1"], geo["D1"]
    writes = []
    for p in range(P):
        for g in range(G1):
            o = g * P + p
            writes.append((WSEL_BIAS, p, g, int(q.b1[o])))
            writes += [(WSEL_WEIGHT, p, g * K + i, int(q.W1[i, o])) for i in range(K)]
        for g in range(geo["G2"]):
            c = g * P + p
            if c < C:
                writes.append((WSEL_BIAS, p, G1 + g, int(q.b2[c])))
                writes += [(WSEL_WEIGHT, p, D1 + g * H + j, int(q.W2[j, c])) for j in range(H)]
    return writes


def make_ports(P, K, H=64, C=6):
    geo = geometry(P, K, H, C)
    addr_max = max(geo["depth"], geo["bias_depth"]) + 1
    return dict(
        clk=Signal(bool(0)), reset=Signal(bool(1)), we=Signal(bool(0)),
        wsel=Signal(intbv(0, min=0, max=2)), wlane=Signal(intbv(0, min=0, max=P + 1)),
        waddr=Signal(intbv(0, min=0, max=addr_max)),
        wdata=Signal(intbv(0, min=INT32_MIN, max=INT32_MAX)),
        x_valid=Signal(bool(0)), x_data=Signal(intbv(0, min=-128, max=128)),
        done=Signal(bool(0)), cls=Signal(intbv(0, min=0, max=C + 1)))


def core_ports(ports):
    """Porty układu w kolejności argumentów ``har_core``."""
    return [ports[k] for k in ("clk", "reset", "we", "wsel", "wlane", "waddr", "wdata",
                               "x_valid", "x_data", "done", "cls")]


def simulate(q, Xq, P=1, trace=False):
    """Symuluje okna ``Xq`` (int8, [n, K]).

    Zwraca (klasy, takty na każde okno, takty ładowania wag).
    Takty okna liczymy od pierwszej liczby wejścia do sygnału ``done``.
    """
    ports = make_ports(P, q.K, q.H, q.C)
    writes = weight_writes(q, P)
    preds, cycles = [], []

    @block
    def testbench():
        # MyHDL wymaga, żeby podukład był tworzony bezpośrednio w tym bloku
        dut = har_core(*core_ports(ports), P=P, K=q.K, H=q.H, C=q.C, SH=q.SH)
        clk = ports["clk"]

        @always(delay(5))
        def clock():
            clk.next = not clk

        @instance
        def stimulus():
            ports["reset"].next = 1
            yield clk.negedge
            yield clk.negedge
            ports["reset"].next = 0

            for sel, lane, addr, value in writes:          # 1 zapis na takt
                ports["we"].next = 1
                ports["wsel"].next = sel
                ports["wlane"].next = lane
                ports["waddr"].next = addr
                ports["wdata"].next = value
                yield clk.negedge
            ports["we"].next = 0
            yield clk.negedge

            for x in Xq:                                    # okna jedno po drugim
                n = 0
                for value in x:
                    ports["x_valid"].next = 1
                    ports["x_data"].next = int(value)
                    yield clk.negedge
                    n += 1
                ports["x_valid"].next = 0
                while not ports["done"]:
                    yield clk.negedge
                    n += 1
                preds.append(int(ports["cls"]))
                cycles.append(n)
                yield clk.negedge
            raise StopSimulation

        return instances()

    tb = testbench()
    if trace:
        tb.config_sim(trace=True)
    tb.run_sim(quiet=1)
    try:
        tb.quit_sim()
    except Exception:
        pass
    return preds, cycles, len(writes)
