"""Shared helpers for the subthreshold CMOS problem set.

Everything here is a *lab instrument* or a *drawing tool*: circuit builders and
measurement routines that run the `project_ekv` simulator, schematic drawings,
and a friendly answer checker. Nothing in this file contains the analytical
results you are asked to derive; the checks compare your formulas against
simulation, the way an experiment would.

Units follow `project_ekv` and the papers: voltages in V_T = k_B T / e,
capacitances in C_0, currents in I_0, time in C_0 V_T / I_0.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

import project_ekv as ekv
from project_ekv import Parameter as P

# ---------------------------------------------------------------------------
# constants and plotting
# ---------------------------------------------------------------------------

K_B = 1.380649e-23      # J / K
Q_E = 1.602176634e-19   # C


def thermal_voltage(T_kelvin: float = 300.0) -> float:
    """V_T = k_B T / e in volts."""
    return K_B * T_kelvin / Q_E


def setup_plots() -> None:
    """A consistent, readable plot style for every notebook.

    Starts from matplotlib's "default" style, which has a white figure background, so plots stay readable in
    dark-themed notebook viewers (e.g. PyCharm) that would otherwise show black lines on a dark background.
    """
    plt.style.use("default")
    plt.rcParams.update({
        "figure.figsize": (6.4, 4.0),
        "figure.dpi": 110,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11,
        "legend.frameon": False,
    })


# ---------------------------------------------------------------------------
# answer checking
# ---------------------------------------------------------------------------

def check(name: str, got, expected, rtol: float = 1e-2, atol: float = 0.0) -> bool:
    """Compare your answer to a reference (usually a simulation). Prints, never raises."""
    try:
        got_a = np.asarray(got, dtype=float)
        exp_a = np.asarray(expected, dtype=float)
        ok = bool(np.all(np.isfinite(got_a))) and np.allclose(got_a, exp_a, rtol=rtol, atol=atol)
    except Exception as err:  # a wrong shape, a None, a NotImplementedError result...
        print(f"[ ?? ] {name}: could not compare ({err})")
        return False
    if ok:
        print(f"[ ok ] {name}")
    else:
        worst = np.max(np.abs(got_a - exp_a) / (np.abs(exp_a) + atol + 1e-300))
        print(f"[FAIL] {name}: worst relative mismatch {worst:.3g} (tolerance {rtol:g})")
    return ok


# ---------------------------------------------------------------------------
# circuits
# ---------------------------------------------------------------------------

class Inverter:
    """A CMOS inverter: PMOS from `vdd` to `out`, NMOS from `out` to `gnd`, both gated by `inp`.

    `alpha_n`, `alpha_p` are the transistor strengths I_n / I_0 and I_p / I_0
    (scalars or arrays; arrays become batch axes). `C` is the load capacitance
    on the output in units of C_0.
    """

    def __init__(self, inp: ekv.Node, out: ekv.Node, vdd: ekv.Node, gnd: ekv.Node,
                 alpha_n=1.0, alpha_p=1.0, C=1.0) -> None:
        self.inp, self.out = inp, out
        self.pmos = ekv.PMOS(vdd, out, inp, vdd, scale=P(np.asarray(alpha_p, float)))
        self.nmos = ekv.NMOS(gnd, out, inp, gnd, scale=P(np.asarray(alpha_n, float)))
        self.cap = ekv.Capacitor([out, gnd], P(np.asarray(C, float)))


class InverterChain:
    """`n_stages` inverters in series, driven by a voltage source on `inp`.

    `alpha_n` and `alpha_p` may have shape batch + (n_stages,) to give every
    stage its own (random) strengths; `C` may be a scalar or have the same
    trailing (n_stages,) axis.
    """

    def __init__(self, n_stages: int, alpha_n=1.0, alpha_p=1.0, C=1.0) -> None:
        self.n_stages = n_stages
        self.vdd, self.gnd, self.inp = ekv.Node("vdd"), ekv.Node("gnd"), ekv.Node("in")
        self.nodes = [self.inp] + [ekv.Node(f"v{k + 1}") for k in range(n_stages)]
        def per_stage(v):
            v = np.asarray(v, float)
            return np.full(n_stages, float(v)) if v.ndim == 0 else v
        an, ap, cs = per_stage(alpha_n), per_stage(alpha_p), per_stage(C)
        self.stages = [Inverter(self.nodes[k], self.nodes[k + 1], self.vdd, self.gnd,
                                an[..., k], ap[..., k], cs[..., k]) for k in range(n_stages)]
        self.src_vdd = ekv.VoltageSource([self.vdd])
        self.src_gnd = ekv.VoltageSource([self.gnd])
        self.src_in = ekv.VoltageSource([self.inp])
        self.compiled = ekv.CompiledCircuit([self.stages, self.src_vdd, self.src_gnd, self.src_in])

    @property
    def outputs(self) -> list[ekv.Node]:
        return self.nodes[1:]

    def sources(self, Udd, Uin) -> dict:
        return {self.src_vdd: P(np.asarray(Udd, float)), self.src_gnd: P(0.0),
                self.src_in: P(np.asarray(Uin, float))}

    def settled_charges(self, Udd, Uin, t_settle: float | None = None):
        """Charges after the chain has settled with the input held at Uin (starting from an ideal guess)."""
        Udd_a = np.asarray(Udd, float)
        guess = {}
        level = np.broadcast_to(np.asarray(Uin, float), np.broadcast_shapes(np.shape(Uin), np.shape(Udd)))
        for node in self.outputs:
            level = np.where(level > Udd_a / 2, 0.0, Udd_a)   # ideal inverter guess
            guess[node] = P(np.array(level, float))
        srcs = self.sources(Udd, Uin)
        q0 = ekv.voltages_to_charges(self.compiled, srcs, guess)
        t = t_settle if t_settle is not None else 40.0 * self.n_stages * np.exp(-float(np.min(Udd_a)))
        res = ekv.simulate(self.compiled, q0, ekv.InputSchedule([0.0, t], srcs), [],
                           ekv.SolverSpec(rtol=1e-9, atol=1e-12))
        return res.final_charges


def measure_vtc(Uin, Udd: float, alpha_n=1.0, alpha_p=1.0, t_settle: float | None = None):
    """Measure an inverter's DC transfer curve with the simulator.

    Holds the input at each value of `Uin` and lets the output settle; returns
    the settled output voltage (units of V_T). `Uin`, `alpha_n`, `alpha_p`
    broadcast together (NumPy rules), so you can measure many inputs and many
    random inverters in one call.
    """
    vdd, gnd, inp, out = (ekv.Node(s) for s in ("vdd", "gnd", "in", "out"))
    inv = Inverter(inp, out, vdd, gnd, alpha_n, alpha_p, 1.0)
    s_vdd, s_gnd, s_in = (ekv.VoltageSource([n]) for n in (vdd, gnd, inp))
    cc = ekv.CompiledCircuit([inv, s_vdd, s_gnd, s_in])
    srcs = {s_vdd: P(float(Udd)), s_gnd: P(0.0), s_in: P(np.asarray(Uin, float))}
    q0 = ekv.voltages_to_charges(cc, srcs, {out: P(float(Udd) / 2)})
    # the slowest relaxation rate is ~ min(alpha) * e^{min(Uin, Udd-Uin)} / ... ; settle generously
    a_min = float(np.min(np.minimum(np.asarray(alpha_n, float), np.asarray(alpha_p, float))))
    t = t_settle if t_settle is not None else 60.0 / max(a_min, 1e-12)
    save = ekv.VoltageSaveGroup([t], [out])
    res = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, t], srcs), [save], ekv.SolverSpec(rtol=1e-9, atol=1e-12))
    return np.asarray(res[save])[..., 0, 0]


def step_response(Udd: float, alpha_n=1.0, alpha_p=1.0, C=1.0, rising_output: bool = True,
                  t_end: float | None = None, n_times: int = 801):
    """Simulate one inverter whose input steps at t = 0.

    `rising_output=True`: input steps high -> low, output starts at 0 and charges to V_dd.
    Otherwise the input steps low -> high and the output discharges from V_dd.
    Returns (times, output voltage) with the output of shape batch + (n_times,).
    """
    vdd, gnd, inp, out = (ekv.Node(s) for s in ("vdd", "gnd", "in", "out"))
    inv = Inverter(inp, out, vdd, gnd, alpha_n, alpha_p, C)
    s_vdd, s_gnd, s_in = (ekv.VoltageSource([n]) for n in (vdd, gnd, inp))
    cc = ekv.CompiledCircuit([inv, s_vdd, s_gnd, s_in])
    Uin = 0.0 if rising_output else float(Udd)
    srcs = {s_vdd: P(float(Udd)), s_gnd: P(0.0), s_in: P(Uin)}
    q0 = ekv.voltages_to_charges(cc, srcs, {out: P(0.0 if rising_output else float(Udd))})
    if t_end is None:
        a = np.asarray(alpha_p if rising_output else alpha_n, float)
        t_end = 3.0 * float(Udd) * float(np.max(np.asarray(C, float))) / (float(np.min(a)) * np.exp(float(Udd)))
    ts = np.linspace(0.0, t_end, n_times)
    save = ekv.VoltageSaveGroup(ts, [out])
    res = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, t_end], srcs), [save], ekv.SolverSpec(rtol=1e-8, atol=1e-11))
    return ts, np.asarray(res[save])[..., 0]


def crossing_time(ts, v, level: float, rising: bool = True):
    """First time each waveform (last axis) crosses `level`, by linear interpolation. NaN if never."""
    v = np.asarray(v, float)
    above = v >= level if rising else v <= level
    idx = np.argmax(above, axis=-1)
    hit = np.take_along_axis(above, idx[..., None], -1)[..., 0]
    i1 = np.clip(idx, 1, len(ts) - 1)
    i0 = i1 - 1
    v0 = np.take_along_axis(v, i0[..., None], -1)[..., 0]
    v1 = np.take_along_axis(v, i1[..., None], -1)[..., 0]
    frac = (level - v0) / np.where(v1 != v0, v1 - v0, 1.0)
    t = ts[i0] + frac * (ts[i1] - ts[i0])
    t = np.where(idx == 0, ts[0], t)
    return np.where(hit, t, np.nan)


# ---------------------------------------------------------------------------
# schematics
# ---------------------------------------------------------------------------

def draw_transistors():
    """NMOS and PMOS symbols with labelled terminals."""
    import schemdraw
    import schemdraw.elements as elm
    with schemdraw.Drawing(show=False) as d:
        d.config(fontsize=12, bgcolor="white")   # opaque, so it reads in dark-themed viewers
        n = elm.NFet(bulk=False).at((0,0)).anchor('drain').theta(0).reverse()
        elm.Line().at(n.drain).up(0.5); elm.Label().label("drain $D$", loc='top')
        elm.Line().at(n.source).down(0.5); elm.Label().label("source $S$", loc='bottom')
        elm.Line().at(n.gate).left(0.6); elm.Label().label("gate $G$", loc='left')
        elm.Label().at((n.center[0]+0.6, n.center[1])).label("NMOS", loc='right')
        p = elm.PFet(bulk=False).at((5.5,0)).anchor('source').theta(0).reverse()
        elm.Line().at(p.source).up(0.5); elm.Label().label("source $S$", loc='top')
        elm.Line().at(p.drain).down(0.5); elm.Label().label("drain $D$", loc='bottom')
        elm.Line().at(p.gate).left(0.6); elm.Label().label("gate $G$", loc='left')
        elm.Label().at((p.center[0]+0.6, p.center[1])).label("PMOS", loc='right')
    return d
def draw_inverter(label_currents: bool = True):
    """The two-transistor CMOS inverter with its load capacitor and branch currents."""
    import schemdraw
    import schemdraw.elements as elm
    with schemdraw.Drawing(show=False) as d:
        d.config(fontsize=12, bgcolor="white")   # opaque, so it reads in dark-themed viewers
        elm.Vdd().label("$V_{dd}$")
        p = elm.PFet(bulk=False).anchor("source").theta(0).reverse()
        elm.Line().at(p.drain).down(0.5)
        mid = d.here
        n = elm.NFet(bulk=False).anchor("drain").theta(0).reverse()
        elm.Ground().at(n.source)
        elm.Line().at(p.gate).left(0.6); top = d.here
        elm.Line().at(n.gate).left(0.6); bot = d.here
        elm.Line().at(top).to(bot)
        elm.Line().at((top[0], (top[1] + bot[1]) / 2)).left(1.0).label("$V_{in}$", loc="left")
        elm.Dot().at(mid)
        elm.Line().at(mid).right(2.0)
        elm.Dot().label("$V_{out}$", loc="right")
        elm.Capacitor().down().label("$C$", loc="bottom")
        elm.Ground()
        if label_currents:
            x = p.drain[0] + 0.35
            elm.Arrow().at((x, p.center[1] + 0.5)).down(1.0).color('#b03030').label("$I_p$", loc='bottom', ofst=(0.25,0.6), color='#b03030')
            elm.Arrow().at((x, n.center[1] + 0.5)).down(1.0).color('#3050b0').label("$I_n$", loc='bottom', ofst=(0.25,0.6), color='#3050b0')
    return d

def draw_chain(n: int = 4):
    """A chain of n inverters (logic symbols)."""
    import schemdraw
    import schemdraw.logic as logic
    import schemdraw.elements as elm
    with schemdraw.Drawing(show=False) as d:
        d.config(fontsize=12, bgcolor="white")   # opaque, so it reads in dark-themed viewers
        elm.Line().right(0.6).label("$V_0$", loc="left")
        for k in range(n):
            logic.Not()
            elm.Line().right(0.6)
            elm.Dot().label(f"$V_{k + 1}$", loc="top")
            if k < n - 1:
                elm.Line().right(0.4)
    return d


def draw_rc():
    """A supply V_dd charging a capacitor C through a resistor R, via a switch closed at t = 0."""
    import schemdraw
    import schemdraw.elements as elm
    with schemdraw.Drawing(show=False) as d:
        d.config(fontsize=12, bgcolor="white")   # opaque, so it reads in dark-themed viewers
        src = elm.SourceV().up().label("$V_{dd}$", loc="bottom")
        elm.Switch(action="close").right().label("$t=0$")
        elm.Resistor().right().label("$R$").label("$I(t)$", loc="bottom")
        elm.Dot().label("$V(t)$", loc="right")
        elm.Capacitor().down().label("$C$", loc="bottom")
        elm.Line().left().tox(src.start)
        elm.Ground().at(src.start)
    return d
